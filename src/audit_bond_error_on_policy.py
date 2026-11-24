"""Audit a frozen missed-bond gate on generated diffusion states at t=300."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
from src.diffusion.diffusion_utils import (
    reverse_posterior_given_clean, sample_edges_from_distribution, sample_from_marginal,
)
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import FEGDiffModel
from src.utils import load_checkpoint, load_config
from src.export_bond_error_features import FEATURE_NAMES, to_device


def audit_batch(batch: dict, model: FEGDiffModel, schedule, transition, classifier,
                target_step: int, threshold: float, remaining_cutoff: float) -> list[dict]:
    x, spec, peak_mask, node_mask = (batch[key] for key in ("X", "S", "peak_mask", "node_mask"))
    encoded = model.encode_condition(x, spec, peak_mask, node_mask, batch["conditions"])
    total_steps = int(model.cfg.timesteps)
    edges = sample_from_marginal(model.marginals, x.shape[1], x.shape[0], node_mask, x.device)
    for step in range(total_steps, target_step, -1):
        t = torch.full((x.shape[0],), step / total_steps, device=x.device)
        out = model.denoise(x, edges, node_mask, t, encoded)
        at = torch.full((x.shape[0],), step, device=x.device, dtype=torch.long)
        before = at - 1
        posterior = reverse_posterior_given_clean(
            out["guided_probs"], edges,
            transition.get_Qt(schedule.get_beta_int(at)),
            transition.get_Qt_bar(schedule.get_alpha_bar_int(before)),
            transition.get_Qt_bar(schedule.get_alpha_bar_int(at)),
        )
        edges = sample_edges_from_distribution(posterior, node_mask)
    t = torch.full((x.shape[0],), target_step / total_steps, device=x.device)
    out = model.denoise(x, edges, node_mask, t, encoded)
    results = []
    for row, n in enumerate(batch["num_atoms"]):
        valid = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), diagonal=1)
        truth = batch["A"][row, :n, :n].argmax(-1)[valid]
        base = out["base_probs"][row, :n, :n][valid].float()
        keep = base.argmax(-1) == 0
        fragment = out["fragment_graph"]
        if not bool(keep.any()):
            results.append({"base_absent": 0, "base_missed": 0, "accepted": 0, "correct": 0})
            continue
        evidence = fragment["edge_evidence"][row, :n, :n][valid][keep].float()
        support = fragment["edge_support"][row, :n, :n, 0][valid][keep].float()
        rows, cols = valid.nonzero(as_tuple=True)
        rows, cols = rows[keep], cols[keep]
        membership = fragment["parent_membership"][row, :n].float()
        boundary = fragment["parent_boundary"][row, :n].float()
        atom_type_probs = fragment["parent_atom_types"][row, :n].float()
        atom_type = atom_type_probs.argmax(-1).float()
        atom_limit = (atom_type_probs * model.max_valence).sum(-1)
        all_base = out["base_probs"][row, :n, :n].float()
        expected = (all_base * model.bond_order).sum(-1).sum(-1)
        remaining = atom_limit - expected
        noisy_class = edges[row, :n, :n].argmax(-1)[valid][keep].float()
        count = int(keep.sum())
        feature = torch.cat([
            torch.full((count, 1), target_step / total_steps, device=x.device), base[keep], evidence,
            support.clamp_min(0).log1p().unsqueeze(-1),
            membership[rows, None], membership[cols, None],
            boundary[rows, None], boundary[cols, None],
            torch.minimum(atom_type[rows], atom_type[cols]).unsqueeze(-1),
            torch.maximum(atom_type[rows], atom_type[cols]).unsqueeze(-1),
            expected[rows, None], expected[cols, None],
            remaining[rows, None], remaining[cols, None], noisy_class.unsqueeze(-1),
        ], -1)
        if feature.shape[-1] != len(FEATURE_NAMES):
            raise RuntimeError("on-policy feature width mismatch")
        score = classifier.predict_proba(feature.cpu().numpy().astype(np.float32))[:, 1]
        top = int(np.argmax(score))
        selected = (score[top] >= threshold and float(remaining[rows[top]]) >= remaining_cutoff
                    and float(remaining[cols[top]]) >= remaining_cutoff)
        labels = truth[keep] != 0
        results.append({
            "base_absent": count, "base_missed": int(labels.sum()),
            "accepted": int(selected), "correct": int(labels[top]) if selected else 0,
            "top_score": float(score[top]),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-samples", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--target-step", type=int, default=300)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--remaining-cutoff", type=float, default=0.25)
    args = parser.parse_args()
    cfg = load_config(str(args.config.parent), args.config.name)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FEGDiffModel(cfg, payload["model"]["marginals"], device).to(device)
    load_checkpoint(model, str(args.checkpoint))
    model.eval()
    classifier = joblib.load(args.classifier)
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule), int(cfg.model.timesteps), model.marginals)
    dataset = FEGDiffAnnotationDataset(
        str(args.annotations), list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types), max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        shuffle=False, retain_unannotated=True,
        kekulize_aromatic_bonds=bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
    )
    rows, pending = [], []
    with torch.inference_mode():
        for index, sample in enumerate(dataset.iter_all()):
            if index >= args.max_samples:
                break
            if index % args.num_shards != args.shard_index:
                continue
            pending.append((index, sample))
            if len(pending) < args.batch_size:
                continue
            torch.manual_seed(42 + index * 503 + args.target_step)
            batch = to_device(collate_fegdif_batch([item for _, item in pending]), device)
            measured = audit_batch(batch, model, schedule, transition, classifier,
                                   args.target_step, args.score_threshold, args.remaining_cutoff)
            rows.extend({"spectrum_index": sample_index, **result}
                        for (sample_index, _), result in zip(pending, measured))
            pending = []
        if pending:
            torch.manual_seed(42 + pending[-1][0] * 503 + args.target_step)
            batch = to_device(collate_fegdif_batch([item for _, item in pending]), device)
            measured = audit_batch(batch, model, schedule, transition, classifier,
                                   args.target_step, args.score_threshold, args.remaining_cutoff)
            rows.extend({"spectrum_index": sample_index, **result}
                        for (sample_index, _), result in zip(pending, measured))
    summary = {"samples": len(rows), "base_missed": sum(row["base_missed"] for row in rows),
               "accepted": sum(row["accepted"] for row in rows),
               "correct": sum(row["correct"] for row in rows)}
    summary["false_bonds"] = summary["accepted"] - summary["correct"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"protocol": "Generated reverse chain from t500 to t300, one chain per validation spectrum; ground truth used only after model prediction", "summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
