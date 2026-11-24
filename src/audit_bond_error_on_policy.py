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
from src.graph_alignment import align_reference_to_prediction


def audit_batch(batch: dict, model: FEGDiffModel, schedule, transition, classifier,
                target_step: int, threshold: float, remaining_cutoff: float,
                export_features: bool = False, align_reference: bool = False,
                per_spectrum_limit: int = 1,
                ) -> tuple[list[dict], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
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
    results, exported = [], []
    for row, n in enumerate(batch["num_atoms"]):
        valid = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), diagonal=1)
        reference = batch["A"][row, :n, :n].argmax(-1)
        if align_reference:
            permutation = align_reference_to_prediction(
                out["base_probs"][row, :n, :n].float().cpu().numpy(),
                reference.cpu().numpy(), x[row, :n].argmax(-1).cpu().numpy(),
            )
            permutation = torch.as_tensor(permutation, device=x.device, dtype=torch.long)
            reference = reference[permutation][:, permutation]
        truth = reference[valid]
        base = out["base_probs"][row, :n, :n][valid].float()
        keep = base.argmax(-1) == 0
        fragment = out["fragment_graph"]
        if not bool(keep.any()):
            results.append({"base_absent": 0, "base_missed": 0, "accepted": 0, "correct": 0})
            exported.append((np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
                             np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8)))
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
        labels = (truth[keep] != 0)
        if export_features:
            exported.append((feature.cpu().numpy().astype(np.float32),
                             labels.cpu().numpy().astype(np.uint8),
                             truth[keep].cpu().numpy().astype(np.uint8)))
            results.append({"base_absent": count, "base_missed": int(labels.sum()),
                            "accepted": 0, "correct": 0})
            continue
        score = classifier.predict_proba(feature.cpu().numpy().astype(np.float32))[:, 1]
        top_indices = np.argsort(-score, kind="mergesort")[:per_spectrum_limit]
        selected = [int(candidate) for candidate in top_indices
                    if score[candidate] >= threshold
                    and float(remaining[rows[candidate]]) >= remaining_cutoff
                    and float(remaining[cols[candidate]]) >= remaining_cutoff]
        top = int(top_indices[0])
        results.append({
            "base_absent": count, "base_missed": int(labels.sum()),
            "accepted": len(selected), "correct": int(labels[selected].sum()),
            "exact_base_class": sum(int(truth[keep][candidate] == 1 + base[keep][candidate, 1:].argmax()) for candidate in selected),
            "exact_fragment_class": sum(int(truth[keep][candidate] == 1 + evidence[candidate, 1:].argmax()) for candidate in selected),
            "class_agreement": sum(int(base[keep][candidate, 1:].argmax() == evidence[candidate, 1:].argmax()) for candidate in selected),
            "class_agreement_exact": sum(int(
                base[keep][candidate, 1:].argmax() == evidence[candidate, 1:].argmax()
                and truth[keep][candidate] == 1 + base[keep][candidate, 1:].argmax()
            ) for candidate in selected),
            "top_score": float(score[top]),
        })
    return results, exported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--export-features", action="store_true")
    parser.add_argument("--align-reference", action="store_true")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-samples", type=int, default=80)
    parser.add_argument("--min-sample-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--target-step", type=int, default=300)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--remaining-cutoff", type=float, default=0.25)
    parser.add_argument("--per-spectrum-limit", type=int, default=1)
    args = parser.parse_args()
    if args.per_spectrum_limit < 1:
        parser.error("--per-spectrum-limit must be positive")
    cfg = load_config(str(args.config.parent), args.config.name)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FEGDiffModel(cfg, payload["model"]["marginals"], device).to(device)
    load_checkpoint(model, str(args.checkpoint))
    model.eval()
    if not args.export_features and args.classifier is None:
        parser.error("--classifier is required without --export-features")
    classifier = None if args.export_features else joblib.load(args.classifier)
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule), int(cfg.model.timesteps), model.marginals)
    dataset = FEGDiffAnnotationDataset(
        str(args.annotations), list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types), max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        shuffle=False, retain_unannotated=True,
        kekulize_aromatic_bonds=bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
    )
    rows, pending, exported_features, exported_labels, exported_classes, exported_indices = [], [], [], [], [], []
    with torch.inference_mode():
        for index, sample in enumerate(dataset.iter_all()):
            if index >= args.max_samples:
                break
            if index < args.min_sample_index:
                continue
            if index % args.num_shards != args.shard_index:
                continue
            pending.append((index, sample))
            if len(pending) < args.batch_size:
                continue
            torch.manual_seed(42 + index * 503 + args.target_step)
            batch = to_device(collate_fegdif_batch([item for _, item in pending]), device)
            measured, exported = audit_batch(batch, model, schedule, transition, classifier,
                args.target_step, args.score_threshold, args.remaining_cutoff,
                args.export_features, args.align_reference, args.per_spectrum_limit)
            rows.extend({"spectrum_index": sample_index, **result}
                        for (sample_index, _), result in zip(pending, measured))
            if args.export_features:
                for (sample_index, _), (feature, label, classes) in zip(pending, exported):
                    exported_features.append(feature)
                    exported_labels.append(label)
                    exported_classes.append(classes)
                    exported_indices.append(np.full(len(label), sample_index, dtype=np.int32))
            pending = []
        if pending:
            torch.manual_seed(42 + pending[-1][0] * 503 + args.target_step)
            batch = to_device(collate_fegdif_batch([item for _, item in pending]), device)
            measured, exported = audit_batch(batch, model, schedule, transition, classifier,
                args.target_step, args.score_threshold, args.remaining_cutoff,
                args.export_features, args.align_reference, args.per_spectrum_limit)
            rows.extend({"spectrum_index": sample_index, **result}
                        for (sample_index, _), result in zip(pending, measured))
            if args.export_features:
                for (sample_index, _), (feature, label, classes) in zip(pending, exported):
                    exported_features.append(feature)
                    exported_labels.append(label)
                    exported_classes.append(classes)
                    exported_indices.append(np.full(len(label), sample_index, dtype=np.int32))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.export_features:
        labels = np.concatenate(exported_labels)
        np.savez_compressed(args.output,
            features=np.concatenate(exported_features), labels=labels,
            class_labels=np.concatenate(exported_classes),
            spectrum_indices=np.concatenate(exported_indices),
            steps=np.full(len(labels), args.target_step, dtype=np.int16),
            feature_names=np.asarray(FEATURE_NAMES))
        print(json.dumps({"samples": len(rows), "pairs": len(labels), "missed_bonds": int(labels.sum())}))
        return
    summary = {"samples": len(rows), "base_missed": sum(row["base_missed"] for row in rows),
               "accepted": sum(row["accepted"] for row in rows),
               "correct": sum(row["correct"] for row in rows)}
    summary["false_bonds"] = summary["accepted"] - summary["correct"]
    summary["exact_base_class"] = sum(row.get("exact_base_class", 0) for row in rows)
    summary["exact_fragment_class"] = sum(row.get("exact_fragment_class", 0) for row in rows)
    summary["class_agreement"] = sum(row.get("class_agreement", 0) for row in rows)
    summary["class_agreement_exact"] = sum(row.get("class_agreement_exact", 0) for row in rows)
    args.output.write_text(json.dumps({"protocol": "Generated reverse chain from t500 to t300, one chain per validation spectrum; reference graph used only for post-forward audit alignment when requested", "reference_aligned": args.align_reference, "summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
