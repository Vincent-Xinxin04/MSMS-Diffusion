"""Audit fragment projection scale and padded-peak leakage without retraining."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.experiment_bond_diagnostics import _model
from src.experiment_subset_nist20 import ROOT
from src.models.fragment_relation_encoder import _candidate_quality
from src.sample import _file_signature
from src.train import pair_mask
from src.utils import set_seed


def _median(values: torch.Tensor) -> float:
    return float(values.float().median()) if values.numel() else 0.0


def _measure(local: dict, full: dict, masked: dict, peak_mask: torch.Tensor,
             pair: torch.Tensor, quality: list[float]) -> dict[str, float]:
    valid = peak_mask[0].bool()
    confidence = local["confidence"][0].float()
    active = local["local_active"][0].float()
    choice = local["choice"][0].float().exp()
    slot_weight = choice * confidence
    local_edges = local["local_edge_scores"][0].float()
    selected_bond = local["local_edge_prob"][0, ..., 1:].float().sum(-1)
    all_bond = local["local_bond"][0, ..., 1:].float().sum(-1)
    upper = torch.triu(torch.ones(all_bond.shape[-2:], dtype=torch.bool,
                                   device=all_bond.device), diagonal=1)
    valid_all_bond = all_bond[valid][:, :, upper]
    valid_scores = local_edges[valid]
    valid_selected_bond = selected_bond[valid]
    padded_scores = local_edges[~valid]
    # This is the attenuation factor in the current self-weighted local-bond
    # loss when its sum of predicted edge weights falls below the 1e-6 floor.
    valid_weight_sums = valid_scores.sum(-1)
    loss_weight_ratio = valid_weight_sums / valid_weight_sums.clamp_min(1e-6)
    full_support = full["edge_support"].squeeze(-1)[pair].float()
    masked_support = masked["edge_support"].squeeze(-1)[pair].float()
    padding_mass = (full_support - masked_support).clamp_min(0)
    full_evidence = full["edge_evidence"][pair].float().abs().sum(-1)
    masked_evidence = masked["edge_evidence"][pair].float().abs().sum(-1)
    mapping = full["mapping_weights"][0, valid].float()
    result = {
        "valid_peaks": float(valid.sum()),
        "padded_peaks": float((~valid).sum()),
        "confidence_valid_median": _median(confidence[valid]),
        "confidence_padded_median": _median(confidence[~valid]),
        "slot_weight_valid_median": _median(slot_weight[valid]),
        "slot_weight_padded_median": _median(slot_weight[~valid]),
        "local_active_valid_median": _median(active[valid]),
        "local_edge_score_valid_median": _median(local_edges[valid]),
        "local_edge_score_valid_q90": float(torch.quantile(valid_scores, 0.9)) if valid_scores.numel() else 0.0,
        "local_edge_score_valid_max": float(valid_scores.max()) if valid_scores.numel() else 0.0,
        "local_edge_score_valid_lt_1e_minus_8": float((valid_scores < 1e-8).float().mean()) if valid_scores.numel() else 0.0,
        "local_edge_score_padded_median": _median(local_edges[~valid]),
        "local_edge_score_padded_q90": float(torch.quantile(padded_scores, 0.9)) if padded_scores.numel() else 0.0,
        "selected_nonzero_bond_probability_valid_median": _median(valid_selected_bond),
        "selected_nonzero_bond_probability_valid_q90": float(torch.quantile(valid_selected_bond, 0.9)) if valid_selected_bond.numel() else 0.0,
        "all_nonzero_bond_probability_valid_median": _median(valid_all_bond),
        "all_nonzero_bond_probability_valid_q90": float(torch.quantile(valid_all_bond, 0.9)) if valid_all_bond.numel() else 0.0,
        "local_bond_weight_sum_valid_median": _median(valid_weight_sums),
        "local_bond_loss_weight_ratio_valid_median": _median(loss_weight_ratio),
        "mapping_top1_weight_mean": float(mapping.max(-1).values.mean()) if mapping.numel() else 0.0,
        "candidate_quality_median": float(np.median(quality)) if quality else 0.0,
        "candidate_quality_count": float(len(quality)),
        "support_all_median": _median(full_support),
        "support_all_q90": float(torch.quantile(full_support, 0.9)),
        "support_masked_median": _median(masked_support),
        "support_padding_mass_fraction": float(padding_mass.sum() / full_support.sum().clamp_min(1e-30)),
        "support_covered_gt_zero": float((full_support > 0).float().mean()),
        "support_covered_gt_1e_minus_8": float((full_support > 1e-8).float().mean()),
        "support_covered_gt_1e_minus_6": float((full_support > 1e-6).float().mean()),
        "support_masked_covered_gt_zero": float((masked_support > 0).float().mean()),
        "edge_evidence_abs_all_median": _median(full_evidence),
        "edge_evidence_abs_masked_median": _median(masked_evidence),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=("cascade_unsupervised", "cascade_supervised"),
                        default=["cascade_unsupervised", "cascade_supervised"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-molecules", type=int, default=128)
    parser.add_argument("--timesteps", type=int, nargs="+", default=[50, 250])
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third_cascade_fullencoder_v2")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third" / "data")
    args = parser.parse_args()
    if args.max_molecules < 1:
        parser.error("--max-molecules 必须大于零")
    if not torch.cuda.is_available() or args.gpu >= torch.cuda.device_count():
        parser.error(f"GPU {args.gpu} 不可用")
    device = torch.device(f"cuda:{args.gpu}")
    annotation = args.data_dir / "validation_annotation.jsonl.gz"
    names = tuple(dict.fromkeys(args.models))
    checkpoints = {name: args.run_dir / f"seed{args.seed}" / name / "latest.pt" for name in names}
    for path in (annotation, *checkpoints.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    loaded = {name: _model(checkpoint, device) for name, checkpoint in checkpoints.items()}
    model0, cfg, marginals = loaded[names[0]]
    total_steps = int(cfg.model.timesteps)
    if any(step < 1 or step > total_steps for step in args.timesteps):
        parser.error(f"--timesteps 必须在 1..{total_steps}")
    for name, (_, compared_cfg, compared_marginals) in loaded.items():
        if int(compared_cfg.model.timesteps) != total_steps or not torch.allclose(
                compared_marginals, marginals, atol=1e-7, rtol=0):
            raise ValueError(f"{name} 与其他组的扩散噪声设置不同")
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule), total_steps, marginals)
    dataset = FEGDiffAnnotationDataset(
        annotation_path=str(annotation), atom_types=list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types), max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        retain_unannotated=True,
    )
    observations = defaultdict(list)
    evaluated = 0
    try:
        with torch.inference_mode():
            for index, sample in enumerate(tqdm(dataset, total=args.max_molecules,
                                                desc="Fragment projection audit")):
                if index >= args.max_molecules:
                    break
                batch = collate_fegdif_batch([sample])
                # A one-spectrum diagnostic otherwise has no padding. Recreate
                # the maximum-length batches seen during training to isolate
                # padding contributions from the confidence-scale problem.
                missing_peaks = int(cfg.dataset.max_peaks) - batch["S"].shape[1]
                if missing_peaks > 0:
                    batch["S"] = torch.cat([
                        batch["S"], torch.zeros(1, missing_peaks, 2)], dim=1)
                    batch["peak_mask"] = torch.cat([
                        batch["peak_mask"], torch.zeros(1, missing_peaks, dtype=torch.bool)], dim=1)
                values = {key: batch[key].to(device) for key in
                          ("X", "A", "S", "node_mask", "peak_mask")}
                conditions = {key: value.to(device) for key, value in batch["conditions"].items()}
                pair = pair_mask(values["node_mask"])
                quality = [
                    _candidate_quality(meta, mappings, cfg.model)
                    for metas, groups in zip(batch.get("fragment_candidates", [[]])[0],
                                             batch.get("candidate_mappings", [[]])[0])
                    for meta, mappings in zip(metas, groups)
                ]
                encoded = {name: model.encode_condition(
                    values["X"], values["S"], values["peak_mask"], values["node_mask"], conditions
                ) for name, (model, _, _) in loaded.items()}
                for step in args.timesteps:
                    set_seed(args.seed + index * 1_000_003 + step * 1009)
                    t = torch.tensor([step], dtype=torch.long, device=device)
                    noisy = apply_noise(values["A"], schedule.get_alpha_bar_int(t),
                                        transition, values["node_mask"])
                    for name, (model, _, _) in loaded.items():
                        relative_time = t.float() / total_steps
                        output = model.denoise(values["X"], noisy, values["node_mask"],
                                              relative_time, encoded[name])
                        local = encoded[name]["fragment_local"]
                        mask = values["peak_mask"]
                        masked_local = {**local,
                                        "confidence": local["confidence"] * mask.unsqueeze(-1),
                                        "local_active": local["local_active"] * mask.unsqueeze(-1).unsqueeze(-1)}
                        masked = model.fragment_relation_encoder.map_to_parent(
                            masked_local, output["parent_nodes"], values["X"], values["node_mask"])
                        observations[(name, step)].append(_measure(
                            local, output["fragment_graph"], masked, mask, pair, quality))
                evaluated += 1
    finally:
        dataset.close() if hasattr(dataset, "close") else None
    if not evaluated:
        raise ValueError("没有可评估的验证分子")
    metrics = {
        name: {str(step): {key: float(np.mean([row[key] for row in observations[(name, step)]]))
                          for key in observations[(name, step)][0]}
               for step in args.timesteps}
        for name in names
    }
    result = {
        "protocol": "same_noisy_graph_local_bond_scale_and_padding_ablation",
        "seed": args.seed, "molecules": evaluated, "timesteps": args.timesteps,
        "inputs": {"annotation": _file_signature(str(annotation)),
                   "checkpoints": {name: _file_signature(str(path)) for name, path in checkpoints.items()}},
        "metrics": metrics,
        "note": "Each single-spectrum input is padded to max_peaks to emulate training batches. Padding is then zeroed only in a counterfactual projection; model weights are untouched. Prior one-spectrum support scores had no padding, so padding cannot explain their tiny scale. The loss attenuation ratio is sum(local_edge_scores)/max(sum(local_edge_scores), 1e-6), measured on valid peaks without ground-truth edge targets. Validation annotations supply candidate quality for diagnosis only.",
    }
    destination = (args.run_dir / "diagnostics" /
                   f"fragment_local_bond_seed{args.seed}_n{evaluated}.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"碎片投影诊断: {destination}", flush=True)
    for name in names:
        for step in args.timesteps:
            row = metrics[name][str(step)]
            print(f"{name} t={step}: confidence={row['confidence_valid_median']:.3g}, "
                  f"quality={row['candidate_quality_median']:.3g}, "
                  f"support={row['support_all_median']:.3g}, "
                  f"padding mass={row['support_padding_mass_fraction']:.3f}, "
                  f"edge evidence={row['edge_evidence_abs_all_median']:.3g}", flush=True)
            print(f"  local bond: selected p(bond)={row['selected_nonzero_bond_probability_valid_median']:.3e}, "
                  f"all p(bond)={row['all_nonzero_bond_probability_valid_median']:.3e}, "
                  f"selected score q90={row['local_edge_score_valid_q90']:.3e}, "
                  f"weight sum={row['local_bond_weight_sum_valid_median']:.3e}, "
                  f"loss attenuation={row['local_bond_loss_weight_ratio_valid_median']:.3e}, "
                  f"valid-only support={row['support_masked_median']:.3e}", flush=True)


if __name__ == "__main__":
    main()
