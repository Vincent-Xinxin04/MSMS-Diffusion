"""Measure full fragment-to-parent atom-set mapping without annotation inputs.

The model forward pass is annotation-blind. Annotation candidate atom sets are
used only afterward to score selected-slot and any-slot mapping predictions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

def _injective_assignment(scores: np.ndarray, unmatched_score: float) -> np.ndarray:
    """Return a row-wise MAP assignment with a private unmatched column per row."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("scores must have shape [local_atoms, parent_atoms]")
    row_count, parent_count = scores.shape
    result = np.full(row_count, -1, dtype=np.int64)
    if row_count == 0 or parent_count == 0:
        return result
    augmented = np.full((row_count, parent_count + row_count), unmatched_score)
    augmented[:, :parent_count] = scores
    rows, columns = linear_sum_assignment(-augmented)
    assigned = columns < parent_count
    result[rows[assigned]] = columns[assigned]
    return result


def _set_metrics(predicted: set[int], target: set[int]) -> dict[str, float]:
    true_positive = len(predicted & target)
    precision = true_positive / max(len(predicted), 1)
    recall = true_positive / max(len(target), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact": float(predicted == target),
    }


def _empty_totals() -> dict[str, float]:
    return {
        "candidate_count": 0.0,
        "precision_sum": 0.0,
        "recall_sum": 0.0,
        "f1_sum": 0.0,
        "exact_sum": 0.0,
    }


def _add(totals: dict[str, float], metrics: dict[str, float]) -> None:
    totals["candidate_count"] += 1
    totals["precision_sum"] += metrics["precision"]
    totals["recall_sum"] += metrics["recall"]
    totals["f1_sum"] += metrics["f1"]
    totals["exact_sum"] += metrics["exact"]


def _finish(totals: dict[str, float]) -> dict[str, float | int]:
    count = int(totals["candidate_count"])
    return {
        "candidate_count": count,
        "mean_precision": totals["precision_sum"] / max(count, 1),
        "mean_recall": totals["recall_sum"] / max(count, 1),
        "mean_f1": totals["f1_sum"] / max(count, 1),
        "exact_rate": totals["exact_sum"] / max(count, 1),
    }


def _valid_mappings(mappings, local_count: int, parent_count: int) -> list[set[int]]:
    output = []
    for mapping in mappings:
        if not mapping or len(mapping) > local_count:
            continue
        atoms = {int(atom) for atom in mapping}
        if len(atoms) != len(mapping) or min(atoms) < 0 or max(atoms) >= parent_count:
            continue
        output.append(atoms)
    return output


def _best_for_slot(predicted: set[int], targets: list[set[int]]) -> dict[str, float]:
    if not targets:
        raise ValueError("at least one target mapping is required")
    return max(
        (_set_metrics(predicted, target) for target in targets),
        key=lambda row: (row["f1"], row["exact"], row["recall"], row["precision"]),
    )


def _selected_and_any(
    predictions_by_slot: list[set[int]],
    selected_slot: int,
    targets: list[set[int]],
) -> tuple[dict[str, float], dict[str, float]]:
    selected = _best_for_slot(predictions_by_slot[selected_slot], targets)
    any_slot = max(
        (_best_for_slot(prediction, targets) for prediction in predictions_by_slot),
        key=lambda row: (row["f1"], row["exact"], row["recall"], row["precision"]),
    )
    return selected, any_slot


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def main() -> None:
    from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
    from src.diffusion.diffusion_utils import apply_noise
    from src.diffusion.noise_schedule import build_edge_transition
    from src.models.diffusion_model import FEGDiffModel
    from src.utils import experiment_signature, load_checkpoint, load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--timestep", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--active-threshold", type=float, default=0.5)
    parser.add_argument("--unmatched-scores", nargs="+", type=float)
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if not 0 < args.active_threshold < 1:
        parser.error("--active-threshold must be in (0, 1)")

    cfg = load_config(str(args.config.parent), args.config.name)
    cfg.train.training_stage = "legacy"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FEGDiffModel(cfg, payload["model"]["marginals"], device).to(device)
    load_checkpoint(model, str(args.checkpoint))
    model.eval()
    encoder = model.fragment_relation_encoder
    total_steps = int(cfg.model.timesteps)
    if not 1 <= args.timestep <= total_steps:
        parser.error(f"--timestep must be within [1, {total_steps}]")
    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), total_steps, model.marginals
    )
    dataset = FEGDiffAnnotationDataset(
        str(args.annotations), list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types),
        max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        shuffle=False, retain_unannotated=True,
        kekulize_aromatic_bonds=bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
    )
    exclude_precursor = bool(cfg.model.get("fragment_supervision_exclude_precursor", False))
    unmatched_scores = (
        [float(value) for value in args.unmatched_scores]
        if args.unmatched_scores else [float(encoder.mapping_unmatched_bias)]
    )
    if len(set(unmatched_scores)) != len(unmatched_scores):
        parser.error("--unmatched-scores must contain unique values")
    unmatched_method_names = {
        value: f"injective_unmatched_{value:g}" for value in unmatched_scores
    }
    method_names = ("independent_top1", *unmatched_method_names.values())
    totals = {
        method: {scope: _empty_totals() for scope in ("selected_slot", "any_slot")}
        for method in method_names
    }
    selected_independent_assignments = 0
    selected_independent_duplicate_excess = 0
    selected_injective_unmatched = {value: 0 for value in unmatched_scores}
    selected_injective_active_rows = {value: 0 for value in unmatched_scores}
    selected_entropy_sum = 0.0
    selected_entropy_rows = 0
    any_entropy_sum = 0.0
    any_entropy_rows = 0
    sample_count = 0
    candidate_group_count = 0
    eligible_peak_count = 0

    with torch.inference_mode():
        for index, sample in enumerate(dataset.iter_all()):
            if sample_count >= args.max_samples:
                break
            batch = _move(collate_fegdif_batch([sample]), device)
            n = int(batch["num_atoms"][0])
            t = torch.tensor([args.timestep], device=device)
            torch.manual_seed(args.seed + index * 503 + args.timestep)
            noisy = apply_noise(
                batch["A"], schedule.get_alpha_bar_int(t), transition,
                batch["node_mask"],
            )
            result = model(
                batch["X"], noisy, batch["S"], batch["peak_mask"],
                batch["node_mask"], t.float() / total_steps,
                conditions=batch["conditions"], supervision=None,
            )
            graph = result["fragment_graph"]
            peak_maps = sample.get("candidate_mappings", [])
            metadata = sample.get("fragment_candidates", [])
            indices = graph["mapping_indices"][0].detach().cpu().numpy()
            weights = graph["mapping_weights"][0].detach().float().cpu().numpy()
            scores = graph["mapping_scores"][0, :, :, :, :n].detach().float().cpu().numpy()
            active = graph["local_active"][0].detach().float().cpu().numpy()
            choices = graph["choice"][0].detach().float().cpu().numpy()
            confidence = graph["confidence"][0].detach().float().cpu().numpy()
            parent_mask = batch["node_mask"][0, :n].detach().cpu().numpy().astype(bool)
            valid_parent_ids = np.flatnonzero(parent_mask)
            if not len(valid_parent_ids):
                sample_count += 1
                continue
            temperature = float(encoder.mapping_temperature)

            for peak, candidate_groups in enumerate(peak_maps):
                if not candidate_groups:
                    continue
                slot_count, local_count = active[peak].shape
                selected_slot = int(np.argmax(choices[peak] * confidence[peak]))
                predicted_by_method = {method: [] for method in method_names}
                active_rows_by_slot = []
                independent_duplicate_counts = []
                injective_unmatched_counts = []
                normalized_entropies = []
                for slot in range(slot_count):
                    active_rows = np.flatnonzero(active[peak, slot] >= args.active_threshold)
                    active_rows_by_slot.append(active_rows)
                    if active_rows.size:
                        row_weights = weights[peak, slot, active_rows]
                        top_positions = row_weights.argmax(-1)
                        parent_ids = indices[peak, slot, active_rows]
                        parent_ids = parent_ids[np.arange(len(active_rows)), top_positions]
                        independent_ids = [
                            int(parent) for parent in parent_ids if int(parent) in set(valid_parent_ids)
                        ]
                        predicted_by_method["independent_top1"].append(set(independent_ids))
                        independent_duplicate_counts.append(
                            len(independent_ids) - len(set(independent_ids))
                        )

                        row_scores = scores[peak, slot, active_rows][:, valid_parent_ids] / temperature
                        for unmatched_score in unmatched_scores:
                            assignment = _injective_assignment(row_scores, unmatched_score)
                            mapped = [
                                int(valid_parent_ids[parent])
                                for parent in assignment if parent >= 0
                            ]
                            method = unmatched_method_names[unmatched_score]
                            predicted_by_method[method].append(set(mapped))
                            if slot == selected_slot:
                                selected_injective_active_rows[unmatched_score] += int(active_rows.size)
                                selected_injective_unmatched[unmatched_score] += int(
                                    (assignment < 0).sum()
                                )

                        valid_scores = scores[peak, slot, active_rows][:, valid_parent_ids]
                        shifted = valid_scores - valid_scores.max(axis=-1, keepdims=True)
                        probabilities = np.exp(shifted)
                        probabilities /= np.maximum(probabilities.sum(axis=-1, keepdims=True), 1e-12)
                        entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-12))).sum(-1)
                        normalized = entropy / max(np.log(len(valid_parent_ids)), 1e-12)
                        normalized_entropies.append(normalized)
                        if slot == selected_slot:
                            selected_entropy_sum += float(normalized.sum())
                            selected_entropy_rows += int(normalized.size)
                    else:
                        predicted_by_method["independent_top1"].append(set())
                        for method in unmatched_method_names.values():
                            predicted_by_method[method].append(set())
                        independent_duplicate_counts.append(0)
                        normalized_entropies.append(np.zeros(0, dtype=np.float64))
                if independent_duplicate_counts:
                    selected_independent_duplicate_excess += independent_duplicate_counts[selected_slot]
                    selected_independent_assignments += int(active_rows_by_slot[selected_slot].size)
                for entropy_values in normalized_entropies:
                    any_entropy_sum += float(entropy_values.sum())
                    any_entropy_rows += int(entropy_values.size)

                valid_candidate_count = 0
                for candidate_index, mappings in enumerate(candidate_groups):
                    meta = (
                        metadata[peak][candidate_index]
                        if peak < len(metadata) and candidate_index < len(metadata[peak])
                        else {}
                    )
                    if exclude_precursor and meta.get("candidate_role") == "precursor":
                        continue
                    targets = _valid_mappings(mappings, local_count, n)
                    if not targets:
                        continue
                    candidate_group_count += 1
                    valid_candidate_count += 1
                    for method in method_names:
                        selected, any_slot = _selected_and_any(
                            predicted_by_method[method], selected_slot, targets
                        )
                        _add(totals[method]["selected_slot"], selected)
                        _add(totals[method]["any_slot"], any_slot)
                eligible_peak_count += int(valid_candidate_count > 0)
            sample_count += 1

    output = {
        "protocol": (
            "Inference-only mapping audit. The model forward pass receives no annotations. "
            "Afterward, predicted parent atom sets are compared with each candidate's alternative "
            "annotated atom sets. Selected slot is argmax(choice * confidence). Any-slot is an oracle "
            "upper bound. Local-active threshold is fixed and reported."
        ),
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "annotations": str(args.annotations),
        "experiment": experiment_signature(cfg),
        "seed": args.seed,
        "timestep": args.timestep,
        "max_samples": args.max_samples,
        "samples": sample_count,
        "eligible_peak_candidate_groups": candidate_group_count,
        "peaks_with_candidates": eligible_peak_count,
        "local_active_threshold": args.active_threshold,
        "selected_slot_rule": "argmax(choice * confidence)",
        "injective_unmatched_scores": unmatched_scores,
        "mapping_temperature": temperature,
        "selected_independent_assignment_rows": selected_independent_assignments,
        "selected_independent_duplicate_excess": selected_independent_duplicate_excess,
        "selected_independent_duplicate_rate": (
            selected_independent_duplicate_excess / max(selected_independent_assignments, 1)
        ),
        "selected_injective_unmatched_by_score": {
            f"{score:g}": {
                "active_rows": selected_injective_active_rows[score],
                "unmatched_rows": selected_injective_unmatched[score],
                "unmatched_fraction": (
                    selected_injective_unmatched[score]
                    / max(selected_injective_active_rows[score], 1)
                ),
            }
            for score in unmatched_scores
        },
        "selected_mapping_entropy_normalized_mean": (
            selected_entropy_sum / max(selected_entropy_rows, 1)
        ),
        "all_slot_mapping_entropy_normalized_mean": (
            any_entropy_sum / max(any_entropy_rows, 1)
        ),
        "metrics": {
            method: {scope: _finish(row) for scope, row in scopes.items()}
            for method, scopes in totals.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "samples": sample_count,
        "eligible_peak_candidate_groups": candidate_group_count,
        "metrics": output["metrics"],
        "selected_independent_duplicate_rate": output["selected_independent_duplicate_rate"],
        "selected_injective_unmatched_by_score": output["selected_injective_unmatched_by_score"],
        "selected_mapping_entropy_normalized_mean": output["selected_mapping_entropy_normalized_mean"],
    }))


if __name__ == "__main__":
    main()
