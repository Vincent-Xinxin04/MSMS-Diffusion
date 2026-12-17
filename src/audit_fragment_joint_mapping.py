"""Measure full fragment-to-parent atom-set mapping without annotation inputs.

The model forward pass is annotation-blind. Annotation candidate atom sets are
used only afterward to score selected-slot and any-slot mapping predictions.
"""
from __future__ import annotations

import argparse
import heapq
import itertools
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


def _partial_sinkhorn_assignment_logits(
    scores: np.ndarray,
    activity: np.ndarray,
    unmatched_bias: float,
    temperature: float,
    iterations: int,
) -> np.ndarray:
    """Reproduce partial-Sinkhorn row logits, including its learned null option."""
    scores = np.asarray(scores, dtype=np.float64)
    activity = np.asarray(activity, dtype=np.float64).reshape(-1)
    if scores.ndim != 2 or scores.shape[0] != activity.size:
        raise ValueError("scores/activity must have shapes [local,parent] and [local]")
    if temperature <= 0 or iterations < 1:
        raise ValueError("temperature and iterations must be positive")
    logits = scores / float(temperature)
    dual = np.zeros(scores.shape[1], dtype=np.float64)
    dustbin = np.full((scores.shape[0], 1), float(unmatched_bias))
    for _ in range(iterations):
        augmented = np.concatenate([logits - dual[None, :], dustbin], axis=-1)
        shifted = augmented - augmented.max(axis=-1, keepdims=True)
        probability = np.exp(shifted)
        probability /= np.maximum(probability.sum(axis=-1, keepdims=True), 1e-12)
        occupancy = (probability[:, :-1] * activity[:, None]).sum(axis=0)
        dual += np.log(np.maximum(occupancy, 1.0))
    return np.concatenate([logits - dual[None, :], dustbin], axis=-1)


def _top_k_injective_assignments(
    scores: np.ndarray, unmatched_score: float, k: int
) -> list[tuple[np.ndarray, float, float]]:
    """Return top-k injective assignments and weights conditional on that set.

    Murty partitioning enumerates assignments in descending score order. Each
    local atom has a private unmatched column. Returned weights normalize only
    over the enumerated top-k solutions, so they are not a calibrated posterior
    over every possible assignment.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("scores must have shape [local_atoms, parent_atoms]")
    if k < 1:
        raise ValueError("k must be positive")
    row_count, parent_count = scores.shape
    if row_count == 0:
        empty = np.zeros(0, dtype=np.int64)
        return [(empty, 0.0, 1.0)]

    # Append one private unmatched column per local row.
    augmented = np.full((row_count, parent_count + row_count), -np.inf)
    augmented[:, :parent_count] = scores
    for row in range(row_count):
        augmented[row, parent_count + row] = float(unmatched_score)

    def solve(fixed: dict[int, int], forbidden: set[tuple[int, int]]):
        from scipy.optimize import linear_sum_assignment

        constrained = augmented.copy()
        for row, column in forbidden:
            constrained[row, column] = -np.inf
        for row, column in fixed.items():
            constrained[row, :] = -np.inf
            constrained[row, column] = augmented[row, column]
        # Fixed columns cannot be consumed by any other row.
        for fixed_row, fixed_column in fixed.items():
            for row in range(row_count):
                if row != fixed_row:
                    constrained[row, fixed_column] = -np.inf
        finite = np.isfinite(constrained)
        if np.any(~finite.any(axis=1)):
            return None
        safe = np.where(finite, constrained, -1e15)
        rows, columns = linear_sum_assignment(-safe)
        if len(rows) != row_count or not finite[rows, columns].all():
            return None
        assignment = np.empty(row_count, dtype=np.int64)
        assignment[rows] = columns
        value = float(augmented[rows, columns].sum())
        return value, assignment

    root = solve({}, set())
    if root is None:
        return []
    serial = itertools.count()
    heap = [(-root[0], next(serial), 0, {}, set(), root[1])]
    seen_solutions: set[tuple[int, ...]] = set()
    solutions: list[tuple[np.ndarray, float]] = []
    while heap and len(solutions) < k:
        neg_value, _, start, fixed, forbidden, columns = heapq.heappop(heap)
        key = tuple(int(value) for value in columns)
        if key in seen_solutions:
            continue
        seen_solutions.add(key)
        mapped = np.where(columns < parent_count, columns, -1).astype(np.int64)
        solutions.append((mapped, -neg_value))

        prefix = dict(fixed)
        for split_row in range(start, row_count):
            child_forbidden = set(forbidden)
            child_forbidden.add((split_row, int(columns[split_row])))
            child = solve(prefix, child_forbidden)
            if child is not None:
                child_value, child_columns = child
                heapq.heappush(
                    heap,
                    (-child_value, next(serial), split_row,
                     dict(prefix), child_forbidden, child_columns),
                )
            prefix[split_row] = int(columns[split_row])

    if not solutions:
        return []
    log_scores = np.asarray([score for _, score in solutions], dtype=np.float64)
    probabilities = np.exp(log_scores - log_scores.max())
    probabilities /= probabilities.sum()
    return [
        (assignment, float(score), float(probability))
        for (assignment, score), probability in zip(solutions, probabilities)
    ]


def _top_k_bond_aware_assignments(
    unary_scores: np.ndarray,
    unmatched_score: float,
    active_local_ids: np.ndarray,
    local_edge_index: np.ndarray,
    local_edge_probabilities: np.ndarray,
    parent_bond_probabilities: np.ndarray,
    compatibility_weight: float,
    k: int = 4,
    beam_width: int = 64,
    parent_candidate_count: int = 12,
) -> list[tuple[np.ndarray, float, float]]:
    """Beam-search injective assignments with local/parent bond agreement.

    Unary scores are mapping-head logits divided by mapping temperature.
    Pairwise compatibility is the log overlap of the predicted local bond and
    the Base clean-graph bond distribution, centered at uniform overlap and
    normalized by the number of possible partners per local atom. The beam is
    approximate and returned weights are conditional on its top-k results.
    """
    unary_scores = np.asarray(unary_scores, dtype=np.float64)
    active_local_ids = np.asarray(active_local_ids, dtype=np.int64)
    local_edge_index = np.asarray(local_edge_index, dtype=np.int64)
    local_edge_probabilities = np.asarray(local_edge_probabilities, dtype=np.float64)
    parent_bond_probabilities = np.asarray(parent_bond_probabilities, dtype=np.float64)
    if unary_scores.ndim != 2:
        raise ValueError("unary_scores must have shape [active_local_atoms, parent_atoms]")
    if unary_scores.shape[0] != len(active_local_ids):
        raise ValueError("active_local_ids must match unary score rows")
    if local_edge_index.shape != (len(local_edge_probabilities), 2):
        raise ValueError("local edge indices and probabilities must align")
    if parent_bond_probabilities.ndim != 3 or (
        parent_bond_probabilities.shape[0] != parent_bond_probabilities.shape[1]
    ):
        raise ValueError("parent bond probabilities must have shape [parent,parent,bond]")
    if unary_scores.shape[1] != parent_bond_probabilities.shape[0]:
        raise ValueError("unary and parent bond matrices must share parent dimension")
    if k < 1 or beam_width < 1 or parent_candidate_count < 1:
        raise ValueError("k, beam_width and parent_candidate_count must be positive")
    if compatibility_weight < 0:
        raise ValueError("compatibility_weight must be non-negative")
    row_count, parent_count = unary_scores.shape
    if row_count == 0:
        return [(np.zeros(0, dtype=np.int64), 0.0, 1.0)]

    local_to_row = {int(local_id): row for row, local_id in enumerate(active_local_ids)}
    pair_probabilities = {}
    local_degree = np.zeros(row_count, dtype=np.int64)
    uniform_log_overlap = -np.log(max(parent_bond_probabilities.shape[-1], 1))
    for edge, probability in zip(local_edge_index, local_edge_probabilities):
        left, right = int(edge[0]), int(edge[1])
        if left not in local_to_row or right not in local_to_row:
            continue
        left_row, right_row = local_to_row[left], local_to_row[right]
        if left_row == right_row:
            continue
        key = tuple(sorted((left_row, right_row)))
        normalized = np.maximum(probability, 0)
        normalized /= max(float(normalized.sum()), 1e-12)
        pair_probabilities[key] = normalized
        local_degree[left_row] += 1
        local_degree[right_row] += 1

    candidate_count = min(parent_count, int(parent_candidate_count))
    row_candidates = [
        np.argsort(unary_scores[row])[-candidate_count:][::-1]
        for row in range(row_count)
    ]
    pair_compatibility = {}
    for (left_row, right_row), local_probability in pair_probabilities.items():
        left_parent = row_candidates[left_row]
        right_parent = row_candidates[right_row]
        parent_pairs = 0.5 * (
            parent_bond_probabilities[
                left_parent[:, None], right_parent[None, :]
            ]
            + parent_bond_probabilities[
                right_parent[None, :], left_parent[:, None]
            ]
        )
        parent_pairs = np.maximum(parent_pairs, 1e-12)
        parent_pairs /= np.maximum(parent_pairs.sum(-1, keepdims=True), 1e-12)
        overlap = np.einsum("ijd,d->ij", parent_pairs, local_probability)
        pair_compatibility[(left_row, right_row)] = (
            np.log(np.maximum(overlap, 1e-12)) - uniform_log_overlap
        ) / max(row_count - 1, 1)
    order = sorted(range(row_count), key=lambda row: (-local_degree[row], row))
    # Each beam state stores candidate positions indexed by active-row order.
    beam = [(0.0, tuple([-2] * row_count))]
    for row in order:
        expanded = []
        for score, partial in beam:
            used = {
                int(row_candidates[other_row][candidate_position])
                for other_row, candidate_position in enumerate(partial)
                if candidate_position >= 0
            }
            candidate_positions = [
                position for position, parent in enumerate(row_candidates[row])
                if int(parent) not in used
            ]
            candidate_positions.append(-1)
            for candidate_position in candidate_positions:
                parent = (
                    -1 if candidate_position < 0
                    else int(row_candidates[row][candidate_position])
                )
                increment = float(
                    unmatched_score if parent < 0 else unary_scores[row, parent]
                )
                if parent >= 0 and compatibility_weight > 0:
                    for other_row, other_position in enumerate(partial):
                        if other_position < 0:
                            continue
                        left_row, right_row = sorted((row, other_row))
                        pair_values = pair_compatibility.get((left_row, right_row))
                        if pair_values is None:
                            continue
                        if row < other_row:
                            compatibility = pair_values[candidate_position, other_position]
                        else:
                            compatibility = pair_values[other_position, candidate_position]
                        increment += float(compatibility_weight) * float(compatibility)
                completed = list(partial)
                completed[row] = candidate_position
                expanded.append((score + increment, tuple(completed)))
        expanded.sort(key=lambda item: item[0], reverse=True)
        beam = expanded[:beam_width]

    beam.sort(key=lambda item: item[0], reverse=True)
    beam = beam[:k]
    if not beam:
        return []
    scores = np.asarray([score for score, _ in beam], dtype=np.float64)
    weights = np.exp(scores - scores.max())
    weights /= max(float(weights.sum()), 1e-12)
    mapped_solutions = []
    for (_, candidate_positions), score, weight in zip(beam, scores, weights):
        assignment = np.asarray([
            -1 if position < 0 else row_candidates[row][position]
            for row, position in enumerate(candidate_positions)
        ], dtype=np.int64)
        mapped_solutions.append((assignment, float(score), float(weight)))
    return [
        (assignment, score, weight)
        for assignment, score, weight in mapped_solutions
    ]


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


def _binary_calibration_summary(
    probabilities: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    bins: int = 10,
) -> dict[str, float | int]:
    """Summarize dustbin probability calibration at a fixed 0.5 decision point."""
    probability = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    if probability.shape != target.shape:
        raise ValueError("probabilities and labels must have identical shapes")
    if probability.size == 0:
        return {
            "count": 0, "positive_fraction": 0.0, "mean_probability": 0.0,
            "brier": 0.0, "log_loss": 0.0, "ece": 0.0,
            "threshold": 0.5, "precision": 0.0, "recall": 0.0,
            "f1": 0.0,
        }
    probability = np.clip(probability, 1e-7, 1 - 1e-7)
    target_float = target.astype(np.float64)
    prediction = probability >= 0.5
    positive = target.astype(bool)
    tp = int(np.logical_and(prediction, positive).sum())
    fp = int(np.logical_and(prediction, ~positive).sum())
    fn = int(np.logical_and(~prediction, positive).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    ece = 0.0
    bin_ids = np.minimum((probability * bins).astype(np.int64), bins - 1)
    for bin_id in range(bins):
        selected = bin_ids == bin_id
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(probability[selected].mean())
                - float(target_float[selected].mean())
            )
    return {
        "count": int(probability.size),
        "positive_fraction": float(target_float.mean()),
        "mean_probability": float(probability.mean()),
        "brier": float(np.square(probability - target_float).mean()),
        "log_loss": float(-(
            target_float * np.log(probability)
            + (1 - target_float) * np.log1p(-probability)
        ).mean()),
        "ece": float(ece),
        "threshold": 0.5,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / max(precision + recall, 1e-12)),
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


def _expected_joint_metrics(
    hypotheses: list[tuple[np.ndarray, float, float]], targets: list[set[int]]
) -> dict[str, float]:
    """Compute annotation metrics under the conditional top-k hypothesis set."""
    if not hypotheses:
        return {name: 0.0 for name in (
            "precision", "recall", "f1", "exact", "top1_weight",
            "effective_hypotheses", "unique_parent_sets",
        )}
    metrics = [
        _best_for_slot(
            {int(parent) for parent in assignment if int(parent) >= 0}, targets
        )
        for assignment, _, _ in hypotheses
    ]
    weights = np.asarray([probability for _, _, probability in hypotheses], dtype=np.float64)
    weights /= max(float(weights.sum()), 1e-12)
    result = {
        key: float(sum(weight * row[key] for weight, row in zip(weights, metrics)))
        for key in ("precision", "recall", "f1", "exact")
    }
    entropy = -float(np.sum(weights * np.log(np.maximum(weights, 1e-12))))
    parent_sets = {
        tuple(sorted(int(parent) for parent in assignment if int(parent) >= 0))
        for assignment, _, _ in hypotheses
    }
    result.update({
        "top1_weight": float(weights[0]),
        "effective_hypotheses": float(np.exp(entropy)),
        "unique_parent_sets": float(len(parent_sets)),
    })
    return result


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
    parser.add_argument(
        "--mapping-unmatched-bias", type=float,
        help="override the partial-Sinkhorn dustbin logit for calibration audits",
    )
    parser.add_argument("--unmatched-scores", nargs="+", type=float)
    parser.add_argument(
        "--joint-top-k", type=int, default=4,
        help="number of whole injective mapping hypotheses to audit per slot",
    )
    parser.add_argument(
        "--bond-compatibility-weights", nargs="+", type=float, default=[],
        help="optional local-bond/Base-graph compatibility weights for beam audit",
    )
    parser.add_argument("--bond-beam-width", type=int, default=64)
    parser.add_argument("--bond-parent-candidates", type=int, default=12)
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.joint_top_k < 1:
        parser.error("--joint-top-k must be positive")
    if args.bond_beam_width < args.joint_top_k:
        parser.error("--bond-beam-width must be at least --joint-top-k")
    if args.bond_parent_candidates < 1:
        parser.error("--bond-parent-candidates must be positive")
    if any(value < 0 for value in args.bond_compatibility_weights):
        parser.error("bond compatibility weights must be non-negative")
    if len(set(args.bond_compatibility_weights)) != len(args.bond_compatibility_weights):
        parser.error("bond compatibility weights must be unique")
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
    if args.mapping_unmatched_bias is not None:
        encoder.mapping_unmatched_bias = float(args.mapping_unmatched_bias)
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
    method_names = (
        "independent_top1", "partial_sinkhorn_argmax",
        "partial_sinkhorn_global_map",
        *unmatched_method_names.values(),
    )
    totals = {
        method: {scope: _empty_totals() for scope in ("selected_slot", "any_slot")}
        for method in method_names
    }
    joint_totals = {
        value: {
            scope: {name: 0.0 for name in (
                "candidate_groups", "precision", "recall", "f1", "exact",
                "top1_weight", "effective_hypotheses", "unique_parent_sets",
            )}
            for scope in ("selected_slot", "any_slot")
        }
        for value in unmatched_scores
    }
    bond_aware_totals = {
        (unmatched_score, compatibility_weight): {
            scope: {name: 0.0 for name in (
                "candidate_groups", "precision", "recall", "f1", "exact",
                "top1_weight", "effective_hypotheses", "unique_parent_sets",
            )}
            for scope in ("selected_slot", "any_slot")
        }
        for unmatched_score in unmatched_scores
        for compatibility_weight in args.bond_compatibility_weights
    }
    selected_independent_assignments = 0
    selected_independent_duplicate_excess = 0
    selected_injective_unmatched = {value: 0 for value in unmatched_scores}
    selected_injective_active_rows = {value: 0 for value in unmatched_scores}
    selected_partial_active_rows = 0
    selected_partial_unmatched_rows = 0
    selected_partial_duplicate_excess = 0
    selected_global_unmatched_rows = 0
    selected_global_active_rows = 0
    selected_entropy_sum = 0.0
    selected_entropy_rows = 0
    any_entropy_sum = 0.0
    any_entropy_rows = 0
    selected_dustbin_probabilities: list[float] = []
    selected_dustbin_labels: list[int] = []
    candidate_balanced_dustbin_briers: list[float] = []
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
            parent_bond_probabilities = (
                result["base_probs"][0].detach().float().cpu().numpy()
            )
            local_edge_indices = graph["local_edge_index"][0].detach().cpu().numpy()
            local_edge_probabilities = (
                graph["local_edge_prob"][0].detach().float().cpu().numpy()
            )
            peak_maps = sample.get("candidate_mappings", [])
            metadata = sample.get("fragment_candidates", [])
            indices = graph["mapping_indices"][0].detach().cpu().numpy()
            weights = graph["mapping_weights"][0].detach().float().cpu().numpy()
            dustbin_probability = graph.get("mapping_dustbin_probability")
            dustbin_probability = (
                dustbin_probability[0].detach().float().cpu().numpy()
                if dustbin_probability is not None else None
            )
            capacity_removed_probability = graph.get(
                "mapping_capacity_removed_probability"
            )
            capacity_removed_probability = (
                capacity_removed_probability[0].detach().float().cpu().numpy()
                if capacity_removed_probability is not None else None
            )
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
                joint_hypotheses_by_score = {
                    value: [] for value in unmatched_scores
                }
                bond_hypotheses_by_config = {
                    (unmatched_score, compatibility_weight): []
                    for unmatched_score in unmatched_scores
                    for compatibility_weight in args.bond_compatibility_weights
                }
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
                        if dustbin_probability is not None:
                            explicit_unmatched = dustbin_probability[peak, slot, active_rows]
                            if capacity_removed_probability is not None:
                                explicit_unmatched = explicit_unmatched + (
                                    capacity_removed_probability[peak, slot, active_rows]
                                )
                            selected_parent_weights = row_weights.max(-1)
                            partial_ids = [
                                int(parent)
                                for parent, mass, null_mass in zip(
                                    parent_ids, selected_parent_weights, explicit_unmatched
                                )
                                if int(parent) in set(valid_parent_ids)
                                and float(mass) > float(null_mass)
                            ]
                            predicted_by_method["partial_sinkhorn_argmax"].append(
                                set(partial_ids)
                            )
                            if slot == selected_slot:
                                selected_partial_active_rows += int(active_rows.size)
                                selected_partial_unmatched_rows += int(
                                    active_rows.size - len(partial_ids)
                                )
                                selected_partial_duplicate_excess += (
                                    len(partial_ids) - len(set(partial_ids))
                                )
                        else:
                            predicted_by_method["partial_sinkhorn_argmax"].append(
                                set(independent_ids)
                            )
                        augmented_logits = _partial_sinkhorn_assignment_logits(
                            scores[peak, slot], active[peak, slot],
                            float(encoder.mapping_unmatched_bias), temperature,
                            int(encoder.mapping_sinkhorn_iterations),
                        )
                        global_local_assignment = _injective_assignment(
                            augmented_logits[active_rows][:, valid_parent_ids],
                            float(encoder.mapping_unmatched_bias),
                        )
                        global_parent_ids = [
                            int(valid_parent_ids[parent])
                            for parent in global_local_assignment if parent >= 0
                        ]
                        predicted_by_method["partial_sinkhorn_global_map"].append(
                            set(global_parent_ids)
                        )
                        if slot == selected_slot:
                            selected_global_active_rows += int(active_rows.size)
                            selected_global_unmatched_rows += int(
                                (global_local_assignment < 0).sum()
                            )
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
                            local_hypotheses = _top_k_injective_assignments(
                                row_scores, unmatched_score, args.joint_top_k
                            )
                            mapped_hypotheses = []
                            for local_assignment, log_score, probability in local_hypotheses:
                                parent_assignment = np.where(
                                    local_assignment >= 0,
                                    valid_parent_ids[np.maximum(local_assignment, 0)],
                                    -1,
                                ).astype(np.int64)
                                mapped_hypotheses.append(
                                    (parent_assignment, log_score, probability)
                                )
                            joint_hypotheses_by_score[unmatched_score].append(
                                mapped_hypotheses
                            )
                            valid_parent_bonds = parent_bond_probabilities[
                                valid_parent_ids[:, None],
                                valid_parent_ids[None, :],
                            ]
                            for compatibility_weight in args.bond_compatibility_weights:
                                bond_hypotheses = _top_k_bond_aware_assignments(
                                    row_scores,
                                    unmatched_score,
                                    active_rows,
                                    local_edge_indices[peak, slot],
                                    local_edge_probabilities[peak, slot],
                                    valid_parent_bonds,
                                    compatibility_weight,
                                    k=args.joint_top_k,
                                    beam_width=args.bond_beam_width,
                                    parent_candidate_count=args.bond_parent_candidates,
                                )
                                mapped_bond_hypotheses = []
                                for local_assignment, log_score, probability in bond_hypotheses:
                                    parent_assignment = np.where(
                                        local_assignment >= 0,
                                        valid_parent_ids[np.maximum(local_assignment, 0)],
                                        -1,
                                    ).astype(np.int64)
                                    mapped_bond_hypotheses.append(
                                        (parent_assignment, log_score, probability)
                                    )
                                bond_hypotheses_by_config[
                                    (unmatched_score, compatibility_weight)
                                ].append(mapped_bond_hypotheses)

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
                        predicted_by_method["partial_sinkhorn_argmax"].append(set())
                        predicted_by_method["partial_sinkhorn_global_map"].append(set())
                        for method in unmatched_method_names.values():
                            predicted_by_method[method].append(set())
                        independent_duplicate_counts.append(0)
                        normalized_entropies.append(np.zeros(0, dtype=np.float64))
                        for unmatched_score in unmatched_scores:
                            joint_hypotheses_by_score[unmatched_score].append(
                                [(np.zeros(0, dtype=np.int64), 0.0, 1.0)]
                            )
                            for compatibility_weight in args.bond_compatibility_weights:
                                bond_hypotheses_by_config[
                                    (unmatched_score, compatibility_weight)
                                ].append([(np.zeros(0, dtype=np.int64), 0.0, 1.0)])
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
                    if dustbin_probability is not None:
                        candidate_briers = []
                        row_activity = np.clip(
                            active[peak, selected_slot], 1e-8, 1.0
                        )
                        for target_atoms in targets:
                            target_parent_ids = np.asarray(
                                sorted(target_atoms), dtype=np.int64
                            )
                            if target_parent_ids.size > local_count:
                                continue
                            alignment_scores = (
                                scores[peak, selected_slot][:, target_parent_ids]
                                + np.log(row_activity)[:, None]
                            )
                            matched_rows, _ = linear_sum_assignment(-alignment_scores)
                            labels = np.ones(local_count, dtype=np.int64)
                            labels[matched_rows] = 0
                            probabilities = dustbin_probability[
                                peak, selected_slot, :local_count
                            ]
                            selected_dustbin_probabilities.extend(
                                probabilities.tolist()
                            )
                            selected_dustbin_labels.extend(labels.tolist())
                            has_matched = bool(np.any(labels == 0))
                            has_unmatched = bool(np.any(labels == 1))
                            if has_matched and has_unmatched:
                                matched_brier = np.square(
                                    probabilities[labels == 0]
                                ).mean()
                                unmatched_brier = np.square(
                                    probabilities[labels == 1] - 1.0
                                ).mean()
                                candidate_briers.append(
                                    0.5 * (matched_brier + unmatched_brier)
                                )
                            else:
                                candidate_briers.append(
                                    float(np.square(probabilities - labels).mean())
                                )
                        if candidate_briers:
                            candidate_balanced_dustbin_briers.append(
                                float(np.mean(candidate_briers))
                            )
                    candidate_group_count += 1
                    valid_candidate_count += 1
                    for method in method_names:
                        selected, any_slot = _selected_and_any(
                            predicted_by_method[method], selected_slot, targets
                        )
                        _add(totals[method]["selected_slot"], selected)
                        _add(totals[method]["any_slot"], any_slot)
                    for unmatched_score in unmatched_scores:
                        per_slot_expected = [
                            _expected_joint_metrics(hypotheses, targets)
                            for hypotheses in joint_hypotheses_by_score[unmatched_score]
                        ]
                        selected_expected = per_slot_expected[selected_slot]
                        any_expected = max(
                            per_slot_expected,
                            key=lambda row: (
                                row["f1"], row["exact"], row["recall"], row["precision"]
                            ),
                        )
                        for scope, row in (
                            ("selected_slot", selected_expected),
                            ("any_slot", any_expected),
                        ):
                            aggregate = joint_totals[unmatched_score][scope]
                            aggregate["candidate_groups"] += 1
                            for key in (
                                "precision", "recall", "f1", "exact", "top1_weight",
                                "effective_hypotheses", "unique_parent_sets",
                            ):
                                aggregate[key] += row[key]
                    for config_key, slot_hypotheses in bond_hypotheses_by_config.items():
                        per_slot_expected = [
                            _expected_joint_metrics(hypotheses, targets)
                            for hypotheses in slot_hypotheses
                        ]
                        selected_expected = per_slot_expected[selected_slot]
                        any_expected = max(
                            per_slot_expected,
                            key=lambda row: (
                                row["f1"], row["exact"], row["recall"], row["precision"]
                            ),
                        )
                        for scope, row in (
                            ("selected_slot", selected_expected),
                            ("any_slot", any_expected),
                        ):
                            aggregate = bond_aware_totals[config_key][scope]
                            aggregate["candidate_groups"] += 1
                            for key in (
                                "precision", "recall", "f1", "exact", "top1_weight",
                                "effective_hypotheses", "unique_parent_sets",
                            ):
                                aggregate[key] += row[key]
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
        "joint_mapping_top_k": args.joint_top_k,
        "joint_assignment_metrics_conditional_on_top_k": {
            f"{score:g}": {
                scope: {
                    "candidate_groups": int(aggregate["candidate_groups"]),
                    "mean_metrics": {
                        key: value / max(aggregate["candidate_groups"], 1)
                        for key, value in aggregate.items()
                        if key != "candidate_groups"
                    },
                }
                for scope, aggregate in scopes.items()
            }
            for score, scopes in joint_totals.items()
        },
        "bond_aware_assignment_metrics_conditional_on_beam": {
            f"unmatched={unmatched_score:g}|compatibility={compatibility_weight:g}": {
                scope: {
                    "candidate_groups": int(aggregate["candidate_groups"]),
                    "mean_metrics": {
                        key: value / max(aggregate["candidate_groups"], 1)
                        for key, value in aggregate.items()
                        if key != "candidate_groups"
                    },
                }
                for scope, aggregate in scopes.items()
            }
            for (unmatched_score, compatibility_weight), scopes
            in bond_aware_totals.items()
        },
        "bond_aware_beam_protocol": {
            "algorithm": "beam search with unary mapping score and pairwise local/Base bond log-overlap",
            "beam_width": args.bond_beam_width,
            "parent_candidates_per_local_atom": args.bond_parent_candidates,
            "compatibility_weights": args.bond_compatibility_weights,
            "posterior_note": "weights normalize only over returned top-k hypotheses; not calibrated",
        },
        "mapping_temperature": temperature,
        "mapping_unmatched_bias": float(encoder.mapping_unmatched_bias),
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
        "selected_partial_sinkhorn_argmax": {
            "active_rows": selected_partial_active_rows,
            "unmatched_rows": selected_partial_unmatched_rows,
            "unmatched_fraction": (
                selected_partial_unmatched_rows / max(selected_partial_active_rows, 1)
            ),
            "duplicate_excess": selected_partial_duplicate_excess,
        },
        "selected_partial_sinkhorn_global_map": {
            "active_rows": selected_global_active_rows,
            "unmatched_rows": selected_global_unmatched_rows,
            "unmatched_fraction": (
                selected_global_unmatched_rows / max(selected_global_active_rows, 1)
            ),
        },
        "selected_mapping_entropy_normalized_mean": (
            selected_entropy_sum / max(selected_entropy_rows, 1)
        ),
        "all_slot_mapping_entropy_normalized_mean": (
            any_entropy_sum / max(any_entropy_rows, 1)
        ),
        "selected_slot_dustbin_calibration": _binary_calibration_summary(
            selected_dustbin_probabilities, selected_dustbin_labels
        ),
        "selected_slot_candidate_balanced_dustbin_brier": {
            "candidate_mappings": len(candidate_balanced_dustbin_briers),
            "mean": float(np.mean(candidate_balanced_dustbin_briers))
            if candidate_balanced_dustbin_briers else 0.0,
        },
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
