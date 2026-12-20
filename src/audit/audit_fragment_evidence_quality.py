"""Audit local fragment bonds, parent-atom mapping, and projected edge support.

This is an inference-only diagnostic. Annotation mappings are used only after
the model forward pass to score predictions; they are never passed as model
inputs. Local-bond metrics condition on the true parent-atom set. Bond
presence uses the aggregate positive-vs-no-bond logit, while bond order is
scored separately among true bonded pairs.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import FEGDiffModel
from src.models.fragment_relation_encoder import _loss_mapping_indices
from src.utils import experiment_signature, load_checkpoint, load_config


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _iter_sample_window(samples, skip_samples: int, max_samples: int):
    """Yield a deterministic annotation-record window with original indices."""
    if skip_samples < 0 or max_samples < 0:
        raise ValueError("sample window values must be non-negative")
    yielded = 0
    for index, sample in enumerate(samples):
        if index < skip_samples:
            continue
        if max_samples and yielded >= max_samples:
            break
        yield index, sample
        yielded += 1


def _binary_metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def _finish_edge_counts(row: dict[str, float]) -> dict[str, float]:
    result = dict(row)
    result["presence"] = _binary_metrics(
        int(row.get("tp", 0)), int(row.get("fp", 0)), int(row.get("fn", 0))
    )
    result["accuracy"] = row.get("correct", 0) / max(row.get("pairs", 0), 1)
    result["bond_type_accuracy_on_true_bonds"] = row.get("type_correct", 0) / max(
        row.get("true_bonds", 0), 1
    )
    return result


def _class_report(confusion: np.ndarray, names: list[str] | None = None) -> dict:
    names = names or ["no_bond", "single", "double", "triple", "aromatic"]
    diagonal = np.diag(confusion).astype(np.float64)
    precision = diagonal / np.maximum(confusion.sum(0), 1)
    recall = diagonal / np.maximum(confusion.sum(1), 1)
    supported = (confusion.sum(0) + confusion.sum(1)) > 0
    return {
        "labels": names,
        "confusion": confusion.astype(np.int64).tolist(),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "support": int(confusion[index].sum()),
            }
            for index, name in enumerate(names)
        },
        "macro_precision": float(precision[supported].mean()) if supported.any() else 0.0,
        "macro_recall": float(recall[supported].mean()) if supported.any() else 0.0,
    }


def _order_report(confusion: np.ndarray) -> dict:
    names = ["single", "double", "triple", "aromatic"]
    diagonal = np.diag(confusion).astype(np.float64)
    precision = diagonal / np.maximum(confusion.sum(0), 1)
    recall = diagonal / np.maximum(confusion.sum(1), 1)
    return {
        "labels": names,
        "confusion": confusion.astype(np.int64).tolist(),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "support": int(confusion[index].sum()),
            }
            for index, name in enumerate(names)
        },
    }


def _value_summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
    }


def _confidence_bin_report(
    scores: np.ndarray,
    true_bond: np.ndarray,
    correct_bond_type: np.ndarray,
) -> list[dict[str, float | int]]:
    """Report bond precision by score quintile for projected positive edges."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    true_bond = np.asarray(true_bond, dtype=bool).reshape(-1)
    correct_bond_type = np.asarray(correct_bond_type, dtype=bool).reshape(-1)
    if not scores.size:
        return []
    order = np.argsort(scores, kind="stable")
    bins = np.array_split(order, min(5, order.size))
    report: list[dict[str, float | int]] = []
    for index, positions in enumerate(bins):
        if not positions.size:
            continue
        positives = true_bond[positions]
        typed = correct_bond_type[positions]
        report.append({
            "quintile_low_to_high": index + 1,
            "count": int(positions.size),
            "mean_score": float(scores[positions].mean()),
            "bond_precision": float(positives.mean()),
            "bond_type_accuracy_given_true_bond": (
                float(typed.sum() / positives.sum()) if positives.any() else 0.0
            ),
            "exact_bond_class_precision": float(typed.mean()),
        })
    return report


def _joint_evidence_bin_report(
    rows: np.ndarray,
    x_edges: tuple[float, ...],
    x_labels: tuple[str, ...],
    y_edges: tuple[float, ...],
    y_labels: tuple[str, ...],
) -> dict:
    """Cross-tab source quality features against projected positive-edge truth.

    Each row is ``x, y, true_bond, correct_bond_type, spectrum_index``.
    Fixed cut points make train and validation reports directly comparable.
    Both pooled-edge and equal-spectrum precision are reported to expose
    domination by spectra with many atoms.
    """
    if rows.size == 0:
        return {"x_bins": list(x_labels), "y_bins": list(y_labels), "cells": []}
    x = rows[:, 0]
    y = rows[:, 1]
    truth = rows[:, 2].astype(bool)
    type_correct = rows[:, 3].astype(bool)
    spectrum_ids = rows[:, 4].astype(np.int64)
    x_bin = np.digitize(x, np.asarray(x_edges[1:-1]), right=False)
    y_bin = np.digitize(y, np.asarray(y_edges[1:-1]), right=False)
    cells = []
    for ix, x_label in enumerate(x_labels):
        for iy, y_label in enumerate(y_labels):
            selected = (x_bin == ix) & (y_bin == iy)
            count = int(selected.sum())
            if count == 0:
                cells.append({
                    "x_bin": x_label, "y_bin": y_label, "count": 0,
                    "bond_precision": None,
                    "bond_type_accuracy_given_true_bond": None,
                    "exact_bond_class_precision": None,
                    "equal_spectrum_bond_precision": None,
                    "spectra_with_edges": 0,
                })
                continue
            selected_truth = truth[selected]
            selected_type = type_correct[selected]
            per_spectrum = []
            selected_ids = spectrum_ids[selected]
            for spectrum_id in np.unique(selected_ids):
                within = selected_ids == spectrum_id
                per_spectrum.append(float(selected_truth[within].mean()))
            cells.append({
                "x_bin": x_label,
                "y_bin": y_label,
                "count": count,
                "bond_precision": float(selected_truth.mean()),
                "bond_type_accuracy_given_true_bond": (
                    float(selected_type.sum() / selected_truth.sum())
                    if selected_truth.any() else None
                ),
                "exact_bond_class_precision": float(selected_type.mean()),
                "equal_spectrum_bond_precision": float(np.mean(per_spectrum)),
                "spectra_with_edges": len(per_spectrum),
            })
    return {
        "x_bins": list(x_labels),
        "y_bins": list(y_labels),
        "cells": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="0 means all annotation records")
    parser.add_argument("--skip-samples", type=int, default=0,
                        help="skip this many annotation records before auditing")
    parser.add_argument("--timestep", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.max_samples < 0 or args.skip_samples < 0:
        parser.error("--max-samples and --skip-samples must be non-negative")

    cfg = load_config(str(args.config.parent), args.config.name)
    # This audit is inference-only. Reuse a Stage 2 checkpoint without asking
    # model.forward() for annotation supervision, which is intentionally
    # required by the fragment_pretrain training path.
    cfg.train.training_stage = "legacy"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FEGDiffModel(cfg, payload["model"]["marginals"], device).to(device)
    load_checkpoint(model, str(args.checkpoint))
    # Read the same confidence ingredients for old checkpoints without enabling
    # or changing their correction path.
    model.projection_reliability_diagnostics = True
    model.eval()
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
    mapping_limit = int(cfg.model.get("loss_max_mappings_per_candidate", 4))
    exclude_precursor = bool(cfg.model.get("fragment_supervision_exclude_precursor", False))

    counters: dict[str, defaultdict[str, float]] = {
        name: defaultdict(float) for name in (
            "local_bonds_given_true_atom_set", "mapping_localization",
            "predicted_membership_on_true_mapping", "projected_global",
            "projected_annotation_covered", "projected_uncovered",
        )
    }
    sample_count = 0
    class_confusions = {
        name: np.zeros((5, 5), dtype=np.int64)
        for name in ("local_bonds_given_true_atom_set", "projected_global",
                     "projected_annotation_covered", "projected_uncovered")
    }
    local_presence_confusion = np.zeros((2, 2), dtype=np.int64)
    local_order_confusion = np.zeros((4, 4), dtype=np.int64)
    local_order_both_positive_confusion = np.zeros((4, 4), dtype=np.int64)
    local_presence_scores: list[np.ndarray] = []
    local_presence_targets: list[np.ndarray] = []
    reliability_values: dict[str, list[np.ndarray]] = defaultdict(list)
    supported_reliability_values: dict[str, list[np.ndarray]] = defaultdict(list)
    predicted_bond_scores: dict[str, list[np.ndarray]] = defaultdict(list)
    predicted_bond_truth: list[np.ndarray] = []
    predicted_bond_type_correct: list[np.ndarray] = []
    joint_reliability_rows: dict[str, list[np.ndarray]] = defaultdict(list)
    learned_trust_all: list[np.ndarray] = []
    learned_trust_supported: list[np.ndarray] = []
    mapped_candidate_count = 0
    collision_mass_sum = 0.0
    unmatched_sum = 0.0
    unassigned_sum = 0.0

    with torch.inference_mode():
        for index, sample in _iter_sample_window(
            dataset.iter_all(), args.skip_samples, args.max_samples
        ):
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
            parent_edges = batch["A"][0, :n, :n].float()
            truth = parent_edges.argmax(-1)
            valid = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
            annotation_pairs = torch.zeros((n, n), dtype=torch.bool, device=device)
            metadata = sample.get("fragment_candidates", [])
            mappings_by_peak = sample.get("candidate_mappings", [])
            local_counts = counters["local_bonds_given_true_atom_set"]
            map_counts = counters["mapping_localization"]
            member_counts = counters["predicted_membership_on_true_mapping"]

            for peak, candidate_groups in enumerate(mappings_by_peak):
                if not candidate_groups:
                    continue
                slot_mass = (
                    graph["choice"][0, peak].float()
                    * graph["confidence"][0, peak].float()
                )
                slot = int(slot_mass.argmax())
                for candidate_index, mappings in enumerate(candidate_groups):
                    meta = (metadata[peak][candidate_index]
                            if peak < len(metadata) and candidate_index < len(metadata[peak])
                            else {})
                    if exclude_precursor and meta.get("candidate_role") == "precursor":
                        continue
                    for mapping_index in _loss_mapping_indices(len(mappings), mapping_limit):
                        atom_ids_list = mappings[mapping_index]
                        if not atom_ids_list or len(atom_ids_list) > graph["local_nodes"].shape[-2]:
                            continue
                        if min(atom_ids_list) < 0 or max(atom_ids_list) >= n:
                            continue
                        atom_ids = np.asarray(atom_ids_list, dtype=np.int64)
                        atom_tensor = torch.as_tensor(atom_ids, device=device, dtype=torch.long)
                        mapped_candidate_count += 1
                        if len(atom_ids) >= 2:
                            annotation_pairs[atom_tensor[:, None], atom_tensor[None, :]] = True

                        # Use the same latent-slot-to-unordered-atom alignment as
                        # training, but restrict the target atom set to the true
                        # annotated fragment. This isolates local bond prediction.
                        scores = graph["mapping_scores"][0, peak, slot, :, atom_tensor]
                        active = graph["local_active"][0, peak, slot].float()
                        scores = scores.detach().float().cpu().numpy()
                        scores += np.log(np.clip(active.detach().cpu().numpy(), 1e-8, 1.0))[:, None]
                        rows, columns = linear_sum_assignment(-scores)
                        parent_ids = atom_ids[columns]

                        # Parent-atom localization: rank each assigned true atom
                        # among all parent atoms using that local row's logits.
                        all_scores = graph["mapping_scores"][0, peak, slot].detach().float()
                        for local_row, parent_id in zip(rows.tolist(), parent_ids.tolist()):
                            row_scores = all_scores[local_row, :n]
                            target_score = row_scores[parent_id]
                            rank = int((row_scores > target_score).sum().item()) + 1
                            map_counts["atoms"] += 1
                            map_counts["rank_sum"] += rank
                            map_counts["top1"] += int(rank == 1)
                            map_counts["top4"] += int(rank <= 4)

                        membership = graph["membership"][0, peak, slot, :n].float()
                        predicted_atoms = membership >= 0.5
                        target_atoms = torch.zeros(n, dtype=torch.bool, device=device)
                        target_atoms[atom_tensor] = True
                        member_counts["tp"] += int((predicted_atoms & target_atoms).sum())
                        member_counts["fp"] += int((predicted_atoms & ~target_atoms).sum())
                        member_counts["fn"] += int((~predicted_atoms & target_atoms).sum())

                        if len(rows) >= 2:
                            row_ids = torch.as_tensor(rows, device=device, dtype=torch.long)
                            parent_ids_t = torch.as_tensor(parent_ids, device=device, dtype=torch.long)
                            left, right = torch.triu_indices(len(rows), len(rows), 1, device=device)
                            local_logits = graph["local_bond_logits"][0, peak, slot]
                            pair_logits = local_logits[row_ids[left], row_ids[right]].float()
                            predicted_bond = pair_logits.argmax(-1)
                            target_bond = parent_edges[parent_ids_t[left], parent_ids_t[right]].argmax(-1)
                            presence_logit = (
                                torch.logsumexp(pair_logits[..., 1:], dim=-1)
                                - pair_logits[..., 0]
                            )
                            local_presence_scores.append(
                                presence_logit.detach().float().cpu().numpy().reshape(-1)
                            )
                            local_presence_targets.append(
                                (target_bond != 0).detach().cpu().numpy().astype(bool).reshape(-1)
                            )
                            positive_pred = presence_logit >= 0
                            positive_true = target_bond != 0
                            local_counts["pairs"] += len(left)
                            local_counts["correct"] += int((predicted_bond == target_bond).sum())
                            local_counts["tp"] += int((positive_pred & positive_true).sum())
                            local_counts["fp"] += int((positive_pred & ~positive_true).sum())
                            local_counts["fn"] += int((~positive_pred & positive_true).sum())
                            local_counts["true_bonds"] += int(positive_true.sum())
                            order_prediction = pair_logits[..., 1:].argmax(-1)
                            local_counts["type_correct"] += int(
                                ((order_prediction == (target_bond - 1)) & positive_true).sum()
                            )
                            presence_encoded = (
                                positive_true.long() * 2 + positive_pred.long()
                            ).detach().cpu().numpy()
                            local_presence_confusion += np.bincount(
                                presence_encoded, minlength=4
                            ).reshape(2, 2)
                            encoded = (target_bond * 5 + predicted_bond).detach().cpu().numpy()
                            class_confusions["local_bonds_given_true_atom_set"] += np.bincount(
                                encoded, minlength=25
                            ).reshape(5, 5)
                            if positive_true.any():
                                order_encoded = (
                                    (target_bond[positive_true] - 1) * 4
                                    + order_prediction[positive_true]
                                ).detach().cpu().numpy()
                                local_order_confusion += np.bincount(
                                    order_encoded, minlength=16
                                ).reshape(4, 4)
                            order_mask = positive_true & (predicted_bond != 0)
                            if order_mask.any():
                                legacy_order_encoded = (
                                    (target_bond[order_mask] - 1) * 4
                                    + (predicted_bond[order_mask] - 1)
                                ).detach().cpu().numpy()
                                local_order_both_positive_confusion += np.bincount(
                                    legacy_order_encoded, minlength=16
                                ).reshape(4, 4)

            support = graph["edge_support"][0, :n, :n, 0].float().clamp_min(0)
            values_by_name: dict[str, torch.Tensor] = {}
            reliability_names = (
                "edge_mapping_confidence", "edge_local_bond_presence_confidence",
                "edge_local_bond_confidence", "edge_local_bond_type_confidence",
                "edge_candidate_margin", "edge_cross_peak_consistency",
                "edge_supporting_peak_count", "edge_independent_peak_count",
            )
            if all(name in graph for name in reliability_names):
                mapping_conf = graph["edge_mapping_confidence"][0, :n, :n, 0].float().clamp(0, 1)
                presence_conf = graph["edge_local_bond_presence_confidence"][0, :n, :n, 0].float().clamp(0, 1)
                local_conf = graph["edge_local_bond_confidence"][0, :n, :n, 0].float().clamp(0, 1)
                type_conf = graph["edge_local_bond_type_confidence"][0, :n, :n, 0].float().clamp(0, 1)
                margin_conf = graph["edge_candidate_margin"][0, :n, :n, 0].float().clamp(0, 1)
                consensus = graph["edge_cross_peak_consistency"][0, :n, :n, 0].float().clamp(0, 1)
                peak_coverage = graph["edge_supporting_peak_count"][0, :n, :n, 0].float().clamp(0, 1)
                independent_peak_count = graph["edge_independent_peak_count"][
                    0, :n, :n, 0
                ].float().clamp_min(0)
                calibrated = (
                    (mapping_conf * local_conf).clamp_min(1e-6).sqrt()
                    * (0.5 + 0.5 * margin_conf)
                    * (0.5 + 0.5 * consensus)
                    * peak_coverage.clamp_min(1e-6).sqrt()
                    * (support > 0).float()
                ).clamp(0, 1)
                values_by_name = {
                    "mapping_confidence": mapping_conf,
                    "local_bond_presence_confidence": presence_conf,
                    "local_bond_confidence": local_conf,
                    "local_bond_type_confidence": type_conf,
                    "candidate_margin": margin_conf,
                    "cross_peak_consistency": consensus,
                    "supporting_peak_coverage": peak_coverage,
                    "effective_independent_peak_count": independent_peak_count,
                    "heuristic_confidence_composite": calibrated,
                }
                for name, values in values_by_name.items():
                    reliability_values[name].append(values[valid].detach().cpu().numpy())
                    supported_reliability_values[name].append(
                        values[valid & (support > 0)].detach().cpu().numpy()
                    )
            coverage_mass = graph.get("edge_coverage_support")
            negative_mass = graph.get("edge_negative_support")
            if coverage_mass is not None:
                coverage_mass = coverage_mass[0, :n, :n, 0].float().clamp_min(0)
                values_by_name["mapped_pair_coverage_mass"] = coverage_mass
                values_by_name["uncovered_pair_indicator"] = (
                    coverage_mass <= 1e-8
                ).float()
                reliability_values["mapped_pair_coverage_mass"].append(
                    coverage_mass[valid].detach().cpu().numpy()
                )
                reliability_values["uncovered_pair_indicator"].append(
                    values_by_name["uncovered_pair_indicator"][valid]
                    .detach().cpu().numpy()
                )
                supported_reliability_values["mapped_pair_coverage_mass"].append(
                    coverage_mass[valid & (coverage_mass > 0)].detach().cpu().numpy()
                )
                supported_reliability_values["uncovered_pair_indicator"].append(
                    values_by_name["uncovered_pair_indicator"][valid & (coverage_mass > 0)]
                    .detach().cpu().numpy()
                )
            if negative_mass is not None:
                negative_mass = negative_mass[0, :n, :n, 0].float().clamp_min(0)
                values_by_name["raw_no_bond_support_mass"] = negative_mass
                reliability_values["raw_no_bond_support_mass"].append(
                    negative_mass[valid].detach().cpu().numpy()
                )
                supported_reliability_values["raw_no_bond_support_mass"].append(
                    negative_mass[valid & (coverage_mass > 0)].detach().cpu().numpy()
                    if coverage_mass is not None else negative_mass[valid].detach().cpu().numpy()
                )
            trust_scale = result.get("correction_trust_scale")
            if trust_scale is not None:
                trust_values = trust_scale[0, :n, :n].float().clamp(0, 2)
                learned_trust_all.append(trust_values[valid].detach().cpu().numpy())
                learned_trust_supported.append(
                    trust_values[valid & (support > 0)].detach().cpu().numpy()
                )
                values_by_name["learned_trust_scale"] = trust_values
            projected_presence = (-torch.expm1(-(support + 1e-6))).clamp(max=1 - 1e-6)
            projected_positive = projected_presence >= 0.5
            target_positive = truth != 0
            edge_type = graph["edge_evidence"][0, :n, :n, 1:].argmax(-1) + 1
            predicted_class = torch.where(
                projected_positive, edge_type, torch.zeros_like(edge_type)
            )
            predicted_bond_region = valid & projected_positive
            predicted_bond_truth.append(
                target_positive[predicted_bond_region].detach().cpu().numpy()
            )
            predicted_bond_type_correct.append(
                ((edge_type == truth) & target_positive)[predicted_bond_region]
                .detach().cpu().numpy()
            )
            for name, values in values_by_name.items():
                predicted_bond_scores[name].append(
                    values[predicted_bond_region].detach().cpu().numpy()
                )
            joint_feature_pairs = {
                "effective_peak_count_x_mapping_confidence": (
                    "effective_independent_peak_count", "mapping_confidence",
                    (0.0, 0.1, 1.0, 3.0, float("inf")),
                    ("<0.1", "0.1–<1", "1–<3", "≥3"),
                    (0.0, 0.25, 0.5, 0.75, 1.0),
                    ("<0.25", "0.25–<0.5", "0.5–<0.75", "≥0.75"),
                ),
                "effective_peak_count_x_candidate_margin": (
                    "effective_independent_peak_count", "candidate_margin",
                    (0.0, 0.1, 1.0, 3.0, float("inf")),
                    ("<0.1", "0.1–<1", "1–<3", "≥3"),
                    (0.0, 0.25, 0.5, 0.75, 1.0),
                    ("<0.25", "0.25–<0.5", "0.5–<0.75", "≥0.75"),
                ),
                "effective_peak_count_x_cross_peak_consistency": (
                    "effective_independent_peak_count", "cross_peak_consistency",
                    (0.0, 0.1, 1.0, 3.0, float("inf")),
                    ("<0.1", "0.1–<1", "1–<3", "≥3"),
                    (0.0, 0.25, 0.5, 0.75, 1.0),
                    ("<0.25", "0.25–<0.5", "0.5–<0.75", "≥0.75"),
                ),
            }
            if predicted_bond_region.any():
                true_values = target_positive[predicted_bond_region].detach().cpu().numpy()
                type_values = (
                    (edge_type == truth)[predicted_bond_region]
                    .detach().cpu().numpy()
                )
                for report_name, (
                    x_name, y_name, x_edges, x_labels, y_edges, y_labels
                ) in joint_feature_pairs.items():
                    if x_name not in values_by_name or y_name not in values_by_name:
                        continue
                    x_values = values_by_name[x_name][predicted_bond_region].detach().cpu().numpy()
                    y_values = values_by_name[y_name][predicted_bond_region].detach().cpu().numpy()
                    spectrum_values = np.full(x_values.shape, index, dtype=np.int64)
                    joint_reliability_rows[report_name].append(np.column_stack((
                        x_values, y_values, true_values, type_values, spectrum_values
                    )))
            regions = {
                "projected_global": valid,
                "projected_annotation_covered": valid & annotation_pairs,
                "projected_uncovered": valid & ~annotation_pairs,
            }
            for name, region in regions.items():
                row = counters[name]
                pred = projected_positive[region]
                actual = target_positive[region]
                row["pairs"] += int(region.sum())
                row["tp"] += int((pred & actual).sum())
                row["fp"] += int((pred & ~actual).sum())
                row["fn"] += int((~pred & actual).sum())
                row["correct"] += int((pred == actual).sum())
                row["true_bonds"] += int(actual.sum())
                row["type_correct"] += int(
                    ((edge_type[region] == truth[region]) & actual & pred).sum()
                )
                encoded = (truth[region] * 5 + predicted_class[region]).detach().cpu().numpy()
                class_confusions[name] += np.bincount(encoded, minlength=25).reshape(5, 5)

            collision_mass_sum += float(graph["mapping_collision_mass"].item())
            unmatched_sum += float(graph["mapping_unmatched_fraction"].item())
            unassigned_sum += float(graph["mapping_unassigned_fraction"].item())
            sample_count += 1

    output = {
        "protocol": (
            "Inference-only validation audit. Annotations are not passed into the model. "
            "Local bond prediction is scored after restricting alignment to each true mapped atom set; "
            "mapping localization is scored by rank among all parent atoms."
        ),
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "annotations": str(args.annotations),
        "experiment": experiment_signature(cfg),
        "seed": args.seed,
        "timestep": args.timestep,
        "sample_start_index": args.skip_samples,
        "sample_stop_index": args.skip_samples + sample_count,
        "samples": sample_count,
        "annotated_mapping_count": mapped_candidate_count,
        "mapping_collision_mass_mean": collision_mass_sum / max(sample_count, 1),
        "mapping_unmatched_fraction_mean": unmatched_sum / max(sample_count, 1),
        "mapping_unassigned_fraction_mean": unassigned_sum / max(sample_count, 1),
        "metrics": {},
    }
    output["metrics"]["bond_class_labels"] = [
        "no_bond", "single", "double", "triple", "aromatic"
    ]
    for name, row in counters.items():
        if name == "mapping_localization":
            output["metrics"][name] = {
                "aligned_local_atoms": int(row["atoms"]),
                "mean_rank": row["rank_sum"] / max(row["atoms"], 1),
                "top1": row["top1"] / max(row["atoms"], 1),
                "top4": row["top4"] / max(row["atoms"], 1),
            }
        elif name == "predicted_membership_on_true_mapping":
            output["metrics"][name] = _binary_metrics(
                int(row["tp"]), int(row["fp"]), int(row["fn"])
            ) | {"tp": int(row["tp"]), "fp": int(row["fp"]), "fn": int(row["fn"])}
        else:
            output["metrics"][name] = _finish_edge_counts(row)
        if name in class_confusions:
            output["metrics"][name]["five_class"] = _class_report(
                class_confusions[name]
            )
    output["metrics"]["local_bonds_given_true_atom_set"]["presence_binary"] = {
        **_class_report(local_presence_confusion, ["no_bond", "bond"]),
        "decision": "logsumexp(bond_order_logits) - no_bond_logit >= 0",
    }
    output["metrics"]["local_bonds_given_true_atom_set"]["bond_order_given_true_bond"] = {
        **_order_report(local_order_confusion),
        "decision": "argmax over four bond-order logits, evaluated on true bonded pairs",
    }
    output["metrics"]["local_bonds_given_true_atom_set"]["bond_order_conditional_on_both_positive_legacy"] = {
        **_order_report(local_order_both_positive_confusion),
        "decision": "legacy five-class argmax, evaluated only when both target and prediction are bonded",
    }
    if local_presence_scores:
        presence_scores = np.concatenate(local_presence_scores)
        presence_targets = np.concatenate(local_presence_targets)
        threshold_rows = []
        for threshold in (-4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
            predicted = presence_scores >= threshold
            tp = int(np.count_nonzero(predicted & presence_targets))
            fp = int(np.count_nonzero(predicted & ~presence_targets))
            fn = int(np.count_nonzero(~predicted & presence_targets))
            threshold_rows.append({"logit_threshold": threshold, **_binary_metrics(tp, fp, fn)})
        output["metrics"]["local_bonds_given_true_atom_set"][
            "presence_threshold_sweep_diagnostic_only"
        ] = {
            "note": "Thresholds are reported for diagnosis on this validation slice; no threshold is selected for test evaluation.",
            "pairs": int(presence_scores.size),
            "thresholds": threshold_rows,
        }
    if reliability_values:
        output["metrics"]["projection_reliability"] = {
            "heuristic_confidence_composite_definition_not_used_as_a_multiplier": (
                "sqrt(mapping_confidence*local_bond_confidence) * "
                "(0.5+0.5*candidate_margin) * (0.5+0.5*cross_peak_consistency) * "
                "sqrt(supporting_peak_coverage), set to zero without positive projected support"
            ),
            "all_valid_pairs": {
                name: _value_summary(np.concatenate(values))
                for name, values in reliability_values.items()
            },
            "pairs_with_positive_support": {
                name: _value_summary(np.concatenate(values))
                for name, values in supported_reliability_values.items()
            },
            "learned_trust_scale": {
                "all_valid_pairs": _value_summary(np.concatenate(learned_trust_all)),
                "pairs_with_positive_support": _value_summary(
                    np.concatenate(learned_trust_supported)
                ),
            },
            "predicted_positive_edge_precision_by_confidence_quintile": {
                name: _confidence_bin_report(
                    np.concatenate(scores),
                    np.concatenate(predicted_bond_truth),
                    np.concatenate(predicted_bond_type_correct),
                )
                for name, scores in predicted_bond_scores.items()
                if scores
            },
            "predicted_positive_edge_joint_evidence_strata_fixed_bins": {
                name: _joint_evidence_bin_report(
                    np.concatenate(rows),
                    (0.0, 0.1, 1.0, 3.0, float("inf")),
                    ("<0.1", "0.1–<1", "1–<3", "≥3"),
                    (0.0, 0.25, 0.5, 0.75, 1.0),
                    ("<0.25", "0.25–<0.5", "0.5–<0.75", "≥0.75"),
                )
                for name, rows in joint_reliability_rows.items()
                if rows
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "samples": sample_count,
        "annotated_mappings": mapped_candidate_count,
        "mapping": output["metrics"]["mapping_localization"],
        "local_bonds_given_true_atom_set": output["metrics"]["local_bonds_given_true_atom_set"],
        "projected_annotation_covered": output["metrics"]["projected_annotation_covered"],
        "projected_uncovered": output["metrics"]["projected_uncovered"],
    }))


if __name__ == "__main__":
    main()
