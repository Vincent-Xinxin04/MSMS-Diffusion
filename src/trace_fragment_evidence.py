"""Trace fragment evidence from peak tokens to parent-edge logits.

This diagnostic samples a handful of validation spectra. Reference structures
and annotation candidates are read only for post-hoc context and are never
passed to the model or sampler.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from src.diffusion.noise_schedule import build_edge_transition
from src.datasets.condition_vocab import FORMULA_ELEMENTS
from src.models.diffusion_model import FEGDiffModel
from src.models.fragment_relation_encoder import FragmentRelationEncoder
from src.analysis.rdkit_functions import graph_to_mol_with_diagnostics
from rdkit import Chem, rdBase
from src.metrics.molecular_metrics import smiles_inchikey
from src.sample import (
    _apply_bond_presence_logit_bias, _sample_edges_with_uniforms,
    collate_inference, load_inference_samples, repeat_encoded_condition,
    repeat_inference_batch, sample_molecules,
)
from src.analysis.rdkit_functions import matches_formula
from src.utils import get_device, load_checkpoint, load_config, set_seed


RELATION_NAMES = FragmentRelationEncoder.relation_names
BOND_NAMES = ("no_bond", "single", "double", "triple", "aromatic")


def _array(value: torch.Tensor) -> np.ndarray:
    return value.detach().float().cpu().numpy()


def _annotation_index(path: str) -> list[dict]:
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _nearest_annotation(peak: dict, annotations: list[dict]) -> dict | None:
    mz = float(peak[0])
    candidates = [row for row in annotations if row.get("mz") is not None]
    if not candidates:
        return None
    match = min(candidates, key=lambda row: abs(float(row["mz"]) - mz))
    return match if abs(float(match["mz"]) - mz) <= max(2e-5, mz * 2e-6) else None


def _candidate_context(annotation: dict | None) -> dict:
    if not annotation:
        return {"annotation_match": False}
    candidates = annotation.get("candidates") or []
    return {
        "annotation_match": True,
        "annotation_mz": annotation.get("mz"),
        "annotation_status": annotation.get("status"),
        "annotation_candidate_count": len(candidates),
        "candidate_hypotheses": [
            {
                "formula": c.get("ion_formula"),
                "product_formula": c.get("candidate_product_formula"),
                "tier": c.get("candidate_evidence_tier"),
                "event": c.get("chemical_event_type"),
                "role": c.get("candidate_role"),
                "mass_error_ppm": c.get("mass_error_ppm"),
                "strict_ppm": c.get("is_strict_ppm_compatible"),
                "verified_structure": c.get("is_verified_fragment_structure"),
                "topology_compatible": c.get("is_topology_compatible"),
                "complete_occurrences": c.get("candidate_occurrences_complete"),
                "occurrences_truncated": c.get("occurrences_truncated"),
                "occurrence_count": c.get("occurrence_count_found"),
                "rank_is_probability": c.get("candidate_rank_is_probability"),
            }
            for c in candidates[:5]
        ],
    }


def _local_peak_summary(local: dict, sample: dict, annotations: list[dict],
                        atom_types: list[str]) -> list[dict]:
    choice = _array(local["choice"][0]).reshape(-1)
    confidence = _array(local["confidence"][0])
    active = _array(local["local_active"][0])
    atom_probs = _array(local["local_atom_probs"][0])
    edge_prob = _array(local["local_edge_prob"][0])
    edge_index = local["local_edge_index"][0].detach().cpu().numpy()
    formulas = _array(local["fragment_formula_counts"][0])
    rel = _array(local["relations"][0])
    result = []
    for k, peak in enumerate(sample["S"]):
        annotation = _nearest_annotation(peak, annotations)
        slots = []
        for slot in range(choice.reshape(-1, confidence.shape[-1]).shape[-1]):
            slot_choice = float(np.exp(choice.reshape(-1, confidence.shape[-1])[k, slot]))
            conf = float(confidence[k, slot])
            node_activity = active[k, slot]
            node_ids = np.flatnonzero(node_activity >= 0.5)
            if not len(node_ids):
                continue
            node_rows = []
            for node_id in node_ids:
                atom_id = int(atom_probs[k, slot, node_id].argmax())
                node_rows.append({
                    "local_atom": int(node_id),
                    "predicted_element_index": atom_id,
                    "predicted_element": atom_types[atom_id] if atom_id < len(atom_types) else str(atom_id),
                    "active_probability": round(float(node_activity[node_id]), 4),
                })
            edge_rows = []
            for e, pair in enumerate(edge_index[k, slot]):
                u, v = int(pair[0]), int(pair[1])
                if u >= active.shape[-1] or v >= active.shape[-1]:
                    continue
                bond_mass = float(edge_prob[k, slot, e, 1:].sum())
                if bond_mass < 0.25:
                    continue
                bond_id = int(edge_prob[k, slot, e].argmax())
                edge_rows.append({
                    "local_atoms": [u, v],
                    "bond_type": BOND_NAMES[bond_id] if bond_id < len(BOND_NAMES) else bond_id,
                    "bond_probability": round(bond_mass, 4),
                })
            edge_rows.sort(key=lambda row: row["bond_probability"], reverse=True)
            slots.append({
                "slot": slot,
                "choice_probability": round(slot_choice, 4),
                "confidence": round(conf, 4),
                "expected_atom_count": round(float(node_activity.sum()), 3),
                "predicted_formula_counts": {
                    element: round(float(formulas[k, slot, element_index]), 3)
                    for element_index, element in enumerate(FORMULA_ELEMENTS)
                },
                "active_atoms": node_rows[:16],
                "top_local_bonds": edge_rows[:8],
            })
        relations = []
        for relation_id, relation_name in enumerate(RELATION_NAMES):
            if k >= rel.shape[0]:
                continue
            partners = [
                (float(rel[k, other, relation_id]), other)
                for other in range(rel.shape[1]) if other != k
            ]
            for probability, other in sorted(partners, reverse=True)[:2]:
                other_annotation = _nearest_annotation(sample["S"][other], annotations)
                relations.append({
                    "relation": relation_name,
                    "other_peak_index": other,
                    "other_mz": float(sample["S"][other][0]),
                    "probability": round(probability, 4),
                    "other_annotation_status": (
                        other_annotation.get("status") if other_annotation else None
                    ),
                })
        result.append({
            "peak_index_in_model_input": k,
            "mz": float(peak[0]),
            "normalized_intensity": float(peak[1]),
            **_candidate_context(annotation),
            "predicted_peak_relations_top2_per_type": relations,
            "local_fragment_slots": slots,
        })
    return result


def _edge_source_map(
    fragment: dict, signed_evidence_enabled: bool = False
) -> dict[tuple[int, int], list[dict]]:
    """Reconstruct positive, negative, and coverage mass by peak/slot/map pair."""
    indices = fragment.get("edge_mapping_indices", fragment["mapping_indices"])[
        0
    ].detach().cpu().numpy()
    weights = _array(fragment.get("edge_mapping_weights", fragment["mapping_weights"])[0])
    active = _array(fragment["local_active"][0])
    edge_index = fragment["local_edge_index"][0].detach().cpu().numpy()
    edge_prob = _array(fragment["local_edge_prob"][0])
    choice = np.exp(_array(fragment["choice"][0]))
    confidence = _array(fragment["confidence"][0])
    peak_mask = fragment["peak_mask"][0].detach().cpu().numpy().astype(float)
    gate = fragment.get("peak_evidence_weight")
    gate_values = np.ones_like(peak_mask) if gate is None else _array(gate[0])
    projected_slot_weight = fragment.get("edge_projection_slot_weight")
    if projected_slot_weight is None:
        slot_weight = choice * confidence * peak_mask[:, None] * gate_values[:, None]
    else:
        slot_weight = _array(projected_slot_weight[0])
    source_values: dict[tuple[int, int], dict[tuple[int, int, int, int, int], dict]] = defaultdict(dict)
    for k in range(indices.shape[0]):
        for s in range(indices.shape[1]):
            scale = float(slot_weight[k, s])
            if scale <= 1e-8:
                continue
            for e, (u, v) in enumerate(edge_index[k, s]):
                u, v = int(u), int(v)
                positive_probability = float(edge_prob[k, s, e, 1:].sum())
                negative_probability = float(edge_prob[k, s, e, 0])
                au, av = float(active[k, s, u]), float(active[k, s, v])
                for a in range(indices.shape[-1]):
                    iu = int(indices[k, s, u, a])
                    wu = float(weights[k, s, u, a])
                    for b in range(indices.shape[-1]):
                        iv = int(indices[k, s, v, b])
                        if iu == iv:
                            continue
                        coverage = scale * au * av * wu * float(weights[k, s, v, b])
                        positive = coverage * positive_probability
                        negative = coverage * negative_probability
                        if coverage <= 1e-9:
                            continue
                        parent_pair = (min(iu, iv), max(iu, iv))
                        source_key = (k, s, e, a, b)
                        source_values[parent_pair][source_key] = {
                            "peak_index_in_model_input": k,
                            "slot": s,
                            "local_atoms": [u, v],
                            "mapping_candidate_positions": [a, b],
                            "mapped_parent_atoms": [iu, iv],
                            "endpoint_mapping_weights": [wu, float(weights[k, s, v, b])],
                            "local_bond_probabilities": [
                                round(float(x), 4) for x in edge_prob[k, s, e]
                            ],
                            "support_contribution": positive,
                            "negative_support_contribution": negative,
                            "coverage_contribution": coverage,
                            "negative_support_active_in_corrector": bool(
                                signed_evidence_enabled
                            ),
                        }
    result = {}
    for parent_pair, source_rows in source_values.items():
        rows = []
        rows.extend(source_rows.values())
        result[parent_pair] = sorted(
            rows, key=lambda row: row["coverage_contribution"], reverse=True
        )[:6]
    return result


def _step_summary(output: dict, step: int, model: FEGDiffModel,
                  before: torch.Tensor, after: torch.Tensor) -> dict:
    graph = output["fragment_graph"]
    support = _array(graph["edge_support"][0, :, :, 0])
    coverage_support = _array(graph.get(
        "edge_coverage_support", graph["edge_support"]
    )[0, :, :, 0])
    negative_support = _array(graph.get(
        "edge_negative_support", graph["edge_support"] * 0
    )[0, :, :, 0])
    evidence = _array(graph["edge_evidence"][0])
    base = _array(output["base_probs"][0])
    guided = _array(output["guided_probs"][0])
    correction = _array(output["edge_correction"][0])
    raw_base_logits = _array(output["base_logits"][0])
    guided_logits = _array(output["guided_logits"][0])
    before_classes = before[0].argmax(-1).detach().cpu().numpy()
    after_classes = after[0].argmax(-1).detach().cpu().numpy()
    n = support.shape[0]
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    valid_support = support[upper]
    supported = support > 0
    covered = coverage_support > 1e-8
    base_presence = 1.0 - base[..., 0]
    guided_presence = 1.0 - guided[..., 0]
    eps = 1e-8
    base_log_probs = np.log(np.maximum(base, 1e-30))
    base_odds = np.logaddexp.reduce(base_log_probs[..., 1:], axis=-1) - base_log_probs[..., 0]
    guided_odds = (
        np.logaddexp.reduce(guided_logits[..., 1:], axis=-1) - guided_logits[..., 0]
    )
    odds_delta = guided_odds - base_odds
    delta_values = odds_delta[upper]
    s_values = support[upper]
    c_values = coverage_support[upper]
    corr_values = correction[upper]
    items = []
    source_map = _edge_source_map(
        graph,
        signed_evidence_enabled=bool(
            model.cfg.get("signed_fragment_evidence_enabled", False)
        ),
    )
    for i, j in zip(*np.where(upper)):
        bond_evidence = evidence[i, j, 1:]
        bond_total = float(bond_evidence.sum())
        top_bond = int(np.argmax(bond_evidence)) + 1 if bond_total > 0 else 0
        items.append({
            "parent_atoms": [int(i), int(j)],
            "support": float(support[i, j]),
            "negative_support": float(negative_support[i, j]),
            "coverage_support": float(coverage_support[i, j]),
            "fragment_bond_distribution": [round(float(x), 4) for x in evidence[i, j]],
            "top_fragment_bond": BOND_NAMES[top_bond] if top_bond < len(BOND_NAMES) else top_bond,
            "base_raw_logits": [float(x) for x in raw_base_logits[i, j]],
            "guided_logits": [float(x) for x in guided_logits[i, j]],
            "base_valence_projected_probabilities": [float(x) for x in base[i, j]],
            "guided_probabilities": [float(x) for x in guided[i, j]],
            "base_bond_probability": float(base_presence[i, j]),
            "guided_bond_probability": float(guided_presence[i, j]),
            "effective_bond_log_odds_shift": float(odds_delta[i, j]),
            "raw_corrector_delta": [float(x) for x in correction[i, j]],
            "current_noisy_edge_class": int(before_classes[i, j]),
            "next_sampled_edge_class": int(after_classes[i, j]),
            "top_evidence_sources": source_map.get((int(i), int(j)), []),
        })
    top_support = sorted(items, key=lambda row: row["support"], reverse=True)[:12]
    top_shift = sorted(items, key=lambda row: abs(row["effective_bond_log_odds_shift"]), reverse=True)[:12]
    unsupported_shift = sorted(
        (row for row in items if row["coverage_support"] <= 1e-8),
        key=lambda row: abs(row["effective_bond_log_odds_shift"]), reverse=True,
    )[:8]
    gate = graph.get("peak_evidence_weight")
    gate_summary = None if gate is None else [round(float(x), 4) for x in _array(gate[0])]
    mapping = graph["mapping_weights"][0]
    mapping_indices = graph["mapping_indices"][0]
    mapping_prob = _array(mapping)
    mapping_idx = mapping_indices.detach().cpu().numpy()
    local_active = _array(graph["local_active"][0])
    collisions = 0
    active_nodes = 0
    entropies = []
    for k in range(local_active.shape[0]):
        for s in range(local_active.shape[1]):
            active_ids = np.flatnonzero(local_active[k, s] >= 0.5)
            if not len(active_ids):
                continue
            active_nodes += len(active_ids)
            argmax_parent = mapping_idx[k, s, active_ids, mapping_prob[k, s, active_ids].argmax(-1)]
            collisions += len(active_ids) - len(set(int(x) for x in argmax_parent))
            probs = mapping_prob[k, s, active_ids]
            entropies.extend((-np.sum(probs * np.log(np.maximum(probs, eps)), axis=-1) / math.log(max(probs.shape[-1], 2))).tolist())
    edge_mapping = graph.get("edge_mapping_weights", graph["mapping_weights"])[0]
    edge_mapping_indices = graph.get(
        "edge_mapping_indices", graph["mapping_indices"]
    )[0]
    edge_mapping_prob = _array(edge_mapping)
    edge_mapping_idx = edge_mapping_indices.detach().cpu().numpy()
    edge_projection_collisions = 0
    for k in range(local_active.shape[0]):
        for s in range(local_active.shape[1]):
            active_ids = np.flatnonzero(local_active[k, s] >= 0.5)
            if not len(active_ids):
                continue
            best_positions = edge_mapping_prob[k, s, active_ids].argmax(-1)
            assigned_parent = edge_mapping_idx[k, s, active_ids, best_positions]
            edge_projection_collisions += len(active_ids) - len(
                set(int(x) for x in assigned_parent)
            )
    mapping_mass_summary = {}
    for field in (
        "mapping_unassigned_probability", "mapping_dustbin_probability",
        "mapping_capacity_removed_probability", "mapping_topk_pruned_probability",
    ):
        values = graph.get(field)
        if values is not None:
            values_array = _array(values[0])
            valid_values = values_array[local_active > 0]
            mapping_mass_summary[field] = float(valid_values.mean()) if valid_values.size else 0.0
    return {
        "step": int(step),
        "normalized_time": float(step / int(model.cfg.timesteps)),
        "peak_time_gate_weights": gate_summary,
        "supported_parent_pairs": int(np.count_nonzero(upper & supported)),
        "covered_parent_pairs": int(np.count_nonzero(upper & covered)),
        "uncovered_parent_pairs": int(np.count_nonzero(upper & ~covered)),
        "all_valid_parent_pairs": int(upper.sum()),
        "support_quantiles": [float(x) for x in np.quantile(valid_support, [0, 0.5, 0.9, 0.99, 1])],
        "mean_abs_effective_bond_log_odds_shift_supported": float(np.mean(np.abs(delta_values[s_values > 0])) if np.any(s_values > 0) else 0),
        "mean_abs_effective_bond_log_odds_shift_unsupported": float(np.mean(np.abs(delta_values[s_values <= 0])) if np.any(s_values <= 0) else 0),
        "mean_abs_effective_bond_log_odds_shift_covered": float(np.mean(np.abs(delta_values[c_values > 1e-8])) if np.any(c_values > 1e-8) else 0),
        "mean_abs_effective_bond_log_odds_shift_uncovered": float(np.mean(np.abs(delta_values[c_values <= 1e-8])) if np.any(c_values <= 1e-8) else 0),
        "raw_corrector_delta_abs_mean_by_bond_class": [float(x) for x in np.mean(np.abs(corr_values), axis=0)],
        "mapping_argmax_collisions_among_active_local_atoms": int(collisions),
        "edge_projection_mapping_argmax_collisions": int(edge_projection_collisions),
        "active_local_atoms_counted": int(active_nodes),
        "mean_mapping_entropy_normalized": float(np.mean(entropies) if entropies else 0),
        "mapping_mass_summary_over_active_local_atoms": mapping_mass_summary,
        "top_supported_parent_pairs": top_support,
        "top_logit_shift_parent_pairs": top_shift,
        "top_unsupported_pairs_by_logit_shift": unsupported_shift,
        "top_uncovered_pairs_by_logit_shift": unsupported_shift,
    }


def _select_batch(value, row: int, batch_size: int):
    if isinstance(value, torch.Tensor):
        return value[row:row + 1] if value.ndim and value.shape[0] == batch_size else value
    if isinstance(value, dict):
        return {key: _select_batch(item, row, batch_size) for key, item in value.items()}
    return value


def _replay_terminal_selection(
    edges: torch.Tensor,
    probabilities: torch.Tensor,
    node_mask: torch.Tensor,
    atom_features: torch.Tensor,
    atom_types: list[str],
    formula: str,
    candidate_index: int,
    attempts: int,
    uniforms: torch.Tensor,
    require_connected: bool,
) -> tuple[Chem.Mol | None, dict, int]:
    """Replay the same terminal resampling and acceptance rules as src.sample."""
    atom_count = int(node_mask[candidate_index].sum())

    def acceptable(molecule: Chem.Mol | None) -> bool:
        if molecule is None or not matches_formula(molecule, formula):
            return False
        return (not require_connected
                or len(Chem.GetMolFrags(molecule)) == 1)

    with rdBase.BlockLogs():
        molecule, diagnostic = graph_to_mol_with_diagnostics(
            atom_features[candidate_index, :atom_count],
            edges[candidate_index, :atom_count, :atom_count],
            atom_types, target_formula=formula,
        )
    attempts_used = 1
    if acceptable(molecule):
        return molecule, diagnostic, attempts_used

    for attempt in range(1, attempts):
        alternative = _sample_edges_with_uniforms(
            probabilities[candidate_index:candidate_index + 1],
            node_mask[candidate_index:candidate_index + 1],
            uniforms[candidate_index:candidate_index + 1, attempt],
        )[0]
        with rdBase.BlockLogs():
            other_molecule, other_diagnostic = graph_to_mol_with_diagnostics(
                atom_features[candidate_index, :atom_count],
                alternative[:atom_count, :atom_count],
                atom_types, target_formula=formula,
            )
        attempts_used = attempt + 1
        if acceptable(other_molecule):
            return other_molecule, other_diagnostic, attempts_used
        if molecule is None and other_molecule is not None:
            molecule, diagnostic = other_molecule, other_diagnostic
    return molecule, diagnostic, attempts_used


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--indices", nargs="+", type=int, required=True,
                        help="zero-based positions in load_inference_samples output")
    parser.add_argument("--candidate-indices", nargs="+", type=int, required=True,
                        help="raw candidate rows to trace, aligned with --indices")
    parser.add_argument("--expected-smiles", nargs="+", required=True,
                        help="previously saved raw-candidate SMILES, used only after sampling to verify replay")
    parser.add_argument("--candidate-budget", type=int, default=100)
    parser.add_argument("--final-step-attempts", type=int, default=32)
    parser.add_argument("--bond-presence-logit-bias", type=float, default=0.0)
    parser.add_argument("--require-connected", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--joint-fragment-mapping", action="store_true",
                        help="match the paired greedy joint-mapping inference arm")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_config(str(config_path.parent), config_path.name)
    cfg.model.joint_fragment_mapping_enabled = bool(args.joint_fragment_mapping)
    device = get_device(args.device)
    samples = load_inference_samples(args.samples, int(cfg.dataset.max_peaks), None,
                                     list(cfg.dataset.atom_types))
    annotation_rows = _annotation_index(args.annotations)
    if len(samples) != len(annotation_rows):
        raise ValueError(f"input/annotation row count mismatch: {len(samples)} != {len(annotation_rows)}")
    if not (len(args.indices) == len(args.candidate_indices) == len(args.expected_smiles)):
        raise ValueError("--indices、--candidate-indices 与 --expected-smiles 长度必须一致")
    if args.candidate_budget < 1 or any(
        candidate_index < 0 or candidate_index >= args.candidate_budget
        for candidate_index in args.candidate_indices
    ):
        raise ValueError("candidate index 必须处于 candidate budget 范围内")
    if args.final_step_attempts < 1:
        raise ValueError("final-step-attempts 必须至少为 1")
    if any(index < 0 or index >= len(samples) for index in args.indices):
        raise ValueError("sample index out of range")

    dummy_m = torch.ones(int(cfg.dataset.num_bond_types), device=device) / int(cfg.dataset.num_bond_types)
    model = FEGDiffModel(cfg, dummy_m, device).to(device)
    load_checkpoint(model, args.checkpoint)
    model.eval()
    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), int(cfg.model.timesteps), model.marginals.detach()
    )
    steps = sorted({int(cfg.model.timesteps), int(cfg.model.timesteps * 0.75),
                    int(cfg.model.timesteps * 0.5), int(cfg.model.timesteps * 0.25),
                    max(1, int(cfg.model.timesteps * 0.1)), 1}, reverse=True)
    report = {
        "diagnostic": "fragment_evidence_peak_to_parent_logits",
        "split": "validation",
        "reference_labels_used_by_model": False,
        "annotation_candidates_used_by_model": False,
        "sampling_budget": args.candidate_budget,
        "final_step_attempts": args.final_step_attempts,
        "require_connected": bool(args.require_connected),
        "bond_presence_logit_bias": float(args.bond_presence_logit_bias),
        "topk_metrics_computed": False,
        "mces_computed": False,
        "seed": args.seed,
        "joint_fragment_mapping_enabled": bool(args.joint_fragment_mapping),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": str(config_path),
        "device": str(device),
        "trace_steps": steps,
        "samples": [],
    }

    with torch.inference_mode():
        for index, candidate_index, expected_smiles in zip(
            args.indices, args.candidate_indices, args.expected_smiles
        ):
            sample = samples[index]
            annotation_row = annotation_rows[index]
            annotation_record = annotation_row.get("original_record") or {}
            if (sample.get("inchikey") and annotation_record.get("inchikey")
                    and str(sample["inchikey"]).upper() != str(annotation_record["inchikey"]).upper()):
                raise ValueError(f"input/annotation InChIKey mismatch at index {index}")
            batch, _, _ = collate_inference([sample], list(cfg.dataset.atom_types), device)
            spectrum_seed = (int(args.seed) + (index + 1) * 1_000_003) % (2**32)
            set_seed(spectrum_seed)
            common_random_generator = torch.Generator(device="cpu")
            common_random_generator.manual_seed(spectrum_seed)
            encoded = model.encode_condition(
                batch["X"], batch["S"], batch["peak_mask"], batch["node_mask"],
                batch["conditions"],
            )
            batch, _, _, _ = repeat_inference_batch(
                batch, [None], [str(sample.get("formula") or "")], args.candidate_budget
            )
            encoded = repeat_encoded_condition(encoded, args.candidate_budget)
            snapshots = []

            def callback(step: int, before: torch.Tensor, output: dict,
                         after: torch.Tensor) -> None:
                if step in steps:
                    snapshots.append(_step_summary(
                        _select_batch(output, candidate_index, args.candidate_budget),
                        step, model,
                        _select_batch(before, candidate_index, args.candidate_budget),
                        _select_batch(after, candidate_index, args.candidate_budget),
                    ))

            final_edges = sample_molecules(
                model, schedule, transition, batch["X"], batch["S"],
                batch["peak_mask"], batch["node_mask"], cfg,
                conditions=batch["conditions"], encoded=encoded,
                common_random_generator=common_random_generator,
                show_progress=False, trace_callback=callback,
            )
            terminal_uniforms = torch.rand(
                (args.candidate_budget, args.final_step_attempts,
                 batch["X"].shape[1], batch["X"].shape[1]),
                device=common_random_generator.device,
                generator=common_random_generator,
            ).to(device)
            final = model.denoise(
                batch["X"], final_edges, batch["node_mask"],
                torch.zeros(batch["X"].shape[0], device=device), encoded,
            )
            final_probabilities = _apply_bond_presence_logit_bias(
                final["guided_probs"].float(), args.bond_presence_logit_bias
            )
            molecule, decode_diagnostic, attempts_used = _replay_terminal_selection(
                final_edges, final_probabilities, batch["node_mask"], batch["X"],
                list(cfg.dataset.atom_types), str(sample.get("formula") or ""),
                candidate_index, args.final_step_attempts, terminal_uniforms,
                bool(args.require_connected),
            )
            replay_smiles = Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None
            if expected_smiles:
                replay_matches_expected = bool(
                    replay_smiles
                    and smiles_inchikey(replay_smiles) == smiles_inchikey(expected_smiles)
                )
            else:
                replay_matches_expected = replay_smiles is None
            report["samples"].append({
                "input_index": index,
                "formula": sample.get("formula"),
                "raw_candidate_index": candidate_index,
                "expected_saved_raw_candidate_smiles_used_only_for_posthoc_replay_check": expected_smiles or None,
                "replayed_raw_smiles": replay_smiles,
                "replay_matches_saved_raw_candidate_structure": replay_matches_expected,
                "terminal_attempts_used": attempts_used,
                "decode_diagnostic": decode_diagnostic,
                "inchikey_used_only_to_verify_annotation_alignment": sample.get("inchikey"),
                "peak_count": len(sample["S"]),
                "peak_annotations_and_predicted_local_graphs": _local_peak_summary(
                    encoded["fragment_local"], sample, annotation_row.get("peak_annotations", []),
                    list(cfg.dataset.atom_types),
                ),
                "reverse_chain": snapshots,
            })
            print(
                f"traced validation input {index}, raw candidate {candidate_index}: "
                f"replay_match={replay_matches_expected}, {len(snapshots)} steps",
                flush=True,
            )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
