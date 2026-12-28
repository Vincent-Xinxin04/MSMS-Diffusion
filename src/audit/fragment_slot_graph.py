"""Measure four-slot local-fragment graph capacity against train annotations.

The model prediction is produced before annotation mappings are consulted. The
annotations are used only to align predicted local atoms and score the graph.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _mapping_graph_match(
    atom_ids: list[int],
    slot: int,
    mapping_scores: np.ndarray,
    active: np.ndarray,
    atom_prediction: np.ndarray,
    bond_prediction: np.ndarray,
    parent_atom_types: np.ndarray,
    parent_bonds: np.ndarray,
) -> dict[str, bool | float] | None:
    """Align one slot to one annotated occurrence using the training matcher."""
    if not atom_ids or len(atom_ids) > active.shape[-1]:
        return None
    if min(atom_ids) < 0 or max(atom_ids) >= len(parent_atom_types):
        return None
    atom_array = np.asarray(atom_ids, dtype=np.int64)
    scores = (
        mapping_scores[slot][:, atom_array]
        + np.log(np.clip(active[slot], 1e-8, 1.0))[:, None]
    )
    local_rows, atom_columns = linear_sum_assignment(-scores)
    if len(local_rows) != len(atom_array):
        return None
    parent_ids = atom_array[atom_columns]
    active_mask = active[slot] >= 0.5
    active_tp = int(active_mask[local_rows].sum())
    active_fp = int(active_mask.sum()) - active_tp
    active_fn = len(atom_array) - active_tp
    count_match = bool(
        int(active_mask.sum()) == len(atom_array)
        and active_tp == len(atom_array)
    )
    element_correct = int(np.count_nonzero(
        atom_prediction[slot, local_rows] == parent_atom_types[parent_ids]
    ))
    element_count = int(len(local_rows))
    bond_correct = 0
    bond_count = 0
    true_bonds = predicted_bonds = true_positive_bonds = bond_type_correct = 0
    pair_match = True
    if len(local_rows) >= 2:
        left, right = np.triu_indices(len(local_rows), k=1)
        predicted = bond_prediction[slot, local_rows[left], local_rows[right]].astype(np.int64)
        target = parent_bonds[parent_ids[left], parent_ids[right]].astype(np.int64)
        bond_count = int(len(target))
        bond_correct = int(np.count_nonzero(predicted == target))
        true_mask = target != 0
        predicted_mask = predicted != 0
        true_bonds = int(true_mask.sum())
        predicted_bonds = int(predicted_mask.sum())
        true_positive_bonds = int((true_mask & predicted_mask).sum())
        bond_type_correct = int(((predicted == target) & true_mask).sum())
        pair_match = bond_correct == bond_count
    active_precision = active_tp / max(active_tp + active_fp, 1)
    active_recall = active_tp / max(active_tp + active_fn, 1)
    active_f1 = (
        2 * active_precision * active_recall
        / max(active_precision + active_recall, 1e-12)
    )
    bond_precision = true_positive_bonds / max(predicted_bonds, 1)
    bond_recall = true_positive_bonds / max(true_bonds, 1)
    bond_f1 = (
        2 * bond_precision * bond_recall
        / max(bond_precision + bond_recall, 1e-12)
    )
    return {
        "count": count_match,
        "element": count_match and element_correct == element_count,
        "graph": count_match and element_correct == element_count and pair_match,
        "active_precision": active_precision,
        "active_recall": active_recall,
        "active_f1": active_f1,
        "element_accuracy": element_correct / max(element_count, 1),
        "bond_accuracy": bond_correct / max(bond_count, 1),
        "bond_presence_precision": bond_precision,
        "bond_presence_recall": bond_recall,
        "bond_presence_f1": bond_f1,
        "bond_type_accuracy": bond_type_correct / max(true_bonds, 1),
    }


def _canonical_slot_graph(
    active: np.ndarray,
    atom_prediction: np.ndarray,
    bond_prediction: np.ndarray,
    atom_types: list[str],
) -> tuple[str | None, bool]:
    """Return a permutation-invariant canonical graph and valence validity."""
    from rdkit import Chem

    active_ids = np.flatnonzero(active >= 0.5)
    if not len(active_ids):
        return "", True
    rw = Chem.RWMol()
    local_to_compact: dict[int, int] = {}
    for local_id in active_ids.tolist():
        symbol = atom_types[int(atom_prediction[local_id])]
        if symbol == "D":
            atom = Chem.Atom(1)
            atom.SetIsotope(2)
        else:
            atom = Chem.Atom(symbol)
        local_to_compact[local_id] = rw.AddAtom(atom)
    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    try:
        for offset, left in enumerate(active_ids.tolist()):
            for right in active_ids[offset + 1:].tolist():
                bond_class = int(bond_prediction[left, right])
                if bond_class == 0:
                    continue
                rw.AddBond(
                    local_to_compact[left], local_to_compact[right],
                    bond_types[bond_class],
                )
                if bond_class == 4:
                    rw.GetAtomWithIdx(local_to_compact[left]).SetIsAromatic(True)
                    rw.GetAtomWithIdx(local_to_compact[right]).SetIsAromatic(True)
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), True
    except Exception:
        return None, False


def _canonical_parent_subgraph(
    atom_ids: list[int],
    atom_types: np.ndarray,
    parent_bonds: np.ndarray,
    atom_type_names: list[str],
) -> str | None:
    """Canonicalize an annotated induced subgraph, ignoring atom numbering."""
    from rdkit import Chem

    if not atom_ids or min(atom_ids) < 0 or max(atom_ids) >= len(atom_types):
        return None
    rw = Chem.RWMol()
    local_to_compact = {}
    for parent_id in atom_ids:
        type_index = int(atom_types[parent_id])
        if not 0 <= type_index < len(atom_type_names):
            return None
        symbol = atom_type_names[type_index]
        atom = Chem.Atom(1) if symbol == "D" else Chem.Atom(symbol)
        if symbol == "D":
            atom.SetIsotope(2)
        local_to_compact[parent_id] = rw.AddAtom(atom)
    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    try:
        for offset, left in enumerate(atom_ids):
            for right in atom_ids[offset + 1:]:
                bond_class = int(parent_bonds[left, right])
                if bond_class == 0:
                    continue
                if bond_class not in bond_types:
                    return None
                rw.AddBond(local_to_compact[left], local_to_compact[right], bond_types[bond_class])
                if bond_class == 4:
                    rw.GetAtomWithIdx(local_to_compact[left]).SetIsAromatic(True)
                    rw.GetAtomWithIdx(local_to_compact[right]).SetIsAromatic(True)
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _summarize_rate(hit: int, total: int) -> dict[str, float | int]:
    return {"hit": int(hit), "total": int(total), "rate": hit / max(total, 1)}


def _seeded_reservoir_sample(records, sample_count: int, seed: int):
    rng = random.Random(seed)
    reservoir: list[tuple[int, object]] = []
    population_count = 0
    for record_index, record in enumerate(records):
        population_count = record_index + 1
        if len(reservoir) < sample_count:
            reservoir.append((record_index, record))
            continue
        replacement = rng.randrange(record_index + 1)
        if replacement < sample_count:
            reservoir[replacement] = (record_index, record)
    return sorted(reservoir, key=lambda item: item[0]), population_count


def main() -> None:
    from rdkit import rdBase
    from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
    from src.diffusion.diffusion_utils import apply_noise
    from src.diffusion.noise_schedule import build_edge_transition
    from src.models.diffusion_model import FEGDiffModel
    from src.utils import load_checkpoint, load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-label", default="train")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="0 means all annotation records")
    parser.add_argument("--random-samples", type=int, default=0,
                        help="fixed-size seeded sample from the annotation split")
    parser.add_argument("--sample-seed", type=int, default=43)
    parser.add_argument("--timestep", type=int, default=100)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--active-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0.0 < args.active_threshold < 1.0:
        parser.error("--active-threshold must be between 0 and 1")
    if args.max_samples and args.random_samples:
        parser.error("use only one of --max-samples and --random-samples")

    cfg = load_config(str(args.config.parent), args.config.name)
    cfg.train.training_stage = "legacy"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FEGDiffModel(cfg, payload["model"]["marginals"], device).to(device)
    load_checkpoint(model, str(args.checkpoint))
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
    atom_types = list(cfg.dataset.atom_types)
    slots = int(cfg.model.get("fragment_slots", 4))
    local_nodes = int(cfg.model.get("fragment_local_nodes", 32))
    exclude_precursor = bool(cfg.model.get("fragment_supervision_exclude_precursor", False))

    if args.random_samples:
        reservoir, population_records = _seeded_reservoir_sample(
            dataset._iter_records(shard=False), args.random_samples, args.sample_seed
        )
        selected_samples = []
        for record_index, record in reservoir:
            sample = dataset._to_sample(record)
            if sample is not None:
                selected_samples.append((record_index, sample))
        sample_iterator = iter(selected_samples)
    else:
        population_records = None
        sample_iterator = enumerate(dataset.iter_all())

    counts: Counter[str] = Counter()
    slot_candidate_hits = np.zeros(slots, dtype=np.int64)
    choice_argmax_counts = np.zeros(slots, dtype=np.int64)
    per_peak_unique_slots: list[int] = []
    duplicate_slot_pairs = 0
    comparable_slot_pairs = 0
    duplicate_pairs_supported_by_annotation = 0
    annotated_graph_type_total = 0
    annotated_graph_type_covered = 0
    predicted_graph_type_total = 0
    predicted_graph_type_supported = 0
    annotated_graph_types_per_peak: Counter[int] = Counter()
    rdkit_graph_attempt_count = 0
    rdkit_valid_count = 0
    choice_probability_sum = np.zeros(slots, dtype=np.float64)
    choice_probability_sq_sum = np.zeros(slots, dtype=np.float64)
    choice_probability_min = np.full(slots, np.inf, dtype=np.float64)
    choice_probability_max = np.full(slots, -np.inf, dtype=np.float64)
    confidence_sum = np.zeros(slots, dtype=np.float64)
    choice_mass_sum = np.zeros(slots, dtype=np.float64)
    choice_entropy_sum = 0.0
    choice_top_probability_sum = 0.0
    choice_margin_sum = 0.0
    choice_stat_count = 0
    active_probability_histogram = np.zeros((slots, 20), dtype=np.int64)
    active_probability_sum = np.zeros(slots, dtype=np.float64)
    active_probability_count = np.zeros(slots, dtype=np.int64)
    oracle_best_candidate_metrics: Counter[str] = Counter()
    choice_best_candidate_metrics: Counter[str] = Counter()
    oracle_best_candidate_count = 0
    choice_best_candidate_count = 0
    candidate_diagnostic_names = (
        "active_precision", "active_recall", "active_f1", "element_accuracy",
        "bond_accuracy", "bond_presence_precision", "bond_presence_recall",
        "bond_presence_f1", "bond_type_accuracy",
    )
    active_count_histogram: Counter[int] = Counter()
    candidates_per_peak_histogram: Counter[int] = Counter()
    mappings_per_candidate_histogram: Counter[int] = Counter()
    candidate_atom_count_histogram: Counter[int] = Counter()
    excluded_candidate_count = 0
    skipped_oversize_mappings = 0
    incomplete_candidate_count = 0

    with rdBase.BlockLogs(), torch.inference_mode():
        for sample_index, sample in sample_iterator:
            if args.max_samples and counts["samples"] >= args.max_samples:
                break
            batch = _move(collate_fegdif_batch([sample]), device)
            n = int(batch["num_atoms"][0])
            t = torch.tensor([args.timestep], device=device)
            torch.manual_seed(args.seed + sample_index * 503 + args.timestep)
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
            mappings_by_peak = sample.get("candidate_mappings", [])
            metadata_by_peak = sample.get("fragment_candidates", [])
            graph_arrays = {
                "mapping_scores": graph["mapping_scores"][0].detach().float().cpu().numpy(),
                "active": graph["local_active"][0].detach().float().cpu().numpy(),
                "atom_prediction": graph["local_atom_logits"][0].argmax(-1).cpu().numpy(),
                "bond_prediction": graph["local_bond_logits"][0].argmax(-1).cpu().numpy(),
                "choice": graph["choice"][0].exp().detach().float().cpu().numpy(),
                "confidence": graph["confidence"][0].detach().float().cpu().numpy(),
            }
            parent_atom_types = batch["X"][0, :n].argmax(-1).detach().cpu().numpy()
            parent_bonds = batch["A"][0, :n, :n].argmax(-1).detach().cpu().numpy()
            counts["samples"] += 1
            counts["peaks"] += len(mappings_by_peak)

            for peak, candidate_groups in enumerate(mappings_by_peak):
                if not candidate_groups:
                    counts["unannotated_peaks"] += 1
                    continue
                counts["annotated_peaks"] += 1
                usable_candidates: list[tuple[int, list[list[int]]]] = []
                for candidate_index, mappings in enumerate(candidate_groups):
                    meta = (
                        metadata_by_peak[peak][candidate_index]
                        if peak < len(metadata_by_peak)
                        and candidate_index < len(metadata_by_peak[peak]) else {}
                    )
                    if exclude_precursor and meta.get("candidate_role") == "precursor":
                        excluded_candidate_count += 1
                        continue
                    valid_mappings = []
                    for mapping in mappings:
                        if not mapping or min(mapping) < 0 or max(mapping) >= n:
                            continue
                        if len(mapping) > local_nodes:
                            skipped_oversize_mappings += 1
                            continue
                        valid_mappings.append([int(x) for x in mapping])
                    if not valid_mappings:
                        continue
                    usable_candidates.append((candidate_index, valid_mappings))
                    counts["candidates"] += 1
                    mappings_per_candidate_histogram[len(mappings)] += 1
                    for mapping in valid_mappings:
                        candidate_atom_count_histogram[len(mapping)] += 1
                    if not meta.get("complete", False):
                        incomplete_candidate_count += 1
                candidates_per_peak_histogram[len(usable_candidates)] += 1
                if not usable_candidates:
                    counts["peaks_without_usable_candidate"] += 1
                    continue

                choice_mass = (
                    graph_arrays["choice"][peak]
                    * graph_arrays["confidence"][peak]
                )
                choice_probability = graph_arrays["choice"][peak]
                choice_confidence = graph_arrays["confidence"][peak]
                choice_argmax_slot = int(choice_mass.argmax())
                choice_argmax_counts[choice_argmax_slot] += 1
                choice_probability_sum += choice_probability
                choice_probability_sq_sum += choice_probability ** 2
                choice_probability_min = np.minimum(choice_probability_min, choice_probability)
                choice_probability_max = np.maximum(choice_probability_max, choice_probability)
                confidence_sum += choice_confidence
                choice_mass_sum += choice_mass
                sorted_choice = np.sort(choice_probability)
                choice_entropy_sum += float(-np.sum(
                    choice_probability * np.log(np.clip(choice_probability, 1e-12, 1.0))
                ))
                choice_top_probability_sum += float(sorted_choice[-1])
                choice_margin_sum += float(sorted_choice[-1] - sorted_choice[-2])
                choice_stat_count += 1
                active_probability = graph_arrays["active"][peak]
                active_probability_sum += active_probability.sum(-1)
                active_probability_count += active_probability.shape[-1]
                predicted_active_counts = (
                    active_probability >= args.active_threshold
                ).sum(-1)
                probability_bins = np.minimum(
                    (active_probability * 20).astype(np.int64), 19
                )
                for slot in range(slots):
                    active_probability_histogram[slot] += np.bincount(
                        probability_bins[slot], minlength=20
                    )
                slot_signatures = []
                for slot in range(slots):
                    signature, valid_graph = _canonical_slot_graph(
                        graph_arrays["active"][peak, slot],
                        graph_arrays["atom_prediction"][peak, slot],
                        graph_arrays["bond_prediction"][peak, slot],
                        atom_types,
                    )
                    slot_signatures.append(signature)
                    rdkit_graph_attempt_count += 1
                    rdkit_valid_count += int(valid_graph)
                annotated_signatures = set()
                for _, mappings in usable_candidates:
                    for mapping in mappings:
                        signature = _canonical_parent_subgraph(
                            mapping, parent_atom_types, parent_bonds, atom_types
                        )
                        if signature is not None:
                            annotated_signatures.add(signature)
                predicted_signatures = {
                    signature for signature in slot_signatures if signature is not None
                }
                annotated_graph_types_per_peak[len(annotated_signatures)] += 1
                annotated_graph_type_total += len(annotated_signatures)
                annotated_graph_type_covered += len(annotated_signatures & predicted_signatures)
                predicted_graph_type_total += len(predicted_signatures)
                predicted_graph_type_supported += len(predicted_signatures & annotated_signatures)
                for left in range(slots):
                    for right in range(left + 1, slots):
                        if slot_signatures[left] is not None and slot_signatures[right] is not None:
                            comparable_slot_pairs += 1
                            if slot_signatures[left] == slot_signatures[right]:
                                duplicate_slot_pairs += 1
                                if slot_signatures[left] in annotated_signatures:
                                    duplicate_pairs_supported_by_annotation += 1
                per_peak_unique_slots.append(len(set(
                    signature for signature in slot_signatures if signature is not None
                )))
                active_count_histogram.update(
                    int((x >= args.active_threshold).sum())
                    for x in graph_arrays["active"][peak]
                )

                peak_any_slot_hit = False
                peak_selected_slot_hit = False
                for _, mappings in usable_candidates:
                    candidate_slot_hits = np.zeros(slots, dtype=bool)
                    candidate_size_any_slot = False
                    candidate_size_choice = False
                    candidate_any_count = False
                    candidate_any_element = False
                    candidate_selected_count = False
                    candidate_selected_element = False
                    candidate_selected_graph = False
                    candidate_best_any = None
                    candidate_best_choice = None
                    for mapping in mappings:
                        candidate_size_any_slot |= bool(
                            np.any(predicted_active_counts == len(mapping))
                        )
                        candidate_size_choice |= bool(
                            predicted_active_counts[choice_argmax_slot] == len(mapping)
                        )
                        for slot in range(slots):
                            match = _mapping_graph_match(
                                mapping, slot,
                                graph_arrays["mapping_scores"][peak],
                                graph_arrays["active"][peak],
                                graph_arrays["atom_prediction"][peak],
                                graph_arrays["bond_prediction"][peak],
                                parent_atom_types, parent_bonds,
                            )
                            if match is None:
                                continue
                            rank_key = (
                                match["active_f1"], match["element_accuracy"],
                                match["bond_presence_f1"], int(match["graph"]),
                            )
                            if (candidate_best_any is None
                                    or rank_key > candidate_best_any[0]):
                                candidate_best_any = (rank_key, match)
                            if slot == choice_argmax_slot and (
                                candidate_best_choice is None
                                or rank_key > candidate_best_choice[0]
                            ):
                                candidate_best_choice = (rank_key, match)
                            candidate_any_count |= match["count"]
                            candidate_any_element |= match["element"]
                            candidate_slot_hits[slot] |= match["graph"]
                            if slot == choice_argmax_slot:
                                candidate_selected_count |= match["count"]
                                candidate_selected_element |= match["element"]
                                candidate_selected_graph |= match["graph"]
                    candidate_any_graph = bool(candidate_slot_hits.any())
                    counts["candidate_size_any_slot_hits"] += int(candidate_size_any_slot)
                    counts["candidate_size_choice_hits"] += int(candidate_size_choice)
                    counts["candidate_count_any_slot_hits"] += int(candidate_any_count)
                    counts["candidate_element_any_slot_hits"] += int(candidate_any_element)
                    counts["candidate_graph_any_slot_hits"] += int(candidate_any_graph)
                    counts["candidate_count_choice_hits"] += int(candidate_selected_count)
                    counts["candidate_element_choice_hits"] += int(candidate_selected_element)
                    counts["candidate_graph_choice_hits"] += int(candidate_selected_graph)
                    for slot in range(slots):
                        slot_candidate_hits[slot] += int(candidate_slot_hits[slot])
                    if candidate_best_any is not None:
                        oracle_best_candidate_count += 1
                        oracle_best_candidate_metrics.update({
                            name: candidate_best_any[1][name]
                            for name in candidate_diagnostic_names
                        })
                    if candidate_best_choice is not None:
                        choice_best_candidate_count += 1
                        choice_best_candidate_metrics.update({
                            name: candidate_best_choice[1][name]
                            for name in candidate_diagnostic_names
                        })
                    peak_any_slot_hit |= candidate_any_graph
                    peak_selected_slot_hit |= candidate_selected_graph
                counts["peak_any_slot_graph_hits"] += int(peak_any_slot_hit)
                counts["peak_choice_graph_hits"] += int(peak_selected_slot_hit)

    candidate_total = counts["candidates"]
    peak_total = counts["annotated_peaks"]
    output = {
        "protocol": {
            "split": args.split_label,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "config": str(args.config),
            "annotations": str(args.annotations),
            "max_samples": args.max_samples,
            "random_samples_requested": args.random_samples,
            "random_sample_seed": args.sample_seed if args.random_samples else None,
            "selection_population_records": population_records,
            "samples_materialized": counts["samples"],
            "samples_processed": counts["samples"],
            "timestep": args.timestep,
            "seed": args.seed,
            "active_threshold": args.active_threshold,
                "choice_rule": (
                    "argmax(choice_probability * confidence), a diagnostic proxy for the "
                    "planned discrete choice; current inference projects confidence-weighted slots"
                ),
            "alignment": "Hungarian assignment on mapping score + log(active), matching training loss",
            "precursor_candidates_excluded": exclude_precursor,
            "prediction_uses_annotations": False,
        },
        "counts": dict(counts),
        "metrics": {
            "candidate_active_count_any_slot": _summarize_rate(
                counts["candidate_size_any_slot_hits"], candidate_total
            ),
            "candidate_active_count_choice_argmax": _summarize_rate(
                counts["candidate_size_choice_hits"], candidate_total
            ),
            "candidate_assignment_active_any_slot": _summarize_rate(
                counts["candidate_count_any_slot_hits"], candidate_total
            ),
            "candidate_assignment_active_choice_argmax": _summarize_rate(
                counts["candidate_count_choice_hits"], candidate_total
            ),
            "candidate_element_assignment_any_slot": _summarize_rate(
                counts["candidate_element_any_slot_hits"], candidate_total
            ),
            "candidate_complete_graph_any_slot": _summarize_rate(
                counts["candidate_graph_any_slot_hits"], candidate_total
            ),
            "candidate_element_assignment_choice_argmax": _summarize_rate(
                counts["candidate_element_choice_hits"], candidate_total
            ),
            "candidate_complete_graph_choice_argmax": _summarize_rate(
                counts["candidate_graph_choice_hits"], candidate_total
            ),
            "annotated_peak_complete_graph_any_slot": _summarize_rate(
                counts["peak_any_slot_graph_hits"], peak_total
            ),
            "annotated_peak_complete_graph_choice_argmax": _summarize_rate(
                counts["peak_choice_graph_hits"], peak_total
            ),
            "per_slot_candidate_graph_hits": {
                str(slot): int(slot_candidate_hits[slot]) for slot in range(slots)
            },
            "choice_argmax_slot_histogram": {
                str(slot): int(choice_argmax_counts[slot]) for slot in range(slots)
            },
            "mean_choice_probability_by_slot": {
                str(slot): float(choice_probability_sum[slot] / max(choice_stat_count, 1))
                for slot in range(slots)
            },
            "choice_probability_std_by_slot": {
                str(slot): float(np.sqrt(max(
                    choice_probability_sq_sum[slot] / max(choice_stat_count, 1)
                    - (choice_probability_sum[slot] / max(choice_stat_count, 1)) ** 2,
                    0.0,
                )))
                for slot in range(slots)
            },
            "choice_probability_min_by_slot": {
                str(slot): float(choice_probability_min[slot])
                for slot in range(slots)
            },
            "choice_probability_max_by_slot": {
                str(slot): float(choice_probability_max[slot])
                for slot in range(slots)
            },
            "mean_confidence_by_slot": {
                str(slot): float(confidence_sum[slot] / max(choice_stat_count, 1))
                for slot in range(slots)
            },
            "mean_choice_times_confidence_by_slot": {
                str(slot): float(choice_mass_sum[slot] / max(choice_stat_count, 1))
                for slot in range(slots)
            },
            "choice_entropy_mean": choice_entropy_sum / max(choice_stat_count, 1),
            "choice_top_probability_mean": choice_top_probability_sum / max(choice_stat_count, 1),
            "choice_top_two_probability_margin_mean": choice_margin_sum / max(choice_stat_count, 1),
            "mean_active_probability_by_slot": {
                str(slot): float(active_probability_sum[slot] / max(active_probability_count[slot], 1))
                for slot in range(slots)
            },
            "active_probability_histogram_by_slot": {
                str(slot): {
                    f"[{bin_index / 20:.2f},{(bin_index + 1) / 20:.2f}{']' if bin_index == 19 else ')'}": int(
                        active_probability_histogram[slot, bin_index]
                    )
                    for bin_index in range(20)
                }
                for slot in range(slots)
            },
            "mean_unique_canonical_slot_graphs_per_annotated_peak": (
                float(np.mean(per_peak_unique_slots)) if per_peak_unique_slots else 0.0
            ),
            "identical_canonical_slot_pair_fraction": (
                duplicate_slot_pairs / max(comparable_slot_pairs, 1)
            ),
            "annotated_distinct_graph_types_per_peak_histogram": {
                str(key): int(value)
                for key, value in sorted(annotated_graph_types_per_peak.items())
            },
            "predicted_unique_graph_precision_against_annotations": _summarize_rate(
                predicted_graph_type_supported, predicted_graph_type_total
            ),
            "annotated_unique_graph_recall_by_any_slot": _summarize_rate(
                annotated_graph_type_covered, annotated_graph_type_total
            ),
            "duplicate_slot_pair_supported_by_annotation_fraction": (
                duplicate_pairs_supported_by_annotation / max(duplicate_slot_pairs, 1)
            ),
            "rdkit_sanitized_predicted_slot_graph_fraction": (
                rdkit_valid_count / max(rdkit_graph_attempt_count, 1)
            ),
            "rdkit_graph_attempt_count": int(rdkit_graph_attempt_count),
            "rdkit_sanitized_graph_count": int(rdkit_valid_count),
            "oracle_best_slot_mapping_candidate_macro": {
                name: float(oracle_best_candidate_metrics[name]
                            / max(oracle_best_candidate_count, 1))
                for name in candidate_diagnostic_names
            },
            "oracle_best_slot_mapping_candidate_count": int(oracle_best_candidate_count),
            "choice_argmax_best_mapping_candidate_macro": {
                name: float(choice_best_candidate_metrics[name]
                            / max(choice_best_candidate_count, 1))
                for name in candidate_diagnostic_names
            },
            "choice_argmax_best_mapping_candidate_count": int(choice_best_candidate_count),
            "canonicalizable_slot_pair_count": int(comparable_slot_pairs),
            "identical_canonical_slot_pair_count": int(duplicate_slot_pairs),
            "duplicate_slot_pair_supported_by_annotation_count": int(
                duplicate_pairs_supported_by_annotation
            ),
            "annotated_distinct_graph_type_count": int(annotated_graph_type_total),
            "annotated_distinct_graph_type_covered_count": int(annotated_graph_type_covered),
            "predicted_unique_graph_type_count": int(predicted_graph_type_total),
            "predicted_unique_graph_type_supported_count": int(predicted_graph_type_supported),
            "active_atom_count_histogram": {
                str(key): int(value) for key, value in sorted(active_count_histogram.items())
            },
            "candidates_per_annotated_peak_histogram": {
                str(key): int(value) for key, value in sorted(candidates_per_peak_histogram.items())
            },
            "retained_mappings_per_candidate_histogram": {
                str(key): int(value) for key, value in sorted(mappings_per_candidate_histogram.items())
            },
            "mapped_atom_count_histogram": {
                str(key): int(value) for key, value in sorted(candidate_atom_count_histogram.items())
            },
        },
        "limitations": [
            "A candidate is counted as hit if any retained annotation mapping matches, so symmetry-equivalent mappings are valid alternatives.",
            "Mappings omitted by dataset caps cannot be recovered by this audit; the counts describe retained labels.",
            "RDKit sanitization does not model predicted formal charge, so its invalid-graph rate can overstate valence errors. It is not used to define exact annotated graph hits.",
        ],
    }
    output["counts"].update({
        "precursor_candidates_excluded": excluded_candidate_count,
        "oversize_mappings_skipped": skipped_oversize_mappings,
        "incomplete_retained_candidates": incomplete_candidate_count,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "samples": counts["samples"],
        "annotated_peaks": peak_total,
        "candidate_active_count_any_slot": output["metrics"]["candidate_active_count_any_slot"],
        "candidate_assignment_active_any_slot": output["metrics"]["candidate_assignment_active_any_slot"],
        "candidate_element_assignment_any_slot": output["metrics"]["candidate_element_assignment_any_slot"],
        "candidate_graph_any_slot": output["metrics"]["candidate_complete_graph_any_slot"],
        "candidate_graph_choice_argmax": output["metrics"]["candidate_complete_graph_choice_argmax"],
        "peak_graph_any_slot": output["metrics"]["annotated_peak_complete_graph_any_slot"],
        "peak_graph_choice_argmax": output["metrics"]["annotated_peak_complete_graph_choice_argmax"],
    }))


if __name__ == "__main__":
    main()
