"""Construct validation-only fragment evidence from annotated gold subgraphs.

This helper is for an explicit oracle upper-bound diagnostic. It must never be
used by training or ordinary sampling.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch


def build_oracle_fragment(
    sample: dict,
    target_atom_types: torch.Tensor,
    hidden_dim: int,
    bond_dim: int,
    max_local_nodes: int,
    exclude_precursor: bool,
    device: torch.device,
    include_negative_evidence: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Project exact annotated local bonds through exact atom mappings.

    Atom indices in the annotation follow the source molecule's SMILES order;
    diffusion nodes follow the formula inventory order. The returned mapping
    preserves element identity and uses a deterministic within-element
    permutation. Uncovered parent pairs receive no evidence. Negative evidence
    is included only for the explicit signed-evidence diagnostic.
    """
    if target_atom_types.ndim != 3 or target_atom_types.shape[0] != 1:
        raise ValueError("oracle projection requires a single unpadded parent X")
    source_x = torch.as_tensor(sample["X"], dtype=torch.float32)
    source_a = torch.as_tensor(sample["A"], dtype=torch.float32)
    if source_a.shape != (source_x.shape[0], source_x.shape[0], bond_dim):
        raise ValueError("annotation parent graph dimensions do not match model config")
    target_x = target_atom_types[0].detach().cpu().float()
    source_ids = source_x.argmax(-1).tolist()
    target_ids = target_x.argmax(-1).tolist()
    if len(source_ids) != len(target_ids):
        raise ValueError("formula atom count differs between annotation and inference")

    target_slots: dict[int, list[int]] = defaultdict(list)
    for index, atom_type in enumerate(target_ids):
        target_slots[int(atom_type)].append(index)
    offsets: dict[int, int] = defaultdict(int)
    source_to_target = []
    for atom_type in source_ids:
        atom_type = int(atom_type)
        choices = target_slots.get(atom_type, [])
        position = offsets[atom_type]
        if position >= len(choices):
            raise ValueError("source and inference atom inventories differ")
        source_to_target.append(choices[position])
        offsets[atom_type] += 1
    if any(offsets[k] != len(v) for k, v in target_slots.items()):
        raise ValueError("source and inference atom inventories differ")

    mappings_by_peak = sample.get("candidate_mappings") or []
    metadata_by_peak = sample.get("fragment_candidates") or []
    if len(mappings_by_peak) != int(sample["S"].shape[0]):
        raise ValueError("annotation mapping groups are not aligned with selected peaks")
    if len(metadata_by_peak) != len(mappings_by_peak):
        raise ValueError("annotation candidate metadata are not aligned with mappings")

    n = len(target_ids)
    source_bonds = source_a.argmax(-1)
    membership = torch.zeros((n,), dtype=torch.float32, device=device)
    # Count each mapped positive parent edge once per independent peak, even
    # when several candidate occurrences from that peak include the edge.
    support_counts: dict[tuple[int, int], int] = defaultdict(int)
    negative_support_counts: dict[tuple[int, int], int] = defaultdict(int)
    class_counts: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    covered_pairs: set[tuple[int, int]] = set()
    positive_pairs: set[tuple[int, int]] = set()

    for peak_index, candidate_groups in enumerate(mappings_by_peak):
        peak_bonds: dict[tuple[int, int], int] = {}
        peak_metadata = metadata_by_peak[peak_index]
        for candidate_index, mappings in enumerate(candidate_groups):
            metadata = peak_metadata[candidate_index] if candidate_index < len(peak_metadata) else {}
            if exclude_precursor and metadata.get("candidate_role") == "precursor":
                continue
            for raw_mapping in mappings:
                mapping = sorted({int(v) for v in raw_mapping})
                if (not mapping or len(mapping) > max_local_nodes
                        or mapping[0] < 0 or mapping[-1] >= len(source_ids)):
                    continue
                mapped = [source_to_target[index] for index in mapping]
                membership[mapped] = 1.0
                for source_i, source_j in combinations(mapping, 2):
                    target_i, target_j = sorted((source_to_target[source_i], source_to_target[source_j]))
                    covered_pairs.add((target_i, target_j))
                    bond_class = int(source_bonds[source_i, source_j])
                    if include_negative_evidence:
                        previous = peak_bonds.get((target_i, target_j))
                        if previous is not None and previous != bond_class:
                            raise ValueError("conflicting gold bond classes for one mapped pair")
                        peak_bonds[(target_i, target_j)] = bond_class
                    elif bond_class > 0:
                        previous = peak_bonds.get((target_i, target_j))
                        if previous is not None and previous != bond_class:
                            raise ValueError("conflicting gold bond classes for one mapped pair")
                        peak_bonds[(target_i, target_j)] = bond_class
        for pair, bond_class in peak_bonds.items():
            if bond_class > 0:
                support_counts[pair] += 1
                class_counts[pair][bond_class] += 1
                positive_pairs.add(pair)
            elif include_negative_evidence:
                negative_support_counts[pair] += 1

    edge_evidence = torch.zeros((1, n, n, bond_dim), dtype=torch.float32, device=device)
    edge_support = torch.zeros((1, n, n, 1), dtype=torch.float32, device=device)
    edge_negative_support = torch.zeros((1, n, n, 1), dtype=torch.float32, device=device)
    edge_total_support = torch.zeros((1, n, n, 1), dtype=torch.float32, device=device)
    all_pairs = set(support_counts) | set(negative_support_counts)
    for i, j in all_pairs:
        positive_count = support_counts.get((i, j), 0)
        negative_count = negative_support_counts.get((i, j), 0)
        total_count = positive_count + negative_count
        edge_support[0, i, j, 0] = positive_count
        edge_support[0, j, i, 0] = positive_count
        edge_negative_support[0, i, j, 0] = negative_count
        edge_negative_support[0, j, i, 0] = negative_count
        edge_total_support[0, i, j, 0] = total_count
        edge_total_support[0, j, i, 0] = total_count
        denominator = total_count if include_negative_evidence else positive_count
        if denominator <= 0:
            continue
        if include_negative_evidence and negative_count:
            edge_evidence[0, i, j, 0] = negative_count / denominator
            edge_evidence[0, j, i, 0] = negative_count / denominator
        for bond_class, class_count in class_counts[(i, j)].items():
            edge_evidence[0, i, j, bond_class] = class_count / denominator
            edge_evidence[0, j, i, bond_class] = class_count / denominator

    parent_membership = membership.unsqueeze(0)
    fragment = {
        "parent_atom_types": target_atom_types,
        "parent_membership": parent_membership,
        "parent_boundary": torch.zeros_like(parent_membership),
        "node_evidence": torch.zeros((1, n, hidden_dim), dtype=torch.float32, device=device),
        "edge_evidence": edge_evidence,
        "edge_support": edge_support,
        "edge_negative_support": edge_negative_support,
        "edge_total_support": edge_total_support,
    }
    supported = edge_total_support > 0 if include_negative_evidence else edge_support > 0
    # If a checkpoint enables the learned trust gate, supply oracle confidence
    # features instead of treating gold labels as uncertain predictions.
    for name in (
        "edge_mapping_confidence",
        "edge_local_bond_presence_confidence",
        "edge_local_bond_confidence",
        "edge_local_bond_type_confidence",
        "edge_candidate_margin",
        "edge_cross_peak_consistency",
    ):
        fragment[name] = supported.float()

    counts = {
        "annotated_peaks": len(mappings_by_peak),
        "mapped_parent_atoms": int(membership.sum().item()),
        "covered_parent_pairs": len(covered_pairs),
        "covered_positive_pairs": len(positive_pairs),
        "covered_no_bond_pairs": len(covered_pairs - positive_pairs),
        "projected_positive_pairs": len(support_counts),
        "projected_negative_pairs": len(negative_support_counts),
    }
    return fragment, counts
