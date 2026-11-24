"""Type-constrained reference alignment for generated-graph diagnostics only."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def align_reference_to_prediction(
    predicted_probabilities: np.ndarray,
    reference_classes: np.ndarray,
    atom_types: np.ndarray,
    max_rounds: int = 20,
) -> np.ndarray:
    """Map generated node positions to reference nodes by bond log likelihood.

    The reference graph is used only to assign diagnostic/training labels. Never
    call this function during inference or use the aligned score to rank outputs.
    """
    n = len(atom_types)
    if predicted_probabilities.shape[:2] != (n, n) or reference_classes.shape != (n, n):
        raise ValueError("graph dimensions differ")
    if n < 2:
        return np.arange(n, dtype=np.int32)
    logp = np.log(np.clip(predicted_probabilities.astype(np.float64), 1e-8, 1.0))
    reference = reference_classes.astype(np.int64)
    types = atom_types.astype(np.int64)
    permutation = np.empty(n, dtype=np.int32)
    for element in np.unique(types):
        positions = np.flatnonzero(types == element)
        expected = []
        actual = []
        for neighbor_element in np.unique(types):
            neighbors = types == neighbor_element
            expected.append(predicted_probabilities[positions][:, neighbors, 1:].sum(axis=1))
            actual.append(np.stack([
                ((reference[positions] == bond_class) & neighbors[None, :]).sum(axis=1)
                for bond_class in range(1, predicted_probabilities.shape[-1])
            ], axis=1))
        expected_signature = np.concatenate(expected, axis=1)
        reference_signature = np.concatenate(actual, axis=1)
        cost = ((expected_signature[:, None] - reference_signature[None, :]) ** 2).sum(-1)
        row, col = linear_sum_assignment(cost)
        permutation[positions[row]] = positions[col]

    def swap_gain(i: int, j: int) -> float:
        if permutation[i] == permutation[j]:
            return 0.0
        others = np.arange(n)
        others = others[(others != i) & (others != j)]
        ai, aj = permutation[i], permutation[j]
        ak = permutation[others]
        old = logp[i, others, reference[ai, ak]] + logp[j, others, reference[aj, ak]]
        new = logp[i, others, reference[aj, ak]] + logp[j, others, reference[ai, ak]]
        return float((new - old).sum())

    for _ in range(max_rounds):
        best_gain, best_pair = 1e-9, None
        for element in np.unique(types):
            positions = np.flatnonzero(types == element)
            for offset, i in enumerate(positions):
                for j in positions[offset + 1:]:
                    gain = swap_gain(int(i), int(j))
                    if gain > best_gain:
                        best_gain, best_pair = gain, (int(i), int(j))
        if best_pair is None:
            break
        i, j = best_pair
        permutation[i], permutation[j] = permutation[j], permutation[i]
    return permutation
