import numpy as np

from src.audit_fragment_joint_mapping import (
    _injective_assignment,
    _top_k_injective_assignments,
    _selected_and_any,
    _set_metrics,
    _top_k_bond_aware_assignments,
    _valid_mappings,
)


def test_injective_assignment_resolves_parent_atom_collisions():
    scores = np.array([[5.0, 4.0], [5.0, 1.0]])
    assignment = _injective_assignment(scores, unmatched_score=0.0)
    assert assignment.tolist() == [1, 0]
    assert len(set(assignment.tolist())) == 2


def test_injective_assignment_can_leave_a_local_atom_unmatched():
    scores = np.array([[-0.1, -0.5], [2.0, 1.0]])
    assignment = _injective_assignment(scores, unmatched_score=0.0)
    assert assignment.tolist() == [-1, 0]


def test_top_k_joint_assignments_are_ordered_injective_and_normalized():
    scores = np.array([[4.0, 3.0], [3.5, 1.0]])
    hypotheses = _top_k_injective_assignments(scores, unmatched_score=0.0, k=8)
    assert len(hypotheses) == 7
    log_scores = [row[1] for row in hypotheses]
    assert log_scores == sorted(log_scores, reverse=True)
    assignments = [tuple(row[0].tolist()) for row in hypotheses]
    assert len(assignments) == len(set(assignments))
    for assignment in assignments:
        parents = [parent for parent in assignment if parent >= 0]
        assert len(parents) == len(set(parents))
    np.testing.assert_allclose(sum(row[2] for row in hypotheses), 1.0)
    assert assignments[0] == (1, 0)


def test_top_k_matches_exhaustive_small_assignment_scores():
    scores = np.array([[0.2, 0.9], [1.1, -0.3]])
    unmatched = -0.15
    hypotheses = _top_k_injective_assignments(scores, unmatched_score=unmatched, k=10)
    exhaustive = []
    for first in (-1, 0, 1):
        for second in (-1, 0, 1):
            parents = [value for value in (first, second) if value >= 0]
            if len(parents) != len(set(parents)):
                continue
            score = sum(
                unmatched if parent < 0 else scores[row, parent]
                for row, parent in enumerate((first, second))
            )
            exhaustive.append(((first, second), score))
    exhaustive.sort(key=lambda row: row[1], reverse=True)
    assert [tuple(row[0].tolist()) for row in hypotheses] == [
        assignment for assignment, _ in exhaustive
    ]
    np.testing.assert_allclose(
        [row[1] for row in hypotheses], [score for _, score in exhaustive]
    )


def test_top_k_joint_assignment_private_dustbins_allow_multiple_unmatched_rows():
    hypotheses = _top_k_injective_assignments(
        np.array([[-1.0], [-2.0]]), unmatched_score=0.0, k=4,
    )
    assert hypotheses[0][0].tolist() == [-1, -1]
    assert hypotheses[0][2] >= hypotheses[1][2]


def test_bond_compatibility_can_rerank_whole_mapping_hypotheses():
    unary = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]])
    local_edges = np.array([[0, 1], [1, 2], [0, 2]])
    local_bonds = np.eye(2)[[1, 0, 0]]
    parent_bonds = np.zeros((3, 3, 2), dtype=np.float64)
    parent_bonds[..., 0] = 1.0
    parent_bonds[1, 2] = parent_bonds[2, 1] = [0.0, 1.0]

    unary_only = _top_k_bond_aware_assignments(
        unary, -10.0, np.array([0, 1, 2]), local_edges, local_bonds,
        parent_bonds, compatibility_weight=0.0, k=4,
        beam_width=64, parent_candidate_count=3,
    )
    bond_aware = _top_k_bond_aware_assignments(
        unary, -10.0, np.array([0, 1, 2]), local_edges, local_bonds,
        parent_bonds, compatibility_weight=1.0, k=4,
        beam_width=64, parent_candidate_count=3,
    )
    assert unary_only[0][0].tolist() == [0, 1, 2]
    assert bond_aware[0][0].tolist() in ([1, 2, 0], [2, 1, 0])
    np.testing.assert_allclose(sum(row[2] for row in bond_aware), 1.0)


def test_set_metrics_and_alternative_mapping_exact_match():
    assert _set_metrics({2, 5}, {2, 5}) == {
        "precision": 1.0, "recall": 1.0, "f1": 1.0, "exact": 1.0,
    }
    selected, any_slot = _selected_and_any(
        predictions_by_slot=[{1, 2}, {4, 5}],
        selected_slot=0,
        targets=[{4, 5}, {8, 9}],
    )
    assert selected["exact"] == 0.0
    assert any_slot["exact"] == 1.0


def test_duplicate_parent_indices_make_an_annotation_mapping_invalid():
    assert _valid_mappings([[1, 2], [2, 2], [3, 8]], local_count=4, parent_count=8) == [
        {1, 2},
    ]

