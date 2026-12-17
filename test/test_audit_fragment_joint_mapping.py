import numpy as np

from src.audit_fragment_joint_mapping import (
    _injective_assignment,
    _selected_and_any,
    _set_metrics,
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

