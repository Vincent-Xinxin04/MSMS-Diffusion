import numpy as np

from src.audit_fragment_slot_graph import (
    _canonical_parent_subgraph,
    _mapping_graph_match,
    _seeded_reservoir_sample,
)


def _permuted_example():
    slots, local_nodes, parent_nodes = 2, 3, 3
    mapping_scores = np.full((slots, local_nodes, parent_nodes), -10.0)
    # The correct assignment is row 0 -> parent 2, row 1 -> parent 0,
    # row 2 -> parent 1, which checks that the score is permutation invariant.
    mapping_scores[0, 0, 2] = 10.0
    mapping_scores[0, 1, 0] = 10.0
    mapping_scores[0, 2, 1] = 10.0
    active = np.full((slots, local_nodes), 0.1)
    active[0] = [0.9, 0.8, 0.95]
    atom_prediction = np.zeros((slots, local_nodes), dtype=np.int64)
    atom_prediction[0] = [2, 0, 1]
    bond_prediction = np.zeros((slots, local_nodes, local_nodes), dtype=np.int64)
    bond_prediction[0, 1, 2] = bond_prediction[0, 2, 1] = 1
    bond_prediction[0, 0, 2] = bond_prediction[0, 2, 0] = 2
    parent_atom_types = np.array([0, 1, 2])
    parent_bonds = np.zeros((parent_nodes, parent_nodes), dtype=np.int64)
    parent_bonds[0, 1] = parent_bonds[1, 0] = 1
    parent_bonds[1, 2] = parent_bonds[2, 1] = 2
    return (
        mapping_scores, active, atom_prediction, bond_prediction,
        parent_atom_types, parent_bonds,
    )


def test_mapping_graph_match_is_atom_order_invariant():
    arrays = _permuted_example()
    result = _mapping_graph_match([0, 1, 2], 0, *arrays)
    assert result is not None
    assert result["count"] is True
    assert result["element"] is True
    assert result["graph"] is True
    assert result["active_f1"] == 1.0
    assert result["element_accuracy"] == 1.0
    assert result["bond_accuracy"] == 1.0


def test_mapping_graph_match_rejects_extra_active_atom():
    arrays = list(_permuted_example())
    arrays[1][0, 3 - 1] = 0.9
    result = _mapping_graph_match([0, 1], 0, *arrays)
    assert result is not None
    assert result["count"] is False
    assert result["element"] is False
    assert result["graph"] is False


def test_seeded_reservoir_sample_is_reproducible_and_unique():
    records = list(range(100))
    first, population = _seeded_reservoir_sample(iter(records), 12, 43)
    second, second_population = _seeded_reservoir_sample(iter(records), 12, 43)
    assert population == second_population == 100
    assert first == second
    assert len(first) == len({index for index, _ in first}) == 12
    assert all(records[index] == value for index, value in first)


def test_parent_subgraph_signature_ignores_atom_numbering():
    atom_types = np.array([0, 1, 0, 0])
    bonds = np.zeros((4, 4), dtype=np.int64)
    bonds[0, 1] = bonds[1, 0] = 1
    bonds[1, 2] = bonds[2, 1] = 1
    names = ["C", "O"]
    first = _canonical_parent_subgraph([0, 1, 2], atom_types, bonds, names)
    second = _canonical_parent_subgraph([2, 1, 0], atom_types, bonds, names)
    different = _canonical_parent_subgraph([0, 1, 3], atom_types, bonds, names)
    assert first is not None
    assert first == second
    assert different != first
