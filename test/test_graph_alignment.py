import numpy as np

from src.graph_alignment import align_reference_to_prediction


def test_recovers_permuted_reference_bonds_without_crossing_atom_types():
    atom_types = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    reference = np.zeros((5, 5), dtype=np.int64)
    for i, j, bond in ((0, 1, 1), (1, 2, 2), (0, 3, 1), (2, 4, 1)):
        reference[i, j] = reference[j, i] = bond
    hidden_mapping = np.array([2, 0, 1, 4, 3])
    predicted_classes = reference[np.ix_(hidden_mapping, hidden_mapping)]
    probabilities = np.full((5, 5, 5), 0.0025, dtype=np.float64)
    for i in range(5):
        for j in range(5):
            probabilities[i, j, predicted_classes[i, j]] = 0.99
    found = align_reference_to_prediction(probabilities, reference, atom_types)
    np.testing.assert_array_equal(atom_types[found], atom_types)
    np.testing.assert_array_equal(reference[np.ix_(found, found)], predicted_classes)
