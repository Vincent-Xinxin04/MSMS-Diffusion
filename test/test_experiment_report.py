"""Report must handle nonempty SMILES that RDKit cannot parse."""

import pytest

pytest.importorskip("rdkit")

from src.experiment_report_nist20 import _per_molecule


def test_invalid_raw_smiles_is_counted_without_crashing():
    rows = [{
        "input_index": 0,
        "formula": "C2H6O",
        "reference": "CCO",
        "sampled_candidates": [
            {"raw_smiles": "CCO", "formula_match": True, "ranking_score": 2},
            {"raw_smiles": "C1CC", "formula_match": False, "ranking_score": 1},
        ],
        "ranked_candidates": [{"smiles": "CCO"}],
    }]
    molecules, failures = _per_molecule(rows)
    assert len(molecules) == 1
    assert molecules[0]["raw_validity"] == 0.5
    assert molecules[0]["connected_formula_at5"] == 1
    assert failures["invalid_raw_smiles"] == 1
