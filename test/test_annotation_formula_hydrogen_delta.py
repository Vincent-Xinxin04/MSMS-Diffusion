from data_processing.annotate_icicle_msms import _adjust_formula_counts


def test_hydrogen_delta_adds_hydrogen_when_fragment_formula_has_none():
    assert dict(_adjust_formula_counts({"C": 2}, "H", 1)) == {"C": 2, "H": 1}


def test_hydrogen_delta_can_remove_hydrogen_from_fragment_formula():
    assert dict(_adjust_formula_counts({"C": 2}, "H", -1)) == {"C": 2, "H": -1}
