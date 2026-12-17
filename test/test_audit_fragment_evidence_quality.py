import numpy as np

from src.audit_fragment_evidence_quality import _joint_evidence_bin_report


def test_joint_evidence_bins_report_pooled_and_equal_spectrum_precision():
    rows = np.asarray([
        [0.05, 0.80, 1.0, 1.0, 0.0],
        [0.20, 0.80, 0.0, 0.0, 0.0],
        [2.00, 0.80, 1.0, 1.0, 1.0],
        [4.00, 0.30, 0.0, 0.0, 1.0],
    ])
    report = _joint_evidence_bin_report(
        rows,
        (0.0, 0.1, 1.0, 3.0, float("inf")),
        ("<0.1", "0.1–<1", "1–<3", "≥3"),
        (0.0, 0.25, 0.5, 0.75, 1.0),
        ("<0.25", "0.25–<0.5", "0.5–<0.75", "≥0.75"),
    )
    cells = {(cell["x_bin"], cell["y_bin"]): cell for cell in report["cells"]}
    low_peak_high_confidence = cells[("0.1–<1", "≥0.75")]
    assert low_peak_high_confidence["count"] == 1
    assert low_peak_high_confidence["bond_precision"] == 0.0
    assert low_peak_high_confidence["equal_spectrum_bond_precision"] == 0.0
    medium_peak_high_confidence = cells[("1–<3", "≥0.75")]
    assert medium_peak_high_confidence["bond_precision"] == 1.0
    assert medium_peak_high_confidence["bond_type_accuracy_given_true_bond"] == 1.0
    assert cells[("<0.1", "≥0.75")]["count"] == 1
