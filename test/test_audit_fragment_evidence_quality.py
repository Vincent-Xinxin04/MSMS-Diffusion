import numpy as np
import torch
import unittest

from src.audit_fragment_evidence_quality import (
    _iter_sample_window,
    _joint_evidence_bin_report,
)
from src.audit_fragment_correction import _source_conditioned_outcomes


class JointEvidenceBinReportTests(unittest.TestCase):
    def test_source_conditioned_outcomes_reports_fixes_and_harms(self):
        truth = torch.tensor([1, 0])
        base = torch.tensor([[0.8, 0.2], [0.8, 0.2]])
        guided = torch.tensor([[0.2, 0.8], [0.2, 0.8]])
        report = _source_conditioned_outcomes(
            truth, base, guided, torch.tensor([True, False])
        )
        self.assertEqual(report["pairs"], 1)
        self.assertEqual(report["fixed"], 1)
        self.assertEqual(report["harmed"], 0)
        self.assertEqual(report["changed"], 1)

    def test_sample_window_uses_fixed_offset_and_count(self):
        self.assertEqual(
            list(_iter_sample_window(list("abcdefgh"), 3, 2)),
            [(3, "d"), (4, "e")],
        )

    def test_sample_window_rejects_negative_bounds(self):
        with self.assertRaises(ValueError):
            list(_iter_sample_window([1, 2], -1, 1))

    def test_pooled_and_equal_spectrum_precision(self):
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
        self.assertEqual(low_peak_high_confidence["count"], 1)
        self.assertEqual(low_peak_high_confidence["bond_precision"], 0.0)
        self.assertEqual(low_peak_high_confidence["equal_spectrum_bond_precision"], 0.0)
        medium_peak_high_confidence = cells[("1–<3", "≥0.75")]
        self.assertEqual(medium_peak_high_confidence["bond_precision"], 1.0)
        self.assertEqual(
            medium_peak_high_confidence["bond_type_accuracy_given_true_bond"], 1.0
        )
        self.assertEqual(cells[("<0.1", "≥0.75")]["count"], 1)


if __name__ == "__main__":
    unittest.main()
