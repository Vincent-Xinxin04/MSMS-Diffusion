import unittest

from src.compare_guidance_strength import _paired, _validate_aligned


class CompareGuidanceStrengthTests(unittest.TestCase):
    def test_paired_uses_matching_spectra(self):
        left = [{"input_index": i, "formula": "C2H6O", "reference": "CCO",
                 "raw_morgan_top5": value, "raw_validity": 0.2,
                 "connected_formula_at5": 0, "formula_match_rate": 0,
                 "valence_failures_per_spectrum": 4,
                 "kekulize_failures_per_spectrum": 1}
                for i, value in enumerate((0.1, 0.2, 0.3))]
        right = [dict(row, raw_morgan_top5=value, raw_validity=0.4)
                 for row, value in zip(left, (0.2, 0.1, 0.4))]
        result = _paired(left, right, 42)
        self.assertAlmostEqual(result["raw_morgan_top5"]["mean"], 1 / 30)
        self.assertEqual(result["raw_morgan_top5_wins_losses_ties"],
                         {"wins": 2, "losses": 1, "ties": 0})

    def test_rejects_unpaired_reference(self):
        a = [{"input_index": 0, "formula": "C2H6O", "reference": "CCO"}]
        b = [dict(a[0], reference="COC")]
        with self.assertRaisesRegex(ValueError, "未对齐"):
            _validate_aligned(a, b)


if __name__ == "__main__":
    unittest.main()
