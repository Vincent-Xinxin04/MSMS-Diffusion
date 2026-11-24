"""Check the shared Top-k scorer and five-candidate reporting protocol."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPRODUCTION = Path(__file__).resolve().parents[1] / "baseline" / "src" / "reproduction"
sys.path.insert(0, str(REPRODUCTION))
spec = importlib.util.spec_from_file_location("shared_evaluator", REPRODUCTION / "evaluate_predictions.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class Molecule:
    def __init__(self, smiles):
        self.smiles = smiles.smiles if isinstance(smiles, Molecule) else smiles

    def GetNumBonds(self):
        return max(len(self.smiles) - 1, 0)


class Chemistry:
    @staticmethod
    def MolFromSmiles(smiles):
        return Molecule(smiles) if smiles in {"CC", "C", "C.C"} else None

    @staticmethod
    def Mol(molecule):
        return Molecule(molecule)

    @staticmethod
    def SanitizeMol(molecule):
        return None

    @staticmethod
    def GetMolFrags(molecule):
        return molecule.smiles.split(".")

    @staticmethod
    def RemoveStereochemistry(molecule):
        return None

    @staticmethod
    def MolToSmiles(molecule, canonical=True):
        return molecule.smiles

    @staticmethod
    def MolToInchiKey(molecule):
        return {"CC": "TARGET", "C": "OTHER"}[molecule.smiles]

    @staticmethod
    def RDKFingerprint(molecule):
        return set(molecule.smiles)


class Morgan:
    @staticmethod
    def GetMorganFingerprintAsBitVect(molecule, radius, nBits):
        return set(molecule.smiles)


class Similarity:
    @staticmethod
    def TanimotoSimilarity(left, right):
        return len(left & right) / len(left | right) if left | right else 1.0


class Formula:
    @staticmethod
    def CalcMolFormula(molecule):
        return {"CC": "C2H6", "C": "CH4"}[molecule.smiles]


class Bits(set):
    def __init__(self, size):
        super().__init__()

    def SetBit(self, bit):
        self.add(bit)


class SharedEvaluationProtocolTests(unittest.TestCase):
    def test_skipping_mces_keeps_other_metrics_and_full_denominator(self):
        chemistry = (Chemistry, Morgan, Similarity, Formula, [], Bits,
                     lambda *args, **kwargs: (None, 2), object())
        without_mces = chemistry[:6] + (None, None)
        truth = {'sample_id': 's1', 'target_inchikey': 'TARGET',
                 'target_smiles': 'CC', 'target_formula': 'C2H6'}
        prediction = {'sample_id': 's1', 'candidates': [{'smiles': 'C'}, {'smiles': 'CC'}],
                      'inference_seconds': 2.0}
        scored = evaluator.evaluate_sample(truth, prediction, chemistry, 11)
        skipped = evaluator.evaluate_sample(truth, prediction, without_mces, 11)
        for key in scored:
            if key.startswith('mces@'):
                self.assertIsNone(skipped[key])
            else:
                self.assertEqual(scored[key], skipped[key], key)
        missing = {'sample_id': 's2', 'candidates': [], 'inference_seconds': 1.0}
        truth2 = {**truth, 'sample_id': 's2'}
        empty = evaluator.evaluate_sample(truth2, missing, without_mces, 11)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            truth_path, pred_path = root/'truth.jsonl', root/'prediction.jsonl'
            truth_path.write_text('\n'.join(json.dumps(r) for r in (truth, truth2))+'\n')
            pred_path.write_text('\n'.join(json.dumps(r) for r in (prediction, missing))+'\n')
            cache = evaluator._evaluation_cache_path('Example', truth_path, pred_path, 11, True)
            self.assertNotEqual(cache, evaluator._evaluation_cache_path('Example', truth_path, pred_path, 11))
            cache.parent.mkdir()
            cache.write_text('\n'.join(json.dumps({'index': i, 'sample_id': f's{i+1}',
                                                  'metrics': row}) for i, row in enumerate((skipped, empty)))+'\n')
            report = evaluator.evaluate_file('Example', truth_path, pred_path, 11, 1, root/'report',
                                             candidate_budget=10, skip_mces=True)
            self.assertEqual(report['samples'], 2)
            self.assertEqual(report['accuracy@5'], 0.5)
            self.assertEqual(report['mrr@10'], 0.25)
            self.assertEqual(report['coverage'], 0.5)
            self.assertEqual(report['mces_evaluation'], 'skipped')
            self.assertIsNone(report['mces@10'])

    def test_report_columns_follow_metric_groups(self):
        columns = evaluator.result_columns()
        self.assertEqual(columns[1:4], ["accuracy@1", "accuracy@5", "accuracy@10"])
        self.assertIn("formula_consistency@10", columns)
        self.assertIn("mrr@10", columns)

    def test_invalid_and_duplicate_slots_do_not_shift_top_k(self):
        chemistry = (Chemistry, Morgan, Similarity, Formula, [], Bits,
                     lambda *args, **kwargs: (None, 2), object())
        truth = {"sample_id": "s1", "target_inchikey": "TARGET",
                 "target_smiles": "CC", "target_formula": "C2H6"}
        prediction = {"sample_id": "s1", "candidates": [
            {"smiles": "C.C"}, {"smiles": "C"}, {"smiles": "CC"},
            {"smiles": "CC"}, None,
        ], "inference_seconds": 2.5}
        scores = evaluator.evaluate_sample(truth, prediction, chemistry, 11)
        self.assertEqual(scores["accuracy@1"], 0.0)
        self.assertEqual(scores["accuracy@5"], 1.0)
        self.assertEqual(scores["formula_consistency@1"], 0.0)
        self.assertEqual(scores["formula_consistency@10"], 1.0)
        self.assertEqual(scores["mrr@10"], 1 / 3)
        self.assertEqual(scores["coverage"], 0.0)

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            truth_path = directory / "truth.jsonl"
            prediction_path = directory / "prediction.jsonl"
            truth_path.write_text(json.dumps(truth) + "\n", encoding="utf-8")
            prediction_path.write_text(json.dumps(prediction) + "\n", encoding="utf-8")
            cache = evaluator._evaluation_cache_path("Ours", truth_path, prediction_path, 11)
            cache.parent.mkdir(parents=True)
            legacy_scores = {key: value for key, value in scores.items()
                             if key not in {"formula_consistency@1", "formula_consistency@10", "mrr@10"}}
            cache.write_text(json.dumps({"index": 0, "sample_id": "s1",
                                         "status": None, "metrics": legacy_scores}) + "\n", encoding="utf-8")
            report = evaluator.evaluate_file("Ours", truth_path, prediction_path, 11,
                                             1, directory / "report", candidate_budget=5)
            self.assertEqual(report["accuracy@5"], 1.0)
            self.assertEqual(report["formula_consistency@1"], 0.0)
            self.assertIsNone(report["accuracy@10"])
            self.assertIsNone(report["formula_consistency@10"])
            self.assertIsNone(report["mrr@10"])


if __name__ == "__main__":
    unittest.main()
