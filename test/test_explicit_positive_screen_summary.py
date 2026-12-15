import json
import subprocess
import tempfile
import unittest
from pathlib import Path


class ExplicitPositiveScreenSummaryTests(unittest.TestCase):
    def test_summary_uses_final_rank_not_candidate_generation_index(self):
        runner = Path(__file__).resolve().parents[1] / (
            "experiment_records/run_explicit_positive_guidance_screen_20261215.sh"
        )
        script = runner.read_text(encoding="utf-8")
        python_blocks = []
        in_block = False
        current = []
        for line in script.splitlines():
            if line.startswith("python - ") and "<<'PY'" in line:
                in_block = True
                current = []
            elif in_block and line == "PY":
                python_blocks.append("\n".join(current))
                in_block = False
            elif in_block:
                current.append(line)
        self.assertEqual(len(python_blocks), 2)
        summary_code = python_blocks[-1]

        base = {
            "metrics": {},
            "results": [
                {"input_index": 0, "candidate_index": 0, "rank": 2,
                 "reference": "CC", "smiles": "CC"},
                {"input_index": 0, "candidate_index": 1, "rank": 1,
                 "reference": "CC", "smiles": "C"},
            ],
        }
        treatment = {
            "metrics": {},
            "results": [
                {"input_index": 0, "candidate_index": 0, "rank": 1,
                 "reference": "CC", "smiles": "CC"},
                {"input_index": 0, "candidate_index": 1, "rank": 2,
                 "reference": "CC", "smiles": "C"},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for name in ("base36", "stage3_control", "positive_w050",
                         "positive_w100", "positive_w200"):
                arm = treatment if name == "positive_w050" else base
                arm_dir = out / name
                arm_dir.mkdir()
                (arm_dir / "predictions.json").write_text(json.dumps(arm))
                (arm_dir / "predictions.json.chain_summary.json").write_text(
                    json.dumps({"steps": {}})
                )
            subprocess.run(
                ["python", "-c", summary_code, str(out)], check=True,
                capture_output=True, text=True,
            )
            result = json.loads((out / "summary.json").read_text())
        self.assertEqual(result["per_input"]["base36"]["0"]["top1"], False)
        self.assertEqual(result["per_input"]["positive_w050"]["0"]["top1"], True)
        self.assertEqual(result["paired_exact_hits"]["positive_w050"]["top1"]["arm_hits"], 1)
        self.assertEqual(result["per_input"]["base36"]["0"]["first_exact_rank"], 2)
        self.assertEqual(result["per_input"]["positive_w050"]["0"]["first_exact_rank"], 1)


if __name__ == "__main__":
    unittest.main()
