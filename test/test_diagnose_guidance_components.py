import json
import tempfile
import unittest
from pathlib import Path

from src.diagnose_guidance_components import _command


class GuidanceComponentsTests(unittest.TestCase):
    def test_reuses_anchor_sampling_parameters(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            full = run_dir / "seed42" / "full"
            full.mkdir(parents=True)
            anchor = full / "lambda0_trace128.json"
            anchor.write_text("{}", encoding="utf-8")
            signature = {
                "checkpoint": {"path": "/saved/full/latest.pt"},
                "samples": {"path": "/saved/validation_inputs.jsonl.gz"},
                "references": {"path": "/saved/validation_references.json.gz"},
                "seed": 42, "max_samples": 128, "samples_per_input": 5,
                "final_step_attempts": 8, "diagnostic_graph_limit": 100,
                "trace_steps": [1, 50, 500],
            }
            Path(str(anchor) + ".state.json").write_text(
                json.dumps({"signature": signature}), encoding="utf-8")
            command, output = _command(run_dir, 42, 128)
            self.assertEqual(output.name, "guidance_none_trace128.json")
            self.assertEqual(command[-2:], ["--set", "model.guidance=none"])
            self.assertIn("/saved/validation_inputs.jsonl.gz", command)
            self.assertIn("--reference-file", command)
            self.assertIn("--trace-steps", command)
            self.assertNotIn("--resume", command)
            Path(str(output) + ".state.json").write_text("{}", encoding="utf-8")
            command, _ = _command(run_dir, 42, 128)
            self.assertIn("--resume", command)


if __name__ == "__main__":
    unittest.main()
