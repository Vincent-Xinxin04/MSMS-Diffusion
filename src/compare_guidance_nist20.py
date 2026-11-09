"""Compare inference guidance variants on the fixed NIST20 validation subset."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from src.evaluate_bond_ranking import DEFAULT_STUDY, _file_state
from src.study_nist20 import _paired_comparison


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "valence_only": ["model.lambda0=0"],
    "no_correction": ["model.guidance=none"],
}


def _read_progress(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run(command: list[str], env: dict[str, str]) -> None:
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--samples-per-input", type=int, default=5)
    parser.add_argument("--final-step-attempts", type=int, default=8)
    args = parser.parse_args()
    if args.gpu < 0 or min(args.max_samples, args.samples_per_input, args.final_step_attempts) < 1:
        parser.error("GPU 编号必须非负，其余采样预算必须为正数")
    study = args.study_dir.resolve()
    arm = study / "full"
    checkpoint = arm / "latest.pt"
    config = arm / "run_config.yaml"
    inputs = study / "data/validation_inputs.jsonl.gz"
    references = study / "data/validation_references.json.gz"
    baseline = arm / "validation_inference.json"
    baseline_progress = Path(str(baseline) + ".progress.jsonl")
    required = (checkpoint, config, inputs, references, baseline, baseline_progress)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少 study 结果文件:\n" + "\n".join(missing))
    plan = {"checkpoint": _file_state(checkpoint), "config": _file_state(config),
            "inputs": _file_state(inputs), "references": _file_state(references),
            "baseline": _file_state(baseline), "seed": args.seed, "gpu": args.gpu,
            "max_samples": args.max_samples, "samples_per_input": args.samples_per_input,
            "final_step_attempts": args.final_step_attempts, "overrides": VARIANTS}
    out_dir = study / "diagnostics/guidance_inference"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != json.loads(json.dumps(plan)):
        raise ValueError(f"已有对照使用不同参数或检查点：{out_dir}")
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["OMP_NUM_THREADS"] = "1"
    baseline_payload = json.loads(baseline.read_text(encoding="utf-8"))
    baseline_progress_rows = _read_progress(baseline_progress)
    outputs = {"full_original": baseline_payload}
    progress = {"full_original": baseline_progress_rows}
    for name, overrides in VARIANTS.items():
        output = out_dir / f"{name}.json"
        progress_path = Path(str(output) + ".progress.jsonl")
        state_path = Path(str(output) + ".state.json")
        if not output.is_file():
            command = [sys.executable, "-m", "src.sample", "--config", str(config),
                       "--checkpoint", str(checkpoint), "--samples", str(inputs),
                       "--reference-file", str(references), "--output", str(output),
                       "--device", "cuda", "--seed", str(args.seed),
                       "--samples-per-input", str(args.samples_per_input),
                       "--final-step-attempts", str(args.final_step_attempts),
                       "--max-samples", str(args.max_samples), "--set", *overrides]
            if state_path.exists():
                command.append("--resume")
            _run(command, env)
        outputs[name] = json.loads(output.read_text(encoding="utf-8"))
        progress[name] = _read_progress(progress_path)

    baseline_rows = baseline_payload["results"]
    budget = args.samples_per_input
    report = {"protocol": "same_checkpoint_same_validation_inputs_same_sampling_budget",
              "plan": plan, "variants": {"full_original": baseline_payload["metrics"]},
              "paired_vs_full_original": {}}
    for name in VARIANTS:
        report["variants"][name] = outputs[name]["metrics"]
        report["paired_vs_full_original"][name] = _paired_comparison(
            baseline_rows, outputs[name]["results"],
            baseline_progress_rows, progress[name], budget, args.seed)
    summary_path = out_dir / "comparison.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"推理修正对照完成：{summary_path}", flush=True)
    for name in VARIANTS:
        diff = report["paired_vs_full_original"][name]
        print(f"{name}: validity Δ={diff['raw_validity']['full_minus_global_only']:+.3f}; "
              f"formula Δ={diff['raw_formula_match']['full_minus_global_only']:+.3f}; "
              f"Accuracy@1 Δ={diff['Accuracy@1']['full_minus_global_only']:+.3f}; "
              f"Accuracy@5 Δ={diff['Accuracy@5']['full_minus_global_only']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
