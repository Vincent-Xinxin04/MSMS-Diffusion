"""Compare inference guidance variants on the fixed NIST20 validation subset."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from src.evaluate_bond_ranking import DEFAULT_STUDY, _file_state
from src.study_nist20 import SPLIT_DIR, _paired_comparison


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "valence_only": ["model.lambda0=0"],
    "no_correction": ["model.guidance=none"],
}


def _required_study_files(study: Path) -> tuple[Path, ...]:
    full = study / "full"
    return (
        full / "latest.pt",
        full / "run_config.yaml",
        study / "data/validation_inputs.jsonl.gz",
        SPLIT_DIR / "references/validation_references.json.gz",
        full / "validation_inference.json",
        full / "validation_inference.json.progress.jsonl",
    )


def _resolve_study_dir(requested: Path | None) -> Path:
    if requested is not None:
        study = requested.expanduser().resolve()
        missing = [str(path) for path in _required_study_files(study) if not path.is_file()]
        if missing:
            raise FileNotFoundError("指定的 study 缺少必要结果文件:\n" + "\n".join(missing))
        return study

    checkpoints = ROOT / "checkpoints"
    candidates = {DEFAULT_STUDY.resolve()}
    candidates.update(path.resolve() for path in checkpoints.glob("study_nist20_seed42*"))
    valid = [study for study in candidates
             if all(path.is_file() for path in _required_study_files(study))]
    preferred = DEFAULT_STUDY.resolve()
    if preferred in valid:
        return preferred
    if len(valid) == 1:
        return valid[0]
    if len(valid) > 1:
        raise ValueError("找到多个完整 study 目录，请用 --study-dir 指定一个:\n"
                         + "\n".join(str(path) for path in sorted(valid)))
    details = []
    for study in sorted(candidates):
        missing = [str(path) for path in _required_study_files(study) if not path.is_file()]
        details.append(f"{study}:\n  " + "\n  ".join(missing))
    raise FileNotFoundError("没有找到包含完整采样基线的 study 目录。检查项如下:\n"
                            + "\n".join(details))


def _read_progress(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run(command: list[str], env: dict[str, str]) -> None:
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=None,
                        help="study 目录；默认自动查找已有的 study_nist20_seed42* 结果")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--samples-per-input", type=int, default=5)
    parser.add_argument("--final-step-attempts", type=int, default=8)
    args = parser.parse_args()
    if args.gpu < 0 or min(args.max_samples, args.samples_per_input, args.final_step_attempts) < 1:
        parser.error("GPU 编号必须非负，其余采样预算必须为正数")
    study = _resolve_study_dir(args.study_dir)
    print(f"使用 study 目录：{study}", flush=True)
    arm = study / "full"
    checkpoint = arm / "latest.pt"
    config = arm / "run_config.yaml"
    inputs = study / "data/validation_inputs.jsonl.gz"
    references = SPLIT_DIR / "references/validation_references.json.gz"
    baseline = arm / "validation_inference.json"
    baseline_progress = Path(str(baseline) + ".progress.jsonl")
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
