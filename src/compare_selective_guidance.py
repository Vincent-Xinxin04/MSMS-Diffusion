"""Compare inference-only fragment correction gates on one frozen checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from src.experiment_nist20 import check_gpus
from src.experiment_report_nist20 import _paired_interval, _per_molecule, _records
from src.experiment_subset_nist20 import ROOT
from src.sample import _file_signature


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ranked", action="store_true",
                        help="只比较 normal 与 ranked_valence，复用已有 normal 结果")
    parser.add_argument("--ranked-ratio", type=float, default=1.0)
    parser.add_argument("--ranked-retain", type=float, default=0.0)
    parser.add_argument("--ranked-valence-weight", type=float, default=1.0)
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third_cascade_fullencoder_v2")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third" / "data")
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error("--max-samples 必须大于零")
    if not 0 < args.ranked_ratio < float("inf"):
        parser.error("--ranked-ratio 必须是有限正数")
    if not 0 <= args.ranked_retain <= 1 or not 0 <= args.ranked_valence_weight < float("inf"):
        parser.error("ranked-retain 必须在 0..1，ranked-valence-weight 必须是有限非负数")
    check_gpus([args.gpu])
    stage = args.run_dir / f"seed{args.seed}" / "cascade_supervised"
    checkpoint = stage / "latest.pt"
    config = stage / "run_config.yaml"
    samples = args.data_dir / "validation_inputs.jsonl.gz"
    references = args.data_dir / "validation_references.json.gz"
    baseline = (args.run_dir / "diagnostics" /
                f"fragment_evidence_seed{args.seed}_n{args.max_samples}" /
                "normal.json.progress.jsonl")
    if not baseline.is_file():
        baseline = stage / "validation_samples.json.progress.jsonl"
    for path in (checkpoint, config, samples, references, baseline):
        if not path.is_file():
            raise FileNotFoundError(path)

    baseline_state = Path(str(baseline).removesuffix(".progress.jsonl") + ".state.json")
    if not baseline_state.is_file():
        raise FileNotFoundError(baseline_state)
    signature = json.loads(baseline_state.read_text(encoding="utf-8"))["signature"]
    expected = {"checkpoint": _file_signature(str(checkpoint)),
                "samples": _file_signature(str(samples)),
                "references": _file_signature(str(references)),
                "seed": args.seed, "samples_per_input": 5,
                "final_step_attempts": 8}
    mismatched = [name for name, value in expected.items() if signature.get(name) != value]
    if signature.get("max_samples") not in (None, args.max_samples):
        mismatched.append("max_samples")
    if mismatched or signature.get("experiment", {}).get("fragment_evidence_control", "normal") != "normal":
        raise ValueError(f"已有 normal 基线与当前实验输入不一致: {mismatched or ['experiment']}")

    baseline_rows = _records(baseline)
    if len(baseline_rows) < args.max_samples or baseline_rows[args.max_samples - 1]["input_index"] != args.max_samples - 1:
        raise ValueError(f"normal 基线至少需要前 {args.max_samples} 条连续谱图，实际 {len(baseline_rows)} 条")
    baseline_rows = baseline_rows[:args.max_samples]
    prefix = "ranked_guidance" if args.ranked else "selective_guidance"
    setting = (f"_r{args.ranked_ratio:g}_keep{args.ranked_retain:g}_vw{args.ranked_valence_weight:g}"
               if args.ranked else "")
    output_dir = args.run_dir / "diagnostics" / f"{prefix}_seed{args.seed}_n{args.max_samples}{setting}"
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    rows_by_mode = {}
    failures = {}
    modes = ("normal", "ranked_valence") if args.ranked else ("normal", "support", "support_valence")
    for mode in modes:
        if mode == "normal":
            progress = baseline
        else:
            output = output_dir / f"{mode}.json"
            progress = Path(str(output) + ".progress.jsonl")
            if not output.is_file():
                command = [sys.executable, "-m", "src.sample", "--config", str(config),
                           "--checkpoint", str(checkpoint), "--samples", str(samples),
                           "--reference-file", str(references), "--output", str(output),
                           "--device", "cuda", "--seed", str(args.seed),
                           "--samples-per-input", "5", "--final-step-attempts", "8",
                           "--max-samples", str(args.max_samples)]
                if progress.is_file():
                    command.append("--resume")
                command.extend(("--set", f"model.selective_fragment_guidance={mode}"))
                if args.ranked:
                    command.append(f"model.ranked_support_ratio={args.ranked_ratio}")
                    command.append(f"model.ranked_positive_retain={args.ranked_retain}")
                    command.append(f"model.ranked_valence_weight={args.ranked_valence_weight}")
                print("$ " + " ".join(command), flush=True)
                subprocess.run(command, cwd=ROOT, env=environment, check=True)
        if not progress.is_file():
            raise FileNotFoundError(progress)
        rows, failure_counts = _per_molecule(_records(progress))
        if len(rows) != args.max_samples:
            raise ValueError(f"{mode}: 期望 {args.max_samples} 条，实际 {len(rows)} 条")
        rows_by_mode[mode] = {row["input_index"]: row for row in rows}
        failures[mode] = dict(failure_counts)

    indices = set(rows_by_mode["normal"])
    if any(set(rows) != indices for rows in rows_by_mode.values()):
        raise ValueError("三种修正模式的谱图索引不一致")
    metrics = ("raw_morgan_top5", "raw_validity", "connected_formula_at5")
    summary = {
        "protocol": "same_checkpoint_same_spectra_seed_inference_only_selective_guidance",
        "checkpoint": str(checkpoint.resolve()), "seed": args.seed,
        "checkpoint_signature": _file_signature(str(checkpoint)),
        "spectra": len(indices), "modes": {}, "paired_vs_normal": {},
        "failure_counts": failures,
        "normal_progress": str(baseline.resolve()),
        "note": "Inference-only gates; no model weights changed. Support restricts the learned delta to projected local edges; support_valence additionally penalizes added expected valence excess on those edges.",
    }
    for mode, rows in rows_by_mode.items():
        summary["modes"][mode] = {
            name: sum(rows[index][name] or 0 for index in indices) / len(indices)
            for name in metrics
        }
    for mode in modes[1:]:
        summary["paired_vs_normal"][mode] = {
            name: _paired_interval([
                rows_by_mode[mode][index][name] - rows_by_mode["normal"][index][name]
                for index in sorted(indices)
            ], args.seed)
            for name in metrics
        }
    destination = output_dir / "comparison.json"
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"选择性修正配对报告: {destination}", flush=True)
    for mode, values in summary["modes"].items():
        print(f"{mode}: Morgan@5={values['raw_morgan_top5']:.4f}, "
              f"validity={values['raw_validity']:.4f}, "
              f"connected_formula@5={values['connected_formula_at5']:.4f}", flush=True)


if __name__ == "__main__":
    main()
