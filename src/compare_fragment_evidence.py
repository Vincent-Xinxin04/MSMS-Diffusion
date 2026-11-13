"""Paired inference controls for one trained cascade checkpoint; no retraining."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third_cascade_fullencoder_v2")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third" / "data")
    args = parser.parse_args()
    if args.max_samples < 1:
        parser.error("--max-samples 必须大于零")
    check_gpus([args.gpu])
    stage = args.run_dir / f"seed{args.seed}" / "cascade_supervised"
    checkpoint = stage / "latest.pt"
    config = stage / "run_config.yaml"
    samples = args.data_dir / "validation_inputs.jsonl.gz"
    references = args.data_dir / "validation_references.json.gz"
    for path in (checkpoint, config, samples, references):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir = args.run_dir / "diagnostics" / f"fragment_evidence_seed{args.seed}_n{args.max_samples}"
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    rows_by_mode = {}
    failures = {}
    for mode in ("normal", "zero", "rotate"):
        output = output_dir / f"{mode}.json"
        progress = Path(str(output) + ".progress.jsonl")
        if not output.is_file():
            command = [sys.executable, "-m", "src.sample", "--config", str(config),
                       "--checkpoint", str(checkpoint), "--samples", str(samples),
                       "--reference-file", str(references), "--output", str(output),
                       "--device", "cuda", "--seed", str(args.seed),
                       "--samples-per-input", "5", "--final-step-attempts", "8",
                       "--max-samples", str(args.max_samples),
                       "--set", f"model.fragment_evidence_control={mode}"]
            if progress.is_file():
                command.insert(-2, "--resume")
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
        raise ValueError("三种证据模式的谱图索引不一致")
    metrics = ("raw_morgan_top5", "raw_validity", "connected_formula_at5")
    summary = {
        "protocol": "same_checkpoint_same_spectra_seed_evidence_intervention",
        "checkpoint": str(checkpoint.resolve()), "seed": args.seed,
        "spectra": len(indices), "modes": {}, "paired_vs_normal": {},
        "failure_counts": failures,
        "control_note": "rotate reassigns projected evidence to other parent atoms; it is an alignment control, not a chemically valid alternative fragment hypothesis",
    }
    for mode, rows in rows_by_mode.items():
        summary["modes"][mode] = {
            name: sum(rows[index][name] or 0 for index in indices) / len(indices)
            for name in metrics
        }
    for mode in ("zero", "rotate"):
        summary["paired_vs_normal"][mode] = {
            name: _paired_interval([
                rows_by_mode[mode][index][name] - rows_by_mode["normal"][index][name]
                for index in sorted(indices)
            ], args.seed)
            for name in metrics
        }
    destination = output_dir / "comparison.json"
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"配对证据对照: {destination}", flush=True)
    for mode, values in summary["modes"].items():
        print(f"{mode}: Morgan@5={values['raw_morgan_top5']:.4f}, "
              f"validity={values['raw_validity']:.4f}, "
              f"connected_formula@5={values['connected_formula_at5']:.4f}", flush=True)


if __name__ == "__main__":
    main()
