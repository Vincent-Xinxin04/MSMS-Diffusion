"""Compare free-running generation from original and edge-residual NIST20 models."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit.Chem import rdFingerprintGenerator

from src.analyze_raw_generation import _analyze
from src.compare_guidance_nist20 import _read_progress
from src.evaluate_bond_ranking import DEFAULT_STUDY, _file_state
from src.study_nist20 import SPLIT_DIR, _paired_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu 必须非负")
    study = args.study_dir.resolve()
    plan = json.loads((study / "plan.json").read_text(encoding="utf-8"))
    original = study / "full/validation_inference.json"
    residual_dir = study / "full_edge_residual"
    generated = residual_dir / "validation_inference.json"
    inputs = study / "data/validation_inputs.jsonl.gz"
    reference = SPLIT_DIR / "references/validation_references.json.gz"
    checkpoint = residual_dir / "latest.pt"
    config = residual_dir / "run_config.yaml"
    for path in (original, Path(str(original) + ".progress.jsonl"), inputs,
                 reference, checkpoint, config):
        if not path.is_file():
            raise FileNotFoundError(path)
    budget = int(plan["samples_per_input"])
    count = int(plan["eval_molecules"])
    attempts = int(plan["final_step_attempts"])
    if budget != 5:
        raise ValueError("原始结构分析目前要求 study 的 samples_per_input=5")
    old_payload = json.loads(original.read_text(encoding="utf-8"))
    if (int(old_payload["metrics"].get("samples_per_input", -1)) != budget
            or int(old_payload["metrics"].get("spectrum_count", -1)) != count
            or int(old_payload["metrics"].get("final_step_attempts_per_candidate", -1)) != attempts):
        raise ValueError("原 full 生成结果与 study 采样预算不一致")
    signature = {"original": _file_state(original), "original_progress": _file_state(
        Path(str(original) + ".progress.jsonl")), "checkpoint": _file_state(checkpoint),
        "config": _file_state(config), "inputs": _file_state(inputs),
        "reference": _file_state(reference), "seed": int(plan["seed"]),
        "samples_per_input": budget, "max_samples": count,
        "final_step_attempts": attempts}
    diagnostics = study / "diagnostics/edge_residual_inference"
    diagnostics.mkdir(parents=True, exist_ok=True)
    signature_path = diagnostics / "plan.json"
    if signature_path.is_file() and json.loads(signature_path.read_text(encoding="utf-8")) != signature:
        raise ValueError("现有生成对照使用另一组输入或检查点；请保留旧结果并使用新目录")
    signature_path.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    if not generated.is_file():
        command = [sys.executable, "-m", "src.sample", "--config", str(config),
                   "--checkpoint", str(checkpoint), "--samples", str(inputs),
                   "--reference-file", str(reference), "--output", str(generated),
                   "--device", "cuda", "--seed", str(plan["seed"]),
                   "--samples-per-input", str(budget), "--final-step-attempts", str(attempts),
                   "--max-samples", str(count)]
        if Path(str(generated) + ".state.json").is_file():
            command.append("--resume")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env["OMP_NUM_THREADS"] = "1"
        print("$ " + subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, check=True, env=env)
    new_payload = json.loads(generated.read_text(encoding="utf-8"))
    old_progress_path = Path(str(original) + ".progress.jsonl")
    new_progress_path = Path(str(generated) + ".progress.jsonl")
    old_progress = _read_progress(old_progress_path)
    new_progress = _read_progress(new_progress_path)
    paired = _paired_comparison(old_payload["results"], new_payload["results"],
                                old_progress, new_progress, budget, int(plan["seed"]))
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    old_raw, old_summary = _analyze(old_progress_path, morgan)
    new_raw, new_summary = _analyze(new_progress_path, morgan)
    if ([row["input_index"] for row in old_raw] != [row["input_index"] for row in new_raw]
            or [row["reference_smiles"] for row in old_raw]
            != [row["reference_smiles"] for row in new_raw]):
        raise ValueError("原模型和残差模型的验证输入或参考结构不一致")
    rng = np.random.default_rng(int(plan["seed"]) + 9137)
    raw_differences = {}
    for metric in ("raw_morgan_top1", "raw_morgan_top5", "raw_rdk_top1",
                   "raw_rdk_top5", "formula_at5", "any_valid"):
        difference = np.asarray([new[metric] - old[metric]
                                 for old, new in zip(old_raw, new_raw)])
        indices = rng.integers(0, len(difference), size=(1000, len(difference)))
        raw_differences[metric] = {"residual_minus_original": float(difference.mean()),
                                   "paired_bootstrap_95pct": np.quantile(
                                       difference[indices].mean(axis=1), [0.025, 0.975]).tolist()}
    report = {"protocol": "same_validation_inputs_same_sampling_budget_original_vs_edge_residual",
              "plan": signature, "original_metrics": old_payload["metrics"],
              "residual_metrics": new_payload["metrics"], "paired_strict": paired,
              "original_raw": old_summary, "residual_raw": new_summary,
              "paired_raw": raw_differences}
    output = diagnostics / "comparison.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完整生成对照: {output}", flush=True)
    for key in ("raw_validity", "raw_formula_match", "Accuracy@1", "Accuracy@5"):
        item = paired[key]
        print(f"{key}: 原模型={item['global_only']:.4f} 残差模型={item['full']:.4f} "
              f"差={item['full_minus_global_only']:+.4f}", flush=True)
    for key in ("raw_morgan_top1", "raw_morgan_top5", "connected_fraction_among_valid"):
        print(f"{key}: 原模型={old_summary[key]:.4f} 残差模型={new_summary[key]:.4f}", flush=True)


if __name__ == "__main__":
    main()
