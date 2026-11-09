"""Train an input-edge residual ablation on an existing fixed NIST20 study subset."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from src.evaluate_bond_ranking import DEFAULT_STUDY
from src.utils import load_config


def _run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def _paired_report(original: Path, residual: Path, output: Path) -> None:
    before = [json.loads(line) for line in Path(str(original) + ".progress.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    after = [json.loads(line) for line in Path(str(residual) + ".progress.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if not before or len(before) != len(after):
        raise ValueError("两组诊断分子数不一致")
    if [row["inchikey"] for row in before] != [row["inchikey"] for row in after]:
        raise ValueError("两组诊断的分子顺序不一致")
    times = list(before[0]["timesteps"])
    report = {"protocol": "same_study_subset_same_noise_seeds_paired_full_models",
              "original": str(original), "residual": str(residual),
              "molecules": len(before), "by_timestep": {}}
    for step in times:
        metrics = {}
        for metric in ("average_precision", "top_m_recall", "degree_mae"):
            old = np.asarray([np.mean([draw[metric] for draw in row["timesteps"][step]["full"]])
                              for row in before])
            new = np.asarray([np.mean([draw[metric] for draw in row["timesteps"][step]["full"]])
                              for row in after])
            difference = new - old
            rng = np.random.default_rng(42 + int(step) * 1009)
            indices = rng.integers(0, len(difference), size=(1000, len(difference)))
            interval = np.quantile(difference[indices].mean(axis=1), [0.025, 0.975])
            metrics[metric] = {"original": float(old.mean()), "residual": float(new.mean()),
                               "difference": float(difference.mean()),
                               "paired_molecule_bootstrap_95pct": interval.tolist()}
        report["by_timestep"][step] = metrics
        ap = metrics["average_precision"]
        print(f"t={step}: AP 原模型={ap['original']:.4f} 残差模型={ap['residual']:.4f} "
              f"差={ap['difference']:+.4f} 95%CI={ap['paired_molecule_bootstrap_95pct']}", flush=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"配对结果: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--eval-gpu", type=int, default=None)
    parser.add_argument("--max-molecules", type=int, default=128)
    parser.add_argument("--draws", type=int, default=2)
    args = parser.parse_args()
    if args.max_molecules < 1 or args.draws < 1:
        parser.error("--max-molecules 和 --draws 必须为正数")
    study = args.study_dir.resolve()
    plan = json.loads((study / "plan.json").read_text(encoding="utf-8"))
    gpus = [int(gpu) for gpu in plan["gpus"]]
    if not gpus:
        raise ValueError("study 计划没有 GPU")
    eval_gpu = gpus[0] if args.eval_gpu is None else args.eval_gpu
    encoder = Path(plan["encoder"]["path"])
    data = study / "data"
    original = study / "full"
    residual = study / "full_edge_residual"
    for path in (encoder, original / "run_config.yaml", original / "latest.pt",
                 data / "train_annotation.jsonl.gz", data / "validation_annotation.jsonl.gz",
                 data / "train_references.json.gz"):
        if not path.is_file():
            raise FileNotFoundError(path)
    original_cfg = load_config(str(original), "run_config.yaml")
    if bool(original_cfg.model.get("edge_input_residual", False)):
        raise ValueError("原 full 对照已启用输入边残差")
    original_epoch = int(torch.load(original / "latest.pt", map_location="cpu").get("epoch", 0))
    if original_epoch != int(plan["epochs"]):
        raise ValueError(f"原 full 对照只有 {original_epoch} 轮，study 计划为 {plan['epochs']} 轮")
    residual.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    env["OMP_NUM_THREADS"] = "1"
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               f"--nproc_per_node={len(gpus)}", "-m", "src.train",
               "--config", str(original / "run_config.yaml"),
               "--train-annotations", str(data / "train_annotation.jsonl.gz"),
               "--val-annotations", str(data / "validation_annotation.jsonl.gz"),
               "--train-references", str(data / "train_references.json.gz"),
               "--global-spectrum-encoder-checkpoint", str(encoder),
               "--seed", str(plan["seed"]), "--epochs", str(plan["epochs"]),
               "--batch-size", str(plan["batch_size"]), "--loader-workers", "0",
               "--prior-workers", "4", "--checkpoint-every-steps", "50",
               "--ablation", "full", "--run-dir", str(residual),
               "--set", "model.edge_input_residual=true", "general.device=cuda"]
    checkpoint = residual / "latest.pt"
    if checkpoint.is_file():
        residual_cfg = load_config(str(residual), "run_config.yaml")
        if not bool(residual_cfg.model.get("edge_input_residual", False)):
            raise ValueError("已有残差目录的配置未启用输入边残差")
        command.extend(("--resume", str(checkpoint)))
    completed_epochs = (int(torch.load(checkpoint, map_location="cpu").get("epoch", 0))
                        if checkpoint.is_file() else 0)
    if completed_epochs < int(plan["epochs"]):
        _run(command, env)
    else:
        print(f"复用已完成的残差模型: {checkpoint}", flush=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    diagnostics = study / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    times = ("1", "5", "10", "50", "250", "500")
    files = (diagnostics / "edge_residual_original.json",
             diagnostics / "edge_residual_enabled.json")
    for checkpoint_path, config_dir, destination in (
        (original / "latest.pt", original, files[0]), (checkpoint, residual, files[1])
    ):
        _run([sys.executable, "-m", "src.evaluate_bond_ranking",
              "--study-dir", str(study), "--full-config-dir", str(config_dir),
              "--full-checkpoint", str(checkpoint_path), "--gpu", str(eval_gpu),
              "--seed", str(plan["seed"]), "--timesteps", *times,
              "--draws", str(args.draws), "--max-molecules", str(args.max_molecules),
              "--include-components", "--output", str(destination)])
    _paired_report(files[0], files[1], diagnostics / "edge_residual_comparison.json")


if __name__ == "__main__":
    main()
