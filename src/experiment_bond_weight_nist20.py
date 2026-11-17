"""Paired 24-epoch base continuation: original versus weighted true-bond CE."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from src.continue_base_nist20 import _checkpoint_epoch
from src.experiment_nist20 import check_gpus, gpu_ids, module_command, run
from src.experiment_subset_nist20 import file_state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--end-epoch", type=int, default=28)
    parser.add_argument("--positive-weight", type=float, default=1.5)
    args = parser.parse_args()
    source, data, output = (p.expanduser().resolve() for p in
                            (args.source, args.data_dir, args.output_dir))
    config = source.parent / "run_config.yaml"
    for path in (source, config, data / "train_annotation.jsonl.gz",
                 data / "validation_annotation.jsonl.gz", data / "train_references.json.gz"):
        if not path.is_file():
            parser.error(f"缺少文件: {path}")
    start = _checkpoint_epoch(source)
    if start != 24 or args.end_epoch <= start or not 1.0 < args.positive_weight <= 3.0:
        parser.error("来源须为第 24 轮；end-epoch > 24；positive-weight 须在 (1, 3] 内")
    if output == source.parent or output in source.parents or source.parent in output.parents:
        parser.error("--output-dir 必须与来源目录独立")
    gpus = gpu_ids(args.gpus)
    check_gpus(gpus)
    settings = {"source": file_state(source), "config": file_state(config),
                "data": {name: file_state(data / name) for name in (
                    "train_annotation.jsonl.gz", "validation_annotation.jsonl.gz",
                    "train_references.json.gz")},
                "end_epoch": args.end_epoch, "positive_weight": args.positive_weight}
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "experiment_settings.json"
    if settings_path.is_file():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("实验设置发生变化，请使用新的输出目录")
    else:
        if any(output.iterdir()):
            raise ValueError("新输出目录必须为空")
        settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    for label, weight in (("control", 1.0), ("bond_weighted", args.positive_weight)):
        arm = output / label
        arm.mkdir(exist_ok=True)
        resume = arm / "latest.pt"
        if not resume.is_file():
            shutil.copy2(source, resume)
        checkpoint_state = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint_state.get("ablation_mode") != "global_only":
            raise ValueError(f"{resume} 不是 base model 检查点")
        saved_epoch = int(checkpoint_state["epoch"])
        batch_in_epoch = int(checkpoint_state.get("batch_in_epoch", 0))
        current = saved_epoch - int(batch_in_epoch > 0)
        if saved_epoch > args.end_epoch:
            raise ValueError(f"{arm} 已超过指定终点")
        if saved_epoch == args.end_epoch and not batch_in_epoch:
            print(f"{label}: 已完成第 {current} 轮", flush=True)
            continue
        command = module_command("src.train", gpus) + [
            "--config", str(config), "--train-annotations", str(data / "train_annotation.jsonl.gz"),
            "--val-annotations", str(data / "validation_annotation.jsonl.gz"),
            "--train-references", str(data / "train_references.json.gz"),
            "--resume", str(resume), "--epochs", str(args.end_epoch), "--seed", "42",
            "--set", f"model.bond_positive_weight={weight:g}",
        ]
        print(f"开始 {label}: epoch {current + 1}..{args.end_epoch}, weight={weight:g}", flush=True)
        run(command, dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus))))
        if _checkpoint_epoch(resume) != args.end_epoch:
            raise RuntimeError(f"{label} 未完成第 {args.end_epoch} 轮")
    print(f"配对续训完成: {output}", flush=True)


if __name__ == "__main__":
    main()
