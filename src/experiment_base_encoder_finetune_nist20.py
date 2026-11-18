"""Compare an unfrozen spectrum encoder with the frozen NIST20 base model.

Train only global_only from the same pretrained encoder to epochs 12 and 24.
Run validation generation after training; never read the test split.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from src.continue_base_nist20 import _merge_shards, _run_parallel
from src.experiment_nist20 import check_gpus, gpu_ids, module_command, run
from src.experiment_subset_nist20 import ROOT, file_state


METRICS = ("Accuracy@1", "Accuracy@5", "Morgan Tanimoto@5", "validity",
           "formula_match", "raw_connected_validity", "Inference Time")


def _position(path: Path) -> tuple[int, int]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("ablation_mode") != "global_only":
        raise ValueError(f"不是 global_only 检查点: {path}")
    if len(state.get("optimizer", {}).get("param_groups", [])) != 2:
        raise ValueError(f"检查点没有独立的谱图编码器优化器参数组: {path}")
    return int(state["epoch"]), int(state.get("batch_in_epoch", 0))


def _metrics(path: Path, seed: int, budget: int, attempts: int) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    if (int(payload["seed"]) != seed or int(metrics["samples_per_input"]) != budget
            or int(metrics["final_step_attempts_per_candidate"]) != attempts):
        raise ValueError(f"验证结果的随机种子或采样预算不一致: {path}")
    return metrics


def _encoder_change(initial: dict, checkpoint: Path) -> float:
    current = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    squared = 0.0
    for name, before in initial.items():
        if before.is_floating_point():
            after = current[f"global_spectrum_encoder.{name}"]
            squared += float((after.float() - before.float()).square().sum())
    return squared ** 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    reference = ROOT / "checkpoints/experiment_nist20_third_cascade_fullencoder_v4"
    parser.add_argument("--frozen-dir", type=Path, default=reference / "seed42/global_only",
                        help="原冻结编码器基础模型的第 12 轮目录")
    parser.add_argument("--frozen-24", type=Path,
                        default=ROOT / "checkpoints/base_continuation_seed42_24to48/validation_epoch24.json")
    parser.add_argument("--encoder-checkpoint", type=Path, default=reference / "encoder/best.pt")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "checkpoints/experiment_nist20_third/data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--samples-per-input", type=int, default=5)
    parser.add_argument("--final-step-attempts", type=int, default=32)
    args = parser.parse_args()

    frozen = args.frozen_dir.expanduser().resolve()
    control24 = args.frozen_24.expanduser().resolve()
    encoder = args.encoder_checkpoint.expanduser().resolve()
    data = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    config = frozen / "run_config.yaml"
    control12 = frozen / "validation_samples.json"
    if output == frozen or output in frozen.parents or frozen in output.parents:
        parser.error("输出目录必须独立于冻结编码器的基础模型目录")
    for path in (config, control12, control24, encoder, frozen / "latest.pt"):
        if not path.is_file():
            parser.error(f"缺少实验输入: {path}")
    initial_encoder = torch.load(encoder, map_location="cpu", weights_only=False)["encoder_state_dict"]
    frozen_checkpoint = torch.load(frozen / "latest.pt", map_location="cpu", weights_only=False)
    if int(frozen_checkpoint.get("epoch", -1)) != 12:
        parser.error("冻结编码器基础模型检查点不是第 12 轮")
    for name, value in initial_encoder.items():
        if not torch.equal(value, frozen_checkpoint["model"][f"global_spectrum_encoder.{name}"]):
            parser.error("预训练编码器与冻结基础模型使用的初始化权重不同")
    data_names = ("train_annotation.jsonl.gz", "validation_annotation.jsonl.gz",
                  "train_references.json.gz", "validation_inputs.jsonl.gz",
                  "validation_references.json.gz")
    for name in data_names:
        if not (data / name).is_file():
            parser.error(f"缺少固定数据文件: {data / name}")
    if args.encoder_lr <= 0 or args.samples_per_input < 1 or args.final_step_attempts < 1:
        parser.error("学习率与采样预算必须大于 0")
    frozen12 = _metrics(control12, args.seed, args.samples_per_input, args.final_step_attempts)
    frozen24 = _metrics(control24, args.seed, args.samples_per_input, args.final_step_attempts)
    if any(frozen12[key] != frozen24[key]
           for key in ("spectrum_count", "reference_count")):
        parser.error("冻结编码器第 12、24 轮的验证谱图数不同，不能直接比较")
    gpus = gpu_ids(args.gpus)
    check_gpus(gpus)

    settings = {
        "protocol": "base_encoder_unfrozen_12_24_v1",
        "frozen_config": file_state(config), "encoder_checkpoint": file_state(encoder),
        "data": {name: file_state(data / name) for name in data_names},
        "frozen_12": str(control12), "frozen_24": str(control24),
        "seed": args.seed, "encoder_lr": args.encoder_lr,
        "samples_per_input": args.samples_per_input,
        "final_step_attempts": args.final_step_attempts, "gpu_count": len(gpus),
    }
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "experiment_settings.json"
    if settings_path.is_file():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("实验参数或输入文件发生变化，请使用新的输出目录")
    else:
        if any(output.iterdir()):
            raise ValueError(f"新输出目录必须为空: {output}")
        settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")

    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)))
    for epoch in (12, 24):
        snapshot = output / f"checkpoint_epoch{epoch}.pt"
        if snapshot.is_file():
            if _position(snapshot) != (epoch, 0):
                raise ValueError(f"已保存检查点不是完整的第 {epoch} 轮: {snapshot}")
            continue
        latest = output / "latest.pt"
        if latest.is_file():
            completed, batch = _position(latest)
            if completed > epoch or (completed == epoch and batch):
                raise ValueError(f"缺少第 {epoch} 轮快照，不能从更晚的检查点恢复")
        command = module_command("src.train", gpus) + [
            "--config", str(config),
            "--train-annotations", str(data / "train_annotation.jsonl.gz"),
            "--val-annotations", str(data / "validation_annotation.jsonl.gz"),
            "--train-references", str(data / "train_references.json.gz"),
            "--global-spectrum-encoder-checkpoint", str(encoder),
            "--seed", str(args.seed), "--epochs", str(epoch),
            "--set", "model.freeze_spectrum_encoder=false",
            "model.freeze_unused_baseline=true", f"train.encoder_lr={args.encoder_lr}",
        ]
        if latest.is_file():
            command += ["--resume", str(latest)]
        else:
            command += ["--run-dir", str(output)]
        run(command, environment)
        if not snapshot.is_file() or _position(snapshot) != (epoch, 0):
            raise RuntimeError(f"第 {epoch} 轮训练结束但检查点未完整保存")

    print("基础模型训练结束，开始第 12、24 轮验证推理。", flush=True)
    for epoch in (12, 24):
        target = output / f"validation_epoch{epoch}.json"
        if target.is_file():
            continue
        common = ["--config", str(output / "run_config.yaml"),
                  "--checkpoint", str(output / f"checkpoint_epoch{epoch}.pt"),
                  "--samples", str(data / "validation_inputs.jsonl.gz"),
                  "--reference-file", str(data / "validation_references.json.gz"),
                  "--device", "cuda", "--seed", str(args.seed),
                  "--samples-per-input", str(args.samples_per_input),
                  "--final-step-attempts", str(args.final_step_attempts)]
        commands = []
        parts = [output / f"validation_epoch{epoch}_shard{i}.json"
                 for i in range(len(gpus))]
        for shard, (part, gpu) in enumerate(zip(parts, gpus)):
            if part.is_file():
                continue
            command = [sys.executable, "-m", "src.sample", *common,
                       "--output", str(part), "--shard-index", str(shard),
                       "--num-shards", str(len(gpus)), "--report-sample-count", "--no-progress"]
            if Path(str(part) + ".progress.jsonl").is_file():
                command.append("--resume")
            commands.append((command, gpu))
        if commands:
            _run_parallel(commands, parts, epoch)
        _merge_shards(output, epoch, len(gpus))
        run([sys.executable, "-m", "src.sample", *common,
             "--output", str(target), "--resume", "--no-progress"],
            dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[0])))

    report = {"protocol": settings["protocol"], "epochs": {}}
    for epoch, control in ((12, control12), (24, control24)):
        frozen_metrics = _metrics(control, args.seed, args.samples_per_input,
                                  args.final_step_attempts)
        tuned_metrics = _metrics(output / f"validation_epoch{epoch}.json", args.seed,
                                 args.samples_per_input, args.final_step_attempts)
        if any(frozen_metrics[key] != tuned_metrics[key]
               for key in ("spectrum_count", "reference_count")):
            raise ValueError(f"第 {epoch} 轮冻结与解冻模型的验证谱图数不同")
        report["epochs"][str(epoch)] = {
            "encoder_l2_change_from_pretrain": _encoder_change(
                initial_encoder, output / f"checkpoint_epoch{epoch}.pt"),
            "frozen": {key: frozen_metrics.get(key) for key in METRICS},
            "unfrozen": {key: tuned_metrics.get(key) for key in METRICS},
            "delta": {key: tuned_metrics[key] - frozen_metrics[key] for key in METRICS
                      if tuned_metrics.get(key) is not None and frozen_metrics.get(key) is not None},
        }
        if report["epochs"][str(epoch)]["encoder_l2_change_from_pretrain"] == 0:
            raise RuntimeError(f"第 {epoch} 轮谱图编码器权重未变化，请检查是否已解冻")
    report_path = output / "validation_comparison.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"验证对照报告: {report_path}", flush=True)


if __name__ == "__main__":
    main()
