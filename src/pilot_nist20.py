"""Small, equal-budget NIST20 screen of full guidance against global-only."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
ANNOTATION_DIR = Path(str(SPLIT_DIR) + "_annotation_chem")
ABLATIONS = ("global_only", "full")


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def _encoder_checkpoint(requested: str | None, seed: int) -> Path | None:
    if requested:
        path = _path(requested)
        if not path.is_file():
            raise FileNotFoundError(f"指定的谱图编码器检查点不存在: {path}")
        return path

    candidates = list((ROOT / "checkpoints").rglob("encoder/best.pt"))
    matching = [
        path for path in candidates
        if f"seed{seed}" in str(path).lower()
        and not any("smoke" in part.lower() or "pilot" in part.lower() for part in path.parts)
    ]
    if not matching:
        print("未找到正式谱图编码器检查点；先训练一份两组共用的小实验编码器。", flush=True)
        return None
    selected = max(matching, key=lambda path: path.stat().st_mtime).resolve()
    print(f"使用谱图编码器检查点: {selected}", flush=True)
    return selected


def _prepare_pilot_encoder(
    output_dir: Path, seed: int, env: dict[str, str],
    train_groups: int, val_groups: int, epochs: int, steps_per_epoch: int,
) -> Path:
    import yaml

    encoder_dir = output_dir / "encoder"
    encoder_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "encoder_config.yaml"
    with (ROOT / "configs" / "train_global_spectrum_encoder.yaml").open(
        "r", encoding="utf-8-sig"
    ) as stream:
        config = yaml.safe_load(stream)
    config["data"]["train_file"] = str(SPLIT_DIR / "train.json")
    config["data"]["validation_file"] = str(SPLIT_DIR / "validation.json")
    config["data"]["max_train_groups"] = train_groups
    config["data"]["max_val_groups"] = val_groups
    config["train"]["seed"] = seed
    config["train"]["epochs"] = epochs
    config["train"]["max_steps_per_epoch"] = steps_per_epoch
    config["train"]["checkpoint_every_steps"] = 25
    config["train"]["device"] = "cuda"
    config["output"]["directory"] = str(encoder_dir)
    if config_path.is_file():
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"已有编码器配置不同，请指定新的 --output-dir: {output_dir}")
    else:
        config_path.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    checkpoint = encoder_dir / "best.pt"
    metrics_path = encoder_dir / "metrics.jsonl"
    completed_epochs = 0
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                completed_epochs = max(completed_epochs, int(json.loads(line)["epoch"]))
    if checkpoint.is_file() and completed_epochs >= epochs:
        print(f"复用已完成的小实验编码器: {checkpoint}", flush=True)
        return checkpoint
    command = [
        sys.executable, "-m", "src.train_global_spectrum_encoder",
        "--config", str(config_path), "--output-dir", str(encoder_dir),
        "--device", "cuda", "--checkpoint-every-steps", "25",
    ]
    if (encoder_dir / "latest.pt").is_file():
        command.extend(("--resume", "latest"))
    _run(command, env)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"小实验编码器训练结束但缺少检查点: {checkpoint}")
    return checkpoint


def _run(command: list[str], env: dict[str, str]) -> None:
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def _validation_diffusion_loss(log_path: Path) -> float | None:
    if not log_path.is_file():
        return None
    values = re.findall(r"val/L_diff=([0-9.eE+-]+)", log_path.read_text(encoding="utf-8"))
    return float(values[-1]) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16, help="每卡 batch size")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batches", type=int, default=100, help="每轮每卡最多训练 batch 数")
    parser.add_argument("--val-batches", type=int, default=10, help="每轮每卡最多验证 batch 数")
    parser.add_argument("--eval-samples", type=int, default=50, help="固定验证集生成谱图数")
    parser.add_argument("--loader-workers", type=int, default=None)
    parser.add_argument("--prior-workers", type=int, default=8)
    parser.add_argument("--encoder-train-groups", type=int, default=4000)
    parser.add_argument("--encoder-val-groups", type=int, default=500)
    parser.add_argument("--encoder-epochs", type=int, default=4)
    parser.add_argument("--encoder-steps-per-epoch", type=int, default=100)
    parser.add_argument("--encoder-checkpoint", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or any(gpu < 0 for gpu in args.gpus):
        parser.error("--gpus 必须是互不重复的非负 GPU 编号")
    loader_workers_unspecified = args.loader_workers is None
    if args.loader_workers is None:
        # A bounded single-GPU pilot only consumes the first few batches.
        # Worker sharding would first repartition the entire annotation file.
        args.loader_workers = 0 if len(args.gpus) == 1 else 4
    for name in (
        "batch_size", "epochs", "train_batches", "val_batches", "eval_samples",
        "prior_workers", "encoder_train_groups", "encoder_val_groups",
        "encoder_epochs", "encoder_steps_per_epoch",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.loader_workers < 0:
        parser.error("--loader-workers 不能小于 0")

    output_dir = _path(args.output_dir or f"checkpoints/pilot_nist20_seed{args.seed}_gpu{'_'.join(map(str, args.gpus))}")
    existing_plan_path = output_dir / "plan.json"
    if loader_workers_unspecified and existing_plan_path.is_file():
        prior_plan = json.loads(existing_plan_path.read_text(encoding="utf-8"))
        arm_started = any(
            (output_dir / ablation / "run_config.yaml").is_file()
            or (output_dir / ablation / "latest.pt").is_file()
            for ablation in ABLATIONS
        )
        if arm_started and isinstance(prior_plan.get("loader_workers"), int):
            args.loader_workers = prior_plan["loader_workers"]
            print(
                f"续跑已开始的实验，沿用数据加载进程数 {args.loader_workers}。",
                flush=True,
            )
    discovered_encoder = _encoder_checkpoint(args.encoder_checkpoint, args.seed)
    encoder = discovered_encoder or output_dir / "encoder" / "best.pt"
    train_annotations = ANNOTATION_DIR / "train_annotation.json.gz"
    val_annotations = ANNOTATION_DIR / "validation_annotation.json.gz"
    train_references = SPLIT_DIR / "references" / "train_references.json.gz"
    val_references = SPLIT_DIR / "references" / "validation_references.json.gz"
    val_samples = SPLIT_DIR / "validation.json"
    required = (train_annotations, val_annotations, train_references, val_references, val_samples)
    if discovered_encoder is None:
        required += (SPLIT_DIR / "train.json", SPLIT_DIR / "validation.json")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("小实验所需文件不存在:\n" + "\n".join(missing))

    plan = {
        "purpose": "fixed-budget feasibility screen; not a final test-set result",
        "ablations": list(ABLATIONS),
        "seed": args.seed,
        "gpus": args.gpus,
        "batch_size_per_gpu": args.batch_size,
        "epochs": args.epochs,
        "train_batches_per_epoch_per_gpu": args.train_batches,
        "val_batches_per_epoch_per_gpu": args.val_batches,
        "eval_samples": args.eval_samples,
        "loader_workers": args.loader_workers,
        "prior_workers": args.prior_workers,
        "encoder_checkpoint": str(encoder),
        "train_annotations": str(train_annotations),
        "val_annotations": str(val_annotations),
        "train_references": str(train_references),
        "val_samples": str(val_samples),
        "val_references": str(val_references),
        "timesteps": 500,
        "encoder_pretraining": None if discovered_encoder is not None else {
            "train_groups": args.encoder_train_groups,
            "val_groups": args.encoder_val_groups,
            "epochs": args.encoder_epochs,
            "steps_per_epoch": args.encoder_steps_per_epoch,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "plan.json"
    if plan_path.is_file():
        existing_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing_plan != plan:
            changed = {
                key for key in set(existing_plan) | set(plan)
                if existing_plan.get(key) != plan.get(key)
            }
            arm_started = any(
                (output_dir / ablation / "run_config.yaml").is_file()
                or (output_dir / ablation / "latest.pt").is_file()
                for ablation in ABLATIONS
            )
            if (changed == {"loader_workers"}
                    and len(args.gpus) == 1
                    and existing_plan.get("loader_workers") == 4
                    and args.loader_workers == 0
                    and not arm_started):
                plan_path.write_text(
                    json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print("单卡实验改为直接读取有限 batch，复用已训练的编码器。", flush=True)
            else:
                raise ValueError(f"已有小实验参数不同，请指定新的 --output-dir: {output_dir}")
    else:
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.gpus))
    env["OMP_NUM_THREADS"] = "1"
    if discovered_encoder is None:
        _prepare_pilot_encoder(
            output_dir, args.seed, env, args.encoder_train_groups,
            args.encoder_val_groups, args.encoder_epochs, args.encoder_steps_per_epoch,
        )
    summary = {"plan": plan, "results": {}}
    for ablation in ABLATIONS:
        arm_dir = output_dir / ablation
        checkpoint = arm_dir / "latest.pt"
        command = [
            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            f"--nproc_per_node={len(args.gpus)}", "-m", "src.train",
            "--config", str(ROOT / "configs" / "config.yaml"),
            "--train-annotations", str(train_annotations),
            "--val-annotations", str(val_annotations),
            "--train-references", str(train_references),
            "--global-spectrum-encoder-checkpoint", str(encoder),
            "--seed", str(args.seed), "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--max-train-batches", str(args.train_batches),
            "--max-val-batches", str(args.val_batches),
            "--checkpoint-every-steps", "25",
            "--loader-workers", str(args.loader_workers),
            "--prior-workers", str(args.prior_workers),
            "--ablation", ablation, "--run-dir", str(arm_dir),
            "--set", "model.timesteps=500", "general.device=cuda",
            "model.fragment_local_bond_chunk=16", "model.fragment_local_bond_checkpoint=false",
        ]
        if checkpoint.is_file():
            command.extend(("--resume", str(checkpoint)))
        _run(command, env)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"训练结束后缺少检查点: {checkpoint}")

        inference_path = arm_dir / "validation_inference.json"
        if not inference_path.is_file():
            sample_command = [
                sys.executable, "-m", "src.sample",
                "--config", str(arm_dir / "run_config.yaml"),
                "--checkpoint", str(checkpoint),
                "--samples", str(val_samples), "--reference-file", str(val_references),
                "--output", str(inference_path), "--device", "cuda",
                "--seed", str(args.seed), "--samples-per-input", "1",
                "--max-samples", str(args.eval_samples),
            ]
            if Path(str(inference_path) + ".state.json").is_file():
                sample_command.append("--resume")
            _run(sample_command, env)
        inference = json.loads(inference_path.read_text(encoding="utf-8"))
        summary["results"][ablation] = {
            "validation_L_diff": _validation_diffusion_loss(arm_dir / "train.log"),
            "inference_metrics": inference["metrics"],
            "checkpoint": str(checkpoint),
            "inference_output": str(inference_path),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )

    print("\n小实验完成。对照结果：", output_dir / "summary.json", flush=True)
    for ablation, result in summary["results"].items():
        metrics = result["inference_metrics"]
        print(
            f"{ablation}: val/L_diff={result['validation_L_diff']}, "
            f"validity={metrics.get('validity')}, formula_match={metrics.get('formula_match')}, "
            f"Accuracy@1={metrics.get('Accuracy@1')}", flush=True,
        )


if __name__ == "__main__":
    main()
