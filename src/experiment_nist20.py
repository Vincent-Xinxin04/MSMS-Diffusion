"""Fixed-subset NIST20 ablations on user-selected CUDA devices.

Example: python -m src.experiment_nist20 --gpus 2 3 4 5
The test subset is prepared but evaluated only with --phase test.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from src.experiment_subset_nist20 import ROOT, file_state, prepare

ABLATIONS = (
    "global_only", "no_fragment_correction", "no_fragment_supervision", "full"
)


def gpu_ids(values: list[str]) -> list[int]:
    result = []
    for value in values:
        for part in value.split(","):
            if "-" in part:
                start, end = (int(piece) for piece in part.split("-", 1))
                result.extend(range(start, end + 1))
            elif part.strip():
                result.append(int(part))
    if not result or any(index < 0 for index in result) or len(set(result)) != len(result):
        raise ValueError("--gpus 需要不重复的非负 GPU 编号，例如 --gpus 2 3 4 5")
    return result


def check_gpus(requested: list[int]) -> None:
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("无法查询 nvidia-smi；请在 GPU 服务器上运行，并确认驱动可用") from exc
    available = {int(line.strip()) for line in listing.stdout.splitlines() if line.strip().isdigit()}
    missing = set(requested) - available
    if missing:
        raise ValueError(f"指定的 GPU {sorted(missing)} 不存在；服务器可用编号: {sorted(available)}")


def run(command: list[str], environment: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def module_command(module: str, gpus: list[int]) -> list[str]:
    if len(gpus) == 1:
        return [sys.executable, "-m", module]
    return [sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nnodes=1", f"--nproc_per_node={len(gpus)}", "-m", module]


def encoder_config(data: Path, output: Path, seed: int, epochs: int,
                   batch_per_gpu: int, gpu_count: int) -> Path:
    source = ROOT / "configs" / "train_global_spectrum_encoder.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    config["data"]["train_file"] = str(data / "train.json")
    config["data"]["validation_file"] = str(data / "encoder_validation.json")
    config["train"]["seed"] = seed
    config["train"]["epochs"] = epochs
    config["train"]["molecules_per_batch"] = batch_per_gpu * gpu_count
    config["train"]["grad_accumulation"] = 1
    config["output"]["directory"] = str(output)
    path = output.parent / "encoder_config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def check_training_settings(run_dir: Path, settings: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "training_settings.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != settings:
            changed = [key for key in settings if previous.get(key) != settings[key]]
            raise ValueError(f"实验目录已有不同训练设置（{', '.join(changed)}）；请用新的 --run-dir")
    else:
        path.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "train", "evaluate", "diagnose", "report", "all", "test"), default="all")
    parser.add_argument("--gpus", nargs="+", default=["2"], help="物理 GPU 编号，如 2 3 4 5、2,3,4,5 或 2-5")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "checkpoints" / "experiment_nist20_third")
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="复用已有固定子集目录；用于在新 --run-dir 下更换 GPU 数，而不重扫原始注释",
    )
    parser.add_argument("--fraction", type=float, default=1 / 3)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--train-spectra-per-molecule", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="先用 42；验证通过后可用 42 43 44")
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, default=list(ABLATIONS))
    parser.add_argument("--encoder-checkpoint", type=Path, default=None, help="已有正式编码器检查点；省略则在固定子集上预训练")
    parser.add_argument("--encoder-epochs", type=int, default=8)
    parser.add_argument("--encoder-batch-size", type=int, default=16, help="每张 GPU 的分子组数")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16, help="每张 GPU 的训练谱图数")
    parser.add_argument(
        "--phase2-precision", choices=("bf16", "fp32"), default="bf16",
        help="第二阶段训练精度；正式对照可在新实验目录统一选择 fp32",
    )
    parser.add_argument("--loader-workers", type=int, default=2, help="每张 GPU 的 DataLoader 进程数")
    parser.add_argument("--prior-workers", type=int, default=8)
    parser.add_argument("--samples-per-input", type=int, default=5)
    parser.add_argument("--final-step-attempts", type=int, default=8)
    parser.add_argument("--max-train-batches", type=int, default=None, help="每轮每进程批数；仅用于工程试跑")
    parser.add_argument("--max-val-batches", type=int, default=None, help="每轮每进程批数；仅用于工程试跑")
    parser.add_argument("--diagnostic-molecules", type=int, default=128)
    parser.add_argument("--diagnostic-draws", type=int, default=3)
    args = parser.parse_args()
    gpus = gpu_ids(args.gpus)
    for name in ("encoder_epochs", "encoder_batch_size", "epochs", "batch_size", "samples_per_input", "final_step_attempts"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.loader_workers < 0 or args.prior_workers < 1:
        parser.error("loader-workers 不能为负；prior-workers 必须大于 0")
    run_dir = args.run_dir.expanduser().resolve()
    data = args.data_dir.expanduser().resolve() if args.data_dir is not None else run_dir / "data"
    if args.phase in ("prepare", "all", "train"):
        prepare(data, args.fraction, args.subset_seed, args.train_spectra_per_molecule)
    elif not (data / "manifest.json").is_file():
        parser.error(f"先执行 --phase prepare：{data / 'manifest.json'}")
    if args.phase == "prepare":
        return
    prepared = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for source, state in prepared["signature"]["inputs"].items():
        if not Path(source).is_file() or file_state(Path(source)) != state:
            raise ValueError(f"固定子集源文件发生变化，请重新检查实验目录: {source}")

    if args.phase != "report":
        check_gpus(gpus)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    environment.setdefault("OMP_NUM_THREADS", "1")
    print(f"实验目录: {run_dir}\n训练物理 GPU: {gpus}；DDP 进程数: {len(gpus)}；"
          f"采样/诊断 GPU: {gpus[0]}", flush=True)

    if args.phase in ("train", "all"):
        training_settings = {
            "training_recipe_version": 2,
            "subset_signature": json.loads((data / "manifest.json").read_text(encoding="utf-8"))["signature"],
            "gpu_count": len(gpus), "epochs": args.epochs, "batch_size_per_gpu": args.batch_size,
            "encoder_epochs": args.encoder_epochs, "encoder_batch_size_per_gpu": args.encoder_batch_size,
            "encoder_checkpoint": str(args.encoder_checkpoint.expanduser().resolve()) if args.encoder_checkpoint else None,
            "max_train_batches": args.max_train_batches, "max_val_batches": args.max_val_batches,
        }
        if args.phase2_precision != "bf16":
            training_settings["phase2_precision"] = args.phase2_precision
        check_training_settings(run_dir, training_settings)
        shared = run_dir / "encoder"
        if args.encoder_checkpoint is None:
            checkpoint = shared / "best.pt"
            if not checkpoint.is_file():
                shared.mkdir(parents=True, exist_ok=True)
                config = encoder_config(data, shared, args.subset_seed,
                                        args.encoder_epochs, args.encoder_batch_size, len(gpus))
                command = module_command("src.train_global_spectrum_encoder", gpus) + [
                    "--config", str(config), "--output-dir", str(shared), "--device", "cuda"
                ]
                if (shared / "latest.pt").is_file():
                    command += ["--resume", "latest"]
                run(command, environment)
        else:
            checkpoint = args.encoder_checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"找不到谱图编码器检查点: {checkpoint}")
        for seed in args.seeds:
            for ablation in args.ablations:
                stage = run_dir / f"seed{seed}" / ablation
                if (stage / "eval_metrics.json").is_file():
                    print(f"跳过已完成训练: {stage}", flush=True)
                    continue
                command = module_command("src.train", gpus) + [
                    "--config", str(ROOT / "configs" / "config.yaml"),
                    "--train-annotations", str(data / "train_annotation.jsonl.gz"),
                    "--val-annotations", str(data / "validation_annotation.jsonl.gz"),
                    "--train-references", str(data / "train_references.json.gz"),
                    "--global-spectrum-encoder-checkpoint", str(checkpoint),
                    "--seed", str(seed), "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--checkpoint-every-steps", "50",
                    "--loader-workers", str(args.loader_workers),
                    "--prior-workers", str(args.prior_workers),
                    "--ablation", ablation, "--run-dir", str(stage),
                ]
                if args.max_train_batches:
                    command += ["--max-train-batches", str(args.max_train_batches)]
                if args.max_val_batches:
                    command += ["--max-val-batches", str(args.max_val_batches)]
                if (stage / "latest.pt").is_file():
                    command += ["--resume", str(stage / "latest.pt")]
                command += ["--set", "model.timesteps=500", "general.device=cuda"]
                if args.phase2_precision == "fp32":
                    command.append("train.amp=false")
                run(command, environment)

    if args.phase in ("evaluate", "all", "test"):
        split = "test" if args.phase == "test" else "validation"
        for seed in args.seeds:
            for ablation in args.ablations:
                stage = run_dir / f"seed{seed}" / ablation
                # Different ablations have different total losses; compare the
                # same final epoch rather than each group's best total loss.
                checkpoint = stage / "latest.pt"
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"先完成训练: {checkpoint}")
                output = stage / f"{split}_samples.json"
                sampling_settings = {
                    "checkpoint": file_state(checkpoint),
                    "inputs": file_state(data / f"{split}_inputs.jsonl.gz"),
                    "references": file_state(data / f"{split}_references.json.gz"),
                    "samples_per_input": args.samples_per_input,
                    "final_step_attempts": args.final_step_attempts,
                    "seed": seed,
                    "save_graphs": True,
                }
                settings_path = stage / f"{split}_sampling_settings.json"
                if settings_path.is_file():
                    if json.loads(settings_path.read_text(encoding="utf-8")) != sampling_settings:
                        raise ValueError(f"采样设置或检查点改变，请使用新的实验目录: {settings_path}")
                else:
                    settings_path.write_text(json.dumps(sampling_settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                if output.is_file():
                    print(f"复用采样结果: {output}", flush=True)
                    continue
                command = [sys.executable, "-m", "src.sample",
                    "--config", str(stage / "run_config.yaml"),
                    "--checkpoint", str(checkpoint),
                    "--samples", str(data / f"{split}_inputs.jsonl.gz"),
                    "--reference-file", str(data / f"{split}_references.json.gz"),
                    "--output", str(output), "--device", "cuda",
                    "--seed", str(seed),
                    "--samples-per-input", str(args.samples_per_input),
                    "--final-step-attempts", str(args.final_step_attempts),
                    "--save-graphs",
                ]
                if (stage / f"{split}_samples.json.progress.jsonl").is_file():
                    command.append("--resume")
                run(command, environment)

    if args.phase in ("report", "all", "test"):
        from src.experiment_report_nist20 import report
        split = "test" if args.phase == "test" else "validation"
        report(run_dir, split, args.seeds, args.ablations)
    if args.phase in ("diagnose", "all") and {"global_only", "full"}.issubset(args.ablations):
        from src.experiment_bond_diagnostics import diagnose
        for seed in args.seeds:
            diagnose(run_dir, seed, 0, args.diagnostic_molecules,
                     args.diagnostic_draws, [1, 5, 10, 50, 250, 500], data)


if __name__ == "__main__":
    main()
