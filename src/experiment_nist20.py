"""Train and evaluate NIST20 graph models on user-selected CUDA devices.

The default data fraction is full; pass --fraction and --data-dir to select a subset.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from omegaconf import OmegaConf

from src.experiment_subset_nist20 import NIST20_FULL_DATASET_DIR, ROOT, file_state, prepare, prepared_file
from src.utils import get_sampling_defaults

ABLATIONS = (
    "global_only", "global_only_extended", "cascade_masked", "cascade_unsupervised", "cascade_supervised",
)
CASCADE_ABLATIONS = ABLATIONS[2:]

# Values that determine the tensor layout or how the Base checkpoint's graph
# representation is interpreted. A cascade initialized from a checkpoint must
# inherit these from the checkpoint's own saved config, not current defaults.
BASE_MODEL_COMPAT_KEYS = (
    "hidden_dim", "num_layers", "num_heads", "dropout",
    "global_spectrum_layers", "global_spectrum_num_heads", "backbone",
    "stable_film", "spectrum_peak_cross_attention", "edge_input_residual",
    "fragment_slots", "fragment_local_nodes", "fragment_local_edges",
    "relation_neighbors", "mapping_topk", "fragment_mapping_temperature",
    "fragment_mapping_assignment", "fragment_mapping_sinkhorn_iterations",
    "fragment_message_passes", "fragment_local_bond_factorized",
)
BASE_DATASET_COMPAT_KEYS = (
    "atom_types", "num_atom_types", "num_bond_types", "max_peaks",
    "peak_norm", "max_candidates_per_peak", "max_mappings_per_candidate",
    "kekulize_aromatic_bonds",
)


def base_compatibility_overrides(checkpoint: Path, user_overrides: list[str]) -> tuple[list[str], dict]:
    """Inherit checkpoint architecture/representation settings for a cascade."""
    def plain(value):
        return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value

    config_path = checkpoint.parent / "run_config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Base checkpoint 缺少同目录训练配置，无法保证模型结构兼容: {config_path}"
        )
    source = OmegaConf.load(config_path)
    inherited = {}
    overrides = []
    for section, keys in (("model", BASE_MODEL_COMPAT_KEYS),
                          ("dataset", BASE_DATASET_COMPAT_KEYS)):
        values = source.get(section)
        if values is None:
            raise ValueError(f"Base 配置缺少 {section} 部分: {config_path}")
        for key in keys:
            if key not in values:
                raise ValueError(f"Base 配置缺少 {section}.{key}: {config_path}")
            value = plain(values[key])
            name = f"{section}.{key}"
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            explicit = [item for item in user_overrides if item.startswith(name + "=")]
            if explicit:
                requested_values = [
                    plain(OmegaConf.from_dotlist(
                        ["value=" + item.split("=", 1)[1]]
                    ).value)
                    for item in explicit
                ]
                requested = requested_values[-1]
                if requested != value:
                    raise ValueError(
                        f"配置覆盖 {name}={requested!r} 与 Base checkpoint 的值 "
                        f"{value!r} 不兼容；请先使用匹配的基础模型"
                    )
            inherited[name] = value
            overrides.append(f"{name}={encoded}")
    return overrides, {"config": str(config_path), "values": inherited}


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


def _stop_stage(process: subprocess.Popen) -> None:
    """Stop the launcher and its GPU workers after an interrupted stage."""
    if os.name == "posix":
        # Each stage starts in its own session, so this cannot reach another job.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # The launcher may exit before a worker. Clear the remaining group too.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    else:
        # taskkill /T includes workers created by torchrun on Windows.
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=False)
        process.wait()


def run(command: list[str], environment: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    options = {"cwd": ROOT, "env": environment}
    if os.name == "posix":
        options["start_new_session"] = True
    else:
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen(command, **options)
    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        def stop_on_signal(signum, _frame):
            raise SystemExit(128 + signum)

        for signum in (signal.SIGTERM, signal.SIGHUP) if os.name == "posix" else (signal.SIGTERM,):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, stop_on_signal)
    try:
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    except BaseException:
        print(f"停止实验阶段及其子进程: PID={process.pid}", flush=True)
        _stop_stage(process)
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def module_command(module: str, gpus: list[int]) -> list[str]:
    if len(gpus) == 1:
        return [sys.executable, "-m", module]
    return [sys.executable, "-m", "torch.distributed.run", "--standalone",
            "--nnodes=1", f"--nproc_per_node={len(gpus)}", "-m", module]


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


def snapshot_external_base(checkpoint: Path, target: Path, data: Path,
                           seed: int, samples_per_input: int,
                           final_step_attempts: int) -> None:
    """Keep a read-only baseline snapshot beside newly trained cascade arms."""
    source = checkpoint.parent
    target.mkdir(parents=True, exist_ok=True)
    names = ["latest.pt", "run_config.yaml"]
    settings_path = source / "validation_sampling_settings.json"
    if settings_path.is_file():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        comparable = (
            settings.get("seed") == seed
            and settings.get("checkpoint") == file_state(checkpoint)
            and settings.get("samples_per_input") == samples_per_input
            and settings.get("final_step_attempts") == final_step_attempts
            and settings.get("inputs") == file_state(prepared_file(data, "validation_inputs.jsonl.gz"))
            and settings.get("references") == file_state(prepared_file(data, "validation_references.json.gz"))
        )
        completed = ((source / "validation_samples.json").is_file()
                     and (source / "validation_samples.json.progress.jsonl").is_file())
        if comparable and completed:
            names += ["validation_samples.json", "validation_samples.json.progress.jsonl",
                      "eval_metrics.json"]
        else:
            print("旧基础模型的 validation 采样不匹配或未完成；新目录将重新评估基础模型", flush=True)
    for name in names:
        original = checkpoint if name == "latest.pt" else source / name
        if not original.is_file():
            if name in ("latest.pt", "run_config.yaml"):
                raise FileNotFoundError(f"复用基础模型缺少文件: {original}")
            continue
        destination = target / name
        if destination.exists():
            if (destination.stat().st_size != original.stat().st_size
                    or destination.stat().st_mtime_ns != original.stat().st_mtime_ns):
                raise ValueError(f"基础模型快照已不同，请使用新的 --run-dir: {destination}")
            continue
        shutil.copy2(original, destination)
    (target / "source_checkpoint.json").write_text(
        json.dumps(file_state(checkpoint), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def seed_extended_baseline(base: Path, stage: Path) -> None:
    """Start extra baseline epochs with the same model and optimizer state."""
    if (stage / "latest.pt").is_file():
        return
    if not base.is_file() or not (base.parent / "eval_metrics.json").is_file():
        raise FileNotFoundError(f"延长训练缺少已完成基础模型: {base}")
    stage.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base, stage / "latest.pt")
    (stage / "initial_base_checkpoint.json").write_text(
        json.dumps(file_state(base), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def prepared_training_package_exists(data: Path) -> bool:
    """Check that a fixed package can train without reopening its source inputs."""
    required = (
        "train.json",
        "validation.json",
        "test.json",
        "train_inputs.jsonl.gz",
        "validation_inputs.jsonl.gz",
        "test_inputs.jsonl.gz",
        "train_references.json.gz",
        "validation_references.json.gz",
        "test_references.json.gz",
        "train_annotation.jsonl.gz",
        "validation_annotation.jsonl.gz",
        "encoder_validation.json",
    )
    return (data / "manifest.json").is_file() and all(
        prepared_file(data, name).is_file() for name in required
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "train", "evaluate", "report", "all", "test"), default="all")
    parser.add_argument("--gpus", nargs="+", default=["2"], help="物理 GPU 编号，如 2 3 4 5、2,3,4,5 或 2-5")
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "checkpoints" / "runs" / "nist20_experiment")
    parser.add_argument("--base-checkpoint", type=Path, default=None,
                        help="复用旧实验的 global_only/latest.pt，跳过基础模型重训；配合 --ablations 选择级联组")
    parser.add_argument(
        "--data-dir", type=Path,
        default=NIST20_FULL_DATASET_DIR,
        help="默认全量数据目录；三分之一实验需传入 --fraction 0.333333 和对应 --data-dir",
    )
    parser.add_argument("--annotation-dir", type=Path, default=None,
                        help="指定基础碎片注释目录；默认使用项目标准目录")
    parser.add_argument("--supplemental-annotation-dir", type=Path, action="append", default=[],
                        help="合并补充碎片注释目录，可重复传入")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--train-spectra-per-molecule", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="先用 42；验证通过后可用 42 43 44")
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, default=list(ABLATIONS))
    parser.add_argument(
        "--encoder-checkpoint", type=Path,
        default=None,
        help="共享预训练编码器；从基础 checkpoint 继续级联时默认直接使用其中的编码器",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16, help="每张 GPU 的训练谱图数")
    parser.add_argument(
        "--phase2-precision", choices=("bf16", "fp32"), default="bf16",
        help="第二阶段训练精度；正式对照可在新实验目录统一选择 fp32",
    )
    parser.add_argument("--set", dest="config_overrides", nargs="+", default=[],
                        help="模型配置覆盖，如 model.base_valence_projection=true")
    parser.add_argument("--loader-workers", type=int, default=2, help="每张 GPU 的 DataLoader 进程数")
    parser.add_argument("--prior-workers", type=int, default=8)
    parser.add_argument("--samples-per-input", type=int, default=None)
    parser.add_argument("--final-step-attempts", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None, help="每轮每进程批数；仅用于工程试跑")
    parser.add_argument("--max-val-batches", type=int, default=None, help="每轮每进程批数；仅用于工程试跑")
    args = parser.parse_args()
    default_samples, default_attempts = get_sampling_defaults()
    if args.samples_per_input is None:
        args.samples_per_input = default_samples
    if args.final_step_attempts is None:
        args.final_step_attempts = default_attempts
    if (args.phase in ("train", "all") and any(name != "global_only" for name in args.ablations)
            and "global_only" not in args.ablations and args.base_checkpoint is None):
        parser.error("级联训练必须包括 global_only，或提供 --base-checkpoint")
    if (args.phase in ("train", "all") and args.base_checkpoint is not None
            and "global_only" in args.ablations):
        parser.error("使用 --base-checkpoint 时，请用 --ablations 只指定要新训的级联组")
    args.ablations = [name for name in ABLATIONS if name in args.ablations]
    comparison_ablations = list(dict.fromkeys(
        ["global_only", *args.ablations] if args.base_checkpoint is not None else args.ablations
    ))
    gpus = gpu_ids(args.gpus)
    for name in ("epochs", "batch_size", "samples_per_input", "final_step_attempts"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.loader_workers < 0 or args.prior_workers < 1:
        parser.error("loader-workers 不能为负；prior-workers 必须大于 0")
    run_dir = args.run_dir.expanduser().resolve()
    data = args.data_dir.expanduser().resolve()
    encoder_checkpoint = (
        args.encoder_checkpoint.expanduser().resolve()
        if args.encoder_checkpoint is not None else None
    )
    if args.base_checkpoint is None and encoder_checkpoint is None:
        encoder_checkpoint = (
            ROOT / "checkpoints" / "encoders" / "pretrained" / "best.pt"
        ).resolve()
    if args.base_checkpoint is not None and encoder_checkpoint is not None:
        parser.error(
            "提供 --base-checkpoint 时，级联训练直接沿用该 checkpoint 内的编码器；"
            "请省略 --encoder-checkpoint"
        )
    base_overrides: list[str] = []
    base_architecture = None
    if args.base_checkpoint is not None and args.phase in ("train", "all"):
        base_overrides, base_architecture = base_compatibility_overrides(
            args.base_checkpoint.expanduser().resolve(), args.config_overrides
        )
    if args.phase in ("prepare", "all"):
        prepare(
            data,
            args.fraction,
            args.subset_seed,
            args.train_spectra_per_molecule,
            args.annotation_dir,
            args.supplemental_annotation_dir,
        )
    elif args.phase == "train" and not prepared_training_package_exists(data):
        prepare(
            data,
            args.fraction,
            args.subset_seed,
            args.train_spectra_per_molecule,
            args.annotation_dir,
            args.supplemental_annotation_dir,
        )
    elif args.phase == "train":
        print(f"复用完整固定数据包，不重新读取源注释目录: {data}", flush=True)
    elif not (data / "manifest.json").is_file():
        parser.error(f"先执行 --phase prepare：{data / 'manifest.json'}")
    if args.phase == "prepare":
        return
    prepared = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if args.phase in ("prepare", "all"):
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
            "training_recipe_version": 6,
            "subset_signature": json.loads((data / "manifest.json").read_text(encoding="utf-8"))["signature"],
            "gpu_count": len(gpus), "epochs": args.epochs, "batch_size_per_gpu": args.batch_size,
            "seeds": args.seeds, "ablations": args.ablations,
            "phase2_precision": args.phase2_precision,
            "config_overrides": args.config_overrides,
            "base_architecture": base_architecture,
            "encoder_checkpoint": (
                str(encoder_checkpoint) if encoder_checkpoint is not None
                else "embedded in base checkpoint"
            ),
            "max_train_batches": args.max_train_batches, "max_val_batches": args.max_val_batches,
        }
        if encoder_checkpoint is not None:
            if not encoder_checkpoint.is_file():
                raise FileNotFoundError(f"请先训练全量谱图编码器: {encoder_checkpoint}")
            encoder_manifest_path = encoder_checkpoint.parent / "manifest.json"
            if not encoder_manifest_path.is_file():
                raise FileNotFoundError(f"编码器缺少全量训练来源记录: {encoder_manifest_path}")
            encoder_manifest = json.loads(encoder_manifest_path.read_text(encoding="utf-8"))
            if encoder_manifest.get("protocol") != "full_train_encoder_v2" or encoder_manifest.get("test_used") is not False:
                raise ValueError("编码器检查点不属于 train 全量预训练协议")
            for split in ("train", "validation"):
                source = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42" / f"{split}.json"
                if encoder_manifest["data"].get(split) != file_state(source):
                    raise ValueError(f"编码器 {split} 来源与本次 NIST20 split 不一致")
            training_settings["encoder_checkpoint_state"] = file_state(
                encoder_checkpoint
            )
            training_settings["encoder_manifest"] = encoder_manifest
        if args.base_checkpoint is not None:
            external_base = args.base_checkpoint.expanduser().resolve()
            if not external_base.is_file():
                raise FileNotFoundError(f"找不到复用的基础去噪检查点: {external_base}")
            training_settings["base_checkpoint"] = str(external_base)
            training_settings["base_checkpoint_state"] = file_state(external_base)
        if args.phase2_precision != "bf16":
            training_settings["phase2_precision"] = args.phase2_precision
        check_training_settings(run_dir, training_settings)
        checkpoint = encoder_checkpoint
        for seed in args.seeds:
            if args.base_checkpoint is not None:
                snapshot_external_base(
                    args.base_checkpoint.expanduser().resolve(),
                    run_dir / f"seed{seed}" / "global_only",
                    data, seed, args.samples_per_input, args.final_step_attempts,
                )
            for ablation in args.ablations:
                stage = run_dir / f"seed{seed}" / ablation
                if (stage / "eval_metrics.json").is_file():
                    print(f"跳过已完成训练: {stage}", flush=True)
                    continue
                if ablation == "global_only_extended":
                    seed_extended_baseline(
                        run_dir / f"seed{seed}" / "global_only" / "latest.pt", stage
                    )
                command = module_command("src.train", gpus) + [
                    "--config", str(ROOT / "configs" / "config.yaml"),
                    "--train-annotations", str(prepared_file(data, "train_annotation.jsonl.gz")),
                    "--val-annotations", str(prepared_file(data, "validation_annotation.jsonl.gz")),
                    "--train-references", str(prepared_file(data, "train_references.json.gz")),
                    "--seed", str(seed), "--epochs", str(args.epochs * (2 if ablation == "global_only_extended" else 1)),
                    "--batch-size", str(args.batch_size),
                    "--checkpoint-every-steps", "50",
                    "--loader-workers", str(args.loader_workers),
                    "--prior-workers", str(args.prior_workers),
                    "--ablation", "global_only" if ablation == "global_only_extended" else ablation,
                    "--run-dir", str(stage),
                ]
                if checkpoint is not None:
                    command += ["--global-spectrum-encoder-checkpoint", str(checkpoint)]
                if args.max_train_batches:
                    command += ["--max-train-batches", str(args.max_train_batches)]
                if args.max_val_batches:
                    command += ["--max-val-batches", str(args.max_val_batches)]
                if (stage / "latest.pt").is_file():
                    command += ["--resume", str(stage / "latest.pt")]
                elif ablation in CASCADE_ABLATIONS:
                    base = (args.base_checkpoint.expanduser().resolve() if args.base_checkpoint is not None
                            else run_dir / f"seed{seed}" / "global_only" / "latest.pt")
                    if not base.is_file():
                        raise FileNotFoundError(f"级联训练缺少基础模型: {base}")
                    command += ["--initialize-from-base", str(base)]
                    if args.base_checkpoint is not None:
                        command.append("--use-base-encoder")
                config_overrides = [
                    *base_overrides,
                    "model.timesteps=500", "general.device=cuda",
                    "model.freeze_spectrum_encoder=true",
                    "model.freeze_unused_baseline=true",
                    "model.cascade_valence_projection=false",
                    "model.cascade_fragment_weight=0.1",
                    *args.config_overrides,
                ]
                if args.phase2_precision == "fp32":
                    config_overrides.append("train.amp=false")
                command += ["--set", *config_overrides]
                run(command, environment)

    if args.phase in ("evaluate", "all", "test"):
        splits = ("validation", "test") if args.phase == "all" else (
            ("test",) if args.phase == "test" else ("validation",))
        for split in splits:
          for seed in args.seeds:
            for ablation in comparison_ablations:
                stage = run_dir / f"seed{seed}" / ablation
                # Different ablations have different total losses; compare the
                # same final epoch rather than each group's best total loss.
                checkpoint = stage / "latest.pt"
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"先完成训练: {checkpoint}")
                output = stage / f"{split}_samples.json"
                sampling_settings = {
                    "checkpoint": file_state(checkpoint),
                    "inputs": file_state(prepared_file(data, f"{split}_inputs.jsonl.gz")),
                    "references": file_state(prepared_file(data, f"{split}_references.json.gz")),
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
                    "--samples", str(prepared_file(data, f"{split}_inputs.jsonl.gz")),
                    "--reference-file", str(prepared_file(data, f"{split}_references.json.gz")),
                    "--output", str(output), "--device", "cuda",
                    "--seed", str(seed),
                    "--samples-per-input", str(args.samples_per_input),
                    "--final-step-attempts", str(args.final_step_attempts),
                    "--save-graphs",
                ]
                if (stage / f"{split}_samples.json.progress.jsonl").is_file():
                    command.append("--resume")
                run(command, environment)
          if args.phase == "all" and split == "validation":
            from src.experiment_report_nist20 import report
            report(run_dir, split, args.seeds, comparison_ablations)

    if args.phase in ("report", "all", "test"):
        from src.experiment_report_nist20 import report
        for split in (("test",) if args.phase == "all" else
                      (("test",) if args.phase == "test" else ("validation",))):
            report(run_dir, split, args.seeds, comparison_ablations)
if __name__ == "__main__":
    main()
