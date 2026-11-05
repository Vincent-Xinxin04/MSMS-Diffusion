"""Run the complete NIST20 FEG-Diff training with automatic resume.

Run from the repository root with ``python -m src.train_nist20``. Completed
preprocessing stages are reused; interrupted annotation, training, and sampling
stages continue from their durable checkpoints when the same command is rerun.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
DEFAULT_ANNOTATION_DIR = Path(str(DEFAULT_DATA_DIR) + "_annotation_chem")
DEFAULT_SDF = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
RUNTIME_READY_FLAG = "--runtime-ready"


def _runtime_probe() -> str:
    return "\n".join((
        "import sys",
        "if sys.version_info[:2] != (3, 10): raise SystemExit('Python 3.10 is required')",
        "import torch, numpy, scipy, yaml, omegaconf, rdkit, ijson, tqdm",
        "if torch.version.cuda is None: raise SystemExit('CUDA-enabled PyTorch is required')",
    ))


def _probe_runtime(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*command, "-c", _runtime_probe()],
        cwd=ROOT, capture_output=True, text=True,
    )


def _ensure_project_runtime() -> bool:
    """Use the project Conda environment when the current Python lacks dependencies."""
    current = _probe_runtime([sys.executable])
    if current.returncode == 0:
        return True
    if RUNTIME_READY_FLAG in sys.argv:
        details = (current.stderr or current.stdout).strip()
        raise RuntimeError(f"FEG-Diff 运行环境检查失败：\n{details}")

    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        raise RuntimeError(
            "当前 Python 环境缺少 FEG-Diff 依赖，且找不到 Conda。"
            "请从项目的 environment.yml 创建 LDX_MSMS_Diffusion 环境后再运行。"
        )
    env_name = os.environ.get("FEGDIFF_CONDA_ENV", "LDX_MSMS_Diffusion")
    env_listing = subprocess.run(
        [conda, "env", "list", "--json"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    env_paths = json.loads(env_listing.stdout).get("envs", [])
    env_exists = any(Path(path).name == env_name for path in env_paths)
    env_probe = _probe_runtime([conda, "run", "-n", env_name, "python"])
    if not env_exists:
        print(f"创建项目环境：{env_name}", flush=True)
        subprocess.run(
            [conda, "env", "create", "-y", "-f", str(ROOT / "environment.yml"), "-n", env_name],
            cwd=ROOT, check=True,
        )
    elif env_probe.returncode:
        print(f"补齐项目环境依赖：{env_name}", flush=True)
        subprocess.run(
            [conda, "env", "update", "-y", "-n", env_name, "-f", str(ROOT / "environment.yml")],
            cwd=ROOT, check=True,
        )

    env_probe = _probe_runtime([conda, "run", "-n", env_name, "python"])
    if env_probe.returncode:
        details = (env_probe.stderr or env_probe.stdout).strip()
        raise RuntimeError(f"项目环境 {env_name} 仍未通过依赖检查：\n{details}")
    user_args = [arg for arg in sys.argv[1:] if arg != RUNTIME_READY_FLAG]
    command = [
        conda, "run", "--no-capture-output", "-n", env_name,
        "python", "-m", "src.train_nist20", *user_args, RUNTIME_READY_FLAG,
    ]
    print(f"依赖检查通过，正在 {env_name} 环境中启动训练。", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return False


def _project_path(path: Path) -> Path:
    """Resolve relative paths from the repository root, not the caller's cwd."""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (ROOT / path).resolve()


def _default_run_dir(seed: int) -> Path:
    """Resume the newest NIST20 run for the selected seed."""
    checkpoints = ROOT / "checkpoints"
    run_prefix = f"nist20_seed{seed}"
    candidates: list[tuple[int, Path]] = []
    if checkpoints.is_dir():
        for directory in checkpoints.glob(f"{run_prefix}*"):
            if not directory.is_dir():
                continue
            state_path = directory / "training_state.json"
            if not state_path.is_file():
                state_path = directory / "pipeline_state.json"
            if not state_path.is_file():
                continue
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if int(state.get("signature", {}).get("seed", -1)) != seed:
                    continue
            except (OSError, ValueError, TypeError):
                continue
            candidates.append((state_path.stat().st_mtime_ns, directory))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1].resolve()
    return (checkpoints / run_prefix).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_state(path: Path) -> dict:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _normalize_optional_signature(signature: dict, defaults: dict) -> dict:
    """Compare effective settings, so explicitly passing a config default resumes."""
    normalized = dict(signature)
    for key, default in defaults.items():
        if normalized.get(key) is None:
            normalized[key] = default
    gpu_ids = normalized.get("gpus")
    if isinstance(gpu_ids, str):
        normalized["gpus"] = [part.strip() for part in gpu_ids.split(",") if part.strip()]
    elif isinstance(gpu_ids, list):
        normalized["gpus"] = [str(gpu) for gpu in gpu_ids]
    return normalized


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        directory_fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _acquire_run_lock(run_dir: Path):
    lock_path = run_dir / ".training.lock"
    lock_file = lock_path.open("a+", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, BlockingIOError) as exc:
        lock_file.close()
        raise RuntimeError(
            f"训练目录已有一个运行中的任务：{run_dir}。无需再次启动。"
        ) from exc
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"{os.getpid()}\n")
    lock_file.flush()
    return lock_file


def _run(command: list[str], env: dict[str, str]) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def _mark_stage(state_path: Path, state: dict, name: str, status: str) -> None:
    state.setdefault("stages", {})[name] = status
    _atomic_json(state_path, state)


def _ensure_stage(
    state_path: Path, state: dict, name: str, command: list[str],
    env: dict[str, str], outputs: tuple[Path, ...] = (),
) -> None:
    if (state.get("stages", {}).get(name) == "complete"
            and all(path.is_file() for path in outputs)):
        return
    _mark_stage(state_path, state, name, "running")
    _run(command, env)
    missing = [path for path in outputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"阶段 {name} 结束但缺少输出文件: {missing[0]}")
    _mark_stage(state_path, state, name, "complete")


def _write_encoder_config(
    source: Path, destination: Path, data_dir: Path, output_dir: Path,
    seed: int, epochs: int, device: str, checkpoint_every_steps: int,
    overrides: list[str], reserved: set[str],
    batch_size: int | None, grad_accumulation: int | None,
    learning_rate: float | None, weight_decay: float | None,
    allow_batch_size_change: bool = False,
) -> dict:
    import yaml

    with source.open("r", encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    _apply_overrides(config, overrides, reserved)
    config["data"]["train_file"] = str((data_dir / "train.json").resolve())
    config["data"]["validation_file"] = str((data_dir / "validation.json").resolve())
    config["train"]["seed"] = seed
    config["train"]["epochs"] = epochs
    config["train"]["device"] = device
    config["train"]["checkpoint_every_steps"] = checkpoint_every_steps
    if batch_size is not None:
        config["train"]["molecules_per_batch"] = batch_size
    if grad_accumulation is not None:
        config["train"]["grad_accumulation"] = grad_accumulation
    if learning_rate is not None:
        config["train"]["lr"] = learning_rate
    if weight_decay is not None:
        config["train"]["weight_decay"] = weight_decay
    config["output"]["directory"] = str(output_dir.resolve())
    write_config = not destination.is_file()
    if destination.is_file():
        existing_config = yaml.safe_load(destination.read_text(encoding="utf-8"))
        if existing_config != config:
            comparable_config = yaml.safe_load(yaml.safe_dump(config))
            batch_only_change = (
                allow_batch_size_change
                and isinstance(existing_config, dict)
                and isinstance(existing_config.get("train"), dict)
                and isinstance(comparable_config.get("train"), dict)
            )
            if batch_only_change:
                comparable_config["train"]["molecules_per_batch"] = (
                    existing_config["train"].get("molecules_per_batch")
                )
                batch_only_change = comparable_config == existing_config
            if not batch_only_change:
                raise ValueError("编码器训练配置与本次训练参数不一致")
            write_config = True
    if write_config:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            _fsync_directory(destination.parent)
        finally:
            temporary.unlink(missing_ok=True)
    return config


def _apply_overrides(config: dict, overrides: list[str], reserved: set[str]) -> None:
    import yaml

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"配置覆盖必须是 key=value 格式: {item}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if key in reserved:
            raise ValueError(f"{key} 由统一入口参数管理，请使用对应的 -- 参数")
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"配置中没有这个字段: {key}")
            target = target[part]
        if parts[-1] not in target:
            raise ValueError(f"配置中没有这个字段: {key}")
        target[parts[-1]] = yaml.safe_load(raw_value)


def _validate_override_fields(config, overrides: list[str], reserved: set[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"配置覆盖必须是 key=value 格式: {item}")
        key = item.split("=", 1)[0].strip()
        if key in reserved:
            raise ValueError(f"{key} 由统一入口参数管理，请使用对应的 -- 参数")
        target = config
        for part in key.split("."):
            if part not in target:
                raise ValueError(f"配置中没有这个字段: {key}")
            target = target[part]


def _parse_gpu_ids(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    gpu_ids = []
    for value_group in value:
        for item in value_group.split(","):
            item = item.strip()
            if not item:
                continue
            if "-" in item:
                bounds = item.split("-")
                if len(bounds) != 2 or not all(bound.isdecimal() for bound in bounds):
                    raise ValueError("GPU 范围格式应为 0-7")
                first, last = map(int, bounds)
                if first > last:
                    raise ValueError("GPU 范围的起始编号不能大于结束编号")
                gpu_ids.extend(str(index) for index in range(first, last + 1))
            elif item.isdecimal():
                gpu_ids.append(str(int(item)))
            else:
                raise ValueError("GPU 编号必须是非负整数，例如 --gpus 0 2 或 --gpus 0-7")
    if not gpu_ids:
        raise ValueError("请在 --gpus 后指定至少一个 GPU 编号")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpus 中不能重复指定同一张卡")
    return gpu_ids


def _validate_gpu_ids(gpu_ids: list[str] | None) -> None:
    if gpu_ids is None:
        return
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        print("未找到 nvidia-smi；GPU 可用性将由 PyTorch 在启动时检查。", flush=True)
        return
    if result.returncode:
        raise RuntimeError(f"无法读取服务器 GPU 列表：{result.stderr.strip()}")
    available = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    missing = [gpu for gpu in gpu_ids if gpu not in available]
    if missing:
        raise RuntimeError(
            f"指定的 GPU 不存在：{', '.join(missing)}；服务器可见 GPU 为："
            f"{', '.join(sorted(available, key=int))}"
        )


def _validate_reference_manifest(path: Path, data_dir: Path, sdf_path: Path) -> None:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"结构参考表清单无法读取：{path}") from exc
    expected_sources = {
        "source_split_dir": data_dir,
        "source_sdf": sdf_path,
    }
    for key, expected in expected_sources.items():
        source = manifest.get(key)
        if not isinstance(source, str) or _project_path(Path(source)) != expected.resolve():
            raise ValueError(
                f"结构参考表 {path} 与当前数据不匹配（{key}）。"
                "请检查 references 目录，避免用错误 split 的答案评测。"
            )
    if not all(split in manifest.get("splits", {}) for split in ("train", "validation", "test")):
        raise ValueError(f"结构参考表清单缺少 train/validation/test：{path}")


def _subprocess_environment(gpu_ids: list[str] | None) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
        "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_RANK",
    ):
        env.pop(name, None)
    for name in tuple(env):
        if name.startswith("TORCHELASTIC_"):
            env.pop(name, None)
    if gpu_ids is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    return env


def _latest_or_best(directory: Path) -> Path | None:
    for name in ("latest.pt", "best.pt"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    step_checkpoints = sorted(directory.glob("checkpoint_step_*.pt"), reverse=True)
    if step_checkpoints:
        return step_checkpoints[0]
    return None


def _has_training_checkpoint(directory: Path) -> bool:
    return any((directory / name).is_file() for name in ("latest.pt", "best.pt")) or any(
        directory.glob("checkpoint_step_*.pt")
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the complete NIST20 FEG-Diff training; rerun to resume."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument(
        "--reference-dir", type=Path, default=None,
        help="结构参考表目录；默认复用 <data-dir>/references",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument(
        "--encoder-config", type=Path,
        default=ROOT / "configs" / "train_global_spectrum_encoder.yaml",
    )
    parser.add_argument(
        "--run-dir", type=Path,
        default=None,
        help="训练结果目录；默认自动接续所选 seed 对应的最近训练目录",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke", action="store_true",
        help="各阶段只跑少量批次和测试样本，用于快速验证端到端流程",
    )
    parser.add_argument("--encoder-epochs", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None,
                        help="扩散训练轮数，默认读取 configs/train/train_default.yaml")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="扩散模型每卡 batch size，默认读取 configs/train/train_default.yaml")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="扩散步数，默认读取 configs/model/model_default.yaml")
    parser.add_argument("--samples-per-input", type=int, default=10)
    parser.add_argument("--checkpoint-every-steps", type=int, default=25)
    parser.add_argument(
        "--prior-workers", type=int, default=None,
        help="计算键类别先验时使用的 CPU 进程数，默认最多使用 8 个",
    )
    parser.add_argument(
        "--loader-workers", type=int, default=4,
        help="扩散训练每张 GPU 的 CPU 数据加载进程数，默认 4",
    )
    parser.add_argument(
        "--shard-workers", type=int, default=None,
        help="生成扩散训练注释分片时使用的 CPU 写入进程数；默认自动配置",
    )
    parser.add_argument(
        "--reader-workers", type=int, default=None,
        help="读取扩散训练注释 gzip 时的并行解压线程数；默认自动使用最多 16 个",
    )
    parser.add_argument(
        "--parser-workers", type=int, default=None,
        help="并行解析扩散训练注释中分子 JSON 记录的 CPU 进程数；默认自动配置",
    )
    parser.add_argument("--annotation-workers", type=int, default=4)
    parser.add_argument(
        "--gpus", "--gpu-ids", nargs="+", metavar="ID",
        default=None,
        help="指定要使用的 GPU 编号，可写 --gpus 2 3、--gpus 2,3 或 --gpus 2-5",
    )
    parser.add_argument("--encoder-batch-size", type=int, default=None,
                        help="编码器每张 GPU 的分子组批大小，默认读取编码器配置")
    parser.add_argument("--encoder-grad-accumulation", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="第二阶段学习率，默认读取 configs/train/train_default.yaml")
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--gradient-clip", type=float, default=None)
    parser.add_argument("--encoder-learning-rate", type=float, default=None)
    parser.add_argument("--encoder-weight-decay", type=float, default=None)
    parser.add_argument("--encoder-set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="覆盖编码器配置，如 train.grad_accumulation=4 data.max_peaks=48")
    parser.add_argument("--train-set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="覆盖第二阶段配置，如 train.lr=0.0005 model.dropout=0.1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(RUNTIME_READY_FLAG, action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.smoke:
        args.encoder_epochs = 1
        args.epochs = 1
        args.batch_size = 2
        args.timesteps = 4
        args.samples_per_input = 1
        args.checkpoint_every_steps = 1
        args.encoder_batch_size = 4
        args.encoder_grad_accumulation = 1
        args.loader_workers = 0
        args.encoder_set.extend((
            "data.max_train_groups=16",
            "data.max_val_groups=8",
            "train.max_steps_per_epoch=2",
        ))
    if not _ensure_project_runtime():
        return 0
    if args.prior_workers is not None and args.prior_workers < 1:
        raise ValueError("--prior-workers 必须至少为 1")
    if args.loader_workers < 0:
        raise ValueError("--loader-workers 不能小于 0")
    if args.shard_workers is not None and args.shard_workers < 1:
        raise ValueError("--shard-workers 必须至少为 1")
    if args.reader_workers is not None and args.reader_workers < 1:
        raise ValueError("--reader-workers 必须至少为 1")
    if args.parser_workers is not None and args.parser_workers < 1:
        raise ValueError("--parser-workers 必须至少为 1")
    import yaml
    from src.utils import load_config

    requested_gpus = args.gpus
    gpu_ids = _parse_gpu_ids(requested_gpus)
    _validate_gpu_ids(gpu_ids)
    if gpu_ids is not None and not args.device.startswith("cuda"):
        raise ValueError("指定 --gpus 时 --device 必须使用 cuda")
    device = "cuda" if gpu_ids is not None else args.device
    environment = _subprocess_environment(gpu_ids)
    data_dir = _project_path(args.data_dir)
    annotation_dir = _project_path(args.annotation_dir)
    sdf_path = _project_path(args.sdf)
    config_path = _project_path(args.config)
    encoder_config_path = _project_path(args.encoder_config)
    run_dir = (
        _default_run_dir(args.seed)
        if args.run_dir is None
        else _project_path(args.run_dir)
    )
    reference_dir = (
        data_dir / "references"
        if args.reference_dir is None
        else _project_path(args.reference_dir)
    )

    for split in ("train", "validation", "test"):
        split_path = data_dir / f"{split}.json"
        if not split_path.is_file():
            raise FileNotFoundError(
                f"缺少已划分的 NIST20 数据: {split_path}。"
                "请先生成固定的 train/validation/test split。"
            )
    if not sdf_path.is_file():
        raise FileNotFoundError(f"找不到 NIST SDF: {sdf_path}")
    if not config_path.is_file() or not encoder_config_path.is_file():
        raise FileNotFoundError("找不到训练配置文件，请从仓库根目录启动训练")
    if args.samples_per_input < 1 or args.checkpoint_every_steps < 1:
        raise ValueError("samples-per-input 与 checkpoint-every-steps 必须大于 0")
    if args.annotation_workers < 1:
        raise ValueError("annotation-workers 必须大于 0")
    if args.encoder_batch_size is not None and args.encoder_batch_size < 1:
        raise ValueError("encoder-batch-size 必须大于 0")
    if args.encoder_grad_accumulation is not None and args.encoder_grad_accumulation < 1:
        raise ValueError("encoder-grad-accumulation 必须大于 0")
    if any(value is not None and value <= 0 for value in (
        args.learning_rate, args.encoder_learning_rate,
    )):
        raise ValueError("learning-rate 必须大于 0")
    if any(value is not None and value < 0 for value in (
        args.weight_decay, args.encoder_weight_decay,
    )):
        raise ValueError("weight-decay 不能小于 0")
    if args.gradient_clip is not None and args.gradient_clip <= 0:
        raise ValueError("gradient-clip 必须大于 0")

    run_dir.mkdir(parents=True, exist_ok=True)
    run_lock = _acquire_run_lock(run_dir)
    print(
        f"训练结果目录：{run_dir}\n"
        f"使用 GPU：{', '.join(gpu_ids) if gpu_ids else 'CPU'}\n"
        f"扩散训练 DataLoader workers/GPU：{args.loader_workers}",
        flush=True,
    )
    state_path = run_dir / "training_state.json"
    legacy_state_path = run_dir / "pipeline_state.json"
    if not state_path.exists() and legacy_state_path.is_file():
        state_path = legacy_state_path
    encoder_config_out = run_dir / "encoder_config.yaml"
    encoder_dir = run_dir / "encoder"
    phase2_dir = run_dir / "phase2"
    phase2_config_out = phase2_dir / "run_config.yaml"
    inference_path = run_dir / "inference" / "test.json"

    with encoder_config_path.open("r", encoding="utf-8-sig") as stream:
        encoder_config = yaml.safe_load(stream)
    encoder_epochs = int(
        encoder_config["train"]["epochs"]
        if args.encoder_epochs is None else args.encoder_epochs
    )
    if encoder_epochs < 1:
        raise ValueError("encoder-epochs 必须大于 0")
    encoder_reserved = {
        "data.train_file", "data.validation_file", "output.directory",
        "train.seed", "train.epochs", "train.device", "train.checkpoint_every_steps",
    }
    phase2_reserved = {
        "dataset.train_annotations", "dataset.val_annotations",
        "general.seed", "general.device", "model.timesteps",
        "model.global_spectrum_encoder_checkpoint", "train.num_epochs",
        "train.batch_size", "train.checkpoint_every_steps", "train.num_workers",
    }
    _apply_overrides(encoder_config, args.encoder_set, encoder_reserved)
    encoder_world_size = len(gpu_ids) if gpu_ids is not None and len(gpu_ids) > 1 else 1
    encoder_batch_size_per_gpu = int(
        args.encoder_batch_size
        if args.encoder_batch_size is not None
        else encoder_config["train"]["molecules_per_batch"]
    )
    if encoder_batch_size_per_gpu < 1:
        raise ValueError("encoder-batch-size 必须大于 0")
    encoder_batch_size_global = encoder_batch_size_per_gpu * encoder_world_size
    print(
        f"谱图编码器：{encoder_world_size} 个进程（每卡 1 个），"
        f"batch/GPU={encoder_batch_size_per_gpu} 组，"
        f"全局 batch={encoder_batch_size_global} 组，"
        f"梯度累积={int(encoder_config['train']['grad_accumulation']) if args.encoder_grad_accumulation is None else args.encoder_grad_accumulation}",
        flush=True,
    )
    phase2_config = load_config(str(config_path.parent), config_path.name)
    args.epochs = int(
        phase2_config.train.num_epochs if args.epochs is None else args.epochs
    )
    args.batch_size = int(
        phase2_config.train.batch_size if args.batch_size is None else args.batch_size
    )
    args.timesteps = int(
        phase2_config.model.timesteps if args.timesteps is None else args.timesteps
    )
    if args.epochs < 1 or args.batch_size < 1 or args.timesteps < 1:
        raise ValueError("epochs、batch-size 和 timesteps 必须大于 0")
    _validate_override_fields(phase2_config, args.train_set, phase2_reserved)
    signature_defaults = {
        "smoke": False,
        "loader_workers": 0 if args.smoke else 4,
        "encoder_set": [],
        "train_set": [],
        "encoder_batch_size": int(encoder_config["train"]["molecules_per_batch"]),
        "encoder_grad_accumulation": int(encoder_config["train"]["grad_accumulation"]),
        "encoder_learning_rate": float(encoder_config["train"]["lr"]),
        "encoder_weight_decay": float(encoder_config["train"]["weight_decay"]),
        "learning_rate": float(phase2_config.train.lr),
        "weight_decay": float(phase2_config.train.weight_decay),
        "gradient_clip": float(phase2_config.train.grad_clip),
    }
    run_signature = {
        "schema_version": 1,
        "data_dir": str(data_dir),
        "annotation_dir": str(annotation_dir),
        "sdf": str(sdf_path),
        "config_sha256": _sha256(config_path),
        "encoder_config_sha256": _sha256(encoder_config_path),
        "seed": args.seed,
        "smoke": args.smoke,
        "loader_workers": args.loader_workers,
        "encoder_epochs": encoder_epochs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "timesteps": args.timesteps,
        "samples_per_input": args.samples_per_input,
        "checkpoint_every_steps": args.checkpoint_every_steps,
        "annotation_workers": args.annotation_workers,
        "device": device,
        "gpus": gpu_ids,
        "encoder_batch_size": args.encoder_batch_size,
        "encoder_batch_size_per_gpu": encoder_batch_size_per_gpu,
        "encoder_batch_size_global": encoder_batch_size_global,
        "encoder_world_size": encoder_world_size,
        "encoder_grad_accumulation": args.encoder_grad_accumulation,
        "encoder_learning_rate": args.encoder_learning_rate,
        "encoder_weight_decay": args.encoder_weight_decay,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_clip": args.gradient_clip,
        "encoder_set": args.encoder_set,
        "train_set": args.train_set,
    }
    run_signature = _normalize_optional_signature(run_signature, signature_defaults)
    if state_path.exists():
        with state_path.open("r", encoding="utf-8") as stream:
            state = json.load(stream)
        original_signature = state.get("signature", {})
        saved_signature = {
            key: value for key, value in original_signature.items()
            if key != "code_sha256"
        }
        saved_signature = _normalize_optional_signature(saved_signature, signature_defaults)
        if saved_signature != run_signature:
            changed = {
                key for key in set(saved_signature) | set(run_signature)
                if saved_signature.get(key) != run_signature.get(key)
            }
            encoder_batch_fields = {
                "encoder_batch_size", "encoder_batch_size_per_gpu",
                "encoder_batch_size_global", "encoder_world_size",
            }
            encoder_stage_reusable = (
                state.get("stages", {}).get("encoder") == "complete"
                and (encoder_dir / "best.pt").is_file()
            )
            encoder_checkpoint_exists = _latest_or_best(encoder_dir) is not None
            phase2_checkpoint_exists = _has_training_checkpoint(phase2_dir)
            encoder_resume_batch_change = (
                changed
                and changed.issubset(encoder_batch_fields)
                and encoder_checkpoint_exists
                and not phase2_checkpoint_exists
            )
            if changed and changed.issubset(encoder_batch_fields) and encoder_stage_reusable:
                state["signature"] = run_signature
            elif encoder_resume_batch_change:
                state["signature"] = run_signature
            elif changed == {"gpus"}:
                saved_gpu_count = len(saved_signature.get("gpus") or []) or 1
                current_gpu_count = len(gpu_ids or []) or 1
                phase2_complete = state.get("stages", {}).get("phase2") == "complete"
                phase2_has_checkpoint = _has_training_checkpoint(phase2_dir)
                if (not phase2_has_checkpoint or phase2_complete
                        or saved_gpu_count == current_gpu_count):
                    state["signature"] = run_signature
                else:
                    raise ValueError(
                        "这个训练目录已有模型检查点，而且本次 GPU 数量与上次不同。"
                        "续训请保持相同 GPU 数量；如果要改变卡数，请使用新的 --run-dir。"
                    )
            else:
                changed_names = ", ".join(sorted(changed))
                raise ValueError(
                    f"这个训练目录的参数与本次不一致（{changed_names}）。"
                    "请用原参数继续训练，或通过 --run-dir 指定新的训练目录。"
                )
        if original_signature != run_signature:
            state["signature"] = run_signature
            _atomic_json(state_path, state)
    else:
        atomic_temps = (f".{state_path.name}.", ".pipeline_state.json.", ".encoder_config.yaml.")
        existing = [
            path for path in run_dir.iterdir()
            if path != state_path and path.name != ".training.lock" and not (
                path.name.endswith(".tmp")
                and any(path.name.startswith(prefix) for prefix in atomic_temps)
            )
        ]
        if existing:
            raise FileExistsError(
                f"训练目录已有中间结果但缺少状态文件: {existing[0]}；请指定新的 --run-dir"
            )
        state = {"signature": run_signature, "stages": {}}
        _atomic_json(state_path, state)

    python = sys.executable
    train_annotations = annotation_dir / "train_annotation.json.gz"
    validation_annotations = annotation_dir / "validation_annotation.json.gz"
    annotation_complete = train_annotations.is_file() and validation_annotations.is_file()
    if not annotation_complete:
        annotation_command = [
            python, "-m", "data_processing.annotate_icicle_msms",
            "--input-format", "splits",
            "--train-json", str(data_dir / "train.json"),
            "--validation-json", str(data_dir / "validation.json"),
            "--sdf", str(sdf_path),
            "--output", str(annotation_dir),
            "--stage", "all",
            "--workers", str(args.annotation_workers),
            "--split-output-compression", "gzip",
        ]
        _ensure_stage(
            state_path, state, "annotations", annotation_command,
            environment, (train_annotations, validation_annotations),
        )
    else:
        _mark_stage(state_path, state, "annotations", "complete")

    if not train_annotations.is_file() or not validation_annotations.is_file():
        raise FileNotFoundError("注释阶段结束后仍缺少 train/validation annotation 文件")

    reference_manifest = reference_dir / "manifest.json.gz"
    reference_files = tuple(
        reference_dir / f"{split}_references.json.gz"
        for split in ("train", "validation", "test")
    )
    test_references = reference_dir / "test_references.json.gz"
    if not reference_manifest.is_file() or not all(path.is_file() for path in reference_files):
        reference_command = [
            python, "-m", "data_processing.build_split_references",
            "--split-dir", str(data_dir),
            "--sdf", str(sdf_path),
            "--output-dir", str(reference_dir),
        ]
        if any(reference_dir.glob("*.json.gz")):
            reference_command.append("--overwrite")
        _ensure_stage(
            state_path, state, "references", reference_command,
            environment, (*reference_files, reference_manifest),
        )
    else:
        _mark_stage(state_path, state, "references", "complete")
    _validate_reference_manifest(reference_manifest, data_dir, sdf_path)

    data_state = {
        str(path): _file_state(path)
        for path in (
            data_dir / "train.json", data_dir / "validation.json", data_dir / "test.json",
            train_annotations, validation_annotations, sdf_path,
        )
    }
    previous_data_state = state.get("data_state")
    if previous_data_state is not None and previous_data_state != data_state:
        previous_reference_entries = {
            key: value for key, value in previous_data_state.items()
            if Path(str(value.get("path", key))).name == "test_references.json.gz"
        }
        previous_core_state = {
            key: value for key, value in previous_data_state.items()
            if Path(str(value.get("path", key))).name != "test_references.json.gz"
        }
        if previous_core_state != data_state:
            raise ValueError(
                "训练输入文件在继续训练期间发生变化；为避免混用数据，请检查 split、"
                "标注和 SDF 文件。"
            )
        if previous_reference_entries:
            print(
                "检测到旧版本把测试参考表存放在训练目录；已验证新参考表对应相同 split 和 SDF，"
                "继续复用原训练状态。",
                flush=True,
            )
    state["data_state"] = data_state
    _atomic_json(state_path, state)

    encoder_checkpoint = encoder_dir / "best.pt"
    encoder_already_complete = (
        state.get("stages", {}).get("encoder") == "complete"
        and encoder_checkpoint.is_file()
        and encoder_config_out.is_file()
    )
    if encoder_already_complete:
        with encoder_config_out.open("r", encoding="utf-8") as stream:
            encoder_config = yaml.safe_load(stream)
    else:
        encoder_config = _write_encoder_config(
            encoder_config_path, encoder_config_out, data_dir, encoder_dir,
            args.seed, encoder_epochs, device, args.checkpoint_every_steps,
            args.encoder_set, encoder_reserved, encoder_batch_size_global,
            args.encoder_grad_accumulation, args.encoder_learning_rate,
            args.encoder_weight_decay,
            allow_batch_size_change=_latest_or_best(encoder_dir) is not None,
        )
    if state.get("stages", {}).get("encoder") != "complete" or not encoder_checkpoint.is_file():
        encoder_arguments = [
            python, "-m", "src.train_global_spectrum_encoder",
            "--config", str(encoder_config_out),
            "--output-dir", str(encoder_dir),
            "--device", device,
            "--checkpoint-every-steps", str(args.checkpoint_every_steps),
        ]
        if encoder_world_size > 1:
            encoder_command = [
                python, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                f"--nproc_per_node={encoder_world_size}",
                "-m", "src.train_global_spectrum_encoder", *encoder_arguments[3:],
            ]
        else:
            encoder_command = [*encoder_arguments]
        resume_checkpoint = _latest_or_best(encoder_dir)
        if resume_checkpoint is not None:
            encoder_command.extend(["--resume", str(resume_checkpoint)])
        _ensure_stage(
            state_path, state, "encoder", encoder_command,
            environment, (encoder_checkpoint,),
        )
    if not encoder_checkpoint.is_file():
        raise FileNotFoundError(f"编码器训练结束但没有 best checkpoint: {encoder_checkpoint}")

    phase2_arguments = [
        "--config", str(config_path),
        "--train-annotations", str(train_annotations),
        "--val-annotations", str(validation_annotations),
        "--train-references", str(reference_dir / "train_references.json.gz"),
        "--global-spectrum-encoder-checkpoint", str(encoder_checkpoint),
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--checkpoint-every-steps", str(args.checkpoint_every_steps),
        "--loader-workers", str(args.loader_workers),
        "--run-dir", str(phase2_dir),
    ]
    if args.shard_workers is not None:
        phase2_arguments.extend(["--shard-workers", str(args.shard_workers)])
    if args.reader_workers is not None:
        phase2_arguments.extend(["--reader-workers", str(args.reader_workers)])
    if args.parser_workers is not None:
        phase2_arguments.extend(["--parser-workers", str(args.parser_workers)])
    if args.smoke:
        phase2_arguments.extend((
            "--max-train-batches", "2",
            "--max-val-batches", "1",
        ))
    if args.prior_workers is not None:
        phase2_arguments.extend(["--prior-workers", str(args.prior_workers)])
    phase2_overrides = list(args.train_set)
    phase2_overrides.extend((
        f"model.timesteps={args.timesteps}",
        f"general.device={device}",
    ))
    if args.learning_rate is not None:
        phase2_overrides.append(f"train.lr={args.learning_rate}")
    if args.weight_decay is not None:
        phase2_overrides.append(f"train.weight_decay={args.weight_decay}")
    if args.gradient_clip is not None:
        phase2_overrides.append(f"train.grad_clip={args.gradient_clip}")
    phase2_arguments.extend(["--set", *phase2_overrides])
    if gpu_ids is not None and len(gpu_ids) > 1:
        phase2_command = [
            python, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            f"--nproc_per_node={len(gpu_ids)}", "-m", "src.train",
            *phase2_arguments,
        ]
    else:
        phase2_command = [python, "-m", "src.train", *phase2_arguments]
    phase2_checkpoint = phase2_dir / "best.pt"
    if (state.get("stages", {}).get("phase2") != "complete"
            or not phase2_checkpoint.is_file() or not phase2_config_out.is_file()):
        resume_checkpoint = _latest_or_best(phase2_dir)
        if resume_checkpoint is not None:
            phase2_command.extend(["--resume", str(resume_checkpoint)])
        _ensure_stage(
            state_path, state, "phase2", phase2_command,
            environment, (phase2_checkpoint, phase2_config_out),
        )
    if not phase2_checkpoint.is_file():
        raise FileNotFoundError(f"图扩散训练结束但没有 best checkpoint: {phase2_checkpoint}")

    if inference_path.is_file():
        with inference_path.open("r", encoding="utf-8") as stream:
            json.load(stream)
        _mark_stage(state_path, state, "inference", "complete")
    else:
        inference_command = [
            python, "-m", "src.sample",
            "--config", str(phase2_config_out),
            "--checkpoint", str(phase2_checkpoint),
            "--samples", str(data_dir / "test.json"),
            "--reference-file", str(test_references),
            "--samples-per-input", str(args.samples_per_input),
            "--seed", str(args.seed),
            "--device", device,
            "--output", str(inference_path),
        ]
        if args.smoke:
            inference_command.extend(["--max-samples", "2"])
        if (Path(str(inference_path) + ".progress.jsonl").is_file()
                or Path(str(inference_path) + ".state.json").is_file()):
            inference_command.append("--resume")
        _ensure_stage(
            state_path, state, "inference", inference_command,
            environment, (inference_path,),
        )

    _mark_stage(state_path, state, "complete", "complete")
    print(f"\n训练完成。模型检查点: {phase2_checkpoint}", flush=True)
    print(f"test 预测与指标: {inference_path}", flush=True)
    print(f"断点状态: {state_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
