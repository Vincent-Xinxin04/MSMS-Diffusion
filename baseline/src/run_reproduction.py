#!/usr/bin/env python3
"""Single command-line entry point for the NIST20 baseline reproductions.

Examples (from the repository root):
  python -X utf8 src/run_reproduction.py --prepare-data
  python -X utf8 src/run_reproduction.py --model DiffMS --run-inference --evaluate
  python -X utf8 src/run_reproduction.py --model MBGen --train --run-inference --evaluate

Model adapters remain in their baseline-specific files because their runtimes
and native APIs differ. This file owns the run order, model registry, data
preparation, multi-seed training, inference dispatch, and evaluation dispatch.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import signal
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import (
    ensure_conda_runtime,
    read_jsonl,
    validate_model_input,
    validate_predictions,
    write_jsonl_atomic,
)
from common import enable_progress_only_output


ROOT = Path(__file__).resolve().parents[1]
REPRO_DIR = Path(__file__).resolve().parent
SPLIT_SCRIPT = ROOT.parent / "data_processing" / "split_nist20.py"
PREPARE_SCRIPT = ROOT / "src" / "prepare_nist20.py"
EVALUATION_SCRIPT = REPRO_DIR / "evaluate_predictions.py"
PREPARED_DIR = ROOT / "data" / "Processed data" / "NIST20_reproduction"
SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
RESULTS_DIR = ROOT / "data" / "Results" / "NIST20_baselines"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FRIGID_PREDICTIONS_DIR = PREDICTIONS_DIR / "frigid"
DIFFMS_PREDICTIONS_DIR = PREDICTIONS_DIR / "diffms"
MBGEN_ROOT = ROOT / "baselines" / "MBGen"
MBGEN_NIST20_DATA_SCRIPT = MBGEN_ROOT / "data_processing" / "prepare_mbgen_training_data.py"
MBGEN_DATA_ROOT = Path(
    os.environ.get("MBGEN_DATA_DIR", MBGEN_ROOT / "data")
).expanduser()
if not MBGEN_DATA_ROOT.is_absolute():
    MBGEN_DATA_ROOT = (ROOT / MBGEN_DATA_ROOT).resolve()
MBGEN_RESULTS_DIR = RESULTS_DIR / "MBGen"
MBGEN_TRAINING_DIR = MBGEN_RESULTS_DIR / "training"
MBGEN_MANIFEST = MBGEN_TRAINING_DIR / "training_manifest.json"
MBGEN_DATA_PROTOCOL = "nist20-train-val-v2"
MBGEN_TRAIN_EPOCHS = 150
MBGEN_PREDICTIONS_DIR = PREDICTIONS_DIR / "mbgen"
DEFAULT_SEEDS = (42, 43, 44)
MIST_DECODER_NAMES = (
    "MIST+Neuraldecipher", "MIST+MolForge", "MIST+MSNovelist",
)
MBGEN_READY_FLAG = "--mbgen-runtime-ready"
MADGEN_PREDICTIONS_DIR = PREDICTIONS_DIR / "madgen"
MADGEN_GENERATOR_DIR = RESULTS_DIR / "MADGEN" / "generator"
MADGEN_RETRIEVER_DIR = RESULTS_DIR / "MADGEN" / "retriever"
MADGEN_ADAPTER_VERSION = 3
MSANCHOR_ADAPTER_VERSION = 1
MADGEN_GENERATOR_EPOCHS = 20
RUN_STATE_PATH = RESULTS_DIR / "run_state.json"
ACTIVE_RUN_STATE: dict[str, Any] | None = None

INPUT_CONTRACT = {
    "required_fields": ["sample_id", "formula", "peaks"],
    "forbidden_fields": [
        "target_smiles", "target_inchikey", "target_formula",
        "smiles", "inchikey", "name",
    ],
}
MODEL_REGISTRY = [
    {
        "name": "DiffMS",
        "repo_path": "baselines/DiffMS",
        "adapter_entrypoint": "src/diffms.py",
        "checkpoint_dir": "baselines/DiffMS/checkpoints",
    },
    {
        "name": "FRIGID",
        "repo_path": "baselines/FRIGID",
        "adapter_entrypoint": "src/frigid.py",
        "checkpoint_dir": "baselines/FRIGID",
        "adapter_args": ["--full"],
    },
    {
        "name": "MADGEN",
        "repo_path": "baselines/MADGEN",
        "adapter_entrypoint": "src/madgen.py",
        "checkpoint_dir": "baselines/MADGEN/checkpoints",
    },
    {
        "name": "MBGen",
        "repo_path": "baselines/MBGen",
        "adapter_entrypoint": "src/mbgen.py",
        "checkpoint_dir": "baselines/MBGen/checkpoints",
    },
    {
        "name": "MSAnchor",
        "repo_path": "baselines/MSAnchor",
        "adapter_entrypoint": "src/msanchor.py",
        "checkpoint_dir": "data/Results/NIST20_baselines/MSAnchor",
        "note": "按论文描述实现的 NIST20 两阶段复现；仅运行 seed 42",
    },
    {
        "name": "MIST+Neuraldecipher",
        "repo_path": "baselines/MISTNeuraldecipher",
        "adapter_entrypoint": "src/mist_decoder_adapter.py",
        "adapter_args": ["--model", "MIST+Neuraldecipher"],
        "checkpoint_dir": "data/Results/NIST20_baselines/mist_neuraldecipher",
        "note": "decoder 仅用 NIST20 train 训练；validation 选模；使用公开预训练 MIST 与 CDDD",
    },
    {
        "name": "MIST+MolForge",
        "repo_path": "baselines/MISTMolForge",
        "adapter_entrypoint": "src/mist_decoder_adapter.py",
        "adapter_args": ["--model", "MIST+MolForge"],
        "checkpoint_dir": "data/Results/NIST20_baselines/mist_molforge",
        "note": "MolForge decoder 仅用 NIST20 train 训练；不使用论文的外部约 2.8M 分子语料",
    },
    {
        "name": "MIST+MSNovelist",
        "repo_path": "baselines/MISTMSNovelist",
        "adapter_entrypoint": "src/mist_decoder_adapter.py",
        "adapter_args": ["--model", "MIST+MSNovelist"],
        "checkpoint_dir": "data/Results/NIST20_baselines/mist_msnovelist",
        "note": "formula-guided LSTM decoder 仅用 NIST20 train 训练；validation 选模",
    },
]


def rooted_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def model_slug(name: str) -> str:
    return "_".join(
        "".join(char.lower() if char.isalnum() else " " for char in name).split()
    )


def standard_prediction_path(name: str) -> Path:
    slug = model_slug(name)
    return PREDICTIONS_DIR / slug / f"{slug}.jsonl"


def migrate_legacy_standard_prediction(name: str, input_path: Path, top_k: int) -> Path:
    """Adopt a complete legacy flat prediction into its model-specific folder."""
    target = standard_prediction_path(name)
    slug = model_slug(name)
    if slug != "frigid":
        return target
    legacy = PREDICTIONS_DIR / f"{slug}.jsonl"
    if target.is_file() and legacy.is_file():
        if complete_prediction(input_path, target, top_k) and complete_prediction(
            input_path, legacy, top_k
        ):
            raise RuntimeError(
                f"{name} 新旧位置都有完整预测，未覆盖任何一份：{target}；{legacy}"
            )
        return target
    if target.exists() or not legacy.is_file() or not complete_prediction(input_path, legacy, top_k):
        return target

    legacy_workdirs = sorted(PREDICTIONS_DIR.glob(".frigid.jsonl.work-*"))
    legacy_progress = PREDICTIONS_DIR / "frigid.progress.json"
    legacy_iceberg = PREDICTIONS_DIR / "frigid_iceberg_cache"
    archive_dir = FRIGID_PREDICTIONS_DIR / "work" / "legacy"
    new_progress = FRIGID_PREDICTIONS_DIR / "frigid.progress.json"
    new_iceberg = FRIGID_PREDICTIONS_DIR / "frigid_iceberg_cache"
    conflicts = [
        (source, archive_dir / source.name.lstrip("."))
        for source in legacy_workdirs
        if (archive_dir / source.name.lstrip(".")).exists()
    ]
    if legacy_progress.exists() and new_progress.exists():
        conflicts.append((legacy_progress, new_progress))
    if legacy_iceberg.exists() and new_iceberg.exists():
        conflicts.append((legacy_iceberg, new_iceberg))
    if conflicts:
        details = "; ".join(f"{source} 与 {destination}" for source, destination in conflicts)
        raise RuntimeError(f"FRIGID 旧、新中间文件同时存在，未覆盖：{details}")

    target.parent.mkdir(parents=True, exist_ok=True)
    for source in legacy_workdirs:
        archive_dir.mkdir(parents=True, exist_ok=True)
        destination = archive_dir / source.name.lstrip(".")
        os.replace(source, destination)
    if legacy_progress.exists():
        os.replace(legacy_progress, new_progress)
    if legacy_iceberg.exists():
        os.replace(legacy_iceberg, new_iceberg)
    os.replace(legacy, target)
    print(f"已迁移完整 {name} 预测：{legacy} -> {target}", flush=True)
    return target


def parse_checkpoint(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--checkpoint 格式为 模型名=权重路径")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("--checkpoint 格式为 模型名=权重路径")
    return name, path


def _linux_descendants(parent_pid: int) -> list[int]:
    """Find child processes, including torchrun workers in separate process groups."""
    proc = Path("/proc")
    if os.name != "posix" or not proc.is_dir():
        return []
    descendants: list[int] = []
    pending = [parent_pid]
    while pending:
        pid = pending.pop()
        try:
            child_pids = [
                int(value) for value in
                (proc / str(pid) / "task" / str(pid) / "children").read_text().split()
            ]
        except (OSError, ValueError):
            continue
        descendants.extend(child_pids)
        pending.extend(child_pids)
    return descendants


def _raise_keyboard_interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def run_command(
    command: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None,
    *, announce: bool = True,
) -> None:
    if announce:
        print("执行：" + shlex.join(command), flush=True)
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        start_new_session=(os.name == "posix"),
    )
    prior_handlers: dict[int, Any] = {}
    if os.name == "posix":
        for signum in (signal.SIGTERM, signal.SIGHUP):
            prior_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, _raise_keyboard_interrupt)
    recent_descendants: list[int] = []
    try:
        while True:
            recent_descendants = _linux_descendants(process.pid)
            try:
                return_code = process.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        if os.name == "posix":
            descendants = list(dict.fromkeys(
                recent_descendants + _linux_descendants(process.pid)
            ))
            for pid in reversed(descendants):
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            for pid in reversed(descendants):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.terminate()
        process.wait()
        raise
    finally:
        for signum, handler in prior_handlers.items():
            signal.signal(signum, handler)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_run_state() -> None:
    if ACTIVE_RUN_STATE is None:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = RUN_STATE_PATH.with_name(RUN_STATE_PATH.name + ".tmp")
    temporary.write_text(
        json.dumps(ACTIVE_RUN_STATE, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, RUN_STATE_PATH)


def record_step(step: str, status: str, **details: Any) -> None:
    if ACTIVE_RUN_STATE is None:
        return
    steps = ACTIVE_RUN_STATE.setdefault("steps", {})
    if not isinstance(steps, dict):
        steps = {}
        ACTIVE_RUN_STATE["steps"] = steps
    previous = steps.get(step, {})
    entry = dict(previous) if isinstance(previous, dict) else {}
    entry.update(details)
    entry.update(status=status, updated_at=timestamp())
    if status == "running":
        entry["started_at"] = timestamp()
        entry.pop("error", None)
    elif status == "completed":
        entry["completed_at"] = timestamp()
        entry.pop("error", None)
    elif status in {"failed", "interrupted"}:
        entry["stopped_at"] = timestamp()
    steps[step] = entry
    if status == "running":
        ACTIVE_RUN_STATE["current_step"] = step
    elif ACTIVE_RUN_STATE.get("current_step") == step:
        ACTIVE_RUN_STATE["current_step"] = None
    ACTIVE_RUN_STATE["updated_at"] = timestamp()
    save_run_state()


def run_recorded_step(step: str, action, **details: Any):
    record_step(step, "running", **details)
    try:
        result = action()
    except KeyboardInterrupt:
        record_step(step, "interrupted", **details)
        raise
    except Exception as exc:
        record_step(step, "failed", error=f"{type(exc).__name__}: {exc}", **details)
        raise
    record_step(step, "completed", **details)
    return result


def complete_prediction(input_path: Path, prediction_path: Path, top_k: int) -> bool:
    try:
        validate_predictions(input_path, prediction_path, top_k=top_k)
        return True
    except (OSError, ValueError):
        return False


def load_registry() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = {
        "unified_input_contract": INPUT_CONTRACT,
        "models": MODEL_REGISTRY,
    }
    return manifest, {row["name"]: row for row in manifest["models"]}


def prepare_nist20(common_python: Path) -> None:
    split_files = [SPLIT_DIR / f"{name}.json" for name in ("train", "validation", "test")]
    if all(path.is_file() and path.stat().st_size for path in split_files):
        print("NIST20 分子级划分已存在，跳过 split", flush=True)
    elif SPLIT_DIR.exists() and any(SPLIT_DIR.iterdir()):
        raise RuntimeError(
            f"NIST20 划分目录不完整：{SPLIT_DIR}。检查并移走不完整的派生目录后重试。"
        )
    else:
        run_command([str(common_python), str(SPLIT_SCRIPT)])

    model_input = PREPARED_DIR / "model_input.jsonl"
    ground_truth = PREPARED_DIR / "ground_truth.jsonl"
    if model_input.is_file() and ground_truth.is_file():
        print("NIST20 统一输入和真值已存在，跳过转换", flush=True)
        return
    if PREPARED_DIR.exists():
        run_command([str(common_python), str(PREPARE_SCRIPT), "--overwrite"])
    else:
        run_command([str(common_python), str(PREPARE_SCRIPT)])


def require_mbgen_data() -> None:
    manifest_path = MBGEN_DATA_ROOT / "nist20" / "prepare_manifest.json"
    required = (
        manifest_path,
        MBGEN_DATA_ROOT / "nist20" / "labels.tsv",
        MBGEN_DATA_ROOT / "nist20" / "split.tsv",
        MBGEN_DATA_ROOT / "nist20" / "spec_files",
        MBGEN_DATA_ROOT / "nist20" / "subformulae" / "default_subformulae",
        MBGEN_DATA_ROOT / "fp2mol" / "nist20" / "preprocessed" / "nist20_train.csv",
        MBGEN_DATA_ROOT / "fp2mol" / "nist20" / "preprocessed" / "nist20_val.csv",
        MBGEN_DATA_ROOT / "fp2mol" / "nist20" / "stats",
    )
    missing = [str(path) for path in required if not path.exists()]
    if not missing:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") != "completed" or manifest.get("training_dataset") != "NIST20":
                missing.append(f"有效的 NIST20 准备清单（{manifest_path}）")
        except (OSError, ValueError, TypeError):
            missing.append(f"有效的 NIST20 准备清单（{manifest_path}）")
    if missing:
        raise FileNotFoundError(
            "MBGen 的 NIST20 训练数据尚未准备齐：\n"
            + "\n".join(f"  - {path}" for path in missing)
        )


def prepare_mbgen_data() -> None:
    split_files = [SPLIT_DIR / f"{name}.json" for name in ("train", "validation")]
    if not all(path.is_file() and path.stat().st_size for path in split_files):
        raise FileNotFoundError(
            f"缺少现成的 NIST20 train/validation 划分：{SPLIT_DIR}。"
            "请先运行统一数据准备命令 --prepare-data；MBGen 不会自行重新切分数据。"
        )

    sdf_path = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
    if not sdf_path.is_file():
        raise FileNotFoundError(f"MBGen NIST20 结构恢复需要原始 SDF：{sdf_path}")
    env = os.environ.copy()
    env["MBGEN_DATA_DIR"] = str(MBGEN_DATA_ROOT)
    run_command(
        [
            sys.executable,
            str(MBGEN_NIST20_DATA_SCRIPT),
            "--split-dir", str(SPLIT_DIR),
            "--sdf", str(sdf_path),
            "--data-dir", str(MBGEN_DATA_ROOT),
        ],
        cwd=MBGEN_ROOT,
        env=env,
    )
    require_mbgen_data()


def mbgen_runtime_probe() -> str:
    return r'''import importlib
import importlib.metadata
import sys

failures = []
print(f"Python: {sys.executable} ({sys.version.split()[0]})")
print(f"Conda prefix: {sys.prefix}")

if sys.version_info[:2] != (3, 9):
    failures.append(f"Python 3.9 required; found {sys.version.split()[0]}")

modules = (
    "torch", "torch_geometric", "pytorch_lightning", "rdkit", "numpy", "scipy",
    "hydra", "omegaconf", "myopic_mces", "pulp", "wandb", "torchmetrics",
    "overrides", "h5py", "seaborn", "pandas", "openpyxl", "matplotlib",
    "tqdm", "tqdm_joblib", "src.datasets.fp2mol_dataset",
    "src.datasets.spec2mol_dataset", "src.mist.data.datasets",
    "src.mist.data.splitter", "src.mist.data.featurizers",
)
loaded = {}
for name in modules:
    try:
        loaded[name] = importlib.import_module(name)
    except Exception as exc:
        failures.append(f"import {name}: {type(exc).__name__}: {exc}")

if "torch" in loaded:
    version = loaded["torch"].__version__.split("+")[0]
    if version != "2.3.1":
        failures.append(f"torch 2.3.1 required; found {loaded['torch'].__version__}")
    cuda_version = getattr(loaded["torch"], "version", None)
    cuda_version = getattr(cuda_version, "cuda", None)
    print(f"PyTorch CUDA build: {cuda_version}")
    if cuda_version is None:
        failures.append("CUDA-enabled PyTorch is required; found a CPU-only build")
if "torch_geometric" in loaded:
    version = loaded["torch_geometric"].__version__
    if version != "2.3.1":
        failures.append(f"torch_geometric 2.3.1 required; found {version}")

expected_distributions = {
    "hydra-core": "1.3.2",
    "matplotlib": "3.7.1",
    "numpy": "1.23",
    "openpyxl": "3.0.10",
    "omegaconf": "2.3.0",
    "overrides": "7.3.1",
    "pandas": "1.4",
    "pytorch-lightning": "2.0.4",
    "setuptools": "68.0.0",
    "torchmetrics": "0.11.4",
    "scipy": "1.11.4",
}
for distribution, expected in expected_distributions.items():
    try:
        actual = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        failures.append(f"distribution {distribution} is not installed")
        continue
    print(f"{distribution}: {actual}")
    matches = actual == expected or (
        expected in ("1.23", "1.4") and actual.startswith(expected + ".")
    )
    if not matches:
        failures.append(f"{distribution} {expected} required; found {actual}")

if "pulp" in loaded:
    try:
        solvers = loaded["pulp"].listSolvers(onlyAvailable=True)
        print(f"Available PuLP solvers: {solvers}")
        if not solvers:
            failures.append("PuLP found no available solver")
    except Exception as exc:
        failures.append(f"PuLP solver probe: {type(exc).__name__}: {exc}")

if failures:
    print("MBGen dependency check failed:", file=sys.stderr)
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    sys.exit(1)
print("MBGen dependency check passed")
'''


def ensure_mbgen_runtime(argv: list[str]) -> bool:
    """Create/reuse the official MBGen environment, then re-enter this runner."""
    del argv  # ensure_conda_runtime reads the original command-line flags.
    env_name = os.environ.get("MBGEN_CONDA_ENV", "mbgen")
    return ensure_conda_runtime(
        env_name,
        mbgen_runtime_probe(),
        [
            "create", "-y", "-c", "conda-forge", "-n", env_name,
            "python=3.9", "rdkit=2024.09.4",
        ],
        [
            ["python", "-m", "pip", "install", "torch==2.3.1", "--index-url",
             "https://download.pytorch.org/whl/cu118"],
            ["python", "-m", "pip", "install", "-e", str(MBGEN_ROOT)],
            ["python", "-m", "pip", "install", "openpyxl==3.0.10"],
            ["python", "-m", "pip", "install", "scipy==1.11.4"],
            ["python", "-m", "pip", "install", "pulp[cbc]"],
        ],
        MBGEN_READY_FLAG,
        root=ROOT,
        python_version=(3, 9),
    )


def write_mbgen_manifest(manifest: dict[str, Any]) -> None:
    MBGEN_TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    temporary = MBGEN_MANIFEST.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(MBGEN_MANIFEST)


def mbgen_checkpoint_epoch(checkpoint_path: Path) -> int:
    """Read the saved Lightning epoch without copying checkpoint tensors into RAM."""
    filename_epoch = re.search(r"epoch[=_-](\d+)", checkpoint_path.name)
    if filename_epoch:
        return int(filename_epoch.group(1))
    try:
        import torch

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        epoch = int(checkpoint.get("epoch", -1))
        if epoch >= 0:
            return epoch
    except Exception:
        pass

    # Older Lightning checkpoints may not be mmap-readable. Their sibling
    # epoch=NNN.ckpt files still identify the highest completed epoch.
    sibling_epochs = [
        int(match.group(1))
        for path in checkpoint_path.parent.glob("epoch*.ckpt")
        if (match := re.search(r"epoch[=_-](\d+)", path.name))
    ]
    return max(sibling_epochs, default=-1)


def find_mbgen_last_checkpoints(checkpoints_dir: Path) -> list[Path]:
    """Find Lightning last checkpoints, preferring higher saved epochs over mtime."""
    if not checkpoints_dir.is_dir():
        return []
    candidates = [
        path for path in checkpoints_dir.glob("*/last*.ckpt")
        if path.is_file() and path.stat().st_size > 0
    ]
    return sorted(
        candidates,
        key=lambda path: (
            mbgen_checkpoint_epoch(path), path.stat().st_mtime_ns
        ),
    )


def find_mbgen_completed_checkpoint(checkpoints_dir: Path) -> Path | None:
    """Find a full Lightning checkpoint proving the configured final epoch finished."""
    completed_epoch = MBGEN_TRAIN_EPOCHS - 1
    candidates = [
        path for path in checkpoints_dir.glob("*/epoch*.ckpt")
        if path.is_file()
        and path.stat().st_size > 0
        and mbgen_checkpoint_epoch(path) >= completed_epoch
    ]
    candidates.extend(
        path for path in find_mbgen_last_checkpoints(checkpoints_dir)
        if mbgen_checkpoint_epoch(path) >= completed_epoch
    )
    return max(
        candidates,
        key=lambda path: (
            mbgen_checkpoint_epoch(path), path.stat().st_mtime_ns
        ),
        default=None,
    )


def write_mbgen_stage_marker(
    marker_path: Path,
    checkpoint: Path,
    *,
    seed: int,
    stage: str,
    gpu_ids: list[str] | None,
    per_device_batch_size: int | None,
    recovered_from_existing_checkpoint: bool = False,
) -> None:
    checkpoint_stat = checkpoint.stat()
    temporary_marker = marker_path.with_name(marker_path.name + ".tmp")
    temporary_marker.write_text(
        json.dumps(
            {
                "seed": seed,
                "stage": stage,
                "data_protocol": MBGEN_DATA_PROTOCOL,
                "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                "checkpoint_size": checkpoint_stat.st_size,
                "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
                "gpu_ids": gpu_ids,
                "per_device_batch_size": per_device_batch_size,
                "effective_batch_size": (
                    per_device_batch_size * (len(gpu_ids) if gpu_ids else 1)
                    if per_device_batch_size is not None else None
                ),
                "completed_at": timestamp(),
                "recovered_from_existing_checkpoint": recovered_from_existing_checkpoint,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_marker, marker_path)


def train_mbgen_stage(
    seed: int,
    *,
    stage: str,
    script: str,
    dataset: str,
    run_name: str,
    run_dir: Path,
    extra_overrides: list[str],
    gpu_ids: list[str] | None = None,
    per_device_batch_size: int = 8,
    rerun_previous_epoch: bool = False,
) -> Path:
    step = f"MBGen/seed_{seed}/{stage}"
    marker_path = run_dir / "stage_complete.json"
    if marker_path.is_file():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            completed_checkpoint = rooted_path(marker["checkpoint"])
            stat = completed_checkpoint.stat()
            if (
                marker.get("seed") == seed
                and marker.get("stage") == stage
                and marker.get("data_protocol") == MBGEN_DATA_PROTOCOL
                and marker.get("checkpoint_size") == stat.st_size
                and marker.get("checkpoint_mtime_ns") == stat.st_mtime_ns
                and stat.st_size > 0
            ):
                previous_gpus = marker.get("gpu_ids")
                previous_batch = marker.get("per_device_batch_size")
                gpu_note = (
                    ", ".join(previous_gpus) if previous_gpus
                    else "默认单卡配置"
                )
                batch_note = (
                    f"每卡 batch_size={previous_batch}，"
                    f"全局 batch_size={marker.get('effective_batch_size')}"
                    if previous_batch is not None else "batch 配置未知"
                )
                print(
                    f"复用已完成的 {stage} checkpoint：{completed_checkpoint} "
                    f"（训练配置：{gpu_note}；{batch_note}）",
                    flush=True,
                )
                record_step(step, "completed", checkpoint=str(completed_checkpoint), reused=True)
                return completed_checkpoint
        except (KeyError, OSError, ValueError, TypeError):
            pass

    checkpoints_dir = run_dir / "checkpoints"
    existing_checkpoints = find_mbgen_last_checkpoints(checkpoints_dir)
    completed_checkpoint = find_mbgen_completed_checkpoint(checkpoints_dir)
    if completed_checkpoint is not None:
        checkpoint = completed_checkpoint
        write_mbgen_stage_marker(
            marker_path,
            checkpoint,
            seed=seed,
            stage=stage,
            # This checkpoint predates the current invocation. Do not label
            # it with the newly requested batch size or GPU set.
            gpu_ids=None,
            per_device_batch_size=None,
            recovered_from_existing_checkpoint=True,
        )
        print(
            f"检测到 {stage} 已完成 {MBGEN_TRAIN_EPOCHS} 轮，复用 checkpoint：{checkpoint}",
            flush=True,
        )
        record_step(step, "completed", checkpoint=str(checkpoint), reused=True)
        return checkpoint

    previous_epoch_checkpoint = checkpoints_dir / "previous_epoch.ckpt"
    if rerun_previous_epoch and previous_epoch_checkpoint.is_file():
        resume_checkpoint = previous_epoch_checkpoint
        print(
            f"MBGen {stage} seed {seed}：按 --mbgen-rerun-previous-epoch 从上一完整 epoch checkpoint 恢复："
            f"{resume_checkpoint}",
            flush=True,
        )
    elif existing_checkpoints:
        resume_checkpoint = existing_checkpoints[-1]
        if rerun_previous_epoch:
            print(
                f"MBGen {stage} seed {seed}：还没有滚动上一 epoch 备份，使用最新完整 epoch checkpoint；"
                f"中断的 epoch 会重新运行：{resume_checkpoint}",
                flush=True,
            )
    else:
        resume_checkpoint = None
    if rerun_previous_epoch and resume_checkpoint is None:
        raise FileNotFoundError(
            f"请求重跑 MBGen 上一 epoch，但没有可用 checkpoint：{checkpoints_dir}；拒绝从头训练。"
        )

    actual_run_name = run_name
    if run_dir.exists() and any(run_dir.iterdir()) and resume_checkpoint is None:
        attempt = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        actual_run_name = f"{run_name}_retry_{attempt}"
        print(
            f"发现 {stage} 训练日志但没有可恢复 checkpoint；保留旧日志，使用新训练名 {actual_run_name}。",
            flush=True,
        )

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    overrides = [
        f"dataset={dataset}",
        f"train.seed={seed}",
        f"train.batch_size={per_device_batch_size}",
        f"general.name={actual_run_name}",
    ]
    if stage == "fp2mol":
        overrides.extend(("dataset.dataset=nist20", "general.decoder=null", "general.test_after_train=false"))
    else:
        overrides.extend(extra_overrides)
        overrides.extend((
            "dataset.name=nist20",
            f"dataset.datadir={json.dumps(str(MBGEN_DATA_ROOT / 'nist20'))}",
            f"dataset.split_file={json.dumps(str(MBGEN_DATA_ROOT / 'nist20' / 'split.tsv'))}",
            f"dataset.labels_file={json.dumps(str(MBGEN_DATA_ROOT / 'nist20' / 'labels.tsv'))}",
            f"dataset.spec_folder={json.dumps(str(MBGEN_DATA_ROOT / 'nist20' / 'spec_files'))}",
            f"dataset.subform_folder={json.dumps(str(MBGEN_DATA_ROOT / 'nist20' / 'subformulae' / 'default_subformulae'))}",
            "general.test_after_train=false",
        ))
    overrides.extend((
        "general.encoder=null",
        f"hydra.run.dir={run_dir.as_posix()}",
    ))
    env = os.environ.copy()
    env.pop("MBGEN_SELECTED_RESUME_CHECKPOINT", None)
    if resume_checkpoint is not None:
        env["MBGEN_SELECTED_RESUME_CHECKPOINT"] = str(resume_checkpoint.resolve())
    if gpu_ids:
        # Lightning's DDP launcher sees only these physical devices. Within
        # the child, CUDA renumbers them to 0..N-1, so `devices` is the count.
        overrides.append(f"general.gpus={len(gpu_ids)}")
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        print(
            f"MBGen {stage} seed {seed} 使用 DDP：GPU "
            + ", ".join(gpu_ids)
            + f"（每卡 batch_size={per_device_batch_size}，"
            f"全局 batch_size={per_device_batch_size * len(gpu_ids)}）",
            flush=True,
        )
    else:
        print(
            f"MBGen {stage} seed {seed}：单卡/CPU，"
            f"每卡 batch_size={per_device_batch_size}，"
            f"全局 batch_size={per_device_batch_size}",
            flush=True,
        )
    if resume_checkpoint is not None:
        overrides.append(f"general.resume={resume_checkpoint.as_posix()}")
        print(f"从最近的 epoch checkpoint 恢复 {stage}：{resume_checkpoint}", flush=True)
    env["PYTHONHASHSEED"] = str(seed)
    env["MBGEN_DATA_DIR"] = str(MBGEN_DATA_ROOT)
    command = [sys.executable, str(MBGEN_ROOT / "src" / script), *overrides]
    record_step(
        step,
        "running",
        seed=seed,
        stage=stage,
        resume_from=str(resume_checkpoint) if resume_checkpoint else None,
        rerun_previous_epoch=rerun_previous_epoch,
        gpu_ids=gpu_ids,
        per_device_batch_size=per_device_batch_size,
        effective_batch_size=per_device_batch_size * (len(gpu_ids) if gpu_ids else 1),
    )
    try:
        run_command(command, cwd=MBGEN_ROOT, env=env)
    except KeyboardInterrupt:
        record_step(step, "interrupted", seed=seed, stage=stage)
        raise
    except Exception as exc:
        record_step(
            step, "failed", seed=seed, stage=stage,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    completed_checkpoints = find_mbgen_last_checkpoints(checkpoints_dir)
    checkpoint = completed_checkpoints[-1] if completed_checkpoints else None
    if checkpoint is None:
        error = FileNotFoundError(
            f"{stage} 训练结束但没有生成 last.ckpt：{checkpoints_dir}"
        )
        record_step(
            step, "failed", seed=seed, stage=stage,
            error=f"{type(error).__name__}: {error}",
        )
        raise error
    write_mbgen_stage_marker(
        marker_path,
        checkpoint,
        seed=seed,
        stage=stage,
        gpu_ids=gpu_ids,
        per_device_batch_size=per_device_batch_size,
    )
    record_step(step, "completed", checkpoint=str(checkpoint), reused=False)
    return checkpoint


def train_mbgen(
    seeds: list[int],
    gpu_ids: list[str] | None = None,
    *,
    per_device_batch_size: int = 8,
    rerun_previous_epoch: bool = False,
) -> None:
    if per_device_batch_size < 1:
        raise ValueError("MBGen 每张 GPU 的 batch size 必须大于零")
    manifest: dict[str, Any] = {
        "method": "MBGen",
        "data_protocol": MBGEN_DATA_PROTOCOL,
        "training_dataset": "NIST20 train split; NIST20 validation split for validation",
        "decoder_pretraining_dataset": "unique molecules from NIST20 train split only",
        "requested_gpu_ids": gpu_ids,
        "per_device_batch_size": per_device_batch_size,
        "effective_batch_size": per_device_batch_size * (len(gpu_ids) if gpu_ids else 1),
        "seeds": {},
    }
    if MBGEN_MANIFEST.is_file():
        try:
            previous = json.loads(MBGEN_MANIFEST.read_text(encoding="utf-8"))
            if (
                previous.get("method") == "MBGen"
                and previous.get("data_protocol") == MBGEN_DATA_PROTOCOL
            ):
                manifest.update(previous)
        except (OSError, ValueError):
            pass
    manifest.update(
        requested_gpu_ids=gpu_ids,
        per_device_batch_size=per_device_batch_size,
        effective_batch_size=per_device_batch_size * (len(gpu_ids) if gpu_ids else 1),
    )

    for seed in seeds:
        seed_step = f"MBGen/seed_{seed}/training"
        record_step(seed_step, "running", seed=seed)
        try:
            seed_root = MBGEN_TRAINING_DIR / f"seed_{seed}"
            decoder_checkpoint = train_mbgen_stage(
                seed,
                stage="fp2mol",
                script="fp2mol_main.py",
                dataset="fp2mol",
                run_name=f"mbgen_nist20_fp2mol_seed_{seed}",
                run_dir=seed_root / "fp2mol_nist20",
                extra_overrides=[],
                gpu_ids=gpu_ids,
                per_device_batch_size=per_device_batch_size,
                rerun_previous_epoch=rerun_previous_epoch,
            )
            model_checkpoint = train_mbgen_stage(
                seed,
                stage="msg",
                script="spec2mol_main.py",
                dataset="msg",
                run_name=f"mbgen_nist20_spec2mol_seed_{seed}",
                run_dir=seed_root / "spec2mol_nist20",
                extra_overrides=[f"general.decoder={decoder_checkpoint.as_posix()}"],
                gpu_ids=gpu_ids,
                per_device_batch_size=per_device_batch_size,
                rerun_previous_epoch=rerun_previous_epoch,
            )
        except KeyboardInterrupt:
            record_step(seed_step, "interrupted", seed=seed)
            raise
        except Exception as exc:
            record_step(
                seed_step, "failed", seed=seed,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        fp2mol_marker = json.loads(
            (seed_root / "fp2mol_nist20" / "stage_complete.json").read_text(encoding="utf-8")
        )
        msg_marker = json.loads(
            (seed_root / "spec2mol_nist20" / "stage_complete.json").read_text(encoding="utf-8")
        )
        manifest["seeds"][str(seed)] = {
            "decoder_checkpoint": decoder_checkpoint.relative_to(ROOT).as_posix(),
            "model_checkpoint": model_checkpoint.relative_to(ROOT).as_posix(),
            "fp2mol_gpu_ids": fp2mol_marker.get("gpu_ids"),
            "msg_gpu_ids": msg_marker.get("gpu_ids"),
            "fp2mol_per_device_batch_size": fp2mol_marker.get("per_device_batch_size"),
            "msg_per_device_batch_size": msg_marker.get("per_device_batch_size"),
            "fp2mol_effective_batch_size": fp2mol_marker.get("effective_batch_size", 1),
            "msg_effective_batch_size": msg_marker.get("effective_batch_size", 1),
        }
        write_mbgen_manifest(manifest)
        print(f"MBGen seed {seed} 训练完成：{model_checkpoint}", flush=True)
        record_step(
            seed_step,
            "completed",
            seed=seed,
            decoder_checkpoint=str(decoder_checkpoint),
            model_checkpoint=str(model_checkpoint),
        )


def read_mbgen_seeds(seeds: list[int] | None) -> dict[str, dict[str, str]]:
    if not MBGEN_MANIFEST.is_file():
        raise FileNotFoundError(
            f"找不到 MBGen checkpoint 清单：{MBGEN_MANIFEST}；先运行 --model MBGen --train。"
        )
    manifest = json.loads(MBGEN_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("data_protocol") != MBGEN_DATA_PROTOCOL:
        raise RuntimeError(
            "MBGen checkpoint 清单不是由 NIST20 train/validation 数据训练生成的；"
            "请运行 --model MBGen --train 重新训练后再推理。"
        )
    available = manifest.get("seeds", {})
    selected_keys = [str(seed) for seed in seeds] if seeds else sorted(available, key=int)
    missing = [seed for seed in selected_keys if seed not in available]
    if missing:
        raise FileNotFoundError(
            "MBGen 清单缺少 seed " + ", ".join(missing) + "；先运行 --model MBGen --train。"
        )
    return {seed: available[seed] for seed in selected_keys}


def infer_mbgen(
    seeds: list[int] | None, *, input_path: Path, top_k: int, sampling_seed: int,
    gpu_ids: list[str] | None = None,
) -> list[tuple[str, Path]]:
    records = read_mbgen_seeds(seeds)
    if not input_path.is_file():
        raise FileNotFoundError(f"找不到 NIST20 模型输入：{input_path}；先运行 --prepare-data。")
    MBGEN_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    predictions = []
    adapter = REPRO_DIR / "mbgen.py"
    for seed, record in records.items():
        step = f"MBGen/seed_{seed}/inference"
        checkpoint = rooted_path(record["model_checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MBGen seed {seed} checkpoint 不存在：{checkpoint}")
        output = MBGEN_PREDICTIONS_DIR / f"seed_{seed}.jsonl"
        if complete_prediction(input_path, output, top_k):
            print(f"复用已完成的 MBGen seed {seed} 预测：{output}", flush=True)
            record_step(step, "completed", prediction=str(output), reused=True)
            predictions.append((f"MBGen_seed_{seed}", output.resolve()))
            continue
        command = [
            sys.executable, str(adapter),
            "--input", str(input_path.resolve()),
            "--output", str(output.resolve()),
            "--checkpoint", str(checkpoint),
            "--top-k", str(top_k),
            "--seed", str(sampling_seed),
            "--skip-evaluation",
        ]
        def run_and_validate():
            env = os.environ.copy()
            run_command(command, env=env)
            return validate_predictions(input_path, output, top_k=top_k)

        run_recorded_step(
            step,
            run_and_validate,
            checkpoint=str(checkpoint),
            prediction=str(output),
            gpu_ids=gpu_ids,
            distributed_world_size=len(gpu_ids) if gpu_ids else 1,
        )
        predictions.append((f"MBGen_seed_{seed}", output.resolve()))
    return predictions


def infer_standard_model(
    name: str,
    model: dict[str, Any],
    checkpoint_paths: dict[str, str],
    *,
    input_path: Path,
    top_k: int,
    force: bool = False,
) -> Path:
    output = migrate_legacy_standard_prediction(name, input_path, top_k)
    step = f"{name}/inference"
    if not force and complete_prediction(input_path, output, top_k):
        print(f"复用已完成的 {name} 预测：{output}", flush=True)
        record_step(step, "completed", prediction=str(output), reused=True)
        return output

    repo = rooted_path(model["repo_path"])
    adapter = rooted_path(model["adapter_entrypoint"])
    checkpoint_dir = rooted_path(model.get("checkpoint_dir", str(repo / "checkpoints")))
    command = [
        sys.executable, str(adapter),
        "--input", str(input_path),
        "--output", str(output),
        "--checkpoint-dir", str(checkpoint_dir),
        "--top-k", str(top_k),
        "--skip-evaluation",
    ]
    if name in checkpoint_paths:
        command.extend(("--checkpoint", str(rooted_path(checkpoint_paths[name]))))
    adapter_args = model.get("adapter_args", [])
    path_options = {"--checkpoint", "--scaffolds", "--native-text", "--sample-ids", "--timing-json"}
    for index, item in enumerate(adapter_args):
        if index > 0 and adapter_args[index - 1] in path_options:
            command.append(str(rooted_path(item)))
        else:
            command.append(item)
    def run_and_validate():
        run_command(command, cwd=repo)
        validated = validate_predictions(input_path, output, top_k=top_k)
        print(f"{name} 输出已对齐：{validated:,} 条谱图", flush=True)
        return validated

    run_recorded_step(step, run_and_validate, prediction=str(output))
    return output


def infer_released_models(
    names: list[str], by_name: dict[str, Any], checkpoint_paths: dict[str, str], *,
    input_path: Path, top_k: int,
) -> list[str]:
    released_names = [name for name in ("DiffMS", "FRIGID") if name in names]
    if not released_names:
        return []
    count = validate_model_input(input_path, INPUT_CONTRACT)
    print(f"统一模型输入检查通过：{count:,} 条谱图", flush=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for name in released_names:
        infer_standard_model(
            name, by_name[name], checkpoint_paths,
            input_path=input_path, top_k=top_k,
        )
    return [
        name for name in released_names
        if complete_prediction(
            input_path, standard_prediction_path(name), top_k
        )
    ]


def train_msanchor(seed: int, *, gpu_ids: list[str], force: bool = False) -> Path:
    """Train the two MSAnchor stages on the existing NIST20 train split."""
    if seed != 42:
        raise ValueError("当前 MSAnchor NIST20 复现只支持 seed 42")
    adapter = REPRO_DIR / "msanchor.py"
    run_dir = RESULTS_DIR / "MSAnchor"
    stage1 = run_dir / "stage1_seed_42.pt"
    stage2 = run_dir / "stage2_seed_42_best.pt"
    command = [
        sys.executable, str(adapter), "--train", "--seed", "42",
        "--split-dir", str(SPLIT_DIR.resolve()),
        "--sdf", str((ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF").resolve()),
        "--run-dir", str(run_dir.resolve()),
    ]
    if force:
        command.append("--force-retrain")
    env = os.environ.copy()
    if gpu_ids:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    step = "MSAnchor/seed_42/training"
    record_step(step, "running", seed=42, gpu_ids=gpu_ids, paper_stage1_steps=[100000, 20000], paper_stage2_epochs=100, paper_stage2_batch_size=40)
    try:
        run_command(command, env=env, announce=False)
        for checkpoint in (stage1, stage2):
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise FileNotFoundError(f"MSAnchor 训练未生成完整 checkpoint：{checkpoint}")
        record_step(step, "completed", seed=42, gpu_ids=gpu_ids, stage1_checkpoint=str(stage1), stage2_checkpoint=str(stage2))
    except KeyboardInterrupt:
        record_step(step, "interrupted", seed=42)
        raise
    except Exception as exc:
        record_step(step, "failed", seed=42, error=f"{type(exc).__name__}: {exc}")
        raise
    return stage2


def train_mist_decoder(
    name: str, *, gpu_ids: list[str], seed: int = 42, force: bool = False,
) -> Path:
    """Train one MIST fingerprint decoder using only NIST20 train molecules."""
    if name not in MIST_DECODER_NAMES:
        raise ValueError(f"不是 MIST decoder baseline：{name}")
    if seed != 42:
        raise ValueError(f"{name} 当前固定使用 seed 42")
    model = {row["name"]: row for row in MODEL_REGISTRY}[name]
    adapter = rooted_path(model["adapter_entrypoint"])
    run_dir = RESULTS_DIR
    checkpoint = run_dir / model_slug(name) / "seed_42" / "best.pt"
    command = [
        sys.executable, str(adapter), *model.get("adapter_args", []),
        "--train", "--seed", str(seed),
        "--split-dir", str(SPLIT_DIR.resolve()),
        "--sdf", str((ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF").resolve()),
        "--run-dir", str(run_dir.resolve()),
    ]
    if force:
        command.append("--force-retrain")
    env = os.environ.copy()
    if gpu_ids:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    step = f"{name}/seed_{seed}/training"
    run_recorded_step(
        step,
        lambda: run_command(command, env=env, announce=False),
        seed=seed,
        dataset="NIST20 train split only; validation split for checkpoint selection",
        gpu_ids=gpu_ids,
    )
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(f"{name} 训练未生成 checkpoint：{checkpoint}")
    return checkpoint


def infer_msanchor(
    *, input_path: Path, top_k: int, gpu_ids: list[str], force: bool = False
) -> Path:
    adapter = REPRO_DIR / "msanchor.py"
    output = standard_prediction_path("MSAnchor")
    run_dir = RESULTS_DIR / "MSAnchor"
    stage1_checkpoint = run_dir / "stage1_seed_42.pt"
    stage2_checkpoint = run_dir / "stage2_seed_42_best.pt"
    for checkpoint in (stage1_checkpoint, stage2_checkpoint):
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"MSAnchor seed 42 checkpoint 缺失：{checkpoint}；先运行 --train。")
    expected_meta = {
        "adapter_version": MSANCHOR_ADAPTER_VERSION,
        "seed": 42,
        "top_k": top_k,
        "input": {
            "path": str(input_path.resolve()),
            "size": input_path.stat().st_size,
            "mtime_ns": input_path.stat().st_mtime_ns,
        },
        "stage1_checkpoint": {
            "path": str(stage1_checkpoint.resolve()),
            "size": stage1_checkpoint.stat().st_size,
            "mtime_ns": stage1_checkpoint.stat().st_mtime_ns,
        },
        "stage2_checkpoint": {
            "path": str(stage2_checkpoint.resolve()),
            "size": stage2_checkpoint.stat().st_size,
            "mtime_ns": stage2_checkpoint.stat().st_mtime_ns,
        },
    }
    metadata_path = output.with_suffix(".meta.json")
    try:
        metadata_matches = json.loads(metadata_path.read_text(encoding="utf-8")) == expected_meta
    except (OSError, ValueError):
        metadata_matches = False
    if not force and complete_prediction(input_path, output, top_k) and metadata_matches:
        print(f"复用已完成的 MSAnchor seed 42 预测：{output}", flush=True)
        record_step("MSAnchor/seed_42/inference", "completed", prediction=str(output), reused=True)
        return output
    command = [
        sys.executable, str(adapter), "--infer", "--seed", "42",
        "--input", str(input_path.resolve()), "--output", str(output.resolve()),
        "--top-k", str(top_k),
        "--run-dir", str(run_dir.resolve()),
    ]
    env = os.environ.copy()
    if gpu_ids:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    step = "MSAnchor/seed_42/inference"

    def run_and_validate():
        run_command(command, env=env, announce=False)
        count = validate_predictions(input_path, output, top_k=top_k)
        temporary = metadata_path.with_name(metadata_path.name + ".tmp")
        temporary.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(metadata_path)
        return count

    run_recorded_step(step, run_and_validate, seed=42, gpu_ids=gpu_ids, prediction=str(output))
    return output


def evaluate_prediction_files(
    predictions: list[tuple[str, Path]], *,
    common_python: Path, ground_truth: Path, time_limit: int,
) -> None:
    """Write one shared metrics/summary set for all supplied model predictions."""
    if not predictions:
        return
    command = [
        str(common_python), str(EVALUATION_SCRIPT),
        "--ground-truth", str(ground_truth.resolve()),
        "--output-dir", str(RESULTS_DIR),
        "--mces-time-limit", str(time_limit),
    ]
    for name, prediction in predictions:
        command.extend(("--predictions", f"{name}={prediction.resolve()}"))
    def run_evaluation_and_aggregate() -> None:
        run_command(command, announce=False)
        metrics_path = RESULTS_DIR / "metrics.json"
        if metrics_path.is_file():
            aggregate_seed_metrics(metrics_path, MADGEN_PREDICTIONS_DIR, "MADGEN_seed_")
            aggregate_seed_metrics(metrics_path, MBGEN_PREDICTIONS_DIR, "MBGen_seed_")

    run_recorded_step(
        "evaluation/summary",
        run_evaluation_and_aggregate,
        models=[name for name, _ in predictions],
        metrics=str(RESULTS_DIR / "metrics.json"),
        summary_csv=str(RESULTS_DIR / "summary.csv"),
        summary_md=str(RESULTS_DIR / "summary.md"),
    )


def selected_prediction_files(
    names: list[str], seeds: list[int] | None, *, input_path: Path, top_k: int,
) -> list[tuple[str, Path]]:
    """Collect validated predictions using one label/path contract for every model."""
    predictions: list[tuple[str, Path]] = []
    for name in names:
        if name in {"DiffMS", "FRIGID", "MSAnchor", *MIST_DECODER_NAMES}:
            path = migrate_legacy_standard_prediction(name, input_path, top_k)
            if not path.is_file():
                raise FileNotFoundError(f"缺少 {name} 预测文件：{path}")
            validate_predictions(input_path, path, top_k=top_k)
            predictions.append((name, path.resolve()))
            continue

        if name == "MADGEN":
            selected_seeds = seeds or list(DEFAULT_SEEDS)
            seed_paths = [
                (f"MADGEN_seed_{seed}", MADGEN_PREDICTIONS_DIR / f"seed_{seed}.jsonl")
                for seed in selected_seeds
            ]
        elif name == "MBGen":
            if seeds:
                records = {str(seed): None for seed in seeds}
            else:
                records = read_mbgen_seeds(None)
            seed_paths = [
                (f"MBGen_seed_{seed}", MBGEN_PREDICTIONS_DIR / f"seed_{seed}.jsonl")
                for seed in records
            ]
        else:
            continue

        for label, path in seed_paths:
            if not path.is_file():
                raise FileNotFoundError(
                    f"缺少 {name} seed {label.rsplit('_', 1)[1]} 预测：{path}；"
                    f"先运行 --model {name} --run-inference。"
                )
            validate_predictions(input_path, path, top_k=top_k)
            predictions.append((label, path.resolve()))
    return predictions


def infer_madgen(
    seeds: list[int] | None, *, input_path: Path, top_k: int,
    retrieval_top_k: int,
    checkpoint: Path | None, gpu_ids: list[str], force: bool = False,
) -> list[tuple[str, Path]]:
    selected_seeds = seeds or list(DEFAULT_SEEDS)
    MADGEN_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    predictions = []
    adapter = REPRO_DIR / "madgen.py"
    checkpoint_dir = ROOT / "baselines" / "MADGEN" / "checkpoints"
    pending_seeds = []
    checkpoints_by_seed: dict[int, Path] = {}
    for seed in selected_seeds:
        output = MADGEN_PREDICTIONS_DIR / f"seed_{seed}.jsonl"
        step = f"MADGEN/seed_{seed}/inference"
        checkpoint_path = checkpoint or madgen_generator_checkpoint(seed)
        if checkpoint_path is None:
            checkpoint_path = checkpoint_dir / "msgym.ckpt"
        checkpoints_by_seed[seed] = checkpoint_path.resolve()
        checkpoint_stat = checkpoint_path.stat() if checkpoint_path.is_file() else None
        expected_meta = {
            "adapter_version": MADGEN_ADAPTER_VERSION,
            "seed": seed,
            "top_k": top_k,
            "retrieval_top_k": retrieval_top_k,
            "input_size": input_path.stat().st_size,
            "input_mtime_ns": input_path.stat().st_mtime_ns,
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_size": checkpoint_stat.st_size if checkpoint_stat else None,
            "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns if checkpoint_stat else None,
            "retriever_weights": madgen_retriever_signature(seed),
        }
        metadata_path = output.with_suffix(".meta.json")
        try:
            metadata_matches = json.loads(metadata_path.read_text(encoding="utf-8")) == expected_meta
        except (OSError, ValueError):
            metadata_matches = False
        if not force and complete_prediction(input_path, output, top_k) and metadata_matches:
            print(f"复用已完成的 MADGEN seed {seed} 预测：{output}", flush=True)
            record_step(step, "completed", prediction=str(output), reused=True)
            predictions.append((f"MADGEN_seed_{seed}", output.resolve()))
        else:
            pending_seeds.append(seed)

    if not pending_seeds:
        return predictions

    # Prepare the runtime and shared cache once. Seeds then run serially; each
    # adapter process can use the whole visible GPU set for DDP.
    has_nist20_generator = all(
        checkpoints_by_seed[seed].is_relative_to(MADGEN_GENERATOR_DIR.resolve())
        for seed in pending_seeds
    )
    prepare_command = [
        sys.executable, str(adapter),
        "--checkpoint-dir", str(checkpoint_dir.resolve()),
        "--prepare-only",
    ]
    if has_nist20_generator:
        prepare_command.append("--train-generator")
    run_command(prepare_command, cwd=ROOT / "baselines" / "MADGEN")

    if gpu_ids:
        print(
            f"MADGEN 的 seed 将依次运行，每个 seed 使用全部 {len(gpu_ids)} 张可见 GPU："
            + ", ".join(gpu_ids),
            flush=True,
        )
    else:
        print("未检测到可见 GPU；MADGEN 需要 CUDA，运行时将明确报错。", flush=True)

    for seed in pending_seeds:
        output = MADGEN_PREDICTIONS_DIR / f"seed_{seed}.jsonl"
        command = madgen_seed_command(
            adapter, checkpoint_dir, input_path, output, top_k,
            retrieval_top_k, seed, checkpoints_by_seed[seed],
        )
        step = f"MADGEN/seed_{seed}/inference"
        worker_env = os.environ.copy()
        if gpu_ids:
            worker_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)

        def run_seed():
            run_command(command, cwd=ROOT / "baselines" / "MADGEN", env=worker_env)
            validated = validate_predictions(input_path, output, top_k=top_k)
            current_stat = checkpoints_by_seed[seed].stat()
            metadata_path = output.with_suffix(".meta.json")
            temporary_metadata = metadata_path.with_suffix(".tmp")
            temporary_metadata.write_text(
                json.dumps({
                    "adapter_version": MADGEN_ADAPTER_VERSION,
                    "seed": seed,
                    "top_k": top_k,
                    "retrieval_top_k": retrieval_top_k,
                    "input_size": input_path.stat().st_size,
                    "input_mtime_ns": input_path.stat().st_mtime_ns,
                    "checkpoint": str(checkpoints_by_seed[seed].resolve()),
                    "checkpoint_size": current_stat.st_size,
                    "checkpoint_mtime_ns": current_stat.st_mtime_ns,
                    "retriever_weights": madgen_retriever_signature(seed),
                }, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary_metadata.replace(metadata_path)
            return validated

        run_recorded_step(
            step, run_seed, seed=seed, gpu_ids=gpu_ids,
            distributed_world_size=len(gpu_ids), prediction=str(output),
        )
        predictions.append((f"MADGEN_seed_{seed}", output.resolve()))
    return predictions


def madgen_generator_checkpoint(seed: int) -> Path | None:
    pointer = MADGEN_GENERATOR_DIR / f"seed_{seed}_v2" / "best_checkpoint.txt"
    try:
        checkpoint = Path(pointer.read_text(encoding="utf-8").strip()).resolve()
    except OSError:
        return None
    return checkpoint if checkpoint.is_file() else None


def madgen_retriever_signature(seed: int) -> dict[str, Any]:
    checkpoint_dir = MADGEN_RETRIEVER_DIR / f"seed_{seed}" / "checkpoints"
    signature = {}
    for name, path in (
        ("molecule", checkpoint_dir / "mol_enc.pt"),
        ("spectrum", checkpoint_dir / "spec_enc.pt"),
    ):
        try:
            stat = path.stat()
            signature[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        except OSError:
            signature[name] = None
    return signature


def train_madgen_generators(
    seeds: list[int] | None, *, gpu_ids: list[str], force: bool = False,
) -> None:
    selected_seeds = seeds or list(DEFAULT_SEEDS)
    try:
        per_device_batch_size = int(os.environ.get("MADGEN_BATCH_SIZE_PER_GPU", "128"))
    except ValueError as exc:
        raise ValueError("MADGEN_BATCH_SIZE_PER_GPU 必须是正整数") from exc
    if per_device_batch_size < 1:
        raise ValueError("MADGEN_BATCH_SIZE_PER_GPU 必须是正整数")
    max_epochs = MADGEN_GENERATOR_EPOCHS
    adapter = REPRO_DIR / "madgen.py"
    checkpoint_dir = ROOT / "baselines" / "MADGEN" / "checkpoints"
    prepare_command = [
        sys.executable, str(adapter), "--checkpoint-dir", str(checkpoint_dir.resolve()),
        "--prepare-only", "--train-generator",
    ]
    prepare_env = os.environ.copy()
    if gpu_ids:
        prepare_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    print("MADGEN：准备共享训练数据（详细信息写入日志）。", flush=True)
    run_command(
        prepare_command, cwd=ROOT / "baselines" / "MADGEN", env=prepare_env,
        announce=False,
    )

    for seed in selected_seeds:
        step = f"MADGEN/seed_{seed}/generator_training"
        command = [
            sys.executable, str(adapter), "--checkpoint-dir", str(checkpoint_dir.resolve()),
            "--seed", str(seed), "--train-generator", "--train-only",
        ]
        if force:
            command.extend((
                "--force-retrain-generator",
                "--force-retrain-retriever",
            ))
        worker_env = os.environ.copy()
        if gpu_ids:
            worker_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        print(
            f"MADGEN：开始 seed {seed} 生成器训练，GPU={','.join(gpu_ids) or 'CPU'}，"
            f"每卡 batch={per_device_batch_size}，"
            f"全局 batch={per_device_batch_size * max(1, len(gpu_ids))}。",
            flush=True,
        )

        def train_seed():
            run_command(
                command, cwd=ROOT / "baselines" / "MADGEN", env=worker_env,
                announce=False,
            )
            checkpoint = madgen_generator_checkpoint(seed)
            if checkpoint is None:
                raise FileNotFoundError(f"MADGEN seed {seed} 训练后没有生成器 checkpoint。")
            return checkpoint

        run_recorded_step(
            step, train_seed, seed=seed, gpu_ids=gpu_ids,
            per_device_batch_size=per_device_batch_size,
            effective_batch_size=per_device_batch_size * max(1, len(gpu_ids)),
            precision=os.environ.get("MADGEN_PRECISION", "auto"),
            max_epochs=max_epochs,
        )


def madgen_seed_command(
    adapter: Path, checkpoint_dir: Path, input_path: Path, output: Path,
    top_k: int, retrieval_top_k: int, seed: int, checkpoint: Path | None,
) -> list[str]:
    command = [
        sys.executable, str(adapter),
        "--input", str(input_path.resolve()),
        "--output", str(output.resolve()),
        "--checkpoint-dir", str(checkpoint_dir.resolve()),
        "--top-k", str(top_k),
        "--retrieval-top-k", str(retrieval_top_k),
        "--seed", str(seed),
        "--skip-evaluation",
    ]
    if checkpoint is not None:
        command.extend(("--checkpoint", str(checkpoint)))
    return command


def detect_configured_gpus() -> list[str]:
    """Resolve the one global GPU selection from CUDA_VISIBLE_DEVICES or the host."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        visible_value = visible.strip()
        if visible_value.lower() in {"", "-1", "nodevfiles"}:
            return []
        if visible_value.lower() not in {"all", "no"}:
            return [item.strip() for item in visible_value.split(",") if item.strip()]
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            ids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if ids:
                return ids
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if probe.returncode == 0:
        try:
            count = int(probe.stdout.strip().splitlines()[-1])
            return [str(index) for index in range(count)]
        except (IndexError, ValueError):
            pass
    return []


def has_evaluation_dependencies(python: Path) -> bool:
    probe = (
        "import pulp; from rdkit import Chem; from myopic_mces import MCES; "
        "assert pulp.listSolvers(onlyAvailable=True)"
    )
    try:
        result = subprocess.run(
            [str(python), "-c", probe], cwd=ROOT,
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def aggregate_seed_metrics(
    metrics_path: Path, output_dir: Path, model_prefix: str
) -> None:
    rows = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = [
        row for row in rows
        if isinstance(row.get("model"), str)
        and row["model"].startswith(model_prefix)
    ]
    if not rows:
        return
    metric_names = [
        key for key, value in rows[0].items()
        if key not in {"model", "status_counts", "samples"}
        and isinstance(value, (int, float))
    ]
    aggregate = []
    for metric in metric_names:
        values = [
            float(row[metric]) for row in rows
            if isinstance(row.get(metric), (int, float))
        ]
        if values:
            aggregate.append({
                "metric": metric,
                "mean": statistics.fmean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "seed_count": len(values),
            })
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "seed_aggregate.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "seed_aggregate.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as target:
        writer = csv.DictWriter(
            target, fieldnames=("metric", "mean", "sample_std", "seed_count")
        )
        writer.writeheader()
        writer.writerows(aggregate)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="单入口管理 NIST20 各方法的数据准备、训练、推理和评测。"
    )
    parser.add_argument("--model", action="append", help="模型名，可重复指定")
    parser.add_argument("--all", action="store_true", help="按顺序准备数据、训练所需模型、推理并评测；默认跳过当前不可用方法")
    parser.add_argument("--prepare-data", action="store_true", help="从 NIST20 原始文件生成 split、统一输入和真值")
    parser.add_argument("--train", action="store_true",
                        help="训练 MBGen/MADGEN、MSAnchor，或三个 MIST decoder（仅 NIST20 train）")
    parser.add_argument("--force-retrain", action="store_true",
                        help="从头重训所选 MADGEN/MSAnchor/MIST decoder；默认续训或复用 checkpoint")
    parser.add_argument(
        "--mbgen-rerun-previous-epoch",
        action="store_true",
        help="MBGen 回退一个已完成 epoch 的 checkpoint 并重跑；若无滚动备份则从最新 checkpoint 重跑中断 epoch",
    )
    parser.add_argument(
        "--mbgen-batch-size-per-gpu",
        type=int,
        default=8,
        help="MBGen 训练的每卡 batch size（默认 8；原配置为 1）",
    )
    parser.add_argument("--run-inference", action="store_true", help="运行所选方法的推理")
    parser.add_argument("--evaluate", action="store_true", help="评测预测并生成汇总")
    parser.add_argument("--skip-unavailable", action="store_true", help="跳过缺源码、适配器或必需输入的方法")
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint,
                        help="指定端到端权重，例如 DiffMS=baselines/DiffMS/checkpoints/model.ckpt")
    parser.add_argument("--common-python", type=Path, default=Path(sys.executable),
                        help="数据转换和统一评测使用的 Python，需有 RDKit、pulp 和 myopic-mces")
    parser.add_argument("--input", type=Path, default=PREPARED_DIR / "model_input.jsonl")
    parser.add_argument("--ground-truth", type=Path, default=PREPARED_DIR / "ground_truth.jsonl")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--retrieval-top-k", type=int, default=100,
                        help="MADGEN scaffold 检索频次聚合的候选数")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="MBGen/MADGEN seed 默认 42 43 44；MSAnchor/MIST decoder 固定 seed 42")
    parser.add_argument("--sampling-seed", type=int, default=42,
                        help="MBGen 推理采样 seed，固定为 42 便于比较训练 seed")
    parser.add_argument("--mces-time-limit", type=int, default=600)
    parser.add_argument(MBGEN_READY_FLAG, action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.top_k < 1 or args.retrieval_top_k < 1 or args.mces_time_limit < 1:
        raise ValueError("--top-k、--retrieval-top-k 和 --mces-time-limit 必须大于零")
    gpu_ids = detect_configured_gpus()
    if gpu_ids:
        # Pin every child process to the same detected device set so model
        # adapters can allocate the full set consistently.
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    common_python = args.common_python.resolve()
    manifest, by_name = load_registry()
    checkpoint_paths = dict(args.checkpoint or [])
    unknown_checkpoints = sorted(set(checkpoint_paths).difference(by_name))
    if unknown_checkpoints:
        raise ValueError("--checkpoint 指定了未知模型：" + ", ".join(unknown_checkpoints))
    selected_names = args.model or [row["name"] for row in manifest["models"]]
    unknown = sorted(set(selected_names).difference(by_name))
    if unknown:
        raise ValueError("模型清单中没有：" + ", ".join(unknown))
    mist_decoder_only = bool(selected_names) and set(selected_names).issubset(MIST_DECODER_NAMES)
    if mist_decoder_only and os.environ.get("MS2MOL_FULL_LOG") != "1":
        os.environ["MS2MOL_PROGRESS_ONLY"] = "1"
        enable_progress_only_output()
    if gpu_ids:
        print("本次统一使用 GPU：" + ", ".join(gpu_ids), flush=True)
    else:
        print("本次未检测到可见 GPU。", flush=True)
    if "MSAnchor" in selected_names and args.seeds and args.seeds != [42]:
        raise ValueError("MSAnchor 当前只运行 seed 42；请使用 --seeds 42")
    if set(selected_names).intersection(MIST_DECODER_NAMES) and args.seeds and args.seeds != [42]:
        raise ValueError("三个 MIST decoder 当前固定使用 seed 42；请使用 --seeds 42")
    trainable_names = {"MBGen", "MADGEN", "MSAnchor", *MIST_DECODER_NAMES}
    if args.train and not (trainable_names & set(selected_names)):
        raise ValueError("--train 支持 MBGen、MADGEN、MSAnchor 和三个 MIST decoder，请指定对应 --model")
    if args.all and (trainable_names & set(selected_names)):
        args.train = True
    if args.force_retrain and not args.train:
        raise ValueError("--force-retrain 必须与 --train 一起使用")
    if args.force_retrain and not ({"MADGEN", "MSAnchor", *MIST_DECODER_NAMES} & set(selected_names)):
        raise ValueError("--force-retrain 目前支持 MADGEN、MSAnchor 或 MIST decoder")
    if args.mbgen_rerun_previous_epoch and (
        "MBGen" not in selected_names or not args.train
    ):
        raise ValueError("--mbgen-rerun-previous-epoch 需要同时指定 --model MBGen 和 --train")
    if args.mbgen_batch_size_per_gpu < 1:
        raise ValueError("--mbgen-batch-size-per-gpu 必须大于零")
    if args.mbgen_batch_size_per_gpu != 8 and (
        "MBGen" not in selected_names or not args.train
    ):
        raise ValueError("--mbgen-batch-size-per-gpu 需要同时指定 --model MBGen 和 --train")

    stages = {
        "prepare": args.prepare_data or args.all,
        "train": args.train,
        "inference": args.run_inference or args.all,
        "evaluate": args.evaluate or args.all,
    }
    if not any(stages.values()):
        parser.error("请指定 --all，或选择 --prepare-data/--train/--run-inference/--evaluate")
    if (stages["prepare"] or stages["evaluate"]) and not common_python.is_file():
        raise FileNotFoundError(f"数据准备/评测 Python 不存在：{common_python}")

    unavailable: list[tuple[str, str]] = []
    if stages["inference"]:
        for name in selected_names:
            model = by_name[name]
            repo_value = model.get("repo_path")
            adapter = model.get("adapter_entrypoint")
            if not repo_value or not rooted_path(repo_value).is_dir():
                unavailable.append((name, f"找不到原始代码目录：{repo_value}"))
                continue
            if not adapter or not rooted_path(adapter).is_file():
                unavailable.append((name, model.get("note", "尚未配置统一推理适配器")))
                continue
    skip_unavailable = args.skip_unavailable or (args.all and args.model is None)
    if unavailable and not skip_unavailable:
        details = "\n".join(f"  - {name}：{reason}" for name, reason in unavailable)
        raise RuntimeError("推理前检查未通过；使用 --skip-unavailable 跳过这些方法：\n" + details)
    unavailable_names = {name for name, _ in unavailable}
    selected = [name for name in selected_names if name not in unavailable_names]
    for name, reason in unavailable:
        print(f"跳过 {name}：{reason}", flush=True)

    global ACTIVE_RUN_STATE
    try:
        previous_state = json.loads(RUN_STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(previous_state, dict):
            previous_state = {}
    except (OSError, ValueError):
        previous_state = {}
    ACTIVE_RUN_STATE = previous_state
    steps = ACTIVE_RUN_STATE.setdefault("steps", {})
    if isinstance(steps, dict):
        for legacy_evaluation_step in (
            "evaluation/standard_models",
            "evaluation/MADGEN",
            "evaluation/MBGen",
        ):
            steps.pop(legacy_evaluation_step, None)
        for step_name, entry in steps.items():
            if isinstance(entry, dict) and entry.get("status") == "running":
                entry.update(
                    status="interrupted",
                    stopped_at=timestamp(),
                    error="上次进程未正常结束；本次运行将按缓存和检查点续跑。",
                )
    ACTIVE_RUN_STATE.pop("error", None)
    ACTIVE_RUN_STATE["current_step"] = None
    ACTIVE_RUN_STATE.update(
        status="running",
        command=sys.argv,
        started_at=timestamp(),
        updated_at=timestamp(),
        selected_models=selected,
        seeds=list(args.seeds or ([42] if len(selected) == 1 and selected[0] in {"MSAnchor", *MIST_DECODER_NAMES} else DEFAULT_SEEDS)),
        gpu_ids=gpu_ids,
    )
    save_run_state()

    custom_common_python = "--common-python" in sys.argv
    needs_common_runtime = (
        (stages["prepare"] or stages["evaluate"])
        and not custom_common_python
        and not has_evaluation_dependencies(common_python)
    )
    needs_mbgen_runtime = (
        ("MBGen" in selected and stages["train"])
        or ("MBGen" in selected and stages["inference"])
        or needs_common_runtime
    )

    # Preserve fast results from released checkpoints even if MBGen's separate
    # environment cannot be prepared. On re-entry, validated files are reused.
    input_path = args.input.resolve()
    released_names = [name for name in ("DiffMS", "FRIGID") if name in selected]
    if (
        needs_mbgen_runtime
        and not args.mbgen_runtime_ready
        and stages["inference"]
        and released_names
    ):
        try:
            if not input_path.is_file() and stages["prepare"]:
                run_recorded_step(
                    "NIST20/preparation",
                    lambda: prepare_nist20(common_python),
                    reason="prepare inputs for released-checkpoint inference",
                )
            if input_path.is_file():
                infer_released_models(
                    released_names, by_name, checkpoint_paths,
                    input_path=input_path, top_k=args.top_k,
                )
            else:
                print(
                    f"暂不能提前推理：统一输入文件不存在 {input_path}",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:
            print(
                f"预先运行官方权重推理未完成；MBGen 环境检查后会继续尝试："
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    if needs_mbgen_runtime and not args.mbgen_runtime_ready:
        record_step(
            "MBGen/environment", "running",
            conda_env=os.environ.get("MBGEN_CONDA_ENV", "mbgen"),
        )
        try:
            runtime_ready = ensure_mbgen_runtime(sys.argv[1:])
        except KeyboardInterrupt:
            record_step("MBGen/environment", "interrupted")
            raise
        except Exception as exc:
            record_step(
                "MBGen/environment", "failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        if not runtime_ready:
            return 0
        record_step("MBGen/environment", "completed", python=sys.executable)
    elif needs_mbgen_runtime:
        record_step("MBGen/environment", "completed", python=sys.executable, reused=True)

    if stages["prepare"]:
        run_recorded_step(
            "NIST20/preparation",
            lambda: prepare_nist20(common_python),
        )

    ground_truth = args.ground_truth.resolve()
    if stages["train"] and "MADGEN" in selected:
        if not (ROOT / "baselines" / "MADGEN" / "train.py").is_file():
            raise FileNotFoundError("MADGEN 训练源码缺失：baselines/MADGEN/train.py")
        if not (SPLIT_DIR / "train.json").is_file() or not (SPLIT_DIR / "validation.json").is_file():
            run_recorded_step(
                "NIST20/preparation",
                lambda: prepare_nist20(common_python),
                reason="prepare NIST20 train/validation for MADGEN generator training",
            )
        train_madgen_generators(
            args.seeds, gpu_ids=gpu_ids, force=args.force_retrain,
        )
    if stages["train"] and "MSAnchor" in selected:
        train_msanchor(42, gpu_ids=gpu_ids, force=args.force_retrain)
    if stages["train"] and set(selected).intersection(MIST_DECODER_NAMES):
        split_files = (SPLIT_DIR / "train.json", SPLIT_DIR / "validation.json")
        if not all(path.is_file() and path.stat().st_size for path in split_files):
            run_recorded_step(
                "NIST20/preparation",
                lambda: prepare_nist20(common_python),
                reason="prepare NIST20 train/validation for MIST decoder training",
            )
        for name in MIST_DECODER_NAMES:
            if name in selected:
                train_mist_decoder(
                    name, gpu_ids=gpu_ids, seed=42, force=args.force_retrain,
                )
    if stages["inference"]:
        if "MADGEN" in selected and (
            not input_path.is_file() or not (SPLIT_DIR / "train.json").is_file()
        ):
            run_recorded_step(
                "NIST20/preparation",
                lambda: prepare_nist20(common_python),
            )
        if not input_path.is_file():
            raise FileNotFoundError(f"找不到统一模型输入：{input_path}；先运行 --prepare-data。")
        # Produce results from released checkpoints before beginning the long
        # MBGen training run. Each model's prediction is kept independently.
        pretrained_names = [name for name in ("DiffMS", "FRIGID") if name in selected]
        infer_released_models(
            pretrained_names, by_name, checkpoint_paths,
            input_path=input_path, top_k=args.top_k,
        )
        for name in MIST_DECODER_NAMES:
            if name in selected:
                infer_standard_model(
                    name, by_name[name], checkpoint_paths,
                    input_path=input_path, top_k=args.top_k,
                    force=args.force_retrain,
                )
        if "MADGEN" in selected:
            infer_madgen(
                args.seeds,
                input_path=input_path,
                top_k=args.top_k,
                retrieval_top_k=args.retrieval_top_k,
                checkpoint=(rooted_path(checkpoint_paths["MADGEN"])
                            if "MADGEN" in checkpoint_paths else None),
                gpu_ids=gpu_ids,
                force=stages["train"],
            )
        if "MSAnchor" in selected:
            infer_msanchor(
                input_path=input_path,
                top_k=args.top_k,
                gpu_ids=gpu_ids,
                force=stages["train"],
            )
    mbgen_selected = "MBGen" in selected
    selected_seeds = list(args.seeds or DEFAULT_SEEDS)
    if stages["train"] and mbgen_selected:
        run_recorded_step(
            "MBGen/data_preparation",
            prepare_mbgen_data,
        )
        for seed in selected_seeds:
            train_mbgen(
                [seed],
                gpu_ids,
                per_device_batch_size=args.mbgen_batch_size_per_gpu,
                rerun_previous_epoch=args.mbgen_rerun_previous_epoch,
            )
            if stages["inference"]:
                infer_mbgen(
                    [seed],
                    input_path=input_path,
                    top_k=args.top_k,
                    sampling_seed=args.sampling_seed,
                    gpu_ids=gpu_ids,
                )
    if stages["inference"] and mbgen_selected and not stages["train"]:
        infer_mbgen(
            args.seeds,
            input_path=input_path,
            top_k=args.top_k,
            sampling_seed=args.sampling_seed,
            gpu_ids=gpu_ids,
        )

    if stages["evaluate"]:
        if not ground_truth.is_file():
            raise FileNotFoundError(f"找不到统一评测真值：{ground_truth}；先运行 --prepare-data。")
        predictions = selected_prediction_files(
            selected, args.seeds, input_path=input_path, top_k=args.top_k,
        )
        if predictions:
            evaluate_prediction_files(
                predictions,
                common_python=common_python,
                ground_truth=ground_truth,
                time_limit=args.mces_time_limit,
            )
        else:
            print("没有找到可评测的完整预测；metrics.json 和 summary 暂未更新。", flush=True)

    ACTIVE_RUN_STATE["status"] = "completed"
    ACTIVE_RUN_STATE["completed_at"] = timestamp()
    ACTIVE_RUN_STATE["updated_at"] = timestamp()
    save_run_state()
    print(f"所选流程已完成。运行状态：{RUN_STATE_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        if ACTIVE_RUN_STATE is not None:
            ACTIVE_RUN_STATE["status"] = "interrupted"
            ACTIVE_RUN_STATE["updated_at"] = timestamp()
            save_run_state()
        raise
    except Exception as exc:
        if ACTIVE_RUN_STATE is not None:
            ACTIVE_RUN_STATE["status"] = "failed"
            ACTIVE_RUN_STATE["error"] = f"{type(exc).__name__}: {exc}"
            ACTIVE_RUN_STATE["updated_at"] = timestamp()
            save_run_state()
        print(f"错误：{exc}", file=sys.stderr)
        raise
