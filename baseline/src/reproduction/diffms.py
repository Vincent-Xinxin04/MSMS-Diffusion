#!/usr/bin/env python3
"""NIST20 inference with the original DiffMS spectrum encoder and graph sampler.

The native Lightning test_step reads target bonds for test losses. This bridge
uses only its spectrum encoder and sample_batch, with atom nodes from formula.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from common import (
    ensure_download,
    ensure_conda_runtime,
    evaluate_available_predictions,
    extract_tarball,
    read_jsonl,
    validate_model_input,
    validate_predictions,
    write_jsonl_atomic,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MSMS_DATA_ROOT", ROOT / "data"))
MAX_SUBFORMULA_COMBINATIONS = 1_000_000
DEFAULT_INPUT = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
DEFAULT_TRUTH = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "ground_truth.jsonl"
PREDICTIONS_DIR = DATA_ROOT / "Results" / "NIST20_baselines" / "predictions"
DIFFMS_OUTPUT_DIR = PREDICTIONS_DIR / "diffms"
DEFAULT_OUTPUT = DIFFMS_OUTPUT_DIR / "diffms.jsonl"
DEFAULT_CHECKPOINT_DIR = ROOT / "baselines" / "DiffMS" / "checkpoints"
CHECKPOINT_ARCHIVE = ROOT / "baselines" / "DiffMS" / "diffms_checkpoints.tar.gz"
CHECKPOINT_URL = "https://zenodo.org/records/23542112/files/diffms_checkpoints.tar.gz?download=1"
CHECKPOINT_SIZE = 795_677_476
CHECKPOINT_MD5 = "0e3648e5932b7a615185cb5cee42666f"
STATS_ARCHIVE = ROOT / "baselines" / "DiffMS" / "data" / "msg_preprocessed.tar.gz"
STATS_URL = "https://zenodo.org/records/23542112/files/msg_preprocessed.tar.gz?download=1"
STATS_SIZE = 778_700_233
STATS_FILES = {"msg/n_counts.txt", "msg/atom_types.txt", "msg/edge_types.txt", "msg/valencies.txt"}


def _read_partial_jsonl(path: Path, *, truncate_tail: bool = False) -> list[dict]:
    """Read complete checkpoint rows and optionally drop an interrupted tail."""
    if not path.is_file():
        return []
    rows = []
    valid_bytes = 0
    with path.open("rb+") as source:
        while line := source.readline():
            if not line.endswith(b"\n"):
                break
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                break
            if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str):
                break
            rows.append(row)
            valid_bytes = source.tell()
        if truncate_tail:
            source.seek(0, os.SEEK_END)
            if source.tell() != valid_bytes:
                source.truncate(valid_bytes)
    return rows


def _valid_partial_prediction(record: dict, top_k: int) -> bool:
    candidates = record.get("candidates")
    elapsed = record.get("inference_seconds")
    return (
        isinstance(candidates, list)
        and len(candidates) <= top_k
        and all(
            candidate is None
            or (isinstance(candidate, str) and bool(candidate.strip()))
            or (
                isinstance(candidate, dict)
                and isinstance(candidate.get("smiles"), str)
                and bool(candidate["smiles"].strip())
            )
            for candidate in candidates
        )
        and isinstance(elapsed, (int, float))
        and math.isfinite(float(elapsed))
        and float(elapsed) >= 0
    )


def _diffms_work_directory(args: argparse.Namespace, checkpoint: Path) -> Path:
    identity = {
        "resume_schema": 2,
        "input": str(args.input.resolve()),
        "input_size": args.input.stat().st_size,
        "input_mtime_ns": args.input.stat().st_mtime_ns,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
        "seed": args.seed,
        "top_k": args.top_k,
    }
    key = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    return args.output.parent / "work" / key


def checkpoint_from_directory(folder: Path) -> Path:
    if folder.is_file():
        return folder
    if not folder.is_dir():
        raise FileNotFoundError(f"找不到模型权重目录：{folder}")
    # The released archive contains separate end-to-end models for MSG and
    # CANOPUS. NIST20 uses the MSG model by default; the MIST encoder and
    # decoder checkpoints are components, not competing end-to-end models.
    msg_checkpoint = folder / "diffms_msg.ckpt"
    if msg_checkpoint.is_file():
        return msg_checkpoint
    candidates = [
        path for path in folder.rglob("*.ckpt")
        if "mist" not in path.name.lower() and "decoder" not in path.name.lower()
    ]
    if len(candidates) != 1:
        preview = ", ".join(str(path) for path in candidates[:5])
        raise RuntimeError(
            f"{folder} 中应有且只有一个端到端 checkpoint，实际找到 {len(candidates)} 个。"
            f"请用 --checkpoint 指定正确文件。候选：{preview}"
        )
    return candidates[0]


def find_msg_stats_root(repo: Path) -> Path:
    candidates = (repo / "data" / "msg", repo / "data" / "data" / "msg", repo / "data")
    required = ("n_counts.txt", "atom_types.txt", "edge_types.txt", "valencies.txt")
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / name).is_file() for name in required):
            return candidate
    expected = repo / "data" / "msg"
    raise FileNotFoundError(
        "缺少 DiffMS 官方 MassSpecGym 统计文件，无法恢复模型采样先验。"
        f"预期目录：{expected}（需含 n_counts.txt、atom_types.txt、"
        "edge_types.txt 和 valencies.txt）。请检查上方官方资源下载/解压是否成功。"
    )


def load_release_model(
    checkpoint: Path, repo: Path, torch, device, *, allow_pickle_checkpoint: bool = False
):
    """Rebuild the native MSG model around the official state-dict-only release."""
    import numpy as np
    from omegaconf import OmegaConf
    from src.analysis.visualization import MolecularVisualization
    from src.datasets.abstract_dataset import ATOM_TO_WEIGHT
    from src.datasets.spec2mol_dataset import atom_decoder as native_atom_decoder
    from src.datasets.spec2mol_dataset import valency as native_valencies
    from src.diffusion.distributions import DistributionNodes
    from src.diffusion.extra_features import ExtraFeatures
    from src.diffusion.extra_features_molecular import ExtraMolecularFeatures
    from src.diffusion_model_spec2mol import Spec2MolDenoisingDiffusion

    data_root = find_msg_stats_root(repo)
    saved = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=not allow_pickle_checkpoint,
    )
    state_dict = saved.get("state_dict", saved) if isinstance(saved, dict) else None
    if not isinstance(state_dict, dict) or not state_dict:
        raise RuntimeError(f"{checkpoint} 不是可识别的 DiffMS state_dict checkpoint")
    if not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise RuntimeError(f"{checkpoint} 的 state_dict 含非张量数据，拒绝按官方权重加载")

    general = OmegaConf.load(repo / "configs" / "general" / "general_default.yaml")
    model_config = OmegaConf.load(repo / "configs" / "model" / "model_default.yaml")
    train = OmegaConf.load(repo / "configs" / "train" / "train_default.yaml")
    dataset = OmegaConf.load(repo / "configs" / "dataset" / "msg.yaml")
    cfg = OmegaConf.create({
        "general": OmegaConf.to_container(general, resolve=True),
        "model": OmegaConf.to_container(model_config, resolve=True),
        "train": OmegaConf.to_container(train, resolve=True),
        "dataset": OmegaConf.to_container(dataset, resolve=True),
    })

    # The official MSG configuration documents the large encoder dimensions.
    # These are not saved in the released state_dict, so restore the published
    # values before constructing the architecture.
    cfg.general.parent_dir = str(repo)
    cfg.general.encoder = None
    cfg.general.decoder = None
    cfg.model.encoder_hidden_dim = 512
    cfg.model.encoder_magma_modulo = 2048

    def read_stat(filename: str):
        values = np.atleast_1d(np.loadtxt(data_root / filename, dtype=np.float32))
        if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
            raise RuntimeError(f"DiffMS 统计文件无效：{data_root / filename}")
        return torch.from_numpy(values.copy())

    n_nodes = read_stat("n_counts.txt")
    node_types = read_stat("atom_types.txt")
    edge_types = read_stat("edge_types.txt")
    valency_distribution = read_stat("valencies.txt")
    if node_types.numel() != len(native_atom_decoder) or edge_types.numel() != 5:
        raise RuntimeError("DiffMS MSG 原子/键类别统计维度与原生模型定义不一致")

    input_layer_keys = {
        "X": "decoder.mlp_in_X.0.weight",
        "E": "decoder.mlp_in_E.0.weight",
        "y": "decoder.mlp_in_y.0.weight",
    }
    output_layer_keys = {
        "X": "decoder.mlp_out_X.2.weight",
        "E": "decoder.mlp_out_E.2.weight",
        "y": "decoder.mlp_out_y.2.weight",
    }
    required_weights = (*input_layer_keys.values(), *output_layer_keys.values())
    missing_weights = [key for key in required_weights if key not in state_dict]
    if missing_weights:
        raise RuntimeError(f"DiffMS checkpoint 缺少重建网络维度所需的参数：{missing_weights}")
    input_dims = {name: int(state_dict[key].shape[1]) for name, key in input_layer_keys.items()}
    output_dims = {name: int(state_dict[key].shape[0]) for name, key in output_layer_keys.items()}
    if output_dims["X"] != len(native_atom_decoder) or output_dims["E"] != edge_types.numel():
        raise RuntimeError("DiffMS checkpoint 输出维度与 MSG 原子/键类别统计不一致")
    encoder_hidden = state_dict.get("encoder.spectra_encoder.0.intermediate_layer.input_layer.weight")
    if not isinstance(encoder_hidden, torch.Tensor) or encoder_hidden.ndim != 2:
        raise RuntimeError("DiffMS checkpoint 缺少 MIST encoder 架构维度")
    cfg.model.encoder_hidden_dim = int(encoder_hidden.shape[0])

    atom_weights = {
        index: ATOM_TO_WEIGHT.get(symbol, 0)
        for index, symbol in enumerate(native_atom_decoder)
    }
    dataset_infos = SimpleNamespace(
        name="msg",
        input_dims=input_dims,
        output_dims=output_dims,
        n_nodes=n_nodes,
        node_types=node_types,
        edge_types=edge_types,
        valency_distribution=valency_distribution,
        nodes_dist=DistributionNodes(n_nodes),
        atom_decoder=native_atom_decoder,
        atom_encoder={symbol: index for index, symbol in enumerate(native_atom_decoder)},
        atom_weights=atom_weights,
        valencies=native_valencies,
        num_atom_types=len(native_atom_decoder),
        num_classes=len(node_types),
        max_weight=max(atom_weights.values()),
        max_n_nodes=len(n_nodes) - 1,
        remove_h=False,
    )
    domain_features = ExtraMolecularFeatures(dataset_infos=dataset_infos)
    extra_features = ExtraFeatures(cfg.model.extra_features, dataset_info=dataset_infos)
    visualization = MolecularVisualization(cfg.dataset.remove_h, dataset_infos=dataset_infos)
    model = Spec2MolDenoisingDiffusion(
        cfg=cfg,
        dataset_infos=dataset_infos,
        train_metrics=None,
        visualization_tools=visualization,
        extra_features=extra_features,
        domain_features=domain_features,
        load_pretrained_encoder=False,
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "DiffMS 官方 state_dict 与按原始 MSG 配置重建出的模型不匹配；"
            "已拒绝跳过参数继续推理。请核对仓库版本、MSG 配置和 checkpoint。"
        ) from exc
    return model.to(device).eval(), dataset_infos, cfg


def prepare_assets() -> Path:
    repo = ROOT / "baselines" / "DiffMS"
    checkpoint = DEFAULT_CHECKPOINT_DIR / "diffms_msg.ckpt"
    checkpoint_files = (
        checkpoint,
        DEFAULT_CHECKPOINT_DIR / "diffms_canopus.ckpt",
        DEFAULT_CHECKPOINT_DIR / "decoder.ckpt",
    )
    if not all(path.is_file() and path.stat().st_size for path in checkpoint_files):
        archive = ensure_download(
            CHECKPOINT_URL, CHECKPOINT_ARCHIVE,
            expected_size=CHECKPOINT_SIZE, md5=CHECKPOINT_MD5,
        )
        extract_tarball(archive, repo)
    stats_root = repo / "data" / "msg"
    if not all((stats_root / name.rsplit("/", 1)[1]).is_file() for name in STATS_FILES):
        archive = ensure_download(STATS_URL, STATS_ARCHIVE, expected_size=STATS_SIZE)
        extract_tarball(archive, repo / "data", selected_files=STATS_FILES)
    missing = [str(path) for path in checkpoint_files if not path.is_file()]
    missing.extend(str(stats_root / name.rsplit("/", 1)[1]) for name in STATS_FILES
                   if not (stats_root / name.rsplit("/", 1)[1]).is_file())
    if missing:
        raise FileNotFoundError("DiffMS 官方资源解压后仍缺少：" + ", ".join(missing))
    return checkpoint


def runtime_ready() -> bool:
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", diffms_runtime_probe()],
        capture_output=True, text=True, env=env,
    )
    return result.returncode == 0


def diffms_runtime_probe() -> str:
    return r'''import importlib
import sys

failures = []
print(f"Python: {sys.executable} ({sys.version.split()[0]})")
if sys.version_info[:2] != (3, 9):
    failures.append(f"Python 3.9 required; found {sys.version.split()[0]}")

modules = (
    "numpy", "torch", "torch_geometric", "pytorch_lightning", "rdkit",
    "omegaconf", "pulp", "myopic_mces",
)
loaded = {}
for name in modules:
    try:
        loaded[name] = importlib.import_module(name)
    except Exception as exc:
        failures.append(f"import {name}: {type(exc).__name__}: {exc}")

if "torch" in loaded:
    if loaded["torch"].__version__.split("+")[0] != "2.3.1":
        failures.append(f"torch 2.3.1 required; found {loaded['torch'].__version__}")
    if getattr(loaded["torch"].version, "cuda", None) is None:
        failures.append("CUDA-enabled PyTorch is required")
if "torch_geometric" in loaded and loaded["torch_geometric"].__version__ != "2.3.1":
    failures.append(f"torch_geometric 2.3.1 required; found {loaded['torch_geometric'].__version__}")
if "pulp" in loaded:
    try:
        solvers = loaded["pulp"].listSolvers(onlyAvailable=True)
        print(f"Available PuLP solvers: {solvers}")
        if not solvers:
            failures.append("PuLP found no available solver")
    except Exception as exc:
        failures.append(f"PuLP solver probe: {type(exc).__name__}: {exc}")

if failures:
    print("DiffMS dependency check failed:", file=sys.stderr)
    for failure in failures:
        print(f"  - {failure}", file=sys.stderr)
    sys.exit(1)
print("DiffMS dependency check passed")
'''


def bootstrap_runtime(argv: list[str]) -> bool:
    """Validate/create a Python 3.9 DiffMS environment and re-enter the adapter."""
    del argv
    env_name = os.environ.get("DIFFMS_CONDA_ENV", "diffms")
    return ensure_conda_runtime(
        env_name,
        diffms_runtime_probe(),
        [
            "create", "-y", "-n", env_name, "-c", "conda-forge",
            "python=3.9", "rdkit=2024.09.4",
        ],
        [
            ["python", "-m", "pip", "install", "torch==2.3.1", "--index-url",
             "https://download.pytorch.org/whl/cu118"],
            ["python", "-m", "pip", "install", "-e", str(ROOT / "baselines" / "DiffMS")],
            ["python", "-m", "pip", "install", "pulp[cbc]"],
        ],
        "--runtime-ready",
        root=ROOT,
        python_version=(3, 9),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="一键运行 DiffMS：准备环境和官方资源、推理 NIST20 并生成指标表"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint", type=Path, help="默认使用官方 diffms_msg.ckpt")
    parser.add_argument(
        "--trusted-checkpoint-sha256",
        help="仅在 SHA-256 完全匹配时，以完整 PyTorch checkpoint 格式加载权重",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--inference-batch-size", type=int, default=16,
        help="每批联合采样的谱图数；显存不足时自动减半重试",
    )
    parser.add_argument("--check-only", action="store_true", help="只准备资源并严格加载权重")
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="只写预测；由统一复现入口集中评测")
    parser.add_argument("--runtime-ready", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def run_worker(args: argparse.Namespace) -> int:
    model_name = "DiffMS"
    if not args.check_only and (args.input is None or args.output is None):
        raise ValueError("推理时必须同时提供 --input 和 --output")
    if args.top_k < 1:
        raise ValueError("--top-k 必须大于零")
    if args.inference_batch_size < 1:
        raise ValueError("--inference-batch-size 必须大于零")
    checkpoint = args.checkpoint or checkpoint_from_directory(args.checkpoint_dir)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"缺少 {model_name} 端到端权重：{checkpoint}")

    repo = ROOT / "baselines" / model_name
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    try:
        import numpy as np
        import torch
        from rdkit import Chem
        from torch_geometric.data import Batch, Data
        from src.mist.data.data import Spectra
        from src.mist.data.featurizers import PeakFormula
        from src.mist.utils.chem_utils import ION_LST, VALID_ELEMENTS, ion_remap
        from src.mist.utils.spectra_utils import assign_subforms, process_spec_file
    except ImportError as exc:
        raise RuntimeError(f"请先安装 {model_name} 原仓库依赖") from exc

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(
        "cpu" if args.check_only else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    allow_pickle_checkpoint = False
    if args.trusted_checkpoint_sha256:
        digest = hashlib.sha256()
        with checkpoint.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        actual_sha256 = digest.hexdigest()
        if actual_sha256.lower() != args.trusted_checkpoint_sha256.lower():
            raise ValueError(
                f"checkpoint SHA-256 与显式信任值不匹配：{actual_sha256}"
            )
        allow_pickle_checkpoint = True
    model, infos, cfg = load_release_model(
        checkpoint, repo, torch, device,
        allow_pickle_checkpoint=allow_pickle_checkpoint,
    )
    if args.check_only:
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print(
            f"DiffMS 权重加载通过：{parameter_count:,} 个参数；"
            "未读取 NIST20 输入，未执行分子采样。"
        )
        return 0
    decoder = list(infos.atom_decoder)
    atom_to_index = {symbol: index for index, symbol in enumerate(decoder)}
    if "H" in atom_to_index:
        atom_to_index.pop("H")  # Native graph featurizer uses implicit hydrogens.

    class InputPeakFormula(PeakFormula):
        annotation = None

        def _get_peak_dict(self, spec):
            tree = self.annotation
            table = tree["output_tbl"]
            return {
                "frags": [] if table is None else table["formula"],
                "intens": [] if table is None else table["ms2_inten"],
                "ions": [] if table is None else table["ions"],
                "root_form": tree["cand_form"],
                "root_ion": tree["cand_ion"],
            }

    with tempfile.TemporaryDirectory() as empty_dir:
        featurizer = InputPeakFormula(
            subform_folder=empty_dir,
            cls_type=str(cfg.dataset.cls_type),
            inten_transform=str(cfg.dataset.inten_transform),
            max_peaks=int(cfg.dataset.max_peaks) if cfg.dataset.max_peaks else None,
            cache_featurizers=False,
        )

        total_samples = sum(1 for _ in read_jsonl(args.input))
        progress_path = args.output.with_name(f"{args.output.stem}.progress.json")
        progress_tmp = progress_path.with_suffix(".json.tmp")
        progress_started = time.perf_counter()
        existing_rows = _read_partial_jsonl(args.output, truncate_tail=True)
        completed_ids = {row["sample_id"] for row in existing_rows}
        processed_samples = len(completed_ids)
        initially_completed = processed_samples

        def save_progress(status: str, sample_id: str | None = None) -> None:
            elapsed = time.perf_counter() - progress_started
            newly_completed = processed_samples - initially_completed
            average = elapsed / newly_completed if newly_completed else None
            remaining = (
                average * (total_samples - processed_samples)
                if average is not None else None
            )
            progress = {
                "model": model_name,
                "status": status,
                "completed": processed_samples,
                "total": total_samples,
                "percent": round(100 * processed_samples / total_samples, 4)
                if total_samples else 100.0,
                "current_sample_id": sample_id,
                "elapsed_seconds": round(elapsed, 2),
                "eta_seconds": round(remaining, 2) if remaining is not None else None,
            }
            progress_tmp.write_text(
                json.dumps(progress, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            progress_tmp.replace(progress_path)

        def mark_persisted(result: dict) -> None:
            nonlocal processed_samples
            processed_samples += 1
            completed_ids.add(result["sample_id"])
            save_progress("running", result.get("sample_id"))
            if processed_samples == 1 or processed_samples % 100 == 0:
                elapsed = time.perf_counter() - progress_started
                newly_completed = max(1, processed_samples - initially_completed)
                eta = elapsed / newly_completed * (total_samples - processed_samples)
                print(
                    f"DiffMS worker 进度：{processed_samples:,}/{total_samples:,} "
                    f"({100 * processed_samples / total_samples:.2f}%)，"
                    f"预计剩余 {eta / 3600:.1f} 小时。",
                    flush=True,
                )

        save_progress("running")
        print(
            f"DiffMS 开始推理：{total_samples:,} 条谱图，Top-{args.top_k} 候选。",
            flush=True,
        )

        def prepare_row(index: int, row: dict) -> dict:
            start = time.perf_counter()
            sample_id = row["sample_id"]
            formula = row.get("formula")
            ion = ion_remap.get(row.get("precursor_type"), row.get("precursor_type"))
            reason = None
            if not isinstance(formula, str) or not formula:
                reason = "missing_formula"
                counts = {}
            else:
                matches = re.findall(r"([A-Z][a-z]*)([0-9]*)", formula)
                counts = {}
                for symbol, amount in matches:
                    counts[symbol] = counts.get(symbol, 0) + int(amount or 1)
                if "".join(symbol + amount for symbol, amount in matches) != formula:
                    reason = "invalid_formula"
                elif any(symbol not in VALID_ELEMENTS for symbol in counts):
                    reason = "unsupported_formula"
                elif math.prod(count + 1 for count in counts.values()) > MAX_SUBFORMULA_COMBINATIONS:
                    reason = "subformula_space_too_large"
                elif any(symbol not in atom_to_index for symbol in counts if symbol != "H"):
                    reason = "unsupported_atom_type"
                elif sum(count for symbol, count in counts.items() if symbol != "H") == 0:
                    reason = "no_heavy_atoms"
            if ion not in ION_LST:
                reason = reason or "unsupported_adduct"
            peaks = row.get("peaks")
            if not isinstance(peaks, list) or not peaks:
                reason = reason or "missing_peaks"
            if reason:
                return {"_order": index, "start": start, "result": dict(
                    sample_id=sample_id, candidates=[],
                    inference_seconds=time.perf_counter() - start, status=reason,
                )}

            peak_array = np.asarray(peaks, dtype=float)
            if peak_array.ndim != 2 or peak_array.shape[1] != 2:
                raise ValueError(f"{sample_id} 峰数据形状错误")
            parentmass = row.get("precursor_mz")
            metadata = {}
            if isinstance(parentmass, (float, int)) and parentmass > 0:
                metadata["parentmass"] = parentmass
                peak_array = peak_array[peak_array[:, 0] <= parentmass + 1]
            if not len(peak_array) or float(peak_array[:, 1].max()) <= 0:
                return {"_order": index, "start": start, "result": dict(
                    sample_id=sample_id, candidates=[],
                    inference_seconds=time.perf_counter() - start, status="no_usable_peaks",
                )}
            processed = process_spec_file(metadata, [("collision", peak_array)])
            if processed is None or not len(processed):
                return {"_order": index, "start": start, "result": dict(
                    sample_id=sample_id, candidates=[],
                    inference_seconds=time.perf_counter() - start, status="no_usable_peaks",
                )}
            featurizer.annotation = assign_subforms(formula, processed, ion, mass_diff_thresh=15)
            spectrum = Spectra(
                spectra_name=sample_id,
                spectra_formula=formula,
                instrument=str(row.get("instrument_type") or ""),
            )
            feature = featurizer.featurize(spectrum)
            atom_indices = [
                atom_to_index[symbol]
                for symbol, count in counts.items()
                if symbol != "H" for _ in range(count)
            ]
            return {
                "_order": index,
                "start": start,
                "sample_id": sample_id,
                "feature": feature,
                "atom_indices": atom_indices,
            }

        oom_notice_printed = False

        def sample_candidate_graphs(graphs: list[Data]) -> list:
            nonlocal oom_notice_printed
            try:
                candidate_graph = Batch.from_data_list(graphs).to(device)
                sampler_output = io.StringIO()
                with contextlib.redirect_stdout(sampler_output), contextlib.redirect_stderr(sampler_output):
                    molecules = model.sample_batch(candidate_graph)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                return molecules
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower()
                if device.type != "cuda" or not is_oom or len(graphs) <= 1:
                    raise
                torch.cuda.empty_cache()
                if not oom_notice_printed:
                    print("DiffMS 显存不足，自动缩小候选批次后重试。", flush=True)
                    oom_notice_printed = True
                midpoint = len(graphs) // 2
                return sample_candidate_graphs(graphs[:midpoint]) + sample_candidate_graphs(graphs[midpoint:])

        def sample_valid_batch(items: list[dict]) -> list[dict]:
            nonlocal oom_notice_printed
            if not items:
                return []
            try:
                spectra_batch = featurizer.collate_fn([item["feature"] for item in items])
                spectra_batch = {
                    key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in spectra_batch.items()
                }
                with torch.inference_mode():
                    fp, aux = model.encoder(spectra_batch)
                    if model.merge == "mist_fp":
                        conditions = aux["int_preds"][-1]
                    elif model.merge in {"merge-encoder_output-linear", "merge-encoder_output-mlp"}:
                        conditions = model.merge_function(aux["h0"])
                    elif model.merge == "downproject_4096":
                        conditions = model.merge_function(fp)
                    else:
                        raise RuntimeError(
                            f"{model_name} checkpoint 的 merge={model.merge!r} "
                            "没有可从谱图独立计算的条件；拒绝使用目标分子指纹。"
                        )
                    candidate_data = []
                    for index, item in enumerate(items):
                        nodes = torch.nn.functional.one_hot(
                            torch.tensor(item["atom_indices"], dtype=torch.long),
                            num_classes=len(decoder),
                        ).float()
                        condition = conditions[index:index + 1].detach().cpu()
                        for _ in range(args.top_k):
                            candidate_data.append(Data(
                                x=nodes.clone(),
                                edge_index=torch.empty((2, 0), dtype=torch.long),
                                edge_attr=torch.empty((0, 5), dtype=torch.float),
                                y=condition.clone(),
                            ))
                molecules = sample_candidate_graphs(candidate_data)
                if len(molecules) != len(items) * args.top_k:
                    raise RuntimeError(
                        f"DiffMS batch sampler 返回 {len(molecules)} 个分子，"
                        f"预期 {len(items) * args.top_k} 个"
                    )
                results = []
                for item_index, item in enumerate(items):
                    start_index = item_index * args.top_k
                    candidates = []
                    for molecule in molecules[start_index:start_index + args.top_k]:
                        if molecule is None:
                            candidates.append(None)
                            continue
                        try:
                            smiles = Chem.MolToSmiles(molecule, canonical=True)
                            if Chem.MolFromSmiles(smiles) is None:
                                candidates.append(None)
                            else:
                                candidates.append(smiles)
                        except Exception:
                            candidates.append(None)
                    results.append(dict(
                        sample_id=item["sample_id"],
                        candidates=candidates,
                        inference_seconds=time.perf_counter() - item["start"],
                    ))
                return results
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower()
                if device.type != "cuda" or not is_oom or len(items) <= 1:
                    raise
                torch.cuda.empty_cache()
                midpoint = len(items) // 2
                if not oom_notice_printed:
                    print(f"DiffMS 显存不足，推理批次从 {len(items)} 自动减半重试。", flush=True)
                    oom_notice_printed = True
                return sample_valid_batch(items[:midpoint]) + sample_valid_batch(items[midpoint:])

        def flush_pending(items: list[dict]):
            valid_items = [item for item in items if "feature" in item]
            sampled = sample_valid_batch(valid_items)
            sampled_by_id = {result["sample_id"]: result for result in sampled}
            for item in items:
                if "result" in item:
                    result = item["result"]
                else:
                    result = sampled_by_id[item["sample_id"]]
                yield result

        def predict_rows():
            pending = []
            for index, row in enumerate(read_jsonl(args.input)):
                if row["sample_id"] in completed_ids:
                    continue
                pending.append(prepare_row(index, row))
                if len(pending) >= args.inference_batch_size:
                    last_item = pending[-1]
                    current_id = last_item.get("sample_id") or last_item.get("result", {}).get("sample_id")
                    save_progress("running", current_id)
                    yield from flush_pending(pending)
                    pending = []
            if pending:
                last_item = pending[-1]
                current_id = last_item.get("sample_id") or last_item.get("result", {}).get("sample_id")
                save_progress("running", current_id)
                yield from flush_pending(pending)

        # DiffMS computes eigenvectors of a graph Laplacian repeatedly while
        # sampling. CUDA's single precision eigensolver can fail to converge
        # for Laplacians with repeated eigenvalues. Preserve the native
        # computation and retry only that failed decomposition on CPU float64.
        native_eigh = torch.linalg.eigh
        used_eigh_fallback = False

        def eigh_with_cpu_fallback(matrix, *eigh_args, **eigh_kwargs):
            nonlocal used_eigh_fallback
            try:
                return native_eigh(matrix, *eigh_args, **eigh_kwargs)
            except RuntimeError as exc:
                message = str(exc).lower()
                if "linalg.eigh" not in message or "converge" not in message:
                    raise
                if not used_eigh_fallback:
                    print(
                        "警告：DiffMS 特征分解未收敛，改用 CPU float64 对同一矩阵重试；"
                        "其余计算保持原实现。",
                        flush=True,
                    )
                    used_eigh_fallback = True
                cpu_kwargs = dict(eigh_kwargs)
                # ``driver`` is CUDA-specific and is not accepted by the CPU solver.
                cpu_kwargs.pop("driver", None)
                eigenvalues, eigenvectors = native_eigh(
                    matrix.detach().to(device="cpu", dtype=torch.float64),
                    *eigh_args,
                    **cpu_kwargs,
                )
                return (
                    eigenvalues.to(device=matrix.device, dtype=matrix.dtype),
                    eigenvectors.to(device=matrix.device, dtype=matrix.dtype),
                )

        torch.linalg.eigh = eigh_with_cpu_fallback
        try:
            with args.output.open("a", encoding="utf-8", newline="\n") as target:
                for result in predict_rows():
                    target.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    target.flush()
                    mark_persisted(result)
        except KeyboardInterrupt:
            save_progress("interrupted")
            raise
        except Exception:
            save_progress("failed")
            raise
        else:
            save_progress("completed")
        finally:
            torch.linalg.eigh = native_eigh
    return 0


def line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def detect_gpus() -> list[str]:
    scheduled = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if scheduled:
        selected = [item.strip() for item in scheduled.split(",") if item.strip()]
        print(f"使用调度器分配的 GPU：{selected}", flush=True)
        return selected
    explicit = os.environ.get("DIFFMS_GPUS", "").strip()
    if explicit:
        selected = [item.strip() for item in explicit.split(",") if item.strip()]
        print(f"使用 DIFFMS_GPUS 指定的 GPU：{selected}", flush=True)
        return selected
    if not shutil.which("nvidia-smi"):
        return []
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    active = {line.strip().split(",", 1)[0] for line in processes.stdout.splitlines() if line.strip() and line.strip() != "N/A"}
    available = []
    occupied = []
    for row in csv.reader(query.stdout.splitlines(), skipinitialspace=True):
        if len(row) < 4:
            continue
        index, uuid, memory, utilization = (field.strip() for field in row[:4])
        try:
            free = uuid not in active and int(memory) <= 1024 and int(utilization) <= 10
        except ValueError:
            free = False
        (available if free else occupied).append(index)
    print(f"空闲 GPU：{available or '无'}；保留中的 GPU：{occupied or '无'}", flush=True)
    return available


def write_parent_progress(
    path: Path,
    status: str,
    completed: int,
    total: int,
    gpu_ids: list[str],
    started: float,
    work_dir: Path | None = None,
    initial_completed: int = 0,
    active_workers: list[dict] | None = None,
) -> None:
    completed = min(total, max(0, completed))
    elapsed = time.perf_counter() - started
    newly_completed = completed - initial_completed
    eta = elapsed / newly_completed * (total - completed) if newly_completed > 0 else None
    value = {
        "model": "DiffMS", "status": status, "gpu_ids": gpu_ids,
        "completed": completed, "total": total,
        "percent": round(100 * completed / total, 4) if total else 100.0,
        "elapsed_seconds": round(elapsed, 2),
        "eta_seconds": round(eta, 2) if eta is not None else None,
        "resumed_completed": initial_completed,
    }
    if work_dir is not None:
        value["work_dir"] = str(work_dir)
    if active_workers is not None:
        value["active_workers"] = active_workers
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_parallel(args: argparse.Namespace) -> int:
    if not args.input.is_file():
        raise FileNotFoundError(
            f"找不到已处理的 NIST20 模型输入：{args.input}。先运行 src/data_processing/prepare_nist20.py；"
            "diffms.py 不会重新划分或转换数据。"
        )
    truth = DEFAULT_TRUTH
    if not args.skip_evaluation and not truth.is_file():
        raise FileNotFoundError(f"缺少统一评测真值：{truth}；请先运行 NIST20 数据准备脚本。")
    count = validate_model_input(args.input, {
        "required_fields": ["sample_id", "formula", "peaks"],
        "forbidden_fields": ["target_smiles", "target_inchikey", "target_formula", "smiles", "inchikey", "name"],
    })
    if args.output.is_file() and args.output.stat().st_size:
        try:
            validate_predictions(args.input, args.output, args.top_k)
            print("已存在与测试输入完整对齐的预测，将跳过推理并重新计算指标。", flush=True)
            return 0 if args.skip_evaluation else evaluate(args.output, truth)
        except (ValueError, FileNotFoundError):
            print("现有预测不完整或编号不匹配，将重新推理。", flush=True)

    gpu_ids = detect_gpus()
    if not gpu_ids:
        raise RuntimeError(
            "没有检测到可用 GPU。若 GPU 已由调度器分配，设置 CUDA_VISIBLE_DEVICES；"
            "也可用 DIFFMS_GPUS=0,2,5 显式指定空闲卡。"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint or checkpoint_from_directory(args.checkpoint_dir)
    work_dir = _diffms_work_directory(args, checkpoint)
    work_dir.mkdir(parents=True, exist_ok=True)
    shard_inputs = [work_dir / f"input_{index}.jsonl" for index in range(len(gpu_ids))]
    shard_outputs = [work_dir / f"prediction_{index}.jsonl" for index in range(len(gpu_ids))]
    existing_by_id: dict[str, dict] = {}
    for path in sorted(work_dir.glob("prediction_*.jsonl")):
        for record in _read_partial_jsonl(path):
            if _valid_partial_prediction(record, args.top_k):
                existing_by_id.setdefault(record["sample_id"], record)
    handles = [path.open("w", encoding="utf-8", newline="\n") for path in shard_inputs]
    output_handles = [path.open("w", encoding="utf-8", newline="\n") for path in shard_outputs]
    preserved_ids: set[str] = set()
    try:
        with args.input.open("r", encoding="utf-8") as source:
            index = 0
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    worker = index % len(gpu_ids)
                    handles[worker].write(line)
                    previous = existing_by_id.get(row.get("sample_id"))
                    if previous is not None:
                        output_handles[worker].write(
                            json.dumps(previous, ensure_ascii=False, allow_nan=False) + "\n"
                        )
                        preserved_ids.add(row["sample_id"])
                    index += 1
    finally:
        for handle in handles:
            handle.close()
        for handle in output_handles:
            handle.close()

    active_output_names = {path.name for path in shard_outputs}
    for path in work_dir.glob("prediction_*.jsonl"):
        if re.fullmatch(r"prediction_\d+\.jsonl", path.name) and path.name not in active_output_names:
            path.unlink()

    processes = []
    started = time.perf_counter()
    progress_path = args.output.with_name(f"{args.output.stem}.progress.json")
    for sidecar in work_dir.glob("prediction_*.progress.json"):
        sidecar.unlink(missing_ok=True)
    write_parent_progress(
        progress_path, "running", len(preserved_ids), count, gpu_ids, started,
        work_dir, initial_completed=len(preserved_ids),
    )
    print(
        f"DiffMS 开始：{count:,} 条谱图，使用 {len(gpu_ids)} 张 GPU，"
        f"批量采样 {args.inference_batch_size} 条；续接 {len(preserved_ids):,} 条；"
        f"中间结果 {work_dir}。",
        flush=True,
    )

    def stop_workers() -> None:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def observed_completed() -> int:
        completed_rows = 0
        for index in range(len(gpu_ids)):
            sidecar = shard_outputs[index].with_name(f"{shard_outputs[index].stem}.progress.json")
            try:
                completed_rows += int(json.loads(sidecar.read_text(encoding="utf-8")).get("completed", 0))
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return min(count, max(len(preserved_ids), completed_rows))

    try:
        for index, gpu_id in enumerate(gpu_ids):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env["OMP_NUM_THREADS"] = os.environ.get("DIFFMS_OMP_NUM_THREADS", "1")
            env["MKL_NUM_THREADS"] = os.environ.get("DIFFMS_MKL_NUM_THREADS", "1")
            command = [
                sys.executable, str(Path(__file__).resolve()), "--runtime-ready", "--worker",
                "--input", str(shard_inputs[index]), "--output", str(shard_outputs[index]),
                "--checkpoint-dir", str(args.checkpoint_dir), "--top-k", str(args.top_k),
                "--seed", str(args.seed + index),
                "--inference-batch-size", str(args.inference_batch_size),
            ]
            if args.checkpoint:
                command.extend(("--checkpoint", str(args.checkpoint)))
            if args.trusted_checkpoint_sha256:
                command.extend(("--trusted-checkpoint-sha256", args.trusted_checkpoint_sha256))
            processes.append(subprocess.Popen(command, cwd=ROOT, env=env))
        last_report = time.perf_counter()
        while any(process.poll() is None for process in processes):
            completed = 0
            active_workers = []
            for index in range(len(gpu_ids)):
                sidecar = shard_outputs[index].with_name(f"{shard_outputs[index].stem}.progress.json")
                try:
                    worker_state = json.loads(sidecar.read_text(encoding="utf-8"))
                    completed += int(worker_state.get("completed", 0))
                    if worker_state.get("status") == "running" and worker_state.get("current_sample_id"):
                        active_workers.append({
                            "gpu_id": gpu_ids[index],
                            "sample_id": worker_state["current_sample_id"],
                        })
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            completed = min(count, max(len(preserved_ids), completed))
            now = time.perf_counter()
            if now - last_report >= 15:
                write_parent_progress(
                    progress_path, "running", completed, count, gpu_ids, started,
                    work_dir, initial_completed=len(preserved_ids), active_workers=active_workers,
                )
                newly_completed = completed - len(preserved_ids)
                remaining = (
                    (now - started) / newly_completed * (count - completed)
                    if newly_completed > 0 else None
                )
                eta = f"{remaining / 3600:.1f} 小时" if remaining is not None else "计算中"
                active = ", ".join(
                    f"GPU {worker['gpu_id']}:{worker['sample_id']}"
                    for worker in active_workers
                )
                print(
                    f"DiffMS 进度：{completed:,}/{count:,}；预计剩余 {eta}。"
                    + (f" 当前 {active}" if active else ""),
                    flush=True,
                )
                last_report = now
            time.sleep(1)
        failures = [(index, process.wait()) for index, process in enumerate(processes) if process.returncode]
        if failures:
            write_parent_progress(
                progress_path, "failed", observed_completed(), count, gpu_ids, started,
                work_dir, initial_completed=len(preserved_ids),
            )
            raise RuntimeError(f"DiffMS worker 失败：{failures}；进度和中间结果保存在 {work_dir}")

        streams = [path.open("r", encoding="utf-8") for path in shard_outputs]
        temporary = args.output.with_name(args.output.name + ".tmp")
        merged = 0
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as target:
                while True:
                    wrote = False
                    for stream in streams:
                        line = stream.readline()
                        if line:
                            target.write(line)
                            merged += 1
                            wrote = True
                    if not wrote:
                        break
                target.flush()
                os.fsync(target.fileno())
        finally:
            for stream in streams:
                stream.close()
        if merged != count:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"DiffMS 预测数量不完整：输入 {count:,}，输出 {merged:,}")
        os.replace(temporary, args.output)
        validate_predictions(args.input, args.output, args.top_k)
        print(f"DiffMS 预测完成：{count:,} 条，结果：{args.output}", flush=True)
    except KeyboardInterrupt:
        stop_workers()
        write_parent_progress(
            progress_path, "interrupted", observed_completed(), count, gpu_ids, started,
            work_dir, initial_completed=len(preserved_ids),
        )
        raise
    except Exception:
        stop_workers()
        try:
            write_parent_progress(
                progress_path, "failed", observed_completed(), count, gpu_ids, started,
                work_dir, initial_completed=len(preserved_ids),
            )
        except OSError:
            pass
        raise
    if not args.skip_evaluation:
        write_parent_progress(progress_path, "evaluating", count, count, gpu_ids, started, work_dir)
        evaluate(args.output, truth)
    write_parent_progress(progress_path, "completed", count, count, gpu_ids, started, work_dir)
    return 0


def evaluate(predictions: Path, truth: Path) -> int:
    evaluate_available_predictions(ROOT, "DiffMS", predictions)
    return 0


def main() -> int:
    args = parse_args()
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    if args.checkpoint:
        args.checkpoint = args.checkpoint.resolve()
    if args.top_k < 1:
        raise ValueError("--top-k 必须大于零")
    if args.inference_batch_size < 1:
        raise ValueError("--inference-batch-size 必须大于零")
    if not args.runtime_ready and not runtime_ready():
        if not bootstrap_runtime(sys.argv[1:]):
            return 0
    prepare_assets()
    if args.check_only or args.worker:
        return run_worker(args)
    if not runtime_ready():
        raise RuntimeError("DiffMS 环境仍缺少依赖，请检查 Conda 环境安装日志。")
    return run_parallel(args)


if __name__ == "__main__":
    raise SystemExit(main())
