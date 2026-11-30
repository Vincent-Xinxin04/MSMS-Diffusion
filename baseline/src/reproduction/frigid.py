#!/usr/bin/env python3
"""Run FRIGID-base or the original ICEBERG scaling path on NIST20 spectra.

Ground-truth structure is never opened here. Use --full for the paper's
ICEBERG-guided FRIGID variant; without it, results are FRIGID-base.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import threading
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from common import (
    ensure_conda_runtime,
    ensure_download,
    evaluate_available_predictions,
    extract_tarball,
    read_jsonl,
    validate_predictions,
    write_jsonl_atomic,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MSMS_DATA_ROOT", ROOT / "data"))
FRIGID = ROOT / "baselines" / "FRIGID"
MAX_SUBFORMULA_COMBINATIONS = 1_000_000
DEFAULT_INPUT = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
PREDICTIONS_DIR = DATA_ROOT / "Results" / "NIST20_baselines" / "predictions"
FRIGID_OUTPUT_DIR = PREDICTIONS_DIR / "frigid"
DEFAULT_OUTPUT = FRIGID_OUTPUT_DIR / "frigid.jsonl"
DEFAULT_CHECKPOINT_DIR = FRIGID
FRIGID_ARCHIVE = FRIGID / "frigid_pretrained_checkpoints.tar.gz"
FRIGID_ARCHIVE_URL = "https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz?download=1"
FRIGID_ARCHIVE_SIZE = 2_614_091_122
FRIGID_ARCHIVE_MD5 = "5a663a3000664ded0cc62fc5a4ca39e0"
MIST_CHECKPOINTS = (
    ("mist_msg_aug.ckpt", "https://zenodo.org/records/23303289/files/mist_msg_aug.ckpt?download=1", 289_222_437, "3e92179240e3043733627d720f4b7b86"),
    ("mist_canopus_aug.ckpt", "https://zenodo.org/records/23303289/files/mist_canopus_aug.ckpt?download=1", 289_222_801, "7ae9eebf590c52dbee7df4c7f151c470"),
)
# FRIGID paper, Appendix B.3. Keep algorithm settings fixed to the published
# inference-time scaling configuration; only hardware batching remains tunable.
PAPER_NUM_ROUNDS = 11
PAPER_GENERATIONS_PER_ROUND = 128
PAPER_UNIQUE_CANDIDATES = 12
PAPER_MASKS_PER_CANDIDATE = 8
PAPER_MASK_PROBABILITY = 0.75
PAPER_TOP_HALLUCINATED_PEAKS = 3
PAPER_COLLISION_ENERGIES = (10, 20, 30, 40, 50, 60, 70, 80, 90)
PAPER_MSG_FINGERPRINT_THRESHOLD = 0.1879101470
sys.path.insert(0, str(FRIGID / "src"))


def resume_directory(args: argparse.Namespace, checkpoint_paths: tuple[Path, ...]) -> Path:
    """Keep resumable prediction fragments isolated by input/model/run settings."""
    identity = {
        "resume_schema": 3,
        "input": str(args.input),
        "input_size": args.input.stat().st_size,
        "input_mtime_ns": args.input.stat().st_mtime_ns,
        "checkpoints": [
            (str(path), path.stat().st_size, path.stat().st_mtime_ns)
            for path in checkpoint_paths
        ],
        "seed": args.seed,
        "top_k": args.top_k,
        "full": args.full,
        "num_rounds": args.num_rounds,
        "iceberg_batch_size": args.iceberg_batch_size,
        "paper_config": {
            "generations_per_round": PAPER_GENERATIONS_PER_ROUND,
            "unique_candidates": PAPER_UNIQUE_CANDIDATES,
            "masks_per_candidate": PAPER_MASKS_PER_CANDIDATE,
            "mask_probability": PAPER_MASK_PROBABILITY,
            "collision_energies": PAPER_COLLISION_ENERGIES,
            "fingerprint_threshold": PAPER_MSG_FINGERPRINT_THRESHOLD,
        },
    }
    key = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    return args.output.parent / "work" / key


def _migrate_legacy_frigid_artifacts(
    args: argparse.Namespace,
    work_dir: Path,
) -> None:
    """Move valid legacy FRIGID artifacts into the dedicated model directory."""
    if args.output.parent != FRIGID_OUTPUT_DIR.resolve():
        return

    legacy_root = PREDICTIONS_DIR
    legacy_output = legacy_root / args.output.name
    legacy_work = legacy_root / f".{args.output.name}.work-{work_dir.name}"
    legacy_progress = legacy_root / f"{args.output.stem}.progress.json"
    legacy_iceberg = legacy_root / "frigid_iceberg_cache"
    new_progress = args.output.with_name(f"{args.output.stem}.progress.json")
    new_iceberg = args.output.parent / "frigid_iceberg_cache"

    conflicts = []
    if legacy_work.exists() and work_dir.exists() and any(work_dir.iterdir()):
        conflicts.append((legacy_work, work_dir))
    if legacy_iceberg.exists() and new_iceberg.exists():
        conflicts.append((legacy_iceberg, new_iceberg))
    if legacy_progress.exists() and new_progress.exists():
        conflicts.append((legacy_progress, new_progress))
    if conflicts:
        details = "; ".join(f"{old} 与 {new}" for old, new in conflicts)
        raise RuntimeError(f"FRIGID 新旧中间目录同时存在，未覆盖任何文件：{details}")

    if legacy_output.is_file() and not args.output.exists():
        try:
            validate_predictions(args.input, legacy_output, args.top_k)
        except (OSError, ValueError) as exc:
            print(f"旧位置 FRIGID 预测未通过校验，保留原文件：{exc}", flush=True)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            os.replace(legacy_output, args.output)
            print(f"已迁移完整 FRIGID 预测：{legacy_output} -> {args.output}", flush=True)

    work_dir.parent.mkdir(parents=True, exist_ok=True)
    if legacy_work.exists():
        if work_dir.exists():
            work_dir.rmdir()
        os.replace(legacy_work, work_dir)
        print(f"已迁移 FRIGID 断点目录：{legacy_work} -> {work_dir}", flush=True)
    if legacy_progress.exists() and not new_progress.exists():
        os.replace(legacy_progress, new_progress)
    if legacy_iceberg.exists() and not new_iceberg.exists():
        os.replace(legacy_iceberg, new_iceberg)


def _read_partial_jsonl(path: Path, *, truncate_tail: bool = False) -> list[dict]:
    """Read complete checkpoint rows and optionally drop only an interrupted tail."""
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
    order = record.get("_order")
    return (
        type(order) is int
        and order >= 0
        and isinstance(candidates, list)
        and len(candidates) <= top_k
        and all(isinstance(candidate, str) and candidate.strip() for candidate in candidates)
        and isinstance(elapsed, (int, float))
        and math.isfinite(float(elapsed))
        and float(elapsed) >= 0
    )


def _count_saved_predictions(work_dir: Path, top_k: int) -> int:
    return len({
        record["sample_id"]
        for path in work_dir.glob("rank_*.jsonl")
        for record in _read_partial_jsonl(path)
        if _valid_partial_prediction(record, top_k)
    })


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


class QuietIcebergOutput:
    """Discard ICEBERG's chatty logs while forwarding round changes to progress."""

    encoding = "utf-8"

    def __init__(self, on_round):
        self.pending = ""
        self.on_round = on_round
        self.warnings: list[str] = []

    def write(self, value: str) -> int:
        self.pending += value
        lines = re.split(r"[\r\n]+", self.pending)
        self.pending = lines.pop()
        for line in lines:
            self._consume(line)
        return len(value)

    def _consume(self, line: str) -> None:
        match = re.search(r"SCALING ROUND\s+(\d+)\s*/\s*(\d+)", line, re.I)
        if match:
            self.on_round(int(match.group(1)), int(match.group(2)))
        if "warning" in line.lower() or "error" in line.lower():
            self.warnings.append(line.strip())
            self.warnings = self.warnings[-20:]

    def finish(self) -> None:
        if self.pending.strip():
            self._consume(self.pending)
            self.pending = ""

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def load_native_code(full: bool):
    try:
        import numpy as np
        import torch
        from mist.data.data import Spectra
        from mist.data.featurizers import PeakFormula
        from mist.models.checkpoint import load_mist_checkpoint
        from mist.utils.chem_utils import ION_LST, VALID_ELEMENTS, ion_remap
        from mist.utils.spectra_utils import assign_subforms, process_spec_file
        from dlm.sampler import Sampler
        from dlm.utils.benchmark_utils import (
            binarize_fingerprint,
            build_prediction_entry,
            compute_morgan_fingerprint,
            compute_tanimoto_similarity,
            generate_with_formula_filter,
            normalize_formula,
        )
    except ImportError as exc:
        raise RuntimeError("请先安装 FRIGID 原仓库环境及其 MIST/DLM 依赖") from exc
    native = locals()
    if full:
        try:
            import ms_pred.common as ms_pred_common
            from ms_pred.common import chem_utils as ms_pred_chem_utils
            import ms_pred.dag_pred.iceberg_elucidation as iceberg_elucidation_module
            from dlm.iceberg_sampler import IcebergSampler, IcebergConfig, ScalingConfig, normalize_instrument_type
            from ms_pred.dag_pred.iceberg_elucidation import load_real_spec
        except ImportError as exc:
            raise RuntimeError("完整 FRIGID 还需安装原仓库的 ms-pred/ICEBERG 依赖") from exc
        native.update({
            "IcebergSampler": IcebergSampler,
            "IcebergConfig": IcebergConfig,
            "ScalingConfig": ScalingConfig,
            "normalize_instrument_type": normalize_instrument_type,
            "load_real_spec": load_real_spec,
            "ms_pred_common": ms_pred_common,
            "ms_pred_chem_utils": ms_pred_chem_utils,
            "iceberg_elucidation_module": iceberg_elucidation_module,
        })
    return native


def export_mist_fingerprints(
    input_path: Path,
    output_path: Path,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
) -> Path:
    """Export one MIST Morgan-probability vector per spectrum, without padding batches.

    The exported ``.npy`` matrix is accompanied by ``.meta.json`` containing
    sample IDs and formulas. Single-spectrum inference also avoids the padding
    mask bug identified in batched MIST inference.
    """
    import numpy as np
    import torch
    from common import read_jsonl

    native = load_native_code(full=False)
    mist_path = checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"
    if not input_path.is_file():
        raise FileNotFoundError(f"MIST 输入不存在：{input_path}")
    if not mist_path.is_file():
        raise FileNotFoundError(f"MIST checkpoint 不存在：{mist_path}；先运行资源准备。")

    rows = list(read_jsonl(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.stem}.{os.getpid()}.tmp.npy")
    matrix = np.lib.format.open_memmap(
        temporary_path, mode="w+", dtype=np.float16, shape=(len(rows), 4096)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = native["load_mist_checkpoint"](mist_path, device=device)
    sample_ids: list[str] = []
    formulas: list[str | None] = []
    statuses: list[str] = []
    inference_seconds: list[float] = []

    class InputPeakFormula(native["PeakFormula"]):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.annotations_by_name = {}

        def _get_peak_dict(self, spec):
            tree = self.annotations_by_name[spec.get_spec_name()]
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
            cls_type="ms1",
            inten_transform="float",
            max_peaks=10,
            cache_featurizers=False,
        )
        for index, row in enumerate(rows):
            sample_started = time.perf_counter()
            sample_id = str(row.get("sample_id", index))
            formula = row.get("formula")
            sample_ids.append(sample_id)
            formulas.append(formula if isinstance(formula, str) else None)
            matrix[index] = 0
            status = "ok"
            try:
                if not isinstance(formula, str) or not formula:
                    raise ValueError("missing_formula")
                ion = native["ion_remap"].get(
                    row.get("precursor_type"), row.get("precursor_type")
                )
                if ion not in native["ION_LST"]:
                    raise ValueError("unsupported_adduct")
                matches = re.findall(r"([A-Z][a-z]*)([0-9]*)", formula)
                reconstructed = "".join(element + amount for element, amount in matches)
                if reconstructed != formula or any(
                    element not in native["VALID_ELEMENTS"] for element, _ in matches
                ):
                    raise ValueError("unsupported_formula")
                if math.prod(int(amount) + 1 if amount else 2 for _, amount in matches) > MAX_SUBFORMULA_COMBINATIONS:
                    raise ValueError("subformula_space_too_large")
                peaks = row.get("peaks")
                if not isinstance(peaks, list) or not peaks:
                    raise ValueError("missing_peaks")
                peak_array = np.asarray(peaks, dtype=float)
                if peak_array.ndim != 2 or peak_array.shape[1] != 2:
                    raise ValueError("invalid_peaks")
                if float(peak_array[:, 1].max()) <= 0:
                    raise ValueError("zero_intensity")
                metadata = {}
                precursor_mz = row.get("precursor_mz")
                if isinstance(precursor_mz, (int, float)) and precursor_mz > 0:
                    metadata["parentmass"] = precursor_mz
                    if not np.any((peak_array[:, 0] <= precursor_mz + 1) & (peak_array[:, 1] > 0)):
                        raise ValueError("no_usable_peaks")
                peak_array = native["process_spec_file"](metadata, [("collision", peak_array)])
                if peak_array is None or len(peak_array) == 0:
                    raise ValueError("no_usable_peaks")
                annotation = native["assign_subforms"](
                    formula, peak_array, ion, mass_diff_thresh=15
                )
                spectrum = native["Spectra"](
                    spectra_name=sample_id,
                    spectra_formula=formula,
                    instrument=str(row.get("instrument_type") or ""),
                )
                featurizer.annotations_by_name = {sample_id: annotation}
                featurized = featurizer.featurize(spectrum)
                mist_batch = featurizer.collate_fn([featurized])
                mist_batch = {
                    key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in mist_batch.items()
                }
                with torch.inference_mode():
                    probabilities, _ = encoder(mist_batch)
                probability_row = probabilities[0].detach().float().cpu().numpy()
                if probability_row.shape != (4096,):
                    raise RuntimeError(f"MIST 输出维度错误：{probability_row.shape}")
                matrix[index] = probability_row
            except ValueError as exc:
                status = str(exc)
            statuses.append(status)
            inference_seconds.append(time.perf_counter() - sample_started)
            if (index + 1) % 1000 == 0 or index + 1 == len(rows):
                print(f"MIST 指纹导出进度：{index + 1:,}/{len(rows):,}", flush=True)

    matrix.flush()
    del matrix
    os.replace(temporary_path, output_path)
    _write_json_atomic(output_path.with_suffix(".meta.json"), {
        "format_version": 1,
        "fingerprint": "Morgan radius=2 bits=4096 probabilities",
        "inference_batch_size": 1,
        "input": {
            "path": str(input_path.resolve()),
            "size": input_path.stat().st_size,
            "mtime_ns": input_path.stat().st_mtime_ns,
        },
        "checkpoint": {
            "path": str(mist_path.resolve()),
            "size": mist_path.stat().st_size,
            "mtime_ns": mist_path.stat().st_mtime_ns,
        },
        "sample_ids": sample_ids,
        "formulas": formulas,
        "statuses": statuses,
        "inference_seconds": inference_seconds,
    })
    return output_path


def iceberg_instrument(value: str | None, normalize) -> str | None:
    instrument = normalize(value)
    if instrument != "Unknown":
        return instrument
    # NIST20 often records HCD rather than an analyzer. Treat it as Orbitrap
    # for the two-class MSG ICEBERG checkpoint and report this assumption.
    if isinstance(value, str) and value.strip().upper() == "HCD":
        return "Orbitrap"
    return None


def configure_msg_iceberg_profile(native: dict) -> None:
    """Select the two-class MSG instrument map in memory without editing ms-pred."""
    profile = {"Orbitrap": 0, "QTOF": 1}
    native["ms_pred_chem_utils"].instrument2onehot_pos = profile
    native["ms_pred_common"].instrument2onehot_pos = profile


def prepare_iceberg_child_bootstrap(directory: Path) -> Path:
    """Create a temporary import hook so ICEBERG child processes inherit MSG settings."""
    bootstrap_dir = directory / "iceberg_python_bootstrap"
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    (bootstrap_dir / "sitecustomize.py").write_text(
        "import os\n"
        "if os.environ.get('ICEBERG_INSTRUMENT_PROFILE', '').strip().lower() in {'msg', '2'}:\n"
        "    from ms_pred.common import chem_utils as _chem_utils\n"
        "    import ms_pred.common as _common\n"
        "    _profile = {'Orbitrap': 0, 'QTOF': 1}\n"
        "    _chem_utils.instrument2onehot_pos = _profile\n"
        "    _common.instrument2onehot_pos = _profile\n"
        "    del _profile, _chem_utils, _common\n",
        encoding="utf-8",
    )
    return bootstrap_dir


def ensure_ms_pred_submodule() -> None:
    ms_pred = FRIGID / "ms-pred"
    if (ms_pred / "src" / "ms_pred").is_dir():
        return
    print("正在初始化 FRIGID 官方 ms-pred 子模块……", flush=True)
    subprocess.run(
        ["git", "submodule", "update", "--init", "--recursive", "--", "baselines/FRIGID/ms-pred"],
        cwd=ROOT,
        check=True,
    )
    if not (ms_pred / "src" / "ms_pred").is_dir():
        raise FileNotFoundError(f"FRIGID ms-pred 子模块仍不完整：{ms_pred}")


def torch_scatter_install_command() -> list[str]:
    """Install the PyG wheel built for the pinned PyTorch 2.6/CUDA 11.8 stack."""
    return [
        "python", "-m", "pip", "install", "--no-cache-dir", "--only-binary=:all:",
        "torch-scatter==2.1.2+pt26cu118", "--find-links",
        "https://data.pyg.org/whl/torch-2.6.0+cu118.html",
    ]


def torch_cuda_install_command() -> list[str]:
    """Pin the PyTorch wheel to the CUDA build supported by FRIGID's graph stack."""
    return [
        "python", "-m", "pip", "install", "--no-cache-dir", "--force-reinstall",
        "torch==2.6.0+cu118", "--index-url", "https://download.pytorch.org/whl/cu118",
    ]


def dgl_install_command() -> list[str]:
    """Install the DGL CUDA wheel built for PyTorch 2.6 and CUDA 11.8."""
    return [
        "python", "-m", "pip", "install", "--no-cache-dir", "dgl==2.5.0+cu118",
        "--find-links", "https://data.dgl.ai/wheels/torch-2.6/cu118/repo.html",
    ]


def ensure_frigid_runtime(full: bool = False, ready_flag: str = "--runtime-ready") -> bool:
    """Ensure the shared MIST/FRIGID Python runtime for this process."""
    ensure_ms_pred_submodule()
    probe = (
        "import sys, importlib.metadata as metadata, torch, numpy, rdkit, lightning, "
        "transformers, mist, dlm, pulp, myopic_mces, safe, pathos, ngboost; "
        "from rdkit.Chem import Draw; from ngboost import NGBRegressor; "
        "from mist.data.data import Spectra; from mist.data.featurizers import PeakFormula; "
        "from mist.models.checkpoint import load_mist_checkpoint; "
        "from mist.utils.chem_utils import ION_LST, VALID_ELEMENTS, ion_remap; "
        "from mist.utils.spectra_utils import assign_subforms, process_spec_file; "
        "from dlm.sampler import Sampler; import dlm.utils.benchmark_utils; "
        "from transformers.models.gpt2.modeling_gpt2 import _CONFIG_FOR_DOC; "
        "assert sys.version_info[:2] == (3, 10); "
        "assert transformers.__version__ == '4.51.3'; "
        "assert metadata.version('ngboost') == '0.5.11'; "
        "assert metadata.version('pathos') == '0.3.2'; "
        "assert torch.__version__ == '2.6.0+cu118'; "
        "assert torch.version.cuda == '11.8'"
    )
    if full:
        probe += (
            "; import dgl, torch_scatter, ms_pred; "
            "assert metadata.version('dgl') == '2.5.0+cu118'; "
            "assert metadata.version('torch-scatter') == '2.1.2+pt26cu118'; "
            "from dlm.iceberg_sampler import IcebergSampler, IcebergConfig, "
            "ScalingConfig, normalize_instrument_type; "
            "from ms_pred.dag_pred.iceberg_elucidation import load_real_spec"
        )
    setup_commands = [
        ["conda", "-c", "conda-forge", "xorg-libxrender"],
        ["python", "-m", "pip", "install", "rdkit"],
        ["python", "-m", "pip", "install", "sentry-sdk<2"],
        torch_cuda_install_command(),
        ["python", "-m", "pip", "install", "-e", str(FRIGID)],
        ["python", "-m", "pip", "install", "pulp[cbc]", "myopic-mces"],
    ]
    if full:
        setup_commands[3:3] = [
            ["python", "-m", "pip", "install", "-r", str(FRIGID / "ms-pred" / "requirements.txt")],
            ["python", "-m", "pip", "install", "-e", str(FRIGID / "ms-pred")],
        ]
        setup_commands.extend([
            ["python", "-m", "pip", "install", "optuna"],
            torch_scatter_install_command(),
            dgl_install_command(),
        ])
    return ensure_conda_runtime(
        "frigid",
        probe,
        ["env", "create", "-f", str(FRIGID / "env" / "requirements.yaml")],
        setup_commands,
        ready_flag,
        root=ROOT,
        python_version=(3, 10),
    )


def prepare_assets(full: bool, mist_only: bool = False) -> None:
    dlm = FRIGID / "frigid_pretrained_checkpoints" / "DLM.ckpt"
    if not mist_only and not dlm.is_file():
        archive = ensure_download(
            FRIGID_ARCHIVE_URL, FRIGID_ARCHIVE,
            expected_size=FRIGID_ARCHIVE_SIZE, md5=FRIGID_ARCHIVE_MD5,
        )
        extract_tarball(archive, FRIGID)
    mist_checkpoints = MIST_CHECKPOINTS[:1] if mist_only else MIST_CHECKPOINTS
    for filename, url, size, checksum in mist_checkpoints:
        ensure_download(
            url, FRIGID / "checkpoints" / filename,
            expected_size=size, md5=checksum,
        )
    if full:
        iceberg = FRIGID / "frigid_pretrained_checkpoints" / "checkpoints" / "iceberg"
        required = (iceberg / "iceberg_msg_model1.ckpt", iceberg / "iceberg_msg_model2.ckpt")
        if not all(path.is_file() for path in required):
            archive = ensure_download(
                FRIGID_ARCHIVE_URL, FRIGID_ARCHIVE,
                expected_size=FRIGID_ARCHIVE_SIZE, md5=FRIGID_ARCHIVE_MD5,
            )
            extract_tarball(archive, FRIGID)


def visible_gpu_ids(torch) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or visible.strip().lower() == "all":
        return [str(index) for index in range(torch.cuda.device_count())]
    if visible.strip().lower() in {"", "-1", "nodevfiles", "no"}:
        return []
    return [item.strip() for item in visible.split(",") if item.strip()]


def select_iceberg_batch_size(torch, device, requested: int) -> tuple[int, float | None]:
    """Use a conservative GPU-memory tier unless the caller set an explicit batch."""
    if requested > 0:
        return requested, None
    if device.type != "cuda":
        return 64, None

    free_bytes, _ = torch.cuda.mem_get_info(device)
    free_gib = free_bytes / (1024 ** 3)
    if free_gib >= 48:
        return 512, free_gib
    if free_gib >= 24:
        return 256, free_gib
    if free_gib >= 12:
        return 128, free_gib
    return 64, free_gib


def _distributed_entry(local_rank: int, world_size: int, argv: list[str]) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    worker_args = list(argv)
    if "--distributed-worker" not in worker_args:
        worker_args.append("--distributed-worker")
    result = main(worker_args)
    if result:
        raise RuntimeError(f"FRIGID inference worker {local_rank} returned {result}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NIST20 的 FRIGID-base 推理适配器")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument(
        "--dlm-checkpoint", type=Path,
        help="使用指定的 FRIGID DLM checkpoint（例如 NIST20 微调后的权重）",
    )
    parser.add_argument("--fingerprints-only", action="store_true",
                        help="仅导出 MIST 指纹概率，供其他 decoder baseline 复用")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="只写预测；由统一复现入口集中评测")
    parser.add_argument("--full", action="store_true", help="运行带 ICEBERG 迭代优化的完整 FRIGID")
    parser.add_argument(
        "--num-rounds", type=int, default=PAPER_NUM_ROUNDS,
        help="论文设置固定为 11 轮（首轮生成 + 10 轮优化）",
    )
    parser.add_argument("--iceberg-batch-size", type=int, default=128)
    parser.add_argument(
        "--samples-per-gpu",
        type=int,
        default=16,
        help="完整 FRIGID 每张 GPU 一批处理的谱图数，用于合并 ICEBERG 推理",
    )
    parser.add_argument(
        "--iceberg-model-batch-size",
        type=int,
        default=0,
        help="ICEBERG 前向 batch；0 时按每卡空闲显存自动选 64/128/256/512",
    )
    parser.add_argument("--runtime-ready", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--distributed-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (
        args.top_k < 1
        or args.num_rounds < 1
        or args.iceberg_batch_size < 64
        or args.samples_per_gpu < 1
        or args.iceberg_model_batch_size < 0
    ):
        raise ValueError(
            "--top-k、--num-rounds、--samples-per-gpu 和 "
            "--iceberg-model-batch-size 不能小于零；--iceberg-batch-size 至少为 64"
        )
    if args.full and args.num_rounds != PAPER_NUM_ROUNDS:
        raise ValueError(
            f"严格复现论文配置时 --num-rounds 必须为 {PAPER_NUM_ROUNDS}，"
            "即首轮生成加 10 轮优化"
        )
    if args.full and args.iceberg_batch_size != PAPER_GENERATIONS_PER_ROUND:
        raise ValueError(
            f"严格复现论文配置时每轮生成数固定为 {PAPER_GENERATIONS_PER_ROUND}"
        )

    runtime_ready = ensure_frigid_runtime(args.full, "--runtime-ready")
    if not runtime_ready:
        return 0

    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    if args.dlm_checkpoint is not None:
        args.dlm_checkpoint = args.dlm_checkpoint.resolve()
    if not args.distributed_worker:
        prepare_assets(
            args.full,
            mist_only=args.fingerprints_only or args.dlm_checkpoint is not None,
        )
    if not args.input.is_file():
        raise FileNotFoundError(
            f"找不到 NIST20 模型输入：{args.input}。请先运行 src/data_processing/prepare_nist20.py；"
            "frigid.py 只负责模型资源准备和推理。"
        )
    truth_path = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "ground_truth.jsonl"
    if not args.fingerprints_only and not args.skip_evaluation and not truth_path.is_file():
        raise FileNotFoundError(f"缺少统一评测真值：{truth_path}；请先运行 src/data_processing/prepare_nist20.py。")

    mist_path = args.checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"
    dlm_path = args.dlm_checkpoint or (
        args.checkpoint_dir / "frigid_pretrained_checkpoints" / "DLM.ckpt"
    )
    required_paths = (mist_path,) if args.fingerprints_only else (mist_path, dlm_path)
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(f"缺少 FRIGID-base 权重：{path}")
    if args.fingerprints_only:
        export_mist_fingerprints(args.input, args.output, args.checkpoint_dir)
        print(f"MIST 指纹矩阵已保存：{args.output}", flush=True)
        return 0
    if args.full:
        iceberg_dir = args.checkpoint_dir / "frigid_pretrained_checkpoints" / "checkpoints" / "iceberg"
        generator_path = iceberg_dir / "iceberg_msg_model1.ckpt"
        intensity_path = iceberg_dir / "iceberg_msg_model2.ckpt"
        for path in (generator_path, intensity_path):
            if not path.is_file():
                raise FileNotFoundError(f"缺少完整 FRIGID 的 ICEBERG 权重：{path}")

    checkpoint_paths = (mist_path, dlm_path)
    if args.full:
        checkpoint_paths += (generator_path, intensity_path)
    work_dir = resume_directory(args, checkpoint_paths)
    _migrate_legacy_frigid_artifacts(args, work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if args.output.is_file() and args.output.stat().st_size:
        try:
            validate_predictions(args.input, args.output, args.top_k)
        except (OSError, ValueError):
            pass
        else:
            print(f"复用已完成的 FRIGID 预测：{args.output}", flush=True)
            if not args.skip_evaluation:
                evaluate_available_predictions(ROOT, "FRIGID", args.output)
            return 0
    if not args.distributed_worker:
        os.environ["FRIGID_RUN_ID"] = str(time.time_ns())
    run_id = os.environ.get("FRIGID_RUN_ID", "single-process")
    total_samples = int(os.environ.get("FRIGID_TOTAL_SAMPLES", "0"))
    if not total_samples:
        total_samples = sum(1 for _ in read_jsonl(args.input))
    if not args.distributed_worker:
        os.environ["FRIGID_TOTAL_SAMPLES"] = str(total_samples)
        print(
            f"FRIGID 推理：{total_samples:,} 条谱图，ICEBERG {args.num_rounds} 轮（若启用）；"
            f"每卡谱图批次 {args.samples_per_gpu}，ICEBERG 分子 batch "
            f"{'自动' if args.iceberg_model_batch_size == 0 else args.iceberg_model_batch_size}；"
            f"逐条保存结果到 {work_dir}。",
            flush=True,
        )

    import torch
    gpu_ids = visible_gpu_ids(torch)
    if len(gpu_ids) > 1 and not args.distributed_worker:
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1", 0))
            master_port = port_socket.getsockname()[1]
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        spawn_started = time.perf_counter()
        progress_path = args.output.with_name(f"{args.output.stem}.progress.json")
        progress_dir = work_dir / "progress"

        def publish_spawn_status(status: str) -> None:
            states = []
            for worker_rank in range(len(gpu_ids)):
                try:
                    state = json.loads(
                        (progress_dir / f"rank_{worker_rank}.json").read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    continue
                if state.get("run_id") == run_id:
                    states.append(state)
            resumed_completed = _count_saved_predictions(work_dir, args.top_k)
            done = max(
                resumed_completed,
                min(total_samples, sum(int(state.get("completed", 0)) for state in states)),
            )
            elapsed = time.perf_counter() - spawn_started
            _write_json_atomic(progress_path, {
                "model": "FRIGID", "run_id": run_id, "status": status,
                "completed": done, "total": total_samples,
                "percent": round(100 * done / total_samples, 4) if total_samples else 100.0,
                "elapsed_seconds": round(elapsed, 2), "eta_seconds": None,
                "resumed_completed": resumed_completed,
                "active": [
                    {
                        "rank": state["rank"],
                        "sample_id": state.get("current_sample_id"),
                        "sample_ids": state.get("current_sample_ids", []),
                        "round": state.get("current_round"),
                    }
                    for state in states if state.get("current_sample_id")
                ],
                "partial_dir": str(work_dir),
            })

        print(
            f"FRIGID 推理使用全部 {len(gpu_ids)} 张 GPU：" + ", ".join(gpu_ids),
            flush=True,
        )
        try:
            torch.multiprocessing.spawn(
                _distributed_entry,
                args=(len(gpu_ids), list(sys.argv[1:] if argv is None else argv)),
                nprocs=len(gpu_ids),
                join=True,
            )
        except KeyboardInterrupt:
            publish_spawn_status("interrupted")
            raise
        except BaseException:
            publish_spawn_status("failed")
            raise
        return 0

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
    native = load_native_code(args.full)
    np, torch = native["np"], native["torch"]
    if args.full:
        configure_msg_iceberg_profile(native)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device("cuda", local_rank) if distributed else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    encoder = native["load_mist_checkpoint"](mist_path, device=device)
    sampler = native["Sampler"](str(dlm_path))
    iceberg_sampler = None
    if args.full:
        iceberg_model_batch_size, available_gib = select_iceberg_batch_size(
            torch, device, args.iceberg_model_batch_size
        )
        if rank == 0:
            memory_label = (
                f"（当前空闲 {available_gib:.1f} GiB）" if available_gib is not None else ""
            )
            print(
                f"FRIGID ICEBERG 分子 batch={iceberg_model_batch_size}{memory_label}",
                flush=True,
            )
        iceberg_results_dir = args.output.parent / "frigid_iceberg_cache"
        if distributed:
            iceberg_results_dir = iceberg_results_dir / f"rank_{rank}"
        iceberg_results_dir.mkdir(parents=True, exist_ok=True)
        iceberg_gpu_ids = (
            [gpu_ids[local_rank if distributed else 0]]
            if torch.cuda.is_available() and gpu_ids else []
        )
        iceberg_sampler = native["IcebergSampler"](
            sampler=sampler,
            iceberg_config=native["IcebergConfig"](
                gen_ckpt=str(generator_path), inten_ckpt=str(intensity_path),
                python_path=sys.executable,
                cuda_devices=iceberg_gpu_ids, batch_size=iceberg_model_batch_size,
                # Each outer FRIGID rank already owns exactly one GPU. Run
                # ICEBERG batches in its child process directly instead of
                # spawning another GPU worker for the same device.
                num_gpu_workers=0, num_cpu_workers=8,
            ),
            scaling_config=native["ScalingConfig"](
                batch_size=PAPER_GENERATIONS_PER_ROUND,
                num_unique_to_refine=PAPER_UNIQUE_CANDIDATES,
                masks_per_molecule=PAPER_MASKS_PER_CANDIDATE,
                num_rounds=PAPER_NUM_ROUNDS,
                mask_prob=PAPER_MASK_PROBABILITY,
                top_k_halluc_peaks=PAPER_TOP_HALLUCINATED_PEAKS,
                collision_energies=list(PAPER_COLLISION_ENERGIES),
                softmax_temp=1.0, randomness=10.0, nce=True,
            ),
            results_dir=str(iceberg_results_dir),
            incl_unknown_instrument=False,
        )

    # The original PeakFormula featurizer needs an annotation source. Keep it in
    # memory so the adapter never has to create a fake molecule/SMILES label.
    class InputPeakFormula(native["PeakFormula"]):
        def __init__(self, *init_args, **init_kwargs):
            super().__init__(*init_args, **init_kwargs)
            self.annotations_by_name = {}

        def _get_peak_dict(self, spec):
            tree = self.annotations_by_name[spec.get_spec_name()]
            table = tree["output_tbl"]
            return {
                "frags": [] if table is None else table["formula"],
                "intens": [] if table is None else table["ms2_inten"],
                "ions": [] if table is None else table["ions"],
                "root_form": tree["cand_form"],
                "root_ion": tree["cand_ion"],
            }

    with tempfile.TemporaryDirectory() as empty_dir:
        iceberg_bootstrap_dir = (
            prepare_iceberg_child_bootstrap(Path(empty_dir)) if args.full else None
        )
        featurizer = InputPeakFormula(
            subform_folder=empty_dir,
            cls_type="ms1",
            inten_transform="float",
            max_peaks=10,
            cache_featurizers=False,
        )

        world_size = torch.distributed.get_world_size() if distributed else 1
        rank_partial_path = work_dir / f"rank_{rank}.jsonl"
        rank_inflight_path = work_dir / f"rank_{rank}.inflight.json"
        saved_records: dict[str, dict] = {}
        for partial_path in sorted(work_dir.glob("rank_*.jsonl")):
            for saved in _read_partial_jsonl(
                partial_path, truncate_tail=partial_path == rank_partial_path
            ):
                if _valid_partial_prediction(saved, args.top_k):
                    saved_records.setdefault(saved["sample_id"], saved)
        completed_ids = set(saved_records)
        local_total = max(0, (total_samples - rank + world_size - 1) // world_size)
        completed = sum(
            1 for saved in saved_records.values()
            if isinstance(saved.get("_order"), int)
            and saved["_order"] % world_size == rank
        )
        rank_initial_completed = completed
        initial_completed = len(completed_ids)
        progress_dir = work_dir / "progress"
        progress_dir.mkdir(parents=True, exist_ok=True)
        rank_progress_path = progress_dir / f"rank_{rank}.json"
        global_progress_path = args.output.with_name(f"{args.output.stem}.progress.json")
        run_started = time.perf_counter()
        progress_state = {
            "current_sample_id": None,
            "current_sample_ids": [],
            "current_round": None,
        }

        def save_rank_progress(status: str = "running") -> None:
            _write_json_atomic(rank_progress_path, {
                "run_id": run_id,
                "rank": rank,
                "status": status,
                "completed": completed,
                "total": local_total,
                "resumed_completed": rank_initial_completed,
                "current_sample_id": progress_state["current_sample_id"],
                "current_sample_ids": progress_state["current_sample_ids"],
                "current_round": progress_state["current_round"],
                "intermediate_file": (
                    str(rank_inflight_path) if rank_inflight_path.is_file() else None
                ),
                "updated_at": time.time(),
            })

        def publish_global_status(status: str, states: list[dict] | None = None) -> None:
            if states is None:
                states = []
                for worker_rank in range(world_size):
                    try:
                        state = json.loads(
                            (progress_dir / f"rank_{worker_rank}.json").read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError):
                        continue
                    if state.get("run_id") == run_id:
                        states.append(state)
            done = max(
                initial_completed,
                min(total_samples, sum(int(state.get("completed", 0)) for state in states)),
            )
            elapsed = time.perf_counter() - run_started
            _write_json_atomic(global_progress_path, {
                "model": "FRIGID", "run_id": run_id, "status": status,
                "completed": done, "total": total_samples,
                "percent": round(100 * done / total_samples, 4) if total_samples else 100.0,
                "elapsed_seconds": round(elapsed, 2), "eta_seconds": None,
                "resumed_completed": initial_completed,
                "active": [
                    {
                        "rank": state["rank"],
                        "sample_id": state.get("current_sample_id"),
                        "sample_ids": state.get("current_sample_ids", []),
                        "round": state.get("current_round"),
                        "intermediate_file": state.get("intermediate_file"),
                    }
                    for state in states if state.get("current_sample_id")
                ],
                "partial_dir": str(work_dir),
            })

        save_rank_progress()
        monitor_stop = threading.Event()
        monitor_thread = None
        if rank == 0:
            monitor_stream = sys.stdout

            def monitor_progress() -> None:
                next_report = time.monotonic() + 15
                while not monitor_stop.wait(1):
                    states = []
                    for worker_rank in range(world_size):
                        try:
                            state = json.loads(
                                (progress_dir / f"rank_{worker_rank}.json").read_text(encoding="utf-8")
                            )
                        except (OSError, json.JSONDecodeError):
                            continue
                        if state.get("run_id") == run_id:
                            states.append(state)
                    failures = [
                        state for state in states
                        if state.get("status") in {"failed", "interrupted"}
                    ]
                    if failures:
                        status = "interrupted" if any(
                            state.get("status") == "interrupted" for state in failures
                        ) else "failed"
                        publish_global_status(status, states)
                        failed_done = max(
                            initial_completed,
                            sum(int(state.get("completed", 0)) for state in states),
                        )
                        monitor_stream.write(
                            f"FRIGID {status}，已完成 {failed_done:,}/{total_samples:,} 条。\n"
                        )
                        monitor_stream.flush()
                        return
                    if time.monotonic() < next_report:
                        continue
                    done = max(
                        initial_completed,
                        min(total_samples, sum(int(state.get("completed", 0)) for state in states)),
                    )
                    elapsed = time.perf_counter() - run_started
                    newly_completed = max(0, done - initial_completed)
                    eta = (
                        elapsed * (total_samples - done) / newly_completed
                        if newly_completed else None
                    )
                    active = [
                        state for state in states
                        if state.get("status") == "running" and state.get("current_sample_id")
                    ]
                    def format_active(state):
                        sample_ids = state.get("current_sample_ids") or [state.get("current_sample_id")]
                        sample_ids = [sample_id for sample_id in sample_ids if sample_id]
                        label = ",".join(sample_ids[:2])
                        if len(sample_ids) > 2:
                            label += f"+{len(sample_ids) - 2}条"
                        label = f"r{state['rank']}:{label}" if label else f"r{state['rank']}"
                        if state.get("current_round"):
                            label += f" round {state['current_round']}"
                        return label

                    active_label = ", ".join(format_active(state) for state in active[:3]) or "等待 worker"
                    eta_label = f"{eta / 3600:.1f}h" if eta is not None else "估算中"
                    payload = {
                        "model": "FRIGID",
                        "run_id": run_id,
                        "status": "running",
                        "completed": done,
                        "total": total_samples,
                        "resumed_completed": initial_completed,
                        "percent": round(100 * done / total_samples, 4) if total_samples else 100.0,
                        "elapsed_seconds": round(elapsed, 2),
                        "eta_seconds": round(eta, 2) if eta is not None else None,
                        "active": active,
                        "partial_dir": str(work_dir),
                    }
                    _write_json_atomic(global_progress_path, payload)
                    monitor_stream.write(
                        f"FRIGID 进度 {done:,}/{total_samples:,} "
                        f"({100 * done / total_samples:.1f}%) | 已用 {elapsed / 3600:.1f}h "
                        f"| 剩余 {eta_label} | {active_label}\n"
                    )
                    monitor_stream.flush()
                    next_report = time.monotonic() + 15

            monitor_thread = threading.Thread(target=monitor_progress, daemon=True)
            monitor_thread.start()

        def process_prediction_batch(batch_rows: list[tuple[int, dict]]) -> list[dict]:
            output_by_order: dict[int, dict] = {}
            prepared: list[dict] = []
            sample_ids = [row["sample_id"] for _, row in batch_rows]
            if args.full:
                _write_json_atomic(rank_inflight_path, {
                    "model": "FRIGID",
                    "rank": rank,
                    "status": "intermediate",
                    "current_round": f"0/{PAPER_NUM_ROUNDS}",
                    "updated_at": time.time(),
                    "sample_ids": sample_ids,
                    "records": [
                        {"sample_id": sample_id, "candidates": [], "status": "in_progress"}
                        for sample_id in sample_ids
                    ],
                    "note": "中间候选；完整结果仍以 rank_*.jsonl 中已完成的记录为准",
                })
            progress_state["current_sample_ids"] = sample_ids
            progress_state["current_sample_id"] = sample_ids[0] if sample_ids else None
            progress_state["current_round"] = "准备批次"
            save_rank_progress()

            def record_status(item: dict, status: str) -> None:
                output_by_order[item["_order"]] = {
                    "_order": item["_order"],
                    "sample_id": item["sample_id"],
                    "candidates": [],
                    "inference_seconds": time.perf_counter() - item["started"],
                    "status": status,
                }

            for input_index, row in batch_rows:
                sample_id = row["sample_id"]
                item = {
                    "_order": input_index,
                    "sample_id": sample_id,
                    "row": row,
                    "started": time.perf_counter(),
                }
                formula = row.get("formula")
                ion = native["ion_remap"].get(row.get("precursor_type"), row.get("precursor_type"))
                if not isinstance(formula, str) or not formula:
                    record_status(item, "missing_formula")
                    continue
                if ion not in native["ION_LST"]:
                    record_status(item, "unsupported_adduct")
                    continue

                matches = re.findall(r"([A-Z][a-z]*)([0-9]*)", formula)
                reconstructed = "".join(element + amount for element, amount in matches)
                if reconstructed != formula or any(
                    element not in native["VALID_ELEMENTS"] for element, _ in matches
                ):
                    record_status(item, "unsupported_formula")
                    continue
                if math.prod(
                    int(amount) + 1 if amount else 2 for _, amount in matches
                ) > MAX_SUBFORMULA_COMBINATIONS:
                    record_status(item, "subformula_space_too_large")
                    continue

                peaks = row.get("peaks")
                if not isinstance(peaks, list) or not peaks:
                    record_status(item, "missing_peaks")
                    continue
                peak_array = np.asarray(peaks, dtype=float)
                if peak_array.ndim != 2 or peak_array.shape[1] != 2:
                    raise ValueError(f"{sample_id} 的峰格式错误")
                if float(peak_array[:, 1].max()) <= 0:
                    record_status(item, "zero_intensity")
                    continue

                precursor_mz = row.get("precursor_mz")
                metadata = {}
                if isinstance(precursor_mz, (int, float)) and precursor_mz > 0:
                    metadata["parentmass"] = precursor_mz
                    if not np.any(
                        (peak_array[:, 0] <= precursor_mz + 1)
                        & (peak_array[:, 1] > 0)
                    ):
                        record_status(item, "no_usable_peaks")
                        continue
                peak_array = native["process_spec_file"](
                    metadata, [("collision", peak_array)]
                )
                if peak_array is None or len(peak_array) == 0:
                    record_status(item, "no_usable_peaks")
                    continue

                annotation = native["assign_subforms"](
                    formula, peak_array, ion, mass_diff_thresh=15
                )
                spectrum = native["Spectra"](
                    spectra_name=sample_id,
                    spectra_formula=formula,
                    instrument=str(row.get("instrument_type") or ""),
                )
                item.update({
                    "formula": formula,
                    "ion": ion,
                    "peaks": peaks,
                    "annotation": annotation,
                    "spectrum": spectrum,
                })
                prepared.append(item)

            if prepared:
                featurizer.annotations_by_name = {
                    item["sample_id"]: item["annotation"] for item in prepared
                }
                featurized = [featurizer.featurize(item["spectrum"]) for item in prepared]
                mist_batch = featurizer.collate_fn(featurized)
                mist_batch = {
                    key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in mist_batch.items()
                }
                with torch.inference_mode():
                    probabilities, _ = encoder(mist_batch)
                probability_rows = probabilities.cpu().numpy()
                if len(probability_rows) != len(prepared):
                    raise RuntimeError(
                        f"MIST 批量输出数量不符：输入 {len(prepared)}，"
                        f"输出 {len(probability_rows)}"
                    )
                for item, probability_row in zip(prepared, probability_rows):
                    item["predicted_fp"] = native["binarize_fingerprint"](
                        probability_row, PAPER_MSG_FINGERPRINT_THRESHOLD
                    )
                    item["normalized_formula"] = native["normalize_formula"](item["formula"])
                featurizer.annotations_by_name.clear()

            if args.full:
                iceberg_items = []
                for item in prepared:
                    row = item["row"]
                    precursor_mz = row.get("precursor_mz")
                    energy = str(row.get("collision_energy") or "")
                    match = re.search(r"NCE\s*=\s*(\d+(?:\.\d+)?)", energy, re.I)
                    instrument = iceberg_instrument(
                        row.get("instrument_type"), native["normalize_instrument_type"]
                    )
                    if instrument is None:
                        record_status(item, "unsupported_iceberg_instrument")
                        continue
                    if not isinstance(precursor_mz, (float, int)) or precursor_mz <= 0 or not match:
                        record_status(item, "missing_precursor_or_nce_for_iceberg")
                        continue

                    spec_path = Path(empty_dir) / f"iceberg_input_{rank}_{item['_order']}.ms"
                    lines = [f"#parentmass {precursor_mz}", "", f">collision {match.group(1)}"]
                    lines.extend(f"{mz} {inten}" for mz, inten in item["peaks"])
                    spec_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    try:
                        real_specs = native["load_real_spec"](
                            str(spec_path), real_spec_type="ms", nce=True
                        )
                    finally:
                        spec_path.unlink(missing_ok=True)
                    item.update({"real_specs": real_specs, "instrument": instrument})
                    iceberg_items.append(item)

                if iceberg_items:
                    test_samples = [
                        {
                            "name": item["sample_id"],
                            "real_specs": item["real_specs"],
                            "target_fp": item["predicted_fp"],
                            "target_formula": item["normalized_formula"],
                            "instrument": item["instrument"],
                            "ionization": item["ion"],
                        }
                        for item in iceberg_items
                    ]

                    def report_round(current: int, rounds: int) -> None:
                        progress_state["current_round"] = f"{current}/{rounds}"
                        save_rank_progress()

                    def checkpoint_round(
                        round_index: int, states: list[dict], _timing: dict
                    ) -> None:
                        current_round = round_index + 1
                        progress_state["current_round"] = (
                            f"{current_round}/{PAPER_NUM_ROUNDS}"
                        )
                        _write_json_atomic(rank_inflight_path, {
                            "model": "FRIGID",
                            "rank": rank,
                            "status": "intermediate",
                            "current_round": progress_state["current_round"],
                            "updated_at": time.time(),
                            "sample_ids": sample_ids,
                            "records": [
                                {
                                    "sample_id": state["name"],
                                    "candidates": state["ranked_smiles"][:args.top_k],
                                    "status": "intermediate",
                                }
                                for state in states
                            ],
                            "note": "中间候选；完整结果仍以 rank_*.jsonl 中已完成的记录为准",
                        })
                        save_rank_progress()

                    native_output = QuietIcebergOutput(report_round)
                    iceberg_module = native["iceberg_elucidation_module"]
                    original_subprocess = iceberg_module.subprocess
                    original_run = subprocess.run

                    def quiet_run(*command_args, **command_kwargs):
                        command_kwargs.setdefault("stdout", subprocess.DEVNULL)
                        child_env = dict(command_kwargs.get("env") or os.environ)
                        child_env["ICEBERG_INSTRUMENT_PROFILE"] = "msg"
                        child_paths = [
                            str(iceberg_bootstrap_dir),
                            str(FRIGID / "ms-pred" / "src"),
                            str(FRIGID / "src"),
                        ]
                        existing_path = child_env.get("PYTHONPATH")
                        if existing_path:
                            child_paths.append(existing_path)
                        child_env["PYTHONPATH"] = os.pathsep.join(child_paths)
                        command_kwargs["env"] = child_env
                        # Keep the console quiet, but retain a bounded stderr tail
                        # so the sampler can recognize and recover from CUDA OOM.
                        with tempfile.TemporaryFile(mode="w+b") as child_stderr:
                            command_kwargs["stderr"] = child_stderr
                            try:
                                return original_run(*command_args, **command_kwargs)
                            except subprocess.CalledProcessError as exc:
                                child_stderr.seek(0, os.SEEK_END)
                                size = child_stderr.tell()
                                child_stderr.seek(max(0, size - 16_384))
                                detail = child_stderr.read().decode("utf-8", errors="replace")
                                if "out of memory" in detail.lower():
                                    raise RuntimeError(
                                        "FRIGID_ICEBERG_CUDA_OOM: " + detail[-4000:]
                                    ) from exc
                                raise RuntimeError(
                                    "FRIGID_ICEBERG_SUBPROCESS_FAILED: " + detail[-4000:]
                                ) from exc

                    try:
                        iceberg_module.subprocess = SimpleNamespace(run=quiet_run)
                        with contextlib.redirect_stdout(native_output), contextlib.redirect_stderr(native_output):
                            scaling_results = iceberg_sampler.run_scaling_all_samples(
                                test_samples,
                                round_callback=checkpoint_round,
                            )
                    except Exception:
                        native_output.finish()
                        detail = " | ".join(native_output.warnings[-3:])
                        if detail:
                            print(
                                f"FRIGID ICEBERG 批次警告 {sample_ids[:2]}: {detail[:1000]}",
                                flush=True,
                            )
                        raise
                    else:
                        native_output.finish()
                    finally:
                        iceberg_module.subprocess = original_subprocess
                        iceberg_sampler.clear_prediction_cache()

                    scaling_by_name = {
                        result["name"]: result for result in scaling_results
                    }
                    missing_results = [
                        item["sample_id"] for item in iceberg_items
                        if item["sample_id"] not in scaling_by_name
                    ]
                    if missing_results:
                        raise RuntimeError(
                            f"ICEBERG 批处理缺少结果：{missing_results[:5]}"
                        )
                    for item in iceberg_items:
                        result = scaling_by_name[item["sample_id"]]
                        output_by_order[item["_order"]] = {
                            "_order": item["_order"],
                            "sample_id": item["sample_id"],
                            "candidates": result["generated_smiles"][: args.top_k],
                            "inference_seconds": time.perf_counter() - item["started"],
                        }
            else:
                for item in prepared:
                    (
                        matched_smiles,
                        matched_similarities,
                        _,
                        _,
                        _,
                        _,
                        last_valid,
                        _,
                    ) = native["generate_with_formula_filter"](
                        sampler=sampler,
                        fingerprint_array=item["predicted_fp"],
                        target_formula=item["normalized_formula"],
                        target_smiles="",
                        n_required=args.top_k,
                        max_attempts=100,
                        batch_size=16,
                        softmax_temp=1.0,
                        randomness=10.0,
                        fp_bits=4096,
                        fp_radius=2,
                    )
                    grouped = defaultdict(list)
                    for smiles, similarity in zip(matched_smiles, matched_similarities):
                        grouped[smiles].append(similarity)
                    predictions = []
                    for smiles, scores in grouped.items():
                        entry = native["build_prediction_entry"](
                            smiles, float(np.mean(scores)), len(scores), "formula", 4096, 2
                        )
                        if entry:
                            predictions.append(entry)
                    predictions.sort(
                        key=lambda entry: (entry["frequency"], entry["similarity"]),
                        reverse=True,
                    )
                    if not predictions and last_valid:
                        fingerprint = native["compute_morgan_fingerprint"](last_valid, 4096, 2)
                        similarity = (
                            native["compute_tanimoto_similarity"](
                                item["predicted_fp"], fingerprint
                            ) if fingerprint is not None else 0.0
                        )
                        fallback = native["build_prediction_entry"](
                            last_valid, similarity, 1, "fallback", 4096, 2
                        )
                        if fallback:
                            predictions.append(fallback)
                    output_by_order[item["_order"]] = {
                        "_order": item["_order"],
                        "sample_id": item["sample_id"],
                        "candidates": [
                            entry["smiles"] for entry in predictions[: args.top_k]
                        ],
                        "inference_seconds": time.perf_counter() - item["started"],
                    }

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return [output_by_order[index] for index, _ in batch_rows]

        def predict_rows():
            batch_rows: list[tuple[int, dict]] = []
            rows_per_batch = args.samples_per_gpu if args.full else 1
            for input_index, row in enumerate(read_jsonl(args.input)):
                if distributed and input_index % torch.distributed.get_world_size() != rank:
                    continue
                if row["sample_id"] in completed_ids:
                    continue
                batch_rows.append((input_index, row))
                if len(batch_rows) < rows_per_batch:
                    continue
                yield from yield_batch_predictions(batch_rows)
                batch_rows = []
            if batch_rows:
                yield from yield_batch_predictions(batch_rows)

        def yield_batch_predictions(batch_rows: list[tuple[int, dict]]):
            predictions = process_prediction_batch(batch_rows)
            for offset, prediction in enumerate(predictions):
                remaining_ids = [
                    record["sample_id"] for record in predictions[offset:]
                ]
                progress_state["current_sample_ids"] = remaining_ids
                progress_state["current_sample_id"] = remaining_ids[0] if remaining_ids else None
                progress_state["current_round"] = None
                save_rank_progress()
                yield prediction
            if args.full:
                rank_inflight_path.unlink(missing_ok=True)

        def public_predictions(records):
            for record in records:
                record.pop("_order", None)
                yield record

        def persist_rank_predictions() -> None:
            nonlocal completed
            rank_partial_path.parent.mkdir(parents=True, exist_ok=True)
            with rank_partial_path.open("a", encoding="utf-8", newline="\n") as target:
                for record in predict_rows():
                    target.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    target.flush()
                    completed += 1
                    completed_ids.add(record["sample_id"])
                    progress_state["current_sample_id"] = None
                    progress_state["current_sample_ids"] = []
                    progress_state["current_round"] = None
                    save_rank_progress()

        try:
            persist_rank_predictions()
        except BaseException:
            status = "interrupted" if isinstance(sys.exc_info()[1], KeyboardInterrupt) else "failed"
            save_rank_progress(status)
            if rank == 0:
                monitor_stop.set()
                if monitor_thread is not None:
                    monitor_thread.join(timeout=5)
                publish_global_status(status)
            raise
        rank_inflight_path.unlink(missing_ok=True)
        save_rank_progress("completed")

        if distributed:
            torch.distributed.barrier()
        monitor_stop.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=5)
        merge_error = None
        if rank == 0:
            try:
                merged_by_id: dict[str, dict] = {}
                for source_path in sorted(work_dir.glob("rank_*.jsonl")):
                    for record in _read_partial_jsonl(source_path):
                        if _valid_partial_prediction(record, args.top_k):
                            merged_by_id.setdefault(record["sample_id"], record)
                expected_ids = [row["sample_id"] for row in read_jsonl(args.input)]
                missing = [sample_id for sample_id in expected_ids if sample_id not in merged_by_id]
                if missing:
                    raise RuntimeError(
                        f"FRIGID 中间结果尚未完成：{len(missing):,}/{total_samples:,} 条缺失；"
                        f"可直接重跑以续接，结果片段保存在 {work_dir}"
                    )
                merged = [merged_by_id[sample_id] for sample_id in expected_ids]
                for index, record in enumerate(merged):
                    if record.get("_order") != index:
                        raise RuntimeError(
                            f"FRIGID 中间结果顺序校验失败：{record.get('sample_id')} 的行号不匹配"
                        )
                write_jsonl_atomic(args.output, public_predictions(merged), flush_every=1000)
                elapsed = time.perf_counter() - run_started
                _write_json_atomic(global_progress_path, {
                    "model": "FRIGID", "run_id": run_id, "status": "completed",
                    "completed": total_samples, "total": total_samples, "percent": 100.0,
                    "elapsed_seconds": round(elapsed, 2), "eta_seconds": 0,
                    "partial_dir": str(work_dir),
                })
                print(f"FRIGID 预测完成：{total_samples:,} 条，结果：{args.output}", flush=True)
            except Exception as exc:
                merge_error = f"{type(exc).__name__}: {exc}"
        if distributed:
            merge_status = [merge_error]
            torch.distributed.broadcast_object_list(merge_status, src=0)
            if merge_status[0]:
                raise RuntimeError(f"FRIGID 预测合并失败：{merge_status[0]}")
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
    if not args.skip_evaluation and (not distributed or rank == 0):
        evaluate_available_predictions(ROOT, "FRIGID", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
