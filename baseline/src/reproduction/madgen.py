#!/usr/bin/env python3
"""Train NIST20 MADGEN generators and run their scaffold-conditioned inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from common import (
    ensure_conda_runtime,
    ensure_download,
    evaluate_available_predictions,
    read_jsonl,
    write_jsonl_atomic,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MSMS_DATA_ROOT", ROOT / "data"))
DEFAULT_INPUT = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
DEFAULT_OUTPUT = DATA_ROOT / "Results" / "NIST20_baselines" / "predictions" / "madgen" / "madgen.jsonl"
DEFAULT_CHECKPOINT_DIR = ROOT / "baselines" / "MADGEN" / "checkpoints"
PREPARED_DIR = Path(os.environ.get("MSMS_PREPARED_DIR", DATA_ROOT / "Processed data" / "NIST20_reproduction"))
SPLIT_DIR = Path(os.environ.get("MSMS_SPLIT_DIR", DATA_ROOT / "Processed data" / "NIST20_json_split_seed42"))
MADGEN_RESULTS_DIR = Path(os.environ.get("MSMS_MADGEN_RESULTS_DIR", DATA_ROOT / "Results" / "NIST20_baselines" / "MADGEN"))
DEFAULT_RETRIEVER_DIR = MADGEN_RESULTS_DIR / "retriever"
MADGEN_GENERATOR_DIR = MADGEN_RESULTS_DIR / "generator"
MADGEN_GENERATOR_DATA_DIR = MADGEN_RESULTS_DIR / "generator_data"
TRAIN_CACHE = PREPARED_DIR / "madgen_train_spectra.jsonl"
TRAIN_CACHE_META = PREPARED_DIR / "madgen_train_spectra.meta.json"
RETRIEVER_CONFIG = ROOT / "baselines" / "MADGEN" / "scaffold_retrieval" / "params_msg.yaml"
TRAIN_CACHE_VERSION = 3
RETRIEVER_VERSION = 5
GENERATOR_DATA_VERSION = 4
MADGEN_GENERATOR_EPOCHS = 20
MADGEN_TERMINAL_PROGRESS_MARKERS = (
    "读取 NIST20 train split",
    "生成 MADGEN train 缓存",
    "读取 NIST20 ",
    "构建 MADGEN ",
    "读取 MADGEN 训练谱图",
    "统计 train 数据",
    "统计 val 数据",
    "MADGEN seed ",
    "Epoch ",
)


class _ConsoleLogStream:
    """Persist detailed output while keeping only progress and status on screen."""

    def __init__(self, terminal, log_file, *, show_status: bool, is_stderr: bool):
        self.terminal = terminal
        self.log_file = log_file
        self.show_status = show_status
        self.is_stderr = is_stderr
        self.in_traceback = False
        self.pending = ""
        self.last_progress_render = 0.0

    def write(self, text):
        if not text:
            return 0
        self.log_file.write(text)
        self.pending += text
        while True:
            separators = [pos for pos in (self.pending.find("\n"), self.pending.find("\r")) if pos >= 0]
            if not separators:
                break
            end = min(separators)
            delimiter = self.pending[end]
            line = self.pending[:end]
            rendered = line + delimiter
            self.pending = self.pending[end + 1:]
            if not self.show_status:
                continue
            is_progress = delimiter == "\r" and any(
                marker in line for marker in MADGEN_TERMINAL_PROGRESS_MARKERS
            )
            if is_progress:
                now = time.monotonic()
                if now - self.last_progress_render >= 10 or "100%" in line:
                    self.terminal.write(rendered)
                    self.terminal.flush()
                    self.last_progress_render = now
                continue
            if delimiter == "\r":
                continue
            if self.is_stderr:
                if "Traceback (most recent call last)" in line:
                    self.in_traceback = True
                if self.in_traceback or any(
                    marker in line for marker in ("Error:", "Exception:", "RuntimeError:")
                ):
                    self.terminal.write(rendered)
                    self.terminal.flush()
                    if self.in_traceback and not line.strip():
                        self.in_traceback = False
                elif (
                    "train_contr_loss" in line
                    or "Resuming contrastive training at epoch" in line
                    or "Starting Contrastive Training" in line
                ):
                    self.terminal.write(rendered)
                    self.terminal.flush()
            elif any(
                marker in line
                for marker in (
                    "MADGEN 详细日志：", "MADGEN 环境已准备", "MADGEN：训练",
                    "MADGEN：共享", "MADGEN generator seed", "MADGEN 进度：",
                    "MADGEN NIST20 retriever", "MADGEN NIST20 generator seed",
                    "MADGEN 恢复中间结果：", "MADGEN DDP 中间结果：",
                    "MADGEN 推理批次：",
                    "复用 MADGEN",
                    "错误：", "Traceback",
                )
            ):
                self.terminal.write(rendered)
                self.terminal.flush()
        return len(text)

    def flush(self):
        self.log_file.flush()
        self.terminal.flush()

    def isatty(self):
        return self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()

    @property
    def encoding(self):
        return self.terminal.encoding


def _install_madgen_logging(args) -> Path:
    log_path = os.environ.get("MADGEN_LOG_FILE")
    if not log_path:
        mode = "prepare" if args.prepare_only else f"seed_{args.seed}"
        log_dir = MADGEN_RESULTS_DIR / "logs" / "adapter"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = str(
            log_dir / f"{mode}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"
        )
        os.environ["MADGEN_LOG_FILE"] = log_path
    path = Path(log_path)
    rank = os.environ.get("RANK")
    if rank is not None and not os.environ.get("MADGEN_LOG_RANKED"):
        path = path.with_name(f"{path.stem}.rank{rank}{path.suffix}")
        os.environ["MADGEN_LOG_RANKED"] = "1"
    path.parent.mkdir(parents=True, exist_ok=True)
    log_file = path.open("a", encoding="utf-8", buffering=1)
    show_status = os.environ.get("RANK", "0") == "0"
    sys.stdout = _ConsoleLogStream(
        sys.stdout, log_file, show_status=show_status, is_stderr=False
    )
    sys.stderr = _ConsoleLogStream(
        sys.stderr, log_file, show_status=show_status, is_stderr=True
    )
    print(f"MADGEN 详细日志：{path}", flush=True)
    return path


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_prediction_shard(path: Path) -> list[dict]:
    """Read a resumable rank journal and discard only a torn final JSONL row."""
    if not path.is_file():
        return []
    rows = []
    seen_orders = set()
    with path.open("r+b") as source:
        while True:
            line_start = source.tell()
            raw = source.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                source.truncate(line_start)
                break
            try:
                row = json.loads(raw.decode("utf-8"))
                order = row.get("_order")
                if not isinstance(order, int) or isinstance(order, bool):
                    raise ValueError("missing integer _order")
                if not isinstance(row.get("sample_id"), str):
                    raise ValueError("missing sample_id")
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError, ValueError) as exc:
                source.seek(0, os.SEEK_END)
                if source.tell() == line_start + len(raw):
                    source.truncate(line_start)
                    break
                raise RuntimeError(f"MADGEN 中间预测文件损坏：{path}，字节 {line_start}") from exc
            if order not in seen_orders:
                rows.append(row)
                seen_orders.add(order)
    return rows


def _assigned_row_count(total: int, rank: int, world_size: int) -> int:
    if rank >= total:
        return 0
    return (total - 1 - rank) // world_size + 1


def _iter_assigned_jsonl(path: Path, rank: int, world_size: int, completed_orders):
    """Read only this rank's JSON objects without decoding the other ranks' rows."""
    order = 0
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            current_order = order
            order += 1
            if current_order % world_size != rank or current_order in completed_orders:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_number} 行不是有效 JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path} 第 {line_number} 行必须是 JSON 对象")
            yield current_order, row


def _generate_candidate_smiles(
    model, batch, batch_size, top_k, build_molecule, atom_decoder, Chem, torch
):
    candidates = [[] for _ in range(batch_size)]
    with torch.no_grad():
        for _ in range(top_k):
            generated_batch = model.sample_chain_no_true_no_save(
                batch, batch_size=batch_size
            )
            if len(generated_batch) != batch_size:
                raise RuntimeError(
                    "MADGEN 批量采样返回数量不匹配："
                    f"期望 {batch_size}，实际 {len(generated_batch)}"
                )
            for index, generated in enumerate(generated_batch):
                try:
                    molecule = build_molecule(
                        generated[0], generated[1], atom_decoder
                    )
                    smiles = Chem.MolToSmiles(molecule, canonical=True)
                    candidates[index].append(
                        smiles if Chem.MolFromSmiles(smiles) is not None else None
                    )
                except Exception:
                    candidates[index].append(None)
    return candidates


def _acquire_prediction_lock(output_path: Path):
    """Prevent two MADGEN coordinators from writing the same prediction shards."""
    lock_path = output_path.with_name(f".{output_path.name}.run.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = lock_path.open("a+", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write("\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError) as exc:
        lock_file.close()
        raise RuntimeError(
            "该 MADGEN 输出已有运行中的推理进程；"
            "请先停止旧进程，避免重复占用 GPU 和覆盖中间结果。"
        ) from exc
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(json.dumps({
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "output": str(output_path.resolve()),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False))
    lock_file.flush()
    os.set_inheritable(lock_file.fileno(), False)
    return lock_file


def _prepare_resume_shards(
    partial_dir: Path,
    *,
    world_size: int,
    input_path: Path,
    checkpoint: Path,
    seed: int,
    top_k: int,
    retrieval_top_k: int,
    inference_batch_size: int,
    n_steps,
    run_token: str,
) -> int:
    """Rebalance persisted rows before workers start, allowing GPU count changes."""
    input_stat = input_path.stat()
    checkpoint_stat = checkpoint.stat()
    contract = {
        "format": 1,
        "seed": seed,
        "top_k": top_k,
        "retrieval_top_k": retrieval_top_k,
        "inference_batch_size": inference_batch_size,
        "n_steps": n_steps,
        "input": str(input_path.resolve()),
        "input_size": input_stat.st_size,
        "input_mtime_ns": input_stat.st_mtime_ns,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_size": checkpoint_stat.st_size,
        "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
        "retriever_version": RETRIEVER_VERSION,
        "retriever_config": source_signature(RETRIEVER_CONFIG),
    }
    manifest_path = partial_dir / "resume_manifest.json"
    if partial_dir.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None
        if previous is not None and previous.get("contract") != contract:
            suffix = time.strftime("%Y%m%d_%H%M%S")
            archived = partial_dir.with_name(
                f"{partial_dir.name}.stale_{suffix}_{os.getpid()}"
            )
            partial_dir.rename(archived)
            print(
                f"MADGEN 恢复中间结果：输入、权重或采样参数已变化，旧分片归档到 {archived}",
                flush=True,
            )
    partial_dir.mkdir(parents=True, exist_ok=True)

    records_by_order = {}
    for shard_path in sorted(partial_dir.glob("rank_*.jsonl")):
        for row in _read_prediction_shard(shard_path):
            order = row["_order"]
            if order < 0:
                raise RuntimeError(f"MADGEN 中间预测文件含负数样本序号：{shard_path}")
            records_by_order.setdefault(order, row)

    input_total = int(os.environ.get("MADGEN_TOTAL_INPUT_ROWS", "0"))
    if input_total < 1:
        with input_path.open("rb") as source:
            input_total = sum(1 for line in source if line.strip())
        os.environ["MADGEN_TOTAL_INPUT_ROWS"] = str(input_total)
    if input_total < 1:
        raise ValueError(f"MADGEN 输入没有样本：{input_path}")
    if any(order >= input_total for order in records_by_order):
        raise RuntimeError("MADGEN 中间预测文件的样本序号超出当前输入范围。")

    for rank in range(world_size):
        shard_rows = sorted(
            (row for order, row in records_by_order.items() if order % world_size == rank),
            key=lambda row: row["_order"],
        )
        shard_path = partial_dir / f"rank_{rank}.jsonl"
        temporary = shard_path.with_name(f"{shard_path.name}.tmp.{os.getpid()}")
        with temporary.open("w", encoding="utf-8", newline="\n") as target:
            for row in shard_rows:
                target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            target.flush()
            os.fsync(target.fileno())
        temporary.replace(shard_path)
        _write_json_atomic(
            partial_dir / f"progress_rank_{rank}.json",
            {
                "run_token": run_token,
                "rank": rank,
                "status": "running",
                "completed": len(shard_rows),
                "total": _assigned_row_count(input_total, rank, world_size),
                "current_sample_id": None,
                "updated_at": time.time(),
            },
        )

    _write_json_atomic(
        manifest_path,
        {"contract": contract, "world_size": world_size, "input_total": input_total},
    )
    return len(records_by_order)


def _read_rank_progress(partial_dir: Path, rank: int, run_token: str) -> dict:
    try:
        value = json.loads(
            (partial_dir / f"progress_rank_{rank}.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return {"completed": 0, "status": "starting", "current_sample_id": None}
    if value.get("run_token") != run_token:
        return {"completed": 0, "status": "starting", "current_sample_id": None}
    return value


def _format_duration(seconds) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "计算中"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}小时{minutes:02d}分" if hours else f"{minutes}分{seconds:02d}秒"


def _write_resumable_predictions(
    *,
    partial_dir: Path,
    rank: int,
    world_size: int,
    run_token: str,
    input_total: int,
    seed: int,
    predict_rows,
) -> None:
    shard_path = partial_dir / f"rank_{rank}.jsonl"
    completed_orders = {row["_order"] for row in _read_prediction_shard(shard_path)}
    assigned_total = _assigned_row_count(input_total, rank, world_size)
    completed = len(completed_orders)
    initial_global = sum(
        int(_read_rank_progress(partial_dir, peer, run_token).get("completed", 0))
        for peer in range(world_size)
    )
    started = time.monotonic()
    last_publish = 0.0
    current_sample_id = None
    progress_bar = None
    if rank == 0:
        try:
            from tqdm import tqdm

            progress_bar = tqdm(
                total=input_total,
                initial=min(initial_global, input_total),
                desc=f"MADGEN seed {seed} 推理",
                unit="条",
                dynamic_ncols=True,
            )
        except ImportError:
            progress_bar = None

    def publish(status: str = "running", *, force: bool = False) -> None:
        nonlocal last_publish
        now = time.monotonic()
        if not force and now - last_publish < 8:
            return
        _write_json_atomic(
            partial_dir / f"progress_rank_{rank}.json",
            {
                "run_token": run_token,
                "rank": rank,
                "status": status,
                "completed": completed,
                "total": assigned_total,
                "current_sample_id": current_sample_id,
                "updated_at": time.time(),
            },
        )
        last_publish = now
        if rank != 0:
            return
        progress = [
            _read_rank_progress(partial_dir, peer, run_token)
            for peer in range(world_size)
        ]
        total_completed = sum(int(item.get("completed", 0)) for item in progress)
        total = input_total
        elapsed = now - started
        newly_completed = max(0, total_completed - initial_global)
        rate = newly_completed / elapsed if elapsed > 0 else 0.0
        eta = (total - total_completed) / rate if rate > 0 else None
        percent = 100.0 * total_completed / total if total else 100.0
        overall_status = status
        if status == "completed" and total_completed < total:
            overall_status = "running"
        ranks = " ".join(
            f"r{peer}:{int(item.get('completed', 0)):,}/{int(item.get('total', 0)):,}"
            for peer, item in enumerate(progress)
        )
        active = f" | 当前 {current_sample_id}" if current_sample_id else ""
        _write_json_atomic(
            partial_dir / "progress.json",
            {
                "model": "MADGEN",
                "seed": seed,
                "status": overall_status,
                "completed": total_completed,
                "total": total,
                "percent": percent,
                "elapsed_seconds": elapsed,
                "eta_seconds": eta,
                "rank_counts": [int(item.get("completed", 0)) for item in progress],
                "current_sample_id": current_sample_id,
                "updated_at": time.time(),
            },
        )
        if progress_bar is None:
            print(
                f"MADGEN 进度：seed {seed} {total_completed:,}/{total:,} "
                f"({percent:.1f}%) | 已用 {_format_duration(elapsed)} | "
                f"剩余 {_format_duration(eta)} | {ranks}{active}",
                flush=True,
            )
        else:
            if total_completed > progress_bar.n:
                progress_bar.update(total_completed - progress_bar.n)
            progress_bar.set_postfix_str(
                f"各卡 {ranks}" + (f" | 当前 {current_sample_id}" if current_sample_id else "")
            )

    def mark_start(order: int, sample_id: str) -> None:
        nonlocal current_sample_id
        current_sample_id = sample_id
        publish(force=last_publish == 0)

    heartbeat_stop = threading.Event()

    def report_inference_heartbeat() -> None:
        while not heartbeat_stop.wait(30):
            if rank != 0:
                continue
            active = f"，当前样本 {current_sample_id}" if current_sample_id else "，正在准备下一条样本"
            elapsed = _format_duration(time.monotonic() - started)
            if progress_bar is None:
                print(
                    f"MADGEN 进度：推理仍在运行，rank 0 已完成 "
                    f"{completed:,}/{assigned_total:,}{active}；已用 {elapsed}。",
                    flush=True,
                )
            else:
                progress = [
                    _read_rank_progress(partial_dir, peer, run_token)
                    for peer in range(world_size)
                ]
                total_completed = sum(
                    int(item.get("completed", 0)) for item in progress
                )
                if total_completed > progress_bar.n:
                    progress_bar.update(total_completed - progress_bar.n)
                progress_bar.set_postfix_str(f"已用 {elapsed}{active}")
                progress_bar.refresh()

    heartbeat_thread = threading.Thread(
        target=report_inference_heartbeat, daemon=True
    )
    if rank == 0:
        heartbeat_thread.start()

    try:
        with shard_path.open("a", encoding="utf-8", buffering=1, newline="\n") as target:
            for row in predict_rows(completed_orders, mark_start):
                target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                target.flush()
                completed_orders.add(row["_order"])
                completed += 1
                if completed % 25 == 0:
                    os.fsync(target.fileno())
                current_sample_id = None
                publish(force=(completed % 10 == 0 or completed >= assigned_total))
            target.flush()
            os.fsync(target.fileno())
        publish("completed", force=True)
    except KeyboardInterrupt:
        try:
            publish("interrupted", force=True)
        except Exception:
            pass
        raise
    except BaseException:
        try:
            publish("failed", force=True)
        except Exception:
            pass
        raise
    finally:
        heartbeat_stop.set()
        if rank == 0:
            heartbeat_thread.join(timeout=1)
            if progress_bar is not None:
                progress_bar.close()


def prepare_weights(checkpoint_dir: Path) -> None:
    ensure_download(
        "https://zenodo.org/records/17115068/files/msgym.ckpt?download=1",
        checkpoint_dir / "msgym.ckpt", expected_size=67_141_951,
        md5="734a3bbf0ce452d8b0ffc1eda7132215",
    )
    ensure_download(
        "https://zenodo.org/records/17115068/files/canopus.ckpt?download=1",
        checkpoint_dir / "canopus.ckpt", expected_size=40_342_083,
        md5="11b8d0dd99836f99504f6b61653ee1f7",
    )


def source_signature(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def retriever_weights_signature(retriever_dir: Path, seed: int) -> dict[str, dict[str, int]]:
    checkpoint_dir = retriever_dir / f"seed_{seed}" / "checkpoints"
    return {
        "molecule": source_signature(checkpoint_dir / "mol_enc.pt"),
        "spectrum": source_signature(checkpoint_dir / "spec_enc.pt"),
    }


def cached_generator_dataset(
    seed: int, train_path: Path, validation_path: Path, sdf_path: Path,
    retriever_dir: Path,
) -> tuple[Path, Path] | None:
    seed_dir = MADGEN_GENERATOR_DATA_DIR / f"seed_{seed}"
    pickle_path = seed_dir / "nist20.pkl"
    metadata_path = seed_dir / "nist20.meta.json"
    expected_sources = {
        "version": GENERATOR_DATA_VERSION,
        "retriever_version": RETRIEVER_VERSION,
        "seed": seed,
        "train": source_signature(train_path),
        "validation": source_signature(validation_path),
        "sdf": source_signature(sdf_path),
        "retriever_weights": retriever_weights_signature(retriever_dir, seed),
    }
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not pickle_path.is_file()
        or not pickle_path.stat().st_size
        or any(metadata.get(key) != value for key, value in expected_sources.items())
    ):
        return None
    return pickle_path, seed_dir / "nist20"


def prepare_train_cache(train_path: Path, sdf_path: Path, *, verbose: bool = True) -> Path:
    """Cache annotated spectra and structures from the NIST20 train split."""
    if not train_path.is_file():
        raise FileNotFoundError(f"MADGEN 检索器缺少 NIST20 train split：{train_path}")
    if not sdf_path.is_file():
        raise FileNotFoundError(f"MADGEN 检索器缺少 NIST20 SDF：{sdf_path}")
    expected = {
        "version": TRAIN_CACHE_VERSION,
        "train": source_signature(train_path),
        "sdf": source_signature(sdf_path),
    }
    try:
        if TRAIN_CACHE.is_file() and TRAIN_CACHE.stat().st_size > 0 and json.loads(
            TRAIN_CACHE_META.read_text(encoding="utf-8")
        ) == expected:
            if verbose:
                print(f"复用 MADGEN NIST20 train 数据缓存：{TRAIN_CACHE}", flush=True)
            return TRAIN_CACHE
    except (OSError, ValueError):
        pass

    sys.path.insert(0, str(ROOT / "src" / "data_processing"))
    try:
        import prepare_nist20
    except ImportError as exc:
        raise RuntimeError("无法加载 NIST20 SDF/JSON 解析器") from exc

    if verbose:
        print("MADGEN：从 NIST20 train split 恢复分子结构并准备检索训练数据……", flush=True)
    nistno_to_key, id_to_key, _ = prepare_nist20.collect_targets(
        train_path, progress_desc="读取 NIST20 train split"
    )
    smiles_by_key, invalid = prepare_nist20.recover_target_smiles(
        sdf_path, nistno_to_key, id_to_key
    )
    if verbose:
        print(
            f"MADGEN：train split 结构恢复 {len(smiles_by_key):,} 个，"
            f"未恢复 {len(invalid):,} 个。",
            flush=True,
        )

    def records():
        count = 0
        for inchikey, molecule in prepare_nist20.iter_json_object(
            train_path, progress_desc="生成 MADGEN train 缓存"
        ):
            smiles = smiles_by_key.get(inchikey)
            if not smiles:
                continue
            for spectrum in molecule.get("spectra", []):
                precursor_type = spectrum.get("precursor_type")
                if not isinstance(precursor_type, str) or not precursor_type:
                    continue
                peaks = spectrum.get("peaks")
                if not isinstance(peaks, list) or not peaks:
                    continue
                count += 1
                yield {
                    "spectrum_id": f"{inchikey}:{spectrum.get('id', count)}",
                    "inchikey": inchikey,
                    "formula": molecule.get("formula"),
                    "Precursor": precursor_type,
                    "smiles": smiles,
                    "peaks": peaks,
                }
        if verbose:
            print(f"MADGEN：缓存 {count:,} 条 NIST20 train 检索谱图。", flush=True)

    TRAIN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(TRAIN_CACHE, records(), flush_every=10_000)
    temporary_meta = TRAIN_CACHE_META.with_suffix(".tmp")
    temporary_meta.write_text(
        json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_meta.replace(TRAIN_CACHE_META)
    return TRAIN_CACHE


def prepare_generator_dataset(
    seed: int,
    train_path: Path,
    validation_path: Path,
    sdf_path: Path,
    validation_scaffolds: dict[str, str],
    retriever_dir: Path,
    atom_decoder: list[str],
    Chem,
) -> tuple[Path, Path]:
    """Build MADGEN's native train/validation pickle from the NIST20 split."""
    import numpy as np

    if not train_path.is_file() or not validation_path.is_file() or not sdf_path.is_file():
        raise FileNotFoundError("MADGEN 生成器训练需要 NIST20 train/validation 和原始 SDF。")
    scaffold_hash = hashlib.sha256(
        json.dumps(sorted(validation_scaffolds.items()), separators=(",", ":")).encode()
    ).hexdigest()
    expected = {
        "version": GENERATOR_DATA_VERSION,
        "retriever_version": RETRIEVER_VERSION,
        "seed": seed,
        "train": source_signature(train_path),
        "validation": source_signature(validation_path),
        "sdf": source_signature(sdf_path),
        "retriever_weights": retriever_weights_signature(retriever_dir, seed),
        "validation_scaffolds": scaffold_hash,
    }
    seed_dir = MADGEN_GENERATOR_DATA_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    pickle_path = seed_dir / "nist20.pkl"
    metadata_path = seed_dir / "nist20.meta.json"
    try:
        if pickle_path.is_file() and pickle_path.stat().st_size and json.loads(
            metadata_path.read_text(encoding="utf-8")
        ) == expected:
            print(f"复用 MADGEN NIST20 生成器数据：{pickle_path}", flush=True)
            return pickle_path, seed_dir / "nist20"
    except (OSError, ValueError):
        pass

    processed_dir = seed_dir / "nist20" / "processed"
    for name in ("msgym_tr_final.pt", "msgym_val_final.pt", "msgym_test_final.pt"):
        (processed_dir / name).unlink(missing_ok=True)

    sys.path.insert(0, str(ROOT / "src" / "data_processing"))
    try:
        import prepare_nist20
    except ImportError as exc:
        raise RuntimeError("无法加载 NIST20 SDF/JSON 解析器") from exc

    split_paths = {"train": train_path, "val": validation_path}
    nistno_to_key: dict[str, str] = {}
    id_to_key: dict[str, str] = {}
    for split_name, split_path in split_paths.items():
        split_nistno, split_ids, _ = prepare_nist20.collect_targets(
            split_path, progress_desc=f"读取 NIST20 {split_name} split"
        )
        nistno_to_key.update(split_nistno)
        id_to_key.update(split_ids)
    smiles_by_key, _ = prepare_nist20.recover_target_smiles(
        sdf_path, nistno_to_key, id_to_key
    )
    allowed_atoms = set(atom_decoder)
    records: list[dict] = []
    skipped_structure = skipped_spectrum = skipped_atoms = 0
    skipped_unretrievable_validation = 0
    for source, split_path in split_paths.items():
        for inchikey, molecule in prepare_nist20.iter_json_object(
            split_path, progress_desc=f"构建 MADGEN {source} 样本"
        ):
            smiles = smiles_by_key.get(inchikey)
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None:
                skipped_structure += len(molecule.get("spectra", []))
                continue
            mol = Chem.RemoveHs(mol)
            if mol.GetNumAtoms() < 2 or any(
                atom.GetSymbol() not in allowed_atoms for atom in mol.GetAtoms()
            ):
                skipped_atoms += len(molecule.get("spectra", []))
                continue
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            for spectrum_index, spectrum in enumerate(molecule.get("spectra", []), start=1):
                peaks = spectrum.get("peaks")
                if not isinstance(peaks, list) or not peaks:
                    skipped_spectrum += 1
                    continue
                native_peaks = []
                for peak in peaks:
                    if not isinstance(peak, (list, tuple)) or len(peak) < 2:
                        continue
                    try:
                        mz, intensity = float(peak[0]), float(peak[1])
                    except (TypeError, ValueError):
                        continue
                    if 1 <= mz < 1001 and intensity > 0:
                        native_peaks.append([mz, intensity])
                if not native_peaks:
                    skipped_spectrum += 1
                    continue
                spectrum_id = spectrum.get("id")
                if spectrum_id is None or not str(spectrum_id).strip():
                    spectrum_id = spectrum_index
                identifier = f"{inchikey}:{spectrum_id}"
                retrieved_scaffold = validation_scaffolds.get(identifier)
                if source == "val" and not retrieved_scaffold:
                    skipped_unretrievable_validation += 1
                    continue
                records.append({
                    "source": source,
                    "smiles": canonical_smiles,
                    "identifier": identifier,
                    # MADGEN's generator consumes [m/z, intensity] pairs.
                    "ms": np.asarray(native_peaks[:50], dtype=np.float32),
                    "retrieved_scaffold": retrieved_scaffold if source == "val" else None,
                })

    if not any(row["source"] == "train" for row in records):
        raise RuntimeError("过滤后 NIST20 没有可训练的 MADGEN 生成器样本。")
    if not any(row["source"] == "val" and row["retrieved_scaffold"] for row in records):
        raise RuntimeError("NIST20 validation 没有可用的 train-only 检索 scaffold。")
    temporary_pickle = pickle_path.with_suffix(".tmp")
    with temporary_pickle.open("wb") as output:
        pickle.dump(records, output, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_pickle.replace(pickle_path)
    temporary_metadata = metadata_path.with_suffix(".tmp")
    temporary_metadata.write_text(
        json.dumps(expected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary_metadata.replace(metadata_path)
    print(
        f"MADGEN NIST20 生成器数据：train={sum(r['source'] == 'train' for r in records):,}，"
        f"validation={sum(r['source'] == 'val' for r in records):,}，"
        f"检索条件验证={sum(r['source'] == 'val' and bool(r['retrieved_scaffold']) for r in records):,}；"
        f"排除结构={skipped_structure:,}、元素不支持={skipped_atoms:,}、"
        f"空谱图={skipped_spectrum:,}、无检索条件验证谱图={skipped_unretrievable_validation:,}。",
        flush=True,
    )
    return pickle_path, seed_dir / "nist20"


def trained_generator_checkpoint(seed: int) -> Path | None:
    pointer = MADGEN_GENERATOR_DIR / f"seed_{seed}_v2" / "best_checkpoint.txt"
    try:
        checkpoint = Path(pointer.read_text(encoding="utf-8").strip())
    except OSError:
        return None
    return checkpoint if checkpoint.is_file() else None


def _reset_generator_seed_artifacts(seed: int) -> None:
    """Delete old NIST20 generator weights for exactly one seed."""
    checkpoint_root = MADGEN_GENERATOR_DIR / "checkpoints"
    candidates = [checkpoint_root / f"nist20_v2_seed_{seed}"]
    candidates.extend(checkpoint_root.glob(f"nist20_seed_{seed}_retry_*"))
    for path in candidates:
        if path.is_dir():
            shutil.rmtree(path)
    pointer = MADGEN_GENERATOR_DIR / f"seed_{seed}_v2" / "best_checkpoint.txt"
    pointer.unlink(missing_ok=True)


def train_nist20_generator(
    seed: int,
    dataset_pickle: Path,
    dataset_root: Path,
    gpu_ids: list[str],
    *,
    force: bool = False,
) -> Path:
    """Train one scratch MADGEN generator and return its best validation ckpt."""
    existing = trained_generator_checkpoint(seed)
    if existing and not force:
        print(f"复用 MADGEN NIST20 generator seed {seed}：{existing}", flush=True)
        return existing

    run_name = f"nist20_v2_seed_{seed}"
    if force:
        print(
            f"MADGEN NIST20 generator seed {seed}：清理旧权重并从随机初始化训练。",
            flush=True,
        )
        _reset_generator_seed_artifacts(seed)
        run_name = f"nist20_seed_{seed}_retry_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = MADGEN_GENERATOR_DIR / "checkpoints" / run_name
    resume = (run_dir / "last.ckpt").is_file() and not force
    try:
        batch_size = int(os.environ.get("MADGEN_BATCH_SIZE_PER_GPU", "128"))
    except ValueError as exc:
        raise ValueError("MADGEN_BATCH_SIZE_PER_GPU 必须是正整数") from exc
    if batch_size < 1:
        raise ValueError("MADGEN_BATCH_SIZE_PER_GPU 必须是正整数")
    epochs = MADGEN_GENERATOR_EPOCHS
    gpu_count = max(1, len(gpu_ids))
    try:
        configured_workers = os.environ.get("MADGEN_NUM_WORKERS_PER_GPU")
        num_workers = (
            int(configured_workers)
            if configured_workers is not None
            else min(8, max(1, 48 // gpu_count))
        )
    except ValueError as exc:
        raise ValueError("MADGEN_NUM_WORKERS_PER_GPU 必须是非负整数") from exc
    if num_workers < 0:
        raise ValueError("MADGEN_NUM_WORKERS_PER_GPU 必须是非负整数")
    precision = os.environ.get("MADGEN_PRECISION", "auto")
    command = [
        sys.executable,
        str(ROOT / "baselines" / "MADGEN" / "train.py"),
        "--config", str(ROOT / "baselines" / "MADGEN" / "configs" / "msgym.yaml"),
        "--model", "Madgen",
        "--dataset", "nist20",
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--sample-every-val", str(epochs),
        "--batch-size", str(batch_size),
        "--num-workers", str(num_workers),
        "--devices", str(max(1, len(gpu_ids))),
        "--precision", precision,
        "--data-root", str(dataset_root.parent),
        "--checkpoints-dir", str(MADGEN_GENERATOR_DIR / "checkpoints"),
        "--logs-dir", str(MADGEN_GENERATOR_DIR / "logs"),
        "--run-name", run_name,
        "--disable_wandb",
    ]
    if resume:
        command.extend(("--resume", run_name))
        print(f"MADGEN generator seed {seed} 从 last.ckpt 续训。", flush=True)
    train_env = os.environ.copy()
    train_env["MADGEN_MSGYM_PICKLE"] = str(dataset_pickle.resolve())
    train_env["MADGEN_SKIP_TEST_DATASET"] = "1"
    # Avoid CPU thread oversubscription across DDP ranks and their DataLoader
    # workers; callers can provide their own limits in the environment.
    train_env.setdefault("OMP_NUM_THREADS", "1")
    train_env.setdefault("MKL_NUM_THREADS", "1")
    train_env["MADGEN_LOG_DIR"] = str(
        MADGEN_GENERATOR_DIR / "logs" / run_name
    )
    train_env["PYTHONHASHSEED"] = str(seed)
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        train_env.pop(key, None)
    if gpu_ids:
        train_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    print(
        f"MADGEN generator seed {seed} 从随机初始化训练；"
        f"GPU={','.join(gpu_ids) if gpu_ids else 'CPU'}，每卡 batch={batch_size}，"
        f"全局 batch={batch_size * max(1, len(gpu_ids))}，epochs={epochs}，"
        f"workers={num_workers}/GPU，precision={precision}。",
        flush=True,
    )
    _run_with_heartbeat(
        f"训练 MADGEN NIST20 generator seed {seed}",
        lambda: subprocess.run(
            command, cwd=ROOT / "baselines" / "MADGEN", env=train_env, check=True
        ),
    )

    top1_dir = run_dir / "top_1_accuracy"
    candidates = list(top1_dir.glob("*.ckpt")) if top1_dir.is_dir() else []
    if candidates:
        def top1_score(path: Path) -> tuple[float, int]:
            match = re.search(r"top_1_accuracy=([0-9]+(?:\.[0-9]+)?)", path.name)
            return (
                float(match.group(1)) if match else float("-inf"),
                path.stat().st_mtime_ns,
            )
        checkpoint = max(candidates, key=top1_score)
    else:
        checkpoint = run_dir / "last.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"MADGEN generator seed {seed} 训练结束但没有可用 checkpoint：{run_dir}"
        )
    pointer = MADGEN_GENERATOR_DIR / f"seed_{seed}_v2" / "best_checkpoint.txt"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    temporary_pointer = pointer.with_suffix(".tmp")
    temporary_pointer.write_text(str(checkpoint.resolve()) + "\n", encoding="utf-8")
    temporary_pointer.replace(pointer)
    print(f"MADGEN NIST20 generator seed {seed} checkpoint：{checkpoint}", flush=True)
    return checkpoint


def load_nist20_generator(
    checkpoint: Path,
    dataset_pickle: Path,
    dataset_root: Path,
    device,
    torch,
):
    """Rebuild NIST20-specific graph statistics before loading a scratch model."""
    from src.analysis.visualization import MolecularVisualization
    from src.data import msgym_dataset
    from src.data.msgym_dataset import MsGymDataModule, MsGyminfos
    from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
    from src.frameworks.markov_bridge import MarkovBridge
    from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
    from src.metrics.sampling_metrics import SamplingMolecularMetrics

    # torch.load reads storages through PyTorch's native zip reader, bypassing
    # the Python byte-counting wrapper in the vendored tqdm helper. Replace
    # that misleading 0% bar with a truthful elapsed-time heartbeat on rank 0.
    msgym_dataset.load_graph_cache_with_progress = _load_graph_cache_with_heartbeat
    os.environ["MADGEN_MSGYM_PICKLE"] = str(dataset_pickle.resolve())
    os.environ["MADGEN_SKIP_TEST_DATASET"] = "1"
    _run_with_heartbeat(
        "准备 NIST20 validation scaffold 映射",
        lambda: enable_retrieved_validation_scaffolds(dataset_pickle),
    )
    datamodule = MsGymDataModule(
        data_root=str(dataset_root.resolve()), batch_size=1, num_workers=0,
        shuffle=False, extra_nodes=True, evaluation=False, swap=False,
    )
    statistics = _run_with_heartbeat(
        "读取或单次扫描 NIST20 train/validation 统计量",
        lambda: load_or_compute_nist20_statistics(
            datamodule, dataset_pickle, torch
        ),
    )
    dataset_infos = MsGyminfos(
        datamodule, recompute_statistics=False, meta=statistics
    )
    extra_features = ExtraFeatures("all", dataset_info=dataset_infos)
    domain_features = DummyExtraFeatures()
    _run_with_heartbeat(
        "计算生成器输入/输出维度",
        lambda: dataset_infos.compute_input_output_dims(
            datamodule=datamodule, extra_features=extra_features,
            domain_features=domain_features, use_context=True,
        ),
    )
    return _run_with_heartbeat(
        "加载 NIST20 generator checkpoint 并移至 GPU",
        lambda: MarkovBridge.load_from_checkpoint(
            str(checkpoint), map_location="cpu", dataset_infos=dataset_infos,
            train_metrics=TrainMolecularMetricsDiscrete(dataset_infos),
            sampling_metrics=SamplingMolecularMetrics(dataset_infos, datamodule.train_smiles),
            visualization_tools=MolecularVisualization(dataset_infos),
            extra_features=extra_features, domain_features=domain_features,
        ).to(device).eval(),
    )


def load_or_compute_nist20_statistics(datamodule, dataset_pickle: Path, torch):
    """Load cached graph statistics, or compute them once and share across DDP ranks."""
    from src.data.msgym_dataset import (
        compute_nist20_dataset_statistics,
        nist20_stats_signature,
    )

    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    cache_path = dataset_pickle.with_name("nist20_statistics.json")
    payload = [None]

    if not distributed or rank == 0:
        try:
            signature = nist20_stats_signature(datamodule)
            statistics = None
            if cache_path.is_file():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    candidate = cached.get("statistics")
                    required = {
                        "n_nodes", "node_types", "edge_types", "valency_distribution"
                    }
                    if (
                        cached.get("signature") == signature
                        and isinstance(candidate, dict)
                        and required.issubset(candidate)
                    ):
                        statistics = candidate
                except (OSError, ValueError, TypeError):
                    statistics = None

            if statistics is None:
                print(
                    "MADGEN：统计缓存未命中，由 rank 0 单次遍历 train/validation；"
                    "其他 rank 等待同步。",
                    flush=True,
                )
                statistics = compute_nist20_dataset_statistics(datamodule)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_name(
                    f"{cache_path.name}.tmp.{os.getpid()}"
                )
                try:
                    with temporary.open("w", encoding="utf-8") as target:
                        json.dump(
                            {"signature": signature, "statistics": statistics},
                            target,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        target.write("\n")
                        target.flush()
                        os.fsync(target.fileno())
                    temporary.replace(cache_path)
                finally:
                    temporary.unlink(missing_ok=True)
            else:
                print(
                    f"MADGEN：复用 NIST20 统计缓存：{cache_path}",
                    flush=True,
                )
            payload[0] = {"ok": True, "statistics": statistics}
        except Exception as exc:
            payload[0] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if distributed:
        torch.distributed.broadcast_object_list(payload, src=0)

    result = payload[0]
    if not isinstance(result, dict) or not result.get("ok"):
        detail = result.get("error", "rank 0 未提供统计结果") if isinstance(result, dict) else "未知错误"
        raise RuntimeError(f"MADGEN NIST20 数据统计失败：{detail}")
    return result["statistics"]


def _run_with_heartbeat(label, action, *, heartbeat=True):
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    if rank != 0:
        return action()

    started = time.monotonic()
    stop = threading.Event()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    print(
        f"MADGEN 进度：开始{label}（DDP ranks={world_size}）。",
        flush=True,
    )

    def report_heartbeat():
        while not stop.wait(30):
            print(
                f"MADGEN 进度：仍在{label}，已用 "
                f"{_format_duration(time.monotonic() - started)}。",
                flush=True,
            )

    heartbeat_thread = None
    if heartbeat:
        heartbeat_thread = threading.Thread(target=report_heartbeat, daemon=True)
        heartbeat_thread.start()
    completed = False
    try:
        result = action()
        completed = True
        return result
    finally:
        stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=1)
        state = "完成" if completed else "异常退出"
        print(
            f"MADGEN 进度：{label}{state}，"
            f"耗时 {_format_duration(time.monotonic() - started)}。",
            flush=True,
        )


def _load_graph_cache_with_heartbeat(path, description="MADGEN 图缓存"):
    import torch

    path = Path(path)
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    if rank != 0:
        return torch.load(path)

    size_gib = path.stat().st_size / (1024 ** 3)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    started = time.monotonic()
    stop = threading.Event()
    print(
        f"MADGEN 进度：开始加载{description}，文件 {size_gib:.2f} GiB，"
        f"DDP ranks={world_size}。",
        flush=True,
    )

    def report_heartbeat():
        while not stop.wait(30):
            elapsed = time.monotonic() - started
            print(
                f"MADGEN 进度：仍在加载{description}，已用 {_format_duration(elapsed)}。",
                flush=True,
            )

    heartbeat = threading.Thread(target=report_heartbeat, daemon=True)
    heartbeat.start()
    completed = False
    try:
        result = torch.load(path)
        completed = True
        return result
    finally:
        stop.set()
        heartbeat.join(timeout=1)
        state = "完成" if completed else "异常退出"
        print(
            f"MADGEN 进度：{description}加载{state}，"
            f"耗时 {_format_duration(time.monotonic() - started)}。",
            flush=True,
        )


def enable_retrieved_validation_scaffolds(dataset_pickle: Path) -> None:
    """Patch MADGEN's dataset builder so NIST20 validation uses retrieval."""
    with dataset_pickle.open("rb") as source:
        records = pickle.load(source)
    scaffold_map = {
        str(row["identifier"]): row["retrieved_scaffold"]
        for row in records
        if row.get("source") == "val" and row.get("retrieved_scaffold")
    }
    validation_ids = {
        str(row["identifier"]) for row in records if row.get("source") == "val"
    }
    if not validation_ids or validation_ids != set(scaffold_map):
        raise RuntimeError(
            "MADGEN validation 必须全部使用 train-only 检索 scaffold；"
            "请重新生成验证集缓存。"
        )
    from src.data import msgym_dataset

    original = msgym_dataset.create_scaffold_graph

    def create_with_retrieved_scaffold(
        smiles, atom_decoder, i, ms, sca_dict=None, key_list=None,
        use_scaffold=True, source="train",
    ):
        if source == "val":
            sca_dict = scaffold_map
        return original(
            smiles, atom_decoder, i, ms, sca_dict, key_list,
            use_scaffold=use_scaffold, source=source,
        )

    msgym_dataset.create_scaffold_graph = create_with_retrieved_scaffold


def load_retriever_training_data(cache_path: Path, np, Chem, *, verbose: bool = True):
    data_dict = {}
    precursor_types = set()
    valid_smiles = {}
    invalid_smiles = set()
    started = time.monotonic()
    if verbose:
        print(f"MADGEN：开始读取 train 谱图缓存：{cache_path}", flush=True)
    for index, row in enumerate(
        read_jsonl(
            cache_path,
            progress_desc="读取 MADGEN 训练谱图" if verbose else None,
        )
    ):
        peaks = []
        for peak in row.get("peaks", []):
            if not isinstance(peak, (list, tuple)) or len(peak) < 2:
                continue
            try:
                mz, intensity = float(peak[0]), float(peak[1])
            except (TypeError, ValueError):
                continue
            if 1 <= mz < 1001 and intensity > 0:
                # MADGEN's native retriever expects each peak as [intensity, m/z].
                peaks.append((intensity, mz))
        if not peaks:
            continue
        smiles = row.get("smiles", "")
        if smiles not in valid_smiles and smiles not in invalid_smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() < 2:
                invalid_smiles.add(smiles)
                continue
            # The SDF-derived training structures can retain explicit H atoms;
            # the retriever and generator both operate on heavy-atom graphs.
            mol = Chem.RemoveHs(mol)
            if mol.GetNumAtoms() < 2:
                invalid_smiles.add(smiles)
                continue
            valid_smiles[smiles] = Chem.MolToSmiles(mol, canonical=True)
        elif smiles in invalid_smiles:
            continue
        smiles = valid_smiles[smiles]
        data_dict[f"NIST20-{index:09d}"] = {
            "Precursor": row["Precursor"],
            "smiles": smiles,
            "formula": row.get("formula"),
            "ms": np.asarray(peaks, dtype=np.float32),
        }
        precursor_types.add(row["Precursor"])
        if verbose and index and index % 100_000 == 0:
            elapsed = max(time.monotonic() - started, 1e-6)
            print(
                f"MADGEN：train 谱图缓存已读取 {index:,} 条，"
                f"速度 {index / elapsed:,.0f} 条/秒。",
                flush=True,
            )
    if not data_dict:
        raise RuntimeError("NIST20 train split 没有有效的 MADGEN 检索训练谱图。")
    if verbose:
        print(
            f"MADGEN：载入 {len(data_dict):,} 条训练谱图，"
            f"耗时 {time.monotonic() - started:.1f} 秒。",
            flush=True,
        )
    return data_dict, sorted(precursor_types)


def load_retriever_params(precursor_types):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("MADGEN 检索器训练需要 PyYAML") from exc
    with RETRIEVER_CONFIG.open("r", encoding="utf-8") as source:
        params = yaml.safe_load(source)
    params["load_dicts"] = False
    params["ignore_test_contr"] = True
    params["aug_cands"] = False
    params["debug"] = False
    params["spec_type"] = list(precursor_types)
    return params


def prepare_scaffold_graphs(data_dict, params, device, dataset_module, Chem,
                            calc_mol_formula, *, verbose: bool = True):
    molgraph_dict = {}
    candidates = set()
    unique_molecules = {}
    for row in data_dict.values():
        unique_molecules.setdefault(row["smiles"], row.get("formula"))
    molecule_candidates = []
    unique_rows = sorted(unique_molecules.items())
    try:
        from tqdm import tqdm

        molecule_rows = tqdm(
            unique_rows,
            desc="构建 MADGEN scaffold 图",
            unit="molecule",
            dynamic_ncols=True,
            disable=not verbose,
        )
    except ImportError:
        molecule_rows = unique_rows
    started = time.monotonic()
    if verbose:
        print(
            f"MADGEN：开始构建 {len(unique_rows):,} 个唯一分子的 scaffold 图。",
            flush=True,
        )
    for molecule_index, (smiles, formula) in enumerate(molecule_rows, start=1):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        scaffold = dataset_module.get_atom_scaffold(molecule)
        if scaffold is None or scaffold.GetNumAtoms() < 2:
            continue
        scaffold_smiles = Chem.MolToSmiles(scaffold)
        if scaffold_smiles not in candidates:
            if not dataset_module.mol_to_graph(
                scaffold, scaffold_smiles, molgraph_dict, params, device
            ):
                continue
            candidates.add(scaffold_smiles)
        # Keep every distinct train molecule for formula-specific retrieval.
        # Several molecules can share one scaffold, and that multiplicity is
        # what the paper's frequency aggregation uses after top-k ranking.
        molecule_candidates.append({
            "smiles": smiles,
            "formula": formula or calc_mol_formula(molecule),
            "scaffold_smiles": scaffold_smiles,
        })
    if not candidates:
        raise RuntimeError("NIST20 train split 未能构建 MADGEN scaffold 图。")
    if verbose:
        print(
            f"MADGEN：得到 {len(candidates):,} 个 train-only scaffold，"
            f"以及 {len(molecule_candidates):,} 个按分子式检索的训练分子候选；"
            f"构建耗时 {time.monotonic() - started:.1f} 秒。",
            flush=True,
        )
    return molgraph_dict, sorted(candidates), molecule_candidates


def train_or_load_retriever(seed: int, retriever_dir: Path, params, builder,
                            molgraph_dict, candidates, device, np, torch, *,
                            force_retrain: bool = False):
    from models import MolEnc, SpecEncMLP_BIN
    from train_contr import train_contr
    from utils import set_seeds

    seed_dir = retriever_dir / f"seed_{seed}"
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    is_primary = rank == 0
    weights_dir = seed_dir / "checkpoints"
    mol_path = weights_dir / "mol_enc.pt"
    spec_path = weights_dir / "spec_enc.pt"
    manifest_path = weights_dir / "manifest.json"
    expected = {
        "version": RETRIEVER_VERSION,
        "seed": seed,
        "train_cache": source_signature(TRAIN_CACHE),
        "config": source_signature(RETRIEVER_CONFIG),
    }
    if force_retrain:
        if is_primary:
            print(
                f"MADGEN NIST20 retriever seed {seed}：清理该 seed 的旧权重与续训状态。",
                flush=True,
            )
            _reset_retriever_seed_artifacts(seed_dir)
        if distributed:
            torch.distributed.barrier()
        reuse = False
    else:
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            reuse = cached == expected and mol_path.is_file() and spec_path.is_file()
        except (OSError, ValueError):
            reuse = False

    sample_graph = molgraph_dict[candidates[0]]
    feature_dim = sample_graph.ndata["h"].shape[1]
    mol_model = MolEnc(params, feature_dim).to(device)
    spec_model = SpecEncMLP_BIN(
        params, int(params["max_mz"] / params["resolution"])
    ).to(device)

    if reuse:
        if is_primary:
            print(f"复用 MADGEN NIST20 retriever seed {seed}：{weights_dir}", flush=True)
        mol_model.load_state_dict(torch.load(mol_path, map_location=device))
        spec_model.load_state_dict(torch.load(spec_path, map_location=device))
    else:
        seed_dir.mkdir(parents=True, exist_ok=True)
        weights_dir.mkdir(parents=True, exist_ok=True)
        (seed_dir / "logs").mkdir(parents=True, exist_ok=True)
        (seed_dir / "early_stopping").mkdir(parents=True, exist_ok=True)
        params["data_dir"] = str(weights_dir.resolve()) + os.sep
        params["pretrained_mol_enc_model"] = None
        params["pretrained_spec_enc_model"] = None
        set_seeds(seed)
        old_cwd = Path.cwd()
        try:
            os.chdir(seed_dir)
            log_path = seed_dir / ("training.log" if is_primary else f"training_rank_{rank}.log")
            with log_path.open("a", encoding="utf-8") as log:
                if is_primary:
                    print(
                        f"MADGEN NIST20 contrastive retriever training, seed={seed}",
                        flush=True,
                    )
                mol_model, spec_model, _ = train_contr(
                    builder, molgraph_dict, params, log, device,
                    str(weights_dir.resolve()) + os.sep, False,
                )
        finally:
            os.chdir(old_cwd)
        if distributed:
            torch.distributed.barrier()
        save_error = None
        if is_primary:
            try:
                best_mol = Path(params["pretrained_mol_enc_model"])
                best_spec = Path(params["pretrained_spec_enc_model"])
                if not best_mol.is_file() or not best_spec.is_file():
                    raise FileNotFoundError("MADGEN retriever 训练结束但缺少 early-stopping 权重。")
                mol_model.load_state_dict(torch.load(best_mol, map_location=device))
                spec_model.load_state_dict(torch.load(best_spec, map_location=device))
                for model, destination in ((mol_model, mol_path), (spec_model, spec_path)):
                    temporary = destination.with_suffix(destination.suffix + ".tmp")
                    torch.save(model.state_dict(), temporary)
                    os.replace(temporary, destination)
                temporary_manifest = manifest_path.with_suffix(".tmp")
                temporary_manifest.write_text(
                    json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                temporary_manifest.replace(manifest_path)
                print(f"MADGEN NIST20 retriever seed {seed} 已保存：{weights_dir}", flush=True)
            except Exception as exc:
                save_error = f"{type(exc).__name__}: {exc}"
        if distributed:
            status = [save_error]
            torch.distributed.broadcast_object_list(status, src=0)
            if status[0]:
                raise RuntimeError(f"MADGEN retriever 保存失败：{status[0]}")
            torch.distributed.barrier()
            if not is_primary:
                mol_model.load_state_dict(torch.load(mol_path, map_location=device))
                spec_model.load_state_dict(torch.load(spec_path, map_location=device))
        elif save_error:
            raise RuntimeError(f"MADGEN retriever 保存失败：{save_error}")

    mol_model.eval()
    spec_model.eval()
    return mol_model, spec_model


def _reset_retriever_seed_artifacts(seed_dir: Path) -> None:
    """Remove only one seed's weights/resume state before a deliberate retrain."""
    for path in (seed_dir / "checkpoints", seed_dir / "early_stopping"):
        if path.is_dir():
            shutil.rmtree(path)


def embed_scaffolds(candidates, molgraph_dict, mol_model, device, dgl, torch, F,
                    batch_size=128):
    embeddings = []
    for start in range(0, len(candidates), batch_size):
        batch_smiles = candidates[start:start + batch_size]
        graph_batch = dgl.batch([molgraph_dict[smi] for smi in batch_smiles]).to(device)
        with torch.no_grad():
            embedding = mol_model(graph_batch, graph_batch.ndata["h"])
            embeddings.append(F.normalize(embedding, dim=-1).cpu())
    return torch.cat(embeddings, dim=0)


def formula_counts(formula: str):
    matches = list(re.finditer(r"([A-Z][a-z]?)([0-9]*)", formula or ""))
    if not matches or "".join(match.group(0) for match in matches) != formula:
        return None
    counts = Counter()
    for match in matches:
        symbol, amount = match.groups()
        counts[symbol] += int(amount or "1")
    return counts


def retriever_cache_is_valid(seed: int, retriever_dir: Path) -> bool:
    """Check the exact cache contract before deciding whether retriever DDP is needed."""
    weights_dir = retriever_dir / f"seed_{seed}" / "checkpoints"
    expected = {
        "version": RETRIEVER_VERSION,
        "seed": seed,
        "train_cache": source_signature(TRAIN_CACHE),
        "config": source_signature(RETRIEVER_CONFIG),
    }
    try:
        cached = json.loads((weights_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        cached == expected
        and (weights_dir / "mol_enc.pt").is_file()
        and (weights_dir / "spec_enc.pt").is_file()
    )


def _visible_gpu_ids() -> list[str]:
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is None or value.strip().lower() in {"", "all"}:
        try:
            import torch
            return [str(index) for index in range(torch.cuda.device_count())]
        except Exception:
            return []
    if value.strip().lower() in {"-1", "nodevfiles", "no"}:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _distributed_entry(local_rank: int, world_size: int, argv: list[str]) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    worker_args = list(argv)
    if "--distributed-worker" not in worker_args:
        worker_args.append("--distributed-worker")
    result = main(worker_args)
    if result:
        raise RuntimeError(f"MADGEN DDP worker {local_rank} returned {result}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MADGEN 的 NIST20 训练与推理适配器")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--retriever-dir", type=Path, default=DEFAULT_RETRIEVER_DIR,
                        help="NIST20 train-only scaffold retriever 缓存目录")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--retrieval-top-k", type=int, default=100,
                        help="MADGEN 论文式 scaffold 频次聚合的候选数")
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=int(os.environ.get("MADGEN_INFERENCE_BATCH_SIZE", "128")),
        help="每张 GPU 一次并行生成的谱图数；显存不足时会自动拆分",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="只写预测；由统一复现入口集中评测")
    parser.add_argument("--prepare-only", action="store_true",
                        help="准备共享 NIST20 检索缓存；推理阶段再准备所需生成权重")
    parser.add_argument("--train-generator", action="store_true",
                        help="在 NIST20 train split 上从随机初始化训练生成器")
    parser.add_argument("--train-only", action="store_true",
                        help="训练生成器后退出，不对 test split 推理")
    parser.add_argument("--force-retrain-generator", action="store_true",
                        help="删除该 seed 的旧 NIST20 生成权重，再从头训练生成器")
    parser.add_argument("--force-retrain-retriever", action="store_true",
                        help="清理该 seed 的旧权重与续训状态，在 NIST20 train split 上从头训练")
    parser.add_argument("--n-steps", type=int)
    parser.add_argument("--runtime-ready", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--distributed-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prepare-generator-data-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.top_k < 1 or args.retrieval_top_k < 1 or args.inference_batch_size < 1 or (
        args.n_steps is not None and args.n_steps < 1
    ):
        raise ValueError(
            "--top-k、--retrieval-top-k、--inference-batch-size 和 --n-steps 必须大于零"
        )
    if args.train_only and not args.train_generator:
        raise ValueError("--train-only 必须与 --train-generator 一起使用")
    if args.force_retrain_retriever and not args.train_generator:
        raise ValueError("--force-retrain-retriever 必须与 --train-generator 一起使用")
    if args.train_generator and not args.train_only and not args.prepare_only:
        raise ValueError("请使用 --train-only 单独训练生成器，再运行推理。")
    inference_threads = None
    if not args.train_generator and not args.train_only and not args.prepare_only:
        inference_threads = int(os.environ.get("MADGEN_CPU_THREADS_PER_GPU", "2"))
        if inference_threads < 1:
            raise ValueError("MADGEN_CPU_THREADS_PER_GPU 必须大于零")
        os.environ["OMP_NUM_THREADS"] = str(inference_threads)
        os.environ["MKL_NUM_THREADS"] = str(inference_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _install_madgen_logging(args)
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    args.retriever_dir = args.retriever_dir.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
    madgen_source = str(ROOT / "baselines" / "MADGEN")
    retriever_source = str(ROOT / "baselines" / "MADGEN" / "scaffold_retrieval")
    madgen_probe = (
        f"import sys; sys.path.insert(0, {madgen_source!r}); "
        f"sys.path.insert(0, {retriever_source!r}); "
        "import sys, importlib.metadata as metadata, torch, rdkit, dgl, "
        "torch_geometric, pytorch_lightning, dgllife, myopic_mces, dataset, utils; "
        "from torch_geometric.data import Batch; "
        "from src.data.msgym_dataset import MsGymDataModule; "
        "from src.analysis.rdkit_functions import build_molecule; "
        "from src.frameworks.markov_bridge import MarkovBridge; "
        "assert sys.version_info[:2] == (3, 9); "
        "assert torch.__version__ == '2.1.2+cu118'; "
        "assert torch.version.cuda == '11.8'; "
        "assert metadata.version('dgl') == '1.1.2+cu118'"
    )
    if os.environ.get("MADGEN_USE_CURRENT_ENV") == "1":
        runtime_ready = True
    else:
        runtime_ready = ensure_conda_runtime(
            "madgen",
            madgen_probe,
            [
                "env", "create", "-f", str(ROOT / "baselines" / "MADGEN" / "environment.yml"),
                "--override-channels", "-c", "conda-forge", "-y",
            ],
            [
                ["conda", "--override-channels", "-c", "conda-forge", "rdkit=2022.03.5", "pip"],
                [
                    "python", "-m", "pip", "install", "--no-cache-dir", "-r",
                    str(ROOT / "baselines" / "MADGEN" / "requirements.txt"),
                ],
            ],
            "--runtime-ready",
            root=ROOT,
            python_version=(3, 9),
            use_micromamba=True,
        )
    if not runtime_ready:
        return 0
    prediction_lock = None
    if (
        inference_threads is not None
        and not args.distributed_worker
        and not args.prepare_generator_data_only
    ):
        prediction_lock = _acquire_prediction_lock(args.output)
    generator_checkpoint = args.checkpoint
    uses_nist20_generator = bool(
        generator_checkpoint
        and generator_checkpoint.resolve().is_relative_to(MADGEN_GENERATOR_DIR.resolve())
    )
    if not args.train_generator and not uses_nist20_generator:
        _run_with_heartbeat(
            "检查/下载官方 MADGEN checkpoints",
            lambda: prepare_weights(args.checkpoint_dir),
        )
    if args.prepare_only:
        train_path = SPLIT_DIR / "train.json"
        sdf_path = DATA_ROOT / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
        _run_with_heartbeat(
            "准备/复用 NIST20 train 谱图缓存",
            lambda: prepare_train_cache(train_path, sdf_path),
        )
        print("MADGEN 共享训练缓存已准备，可开始按 seed 顺序运行。", flush=True)
        return 0
    checkpoint = generator_checkpoint or args.checkpoint_dir / "msgym.ckpt"
    if not args.train_generator and not checkpoint.is_file():
        raise FileNotFoundError(f"缺少 MADGEN 权重：{checkpoint}")
    if not args.train_only and not args.input.is_file():
        raise FileNotFoundError(
            f"找不到 NIST20 模型输入：{args.input}。请先运行 src/data_processing/prepare_nist20.py。"
        )
    truth_path = PREPARED_DIR / "ground_truth.jsonl"
    if not args.train_only and not args.skip_evaluation and not truth_path.is_file():
        raise FileNotFoundError(f"缺少统一评测真值：{truth_path}；请先运行 src/data_processing/prepare_nist20.py。")
    if args.train_only and not args.force_retrain_generator:
        existing = trained_generator_checkpoint(args.seed)
        if existing is not None:
            print(f"复用 MADGEN NIST20 generator seed {args.seed}：{existing}", flush=True)
            return 0

    # Prepare the large shared cache once in the parent before spawning workers.
    train_path = SPLIT_DIR / "train.json"
    sdf_path = DATA_ROOT / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
    train_cache = _run_with_heartbeat(
        "准备/复用 NIST20 train 谱图缓存",
        lambda: prepare_train_cache(
            train_path, sdf_path, verbose=not args.distributed_worker
        ),
    )

    import torch
    if inference_threads is not None:
        torch.set_num_threads(inference_threads)
    gpu_ids = _visible_gpu_ids()
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"MADGEN GPU 列表中有重复设备：{gpu_ids}")
    visible_gpu_count = torch.cuda.device_count()
    if gpu_ids and visible_gpu_count != len(gpu_ids):
        raise RuntimeError(
            f"MADGEN 计划使用 {len(gpu_ids)} 张 GPU（{', '.join(gpu_ids)}），"
            f"但当前 PyTorch 只检测到 {visible_gpu_count} 张可见 GPU。"
            "请检查 CUDA_VISIBLE_DEVICES 和服务器 GPU 分配。"
        )
    if not args.train_only and not args.train_generator and not args.distributed_worker:
        with args.input.open("rb") as source:
            input_total = sum(1 for line in source if line.strip())
        os.environ["MADGEN_TOTAL_INPUT_ROWS"] = str(input_total)
        run_token = f"{os.getpid()}-{time.time_ns()}"
        os.environ["MADGEN_RUN_TOKEN"] = run_token
        partial_dir = args.output.parent / f"{args.output.name}.ddp_seed_{args.seed}"
        resumed_rows = _run_with_heartbeat(
            "检查并重分配已有预测分片",
            lambda: _prepare_resume_shards(
                partial_dir,
                world_size=max(1, len(gpu_ids)),
                input_path=args.input,
                checkpoint=checkpoint,
                seed=args.seed,
                top_k=args.top_k,
                retrieval_top_k=args.retrieval_top_k,
                inference_batch_size=args.inference_batch_size,
                n_steps=args.n_steps,
                run_token=run_token,
            ),
        )
        print(
            f"MADGEN DDP 中间结果：{partial_dir} | 已保存 {resumed_rows:,}/{input_total:,} 条，"
            f"本次使用 {max(1, len(gpu_ids))} 卡，每卡目标批量 "
            f"{args.inference_batch_size} 条。",
            flush=True,
        )
    cached_retriever = (
        args.train_only
        and args.train_generator
        and not args.force_retrain_retriever
        and retriever_cache_is_valid(args.seed, args.retriever_dir)
    )
    if len(gpu_ids) > 1 and not args.distributed_worker and not cached_retriever:
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1", 0))
            master_port = port_socket.getsockname()[1]
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        print(
            f"MADGEN seed {args.seed} 使用单节点 DDP：GPU " + ", ".join(gpu_ids),
            flush=True,
        )
        worker_argv = list(sys.argv[1:] if argv is None else argv)
        if args.train_generator and "--prepare-generator-data-only" not in worker_argv:
            worker_argv.append("--prepare-generator-data-only")
        _run_with_heartbeat(
            f"启动并等待 {len(gpu_ids)} 卡 MADGEN DDP worker",
            lambda: torch.multiprocessing.spawn(
                _distributed_entry,
                args=(len(gpu_ids), worker_argv),
                nprocs=len(gpu_ids),
                join=True,
            ),
            heartbeat=False,
        )
        if args.train_generator:
            dataset_dir = MADGEN_GENERATOR_DATA_DIR / f"seed_{args.seed}" / "nist20"
            dataset_pickle = dataset_dir.parent / "nist20.pkl"
            checkpoint = train_nist20_generator(
                args.seed, dataset_pickle, dataset_dir, gpu_ids,
                force=args.force_retrain_generator,
            )
            print(f"MADGEN NIST20 generator seed {args.seed} 已完成：{checkpoint}", flush=True)
        return 0
    if cached_retriever and len(gpu_ids) > 1 and not args.distributed_worker:
        print(
            f"MADGEN retriever seed {args.seed} 缓存有效，跳过检索器 DDP；"
            f"生成器训练仍使用全部可见 GPU：{', '.join(gpu_ids)}。",
            flush=True,
        )

    sys.path.insert(0, str(ROOT / "baselines" / "MADGEN"))
    sys.path.insert(0, str(ROOT / "baselines" / "MADGEN" / "scaffold_retrieval"))
    try:
        import numpy as np
        import torch
        import dgl
        import dataset as retriever_dataset
        import utils as retriever_utils
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        from torch_geometric.data import Batch
        from torch.nn import functional as F
        from src.analysis.rdkit_functions import build_molecule
        from src.data.msgym_dataset import (
            add_missing_atoms,
            atom_decoder,
            molecule_to_pyg_graph,
        )
        from src.frameworks.markov_bridge import MarkovBridge
    except ImportError as exc:
        raise RuntimeError(f"MADGEN 原仓库模块导入失败：{exc}") from exc

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if distributed else 1
    if distributed:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "MADGEN 检索器训练和生成需要 CUDA；当前进程没有可用 GPU，"
            "请检查 NVIDIA 驱动、CUDA 环境和 CUDA_VISIBLE_DEVICES。"
        )
    torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device("cuda", local_rank if distributed else 0)
    gpu = torch.cuda.get_device_properties(device)
    if rank == 0:
        print(
            f"MADGEN seed {args.seed} 使用 {len(gpu_ids) or 1} 张 GPU；"
            f"每卡 {gpu.name}，显存 {gpu.total_memory / 1024**3:.1f} GiB",
            flush=True,
        )

    data_dict, precursor_types = _run_with_heartbeat(
        "读取并解析 NIST20 检索训练谱图",
        lambda: load_retriever_training_data(
            train_cache, np, Chem, verbose=rank == 0
        ),
    )
    params = load_retriever_params(precursor_types)
    params["seed"] = args.seed
    configured_batch = int(params["batch_size_train_contr"])
    params["global_batch_size_train_contr"] = configured_batch
    params["batch_size_train_contr"] = max(1, configured_batch // (len(gpu_ids) or 1))
    configured_candidate_batch = int(params["batch_size_train_contr_cand"])
    params["batch_size_train_contr_cand"] = max(
        1, configured_candidate_batch // (len(gpu_ids) or 1)
    )
    if rank == 0 and distributed:
        print(
            f"MADGEN 对比学习全局 batch={params['batch_size_train_contr'] * len(gpu_ids)} "
            f"（每卡 {params['batch_size_train_contr']}，配置目标 {configured_batch}）",
            flush=True,
        )
    molgraph_dict, candidate_smiles, molecule_candidates = _run_with_heartbeat(
        "构建 train-only scaffold 图和分子式索引",
        lambda: prepare_scaffold_graphs(
            data_dict, params, torch.device("cpu"), retriever_dataset, Chem,
            CalcMolFormula, verbose=rank == 0,
        ),
    )
    builder = SimpleNamespace(
        data_dict=data_dict,
        mol_dict={},
        molgraph_dict=molgraph_dict,
        fp_dict={},
        split_dict={"train": [], "test": []},
        cand_dict_train={},
        cand_molgraph_dict={},
    )
    mol_encoder, spec_encoder = _run_with_heartbeat(
        (
            "从 NIST20 train split 重训 contrastive retriever"
            if args.force_retrain_retriever
            else "复用或训练 NIST20 contrastive retriever"
        ),
        lambda: train_or_load_retriever(
            args.seed, args.retriever_dir, params, builder, molgraph_dict,
            candidate_smiles, device, np, torch,
            force_retrain=args.force_retrain_retriever,
        ),
    )
    if distributed:
        _run_with_heartbeat(
            "等待所有 rank 完成检索器加载/训练",
            torch.distributed.barrier,
        )
        world_size = torch.distributed.get_world_size()
        embedding_chunk_size = (len(candidate_smiles) + world_size - 1) // world_size
        local_indices = list(range(rank, len(candidate_smiles), world_size))
        local_smiles = [candidate_smiles[index] for index in local_indices]
        local_embeddings = _run_with_heartbeat(
            f"计算本卡 scaffold embedding（{len(local_smiles):,} 个）",
            lambda: embed_scaffolds(
                local_smiles, molgraph_dict, mol_encoder, device, dgl, torch, F
            ),
        ).to(device)
        feature_size = int(local_embeddings.shape[1])
        padded_embeddings = torch.zeros(
            (embedding_chunk_size, feature_size), device=device,
            dtype=local_embeddings.dtype,
        )
        padded_embeddings[:len(local_embeddings)] = local_embeddings
        gathered_embeddings = [torch.empty_like(padded_embeddings) for _ in range(world_size)]
        _run_with_heartbeat(
            "汇总各 GPU 的 scaffold embedding",
            lambda: torch.distributed.all_gather(
                gathered_embeddings, padded_embeddings
            ),
        )
        candidate_embeddings = torch.empty(
            (len(candidate_smiles), feature_size), dtype=local_embeddings.dtype,
        )
        for source_rank, source_embeddings in enumerate(gathered_embeddings):
            source_count = len(range(source_rank, len(candidate_smiles), world_size))
            candidate_embeddings[source_rank::world_size] = source_embeddings[:source_count].cpu()
    else:
        candidate_embeddings = _run_with_heartbeat(
            f"计算 scaffold embedding（{len(candidate_smiles):,} 个）",
            lambda: embed_scaffolds(
                candidate_smiles, molgraph_dict, mol_encoder, device, dgl, torch, F
            ),
        )
    candidate_compositions = []
    def index_retrieval_candidates():
        for smiles in candidate_smiles:
            molecule = Chem.MolFromSmiles(smiles)
            candidate_compositions.append(Counter(
                atom.GetSymbol() for atom in molecule.GetAtoms()
            ) if molecule is not None else Counter())
        scaffold_index = {smiles: index for index, smiles in enumerate(candidate_smiles)}
        indexed = {}
        for candidate in molecule_candidates:
            counts = formula_counts(candidate["formula"] or "")
            index = scaffold_index.get(candidate["scaffold_smiles"])
            if counts is None or index is None:
                continue
            formula_key = tuple(sorted(counts.items()))
            indexed.setdefault(formula_key, []).append(
                (index, candidate["smiles"], candidate["scaffold_smiles"])
            )
        return indexed

    candidates_by_formula = _run_with_heartbeat(
        "建立候选分子的分子式索引",
        index_retrieval_candidates,
    )

    allowed = set(atom_decoder)
    formula_candidate_cache = {}

    def retrieve_scaffolds(rows):
        """Retrieve scaffolds for a chunk with one batched spectrum-encoder call."""
        results = [(None, None, None) for _ in rows]
        queries = []
        for row_index, row in enumerate(rows):
            formula = formula_counts(row.get("formula", ""))
            if formula is None:
                results[row_index] = (None, "invalid_formula", None)
                continue
            peaks = row.get("peaks")
            if not isinstance(peaks, list) or not peaks:
                results[row_index] = (None, "missing_peaks", None)
                continue
            formula_key = tuple(sorted(formula.items()))
            if formula_key not in formula_candidate_cache:
                formula_candidate_cache[formula_key] = [
                    candidate
                    for candidate in candidates_by_formula.get(formula_key, [])
                    if candidate_compositions[candidate[0]]
                    and all(
                        formula.get(symbol, 0) >= count
                        for symbol, count in candidate_compositions[candidate[0]].items()
                    )
                    and all(
                        symbol in allowed
                        for symbol in candidate_compositions[candidate[0]]
                    )
                ]
            formula_candidates = formula_candidate_cache[formula_key]
            if not formula_candidates:
                results[row_index] = (
                    None, "no_exact_formula_train_candidates", None
                )
                continue
            mz_intensity = []
            for peak in peaks:
                if not isinstance(peak, (list, tuple)) or len(peak) < 2:
                    continue
                try:
                    mz, intensity = float(peak[0]), float(peak[1])
                except (TypeError, ValueError):
                    continue
                if 1 <= mz < params["max_mz"] + 1 and intensity > 0:
                    mz_intensity.append((intensity, mz))
            if not mz_intensity:
                results[row_index] = (None, "missing_valid_peaks", None)
                continue
            queries.append((row_index, formula_candidates, mz_intensity))

        if not queries:
            return results
        query_mz, query_int, query_pad, query_lengths = retriever_utils.get_ms_array_batch(
            [np.asarray(query[2], dtype=np.float32) for query in queries],
            "log10over3", params["max_mz"], params["resolution"],
        )
        with torch.inference_mode():
            query_embeddings = spec_encoder(
                query_mz.to(device=device, dtype=torch.float32),
                query_int.to(device=device, dtype=torch.float32),
                query_pad.to(device=device), query_lengths,
            )
            query_embeddings = F.normalize(query_embeddings, dim=-1).cpu()

        for query_index, (row_index, formula_candidates, _) in enumerate(queries):
            scaffold_indices = torch.as_tensor(
                [candidate[0] for candidate in formula_candidates], dtype=torch.long
            )
            scores = candidate_embeddings[scaffold_indices] @ query_embeddings[query_index]
            ranked = sorted(
                (
                    (float(scores[index].item()), candidate[1], candidate[2])
                    for index, candidate in enumerate(formula_candidates)
                ),
                key=lambda item: (-item[0], item[1]),
            )[:args.retrieval_top_k]
            scaffold_frequency = Counter(item[2] for item in ranked)
            scaffold_best_score = {}
            for score, _, scaffold_smiles in ranked:
                scaffold_best_score[scaffold_smiles] = max(
                    score, scaffold_best_score.get(scaffold_smiles, float("-inf"))
                )
            selected_scaffold = min(
                scaffold_frequency,
                key=lambda smiles: (
                    -scaffold_frequency[smiles],
                    -scaffold_best_score[smiles],
                    smiles,
                ),
            )
            results[row_index] = (
                selected_scaffold, None, scaffold_best_score[selected_scaffold]
            )
        return results

    def retrieve_scaffold(row):
        return retrieve_scaffolds([row])[0]

    needs_nist20_dataset = args.train_generator or uses_nist20_generator
    generator_dataset = [None, None, None]
    if needs_nist20_dataset and (not distributed or rank == 0):
        try:
            validation_path = SPLIT_DIR / "validation.json"
            cached_dataset = _run_with_heartbeat(
                "检查 NIST20 generator 图数据缓存",
                lambda: cached_generator_dataset(
                    args.seed, train_path, validation_path, sdf_path,
                    args.retriever_dir,
                ),
            )
            if cached_dataset is not None:
                dataset_pickle, dataset_root = cached_dataset
                print(f"复用 MADGEN NIST20 generator 图数据：{dataset_pickle}", flush=True)
            else:
                sys.path.insert(0, str(ROOT / "src" / "data_processing"))
                try:
                    import prepare_nist20
                except ImportError as exc:
                    raise RuntimeError("无法加载 NIST20 validation 谱图读取器") from exc
                def retrieve_validation_scaffolds():
                    validation_scaffolds = {}
                    for inchikey, molecule in prepare_nist20.iter_json_object(validation_path):
                        for spectrum_index, spectrum in enumerate(molecule.get("spectra", []), start=1):
                            spectrum_id = spectrum.get("id")
                            if spectrum_id is None or not str(spectrum_id).strip():
                                spectrum_id = spectrum_index
                            identifier = f"{inchikey}:{spectrum_id}"
                            scaffold, reason, _ = retrieve_scaffold({
                                "formula": molecule.get("formula"),
                                "peaks": spectrum.get("peaks"),
                            })
                            if scaffold and reason is None:
                                validation_scaffolds[identifier] = scaffold
                    return validation_scaffolds

                validation_scaffolds = _run_with_heartbeat(
                    "为 validation 谱图检索条件 scaffold",
                    retrieve_validation_scaffolds,
                )
                dataset_pickle, dataset_root = _run_with_heartbeat(
                    "构建并缓存 NIST20 generator train/validation 图数据",
                    lambda: prepare_generator_dataset(
                        args.seed, train_path, validation_path, sdf_path,
                        validation_scaffolds, args.retriever_dir, atom_decoder, Chem,
                    ),
                )
            generator_dataset = [str(dataset_pickle), str(dataset_root), None]
        except Exception as exc:
            if not distributed:
                raise
            generator_dataset = [None, None, f"{type(exc).__name__}: {exc}"]
    if distributed and needs_nist20_dataset:
        _run_with_heartbeat(
            "等待 NIST20 generator 图数据准备并同步到各 GPU",
            lambda: torch.distributed.broadcast_object_list(
                generator_dataset, src=0
            ),
        )
        if generator_dataset[2]:
            raise RuntimeError(f"准备 MADGEN NIST20 生成器数据失败：{generator_dataset[2]}")

    if args.prepare_generator_data_only:
        if distributed:
            torch.distributed.destroy_process_group()
        return 0

    if args.train_generator:
        if distributed:
            raise RuntimeError(
                "MADGEN generator 必须在检索器 DDP 进程退出后启动；"
                "请从统一复现入口运行。"
            )
        # Free retriever weights before Lightning allocates all visible GPUs.
        mol_encoder.to("cpu")
        spec_encoder.to("cpu")
        del mol_encoder, candidate_embeddings
        torch.cuda.empty_cache()
        checkpoint = train_nist20_generator(
            args.seed, Path(generator_dataset[0]), Path(generator_dataset[1]),
            gpu_ids, force=args.force_retrain_generator,
        )
        uses_nist20_generator = True
        if args.train_only:
            return 0

    if uses_nist20_generator:
        model = load_nist20_generator(
            checkpoint, Path(generator_dataset[0]), Path(generator_dataset[1]),
            device, torch,
        )
    else:
        model = _run_with_heartbeat(
            "加载官方 MADGEN checkpoint 并移至 GPU",
            lambda: MarkovBridge.load_from_checkpoint(
                str(checkpoint), map_location="cpu"
            ).to(device).eval(),
        )
    if args.n_steps is not None:
        model.T = args.n_steps

    def predict_batch(pending):
        if not pending:
            return
        split_after_oom = False
        try:
            batch = Batch.from_data_list([item["graph"] for item in pending]).to(device)
            candidates = _generate_candidate_smiles(
                model, batch, len(pending), args.top_k,
                build_molecule, atom_decoder, Chem, torch,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        except RuntimeError as exc:
            message = str(exc).lower()
            is_cuda_oom = device.type == "cuda" and (
                "out of memory" in message or "cublas_status_alloc_failed" in message
            )
            if not is_cuda_oom or len(pending) == 1:
                raise
            split_after_oom = True
        if split_after_oom:
            # Drop references before recursing so empty_cache can release the
            # failed dense batch's allocations.
            batch = None
            candidates = None
            generated_batch = None
            torch.cuda.empty_cache()
            midpoint = len(pending) // 2
            print(
                f"MADGEN 推理批次：GPU 显存不足，自动将批次 "
                f"{len(pending)} 拆分为 {midpoint}+{len(pending) - midpoint}。",
                flush=True,
            )
            yield from predict_batch(pending[:midpoint])
            yield from predict_batch(pending[midpoint:])
            return
        finished_at = time.perf_counter()
        for index, item in enumerate(pending):
            yield dict(
                _order=item["order"],
                sample_id=item["sample_id"],
                candidates=candidates[index],
                inference_seconds=finished_at - item["start"],
                retrieved_scaffold=item["scaffold_smiles"],
                retrieval_score=item["retrieval_score"],
            )

    def predict_rows(completed_orders=None, on_start=None):
        completed_orders = completed_orders or set()
        pending = []
        input_batch = []

        def process_input_batch(entries):
            checked = []
            retrieval_entries = []
            for input_index, row in entries:
                sample_id = row["sample_id"]
                if on_start is not None:
                    on_start(input_index, sample_id)
                started = time.perf_counter()
                formula = row.get("formula")
                reason = None
                if not isinstance(formula, str) or not formula:
                    reason = "missing_formula"
                counts = formula_counts(formula or "")
                if counts is None:
                    reason = reason or "invalid_formula"
                formula_atoms = [
                    symbol for symbol, count in (counts or {}).items()
                    if symbol != "H" for _ in range(count)
                ]
                if not formula_atoms or any(
                    symbol not in allowed for symbol in formula_atoms
                ):
                    reason = reason or "unsupported_atom_type"
                peaks = row.get("peaks")
                if not isinstance(peaks, list) or not peaks:
                    reason = reason or "missing_peaks"
                checked.append({
                    "order": input_index,
                    "row": row,
                    "sample_id": sample_id,
                    "started": started,
                    "formula_atoms": formula_atoms,
                    "reason": reason,
                })
                if reason is None:
                    retrieval_entries.append(len(checked) - 1)

            retrieval_results = retrieve_scaffolds([
                checked[index]["row"] for index in retrieval_entries
            ])
            for checked_index, (scaffold_smiles, reason, retrieval_score) in zip(
                retrieval_entries, retrieval_results
            ):
                checked[checked_index].update({
                    "scaffold_smiles": scaffold_smiles,
                    "retrieval_score": retrieval_score,
                    "reason": reason,
                })

            for item in checked:
                input_index = item["order"]
                sample_id = item["sample_id"]
                row = item["row"]
                reason = item["reason"]
                scaffold_smiles = item.get("scaffold_smiles")
                if reason:
                    yield dict(
                        _order=input_index, sample_id=sample_id, candidates=[],
                        inference_seconds=time.perf_counter() - item["started"],
                        status=reason,
                    )
                    continue

                scaffold = Chem.MolFromSmiles(scaffold_smiles)
                if scaffold is None:
                    reason = "invalid_retrieved_scaffold"
                elif any(
                    Counter(item["formula_atoms"]).get(symbol, 0) < count
                    for symbol, count in Counter(
                        atom.GetSymbol() for atom in scaffold.GetAtoms()
                    ).items()
                ):
                    reason = "scaffold_exceeds_formula"
                if reason:
                    yield dict(
                        _order=input_index, sample_id=sample_id, candidates=[],
                        inference_seconds=time.perf_counter() - item["started"],
                        status=reason,
                    )
                    continue

                peak_array = np.asarray(row["peaks"], dtype=float)
                if peak_array.ndim != 2 or peak_array.shape[1] != 2:
                    raise ValueError(f"{sample_id} 峰数据形状错误")
                scaffold_with_atoms = add_missing_atoms(
                    scaffold, item["formula_atoms"]
                )
                graph = molecule_to_pyg_graph(
                    scaffold_with_atoms, atom_decoder, scaffold_smiles, peak_array
                )
                if graph.edge_index.shape[1] == 0:
                    yield dict(
                        _order=input_index, sample_id=sample_id, candidates=[],
                        inference_seconds=time.perf_counter() - item["started"],
                        status="scaffold_without_bonds",
                    )
                    continue
                graph.p_x = graph.x.clone()
                graph.p_edge_index = graph.edge_index.clone()
                graph.p_edge_attr = graph.edge_attr.clone()
                pending.append({
                    "order": input_index,
                    "sample_id": sample_id,
                    "graph": graph,
                    "start": item["started"],
                    "scaffold_smiles": scaffold_smiles,
                    "retrieval_score": item["retrieval_score"],
                })
                if len(pending) >= args.inference_batch_size:
                    yield from predict_batch(pending)
                    pending.clear()

        for input_index, row in _iter_assigned_jsonl(
            args.input, rank, world_size, completed_orders
        ):
            input_batch.append((input_index, row))
            if len(input_batch) >= args.inference_batch_size:
                yield from process_input_batch(input_batch)
                input_batch = []
        if input_batch:
            yield from process_input_batch(input_batch)
        if pending:
            yield from predict_batch(pending)

    # Keep generator sampling identical whether the retriever was just trained
    # or loaded from cache; retriever training must not advance this RNG stream.
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    def public_predictions(records):
        for record in records:
            record.pop("_order", None)
            yield record

    if distributed:
        partial_dir = args.output.parent / f"{args.output.name}.ddp_seed_{args.seed}"
        _write_resumable_predictions(
            partial_dir=partial_dir,
            rank=rank,
            world_size=world_size,
            run_token=os.environ.get("MADGEN_RUN_TOKEN", ""),
            input_total=int(os.environ["MADGEN_TOTAL_INPUT_ROWS"]),
            seed=args.seed,
            predict_rows=predict_rows,
        )
        _run_with_heartbeat(
            "等待所有 GPU 完成预测分片",
            torch.distributed.barrier,
        )
        merge_error = None
        if rank == 0:
            try:
                def merge_prediction_shards():
                    merged = []
                    for source_rank in range(world_size):
                        source_path = partial_dir / f"rank_{source_rank}.jsonl"
                        merged.extend(read_jsonl(source_path))
                    merged.sort(key=lambda row: row["_order"])
                    write_jsonl_atomic(args.output, public_predictions(merged))
                    _write_json_atomic(
                        partial_dir / "progress.json",
                        {
                            "seed": args.seed,
                            "status": "completed",
                            "completed": len(merged),
                            "total": int(os.environ["MADGEN_TOTAL_INPUT_ROWS"]),
                            "updated_at": time.time(),
                        },
                    )
                    return len(merged)

                _run_with_heartbeat(
                    "读取、排序并写入多卡预测结果",
                    merge_prediction_shards,
                )
            except Exception as exc:
                merge_error = f"{type(exc).__name__}: {exc}"
        merge_status = [merge_error]
        _run_with_heartbeat(
            "同步多卡预测结果合并状态",
            lambda: torch.distributed.broadcast_object_list(merge_status, src=0),
        )
        if merge_status[0]:
            raise RuntimeError(f"MADGEN 多卡预测合并失败：{merge_status[0]}")
        if rank == 0 and not args.skip_evaluation:
            _run_with_heartbeat(
                "评测 MADGEN 预测结果",
                lambda: evaluate_available_predictions(ROOT, "MADGEN", args.output),
            )
        _run_with_heartbeat(
            "等待各 GPU 完成退出同步",
            torch.distributed.barrier,
        )
        torch.distributed.destroy_process_group()
        return 0

    partial_dir = args.output.parent / f"{args.output.name}.ddp_seed_{args.seed}"
    _write_resumable_predictions(
        partial_dir=partial_dir,
        rank=0,
        world_size=1,
        run_token=os.environ.get("MADGEN_RUN_TOKEN", ""),
        input_total=int(os.environ["MADGEN_TOTAL_INPUT_ROWS"]),
        seed=args.seed,
        predict_rows=predict_rows,
    )
    def finalize_single_gpu_predictions():
        merged = sorted(
            read_jsonl(partial_dir / "rank_0.jsonl"),
            key=lambda row: row["_order"],
        )
        write_jsonl_atomic(args.output, public_predictions(merged))
        _write_json_atomic(
            partial_dir / "progress.json",
            {
                "seed": args.seed,
                "status": "completed",
                "completed": len(merged),
                "total": int(os.environ["MADGEN_TOTAL_INPUT_ROWS"]),
                "updated_at": time.time(),
            },
        )
        return len(merged)

    _run_with_heartbeat(
        "整理并写入最终预测文件",
        finalize_single_gpu_predictions,
    )
    if not args.skip_evaluation:
        _run_with_heartbeat(
            "评测 MADGEN 预测结果",
            lambda: evaluate_available_predictions(ROOT, "MADGEN", args.output),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
