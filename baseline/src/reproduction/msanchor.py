#!/usr/bin/env python3
"""Train and run the paper-described MSAnchor pipeline on the NIST20 split."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REPRO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines" / "MSAnchor"))

DEFAULT_INPUT = ROOT / "data" / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "Results" / "NIST20_baselines" / "predictions" / "msanchor" / "msanchor.jsonl"
DEFAULT_SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
DEFAULT_SDF = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
DEFAULT_RUN_DIR = ROOT / "data" / "Results" / "NIST20_baselines" / "MSAnchor"
DEFAULT_CACHE = DEFAULT_RUN_DIR / "training" / "nist20_train_validation.sqlite3"
DEFAULT_SEED = 42
ADAPTER_VERSION = 2


class StatusLog:
    def __init__(self, path: Path, rank: int):
        self.rank = rank
        self.path = path
        self.handle = None
        if rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = path.open("a", encoding="utf-8", buffering=1)

    def write(self, message: str) -> None:
        if self.rank == 0:
            print(message, flush=True)
            self.handle.write(message + "\n")

    def close(self):
        if self.handle:
            self.handle.close()


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="MSAnchor NIST20 train / inference adapter")
    parser.add_argument("--train", action="store_true", help="训练 MSAnchor 两阶段模型")
    parser.add_argument("--infer", action="store_true", help="在 model_input.jsonl 上生成候选")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--log-file", type=Path,
        help="Optional status-log path; defaults to run_dir/logs/... when omitted.",
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--stage2-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true", help="用 NIST20 train/validation 的少量分子跑通训练和推理")
    parser.add_argument("--runtime-ready", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--distributed-worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def runtime_ready(args) -> bool:
    from common import ensure_conda_runtime

    env_name = os.environ.get("MSANCHOR_CONDA_ENV", "pytorch")
    probe = (
        "import sys, torch; from rdkit import Chem; "
        "assert sys.version_info >= (3, 9); "
        "assert tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) >= (2, 0)"
    )
    setup_commands = [
        ["python", "-m", "pip", "install", "torch==2.3.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
        ["python", "-m", "pip", "install", "rdkit==2024.9.6"],
    ]
    return ensure_conda_runtime(
        env_name,
        probe,
        ["create", "-y", "-c", "conda-forge", "-n", env_name, "python=3.9", "rdkit=2024.09.4"],
        setup_commands,
        "--runtime-ready",
        root=ROOT,
        python_version=(3, 9),
    )


def visible_gpu_count(torch) -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def maybe_launch_distributed(args, gpu_count: int) -> int | None:
    if args.smoke or gpu_count <= 1 or args.distributed_worker or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return None
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(gpu_count),
        str(Path(__file__).resolve()),
        *(sys.argv[1:] if args is None else sys.argv[1:]),
        "--distributed-worker",
    ]
    return subprocess.run(command, cwd=ROOT, env=os.environ.copy(), check=False).returncode


def init_distributed(torch, args) -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, world_size, local_rank, device


def set_seed(seed: int, rank: int = 0) -> None:
    import numpy as np
    import torch

    value = seed + rank
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def checkpoint_state(model):
    return model.module if hasattr(model, "module") else model


def save_checkpoint(torch, path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def checkpoint_config_differences(
    saved: Any,
    current: dict[str, Any],
    *,
    runtime_fields: set[str],
) -> tuple[dict[str, tuple[Any, Any]], dict[str, tuple[Any, Any]]]:
    """Compare method settings while allowing hardware-topology changes on resume."""
    if not isinstance(saved, dict):
        return {"training_config": (saved, current)}, {}
    keys = set(saved) | set(current)
    changed = {
        key: (saved.get(key), current.get(key))
        for key in sorted(keys)
        if key not in runtime_fields and saved.get(key) != current.get(key)
    }
    runtime_changed = {
        key: (saved.get(key), current.get(key))
        for key in sorted(keys)
        if key in runtime_fields and saved.get(key) != current.get(key)
    }
    return changed, runtime_changed


def format_config_changes(changes: dict[str, tuple[Any, Any]]) -> str:
    return ", ".join(
        f"{key}: checkpoint={old!r}, current={new!r}"
        for key, (old, new) in changes.items()
    )


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def cache_signature(train_path: Path, validation_path: Path, sdf_path: Path) -> dict[str, Any]:
    return {
        "adapter_version": ADAPTER_VERSION,
        "train": {"size": train_path.stat().st_size, "mtime_ns": train_path.stat().st_mtime_ns},
        "validation": {"size": validation_path.stat().st_size, "mtime_ns": validation_path.stat().st_mtime_ns},
        "sdf": {"size": sdf_path.stat().st_size, "mtime_ns": sdf_path.stat().st_mtime_ns},
    }


def log_cache_exclusions(log: StatusLog, stats: dict[str, Any] | None) -> None:
    if not stats:
        return
    missing_molecules = int(stats.get("skipped_missing_structure_molecules", 0))
    invalid_graphs = int(stats.get("skipped_invalid_graph_molecules", 0))
    if missing_molecules:
        reasons = stats.get("structure_recovery_reasons", {})
        reason_summary = ", ".join(
            f"{reason}={count}" for reason, count in sorted(reasons.items())
        )
        log.write(
            f"MSAnchor 数据准备：{missing_molecules:,} 个 train/validation 分子 "
            f"（{int(stats.get('skipped_missing_structure_spectra', 0)):,} 条谱图）"
            f"在 NIST20 SDF 中没有通过 InChIKey 校验的结构，已跳过；原因：{reason_summary or '未分类'}。"
        )
    if invalid_graphs:
        log.write(
            f"MSAnchor 数据准备：另有 {invalid_graphs:,} 个分子未通过当前图表示或分子式校验，已跳过。"
        )


def ensure_training_cache(args, log: StatusLog, *, smoke: bool = False):
    from msanchor_model import records_for_cache

    train_path = args.split_dir / "train.json"
    validation_path = args.split_dir / "validation.json"
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError("MSAnchor 需要现有的 NIST20 分子级 train.json 和 validation.json；先运行 --prepare-data。")
    for required in (train_path, validation_path, args.sdf):
        if not required.is_file():
            raise FileNotFoundError(f"MSAnchor 数据文件不存在：{required}")
    meta_path = args.cache.with_suffix(".meta.json")
    expected = cache_signature(train_path, validation_path, args.sdf)
    if not smoke and args.cache.is_file() and args.cache.stat().st_size and meta_path.is_file():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get("signature") == expected:
                log.write(f"复用 MSAnchor train/validation 特征缓存：{args.cache}")
                log_cache_exclusions(log, metadata.get("cache_stats"))
                return
        except (OSError, ValueError):
            pass
    log.write("构建 MSAnchor NIST20 train/validation 图与谱图缓存；test split 不参与训练。")
    cache_stats = records_for_cache(
        train_path,
        validation_path,
        args.cache,
        args.sdf,
        max_molecules_per_split=8 if smoke else None,
    )
    log_cache_exclusions(log, cache_stats)
    if not smoke:
        temporary = meta_path.with_name(meta_path.name + ".tmp")
        temporary.write_text(json.dumps({
            "signature": expected,
            "cache_stats": cache_stats,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(meta_path)


def model_config(smoke: bool = False) -> dict[str, int]:
    return {"width": 32 if smoke else 256, "layers": 1 if smoke else 4, "heads": 4 if smoke else 8}


def dataloader(torch, dataset, batch_size: int, rank: int, world_size: int, workers: int, collate_fn, *, shuffle: bool):
    from torch.utils.data import DataLoader, DistributedSampler

    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle, drop_last=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=shuffle,
        collate_fn=collate_fn,
    ), sampler


def next_batch(iterator, loader, sampler, epoch: int):
    try:
        return next(iterator), iterator, epoch
    except StopIteration:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)
        iterator = iter(loader)
        return next(iterator), iterator, epoch


def move_batch(batch: dict[str, Any], device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def maybe_autocast(torch, device):
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled)


def build_stage1(args, torch, vocabulary, config, device):
    from msanchor_model import AEMSTransformer

    model = AEMSTransformer(vocabulary, **config).to(device)
    return torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index]) if torch.distributed.is_initialized() else model


def stage1_train_phase(
    args,
    torch,
    model,
    dataset,
    vocabulary,
    *,
    steps: int,
    phase: str,
    batch_size: int,
    workers: int,
    training_config: dict[str, Any],
    rank: int,
    world_size: int,
    device,
    run_dir: Path,
    log: StatusLog,
    smoke: bool,
    resume_state: dict[str, Any] | None = None,
):
    from functools import partial
    from msanchor_model import collate_stage1

    data_loader, sampler = dataloader(
        torch, dataset, batch_size, rank, world_size, workers,
        partial(collate_stage1, vocabulary=vocabulary), shuffle=True,
    )
    start_step = int(resume_state.get("step", 0)) if resume_state else 0
    sampler_epoch = start_step // max(1, len(data_loader))
    batches_into_epoch = start_step % max(1, len(data_loader))
    if sampler is not None:
        sampler.set_epoch(sampler_epoch)
    iterator = iter(data_loader)
    # Continue at the saved optimizer step. Reconstructing an exact shuffled
    # iterator across process restarts is not reliable, so skip already-consumed
    # batches in the current sampler epoch and preserve the optimizer/model state.
    for _ in range(batches_into_epoch):
        try:
            next(iterator)
        except StopIteration:
            sampler_epoch += 1
            if sampler is not None:
                sampler.set_epoch(sampler_epoch)
            iterator = iter(data_loader)
            next(iterator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    if resume_state and resume_state.get("optimizer_state") is not None:
        optimizer.load_state_dict(resume_state["optimizer_state"])
    core = checkpoint_state(model)
    model.train()
    losses = []
    started = time.monotonic()
    interval = 1 if smoke else 1000
    checkpoint_path = run_dir / f"stage1_seed_{args.seed}.pt"
    with (run_dir / f"stage1_seed_{args.seed}_loss_rank{rank}.csv").open("a", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("phase", "step", "loss", "elapsed_seconds"))
        if csv_file.tell() == 0:
            writer.writeheader()
        for step in range(start_step + 1, steps + 1):
            batch, iterator, sampler_epoch = next_batch(iterator, data_loader, sampler, sampler_epoch)
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with maybe_autocast(torch, device):
                logits = model(batch)
                labels = batch["targets"][:, 1:]
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                    ignore_index=vocabulary["<pad>"],
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step % interval == 0 or step == steps:
                mean_loss = sum(losses) / max(1, len(losses))
                elapsed = time.monotonic() - started
                writer.writerow({"phase": phase, "step": step, "loss": f"{mean_loss:.6f}", "elapsed_seconds": f"{elapsed:.1f}"})
                csv_file.flush()
                if rank == 0:
                    log.write(f"MSAnchor stage 1 {phase}: {step:,}/{steps:,} 步，loss={mean_loss:.4f}，用时 {elapsed / 60:.1f} 分钟")
                    save_checkpoint(torch, checkpoint_path, {
                        "model": core.state_dict(),
                        "vocabulary": vocabulary,
                        "model_config": model_config(smoke),
                        "seed": args.seed,
                        "phase": phase,
                        "step": step,
                        "phase_steps": steps,
                        "loss": mean_loss,
                        "optimizer_state": optimizer.state_dict(),
                        "training_config": training_config,
                        "implementation": __import__("msanchor_model").MSANCHOR_IMPLEMENTATION,
                    })
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                losses.clear()


def train_stage1(args, torch, train_dataset, vocabulary, config, *, rank, world_size, device, run_dir, log, smoke, data_cache_signature):
    from msanchor_model import MSANCHOR_IMPLEMENTATION

    model = build_stage1(args, torch, vocabulary, config, device)
    core = checkpoint_state(model)
    saved_path = run_dir / f"stage1_seed_{args.seed}.pt"
    expected = model_config(smoke)
    if smoke:
        pretrain_steps, finetune_steps = 2, 1
        batch_size, workers = 2, 0
    else:
        pretrain_steps = int(os.environ.get("MSANCHOR_STAGE1_PRETRAIN_STEPS", "100000"))
        finetune_steps = int(os.environ.get("MSANCHOR_STAGE1_FINETUNE_STEPS", "20000"))
        batch_size = int(os.environ.get("MSANCHOR_STAGE1_BATCH_PER_GPU", "128"))
        workers = int(os.environ.get("MSANCHOR_NUM_WORKERS_PER_GPU", "4"))
    training_config = {
        "pretrain_steps": pretrain_steps,
        "finetune_steps": finetune_steps,
        "batch_size_per_gpu": batch_size,
        "global_batch_size": batch_size * world_size,
        "workers_per_gpu": workers,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "optimizer_reset_between_phases": True,
        "seed": args.seed,
        "data_cache": data_cache_signature,
    }
    resume_state: dict[str, Any] | None = None
    if not args.force_retrain and saved_path.is_file():
        checkpoint = torch.load(saved_path, map_location=device)
        config_changes, runtime_changes = checkpoint_config_differences(
            checkpoint.get("training_config"),
            training_config,
            runtime_fields={"global_batch_size", "workers_per_gpu"},
        )
        checkpoint_matches = (
            checkpoint.get("seed") == args.seed
            and checkpoint.get("model_config") == expected
            and checkpoint.get("phase") in {"pretrain", "finetune"}
            and 0 <= int(checkpoint.get("step", -1)) <= int(
                pretrain_steps if checkpoint.get("phase") == "pretrain" else finetune_steps
            )
            and not config_changes
            and checkpoint.get("implementation") == MSANCHOR_IMPLEMENTATION
            and checkpoint.get("vocabulary") == vocabulary
            and isinstance(checkpoint.get("model"), dict)
        )
        if not checkpoint_matches:
            details = []
            if checkpoint.get("seed") != args.seed:
                details.append(f"seed={checkpoint.get('seed')!r}")
            if checkpoint.get("model_config") != expected:
                details.append("model_config 不匹配")
            if checkpoint.get("implementation") != MSANCHOR_IMPLEMENTATION:
                details.append("实现版本不匹配")
            if checkpoint.get("vocabulary") != vocabulary:
                details.append("AEMS vocabulary 不匹配")
            if config_changes:
                details.append("训练配置不匹配：" + format_config_changes(config_changes))
            if not isinstance(checkpoint.get("model"), dict):
                details.append("缺少模型权重")
            raise RuntimeError(
                f"发现 MSAnchor stage 1 checkpoint，但无法安全续训：{saved_path}；"
                + ("；".join(details) or "checkpoint 阶段或 step 无效")
                + "。若确实要从头重训，才使用 --force-retrain。"
            )
        core.load_state_dict(checkpoint["model"])
        resume_state = checkpoint
        phase = checkpoint["phase"]
        step = int(checkpoint["step"])
        if runtime_changes:
            log.write(
                "MSAnchor stage 1 续训时运行配置变化（允许继续，但有效 batch/吞吐可能改变）："
                + format_config_changes(runtime_changes)
            )
        if checkpoint.get("optimizer_state") is None and not (
            phase == "finetune" and step >= finetune_steps
        ):
            log.write(
                f"MSAnchor stage 1 checkpoint 为旧格式：将从 {phase} step {step:,} 恢复模型和步数，"
                "但该 checkpoint 未保存 optimizer 状态，本阶段 AdamW 状态会重新初始化。"
            )
        if phase == "finetune" and step >= finetune_steps:
            log.write(f"复用已完成的 MSAnchor stage 1 checkpoint：{saved_path}")
            return core
        log.write(f"MSAnchor stage 1 从 checkpoint 恢复：phase={phase}，step={step:,}，文件={saved_path}")
    log.write(
        f"MSAnchor stage 1 seed {args.seed}：NIST20 train，预训练 {pretrain_steps:,} 步 + 微调 {finetune_steps:,} 步；"
        f"GPU={world_size if device.type == 'cuda' else 0}，每卡 batch={batch_size}。"
    )
    for phase, steps in (("pretrain", pretrain_steps), ("finetune", finetune_steps)):
        if resume_state is not None:
            saved_phase = resume_state.get("phase")
            saved_step = int(resume_state.get("step", 0))
            if saved_phase == "finetune" and phase == "pretrain":
                continue
            if saved_phase == phase and saved_step >= steps:
                resume_state = None
                continue
            phase_resume = resume_state if saved_phase == phase else None
        else:
            phase_resume = None
        stage1_train_phase(
            args, torch, model, train_dataset, vocabulary,
            steps=steps, phase=phase, batch_size=batch_size, workers=workers,
            training_config=training_config,
            rank=rank, world_size=world_size, device=device, run_dir=run_dir, log=log, smoke=smoke,
            resume_state=phase_resume,
        )
        resume_state = None
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    return core


def diffusion_batch_loss(torch, model, diffusion, batch, device):
    from msanchor_model import make_fixed_pair_mask

    batch = move_batch(batch, device)
    timesteps = torch.randint(1, diffusion.steps + 1, (batch["atom_types"].shape[0],), device=device)
    fixed_mask = make_fixed_pair_mask(batch)
    noisy = diffusion.corrupt(batch["adjacency"], timesteps, fixed_mask)
    logits, composition_logits, kl1, kl2 = model(batch, noisy, timesteps)
    edge_mask = batch["valid_edges"] & ~fixed_mask
    if edge_mask.any():
        edge_loss = torch.nn.functional.cross_entropy(logits[edge_mask], batch["adjacency"][edge_mask])
    else:
        edge_loss = logits.sum() * 0
    anchor_mask = batch["anchor_mask"]
    if anchor_mask.any():
        raw = torch.nn.functional.binary_cross_entropy_with_logits(
            composition_logits[anchor_mask], batch["anchor_targets"][anchor_mask], reduction="mean"
        )
    else:
        raw = composition_logits.sum() * 0
    loss = edge_loss + 1e-3 * kl1 + 1e-3 * kl2 + raw
    return loss, edge_loss.detach(), raw.detach(), kl1.detach(), kl2.detach()


def validation_loss(torch, model, diffusion, dataset, *, rank, world_size, device, batch_size, workers, max_batches):
    with torch.no_grad():
        return _validation_loss_impl(
            torch, model, diffusion, dataset, rank=rank, world_size=world_size,
            device=device, batch_size=batch_size, workers=workers,
            max_batches=max_batches,
        )


def _validation_loss_impl(torch, model, diffusion, dataset, *, rank, world_size, device, batch_size, workers, max_batches):
    from msanchor_model import collate_graph

    loader, sampler = dataloader(torch, dataset, batch_size, rank, world_size, workers, collate_graph, shuffle=False)
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for index, batch in enumerate(loader):
        if index >= max_batches:
            break
        losses = diffusion_batch_loss(torch, model, diffusion, batch, device)
        totals[0] += losses[1].double()
        totals[1] += 1
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals)
    return float((totals[0] / totals[1].clamp_min(1)).item())


def train_stage2(args, torch, stage1, train_dataset, validation_dataset, config, *, rank, world_size, device, run_dir, log, smoke, data_cache_signature):
    from msanchor_model import (
        CategoricalGraphDiffusion,
        MSANCHOR_IMPLEMENTATION,
        MSAnchorDiffusion,
        NUM_BOND_TYPES,
        estimate_bond_prior,
    )

    if smoke:
        epochs, batch_global, workers, steps = 1, 2, 0, 3
        max_val_batches = 2
    else:
        epochs = int(os.environ.get("MSANCHOR_STAGE2_EPOCHS", "100"))
        batch_global = int(os.environ.get("MSANCHOR_STAGE2_BATCH_SIZE", "40"))
        workers = int(os.environ.get("MSANCHOR_NUM_WORKERS_PER_GPU", "4"))
        steps = int(os.environ.get("MSANCHOR_DIFFUSION_STEPS", "100"))
        max_val_batches = int(os.environ.get("MSANCHOR_VAL_BATCHES", "100"))
    if batch_global < 1 or epochs < 1 or steps < 1:
        raise ValueError("MSAnchor batch size, epoch count and diffusion steps must be positive")
    per_device_batch = max(1, batch_global // world_size)
    actual_batch = per_device_batch * world_size
    stage1_stat = (run_dir / f"stage1_seed_{args.seed}.pt").stat()
    training_config = {
        "epochs": epochs,
        "requested_global_batch_size": batch_global,
        "actual_global_batch_size": actual_batch,
        "batch_size_per_gpu": per_device_batch,
        "workers_per_gpu": workers,
        "diffusion_steps": steps,
        "validation_batches": max_val_batches,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "stage1_checkpoint_size": stage1_stat.st_size,
        "stage1_checkpoint_mtime_ns": stage1_stat.st_mtime_ns,
        "seed": args.seed,
        "data_cache": data_cache_signature,
    }
    model = MSAnchorDiffusion(**config).to(device)
    model.spectrum.load_state_dict(stage1.encoder.state_dict())
    wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index]) if torch.distributed.is_initialized() else model
    checkpoint_path = run_dir / f"stage2_seed_{args.seed}.pt"
    best_path = run_dir / f"stage2_seed_{args.seed}_best.pt"
    resume_checkpoint: dict[str, Any] | None = None
    if not args.force_retrain and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config_changes, runtime_changes = checkpoint_config_differences(
            checkpoint.get("training_config"),
            training_config,
            runtime_fields={"actual_global_batch_size", "batch_size_per_gpu", "workers_per_gpu"},
        )
        checkpoint_matches = (
            checkpoint.get("seed") == args.seed
            and checkpoint.get("model_config") == config
            and checkpoint.get("diffusion_steps") == steps
            and not config_changes
            and checkpoint.get("implementation") == MSANCHOR_IMPLEMENTATION
            and isinstance(checkpoint.get("model"), dict)
            and checkpoint.get("bond_prior") is not None
            and 0 <= int(checkpoint.get("completed_epochs", -1)) <= epochs
        )
        if not checkpoint_matches:
            details = []
            if checkpoint.get("seed") != args.seed:
                details.append(f"seed={checkpoint.get('seed')!r}")
            if checkpoint.get("model_config") != config:
                details.append("model_config 不匹配")
            if checkpoint.get("diffusion_steps") != steps:
                details.append("diffusion_steps 不匹配")
            if checkpoint.get("implementation") != MSANCHOR_IMPLEMENTATION:
                details.append("实现版本不匹配")
            if config_changes:
                details.append("训练配置不匹配：" + format_config_changes(config_changes))
            if not isinstance(checkpoint.get("model"), dict) or checkpoint.get("bond_prior") is None:
                details.append("缺少模型权重或 bond prior")
            raise RuntimeError(
                f"发现 MSAnchor stage 2 checkpoint，但无法安全续训：{checkpoint_path}；"
                + ("；".join(details) or "completed_epochs 无效")
                + "。若确实要从头重训，才使用 --force-retrain。"
            )
        model.load_state_dict(checkpoint["model"])
        if runtime_changes:
            log.write(
                "MSAnchor stage 2 续训时运行配置变化（允许继续，但有效 batch/吞吐可能改变）："
                + format_config_changes(runtime_changes)
            )
        if int(checkpoint["completed_epochs"]) >= epochs:
            log.write(f"复用已完成的 MSAnchor stage 2 checkpoint：{checkpoint_path}")
            if best_path.is_file():
                best_checkpoint = torch.load(best_path, map_location=device)
                best_config_changes, _ = checkpoint_config_differences(
                    best_checkpoint.get("training_config"),
                    training_config,
                    runtime_fields={"actual_global_batch_size", "batch_size_per_gpu", "workers_per_gpu"},
                )
                if (
                    best_checkpoint.get("seed") == args.seed
                    and best_checkpoint.get("model_config") == config
                    and best_checkpoint.get("diffusion_steps") == steps
                    and best_checkpoint.get("implementation") == MSANCHOR_IMPLEMENTATION
                    and not best_config_changes
                ):
                    model.load_state_dict(best_checkpoint["model"])
            diffusion = CategoricalGraphDiffusion(checkpoint["bond_prior"], steps=steps, temperature=1.0)
            return model, diffusion
        resume_checkpoint = checkpoint
        log.write(
            f"MSAnchor stage 2 从 checkpoint 恢复：已完成 {int(checkpoint['completed_epochs'])}/{epochs} 个 epoch，"
            f"文件={checkpoint_path}"
        )
        if checkpoint.get("optimizer_state") is None:
            log.write(
                "MSAnchor stage 2 checkpoint 为旧格式：模型和 epoch 进度会恢复，"
                "但该 checkpoint 未保存 optimizer 状态，AdamW 状态会重新初始化。"
            )
    if resume_checkpoint is not None:
        prior = resume_checkpoint["bond_prior"].cpu()
    else:
        prior = estimate_bond_prior(train_dataset) if rank == 0 else torch.empty(NUM_BOND_TYPES)
        if torch.distributed.is_initialized():
            prior = prior.to(device)
            torch.distributed.broadcast(prior, src=0)
            prior = prior.cpu()
    diffusion = CategoricalGraphDiffusion(prior, steps=steps, temperature=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    if resume_checkpoint is not None and resume_checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
    loader, sampler = dataloader(torch, train_dataset, per_device_batch, rank, world_size, workers, __import__("msanchor_model").collate_graph, shuffle=True)
    history_path = run_dir / f"stage2_seed_{args.seed}_loss.csv"
    best = math.inf
    if best_path.is_file() and not args.force_retrain:
        best_checkpoint = torch.load(best_path, map_location=device)
        best_config_changes, _ = checkpoint_config_differences(
            best_checkpoint.get("training_config"),
            training_config,
            runtime_fields={"actual_global_batch_size", "batch_size_per_gpu", "workers_per_gpu"},
        )
        if (
            best_checkpoint.get("seed") == args.seed
            and best_checkpoint.get("model_config") == config
            and best_checkpoint.get("diffusion_steps") == steps
            and best_checkpoint.get("implementation") == MSANCHOR_IMPLEMENTATION
            and not best_config_changes
            and isinstance(best_checkpoint.get("validation_edge_loss"), (int, float))
        ):
            best = float(best_checkpoint["validation_edge_loss"])
    start_epoch = int(resume_checkpoint["completed_epochs"]) if resume_checkpoint is not None else 0
    if rank == 0:
        log.write(
            f"MSAnchor stage 2 seed {args.seed}：AdamW lr=1e-4，batch={actual_batch}，"
            f"epochs={epochs}，扩散步数={steps}，GPU={world_size if device.type == 'cuda' else 0}。"
        )
    history_path = history_path.with_name(f"{history_path.stem}_rank{rank}{history_path.suffix}")
    with history_path.open("a", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("epoch", "loss", "edge_loss", "composition_loss", "cib_kl1", "cib_kl2", "validation_edge_loss", "elapsed_seconds"))
        if csv_file.tell() == 0:
            writer.writeheader()
        for epoch in range(start_epoch, epochs):
            epoch_started = time.monotonic()
            if sampler is not None:
                sampler.set_epoch(epoch)
            wrapped.train()
            sums = torch.zeros(5, dtype=torch.float64, device=device)
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                with maybe_autocast(torch, device):
                    losses = diffusion_batch_loss(torch, wrapped, diffusion, batch, device)
                losses[0].backward()
                torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.0)
                optimizer.step()
                for metric_index, value in enumerate(losses):
                    sums[metric_index] += value.detach().double()
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(sums)
            divisor = max(1, len(loader) * world_size)
            means = (sums / divisor).tolist()
            val = validation_loss(torch, wrapped, diffusion, validation_dataset, rank=rank, world_size=world_size, device=device, batch_size=per_device_batch, workers=workers, max_batches=max_val_batches)
            if rank == 0:
                payload = {
                    "model": model.state_dict(),
                    "model_config": config,
                    "diffusion_steps": steps,
                    "bond_prior": prior.cpu(),
                    "seed": args.seed,
                    "completed_epochs": epoch + 1,
                    "validation_edge_loss": val,
                    "optimizer_state": optimizer.state_dict(),
                    "training_config": training_config,
                    "implementation": MSANCHOR_IMPLEMENTATION,
                }
                save_checkpoint(torch, checkpoint_path, payload)
                if val < best:
                    best = val
                    best_payload = {
                        key: value for key, value in payload.items()
                        if key != "optimizer_state"
                    }
                    save_checkpoint(torch, best_path, best_payload)
                elapsed = time.monotonic() - epoch_started
                writer.writerow({
                    "epoch": epoch + 1,
                    "loss": f"{means[0]:.6f}",
                    "edge_loss": f"{means[1]:.6f}",
                    "composition_loss": f"{means[2]:.6f}",
                    "cib_kl1": f"{means[3]:.6f}",
                    "cib_kl2": f"{means[4]:.6f}",
                    "validation_edge_loss": f"{val:.6f}",
                    "elapsed_seconds": f"{elapsed:.1f}",
                })
                csv_file.flush()
                log.write(
                    f"MSAnchor stage 2 epoch {epoch + 1}/{epochs}：loss={means[0]:.4f}，"
                    f"edge={means[1]:.4f}，branch={means[2]:.4f}，val_edge={val:.4f}"
                )
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
    if best_path.is_file() and not args.force_retrain:
        best_payload = torch.load(best_path, map_location=device)
        best_config_changes, _ = checkpoint_config_differences(
            best_payload.get("training_config"),
            training_config,
            runtime_fields={"actual_global_batch_size", "batch_size_per_gpu", "workers_per_gpu"},
        )
        if (
            best_payload.get("seed") == args.seed
            and best_payload.get("model_config") == config
            and best_payload.get("diffusion_steps") == steps
            and best_payload.get("implementation") == MSANCHOR_IMPLEMENTATION
            and not best_config_changes
        ):
            model.load_state_dict(best_payload["model"])
    return model, diffusion


def valid_aems(smiles: str, formula: str) -> str | None:
    from msanchor_model import ELEMENT_TO_ID, parse_formula

    if not smiles:
        return ""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    predicted = parse_formula(formula)
    observed = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            if atom.GetDegree() != 1:
                return None
            continue
        element = atom.GetSymbol()
        observed[element] = observed.get(element, 0) + 1
    if any(count > predicted.get(element, 0) for element, count in observed.items()):
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def molecule_from_graph(atom_types: list[int], adjacency, formula: str) -> str | None:
    from msanchor_model import ID_TO_ELEMENT, parse_formula
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    editable = Chem.RWMol()
    for atom_type in atom_types:
        element = ID_TO_ELEMENT.get(int(atom_type))
        if not element:
            return None
        editable.AddAtom(Chem.Atom(element))
    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    n = len(atom_types)
    for left in range(n):
        for right in range(left + 1, n):
            bond_type = int(adjacency[left][right])
            if bond_type:
                editable.AddBond(left, right, bond_types[bond_type])
                if bond_type == 4:
                    editable.GetAtomWithIdx(left).SetIsAromatic(True)
                    editable.GetAtomWithIdx(right).SetIsAromatic(True)
    mol = editable.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    if rdMolDescriptors.CalcMolFormula(mol) != formula:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def predict_batch(rows, stage1, stage2, diffusion, top_k: int, seed: int):
    import torch
    from msanchor_model import (
        collate_graph,
        formula_graph_inputs,
        peak_features,
        make_fixed_pair_mask,
    )
    from rdkit import Chem

    stage1.eval()
    stage2.eval()
    formulas = [str(row.get("formula") or "") for row in rows]
    beams_by_row = stage1.beam_search_batch(
        [{"formula": formula, "peaks": row.get("peaks", [])} for formula, row in zip(formulas, rows)],
        beam_width=5,
    )
    aems_by_row = []
    graphs_by_row = []
    candidates_by_row: list[dict[str, tuple[float, str]]] = [dict() for _ in rows]
    for formula, beams in zip(formulas, beams_by_row):
        valid = []
        seen_aems = set()
        for smiles, beam_score in beams:
            aems = valid_aems(smiles, formula)
            if aems is None or aems in seen_aems:
                continue
            seen_aems.add(aems)
            valid.append((aems, beam_score))
        if not valid:
            valid = [("", 0.0)]
        aems_by_row.append(valid)
        graphs_by_row.append([formula_graph_inputs(formula, aems) for aems, _ in valid])

    device = next(stage2.parameters()).device
    copies = max(top_k, 4)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    for beam_index in range(max((len(items) for items in aems_by_row), default=0)):
        entries = []
        model_rows = []
        sample_entry_indices = []
        for row_index, valid in enumerate(aems_by_row):
            if beam_index >= len(valid) or len(candidates_by_row[row_index]) >= top_k:
                continue
            graph = graphs_by_row[row_index][beam_index]
            if graph is None:
                continue
            aems, beam_score = valid[beam_index]
            features, _ = peak_features(rows[row_index].get("peaks", []))
            entries.append((row_index, graph, aems, beam_score))
            model_rows.extend([
                {"formula": formulas[row_index], "peaks": features, "aems": aems, "graph": graph}
            ] * copies)
            sample_entry_indices.extend([len(entries) - 1] * copies)
        if not entries:
            continue
        batch = collate_graph(model_rows)
        batch = {key: value.to(device) for key, value in batch.items()}
        fixed = make_fixed_pair_mask(batch)
        for _ in range(2):
            generated, scores = diffusion.sample(stage2, batch, fixed, generator=generator)
            scores = scores.detach().float().cpu().tolist()
            for index, adjacency in enumerate(generated.detach().cpu().tolist()):
                row_index, graph, aems, beam_score = entries[sample_entry_indices[index]]
                candidate = molecule_from_graph(
                    graph["atom_types"], adjacency[: len(graph["atom_types"])], formulas[row_index]
                )
                if not candidate:
                    continue
                mol = Chem.MolFromSmiles(candidate)
                if mol is None:
                    continue
                try:
                    key = Chem.MolToInchiKey(mol).upper()
                except Exception:
                    continue
                rank_score = float(scores[index]) + beam_score / max(1, len(aems) + 1)
                candidates = candidates_by_row[row_index]
                previous = candidates.get(key)
                if previous is None or rank_score > previous[0]:
                    candidates[key] = (rank_score, candidate)
            if all(len(candidates_by_row[row_index]) >= top_k for row_index, _, _, _ in entries):
                break
    output = []
    for candidates in candidates_by_row:
        ranked = sorted(candidates.values(), key=lambda item: item[0], reverse=True)[:top_k]
        output.append([{"smiles": smiles} for _, smiles in ranked])
    return output


def predict_one(row, stage1, stage2, diffusion, top_k: int, seed: int):
    return predict_batch([row], stage1, stage2, diffusion, top_k, seed)[0]


def read_checkpoint(torch, path: Path, device):
    if not path.is_file():
        raise FileNotFoundError(f"MSAnchor checkpoint 不存在：{path}；先运行 --model MSAnchor --train --seeds 42。")
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_inference_models(args, torch, device):
    from msanchor_model import AEMSTransformer, CategoricalGraphDiffusion, MSAnchorDiffusion

    stage1_path = args.stage1_checkpoint or args.run_dir / f"stage1_seed_{args.seed}.pt"
    stage2_path = args.stage2_checkpoint or args.run_dir / f"stage2_seed_{args.seed}_best.pt"
    stage1_state = read_checkpoint(torch, stage1_path, device)
    stage2_state = read_checkpoint(torch, stage2_path, device)
    config = stage1_state["model_config"]
    stage1 = AEMSTransformer(stage1_state["vocabulary"], **config).to(device)
    stage1.load_state_dict(stage1_state["model"])
    stage1.eval()
    stage2 = MSAnchorDiffusion(**stage2_state["model_config"]).to(device)
    stage2.load_state_dict(stage2_state["model"])
    stage2.eval()
    diffusion = CategoricalGraphDiffusion(
        stage2_state["bond_prior"],
        steps=int(stage2_state["diffusion_steps"]),
        temperature=1.0,
    )
    return stage1, stage2, diffusion


def _next_record(handle):
    line = handle.readline()
    if not line:
        return None
    row = json.loads(line)
    return row["_order"], row


def merge_shards(output: Path, world_size: int) -> None:
    shard_handles = [
        (output.parent / f".{output.name}.rank{rank}.jsonl").open("r", encoding="utf-8")
        for rank in range(world_size)
    ]
    temporary = output.with_name(output.name + ".tmp")
    heap = []
    try:
        for rank, handle in enumerate(shard_handles):
            item = _next_record(handle)
            if item is not None:
                heapq.heappush(heap, (item[0], rank, item[1]))
        with temporary.open("w", encoding="utf-8", newline="\n") as target:
            while heap:
                _, rank, row = heapq.heappop(heap)
                row.pop("_order", None)
                target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                item = _next_record(shard_handles[rank])
                if item is not None:
                    heapq.heappush(heap, (item[0], rank, item[1]))
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        for handle in shard_handles:
            handle.close()
    for rank in range(world_size):
        (output.parent / f".{output.name}.rank{rank}.jsonl").unlink(missing_ok=True)


def run_inference(args, torch, stage1, stage2, diffusion, *, rank, world_size, device, log, smoke=False):
    if not args.input.is_file():
        raise FileNotFoundError(f"MSAnchor 找不到统一 NIST20 模型输入：{args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shard = args.output.parent / f".{args.output.name}.rank{rank}.jsonl"
    batch_size = int(os.environ.get("MSANCHOR_INFERENCE_BATCH_SIZE", "8"))
    if batch_size < 1:
        raise ValueError("MSANCHOR_INFERENCE_BATCH_SIZE 必须大于零")
    assigned = 0
    started = time.monotonic()
    with shard.open("w", encoding="utf-8", newline="\n") as target:
        pending = []

        def write_batch(items):
            nonlocal assigned
            batch_started = time.monotonic()
            predictions = predict_batch(
                [row for _, row in items], stage1, stage2, diffusion, args.top_k,
                args.seed + items[0][0],
            )
            elapsed_per_sample = (time.monotonic() - batch_started) / len(items)
            for (order, row), candidates in zip(items, predictions):
                target.write(json.dumps({
                    "_order": order,
                    "sample_id": row["sample_id"],
                    "candidates": candidates,
                    "inference_seconds": elapsed_per_sample,
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
                assigned += 1
                if rank == 0 and (assigned == 1 or assigned % 100 == 0):
                    log.write(f"MSAnchor 推理进度：{assigned:,} 条，已用 {(time.monotonic() - started) / 60:.1f} 分钟。")

        for order, row in enumerate(read_jsonl(args.input)):
            if order % world_size != rank:
                continue
            pending.append((order, row))
            if len(pending) >= batch_size:
                write_batch(pending)
                pending.clear()
        if pending:
            write_batch(pending)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if rank == 0:
        merge_shards(args.output, world_size)
        elapsed = time.monotonic() - started
        log.write(f"MSAnchor 预测已保存：{args.output}（{elapsed / 3600:.2f} 小时）")
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def train_all(args, torch, *, rank, world_size, device, log, smoke=False):
    from msanchor_model import NIST20SQLiteDataset, make_vocabulary

    if rank == 0:
        ensure_training_cache(args, log, smoke=smoke)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    cache_stat = args.cache.stat()
    data_cache_signature = {"size": cache_stat.st_size, "mtime_ns": cache_stat.st_mtime_ns}
    train_dataset = NIST20SQLiteDataset(args.cache, "train")
    validation_dataset = NIST20SQLiteDataset(args.cache, "validation")
    vocabulary = make_vocabulary(train_dataset)
    config = model_config(smoke)
    if rank == 0:
        log.write(f"MSAnchor train samples={len(train_dataset):,}，validation samples={len(validation_dataset):,}，AEMS tokens={len(vocabulary)}。")
    stage1 = train_stage1(
        args, torch, train_dataset, vocabulary, config,
        rank=rank, world_size=world_size, device=device, run_dir=args.run_dir, log=log, smoke=smoke,
        data_cache_signature=data_cache_signature,
    )
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    stage2, diffusion = train_stage2(
        args, torch, stage1, train_dataset, validation_dataset, config,
        rank=rank, world_size=world_size, device=device, run_dir=args.run_dir, log=log, smoke=smoke,
        data_cache_signature=data_cache_signature,
    )
    if smoke:
        # Exercise the held-out NIST20 validation spectrum through both stages.
        sample = validation_dataset[0]
        input_row = {
            "sample_id": "MSAnchor-smoke-validation",
            "formula": sample["formula"],
            "peaks": [[round(p[0] * 1000, 4), round(p[1] * 999, 3)] for p in sample["peaks"]],
        }
        batched_outputs = predict_batch(
            [input_row, input_row], stage1, stage2, diffusion,
            min(args.top_k, 2), args.seed,
        )
        from rdkit import Chem
        for outputs in batched_outputs:
            for candidate in outputs:
                if Chem.MolFromSmiles(candidate["smiles"]) is None:
                    raise RuntimeError("MSAnchor smoke 推理产生了无效 SMILES")
        candidate_count = sum(len(outputs) for outputs in batched_outputs)
        log.write(f"MSAnchor smoke 流程通过：train、validation、两阶段训练与批量验证集推理完成；候选总数={candidate_count}。")
    return stage1, stage2, diffusion


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.train and not args.infer and not args.smoke:
        raise ValueError("至少指定 --train、--infer 或 --smoke")
    if args.seed != 42:
        raise ValueError("当前 NIST20 MSAnchor 复现只允许 seed 42。")
    if args.top_k < 1:
        raise ValueError("--top-k 必须大于零")
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.split_dir = args.split_dir.resolve()
    args.sdf = args.sdf.resolve()
    args.run_dir = args.run_dir.resolve()
    if args.log_file is not None:
        args.log_file = args.log_file.resolve()
    args.cache = args.cache.resolve()

    if not args.runtime_ready and not (args.smoke and os.environ.get("MSANCHOR_SKIP_RUNTIME_CHECK") == "1"):
        if not runtime_ready(args):
            return 0
    import torch
    from msanchor_model import NIST20SQLiteDataset

    gpu_count = visible_gpu_count(torch)
    launched = maybe_launch_distributed(args, gpu_count)
    if launched is not None:
        return launched
    rank, world_size, _, device = init_distributed(torch, args)
    set_seed(args.seed, rank)
    if args.smoke:
        temporary_root = Path(tempfile.mkdtemp(prefix="msanchor-smoke-"))
        args.run_dir = temporary_root / "run"
        args.cache = temporary_root / "nist20-smoke.sqlite3"
        args.output = temporary_root / "smoke.jsonl"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_file or (
        args.run_dir / "logs"
        / f"seed_{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_rank{rank}.log"
    )
    log = StatusLog(log_path, rank)
    try:
        log.write(
            f"MSAnchor seed {args.seed}：device={device}，visible GPU={gpu_count}，world size={world_size}。"
        )
        if args.train or args.smoke:
            stage1, stage2, diffusion = train_all(
                args, torch, rank=rank, world_size=world_size, device=device, log=log, smoke=args.smoke,
            )
        else:
            stage1, stage2, diffusion = load_inference_models(args, torch, device)
        if args.infer:
            if args.smoke:
                raise ValueError("--smoke 只在 NIST20 validation 上执行临时推理，不写正式预测文件")
            run_inference(args, torch, stage1, stage2, diffusion, rank=rank, world_size=world_size, device=device, log=log)
        return 0
    finally:
        log.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        if args.smoke and rank == 0:
            shutil.rmtree(args.run_dir.parent, ignore_errors=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("MSAnchor 任务已中断；已保存的 checkpoint 和训练日志可用于恢复。", file=sys.stderr, flush=True)
        raise
    except Exception as exc:
        print(f"MSAnchor 错误：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
