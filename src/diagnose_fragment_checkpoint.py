"""Run a fixed, no-gradient validation-loss diagnostic for a fragment checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from src.diffusion.noise_schedule import build_edge_transition
from src.train import _init_distributed, _make_annotation_dataset, run_epoch
from src.datasets.fegdif_dataset import collate_fegdif_batch
from src.models.diffusion_model import FEGDiffModel
from src.utils import load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-annotations", type=Path, required=True)
    parser.add_argument("--validation-references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches-per-rank", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    for path in (args.config, args.checkpoint, args.validation_annotations,
                 args.validation_references):
        if not path.is_file():
            parser.error(f"missing input file: {path}")
    if args.batches_per_rank < 1 or args.batch_size < 1:
        parser.error("batch and batch-count values must be positive")

    cfg = load_config(str(args.config.parent), args.config.name)
    cfg.general.seed = int(args.seed)
    cfg.train.batch_size = int(args.batch_size)
    cfg.dataset.retain_unannotated = False
    device, rank, world_size, distributed = _init_distributed(
        str(cfg.general.get("device", "cuda"))
    )
    set_seed(int(args.seed) + rank + 871_921)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("ablation_mode") != str(cfg.model.ablation):
        raise ValueError(
            f"checkpoint ablation {checkpoint.get('ablation_mode')!r} does not match "
            f"config {str(cfg.model.ablation)!r}"
        )
    marginals = checkpoint["model"]["marginals"].detach().cpu().float()
    model = FEGDiffModel(cfg, marginals, device).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), int(cfg.model.timesteps), marginals
    )

    dataset = _make_annotation_dataset(
        args.validation_annotations, cfg, rank, world_size, shuffle=False,
        reference_path=args.validation_references,
    )
    dataset.retain_unannotated = False
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        collate_fn=collate_fegdif_batch,
        pin_memory=device.type == "cuda",
    )
    values = run_epoch(
        model, loader, schedule, transition, None, device, cfg,
        training=False, rank=rank, distributed=distributed,
        description=f"Validation diagnostic: {args.label}",
        progress_total=args.batches_per_rank,
        max_batches=args.batches_per_rank,
        precision_state={"force_fp32": False, "bf16_failure_count": 0},
    )
    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol": "fixed no-gradient validation diagnostic; no checkpoint selection or tuning",
            "label": args.label,
            "seed": int(args.seed),
            "batches_per_rank": int(args.batches_per_rank),
            "batch_size_per_rank": int(args.batch_size),
            "world_size": int(world_size),
            "validation_annotations": str(args.validation_annotations.resolve()),
            "validation_references": str(args.validation_references.resolve()),
            "config": str(args.config.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "metrics": values,
        }
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, args.output)
        print(json.dumps({"label": args.label, "metrics": values}, ensure_ascii=False),
              flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
