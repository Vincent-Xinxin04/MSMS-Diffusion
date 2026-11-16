#!/usr/bin/env python3
"""Index MBGen checkpoints and reversibly archive older retry artifacts."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from run_reproduction import mbgen_checkpoint_epoch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED_ROOT = (
    ROOT / "data" / "Results" / "NIST20_baselines" / "MBGen"
    / "training" / "seed_42"
)
STAGES = ("fp2mol_nist20", "spec2mol_nist20")
EPOCH_IN_NAME = re.compile(r"(?:epoch=|graph_transformer_)(\d+)")


@lru_cache(maxsize=256)
def checkpoint_epoch(path_string: str) -> int:
    path = Path(path_string)
    match = EPOCH_IN_NAME.search(path.name)
    if match:
        return int(match.group(1))
    return mbgen_checkpoint_epoch(path)


def file_record(path: Path, root: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": path.relative_to(root).as_posix(),
        "epoch": checkpoint_epoch(str(path.resolve())) if path.suffix == ".ckpt" else None,
        "size_bytes": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def unique_destination(path: Path) -> Path:
    if not path.exists():
        return path
    index = 1
    while path.with_name(f"{path.name}_{index}").exists():
        index += 1
    return path.with_name(f"{path.name}_{index}")


def organize(seed_root: Path, apply: bool) -> dict[str, Any]:
    seed_root = seed_root.resolve()
    if not seed_root.is_dir():
        raise FileNotFoundError(f"找不到 MBGen seed 目录：{seed_root}")

    archive_root = seed_root / "archive" / datetime.now().strftime("%Y%m%d_%H%M%S")
    actions: list[tuple[Path, Path]] = []
    index: dict[str, Any] = {
        "seed_root": str(seed_root),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "apply" if apply else "dry_run",
        "stages": {},
    }

    for stage in STAGES:
        stage_root = seed_root / stage
        checkpoints_root = stage_root / "checkpoints"
        run_dirs = (
            [path for path in checkpoints_root.iterdir() if path.is_dir()]
            if checkpoints_root.is_dir() else []
        )
        runs = []
        print(f"扫描 {stage}：发现 {len(run_dirs)} 个 checkpoint run 目录。", flush=True)
        for run_index, run_dir in enumerate(run_dirs, start=1):
            print(
                f"  [{run_index}/{len(run_dirs)}] {run_dir.name}",
                flush=True,
            )
            checkpoints = [
                path for path in run_dir.glob("*.ckpt")
                if path.is_file() and path.stat().st_size > 0
            ]
            records = [file_record(path, seed_root) for path in checkpoints]
            completed_paths = [
                path for path in checkpoints
                if path.name.startswith("epoch")
                and checkpoint_epoch(str(path.resolve())) >= 149
            ]
            last_paths = [path for path in checkpoints if path.name.startswith("last")]
            selectable = completed_paths or last_paths or checkpoints
            selected = max(
                selectable,
                key=lambda path: (
                    checkpoint_epoch(str(path.resolve())), path.stat().st_mtime_ns
                ),
                default=None,
            )
            runs.append({
                "directory": run_dir,
                "checkpoints": records,
                "selected": selected,
                "max_epoch": max(
                    (record["epoch"] if record["epoch"] is not None else -1
                     for record in records),
                    default=-1,
                ),
            })

        active = max(
            (run for run in runs if run["selected"] is not None),
            key=lambda run: (
                run["max_epoch"],
                run["selected"].stat().st_mtime_ns,
            ),
            default=None,
        )
        if active is not None:
            print(
                f"保留 {stage}：{active['directory'].name}，"
                f"最高 epoch={active['max_epoch']}，"
                f"checkpoint={active['selected'].name}",
                flush=True,
            )
        archived_runs = []
        if active is not None:
            for run in runs:
                if run is active:
                    continue
                destination = unique_destination(
                    archive_root / stage / "checkpoints" / run["directory"].name
                )
                actions.append((run["directory"], destination))
                archived_runs.append({
                    "from": str(run["directory"].relative_to(seed_root)),
                    "to": str(destination.relative_to(seed_root)),
                })

        model_root = stage_root / "models"
        snapshots = []
        if model_root.is_dir():
            for path in model_root.glob("graph_transformer_*.*"):
                if path.suffix not in {".pt", ".pkl"} or not path.is_file():
                    continue
                try:
                    epoch = int(path.stem.rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    continue
                snapshots.append((epoch, path))
        latest_snapshot_epoch = max((epoch for epoch, _ in snapshots), default=-1)
        archived_snapshots = []
        for epoch, path in snapshots:
            if epoch == latest_snapshot_epoch:
                continue
            destination = unique_destination(
                archive_root / stage / "model_snapshots" / path.name
            )
            actions.append((path, destination))
            archived_snapshots.append({
                "from": str(path.relative_to(seed_root)),
                "to": str(destination.relative_to(seed_root)),
                "epoch": epoch,
            })

        index["stages"][stage] = {
            "active_run": (
                str(active["directory"].relative_to(seed_root)) if active else None
            ),
            "selected_checkpoint": (
                file_record(active["selected"], seed_root) if active else None
            ),
            "checkpoint_runs": [
                {
                    "directory": str(run["directory"].relative_to(seed_root)),
                    "max_epoch": run["max_epoch"],
                    "checkpoints": run["checkpoints"],
                }
                for run in runs
            ],
            "latest_model_snapshot_epoch": latest_snapshot_epoch,
            "archived_checkpoint_runs": archived_runs,
            "archived_model_snapshots": archived_snapshots,
        }

    for source, destination in actions:
        print(f"{'归档' if apply else '将归档'}：{source} -> {destination}")
    if apply:
        for source, destination in actions:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
    else:
        index["planned_moves"] = [
            {
                "from": str(source.relative_to(seed_root)),
                "to": str(destination.relative_to(seed_root)),
            }
            for source, destination in actions
        ]

    manifest_path = seed_root / "checkpoint_index.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest_path)
    print(f"Checkpoint 索引：{manifest_path}")
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-root", type=Path, default=DEFAULT_SEED_ROOT)
    parser.add_argument(
        "--apply", action="store_true",
        help="执行可逆归档；默认只预览并生成索引",
    )
    args = parser.parse_args()
    organize(args.seed_root, args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
