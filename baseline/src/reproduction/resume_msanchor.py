"""Resume missing MSAnchor inference orders into a separate JSONL shard.

The original partial shards are read only and never overwritten. The runner
invokes the existing MSAnchor adapter once per missing spectrum so inference
batch size cannot grow with neighboring spectra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--partial", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--sdf", type=Path, required=True)
    args = parser.parse_args()

    project = args.project.resolve()
    input_path = args.input.resolve()
    source_rows = read_jsonl(input_path)
    existing: dict[int, dict] = {}
    for shard in args.partial:
        for row in read_jsonl(shard.resolve()):
            order = int(row["_order"])
            if order < 0 or order >= len(source_rows):
                raise ValueError(f"partial order out of range: {order}")
            if row.get("sample_id") != source_rows[order].get("sample_id"):
                raise ValueError(f"sample_id mismatch at order {order}")
            existing.setdefault(order, row)

    state_path = args.state.resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    rows_path = args.output.resolve()
    done: dict[int, dict] = {}
    if rows_path.exists():
        for row in read_jsonl(rows_path):
            order = int(row["_order"])
            done[order] = row
    missing = [i for i in range(len(source_rows)) if i not in existing and i not in done]
    started = time.monotonic()
    write_jsonl(state_path, [{
        "status": "running",
        "input_sha256": sha256(input_path),
        "total": len(source_rows),
        "preserved_partial_orders": len(existing),
        "resume_rows_at_start": len(done),
        "missing_at_start": len(missing),
        "gpu": args.gpu,
        "top_k": args.top_k,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }])

    adapter = project / "baseline/src/reproduction/msanchor.py"
    conda_env = dict(os.environ)
    conda_env.update({"CUDA_VISIBLE_DEVICES": str(args.gpu), "MSANCHOR_INFERENCE_BATCH_SIZE": "1"})
    per_sample = args.run_dir / "resume_single"
    per_sample.mkdir(parents=True, exist_ok=True)
    for order in missing:
        row_path = per_sample / f"order_{order:04d}.jsonl"
        log_path = per_sample / f"order_{order:04d}.status.txt"
        command = [
            sys.executable, str(adapter), "--infer", "--runtime-ready", "--seed", str(args.seed),
            "--top-k", str(args.top_k), "--input", str(input_path), "--output", str(row_path),
            "--split-dir", str(args.split_dir.resolve()), "--sdf", str(args.sdf.resolve()),
            "--run-dir", str(args.run_dir.resolve()), "--log-file", str(log_path),
            "--stage1-checkpoint", str(args.stage1.resolve()), "--stage2-checkpoint", str(args.stage2.resolve()),
        ]
        # A tiny one-row input retains the original spectrum order-derived seed.
        one_input = per_sample / f"order_{order:04d}.input.jsonl"
        write_jsonl(one_input, [source_rows[order]])
        command[command.index("--input") + 1] = str(one_input)
        try:
            subprocess.run(command, cwd=project, env=conda_env, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            generated = read_jsonl(row_path)
            if len(generated) != 1 or generated[0].get("sample_id") != source_rows[order].get("sample_id"):
                raise ValueError(f"invalid one-row result at order {order}")
            done[order] = {"_order": order, **generated[0]}
            ordered = [done[index] for index in sorted(done)]
            write_jsonl(rows_path, ordered)
            write_jsonl(state_path, [{
                "status": "running", "input_sha256": sha256(input_path), "total": len(source_rows),
                "preserved_partial_orders": len(existing), "resumed_rows": len(done),
                "missing_remaining": len(source_rows) - len(existing) - len(done),
                "last_order": order, "elapsed_seconds": round(time.monotonic() - started, 2),
            }])
        except Exception as exc:
            write_jsonl(state_path, [{
                "status": "failed", "failed_order": order, "error": repr(exc),
                "resumed_rows": len(done), "elapsed_seconds": round(time.monotonic() - started, 2),
            }])
            raise

    final = dict(existing)
    final.update(done)
    if len(final) != len(source_rows) or set(final) != set(range(len(source_rows))):
        raise ValueError(f"incomplete final orders: {len(final)}/{len(source_rows)}")
    final_path = rows_path.with_name("predictions.jsonl")
    merged = []
    for order in range(len(source_rows)):
        row = dict(final[order])
        row.pop("_order", None)
        merged.append(row)
    write_jsonl(final_path, merged)
    write_jsonl(state_path, [{
        "status": "complete", "input_sha256": sha256(input_path), "total": len(source_rows),
        "preserved_partial_orders": len(existing), "resumed_rows": len(done),
        "missing_remaining": 0, "elapsed_seconds": round(time.monotonic() - started, 2),
        "final_predictions": str(final_path),
    }])


if __name__ == "__main__":
    main()
