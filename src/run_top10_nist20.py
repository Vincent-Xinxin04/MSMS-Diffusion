"""Run an existing NIST20 model on validation or test with ten samples."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from src.continue_base_nist20 import _merge_shards, _run_parallel
from src.experiment_subset_nist20 import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True,
                        help="含 run_config.yaml 和已选 checkpoint 的模型目录")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-step-attempts", type=int, default=32)
    args = parser.parse_args()
    stage, checkpoint, data, output = (p.resolve() for p in
                                        (args.stage, args.checkpoint, args.data_dir, args.output_dir))
    config = stage / "run_config.yaml"
    samples = data / f"{args.split}_inputs.jsonl.gz"
    references = data / f"{args.split}_references.json.gz"
    for path in (config, checkpoint, samples, references):
        if not path.is_file():
            parser.error(f"缺少文件: {path}")
    if not args.gpus or any(gpu < 0 for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus 必须是不重复的非负 GPU 编号")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{args.split}_top10.json"
    common = ["--config", str(config), "--checkpoint", str(checkpoint),
              "--samples", str(samples), "--reference-file", str(references),
              "--device", "cuda", "--seed", str(args.seed),
              "--samples-per-input", "10", "--final-step-attempts",
              str(args.final_step_attempts), "--save-graphs"]
    parts = [output / f"{args.split}_top10_shard{i}.json" for i in range(len(args.gpus))]
    commands = []
    for index, (gpu, part) in enumerate(zip(args.gpus, parts)):
        if part.is_file():
            continue
        command = [sys.executable, "-m", "src.sample", *common,
                   "--output", str(part), "--shard-index", str(index),
                   "--num-shards", str(len(parts)), "--report-sample-count", "--no-progress"]
        if Path(str(part) + ".progress.jsonl").is_file():
            command.append("--resume")
        commands.append((command, gpu))
    if commands:
        _run_parallel(commands, parts, 10)
    if not target.is_file():
        _merge_shards(output, 10, len(parts), prefix=f"{args.split}_top")
        command = [sys.executable, "-m", "src.sample", *common,
                   "--output", str(target), "--resume", "--no-progress"]
        from subprocess import run
        run(command, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpus[0])),
            check=True)
    metrics = json.loads(target.read_text(encoding="utf-8"))["metrics"]
    print(json.dumps({"output": str(target), "Accuracy@1": metrics.get("Accuracy@1"),
                      "Accuracy@5": metrics.get("Accuracy@5"),
                      "Accuracy@10": metrics.get("Accuracy@10")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
