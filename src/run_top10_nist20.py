"""Run an existing NIST20 model using the sampling budget in its config."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from src.continue_base_nist20 import _merge_shards, _run_parallel
from src.experiment_subset_nist20 import NIST20_FULL_DATASET_DIR, ROOT, prepared_file
from src.utils import get_sampling_defaults, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True,
                        help="模型目录；默认配置从该目录的 run_config.yaml 读取")
    parser.add_argument("--config", type=Path, default=None,
                        help="可选配置；省略时使用 <stage>/run_config.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=NIST20_FULL_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-input", type=int, default=None)
    parser.add_argument("--final-step-attempts", type=int, default=None)
    parser.add_argument("--metric-workers", type=int, default=1,
                        help="CPU workers for post-generation molecular metrics")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Apply the same first-N input cap before sharding both arms")
    parser.add_argument(
        "--legacy-condition-batch-encoding", action="store_true",
        help="复现 2026-11-21 前逐候选重复编码谱图条件的推理路径",
    )
    parser.add_argument(
        "--inference-mode", action="store_true",
        help="使用 inference_mode；不改变候选预算或采样步骤",
    )
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="传递给采样器的通用配置覆盖项，例如 model.selective_fragment_guidance=support_valence",
    )
    parser.add_argument(
        "--skip-mces", action="store_true",
        help="跳过可能耗时很长的精确 MCES 搜索；仍计算其余评测指标",
    )
    args = parser.parse_args()
    stage, checkpoint, data, output = (p.resolve() for p in
                                        (args.stage, args.checkpoint, args.data_dir, args.output_dir))
    config = args.config.resolve() if args.config else stage / "run_config.yaml"
    samples = prepared_file(data, f"{args.split}_inputs.jsonl.gz")
    references = prepared_file(data, f"{args.split}_references.json.gz")
    for path in (config, checkpoint, samples, references):
        if not path.is_file():
            parser.error(f"缺少文件: {path}")
    cfg = load_config(str(config.parent), config.name)
    default_samples, default_attempts = get_sampling_defaults(cfg)
    candidate_budget = int(
        args.samples_per_input
        if args.samples_per_input is not None
        else default_samples
    )
    final_step_attempts = int(
        args.final_step_attempts
        if args.final_step_attempts is not None
        else default_attempts
    )
    if candidate_budget < 1 or final_step_attempts < 1 or args.metric_workers < 1:
        parser.error("候选数和 final-step-attempts 必须为正数")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples 必须为正数")
    if not args.gpus or any(gpu < 0 for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus 必须是不重复的非负 GPU 编号")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{args.split}_top{candidate_budget}.json"
    common = ["--config", str(config), "--checkpoint", str(checkpoint),
              "--samples", str(samples), "--reference-file", str(references),
              "--device", "cuda", "--seed", str(args.seed),
              "--samples-per-input", str(candidate_budget), "--final-step-attempts",
              str(final_step_attempts), "--save-graphs",
              "--metric-workers", str(args.metric_workers)]
    if args.set:
        common.extend(["--set", *args.set])
    if args.max_samples is not None:
        common.extend(["--max-samples", str(args.max_samples)])
    if args.skip_mces:
        common.append("--skip-mces")
    if args.legacy_condition_batch_encoding:
        common.append("--legacy-condition-batch-encoding")
    if args.inference_mode:
        common.append("--inference-mode")
    parts = [output / f"{args.split}_top{candidate_budget}_shard{i}.json"
             for i in range(len(args.gpus))]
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
        _run_parallel(commands, parts, candidate_budget)
    if not target.is_file():
        _merge_shards(output, candidate_budget, len(parts), prefix=f"{args.split}_top")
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
