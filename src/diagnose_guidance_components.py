"""Sample the saved full model without guidance, then compare saved candidates."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from src.compare_guidance_strength import compare


ROOT = Path(__file__).resolve().parents[1]


def _command(run_dir: Path, seed: int, limit: int) -> tuple[list[str], Path]:
    full = run_dir / f"seed{seed}" / "full"
    anchor = full / "lambda0_trace128.json"
    anchor_state = Path(str(anchor) + ".state.json")
    if not anchor.is_file() or not anchor_state.is_file():
        raise FileNotFoundError(f"先完成 lambda0 对照采样: {anchor}")
    signature = json.loads(anchor_state.read_text(encoding="utf-8"))["signature"]
    if int(signature.get("max_samples") or 0) != limit:
        raise ValueError(f"lambda0 采样数量与 --limit={limit} 不一致")
    if int(signature["seed"]) != seed:
        raise ValueError("lambda0 采样种子不一致")
    output = full / "guidance_none_trace128.json"
    command = [
        sys.executable, "-m", "src.sample",
        "--config", str(full / "run_config.yaml"),
        "--checkpoint", signature["checkpoint"]["path"],
        "--samples", signature["samples"]["path"],
        "--output", str(output), "--device", "cuda",
        "--seed", str(seed),
        "--samples-per-input", str(signature["samples_per_input"]),
        "--final-step-attempts", str(signature["final_step_attempts"]),
        "--max-samples", str(limit),
        "--diagnostic-graph-limit", str(signature["diagnostic_graph_limit"]),
    ]
    if signature.get("references"):
        command += ["--reference-file", signature["references"]["path"]]
    if signature.get("trace_steps"):
        command += ["--trace-steps", *(str(step) for step in signature["trace_steps"])]
    if signature.get("save_graphs"):
        command += ["--save-graphs"]
    if not output.is_file() and Path(str(output) + ".state.json").is_file():
        command += ["--resume"]
    command += ["--set", "model.guidance=none"]
    return command, output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=Path("checkpoints/experiment_nist20_third_stable_gpu45"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--gpu", type=int, default=4, help="物理 GPU 编号")
    args = parser.parse_args()
    if args.limit < 1 or args.gpu < 0:
        parser.error("--limit 必须大于 0，--gpu 必须为非负整数")
    run_dir = args.run_dir.resolve()
    command, output = _command(run_dir, args.seed, args.limit)
    if output.is_file():
        print(f"复用无修正采样: {output}", flush=True)
    else:
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"使用物理 GPU {args.gpu}，采样 {args.limit} 条谱图；输出: {output}", flush=True)
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
    compare(run_dir, args.seed, args.limit)


if __name__ == "__main__":
    main()
