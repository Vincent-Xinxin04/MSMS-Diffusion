#!/usr/bin/env python3
"""准备 MIST decoder 所需的 FRIGID 与独立 CDDD Conda 环境及模型资源。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPRO_DIR = Path(__file__).resolve().parent
CDDD_VERSION = "0.1.0.post0"
CDDD_ENV_BASE_NAME = "mist_cddd_py311"
READY_FLAG = "--mist-server-runtime-ready"


def ensure_cddd_runtime(root: Path) -> Path:
    """Install JAX CDDD in Python 3.11, separate from FRIGID's Python 3.10."""
    sys.path.insert(0, str(REPRO_DIR))
    from common import find_conda_executable

    conda = find_conda_executable()
    if not conda:
        raise RuntimeError("找不到 Conda，无法准备 Python 3.11 的 CDDD 环境。")

    listing = subprocess.run(
        [conda, "env", "list", "--json"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    existing_prefixes = json.loads(listing.stdout).get("envs", [])
    existing_names = {Path(prefix).name for prefix in existing_prefixes}
    env_name = CDDD_ENV_BASE_NAME
    suffix = 2
    while env_name in existing_names:
        probe = subprocess.run(
            [
                conda, "run", "--no-capture-output", "-n", env_name,
                "python", "-c", "import sys; assert sys.version_info[:2] == (3, 11)",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            break
        env_name = f"{CDDD_ENV_BASE_NAME}_{suffix}"
        suffix += 1
    else:
        subprocess.run(
            [
                conda, "create", "-y", "-n", env_name,
                "python=3.11", "pip",
            ],
            cwd=root,
            check=True,
        )

    python_command = [conda, "run", "--no-capture-output", "-n", env_name, "python"]
    package_probe = subprocess.run(
        python_command + ["-c", "import jax_cddd.inference"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if package_probe.returncode:
        subprocess.run(
            python_command + ["-m", "pip", "install", f"jax-cddd=={CDDD_VERSION}"],
            cwd=root,
            check=True,
        )

    # Download and checksum CDDD weights before starting the decoder run.
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.2")
    subprocess.run(
        python_command + [
            "-c",
            "from jax_cddd.inference import CDDDModel; CDDDModel(warmup=False)",
        ],
        cwd=root,
        check=True,
        env=os.environ.copy(),
    )
    prefix_result = subprocess.run(
        python_command + ["-c", "import sys; print(sys.prefix)"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    prefix = Path(prefix_result.stdout.strip().splitlines()[-1]).resolve()
    if not (prefix / "bin" / "python").is_file():
        raise RuntimeError(f"Python 3.11 CDDD 环境路径无效：{prefix}")
    return prefix


def main() -> int:
    parser = argparse.ArgumentParser(description="准备 MIST decoder 服务器运行环境")
    parser.add_argument(
        "--prefix-file",
        type=Path,
        required=True,
        help="写入已准备好的 Conda 环境路径",
    )
    parser.add_argument(
        "--cddd-prefix-file",
        type=Path,
        required=True,
        help="写入 Python 3.11 CDDD 环境路径",
    )
    parser.add_argument("--mist-checkpoint-dir", type=Path,
                        help="复用已有 FRIGID/checkpoints/mist_msg_aug.ckpt")
    parser.add_argument(READY_FLAG, action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    sys.path.insert(0, str(REPRO_DIR))
    import frigid

    runtime_ready = frigid.ensure_frigid_runtime(full=False, ready_flag=READY_FLAG)
    if not runtime_ready:
        # ensure_frigid_runtime 会在选定的 Python 3.10 环境中重新执行本脚本。
        return 0

    cddd_prefix = ensure_cddd_runtime(ROOT)

    # 在耗时的 decoder 训练前下载并校验公开 MIST checkpoint。
    if args.mist_checkpoint_dir is None:
        frigid.prepare_assets(full=False, mist_only=True)
    else:
        mist_path = args.mist_checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"
        if not mist_path.is_file():
            raise FileNotFoundError(f"已有 MIST 权重不存在: {mist_path}")
        print(f"复用已有 MIST 权重: {mist_path}", flush=True)

    args.prefix_file.parent.mkdir(parents=True, exist_ok=True)
    args.prefix_file.write_text(str(Path(sys.prefix).resolve()), encoding="utf-8")
    args.cddd_prefix_file.parent.mkdir(parents=True, exist_ok=True)
    args.cddd_prefix_file.write_text(str(cddd_prefix), encoding="utf-8")
    print(f"MIST 服务器运行环境已准备：{sys.prefix}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
