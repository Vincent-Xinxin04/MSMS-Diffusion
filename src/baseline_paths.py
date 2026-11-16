"""Expose this project's existing data directory to the copied baseline snapshot."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def ensure_shared_data() -> Path:
    baseline_root = ROOT / "baseline"
    shared_data = ROOT / "data"
    baseline_data = baseline_root / "data"
    if not shared_data.is_dir():
        raise FileNotFoundError(f"缺少项目数据目录: {shared_data}")
    if baseline_data.is_symlink():
        if baseline_data.resolve() != shared_data.resolve():
            raise RuntimeError(f"{baseline_data} 未指向 {shared_data}")
    elif baseline_data.exists():
        raise RuntimeError(f"{baseline_data} 已存在，不能覆盖")
    else:
        baseline_data.symlink_to(shared_data, target_is_directory=True)
    return baseline_root
