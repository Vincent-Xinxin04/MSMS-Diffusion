"""Show approximate progress of a running NIST20 study shard scan on Linux."""
from __future__ import annotations

import os
import time
from pathlib import Path


def _running_study_pids() -> list[int]:
    result = []
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            command = (process / "cmdline").read_bytes().replace(b"\0", b" ")
        except (OSError, PermissionError):
            continue
        if b"src.study_nist20" in command:
            result.append(int(process.name))
    return result


def _snapshot(pid: int) -> tuple[str, float, int, int] | None:
    descriptor_dir = Path(f"/proc/{pid}/fd")
    try:
        descriptors = list(descriptor_dir.iterdir())
    except (OSError, PermissionError):
        return None
    for descriptor in descriptors:
        try:
            target = Path(os.readlink(descriptor))
            if (".training_shards" not in target.parts
                    or not target.name.startswith("part-")
                    or not target.name.endswith(".jsonl.gz")):
                continue
            shards = sorted(target.parent.glob("part-*.jsonl.gz"))
            if target not in shards:
                continue
            info = Path(f"/proc/{pid}/fdinfo/{descriptor.name}").read_text()
            position = int(next(line.split()[1] for line in info.splitlines()
                                if line.startswith("pos:")))
            total_bytes = sum(path.stat().st_size for path in shards)
            completed_bytes = sum(path.stat().st_size for path in shards[:shards.index(target)])
            completed_bytes += min(position, target.stat().st_size)
            split = "validation" if "validation_annotation" in target.parent.name else "train"
            return (split, completed_bytes / max(total_bytes, 1),
                    shards.index(target) + 1, len(shards))
        except (OSError, PermissionError, StopIteration, ValueError):
            continue
    return None


def main() -> None:
    if not Path("/proc").is_dir():
        raise SystemExit("此进度查看器仅适用于 Linux 服务器")
    pids = _running_study_pids()
    if not pids:
        raise SystemExit("当前没有运行中的 src.study_nist20 进程")
    pid = pids[-1]
    first = _snapshot(pid)
    if first is None:
        print(f"study PID={pid} 当前未读取注释分片；可能已进入训练或正在切换文件。")
        return
    split, fraction, shard, count = first
    print(f"{split} 分片扫描约 {fraction:.1%}（第 {shard}/{count} 个分片）；正在采样 5 秒估算速度…", flush=True)
    started = time.monotonic()
    time.sleep(5)
    second = _snapshot(pid)
    if second is None or second[0] != split:
        print("扫描阶段已切换；请查看训练终端的下一条输出。")
        return
    elapsed = time.monotonic() - started
    speed = (second[1] - fraction) / elapsed
    eta = f"，当前分片集预计还需 {int((1 - second[1]) / speed / 60)} 分钟" if speed > 0 else "，暂时无法估算剩余时间"
    print(f"{split} 分片扫描约 {second[1]:.1%}{eta}。此值按压缩文件读取字节估算。")


if __name__ == "__main__":
    main()
