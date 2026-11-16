"""Keep long reproduction runs readable while preserving progress and failures."""

from __future__ import annotations

import re
import sys
from typing import TextIO


_PROGRESS = re.compile(
    r"epoch\s+\d+/\d+:|训练进度：|训练准备进度：|推理进度：|"
    r"开始推理：|评测进度：|NIST20 SDF 扫描：|CDDD 编码进度："
)
_ERROR = re.compile(
    r"Traceback \(most recent call last\):|"
    r"\b(?:ERROR|FATAL|RuntimeError|ValueError|TypeError|AssertionError|"
    r"ImportError|ModuleNotFoundError|FileNotFoundError|KeyError|IndexError|"
    r"CalledProcessError|CUDA error|out of memory|NCCL.*error)\b|"
    r"returned non-zero|Killed|错误：|失败："
)
_TRACEBACK_END = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt|Exit|Failure|Fault):"
)


class _ProgressOnlyStream:
    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._pending = ""
        self._in_traceback = False

    def write(self, value: str) -> int:
        self._pending += value
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            self._write_line(line + "\n")
        return len(value)

    def _write_line(self, value: str) -> None:
        line = value.rstrip("\r\n")
        if "Traceback (most recent call last):" in line:
            self._in_traceback = True
            self._stream.write(value)
        elif self._in_traceback:
            self._stream.write(value)
            if _TRACEBACK_END.match(line):
                self._in_traceback = False
        elif _PROGRESS.search(line) or _ERROR.search(line):
            self._stream.write(value)

    def flush(self) -> None:
        if self._pending:
            self._write_line(self._pending)
            self._pending = ""
        self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def enable_progress_only_output() -> None:
    """Filter Python stdout/stderr to progress and error lines for long runs."""
    if getattr(sys, "_ms2mol_progress_only", False):
        return
    sys.stdout = _ProgressOnlyStream(sys.stdout)
    sys.stderr = _ProgressOnlyStream(sys.stderr)
    sys._ms2mol_progress_only = True
