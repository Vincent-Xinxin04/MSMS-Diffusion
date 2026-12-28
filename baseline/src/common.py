"""Shared JSONL helpers for the baseline adapters and orchestration code."""

from __future__ import annotations

import itertools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterator
from urllib.request import Request, urlopen
from pathlib import PurePosixPath


_SENTINEL = object()


def find_conda_executable() -> str | None:
    """Choose an installed Conda executable that supports `conda run`."""
    candidates = []
    path_conda = shutil.which("conda")
    if path_conda:
        candidates.append(path_conda)
    active_conda = os.environ.get("CONDA_EXE")
    if active_conda:
        candidates.append(active_conda)

    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        prefix_path = Path(prefix)
        conda_root = prefix_path.parent.parent if prefix_path.parent.name == "envs" else prefix_path
        candidates.extend((
            str(conda_root / "bin" / "conda"),
            str(conda_root / "condabin" / "conda"),
        ))

    seen = set()
    for candidate in candidates:
        if candidate in seen or not Path(candidate).is_file():
            continue
        seen.add(candidate)
        try:
            result = subprocess.run(
                [candidate, "run", "--help"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                env=_runtime_env(candidate),
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return candidate
    return None


def _runtime_env(conda_executable: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_USER"] = "false"
    if conda_executable:
        # This process may be running inside another Conda installation.
        # Prevent its activation state from leaking into `conda run`.
        for key in tuple(env):
            if key in {
                "CONDA_EXE", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
                "CONDA_PROMPT_MODIFIER", "CONDA_SHLVL", "CONDA_PYTHON_EXE",
            } or key.startswith("CONDA_PREFIX_"):
                env.pop(key, None)
        env["CONDA_EXE"] = conda_executable
    return env


def _micromamba_runtime_env() -> dict[str, str]:
    """Build an isolated environment for a standalone micromamba executable."""
    env = _runtime_env()
    for key in tuple(env):
        if key in {
            "CONDA_EXE", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
            "CONDA_PROMPT_MODIFIER", "CONDA_SHLVL", "CONDA_PYTHON_EXE",
        } or key.startswith("CONDA_PREFIX_"):
            env.pop(key, None)
    env["MAMBA_ROOT_PREFIX"] = env.get(
        "MAMBA_ROOT_PREFIX", str(Path.home() / ".micromamba")
    )
    return env


def _ensure_micromamba() -> str:
    """Find micromamba or install its official Linux x86_64 standalone binary."""
    candidates = [shutil.which("micromamba")]
    candidates.append(str(Path.home() / ".local" / "bin" / "micromamba"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            result = subprocess.run(
                [candidate, "--version"], capture_output=True, text=True, timeout=20
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return str(Path(candidate).resolve())

    target = Path.home() / ".local" / "bin" / "micromamba"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_binary: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="micromamba-install-") as temp_dir:
            archive_path = Path(temp_dir) / "micromamba.tar.bz2"
            with urlopen(
                "https://micro.mamba.pm/api/micromamba/linux-64/latest", timeout=120
            ) as response, archive_path.open("wb") as archive_file:
                shutil.copyfileobj(response, archive_file)
            with tarfile.open(archive_path, mode="r:*") as archive:
                member = next(
                    (
                        item for item in archive.getmembers()
                        if item.name == "bin/micromamba" and item.isfile()
                    ),
                    None,
                )
                if member is None:
                    raise RuntimeError("下载包中没有 bin/micromamba。")
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError("无法读取下载包中的 micromamba 二进制。")
                temporary_binary = target.with_name(f".micromamba-{os.getpid()}.tmp")
                with source, temporary_binary.open("wb") as binary_file:
                    shutil.copyfileobj(source, binary_file)
        temporary_binary.chmod(0o755)
        os.replace(temporary_binary, target)
        temporary_binary = None
        check = subprocess.run(
            [str(target), "--version"], capture_output=True, text=True, timeout=20
        )
        if check.returncode:
            _print_process_failure("Micromamba 下载后无法启动：", check)
            raise RuntimeError("自动安装的 Micromamba 无法运行。")
        print(f"已在用户目录安装 Micromamba：{target}", flush=True)
        return str(target.resolve())
    except Exception as exc:
        raise RuntimeError(
            "找不到 Micromamba，且无法从官方地址自动下载；"
            f"请检查 HPC 节点网络与用户目录权限。原因：{type(exc).__name__}: {exc}"
        ) from exc
    finally:
        if temporary_binary is not None:
            temporary_binary.unlink(missing_ok=True)


def _manager_run_command(
    manager: str, manager_kind: str, env_name: str, command: list[str]
) -> list[str]:
    if manager_kind == "micromamba":
        return [manager, "run", "-n", env_name, *command]
    return [manager, "run", "--no-capture-output", "-n", env_name, *command]


def _manager_environment(
    manager: str, manager_kind: str
) -> dict[str, str]:
    if manager_kind == "micromamba":
        return _micromamba_runtime_env()
    return _runtime_env(manager)


def _print_process_failure(label: str, result: subprocess.CompletedProcess) -> None:
    print(label, file=sys.stderr, flush=True)
    if result.stdout and result.stdout.strip():
        print(result.stdout.rstrip(), file=sys.stderr, flush=True)
    if result.stderr and result.stderr.strip():
        print(result.stderr.rstrip(), file=sys.stderr, flush=True)


def _manager_python_info(
    manager: str, manager_kind: str, env_name: str, root: Path
) -> tuple[str, str, str, bool] | None:
    code = '''
import json, os, sys, sysconfig, tempfile
p = sysconfig.get_paths()["purelib"]
writable = False
try:
    fd, temporary = tempfile.mkstemp(dir=p)
    os.close(fd)
    os.unlink(temporary)
    writable = True
except OSError:
    pass
print(json.dumps({
    "version": ".".join(map(str, sys.version_info[:3])),
    "executable": sys.executable,
    "site_packages": p,
    "writable": writable,
}))
'''
    try:
        result = subprocess.run(
            _manager_run_command(manager, manager_kind, env_name, ["python", "-c", code]),
            cwd=root, capture_output=True, text=True,
            env=_manager_environment(manager, manager_kind), timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(
            f"读取 {manager_kind} 环境 {env_name} 的 Python 信息失败："
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
    if result.returncode:
        _print_process_failure(f"无法启动 {manager_kind} 环境 {env_name}：", result)
        return None
    for line in reversed(result.stdout.splitlines()):
        try:
            info = json.loads(line)
        except ValueError:
            continue
        if (
            isinstance(info, dict)
            and "version" in info
            and "executable" in info
            and "site_packages" in info
            and "writable" in info
        ):
            return (
                str(info["version"]), str(info["executable"]),
                str(info["site_packages"]), bool(info["writable"]),
            )
    _print_process_failure(f"无法读取 {manager_kind} 环境 {env_name} 的 Python 信息：", result)
    return None


def _create_managed_environment(
    manager: str, manager_kind: str, create_command: list[str], env_name: str, root: Path
) -> None:
    command = list(create_command)
    if manager_kind == "micromamba" and command[:2] == ["env", "create"]:
        command = ["create", *command[2:]]
    for index, item in enumerate(command[:-1]):
        if item in ("-n", "--name"):
            command[index + 1] = env_name
            break
    else:
        if manager_kind == "conda" and command[:2] == ["env", "create"]:
            # Keep the environment file first; both Conda and Micromamba accept
            # the name option after it, and this also works with older Conda.
            command.extend(["-n", env_name])
        elif command and command[0] == "create":
            command[1:1] = ["-n", env_name]
        else:
            raise ValueError(f"无法为环境命令指定名称：{command}")
    subprocess.run(
        [manager, *command], cwd=root, check=True,
        env=_manager_environment(manager, manager_kind),
    )


def _env_version_matches(version: str, expected: tuple[int, int] | None) -> bool:
    if expected is None:
        return True
    parts = version.split(".")
    try:
        return (int(parts[0]), int(parts[1])) == expected
    except (IndexError, ValueError):
        return False


def ensure_conda_runtime(
    env_name: str,
    probe: str,
    create_command: list[str],
    setup_commands: list[list[str]],
    ready_flag: str,
    *,
    root: Path,
    python_version: tuple[int, int] | None = None,
    use_micromamba: bool = False,
) -> bool:
    """Validate a baseline runtime, prepare it, and re-enter its package manager."""
    runtime_env = _runtime_env()
    current = subprocess.run(
        [sys.executable, "-c", probe], cwd=root,
        capture_output=True, text=True, env=runtime_env,
    )
    if current.returncode == 0:
        return True
    if ready_flag in sys.argv:
        _print_process_failure(f"标记为已准备的 {env_name} 环境检查失败：", current)
        raise RuntimeError(f"{env_name} 环境检查失败；具体缺项见上方。")
    if use_micromamba:
        manager = _ensure_micromamba()
        manager_kind = "micromamba"
    else:
        manager = find_conda_executable()
        manager_kind = "conda"
        if not manager:
            raise RuntimeError(
                f"当前 Python 缺少 {env_name} 依赖，且找不到支持 `conda run` 的 Conda。"
            )
    manager_env = _manager_environment(manager, manager_kind)
    print(f"{env_name} 使用 {manager_kind}：{manager}", flush=True)
    listing = subprocess.run(
        [manager, "env", "list"], capture_output=True, text=True, check=True,
        env=manager_env,
    ).stdout
    env_names = {
        line.split()[0] for line in listing.splitlines()
        if line.split() and not line.lstrip().startswith("#")
    }

    selected_env = env_name
    if selected_env not in env_names:
        _create_managed_environment(
            manager, manager_kind, create_command, selected_env, root
        )
        env_names.add(selected_env)
    info = _manager_python_info(manager, manager_kind, selected_env, root)

    if info is None or not _env_version_matches(info[0], python_version):
        expected = f"{python_version[0]}.{python_version[1]}" if python_version else "兼容版本"
        found = info[0] if info else "无法启动"
        print(
            f"发现 {selected_env} 使用 Python {found}，要求 {expected}；"
            "保留旧环境并准备兼容环境。",
            flush=True,
        )
        suffix = f"py{python_version[0]}{python_version[1]}" if python_version else "compatible"
        base_name = f"{env_name}_{suffix}"
        selected_env = base_name
        suffix_index = 2
        while selected_env in env_names:
            info = _manager_python_info(manager, manager_kind, selected_env, root)
            if info and _env_version_matches(info[0], python_version):
                break
            selected_env = f"{base_name}_{suffix_index}"
            suffix_index += 1
        else:
            _create_managed_environment(
                manager, manager_kind, create_command, selected_env, root
            )
            env_names.add(selected_env)
            info = _manager_python_info(manager, manager_kind, selected_env, root)
        if info is None or not _env_version_matches(info[0], python_version):
            actual = (
                f"Python {info[0]} ({info[1]})"
                if info else f"{manager_kind} 无法启动环境或读取 Python 信息；请查看上方诊断"
            )
            raise RuntimeError(
                f"新建的 {manager_kind} 环境 {selected_env} 未满足 Python {expected}；"
                f"实际检测结果：{actual}。环境已保留，可检查后重试。"
            )

    print(
        f"{selected_env} Python {info[0]}: {info[1]} "
        f"(site-packages: {info[2]}, writable={info[3]})",
        flush=True,
    )

    target_probe = _manager_run_command(
        manager, manager_kind, selected_env, ["python", "-c", probe]
    )
    probe_result = subprocess.run(
        target_probe, cwd=root, capture_output=True, text=True, env=manager_env
    )
    if probe_result.returncode:
        _print_process_failure(f"{selected_env} 安装前检查未通过：", probe_result)
        if not info[3]:
            print(
                f"环境 {selected_env} 的 site-packages 不可写；为避免装到 ~/.local，准备用户可写环境。",
                flush=True,
            )
            suffix = (
                f"py{python_version[0]}{python_version[1]}_user"
                if python_version else "writable"
            )
            base_name = f"{env_name}_{suffix}"
            selected_env = base_name
            suffix_index = 2
            while selected_env in env_names:
                info = _manager_python_info(manager, manager_kind, selected_env, root)
                if (
                    info
                    and _env_version_matches(info[0], python_version)
                    and info[3]
                ):
                    break
                selected_env = f"{base_name}_{suffix_index}"
                suffix_index += 1
            else:
                _create_managed_environment(
                    manager, manager_kind, create_command, selected_env, root
                )
                env_names.add(selected_env)
                info = _manager_python_info(manager, manager_kind, selected_env, root)
            if (
                info is None
                or not _env_version_matches(info[0], python_version)
                or not info[3]
            ):
                raise RuntimeError(
                    f"无法创建 Python {python_version} 且 site-packages 可写的环境 {selected_env}。"
                )
            print(
                f"使用兼容环境 {selected_env}，Python {info[0]}: {info[1]} "
                f"(site-packages: {info[2]})",
                flush=True,
            )
            target_probe = _manager_run_command(
                manager, manager_kind, selected_env, ["python", "-c", probe]
            )
            probe_result = subprocess.run(
                target_probe, cwd=root, capture_output=True, text=True, env=manager_env
            )
        if probe_result.returncode:
            for setup in setup_commands:
                if setup and setup[0] == "conda":
                    command = [
                        manager, "install", "-y", "-n", selected_env, *setup[1:]
                    ]
                else:
                    command = _manager_run_command(
                        manager, manager_kind, selected_env, setup
                    )
                subprocess.run(command, cwd=root, check=True, env=manager_env)
    probe_result = subprocess.run(
        target_probe, cwd=root, capture_output=True, text=True, env=manager_env
    )
    if probe_result.returncode:
        _print_process_failure(f"自动准备后的 {selected_env} 环境检查仍未通过：", probe_result)
        raise RuntimeError(f"{selected_env} 环境仍未就绪；按上方诊断修复后重试。")
    user_args = [item for item in sys.argv[1:] if item != ready_flag]
    command = _manager_run_command(
        manager,
        manager_kind,
        selected_env,
        ["python", str(Path(sys.argv[0]).resolve()), *user_args, ready_flag],
    )
    print(f"{selected_env} 环境已准备，正在重新启动当前复现脚本。", flush=True)
    subprocess.run(command, cwd=root, check=True, env=manager_env)
    return False


def evaluate_available_predictions(root: Path, current_name: str, current_path: Path) -> None:
    """Rebuild the shared table from every model prediction already present."""
    results = root / "data" / "Results" / "NIST20_baselines"
    predictions = results / "predictions"
    input_path = root / "data" / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
    available: dict[str, Path] = {}

    def add_if_valid(label: str, path: Path) -> None:
        if not path.is_file() or not path.stat().st_size:
            return
        try:
            validate_predictions(input_path, path, top_k=10)
        except (OSError, ValueError):
            return
        available[label] = path

    for label, paths in (
        ("Spec2Mol", (predictions / "spec2mol" / "spec2mol.jsonl",)),
        ("MS2Mol", (predictions / "ms2mol" / "ms2mol.jsonl",)),
        ("DiffMS", (predictions / "diffms" / "diffms.jsonl",)),
        ("FRIGID", (predictions / "frigid" / "frigid.jsonl", predictions / "frigid.jsonl")),
        ("MADGEN", (predictions / "madgen" / "madgen.jsonl",)),
        ("MSAnchor", (predictions / "msanchor" / "msanchor.jsonl",)),
    ):
        for path in paths:
            if label not in available:
                add_if_valid(label, path)

    for label, slug in (("MADGEN", "madgen"),):
        model_dir = predictions / slug
        for path in sorted(model_dir.glob("seed_*.jsonl")):
            seed = path.stem.removeprefix("seed_")
            if seed.isdigit():
                add_if_valid(f"{label}_seed_{seed}", path)
    available[current_name] = current_path
    command = [
        sys.executable,
        str(root / "src" / "evaluate_predictions.py"),
        "--ground-truth", str(root / "data" / "Processed data" / "NIST20_reproduction" / "ground_truth.jsonl"),
        "--output-dir", str(results),
    ]
    for name, path in available.items():
        command.extend(("--predictions", f"{name}={path}"))
    subprocess.run(command, cwd=root, check=True)


def ensure_download(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    md5: str | None = None,
) -> Path:
    """Download one model-owned asset with resumable ranges and optional MD5."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    def valid(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        if expected_size is not None and path.stat().st_size != expected_size:
            return False
        if md5:
            digest = hashlib.md5()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest().lower() == md5.lower()
        return True

    if valid(destination):
        print(f"资源已存在且校验通过：{destination}", flush=True)
        return destination

    partial = destination.with_name(destination.name + ".part")
    if expected_size is not None and partial.exists() and partial.stat().st_size > expected_size:
        partial.unlink()
    chunk_size = 8 * 1024 * 1024
    interactive = sys.stdout.isatty()
    download_started = time.monotonic()
    downloaded_this_run = 0
    last_reported = 0
    progress_active = False

    def duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    while (
        expected_size is None
        or not partial.exists()
        or partial.stat().st_size < expected_size
    ):
        offset = partial.stat().st_size if partial.exists() else 0
        end = offset + chunk_size - 1
        headers = {"User-Agent": "MS2Mol-baselines/1.0"}
        if expected_size is not None:
            end = min(end, expected_size - 1)
        if offset:
            headers["Range"] = f"bytes={offset}-{end}"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=120) as response:
                if offset and response.status != 206:
                    partial.unlink(missing_ok=True)
                    continue
                mode = "ab" if offset and response.status == 206 else "wb"
                written = offset if mode == "ab" else 0
                with partial.open(mode) as target:
                    while block := response.read(1024 * 1024):
                        target.write(block)
                        written += len(block)
                        downloaded_this_run += len(block)
                        now = time.monotonic()
                        if interactive or now - last_reported >= 2:
                            elapsed = max(now - download_started, 1e-6)
                            speed = downloaded_this_run / elapsed
                            if expected_size:
                                fraction = min(written / expected_size, 1.0)
                                bar_width = 24
                                filled = int(bar_width * fraction)
                                bar = "=" * filled + ">" * (filled < bar_width) + " " * max(0, bar_width - filled - 1)
                                remaining = max(expected_size - written, 0) / speed if speed else 0
                                message = (
                                    f"下载 {destination.name} [{bar}] {fraction * 100:5.1f}% "
                                    f"{written / 1024**2:.0f}/{expected_size / 1024**2:.0f} MiB "
                                    f"{speed / 1024**2:.2f} MiB/s 剩余 {duration(remaining)}"
                                )
                            else:
                                message = (
                                    f"下载 {destination.name}：{written / 1024**2:.0f} MiB "
                                    f"{speed / 1024**2:.2f} MiB/s 已用 {duration(elapsed)}"
                                )
                            if interactive:
                                print(f"\r{message}", end="", flush=True)
                                progress_active = True
                            else:
                                print(message, flush=True)
                            last_reported = now
            if expected_size is None:
                break
            if partial.stat().st_size > expected_size:
                partial.unlink(missing_ok=True)
                raise IOError(f"下载文件超过预期大小：{destination}")
        except Exception:
            if interactive and progress_active:
                print()
            time.sleep(2)
            raise

    if interactive and progress_active:
        print()
    if not valid(partial):
        actual = partial.stat().st_size if partial.exists() else 0
        partial.unlink(missing_ok=True)
        raise IOError(
            f"下载文件校验失败：{destination}；实际大小 {actual}，"
            f"预期大小 {expected_size}，MD5 {md5 or '未指定'}"
        )
    os.replace(partial, destination)
    print(f"下载完成并校验通过：{destination}", flush=True)
    return destination


def extract_tarball(
    archive_path: Path,
    destination: Path,
    *,
    selected_files: set[str] | None = None,
) -> list[Path]:
    """Safely extract regular files from an official model archive."""
    selected_files = selected_files or set()
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        available = {member.name for member in members if member.isfile()}
        missing = selected_files.difference(available)
        if missing:
            raise FileNotFoundError(
                f"{archive_path.name} 缺少文件：{', '.join(sorted(missing))}"
            )
        for member in members:
            if selected_files and member.name not in selected_files:
                continue
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"模型压缩包含非常规文件：{member.name}")
            parts = PurePosixPath(member.name).parts
            if not parts or PurePosixPath(member.name).is_absolute() or ".." in parts:
                raise ValueError(f"模型压缩包包含越界路径：{member.name}")
            target = destination.joinpath(*parts)
            target_resolved = target.resolve()
            try:
                target_resolved.relative_to(destination.resolve())
            except ValueError as exc:
                raise ValueError(f"模型压缩包包含越界路径：{member.name}") from exc
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.is_file() and target.stat().st_size == member.size:
                extracted.append(target)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise IOError(f"无法读取压缩包成员：{member.name}")
            temporary = target.with_name(target.name + ".part")
            with source, temporary.open("wb") as output:
                while block := source.read(8 * 1024 * 1024):
                    output.write(block)
            if temporary.stat().st_size != member.size:
                temporary.unlink(missing_ok=True)
                raise IOError(f"解压大小不符：{member.name}")
            os.replace(temporary, target)
            extracted.append(target)
    return extracted


def read_jsonl(
    path: Path, *, progress_desc: str | None = None
) -> Iterator[dict[str, Any]]:
    progress = None
    if progress_desc:
        try:
            from tqdm import tqdm

            progress = tqdm(
                total=path.stat().st_size,
                desc=progress_desc,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                dynamic_ncols=True,
            )
        except ImportError:
            progress = None
    with path.open("r", encoding="utf-8") as source:
        try:
            for line_number, line in enumerate(source, start=1):
                if progress is not None:
                    progress.update(len(line.encode("utf-8")))
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} 第 {line_number} 行不是有效 JSON") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path} 第 {line_number} 行必须是 JSON 对象")
                yield row
        finally:
            if progress is not None:
                progress.close()


def write_jsonl_atomic(
    path: Path,
    rows: Iterator[dict[str, Any]],
    flush_every: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as target:
            for index, row in enumerate(rows, start=1):
                target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                if flush_every > 0 and index % flush_every == 0:
                    target.flush()
            target.flush()
            os.fsync(target.fileno())
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def validate_model_input(path: Path, contract: dict[str, Any]) -> int:
    required_fields = contract.get("required_fields", [])
    forbidden_fields = set(contract.get("forbidden_fields", []))
    count = 0
    seen: set[str] = set()
    for row in read_jsonl(path):
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"模型输入第 {count + 1} 条缺少有效 sample_id")
        if sample_id in seen:
            raise ValueError(f"模型输入出现重复 sample_id：{sample_id}")
        seen.add(sample_id)
        missing = [field for field in required_fields if field not in row]
        if missing:
            raise ValueError(f"{sample_id} 缺少模型输入字段：{', '.join(missing)}")
        leaked = sorted(forbidden_fields.intersection(row))
        if leaked:
            raise ValueError(f"{sample_id} 的模型输入包含真值字段：{', '.join(leaked)}")
        peaks = row.get("peaks")
        if not isinstance(peaks, list):
            raise ValueError(f"{sample_id} 的 peaks 必须是数组")
        for peak in peaks:
            if (
                not isinstance(peak, list)
                or len(peak) != 2
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in peak)
            ):
                raise ValueError(f"{sample_id} 包含无效峰值；每项应为 [mz, intensity]")
        count += 1
    if count == 0:
        raise ValueError("模型输入 JSONL 为空")
    return count


def validate_predictions(
    input_path: Path,
    prediction_path: Path,
    top_k: int,
) -> int:
    """Validate one prediction row per input, with stable sample order."""
    if not prediction_path.is_file():
        raise FileNotFoundError(f"适配器没有生成候选文件：{prediction_path}")

    input_rows = read_jsonl(input_path)
    prediction_rows = read_jsonl(prediction_path)
    count = 0
    seen: set[str] = set()
    for source, prediction in itertools.zip_longest(
        input_rows, prediction_rows, fillvalue=_SENTINEL
    ):
        if source is _SENTINEL or prediction is _SENTINEL:
            raise ValueError("候选文件行数必须与模型输入完全一致")
        sample_id = source.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"模型输入第 {count + 1} 条缺少有效 sample_id")
        if sample_id in seen:
            raise ValueError(f"模型输入出现重复 sample_id：{sample_id}")
        seen.add(sample_id)
        if prediction.get("sample_id") != sample_id:
            raise ValueError(
                "候选与输入样本顺序/编号不匹配："
                f"期望 {sample_id}，得到 {prediction.get('sample_id')}"
            )
        candidates = prediction.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError(f"{sample_id} 的 candidates 必须是数组")
        if len(candidates) > top_k:
            raise ValueError(f"{sample_id} 输出了 {len(candidates)} 个候选，最多允许 {top_k} 个")
        for rank, candidate in enumerate(candidates, start=1):
            if candidate is None:
                continue  # Failed native sample keeps its rank slot.
            smiles = candidate if isinstance(candidate, str) else (
                candidate.get("smiles") if isinstance(candidate, dict) else None
            )
            if not isinstance(smiles, str) or not smiles.strip():
                raise ValueError(f"{sample_id} 第 {rank} 个候选没有有效 SMILES")
        elapsed = prediction.get("inference_seconds")
        if elapsed is None:
            raise ValueError(f"{sample_id} 缺少 inference_seconds")
        try:
            elapsed = float(elapsed)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{sample_id} 的 inference_seconds 不是数字") from exc
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"{sample_id} 的 inference_seconds 必须是有限非负数")
        count += 1
    if count == 0:
        raise ValueError("模型输入为空，无法验证候选输出")
    return count


_PROGRESS_RE = re.compile(
    r"epoch\s+\d+/\d+:|训练进度：|训练准备进度：|推理进度：|"
    r"开始推理：|评测进度：|NIST20 SDF 扫描：|CDDD 编码进度："
)
_ERROR_RE = re.compile(
    r"Traceback \(most recent call last\):|"
    r"\b(?:ERROR|FATAL|RuntimeError|ValueError|TypeError|AssertionError|"
    r"ImportError|ModuleNotFoundError|FileNotFoundError|KeyError|IndexError|"
    r"CalledProcessError|CUDA error|out of memory|NCCL.*error)\b|"
    r"returned non-zero|Killed|错误：|失败："
)
_TRACEBACK_END_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt|Exit|Failure|Fault):"
)


class _ProgressOnlyStream:
    def __init__(self, stream) -> None:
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
            if _TRACEBACK_END_RE.match(line):
                self._in_traceback = False
        elif _PROGRESS_RE.search(line) or _ERROR_RE.search(line):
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
