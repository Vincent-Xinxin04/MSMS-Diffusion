"""Continue a trained NIST20 base model and compare validation generations.

The source checkpoint and its run directory are never modified. Test inputs are
intentionally absent from this entry point.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from src.experiment_nist20 import _stop_stage, check_gpus, gpu_ids, module_command, run
from src.experiment_subset_nist20 import NIST20_FULL_DATASET_DIR, ROOT, file_state, prepared_file
from src.utils import get_sampling_defaults


def _checkpoint_epoch(path: Path) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("ablation_mode") != "global_only" or payload.get("batch_in_epoch", 0):
        raise ValueError("续训来源必须是已完成整轮的 global_only 检查点")
    return int(payload["epoch"])


def _summary(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    return {key: metrics.get(key) for key in (
        "Accuracy@1", "Accuracy@5", "Morgan Tanimoto@5",
        "Formula Consistency", "validity", "Inference Time",
    )}


def _progress_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as stream:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: stream.read(1024 * 1024), b""))


def _run_parallel(commands: list[tuple[list[str], int]], parts: list[Path], epoch: int) -> None:
    processes = []
    previous_handlers = {}
    bar = None
    def stop_on_signal(signum, _frame):
        raise SystemExit(128 + signum)
    try:
        if os.name == "posix":
            for signum in (signal.SIGTERM, signal.SIGHUP):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, stop_on_signal)
        for command, gpu in commands:
            print("$ " + " ".join(command), flush=True)
            options = {"cwd": ROOT, "env": dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))}
            if os.name == "posix":
                options["start_new_session"] = True
            else:
                options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            processes.append((subprocess.Popen(command, **options), command))
        bar = tqdm(total=None, desc=f"Validation epoch {epoch}", unit="spectrum", dynamic_ncols=True)
        while True:
            done = 0
            total = 0
            total_known = True
            for part in parts:
                progress = Path(str(part) + ".progress.jsonl")
                done += _progress_count(progress)
                state = Path(str(part) + ".state.json")
                if state.is_file():
                    value = json.loads(state.read_text(encoding="utf-8")).get("sample_count")
                else:
                    value = None
                if value is None and part.is_file():
                    value = json.loads(part.read_text(encoding="utf-8"))["metrics"]["spectrum_count"]
                if value is None:
                    total_known = False
                else:
                    total += int(value)
            if total_known and bar.total != total:
                bar.total = total
                bar.refresh()
            if done > bar.n:
                bar.update(done - bar.n)
            finished = True
            for process, command in processes:
                code = process.poll()
                if code is None:
                    finished = False
                elif code:
                    raise subprocess.CalledProcessError(code, command)
            if finished:
                break
            time.sleep(2)
    except BaseException:
        for process, _ in processes:
            # The launcher may have exited while a GPU worker remains in its group.
            _stop_stage(process)
        raise
    finally:
        if bar is not None:
            bar.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def _merge_shards(output: Path, epoch: int, count: int, prefix: str = "validation_epoch") -> Path:
    target = output / f"{prefix}{epoch}.json"
    progress = Path(str(target) + ".progress.jsonl")
    state = Path(str(target) + ".state.json")
    records = {}
    signature = None
    for shard in range(count):
        part = output / f"{prefix}{epoch}_shard{shard}.json"
        payload = json.loads(part.read_text(encoding="utf-8"))
        expected = int(payload["metrics"]["spectrum_count"])
        part_state = json.loads(Path(str(part) + ".state.json").read_text(encoding="utf-8"))
        current_signature = dict(part_state["signature"])
        if count > 1:
            if current_signature.pop("shard_index") != shard or current_signature.pop("num_shards") != count:
                raise ValueError(f"分片设置不匹配: {part}")
        if signature is None:
            signature = current_signature
        elif signature != current_signature:
            raise ValueError("验证分片的检查点或采样参数不一致")
        seen = 0
        with Path(str(part) + ".progress.jsonl").open(encoding="utf-8") as stream:
            for local_index, line in enumerate(stream):
                row = json.loads(line)
                if row["input_index"] != local_index:
                    raise ValueError(f"分片进度索引不连续: {part}")
                global_index = local_index * count + shard
                row["input_index"] = global_index
                if global_index in records:
                    raise ValueError(f"重复验证谱图索引: {global_index}")
                records[global_index] = row
                seen += 1
        if seen != expected:
            raise ValueError(f"分片记录数不匹配: {part}")
    if sorted(records) != list(range(len(records))):
        raise ValueError("验证分片未完整覆盖所有谱图")
    temporary = Path(str(progress) + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for index in range(len(records)):
            stream.write(json.dumps(records[index], ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, progress)
    temporary = Path(str(state) + ".tmp")
    temporary.write_text(json.dumps({"signature": signature}, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, state)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="已完成第 24 轮的 global_only_extended/latest.pt")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="新的独立续训目录；不得与来源目录相同")
    parser.add_argument("--data-dir", type=Path,
                        default=NIST20_FULL_DATASET_DIR)
    parser.add_argument("--gpus", nargs="+", required=True,
                        help="本次使用的物理 GPU 编号，可指定单卡或多卡，如 3 或 4 7")
    parser.add_argument("--end-epoch", type=int, default=36)
    parser.add_argument("--interval", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-input", type=int, default=None)
    parser.add_argument("--final-step-attempts", type=int, default=None)
    args = parser.parse_args()
    default_samples, default_attempts = get_sampling_defaults()
    if args.samples_per_input is None:
        args.samples_per_input = default_samples
    if args.final_step_attempts is None:
        args.final_step_attempts = default_attempts

    source = args.source.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    data = args.data_dir.expanduser().resolve()
    if not source.is_file() or not (source.parent / "run_config.yaml").is_file():
        parser.error("来源权重及其 run_config.yaml 必须存在")
    if output == source.parent or output in source.parents or source.parent in output.parents:
        parser.error("--output-dir 必须是独立的新目录")
    start = _checkpoint_epoch(source)
    if args.interval < 1 or args.end_epoch <= start or (args.end_epoch - start) % args.interval:
        parser.error("end-epoch 必须大于来源轮次，且差值可被 interval 整除")
    if args.samples_per_input < 1 or args.final_step_attempts < 1:
        parser.error("采样数量必须大于 0")
    gpus = gpu_ids(args.gpus)
    check_gpus(gpus)
    for name in ("train_annotation.jsonl.gz", "validation_annotation.jsonl.gz",
                 "train_references.json.gz", "validation_inputs.jsonl.gz",
                 "validation_references.json.gz"):
        if not prepared_file(data, name).is_file():
            parser.error(f"缺少固定数据文件: {prepared_file(data, name)}")

    settings = {
        "source": file_state(source), "source_config": file_state(source.parent / "run_config.yaml"),
        "source_best": file_state(source.parent / "best.pt")
        if (source.parent / "best.pt").is_file() else None,
        "data": {name: file_state(prepared_file(data, name)) for name in (
            "train_annotation.jsonl.gz", "validation_annotation.jsonl.gz",
            "train_references.json.gz", "validation_inputs.jsonl.gz",
            "validation_references.json.gz")},
        "end_epoch": args.end_epoch, "interval": args.interval, "seed": args.seed,
        "samples_per_input": args.samples_per_input,
        "final_step_attempts": args.final_step_attempts,
        "gpu_count": len(gpus),
    }
    first_stage = source.parent.parent / "global_only"
    history_files = {
        "base_1_12_train.log": first_stage / "train.log",
        "base_1_12_eval_metrics.json": first_stage / "eval_metrics.json",
        "base_13_24_train.log": source.parent / "train.log",
        "base_13_24_eval_metrics.json": source.parent / "eval_metrics.json",
        "source_run_config.yaml": source.parent / "run_config.yaml",
        "base_1_12_validation_samples.json": first_stage / "validation_samples.json",
        "base_13_24_validation_samples.json": source.parent / "validation_samples.json",
    }
    if not history_files["base_13_24_train.log"].is_file():
        parser.error("来源目录缺少 train.log，无法归档之前的训练记录")
    settings["history"] = {name: file_state(path) for name, path in history_files.items()
                           if path.is_file()}
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "continuation_settings.json"
    if settings_path.is_file():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"续训设置已改变，请使用新的输出目录: {output}")
    else:
        if any(output.iterdir()):
            raise ValueError(f"新输出目录必须为空: {output}")
        history = output / "history"
        history.mkdir()
        for name, path in history_files.items():
            if path.is_file():
                shutil.copy2(path, history / name)
        with (output / "train.log").open("w", encoding="utf-8") as combined:
            for name in ("base_1_12_train.log", "base_13_24_train.log"):
                path = history / name
                if path.is_file():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.startswith("[epoch "):
                            combined.write(line + "\n")
        shutil.copy2(source, output / "latest.pt")
        shutil.copy2(source.parent / "run_config.yaml", output / "run_config.yaml")
        if (source.parent / "best.pt").is_file():
            shutil.copy2(source.parent / "best.pt", output / "best.pt")
        settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    epochs = range(start, args.end_epoch + 1, args.interval)
    for epoch in epochs:
        snapshot = source if epoch == start else output / f"checkpoint_epoch{epoch}.pt"
        if epoch != start and not snapshot.is_file():
            resume = output / "latest.pt"
            current = _checkpoint_epoch(resume)
            if current > epoch:
                raise ValueError(f"缺少第 {epoch} 轮快照，不能从第 {current} 轮恢复")
            if current < epoch:
                command = module_command("src.train", gpus) + [
                    "--config", str(source.parent / "run_config.yaml"),
                    "--train-annotations", str(prepared_file(data, "train_annotation.jsonl.gz")),
                    "--val-annotations", str(prepared_file(data, "validation_annotation.jsonl.gz")),
                    "--train-references", str(prepared_file(data, "train_references.json.gz")),
                    "--resume", str(resume), "--epochs", str(epoch),
                    "--seed", str(args.seed),
                ]
                run(command, dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus))))
            if _checkpoint_epoch(resume) != epoch:
                raise RuntimeError(f"训练未完成第 {epoch} 轮")
            shutil.copy2(resume, snapshot)

    print("训练及检查点保存完毕，开始验证集推理。", flush=True)
    for epoch in epochs:
        snapshot = source if epoch == start else output / f"checkpoint_epoch{epoch}.pt"
        sample_path = output / f"validation_epoch{epoch}.json"
        if not sample_path.is_file():
            common = ["--config", str(source.parent / "run_config.yaml"),
                      "--checkpoint", str(snapshot),
                      "--samples", str(prepared_file(data, "validation_inputs.jsonl.gz")),
                      "--reference-file", str(prepared_file(data, "validation_references.json.gz")),
                      "--device", "cuda", "--seed", str(args.seed),
                      "--samples-per-input", str(args.samples_per_input),
                      "--final-step-attempts", str(args.final_step_attempts)]
            commands = []
            for shard, gpu in enumerate(gpus):
                part = output / f"validation_epoch{epoch}_shard{shard}.json"
                if part.is_file():
                    continue
                command = [sys.executable, "-m", "src.sample", *common,
                           "--output", str(part), "--shard-index", str(shard),
                           "--num-shards", str(len(gpus)), "--report-sample-count", "--no-progress"]
                if Path(str(part) + ".progress.jsonl").is_file():
                    command.append("--resume")
                commands.append((command, gpu))
            if commands:
                parts = [output / f"validation_epoch{epoch}_shard{shard}.json"
                         for shard in range(len(gpus))]
                _run_parallel(commands, parts, epoch)
            _merge_shards(output, epoch, len(gpus))
            command = [sys.executable, "-m", "src.sample", *common,
                       "--output", str(sample_path), "--resume", "--no-progress"]
            run(command, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[0])))
        print(json.dumps({"epoch": epoch, "checkpoint": str(snapshot),
                          "validation": _summary(sample_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
