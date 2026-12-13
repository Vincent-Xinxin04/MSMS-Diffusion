"""Reusable NIST20 spectrum encoder runner; validation selects best.pt."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml

from src.experiment_nist20 import check_gpus, gpu_ids, module_command, run
from src.experiment_subset_nist20 import ROOT, file_state


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", default=["0", "1"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20, help="最大轮数；满足早停条件会提前结束")
    parser.add_argument(
        "--train-file", type=Path,
        help="可选训练 JSON；省略时读取 configs/train_global_spectrum_encoder.yaml 中的路径",
    )
    parser.add_argument(
        "--validation-file", type=Path,
        help="可选验证 JSON；省略时读取 configs/train_global_spectrum_encoder.yaml 中的路径",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="每卡分子组数；历史启动脚本默认值为 256",
    )
    parser.add_argument("--effective-batch-size", type=int, default=512)
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "checkpoints" / "encoders" / "pretrained_rebuild_batch512",
        help="共享预训练编码器目录；可覆盖，不按单个 decoder 实验分目录",
    )
    args = parser.parse_args()
    if (args.train_file is None) != (args.validation_file is None):
        parser.error("--train-file 和 --validation-file 必须同时提供")
    gpus = gpu_ids(args.gpus)
    check_gpus(gpus)
    per_step = args.batch_size * len(gpus)
    if args.epochs < 1 or args.batch_size < 1 or args.effective_batch_size < per_step or args.effective_batch_size % per_step:
        parser.error("epochs/batch-size 必须为正；effective-batch-size 必须是每步全局 batch 的整数倍")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs" / "train_global_spectrum_encoder.yaml").read_text(encoding="utf-8-sig"))
    input_overrides = {
        "train": args.train_file,
        "validation": args.validation_file,
    }
    for split in ("train", "validation"):
        configured_source = input_overrides[split] or Path(config["data"][f"{split}_file"])
        source = configured_source.expanduser()
        if not source.is_absolute():
            source = ROOT / source
        source = source.resolve()
        if not source.is_file():
            raise FileNotFoundError(f"缺少 {split} split: {source}")
        config["data"][f"{split}_file"] = str(source)
    config["data"]["max_train_groups"] = None
    config["data"]["max_val_groups"] = None
    config["train"]["max_steps_per_epoch"] = None
    config["train"].update(seed=args.seed, epochs=args.epochs,
                           molecules_per_batch=per_step,
                           grad_accumulation=args.effective_batch_size // per_step)
    config["output"]["directory"] = str(output)
    manifest = {
        "protocol": (
            "custom_train_split_encoder_v2"
            if args.train_file is not None else "full_train_encoder_v2"
        ),
        "data": {split: file_state(Path(config["data"][f"{split}_file"]))
                 for split in ("train", "validation")},
        "data_sha256": {
            split: sha256_file(Path(config["data"][f"{split}_file"]))
            for split in ("train", "validation")
        },
        "config": config,
        "physical_gpus": gpus,
        "effective_batch_size": args.effective_batch_size,
        "test_used": False,
    }
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("编码器目录已有不同数据或训练参数；请指定新的 --output-dir")
    else:
        if any((output / name).exists() for name in ("best.pt", "latest.pt")):
            raise ValueError("编码器目录已有未登记检查点；请指定新的 --output-dir")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config_path = output / "train_config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    latest = output / "latest.pt"
    if latest.is_file():
        import torch
        state = torch.load(latest, map_location="cpu")
        if (int(state.get("epoch", 0)) >= args.epochs or state.get("early_stopped", False)) and (output / "best.pt").is_file():
            print(f"全量编码器已完成，复用: {output / 'best.pt'}", flush=True)
            return
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    environment.setdefault("OMP_NUM_THREADS", "1")
    print(f"谱图编码器 train split 预训练，validation 选 best；GPU={gpus}，有效 batch={args.effective_batch_size}", flush=True)
    command = module_command("src.train_global_spectrum_encoder", gpus) + [
        "--config", str(config_path), "--output-dir", str(output), "--device", "cuda",
    ]
    if latest.is_file():
        command += ["--resume", "latest"]
    run(command, environment)
    print(f"可复用编码器: {output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
