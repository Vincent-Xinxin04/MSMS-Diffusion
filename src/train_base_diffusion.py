"""Run the recorded Base24 -> gated-attention -> joint Base36 recipe.

This is the single public decoder-training entry point for the historical
Base36 schedule. It only writes under the caller-provided --output-dir.
Pretrain the shared encoder separately with src.pretrain_nist20_encoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
import yaml

from src.experiment_nist20 import check_gpus, gpu_ids, module_command, run
from src.experiment_subset_nist20 import ROOT
from src.datasets.spectra_dataset import RawSpectrumSplit


RECIPE = [
    {
        "name": "base24",
        "target_epoch": 24,
        "source": None,
        "source_epoch": None,
        "validation": True,
        "save_interval": 24,
        "freeze_encoder": True,
        "peak_attention": False,
        "denoiser_lr": 1e-3,
        "encoder_lr": None,
    },
    {
        "name": "attention_to30",
        "target_epoch": 30,
        "source": ["base24", "latest.pt"],
        "source_epoch": 24,
        "validation": True,
        "save_interval": 10,
        "freeze_encoder": True,
        "peak_attention": True,
        "denoiser_lr": 2e-4,
        "encoder_lr": None,
    },
    {
        "name": "frozen32",
        "target_epoch": 32,
        "source": ["attention_to30", "checkpoint_epoch30.pt"],
        "source_epoch": 30,
        "validation": False,
        "save_interval": 32,
        "freeze_encoder": True,
        "peak_attention": True,
        "denoiser_lr": 2e-4,
        "encoder_lr": None,
    },
    {
        "name": "joint36",
        "target_epoch": 36,
        "source": ["frozen32", "latest.pt"],
        "source_epoch": 32,
        "validation": False,
        "save_interval": 36,
        "freeze_encoder": False,
        "peak_attention": True,
        "denoiser_lr": 2e-5,
        "encoder_lr": 2e-6,
    },
]

# The reusable encoder registry records this hash for a separate official
# Base24 branch. The direct Base24 parent of the 21/52/67 model has no recorded
# encoder hash, so its exact encoder identity cannot currently be verified.
HISTORICAL_ENCODER_SHA256 = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_manifest(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _checkpoint_state(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("ablation_mode") != "global_only":
        raise ValueError(f"不是 global_only 检查点: {path}")
    return payload


def _stage_artifacts(stage_dir: Path, phase_name: str) -> dict:
    latest = stage_dir / "latest.pt"
    result = {"latest_sha256": _sha256(latest)}
    if phase_name == "attention_to30":
        result["epoch30_sha256"] = _sha256(stage_dir / "checkpoint_epoch30.pt")
    return result


def _cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus", nargs="+", default=None,
        help="兼容参数：未分别指定阶段 GPU 时，所有阶段使用这些卡",
    )
    parser.add_argument(
        "--base-gpus", nargs="+", default=None,
        help="Base24 阶段 GPU；历史配置为 2 张卡，例如 --base-gpus 3 4",
    )
    parser.add_argument(
        "--continuation-gpus", nargs="+", default=None,
        help="epoch24→36 阶段 GPU；历史配置为 8 张卡",
    )
    parser.add_argument("--encoder-checkpoint", type=Path, required=True,
                        help="共享预训练编码器 best.pt；不在 decoder 实验目录内生成")
    parser.add_argument("--train-data", type=Path, required=True,
                        help="固定三分之一 train raw JSON")
    parser.add_argument("--val-data", type=Path, required=True,
                        help="固定三分之一 validation raw JSON")
    parser.add_argument("--train-references", type=Path, required=True,
                        help="训练 split 的母体 InChIKey→SMILES 参考表；不读取碎片注释")
    parser.add_argument("--val-references", type=Path, required=True,
                        help="验证 split 的母体 InChIKey→SMILES 参考表；不读取碎片注释")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="本次 Base36 实验目录；各阶段 checkpoint 放在其子目录")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument(
        "--set", nargs="*", default=[],
        help="额外配置覆盖（如 model.physics_valence_loss_weight=0.2），透传给各阶段 src.train",
    )
    args = parser.parse_args()
    if args.seed != 42:
        parser.error("历史 Base36 复现固定使用 seed 42")
    if args.loader_workers < 0:
        parser.error("--loader-workers 不能小于 0")
    return args


def main() -> None:
    args = _cli()
    if not args.gpus and not (args.base_gpus and args.continuation_gpus):
        raise ValueError(
            "请提供 --gpus，或分别提供 --base-gpus 与 --continuation-gpus"
        )
    shared_gpus = gpu_ids(args.gpus) if args.gpus else None
    base_gpus = gpu_ids(args.base_gpus) if args.base_gpus else shared_gpus
    continuation_gpus = (
        gpu_ids(args.continuation_gpus)
        if args.continuation_gpus else shared_gpus
    )
    if base_gpus is None or continuation_gpus is None:
        raise ValueError("Base24 和 continuation 阶段都必须指定 GPU")
    for requested_gpus in {tuple(base_gpus), tuple(continuation_gpus)}:
        check_gpus(list(requested_gpus))
        if 32 % len(requested_gpus):
            raise ValueError("为保持历史 global batch 32，GPU 数量必须整除 32")
    base_batch_size = 32 // len(base_gpus)
    continuation_batch_size = 32 // len(continuation_gpus)

    encoder = args.encoder_checkpoint.expanduser().resolve()
    train_data = args.train_data.expanduser().resolve()
    val_data = args.val_data.expanduser().resolve()
    train_references = args.train_references.expanduser().resolve()
    val_references = args.val_references.expanduser().resolve()
    config = args.config.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    for path, label in ((encoder, "encoder checkpoint"), (train_data, "train data"),
                        (val_data, "validation data"),
                        (train_references, "train molecular references"),
                        (val_references, "validation molecular references"),
                        (config, "config")):
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {label}: {path}")
    if train_data.suffix.lower() != ".json" or val_data.suffix.lower() != ".json":
        raise ValueError("Base36 raw-data 入口要求 train/validation 输入为 JSON 文件")
    def overlaps_file(path: Path) -> bool:
        return (
            output == path.parent
            or output in path.parents
            or path.parent in output.parents
        )

    if any(overlaps_file(path) for path in (
        train_data, val_data, train_references, val_references, encoder
    )):
        raise ValueError("--output-dir 不能位于数据目录或编码器文件的父目录中")
    if train_data == val_data:
        raise ValueError("train 与 validation 必须是不同文件")
    for path, split_name, expected_spectra in (
        (train_data, "train", 28_842),
        (val_data, "validation", 876),
    ):
        with RawSpectrumSplit(path) as split:
            if int(split.n_ms2) != expected_spectra:
                raise ValueError(
                    f"{split_name} 谱图数为 {split.n_ms2}，历史三分之一划分应为 "
                    f"{expected_spectra}: {path}"
                )

    encoder_manifest = encoder.parent / "manifest.json"
    if not encoder_manifest.is_file():
        raise FileNotFoundError(f"预训练编码器缺少来源 manifest: {encoder_manifest}")
    encoder_info = json.loads(encoder_manifest.read_text(encoding="utf-8"))
    if (encoder_info.get("protocol") != "full_train_encoder_v2"
            or encoder_info.get("test_used") is not False):
        raise ValueError("编码器必须来自 full_train_encoder_v2，且 test 未参与训练或选模")
    encoder_train = encoder_info.get("config", {}).get("train", {})
    encoder_gpus = encoder_info.get("physical_gpus", [])
    if len(encoder_gpus) != 2:
        raise ValueError("历史编码器批次记录要求两张 GPU；编码器 manifest 与该卡数不符")
    encoder_global_batch = int(encoder_train.get("molecules_per_batch", 0))
    encoder_accumulation = int(encoder_train.get("grad_accumulation", 0))
    encoder_model = encoder_info.get("config", {}).get("model", {})
    if (encoder_train.get("seed") != 42
            or encoder_train.get("epochs") != 20
            or encoder_train.get("lr") != 3e-4
            or encoder_train.get("min_lr") != 3e-5
            or encoder_train.get("weight_decay") != 1e-4
            or encoder_train.get("warmup_fraction") != 0.05
            or encoder_train.get("gradient_clip") != 1.0
            or encoder_train.get("peak_dropout") != 0.1
            or encoder_train.get("intensity_jitter") != 0.1
            or encoder_train.get("temperature_global") != 0.07
            or encoder_train.get("temperature_peak") != 0.1
            or encoder_train.get("peak_warmup_fraction") != 0.1
            or encoder_train.get("loss_peak_aug") != 0.25
            or encoder_train.get("loss_peak_cross") != 0.25
            or encoder_train.get("loss_mask") != 0.1
            or encoder_train.get("loss_metadata") != 0.05
            or encoder_train.get("min_epochs") != 10
            or encoder_train.get("early_stopping_patience") != 5
            or encoder_train.get("early_stopping_min_delta") != 0.002
            or encoder_global_batch % len(encoder_gpus)
            or encoder_global_batch // len(encoder_gpus) != 256
            or encoder_accumulation != 1
            or encoder_global_batch * encoder_accumulation != 512
            or encoder_model.get("hidden_dim") != 256
            or encoder_model.get("num_layers") != 4
            or encoder_model.get("num_heads") != 4
            or encoder_model.get("dropout") != 0.1
            or encoder_model.get("mass_bins") != 2049):
        raise ValueError("编码器 manifest 与历史 seed/训练轮数/LR/256-per-GPU、effective-batch512 不符")
    encoder_config = yaml.safe_load(
        (ROOT / "configs" / "train_global_spectrum_encoder.yaml").read_text(encoding="utf-8-sig")
    )
    recorded_data = encoder_info.get("data", {})
    recorded_hashes = encoder_info.get("data_sha256", {})
    for split in ("train", "validation"):
        key = "train_file" if split == "train" else "validation_file"
        expected_path = (ROOT / encoder_config["data"][key]).resolve()
        recorded_path = Path(recorded_data.get(split, {}).get("path", "")).resolve()
        if recorded_path != expected_path or recorded_hashes.get(split) != _sha256(expected_path):
            raise ValueError(f"编码器 {split} 数据路径或 SHA-256 与当前完整划分不符")

    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
        text=True, check=False,
    )
    code_commit = git.stdout.strip() if git.returncode == 0 else "unknown"
    settings = {
        "recipe": "base24_attention_to30_frozen_to32_joint_to36_v2",
        "code_commit": code_commit,
        "seed": 42,
        "extra_overrides": list(args.set),
        "gpus": sorted(set(base_gpus) | set(continuation_gpus)),
        "gpu_profiles": {
            "base24": {
                "gpus": base_gpus,
                "per_gpu_batch_size": base_batch_size,
            },
            "continuation": {
                "gpus": continuation_gpus,
                "per_gpu_batch_size": continuation_batch_size,
            },
        },
        "global_batch_size": 32,
        "precision": "bfloat16",
        "warmup_steps_requested": 1000,
        "resume_checkpoint_policy": (
            "prefer last_epoch.pt with per-rank RNG state for exact epoch-boundary replay; "
            "fall back to latest.pt step checkpoints only when no valid boundary snapshot exists"
        ),
        "optimizer_boundary_behavior": (
            "initialize-from-checkpoint resets AdamW state and preserves global_step, "
            "and uses that accumulated step for the historical Base36 warmup behavior"
        ),
        "training_config": str(config),
        "training_config_sha256": _sha256(config),
        "encoder_checkpoint": str(encoder),
        "encoder_sha256": _sha256(encoder),
        "historical_alignment": {},
        "encoder_manifest": encoder_info,
        "train_data": {"path": str(train_data), "sha256": _sha256(train_data)},
        "validation_data": {"path": str(val_data), "sha256": _sha256(val_data)},
        "train_references": {
            "path": str(train_references), "sha256": _sha256(train_references),
        },
        "validation_references": {
            "path": str(val_references), "sha256": _sha256(val_references),
        },
        "phases": RECIPE,
    }
    fidelity_mismatches = []
    if HISTORICAL_ENCODER_SHA256 is None:
        fidelity_mismatches.append(
            "historical best Base24 parent encoder SHA-256 was not recorded; "
            "exact encoder identity is unverified"
        )
    elif settings["encoder_sha256"] != HISTORICAL_ENCODER_SHA256:
        fidelity_mismatches.append("pretrained encoder SHA-256 differs from historical best")
    if len(base_gpus) != 2 or base_batch_size != 16:
        fidelity_mismatches.append("Base24 hardware/batch differs from historical 2 GPUs × 16")
    if len(continuation_gpus) != 8 or continuation_batch_size != 4:
        fidelity_mismatches.append(
            "continuation hardware/batch differs from historical 8 GPUs × 4"
        )
    settings["historical_alignment"] = {
        "exact": not fidelity_mismatches,
        "mismatches": fidelity_mismatches,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "base36_reproduction_manifest.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if {key: previous.get(key) for key in settings} != settings:
            changed_keys = {
                key for key, value in settings.items()
                if previous.get(key) != value
            }
            incomplete_checkpoints = True
            for phase in RECIPE:
                latest = output / phase["name"] / "latest.pt"
                if latest.is_file():
                    payload = _checkpoint_state(latest)
                    if (int(payload.get("epoch", 0)) == int(phase["target_epoch"])
                            and int(payload.get("batch_in_epoch", 0)) == 0):
                        incomplete_checkpoints = False
                        break
            safe_reference_upgrade = (
                changed_keys <= {"code_commit", "validation_references"}
                and previous.get("validation_references") is None
                and not previous.get("completed_stages")
                and incomplete_checkpoints
            )
            if not safe_reference_upgrade:
                raise ValueError("该输出目录已有不同训练配方或输入；请指定新的 --output-dir")
            settings["status"] = previous.get("status", "running")
            settings["completed_stages"] = {}
            _write_manifest(manifest_path, settings)
        else:
            settings["status"] = previous.get("status", "running")
            settings["completed_stages"] = previous.get("completed_stages", {})
    elif any(output.iterdir()):
        raise ValueError(f"输出目录已有文件但没有匹配的训练清单，拒绝覆盖: {output}")
    else:
        settings["status"] = "running"
        settings["completed_stages"] = {}
        _write_manifest(manifest_path, settings)

    for phase in RECIPE:
        phase_gpus = base_gpus if phase["name"] == "base24" else continuation_gpus
        per_gpu_batch = (
            base_batch_size if phase["name"] == "base24" else continuation_batch_size
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, phase_gpus))
        env.setdefault("OMP_NUM_THREADS", "1")
        stage_dir = output / phase["name"]
        target_epoch = int(phase["target_epoch"])
        latest = stage_dir / "latest.pt"
        resume_checkpoint = latest
        if latest.is_file():
            payload = _checkpoint_state(latest)
            epoch = int(payload.get("epoch", 0))
            cursor = int(payload.get("batch_in_epoch", 0))
            if epoch > target_epoch:
                raise ValueError(f"阶段检查点已超过目标 epoch {target_epoch}: {latest}")
            if epoch == target_epoch and cursor == 0:
                if phase["name"] == "attention_to30":
                    epoch30 = stage_dir / "checkpoint_epoch30.pt"
                    if (not epoch30.is_file()
                            or int(_checkpoint_state(epoch30).get("epoch", 0)) != 30):
                        raise RuntimeError("attention 阶段缺少历史分支所需的 epoch30 checkpoint")
                artifacts = _stage_artifacts(stage_dir, phase["name"])
                recorded = settings["completed_stages"].get(phase["name"])
                if recorded is not None and recorded != artifacts:
                    raise ValueError(f"已完成阶段 checkpoint 哈希与清单不一致: {phase['name']}")
                settings["completed_stages"][phase["name"]] = artifacts
                _write_manifest(manifest_path, settings)
                continue
            if not phase["validation"] and not phase["source"]:
                raise ValueError(f"不能恢复缺少来源权重的阶段: {phase['name']}")
            boundary = stage_dir / "last_epoch.pt"
            if boundary.is_file():
                boundary_payload = _checkpoint_state(boundary)
                boundary_epoch = int(boundary_payload.get("epoch", -1))
                boundary_rng = boundary_payload.get("rng_state_by_rank")
                if (
                    0 <= boundary_epoch < target_epoch
                    and boundary_epoch <= epoch
                    and int(boundary_payload.get("batch_in_epoch", -1)) == 0
                    and boundary_payload.get("rng_checkpoint_scope") == "after_epoch_validation"
                    and isinstance(boundary_rng, list)
                    and len(boundary_rng) == len(phase_gpus)
                    and all(isinstance(state, dict) for state in boundary_rng)
                ):
                    resume_checkpoint = boundary
            resume = True
        else:
            if stage_dir.exists() and any(stage_dir.iterdir()):
                raise ValueError(f"阶段目录有文件但没有 latest.pt，拒绝从头覆盖: {stage_dir}")
            resume = False

        command = module_command("src.train", phase_gpus) + [
            "--config", str(config),
            "--train-data", str(train_data),
            "--train-references", str(train_references),
            "--val-data", str(val_data),
            "--val-references", str(val_references),
            "--global-spectrum-encoder-checkpoint", str(encoder),
            "--seed", "42",
            "--epochs", str(target_epoch),
            "--batch-size", str(per_gpu_batch),
            "--loader-workers", str(args.loader_workers),
            "--ablation", "global_only",
            "--run-dir", str(stage_dir),
        ]
        if resume:
            command += ["--resume", str(resume_checkpoint)]
        elif phase["source"]:
            source_name, checkpoint_name = phase["source"]
            source = output / source_name / checkpoint_name
            if not source.is_file():
                raise FileNotFoundError(f"缺少阶段来源 checkpoint: {source}")
            source_state = _checkpoint_state(source)
            if (int(source_state.get("epoch", -1)) != int(phase["source_epoch"])
                    or int(source_state.get("batch_in_epoch", 0))):
                raise ValueError(f"阶段来源不是完整 epoch{phase['source_epoch']} checkpoint: {source}")
            source_artifacts = settings["completed_stages"].get(source_name)
            source_hash_key = "epoch30_sha256" if checkpoint_name == "checkpoint_epoch30.pt" else "latest_sha256"
            if (source_artifacts is None
                    or source_artifacts.get(source_hash_key) != _sha256(source)):
                raise ValueError(f"阶段来源 checkpoint 与完成清单哈希不一致: {source}")
            command += ["--initialize-from-checkpoint", str(source)]
        command.append(
            "--no-skip-validation" if phase["validation"] else "--skip-validation"
        )
        overrides = [
            "model.ablation=global_only",
            "model.fragment_backbone_adapter_enabled=false",
            "model.correction_trust_gate_enabled=false",
            "model.correction_trust_gate_peak_count_feature_enabled=false",
            "model.correction_low_noise_window_enabled=false",
            "model.encoder_lora_rank=0",
            "model.denoiser_lora_rank=0",
            f"model.freeze_spectrum_encoder={str(phase['freeze_encoder']).lower()}",
            f"model.spectrum_peak_cross_attention={str(phase['peak_attention']).lower()}",
            "model.base_valence_projection=true",
            "model.base_valence_projection_weight=0.1",
            "model.base_valence_projection_iterations=3",
            "model.physics_valence_loss_weight=0.2",
            "model.physics_hydrogen_loss_weight=0.2",
            "model.physics_aromatic_loss_weight=0.2",
            "model.physics_loss_max_t_norm=0.4",
            "dataset.kekulize_aromatic_bonds=false",
            f"train.lr={phase['denoiser_lr']}",
            f"train.encoder_lr={'null' if phase['encoder_lr'] is None else phase['encoder_lr']}",
            "train.warmup_steps=1000",
            "train.weight_decay=0.0001",
            "train.grad_clip=1.0",
            "train.amp=true",
            "train.amp_dtype=bfloat16",
            f"train.save_interval={phase['save_interval']}",
            *args.set,
        ]
        command += ["--set", *overrides]
        run(command, env)

        if not latest.is_file():
            raise RuntimeError(f"阶段没有生成 latest.pt: {phase['name']}")
        payload = _checkpoint_state(latest)
        if int(payload.get("epoch", 0)) != target_epoch or int(payload.get("batch_in_epoch", 0)):
            raise RuntimeError(f"阶段未完成到目标 epoch {target_epoch}: {latest}")
        if phase["name"] == "attention_to30":
            epoch30 = stage_dir / "checkpoint_epoch30.pt"
            if not epoch30.is_file() or int(_checkpoint_state(epoch30).get("epoch", 0)) != 30:
                raise RuntimeError("attention 阶段缺少历史分支所需的 epoch30 checkpoint")
        settings["completed_stages"][phase["name"]] = _stage_artifacts(
            stage_dir, phase["name"]
        )
        _write_manifest(manifest_path, settings)

    settings["status"] = "complete"
    _write_manifest(manifest_path, settings)
    print(f"Base36 训练链完成，产物位于用户指定目录: {output}", flush=True)


if __name__ == "__main__":
    main()
