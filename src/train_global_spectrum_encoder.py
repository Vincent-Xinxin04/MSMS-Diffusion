"""直接训练全局谱图表征编码器，不使用注释、SDF 或母体结构标签。

运行：python -m src.train_global_spectrum_encoder --config configs/train_global_spectrum_encoder.yaml
输出：编码器权重、验证指标及训练状态；编码器同时返回逐峰 h_k 与全谱 g_S。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm
import yaml

from src.datasets.spectra_dataset import (
    RawSpectrumSplit, collate_spectrum_pairs, formula_group_order,
    iter_spectrum_batches, pair_spectra, prepare_spectrum,
)
from src.datasets.condition_vocab import ADDUCT2ID, UNK_ADDUCT_ID
from src.models.global_spectrum_encoder import GlobalSpectrumEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练全局谱图表征与逐峰表征编码器")
    parser.add_argument("--config", default="configs/train_global_spectrum_encoder.yaml")
    parser.add_argument("--max-train-groups", type=int)
    parser.add_argument("--max-val-groups", type=int)
    parser.add_argument("--max-steps-per-epoch", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--checkpoint-every-steps", type=int)
    parser.add_argument("--device")
    parser.add_argument(
        "--data-parallel", action="store_true",
        help="将一个小批量分到所有可见 CUDA 设备；配合 CUDA_VISIBLE_DEVICES 选择物理显卡",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", help="从 latest.pt 或指定检查点继续")
    return parser.parse_args()


def atomic_torch_save(payload: dict, path: Path) -> None:
    """Write checkpoints through a temporary file so interruption cannot truncate them."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name != "nt":
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass


def prune_step_checkpoints(directory: Path, keep: int = 3) -> None:
    checkpoints = sorted(directory.glob("checkpoint_step_*.pt"))
    for old in checkpoints[:-keep]:
        old.unlink(missing_ok=True)


def tensor_batch(raw: dict, device: torch.device) -> dict:
    names = ("peaks", "peak_mask", "peak_index", "formula", "precursor", "energy", "instrument", "ion_mode")
    batch = {name: torch.as_tensor(raw[name], device=device) for name in names}
    batch["peak_mask"] = batch["peak_mask"].bool()
    batch["metadata"] = raw["metadata"]
    batch["formula_strings"] = raw["formula_strings"]
    batch["inchikeys"] = raw["inchikeys"]
    batch["duplicated"] = raw["duplicated"]
    metadata = raw["metadata"]
    batch["metadata_targets"] = {
        "instrument": torch.as_tensor([int(item["instrument"]) for item in metadata], device=device),
        "instrument_mask": torch.as_tensor(
            [bool(item.get("instrument_type")) for item in metadata], device=device
        ),
        "ion_mode": torch.as_tensor([int(item["ion_mode"]) for item in metadata], device=device),
        "ion_mode_mask": torch.as_tensor(
            [int(item["ion_mode"]) in (1, 2) for item in metadata],
            device=device,
        ),
        "adduct": torch.as_tensor([
            ADDUCT2ID.get(str(item.get("precursor_type", "")).strip(), UNK_ADDUCT_ID)
            for item in metadata
        ], device=device),
        "adduct_mask": torch.as_tensor(
            [bool(item.get("precursor_type")) for item in metadata], device=device
        ),
        "energy": torch.as_tensor(np.stack([item["energy"] for item in metadata]), device=device),
        "precursor": torch.as_tensor(np.stack([item["precursor"] for item in metadata]), device=device),
    }
    energy_valid = batch["metadata_targets"]["energy"][:, 3:6] > 0
    # 前三维是有值时才回归的能量；后三维是始终可监督的存在标志。
    batch["metadata_targets"]["energy_mask"] = torch.cat([
        energy_valid, torch.ones_like(energy_valid),
    ], dim=-1)
    precursor = batch["metadata_targets"]["precursor"]
    parsed_adduct = precursor[:, 4:5].bool()
    batch["metadata_targets"]["precursor_mask"] = torch.cat([
        precursor[:, 1:2].bool(), torch.ones_like(precursor[:, 1:2], dtype=torch.bool),
        parsed_adduct.expand(-1, 2), torch.ones_like(parsed_adduct, dtype=torch.bool),
    ], dim=-1)
    return batch


def forward_encoder(model: nn.Module, batch: dict, *, masked: torch.Tensor | None = None,
                    return_mask: bool = False, return_metadata_aux: bool = False) -> tuple:
    inputs = (
        batch["peaks"], batch["peak_mask"], batch["formula"],
    )
    kwargs = {
        "masked_peaks": masked,
        "return_aux": True,
        "return_mask": return_mask,
        "return_metadata_aux": return_metadata_aux,
    }
    if isinstance(model, nn.DataParallel) and len(batch["peaks"]) <= len(model.device_ids):
        # DataParallel may create an empty final replica when a partial batch
        # has no more samples than visible GPUs. Run that small batch on the
        # primary GPU instead of calling replicas with no positional inputs.
        return model.module(*inputs, **kwargs)
    return model(*inputs, **kwargs)


class _ParallelAutocastEncoder(nn.Module):
    """在数据并行的各 GPU 工作线程内启用相同的混合精度上下文。"""

    def __init__(self, encoder: GlobalSpectrumEncoder, enabled: bool, dtype: torch.dtype):
        super().__init__()
        self.encoder = encoder
        self.enabled = enabled
        self.dtype = dtype

    def forward(self, *args, **kwargs):
        with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.enabled):
            return self.encoder(*args, **kwargs)


def metadata_auxiliary_loss(predictions: dict, targets: dict) -> torch.Tensor:
    """Train-only supervision from experimental fields; none are model inputs."""
    losses = []
    for name, mask_name in (("instrument_logits", "instrument_mask"),
                            ("ion_mode_logits", "ion_mode_mask"),
                            ("adduct_logits", "adduct_mask")):
        mask = targets[mask_name].bool()
        if mask.any():
            label = targets[name.removesuffix("_logits")][mask]
            losses.append(F.cross_entropy(predictions[name][mask].float(), label.long()))
    for name, mask_name in (("energy", "energy_mask"), ("precursor", "precursor_mask")):
        mask = targets[mask_name].bool()
        if predictions[name].shape != targets[name].shape or mask.shape != targets[name].shape:
            raise ValueError(
                f"{name} 的预测、目标与有效性掩码形状必须相同: "
                f"{tuple(predictions[name].shape)}, {tuple(targets[name].shape)}, {tuple(mask.shape)}"
            )
        if mask.any():
            error = F.smooth_l1_loss(
                predictions[name].float(), targets[name].float(), reduction="none"
            )
            losses.append((error * mask).sum() / mask.sum().clamp_min(1))
    return torch.stack(losses).mean() if losses else next(iter(predictions.values())).sum() * 0.0


def augment(batch: dict, dropout: float, jitter: float) -> tuple[dict, torch.Tensor]:
    """保留原始索引；每个增强视图最多掩码一个仍有效的峰。"""
    augmented = dict(batch)
    augmented["peaks"] = batch["peaks"].clone()
    augmented["peak_mask"] = batch["peak_mask"].clone()
    valid = augmented["peak_mask"]
    intensity = augmented["peaks"][..., 1]
    if jitter:
        intensity *= (1 + (2 * torch.rand_like(intensity) - 1) * jitter)
        intensity.clamp_(min=0, max=1)
    if dropout:
        dropped = (torch.rand_like(intensity) < dropout) & valid
        valid &= ~dropped
    masked = torch.zeros_like(valid)
    for row in range(valid.shape[0]):
        indices = torch.where(valid[row])[0]
        if len(indices) < 2:
            valid[row] = batch["peak_mask"][row]
            indices = torch.where(valid[row])[0]
        if len(indices) >= 3:
            chosen = indices[torch.randint(len(indices), (1,), device=indices.device)]
            masked[row, chosen] = True
    return augmented, masked


def global_pair_loss(z: torch.Tensor, temperature: float,
                     inchikeys: list[str]) -> torch.Tensor:
    """每两个相邻谱图属于同一分子；其他分子是批内负例。"""
    if z.shape[0] < 4:
        return z.sum() * 0
    scores = z @ z.T / temperature
    scores = scores.masked_fill(
        torch.eye(len(z), dtype=torch.bool, device=z.device),
        torch.finfo(scores.dtype).min,
    )
    # 完整 InChIKey 不同而二维连接相同的立体异构体不是拓扑负例。
    connectivity = [key.split("-")[0] for key in inchikeys]
    duplicate_topology = torch.zeros_like(scores, dtype=torch.bool)
    for left, key_left in enumerate(connectivity):
        for right in range(left + 1, len(connectivity)):
            if key_left == connectivity[right]:
                duplicate_topology[2 * left:2 * left + 2, 2 * right:2 * right + 2] = True
                duplicate_topology[2 * right:2 * right + 2, 2 * left:2 * left + 2] = True
    target = torch.arange(len(z), device=z.device) ^ 1
    # The paired views are positives even though they share connectivity. Mask
    # only same-topology entries that are not the designated positive pair.
    duplicate_topology[torch.arange(len(z), device=z.device), target] = False
    scores = scores.masked_fill(duplicate_topology, torch.finfo(scores.dtype).min)
    return F.cross_entropy(scores.float(), target)


def augmented_peak_loss(z_original: torch.Tensor, z_augmented: torch.Tensor,
                        valid: torch.Tensor, temperature: float) -> torch.Tensor:
    losses = []
    for row in range(len(z_original)):
        indices = torch.where(valid[row])[0]
        if len(indices) < 2:
            continue
        scores = z_original[row, indices] @ z_augmented[row, indices].T / temperature
        target = torch.arange(len(indices), device=scores.device)
        losses.append((F.cross_entropy(scores.float(), target) +
                       F.cross_entropy(scores.T.float(), target)) / 2)
    return torch.stack(losses).mean() if losses else z_original.sum() * 0


def matching_peak_indices(first: dict, second: dict) -> list[tuple[int, int]]:
    """仅匹配同前体状态下互为最近邻、质量误差在仪器容差内的峰。"""
    if first["precursor_type"] != second["precursor_type"]:
        return []
    if first["ion_mode"] != second["ion_mode"] or first["instrument_type"] != second["instrument_type"]:
        return []
    a = first["peaks"][first["peak_mask"], 0]
    b = second["peaks"][second["peak_mask"], 0]
    if len(a) == 0 or len(b) == 0:
        return []
    difference = np.abs(a[:, None] - b[None, :])
    nearest_b = difference.argmin(axis=1)
    nearest_a = difference.argmin(axis=0)
    if first["instrument"] == 1:  # HCD
        floor_da, ppm = 0.002, 10
    elif first["instrument"] == 2:  # Q-TOF 中部分谱图只保存两位小数
        floor_da, ppm = 0.03, 50
    else:
        floor_da, ppm = 0.005, 20
    return [
        (i, int(j)) for i, j in enumerate(nearest_b)
        if nearest_a[j] == i and difference[i, j] <= max(floor_da, ppm * max(a[i], b[j]) * 1e-6)
    ]


def cross_energy_peak_loss(z: torch.Tensor, mask: torch.Tensor, metadata: list[dict],
                           duplicated: np.ndarray, temperature: float) -> tuple[torch.Tensor, int]:
    losses = []
    matched = 0
    for group in range(len(duplicated)):
        if duplicated[group]:
            continue
        first, second = 2 * group, 2 * group + 1
        if metadata[first]["energy_text"] == metadata[second]["energy_text"]:
            continue
        matches = matching_peak_indices(metadata[first], metadata[second])
        if not matches:
            continue
        a_count = int(mask[first].sum())
        b_count = int(mask[second].sum())
        scores = z[first, :a_count] @ z[second, :b_count].T / temperature
        left = torch.as_tensor([i for i, _ in matches], device=scores.device)
        right = torch.as_tensor([j for _, j in matches], device=scores.device)
        losses.append((F.cross_entropy(scores[left].float(), right) +
                       F.cross_entropy(scores.T[right].float(), left)) / 2)
        matched += len(matches)
    return (torch.stack(losses).mean() if losses else z.sum() * 0), matched


def masked_peak_loss(aux: dict, peaks: torch.Tensor, masked: torch.Tensor,
                     mass_bins: int) -> torch.Tensor:
    if not masked.any():
        return aux["mask_mass_logits"].sum() * 0
    target_mass = peaks[..., 0].floor().long().clamp(0, mass_bins - 1)
    mass_loss = F.cross_entropy(aux["mask_mass_logits"][masked].float(), target_mass[masked])
    target_intensity = torch.log1p(10 * peaks[..., 1].clamp(0, 1)) / math.log(11)
    intensity_loss = F.smooth_l1_loss(
        aux["mask_intensity"][masked].float(), target_intensity[masked].float()
    )
    return mass_loss + 0.1 * intensity_loss


def choose_validation_pair(molecule: dict, max_peaks: int) -> tuple[dict, dict] | None:
    formula = molecule["formula"]
    prepared = [prepare_spectrum(row, formula, max_peaks) for row in molecule.get("spectra", [])]
    spectra = [row for row in prepared if row is not None]
    if len(spectra) < 2:
        return None
    rng = random.Random(0)
    pairs = pair_spectra(spectra, rng)
    for i, j in pairs:
        if i != j and spectra[i]["precursor_type"] == spectra[j]["precursor_type"] and \
                spectra[i]["energy_text"] != spectra[j]["energy_text"]:
            return spectra[i], spectra[j]
    for i, j in pairs:
        if i != j:
            return spectra[i], spectra[j]
    return None


@torch.no_grad()
def evaluate(model: nn.Module, split: RawSpectrumSplit, cfg: dict,
             device: torch.device, max_groups: int | None,
             excluded_connectivity: set[str]) -> dict[str, float]:
    model.eval()
    encoder = model.module.encoder if isinstance(model, nn.DataParallel) else model
    order = formula_group_order(split.refs, int(cfg["train"]["seed"]) + 17, max_groups)
    selected = []
    excluded_count = 0
    for index in order:
        if split.refs[index].inchikey.split("-")[0] in excluded_connectivity:
            excluded_count += 1
            continue
        molecule = split[index]
        pair = choose_validation_pair(molecule, int(cfg["data"]["max_peaks"]))
        if pair is not None:
            selected.append((split.refs[index].inchikey, pair[0], pair[1], False))
    if len(selected) < 2:
        raise ValueError("验证集至少需要两个含多张 MS2 的分子组")
    query, gallery, formulas, connectivity = [], [], [], []
    peak_correct = peak_total = mask_correct = mask_total = 0
    batch_groups = max(1, int(cfg["train"]["molecules_per_batch"]))
    validation_batches = range(0, len(selected), batch_groups)
    for start in tqdm(
        validation_batches,
        total=math.ceil(len(selected) / batch_groups),
        desc="Encoder validation",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    ):
        raw = collate_spectrum_pairs(selected[start:start + batch_groups])
        batch = tensor_batch(raw, device)
        _, _, aux = forward_encoder(model, batch)
        z = aux["z_global"].float().cpu()
        query.append(z[0::2])
        gallery.append(z[1::2])
        formulas.extend(raw["formula_strings"])
        connectivity.extend(key.split("-")[0] for key in raw["inchikeys"])
        for group in range(len(raw["inchikeys"])):
            a, b = 2 * group, 2 * group + 1
            matches = matching_peak_indices(raw["metadata"][a], raw["metadata"][b])
            if matches:
                ac = int(batch["peak_mask"][a].sum())
                bc = int(batch["peak_mask"][b].sum())
                scores = aux["z_peak"][a, :ac].float() @ aux["z_peak"][b, :bc].float().T
                for i, j in matches:
                    peak_correct += int(scores[i].argmax().item() == j)
                peak_total += len(matches)
        # 固定位置遮峰验证，记录粗质量区间恢复率。
        masked = torch.zeros_like(batch["peak_mask"])
        for row in range(len(masked)):
            indices = torch.where(batch["peak_mask"][row])[0]
            if len(indices) >= 3:
                masked[row, indices[len(indices) // 2]] = True
        if masked.any():
            _, _, masked_aux = forward_encoder(model, batch, masked=masked, return_mask=True)
            target = batch["peaks"][..., 0].floor().long().clamp(0, encoder.mass_bins - 1)
            mask_correct += int((masked_aux["mask_mass_logits"][masked].argmax(-1) == target[masked]).sum())
            mask_total += int(masked.sum())
    q = torch.cat(query)
    g = torch.cat(gallery)
    scores = q @ g.T
    top5 = scores.topk(min(5, len(q)), dim=1).indices
    connectivity_match = torch.as_tensor(
        [[left == connectivity[j] for j in row] for left, row in zip(connectivity, top5.tolist())],
        dtype=torch.bool,
    )
    all_r1 = float(connectivity_match[:, 0].float().mean())
    all_r5 = float(connectivity_match.any(dim=1).float().mean())
    formula_counts = {formula: formulas.count(formula) for formula in set(formulas)}
    hard_rows = torch.as_tensor([i for i, f in enumerate(formulas) if formula_counts[f] > 1])
    hard_r1 = hard_r5 = 0.0
    if len(hard_rows):
        same_formula = torch.as_tensor(
            [[f1 == f2 for f2 in formulas] for f1 in formulas], dtype=torch.bool
        )
        hard_scores = scores.masked_fill(~same_formula, float("-inf"))
        hard_top5 = hard_scores.topk(min(5, len(q)), dim=1).indices
        hard_match = torch.as_tensor(
            [[connectivity[row] == connectivity[j] for j in hard_top5[row].tolist()]
             for row in hard_rows.tolist()], dtype=torch.bool,
        )
        hard_r1 = float(hard_match[:, 0].float().mean())
        hard_r5 = float(hard_match.any(dim=1).float().mean())
    return {
        "groups": len(selected), "hard_groups": len(hard_rows),
        "excluded_train_connectivity_groups": excluded_count,
        "retrieval_r1": all_r1, "retrieval_r5": all_r5,
        "same_formula_r1": hard_r1, "same_formula_r5": hard_r5,
        "peak_cross_energy_r1": peak_correct / peak_total if peak_total else 0.0,
        "peak_pairs": peak_total,
        "masked_mass_bin_acc": mask_correct / mask_total if mask_total else 0.0,
    }


def learning_rate(step: int, total: int, peak: float, minimum: float, warmup_fraction: float) -> float:
    warmup = max(1, int(total * warmup_fraction))
    if step <= warmup:
        return peak * step / warmup
    fraction = min(1.0, (step - warmup) / max(1, total - warmup))
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * fraction))


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8-sig") as handle:
        cfg = yaml.safe_load(handle)
    for name in ("max_train_groups", "max_val_groups"):
        value = getattr(args, name)
        if value is not None:
            cfg["data"][name] = value
    if args.max_steps_per_epoch is not None:
        cfg["train"]["max_steps_per_epoch"] = args.max_steps_per_epoch
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    checkpoint_every_steps = int(
        args.checkpoint_every_steps
        if args.checkpoint_every_steps is not None
        else cfg["train"].get("checkpoint_every_steps", 200)
    )
    if checkpoint_every_steps < 1:
        raise ValueError("checkpoint_every_steps 必须大于 0")
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.output_dir is not None:
        cfg["output"]["directory"] = args.output_dir
    seed = int(cfg["train"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(cfg["train"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前环境没有可用 GPU；可用 --device cpu 检查流程")
    if args.data_parallel:
        if device.type != "cuda" or torch.cuda.device_count() < 2:
            raise ValueError("--data-parallel 至少需要两张可见 CUDA 显卡")
        device = torch.device("cuda:0")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    output = Path(cfg["output"]["directory"])
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((output / name).exists() for name in ("latest.pt", "best.pt", "metrics.jsonl")):
        raise FileExistsError(
            f"输出目录已有训练结果: {output}；请用 --resume latest 继续，或用 --output-dir 指定新目录"
        )
    model = GlobalSpectrumEncoder(**cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler_enabled = amp and amp_dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
        except TypeError:
            scaler = torch.amp.GradScaler(enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    start_epoch = update_step = resume_batch_in_epoch = 0
    best_score = -float("inf")
    if args.resume:
        path = output / "latest.pt" if args.resume == "latest" else Path(args.resume)
        checkpoint = torch.load(path, map_location="cpu")
        model.load_state_dict(checkpoint["encoder_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if "batch_in_epoch" in checkpoint:
            start_epoch = int(checkpoint["epoch"])
            resume_batch_in_epoch = int(checkpoint.get("batch_in_epoch", 0))
        else:
            # Backward compatibility with epoch-only checkpoints.
            start_epoch = int(checkpoint["epoch"]) + 1
        update_step = int(checkpoint["update_step"])
        best_score = float(checkpoint["best_score"])
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_states") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    forward_model: nn.Module = (
        nn.DataParallel(_ParallelAutocastEncoder(model, amp, amp_dtype))
        if args.data_parallel else model
    )
    if args.data_parallel:
        print(f"使用 {torch.cuda.device_count()} 张可见 GPU 进行数据并行训练与验证", flush=True)
    with RawSpectrumSplit(cfg["data"]["train_file"]) as train_split, \
            RawSpectrumSplit(cfg["data"]["validation_file"]) as val_split:
        print(f"Train: {len(train_split)} groups / {train_split.n_ms2} MS2; "
              f"Validation: {len(val_split)} groups / {val_split.n_ms2} MS2", flush=True)
        max_groups = cfg["data"].get("max_train_groups")
        fraction = min(1.0, int(max_groups) / len(train_split)) if max_groups else 1.0
        estimated_spectra = max(1, int(train_split.n_ms2 * fraction))
        groups_per_batch = int(cfg["train"]["molecules_per_batch"])
        accumulation = int(cfg["train"]["grad_accumulation"])
        batches_per_epoch = max(1, math.ceil(estimated_spectra / (2 * groups_per_batch)))
        if cfg["train"].get("max_steps_per_epoch"):
            batches_per_epoch = min(batches_per_epoch, int(cfg["train"]["max_steps_per_epoch"]))
        total_updates = max(1, math.ceil(batches_per_epoch / accumulation) * int(cfg["train"]["epochs"]))
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
            forward_model.train()
            running = {
                name: torch.zeros((), device=device, dtype=torch.float32)
                for name in ("global", "peak_aug", "peak_cross", "mask", "metadata")
            }
            log_every = max(1, int(cfg["train"]["log_every"]))
            batches = spectra_seen = matched_seen = 0
            epoch_start_batch = resume_batch_in_epoch if epoch == start_epoch else 0
            last_saved_update_step = update_step
            generator = iter_spectrum_batches(
                train_split, epoch=epoch, seed=seed, molecules_per_batch=groups_per_batch,
                max_peaks=int(cfg["data"]["max_peaks"]), max_groups=max_groups,
            )
            progress_bar = tqdm(
                total=batches_per_epoch,
                initial=epoch_start_batch,
                desc=f"Encoder train {epoch + 1}/{int(cfg['train']['epochs'])}",
                unit="batch",
                dynamic_ncols=True,
                leave=False,
            )
            for batch_no, pairs in enumerate(generator):
                if cfg["train"].get("max_steps_per_epoch") and batch_no >= int(cfg["train"]["max_steps_per_epoch"]):
                    break
                if batch_no < epoch_start_batch:
                    continue
                raw = collate_spectrum_pairs(pairs)
                batch = tensor_batch(raw, device)
                # 单谱图分子需要独立第二视图，否则对比正例完全相同。
                for group, duplicate in enumerate(raw["duplicated"]):
                    if duplicate:
                        row = 2 * group + 1
                        perturb = 1 + 0.1 * (2 * torch.rand_like(batch["peaks"][row, :, 1]) - 1)
                        batch["peaks"][row, :, 1] *= perturb
                        batch["peaks"][row, :, 1].clamp_(0, 1)
                augmented, masked = augment(
                    batch, float(cfg["train"]["peak_dropout"]),
                    float(cfg["train"]["intensity_jitter"]),
                )
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                    _, _, original_aux = forward_encoder(
                        forward_model, batch, return_metadata_aux=True
                    )
                    _, _, augmented_aux = forward_encoder(
                        forward_model, augmented, masked=masked, return_mask=True
                    )
                    global_loss = global_pair_loss(
                        original_aux["z_global"], float(cfg["train"]["temperature_global"]),
                        raw["inchikeys"],
                    )
                    valid_aug = augmented["peak_mask"] & ~masked
                    peak_aug_loss = augmented_peak_loss(
                        original_aux["z_peak"], augmented_aux["z_peak"], valid_aug,
                        float(cfg["train"]["temperature_peak"]),
                    )
                    peak_cross_loss, matched = cross_energy_peak_loss(
                        original_aux["z_peak"], batch["peak_mask"], raw["metadata"],
                        raw["duplicated"], float(cfg["train"]["temperature_peak"]),
                    )
                    mask_loss = masked_peak_loss(
                        augmented_aux, batch["peaks"], masked, model.mass_bins
                    )
                    metadata_loss = metadata_auxiliary_loss(
                        original_aux["metadata"], batch["metadata_targets"]
                    )
                    progress = (epoch + batch_no / max(1, batches_per_epoch)) / int(cfg["train"]["epochs"])
                    peak_scale = min(1.0, progress / max(1e-6, float(cfg["train"]["peak_warmup_fraction"])))
                    total_loss = (
                        global_loss + peak_scale * (
                            float(cfg["train"]["loss_peak_aug"]) * peak_aug_loss +
                            float(cfg["train"]["loss_peak_cross"]) * peak_cross_loss +
                            float(cfg["train"]["loss_mask"]) * mask_loss
                        ) + float(cfg["train"].get("loss_metadata", 0.05)) * metadata_loss
                    )
                scaler.scale(total_loss / accumulation).backward()
                batches += 1
                spectra_seen += len(raw["metadata"])
                matched_seen += matched
                for name, value in (
                    ("global", global_loss), ("peak_aug", peak_aug_loss),
                    ("peak_cross", peak_cross_loss), ("mask", mask_loss),
                    ("metadata", metadata_loss),
                ):
                    running[name].add_(value.detach().float())
                if batches % accumulation == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["gradient_clip"]))
                    update_step += 1
                    lr = learning_rate(
                        update_step, total_updates, float(cfg["train"]["lr"]),
                        float(cfg["train"]["min_lr"]), float(cfg["train"]["warmup_fraction"])
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                progress_bar.update(1)
                if batches % log_every == 0:
                    average_global = (running["global"] / max(1, batches)).item()
                    average_peak = (running["peak_cross"] / max(1, batches)).item()
                    progress_bar.set_postfix(
                        spectra=spectra_seen,
                        global_loss=f"{average_global:.3f}",
                        peak=f"{average_peak:.3f}",
                        lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                        refresh=False,
                    )
                if update_step > last_saved_update_step and update_step % checkpoint_every_steps == 0:
                    state = {
                        "epoch": epoch,
                        "batch_in_epoch": batch_no + 1,
                        "update_step": update_step,
                        "config": cfg,
                        "encoder_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "best_score": best_score,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    }
                    atomic_torch_save(state, output / "latest.pt")
                    atomic_torch_save(state, output / f"checkpoint_step_{update_step:08d}.pt")
                    prune_step_checkpoints(output)
                    last_saved_update_step = update_step
                if batches % log_every == 0:
                    tqdm.write(
                        f"epoch={epoch + 1} batch={batches} spectra={spectra_seen} "
                        f"global={average_global:.4f} "
                        f"peak={average_peak:.4f} matches={matched_seen}"
                    )
            progress_bar.close()
            resume_batch_in_epoch = 0
            if batches % accumulation:
                correction = accumulation / (batches % accumulation)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["gradient_clip"]))
                update_step += 1
                lr = learning_rate(
                    update_step, total_updates, float(cfg["train"]["lr"]),
                    float(cfg["train"]["min_lr"]), float(cfg["train"]["warmup_fraction"])
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            metrics = evaluate(
                forward_model, val_split, cfg, device, cfg["data"].get("max_val_groups"),
                {ref.inchikey.split("-")[0] for ref in train_split.refs},
            )
            score = metrics["same_formula_r1"] if metrics["hard_groups"] else metrics["retrieval_r1"]
            record = {
                "epoch": epoch + 1, "update_step": update_step,
                "train_batches": batches, "train_spectra_seen": spectra_seen,
                "train_peak_matches": matched_seen,
                "train_losses": {
                    key: float((value / max(1, batches)).item())
                    for key, value in running.items()
                },
                "validation": metrics,
            }
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            state = {
                "epoch": epoch + 1, "batch_in_epoch": 0,
                "update_step": update_step, "config": cfg,
                "encoder_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_score": max(best_score, score),
                "validation": metrics,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }
            atomic_torch_save(state, output / "latest.pt")
            if score > best_score:
                best_score = score
                state["best_score"] = best_score
                atomic_torch_save(state, output / "best.pt")
            print(f"epoch={epoch + 1} validation={json.dumps(metrics, ensure_ascii=False)} "
                  f"best_validation_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
