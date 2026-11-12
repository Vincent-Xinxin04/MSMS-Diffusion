"""直接训练全局谱图表征编码器，不使用注释、SDF 或母体结构标签。

运行：python -m src.train_global_spectrum_encoder --config configs/train_global_spectrum_encoder.yaml
输出：编码器权重、验证指标及训练状态；编码器同时返回逐峰 h_k 与全谱 g_S。
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from tqdm.auto import tqdm
import yaml
from torch.distributed.nn.functional import all_gather as differentiable_all_gather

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
        help="兼容旧式单进程 DataParallel；完整训练流水线使用 torchrun DDP",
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


def _distributed_mean(
    local_sum: torch.Tensor, local_count: torch.Tensor | int, distributed: bool
) -> torch.Tensor:
    count = torch.as_tensor(local_count, dtype=torch.float32, device=local_sum.device)
    if distributed:
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        return local_sum * (dist.get_world_size() / count.clamp_min(1))
    return local_sum / count.clamp_min(1)


def metadata_auxiliary_loss(
    predictions: dict, targets: dict, distributed: bool = False
) -> torch.Tensor:
    """Train-only supervision from experimental fields; none are model inputs."""
    losses = []
    active = []
    for name, mask_name in (("instrument_logits", "instrument_mask"),
                            ("ion_mode_logits", "ion_mode_mask"),
                            ("adduct_logits", "adduct_mask")):
        mask = targets[mask_name].bool()
        label = targets[name.removesuffix("_logits")][mask]
        local_sum = F.cross_entropy(
            predictions[name][mask].float(), label.long(), reduction="sum"
        )
        count = mask.sum().to(dtype=torch.float32)
        if distributed:
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        losses.append(local_sum * (dist.get_world_size() if distributed else 1)
                      / count.clamp_min(1))
        active.append((count > 0).float())
    for name, mask_name in (("energy", "energy_mask"), ("precursor", "precursor_mask")):
        mask = targets[mask_name].bool()
        if predictions[name].shape != targets[name].shape or mask.shape != targets[name].shape:
            raise ValueError(
                f"{name} 的预测、目标与有效性掩码形状必须相同: "
                f"{tuple(predictions[name].shape)}, {tuple(targets[name].shape)}, {tuple(mask.shape)}"
            )
        error = F.smooth_l1_loss(
            predictions[name].float(), targets[name].float(), reduction="none"
        )
        local_sum = (error * mask).sum()
        count = mask.sum().to(dtype=torch.float32)
        if distributed:
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        losses.append(local_sum * (dist.get_world_size() if distributed else 1)
                      / count.clamp_min(1))
        active.append((count > 0).float())
    active_count = torch.stack(active).sum().clamp_min(1)
    return torch.stack(losses).sum() / active_count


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
    # Work on the whole batch. Per-row CUDA where/len used to synchronize the
    # CPU hundreds of times in every encoder batch.
    fallback = valid.sum(-1) < 2
    valid = torch.where(fallback[:, None], batch["peak_mask"], valid)
    augmented["peak_mask"] = valid
    eligible = valid.sum(-1) >= 3
    chosen = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, -1).argmax(-1)
    masked = F.one_hot(chosen, num_classes=valid.shape[1]).bool() & eligible[:, None]
    return augmented, masked


def global_pair_loss(
    z: torch.Tensor,
    temperature: float,
    connectivity_ids: torch.Tensor,
    distributed: bool = False,
) -> torch.Tensor:
    """每两个相邻谱图属于同一分子；其他分子是批内负例。"""
    if distributed:
        z = torch.cat(differentiable_all_gather(z.contiguous()), dim=0)
        gathered_ids = [torch.empty_like(connectivity_ids) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_ids, connectivity_ids)
        connectivity_ids = torch.cat(gathered_ids)
    if z.shape[0] < 4:
        return z.sum() * 0
    scores = z @ z.T / temperature
    scores = scores.masked_fill(
        torch.eye(len(z), dtype=torch.bool, device=z.device),
        torch.finfo(scores.dtype).min,
    )
    # 完整 InChIKey 不同而二维连接相同的立体异构体不是拓扑负例。
    spectrum_connectivity = connectivity_ids.repeat_interleave(2)
    duplicate_topology = spectrum_connectivity[:, None].eq(spectrum_connectivity[None, :])
    duplicate_topology.fill_diagonal_(False)
    target = torch.arange(len(z), device=z.device) ^ 1
    # The paired views are positives even though they share connectivity. Mask
    # only same-topology entries that are not the designated positive pair.
    duplicate_topology[torch.arange(len(z), device=z.device), target] = False
    scores = scores.masked_fill(duplicate_topology, torch.finfo(scores.dtype).min)
    return F.cross_entropy(scores.float(), target)


def augmented_peak_loss(z_original: torch.Tensor, z_augmented: torch.Tensor,
                        valid: torch.Tensor, temperature: float,
                        distributed: bool = False) -> torch.Tensor:
    batch, peaks, _ = z_original.shape
    scores = torch.bmm(z_original, z_augmented.transpose(1, 2)).float() / temperature
    target = torch.arange(peaks, device=scores.device).expand(batch, peaks).reshape(-1)
    forward = F.cross_entropy(
        scores.masked_fill(~valid[:, None, :], -1e4).reshape(-1, peaks),
        target, reduction="none",
    ).reshape(batch, peaks)
    reverse = F.cross_entropy(
        scores.transpose(1, 2).masked_fill(~valid[:, None, :], -1e4).reshape(-1, peaks),
        target, reduction="none",
    ).reshape(batch, peaks)
    active = valid & (valid.sum(-1, keepdim=True) >= 2)
    per_spectrum = ((forward + reverse) * active).sum(-1) / (2 * active.sum(-1).clamp_min(1))
    used = active.any(-1)
    return _distributed_mean((per_spectrum * used).sum(), used.sum(), distributed)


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
                           duplicated: np.ndarray, temperature: float,
                           distributed: bool = False) -> tuple[torch.Tensor, int]:
    groups, left, right, weights = [], [], [], []
    matched_groups = 0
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
        matched_groups += 1
        groups.extend([group] * len(matches))
        left.extend(i for i, _ in matches)
        right.extend(j for _, j in matches)
        weights.extend([1.0 / len(matches)] * len(matches))
        matched += len(matches)
    if not matched_groups:
        return _distributed_mean(z.sum() * 0, 0, distributed), 0
    group_idx = torch.as_tensor(groups, dtype=torch.long, device=z.device)
    left_idx = torch.as_tensor(left, dtype=torch.long, device=z.device)
    right_idx = torch.as_tensor(right, dtype=torch.long, device=z.device)
    group_weights = torch.as_tensor(weights, dtype=torch.float32, device=z.device)
    scores = torch.bmm(z[0::2], z[1::2].transpose(1, 2)).float() / temperature
    first_mask = torch.as_tensor(np.stack([row["peak_mask"] for row in metadata[0::2]]), device=z.device)
    second_mask = torch.as_tensor(np.stack([row["peak_mask"] for row in metadata[1::2]]), device=z.device)
    forward = scores[group_idx, left_idx].masked_fill(~second_mask[group_idx], -1e4)
    reverse = scores.transpose(1, 2)[group_idx, right_idx].masked_fill(
        ~first_mask[group_idx], -1e4
    )
    pair_losses = (F.cross_entropy(forward, right_idx, reduction="none") +
                   F.cross_entropy(reverse, left_idx, reduction="none")) / 2
    local_sum = (pair_losses * group_weights).sum()
    return _distributed_mean(local_sum, matched_groups, distributed), matched


def masked_peak_loss(aux: dict, peaks: torch.Tensor, masked: torch.Tensor,
                     mass_bins: int, distributed: bool = False) -> torch.Tensor:
    target_mass = peaks[..., 0].floor().long().clamp(0, mass_bins - 1)
    mass_loss = F.cross_entropy(
        aux["mask_mass_logits"][masked].float(), target_mass[masked], reduction="sum"
    )
    target_intensity = torch.log1p(10 * peaks[..., 1].clamp(0, 1)) / math.log(11)
    intensity_loss = F.smooth_l1_loss(
        aux["mask_intensity"][masked].float(), target_intensity[masked].float(),
        reduction="sum",
    )
    return _distributed_mean(mass_loss + 0.1 * intensity_loss, masked.sum(), distributed)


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


def _unwrap_encoder(model: nn.Module) -> GlobalSpectrumEncoder:
    if isinstance(model, (nn.DataParallel, DistributedDataParallel)):
        model = model.module
    if isinstance(model, _ParallelAutocastEncoder):
        model = model.encoder
    return model


@torch.no_grad()
def evaluate(model: nn.Module, split: RawSpectrumSplit, cfg: dict,
             device: torch.device, max_groups: int | None,
             excluded_connectivity: set[str],
             batch_groups: int | None = None) -> dict[str, float]:
    model.eval()
    encoder = _unwrap_encoder(model)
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
    batch_groups = max(1, int(
        cfg["train"]["molecules_per_batch"] if batch_groups is None else batch_groups
    ))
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


def connectivity_group_ids(inchikeys: list[str]) -> torch.Tensor:
    """Assign stable IDs to same-connectivity molecules within a global batch."""
    ids: dict[str, int] = {}
    values = []
    for inchikey in inchikeys:
        connectivity = inchikey.split("-")[0]
        values.append(ids.setdefault(connectivity, len(ids)))
    return torch.as_tensor(values, dtype=torch.long)


def _global_batch_slice(pairs: list, rank: int, world_size: int) -> tuple[list, list[int]]:
    """Give every DDP rank the same number of molecule pairs from one shared batch."""
    usable_count = len(pairs) - len(pairs) % world_size
    if usable_count == 0:
        return [], []
    pairs = pairs[:usable_count]
    per_rank = usable_count // world_size
    start = rank * per_rank
    local_pairs = pairs[start:start + per_rank]
    global_ids = connectivity_group_ids([pair[0] for pair in pairs]).tolist()
    return local_pairs, global_ids[start:start + per_rank]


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
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    device = torch.device(cfg["train"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前环境没有可用 GPU；可用 --device cpu 检查流程")
    if distributed:
        if args.data_parallel:
            raise ValueError("DDP 与 --data-parallel 不能同时使用")
        if device.type == "cuda":
            visible_gpus = torch.cuda.device_count()
            if local_rank >= visible_gpus:
                raise RuntimeError(
                    f"LOCAL_RANK={local_rank} 超出当前可见 GPU 数 {visible_gpus}"
                )
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            backend = "nccl"
        else:
            backend = "gloo"
        dist.init_process_group(backend=backend)
    if args.data_parallel:
        if device.type != "cuda" or torch.cuda.device_count() < 2:
            raise ValueError("--data-parallel 至少需要两张可见 CUDA 显卡")
        device = torch.device("cuda:0")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + rank)
        torch.set_float32_matmul_precision("high")
    is_main = rank == 0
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
    best_epoch = stale_epochs = 0
    if args.resume:
        path = output / "latest.pt" if args.resume == "latest" else Path(args.resume)
        checkpoint = torch.load(path, map_location="cpu")
        model.load_state_dict(checkpoint["encoder_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        saved_batch_size = (
            checkpoint.get("config", {}).get("train", {}).get("molecules_per_batch")
        )
        batch_size_changed = (
            saved_batch_size is not None
            and int(saved_batch_size) != int(cfg["train"]["molecules_per_batch"])
        )
        if "batch_in_epoch" in checkpoint:
            start_epoch = int(checkpoint["epoch"])
            resume_batch_in_epoch = int(checkpoint.get("batch_in_epoch", 0))
            if batch_size_changed:
                resume_batch_in_epoch = 0
        else:
            # Backward compatibility with epoch-only checkpoints.
            start_epoch = int(checkpoint["epoch"]) + 1
        update_step = int(checkpoint["update_step"])
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint.get("best_epoch", 0))
        stale_epochs = int(checkpoint.get("stale_epochs", 0))
        if checkpoint.get("early_stopped", False):
            if is_main:
                print(f"编码器已按验证指标早停；最佳轮次 {best_epoch}，best.pt 可直接复用", flush=True)
            if distributed:
                dist.destroy_process_group()
            return
        if checkpoint.get("torch_rng_state") is not None and not distributed:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_states") is not None and not distributed:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        if distributed:
            resume_seed = seed + rank + update_step * 1_000_003
            random.seed(resume_seed)
            np.random.seed(resume_seed % (2**32))
            torch.manual_seed(resume_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(resume_seed)
        if is_main and batch_size_changed:
            print(
                "编码器批大小已变化：从当前 epoch 开始重新遍历数据，并从检查点权重/优化器继续。",
                flush=True,
            )
    autocast_model = _ParallelAutocastEncoder(model, amp, amp_dtype)
    if distributed:
        forward_model: nn.Module = DistributedDataParallel(
            autocast_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )
    elif args.data_parallel:
        forward_model = nn.DataParallel(autocast_model)
    else:
        forward_model = autocast_model
    if is_main:
        if distributed:
            print(
                f"使用 DDP：{world_size} 个训练进程，每卡分子组批大小 "
                f"{int(cfg['train']['molecules_per_batch']) // world_size}",
                flush=True,
            )
        elif args.data_parallel:
            print(f"使用 {torch.cuda.device_count()} 张可见 GPU 进行数据并行训练与验证", flush=True)
    with RawSpectrumSplit(cfg["data"]["train_file"]) as train_split, \
            RawSpectrumSplit(cfg["data"]["validation_file"]) as val_split:
        if is_main:
            print(f"Train: {len(train_split)} groups / {train_split.n_ms2} MS2; "
                  f"Validation: {len(val_split)} groups / {val_split.n_ms2} MS2", flush=True)
        max_groups = cfg["data"].get("max_train_groups")
        fraction = min(1.0, int(max_groups) / len(train_split)) if max_groups else 1.0
        estimated_spectra = max(1, int(train_split.n_ms2 * fraction))
        groups_per_batch = int(cfg["train"]["molecules_per_batch"])
        accumulation = int(cfg["train"]["grad_accumulation"])
        patience = int(cfg["train"].get("early_stopping_patience", 0))
        min_epochs = int(cfg["train"].get("min_epochs", 1))
        min_delta = float(cfg["train"].get("early_stopping_min_delta", 0))
        if patience < 0 or min_epochs < 1 or min_delta < 0:
            raise ValueError("编码器早停参数必须非负，且 min_epochs 必须大于零")
        cache_prepared = bool(cfg["train"].get("cache_prepared_spectra", False))
        if is_main:
            print(f"编码器训练上限={cfg['train']['epochs']} 轮，最少={min_epochs} 轮，"
                  f"patience={patience}，预处理内存缓存={cache_prepared}", flush=True)
        batches_per_epoch = max(1, math.ceil(estimated_spectra / (2 * groups_per_batch)))
        if cfg["train"].get("max_steps_per_epoch"):
            batches_per_epoch = min(batches_per_epoch, int(cfg["train"]["max_steps_per_epoch"]))
        total_updates = max(1, math.ceil(batches_per_epoch / accumulation) * int(cfg["train"]["epochs"]))
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
            epoch_started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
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
                cache_prepared=cache_prepared,
            )
            progress_bar = tqdm(
                total=batches_per_epoch,
                initial=epoch_start_batch,
                desc=f"Encoder train {epoch + 1}/{int(cfg['train']['epochs'])}",
                unit="batch",
                dynamic_ncols=True,
                leave=False,
                disable=not is_main,
            )
            for batch_no, pairs in enumerate(generator):
                if cfg["train"].get("max_steps_per_epoch") and batch_no >= int(cfg["train"]["max_steps_per_epoch"]):
                    break
                if batch_no < epoch_start_batch:
                    continue
                if distributed:
                    pairs, local_connectivity_ids = _global_batch_slice(
                        pairs, rank, world_size
                    )
                    if not pairs:
                        continue
                else:
                    local_connectivity_ids = connectivity_group_ids(
                        [pair[0] for pair in pairs]
                    ).tolist()
                raw = collate_spectrum_pairs(pairs)
                batch = tensor_batch(raw, device)
                connectivity_ids = torch.as_tensor(
                    local_connectivity_ids, dtype=torch.long, device=device
                )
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
                sync_context = (
                    forward_model.no_sync()
                    if distributed and (batches + 1) % accumulation != 0
                    else nullcontext()
                )
                with sync_context:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                        _, _, original_aux = forward_encoder(
                            forward_model, batch, return_metadata_aux=True
                        )
                        _, _, augmented_aux = forward_encoder(
                            forward_model, augmented, masked=masked, return_mask=True
                        )
                        global_loss = global_pair_loss(
                            original_aux["z_global"], float(cfg["train"]["temperature_global"]),
                            connectivity_ids, distributed=distributed,
                        )
                        valid_aug = augmented["peak_mask"] & ~masked
                        peak_aug_loss = augmented_peak_loss(
                            original_aux["z_peak"], augmented_aux["z_peak"], valid_aug,
                            float(cfg["train"]["temperature_peak"]), distributed=distributed,
                        )
                        peak_cross_loss, matched = cross_energy_peak_loss(
                            original_aux["z_peak"], batch["peak_mask"], raw["metadata"],
                            raw["duplicated"], float(cfg["train"]["temperature_peak"]),
                            distributed=distributed,
                        )
                        mask_loss = masked_peak_loss(
                            augmented_aux, batch["peaks"], masked, model.mass_bins,
                            distributed=distributed,
                        )
                        metadata_loss = metadata_auxiliary_loss(
                            original_aux["metadata"], batch["metadata_targets"],
                            distributed=distributed,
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
                    display_losses = torch.stack([
                        running["global"] / max(1, batches),
                        running["peak_cross"] / max(1, batches),
                    ])
                    display_counts = torch.tensor(
                        [spectra_seen, matched_seen], dtype=torch.long, device=device
                    )
                    if distributed:
                        dist.all_reduce(display_losses, op=dist.ReduceOp.SUM)
                        display_losses /= world_size
                        dist.all_reduce(display_counts, op=dist.ReduceOp.SUM)
                    if is_main:
                        average_global, average_peak = display_losses.tolist()
                        total_spectra, total_matches = display_counts.tolist()
                        progress_bar.set_postfix(
                            spectra=total_spectra,
                            global_loss=f"{average_global:.3f}",
                            peak=f"{average_peak:.3f}",
                            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                            refresh=False,
                        )
                if update_step > last_saved_update_step and update_step % checkpoint_every_steps == 0:
                    if is_main:
                        state = {
                            "epoch": epoch,
                            "batch_in_epoch": batch_no + 1,
                            "update_step": update_step,
                            "config": cfg,
                            "encoder_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scaler_state_dict": scaler.state_dict(),
                            "best_score": best_score,
                            "best_epoch": best_epoch,
                            "stale_epochs": stale_epochs,
                            "torch_rng_state": torch.get_rng_state(),
                            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                        }
                        atomic_torch_save(state, output / "latest.pt")
                        atomic_torch_save(state, output / f"checkpoint_step_{update_step:08d}.pt")
                        prune_step_checkpoints(output)
                    last_saved_update_step = update_step
                    if distributed:
                        dist.barrier()
                if batches % log_every == 0:
                    if is_main:
                        tqdm.write(
                            f"epoch={epoch + 1} batch={batches} spectra={total_spectra} "
                            f"global={average_global:.4f} "
                            f"peak={average_peak:.4f} matches={total_matches}"
                        )
            progress_bar.close()
            resume_batch_in_epoch = 0
            if batches % accumulation:
                correction = accumulation / (batches % accumulation)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
                if distributed:
                    gradients = [
                        parameter.grad for parameter in model.parameters()
                        if parameter.grad is not None
                    ]
                    flat_gradients = torch.cat([gradient.reshape(-1) for gradient in gradients])
                    dist.all_reduce(flat_gradients, op=dist.ReduceOp.SUM)
                    flat_gradients.div_(world_size)
                    offset = 0
                    for gradient in gradients:
                        size = gradient.numel()
                        gradient.copy_(flat_gradients[offset:offset + size].view_as(gradient))
                        offset += size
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
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_seconds = time.perf_counter() - epoch_started
            payload = [None]
            if is_main:
                eval_model = (
                    forward_model.module
                    if isinstance(forward_model, (nn.DataParallel, DistributedDataParallel))
                    else forward_model
                )
                metrics = evaluate(
                    eval_model, val_split, cfg, device,
                    cfg["data"].get("max_val_groups"),
                    {ref.inchikey.split("-")[0] for ref in train_split.refs},
                    batch_groups=max(1, groups_per_batch // world_size),
                )
                payload[0] = metrics
            if distributed:
                dist.broadcast_object_list(payload, src=0)
            metrics = payload[0]
            score = metrics["same_formula_r1"] if metrics["hard_groups"] else metrics["retrieval_r1"]
            previous_best = best_score
            improved = score > previous_best
            meaningful_improvement = score >= previous_best + min_delta
            if improved:
                best_score = score
                best_epoch = epoch + 1
            stale_epochs = 0 if meaningful_improvement else stale_epochs + 1
            early_stopped = bool(patience and epoch + 1 >= min_epochs and stale_epochs >= patience)
            if distributed:
                epoch_losses = torch.stack([
                    running[key] / max(1, batches)
                    for key in ("global", "peak_aug", "peak_cross", "mask", "metadata")
                ])
                epoch_counts = torch.tensor(
                    [spectra_seen, matched_seen], dtype=torch.long, device=device
                )
                dist.all_reduce(epoch_losses, op=dist.ReduceOp.SUM)
                epoch_losses /= world_size
                dist.all_reduce(epoch_counts, op=dist.ReduceOp.SUM)
            else:
                epoch_losses = torch.stack([
                    running[key] / max(1, batches)
                    for key in ("global", "peak_aug", "peak_cross", "mask", "metadata")
                ])
                epoch_counts = torch.tensor([spectra_seen, matched_seen], device=device)
            if is_main:
                train_losses = {
                    key: float(value)
                    for key, value in zip(
                        ("global", "peak_aug", "peak_cross", "mask", "metadata"),
                        epoch_losses.tolist(),
                    )
                }
                total_spectra, total_matches = epoch_counts.tolist()
                record = {
                    "epoch": epoch + 1, "update_step": update_step,
                    "train_batches": batches, "train_spectra_seen": total_spectra,
                    "train_peak_matches": total_matches,
                    "train_losses": train_losses,
                    "train_seconds": epoch_seconds,
                    "train_spectra_per_second": total_spectra / max(epoch_seconds, 1e-6),
                    "peak_memory_gb": (torch.cuda.max_memory_allocated(device) / 2**30
                                       if device.type == "cuda" else 0),
                    "validation": metrics,
                    "selection_score": score,
                    "best_epoch": best_epoch,
                    "stale_epochs": stale_epochs,
                    "early_stopped": early_stopped,
                }
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                state = {
                    "epoch": epoch + 1, "batch_in_epoch": 0,
                    "update_step": update_step, "config": cfg,
                    "encoder_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "stale_epochs": stale_epochs,
                    "early_stopped": early_stopped,
                    "validation": metrics,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                }
                atomic_torch_save(state, output / "latest.pt")
                if improved:
                    atomic_torch_save(state, output / "best.pt")
                print(f"epoch={epoch + 1} validation={json.dumps(metrics, ensure_ascii=False)} "
                      f"best_validation_score={best_score:.4f} best_epoch={best_epoch} "
                      f"stale_epochs={stale_epochs} "
                      f"train_spectra/s={record['train_spectra_per_second']:.1f} "
                      f"peak_memory={record['peak_memory_gb']:.1f}GiB", flush=True)
                if early_stopped:
                    print(f"验证指标连续 {stale_epochs} 轮未达到 {min_delta:g} 的实质提升；停止训练", flush=True)
            if distributed:
                dist.barrier()
            if early_stopped:
                break
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
