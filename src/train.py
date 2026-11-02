"""单阶段谱图条件图扩散联合训练入口。

默认联合优化去噪器、片段图/映射、弱置信度与跨峰关系；统计向量及
独立偏置保留旧监督作为对照。无注释样本继续贡献扩散损失。
支持 torchrun 可见设备分片、BF16、日志、检查点保存与恢复。
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

from src.datasets.abstract_dataset import compute_edge_marginals
from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, FEGDiffDataset
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.models.fragment_alignment import alignment_loss
from src.models.diffusion_model import ABLATION_MODES, FEGDiffModel
from src.utils import training_run_name, experiment_signature, get_device, load_config, load_checkpoint, save_checkpoint, set_seed

EPS = 1e-8


def pair_mask(node_mask: torch.Tensor) -> torch.Tensor:
    """无序有效原子对掩码 (bs, n, n)（上三角）。"""
    bs, n = node_mask.shape
    valid = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    triu = torch.triu(torch.ones(n, n, device=node_mask.device), diagonal=1).bool()
    return valid * triu.unsqueeze(0)


def binary_cross_entropy(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * torch.log(pred + EPS) + (1 - target) * torch.log(1 - pred + EPS))


def random_permutation_matrix(node_mask: torch.Tensor) -> torch.Tensor:
    """Randomly permute real atoms while leaving padded slots outside the graph."""
    bs, n = node_mask.shape
    device = node_mask.device
    P = torch.zeros(bs, n, n, device=device, dtype=torch.float32)
    for b in range(bs):
        valid = torch.nonzero(node_mask[b], as_tuple=False).flatten()
        padded = torch.nonzero(~node_mask[b], as_tuple=False).flatten()
        permuted_valid = valid[torch.randperm(valid.numel(), device=device)]
        P[b, valid, permuted_valid] = 1.0
        P[b, padded, padded] = 1.0
    return P


def apply_permutation(batch: dict, P: torch.Tensor) -> dict:
    """Synchronously permute graph tensors and sparse fragment atom mappings."""
    X = torch.bmm(P, batch["X"])
    A = torch.einsum("bij,bjkd->bikd", P, batch["A"])
    A = torch.einsum("blk,bikd->bild", P, A)
    node_mask = torch.bmm(P, batch["node_mask"].float().unsqueeze(-1)).squeeze(-1).bool()

    batch = dict(batch)
    batch.update(X=X, A=A, node_mask=node_mask)
    if all(key in batch for key in ("M_co", "B_cleave", "A_frag")):
        M_co = torch.einsum("blj,bkij->bkil", P, batch["M_co"])
        M_co = torch.einsum("bpi,bkil->bkpl", P, M_co)
        B_cleave = torch.einsum("blj,bkij->bkil", P, batch["B_cleave"])
        B_cleave = torch.einsum("bpi,bkil->bkpl", P, B_cleave)
        A_frag = torch.einsum("blj,bkijd->bkild", P, batch["A_frag"])
        A_frag = torch.einsum("bpi,bkild->bkpld", P, A_frag)
        batch.update(M_co=M_co, B_cleave=B_cleave, A_frag=A_frag)
    if "candidate_mappings" in batch:
        # P[new, old] = 1, so invert its row-wise old-index lookup.
        remapped = []
        for b, sample_peaks in enumerate(batch["candidate_mappings"]):
            new_to_old = P[b].argmax(dim=1).tolist()
            old_to_new = [0] * len(new_to_old)
            for new_index, old_index in enumerate(new_to_old):
                old_to_new[old_index] = new_index
            remapped.append([
                [
                    [sorted(old_to_new[i] for i in mapping) for mapping in candidate]
                    for candidate in peak
                ]
                for peak in sample_peaks
            ])
        batch["candidate_mappings"] = remapped
    return batch


def _candidate_fragment_losses(
    out: dict,
    batch: dict,
    cfg,
    include_vector: bool = True,
    sample_mappings: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """旧统计描述/独立偏置对照的候选与映射软边缘监督。"""
    device = batch["X"].device
    m_hat, b_hat, c_hat = (
        out["evidence"][key].float() for key in ("m", "b", "c")
    )
    A0 = batch["A"]
    candidates = batch["candidate_mappings"]
    component_values: dict[str, list[torch.Tensor]] = {
        "L_comem": [], "L_bond": [], "L_bound": [], "L_frag": [], "L_vector": [],
    }
    weights = (
        float(cfg.model.loss_alpha1),
        float(cfg.model.loss_alpha2),
        float(cfg.model.loss_alpha3),
    )
    mapping_limit = max(1, int(cfg.model.get("loss_max_mappings_per_candidate", 4)))
    eps = 1e-8

    for b, peaks in enumerate(candidates):
        n = int(batch["node_mask"][b].sum().item())
        valid_pairs = pair_mask(batch["node_mask"][b:b + 1, :n])[0]
        pair_count = valid_pairs.sum().clamp(min=1.0)
        adjacency = A0[b, :n, :n, 1:].sum(dim=-1).clamp(max=1.0)
        for k, candidate_groups in enumerate(peaks):
            if not candidate_groups:
                continue
            valid_candidate_groups: list[list[list[int]]] = []
            for mappings in candidate_groups:
                valid_mappings: list[list[int]] = []
                seen_mappings: set[tuple[int, ...]] = set()
                for atom_indices in mappings:
                    valid_indices = sorted({int(i) for i in atom_indices if 0 <= int(i) < n})
                    mapping_key = tuple(valid_indices)
                    if valid_indices and mapping_key not in seen_mappings:
                        valid_mappings.append(valid_indices)
                        seen_mappings.add(mapping_key)
                if len(valid_mappings) > mapping_limit:
                    if sample_mappings:
                        valid_mappings = random.sample(valid_mappings, mapping_limit)
                    else:
                        valid_mappings = valid_mappings[:mapping_limit]
                if valid_mappings:
                    valid_candidate_groups.append(valid_mappings)

            if not valid_candidate_groups:
                continue
            candidate_count = len(valid_candidate_groups)
            membership_rows: list[list[float]] = []
            log_priors: list[float] = []
            descriptor_targets: list[torch.Tensor] = []
            for mappings in valid_candidate_groups:
                mapping_log_prior = -math.log(candidate_count) - math.log(len(mappings))
                for valid_indices in mappings:
                    row = [0.0] * n
                    for atom_index in valid_indices:
                        row[atom_index] = 1.0
                    membership_rows.append(row)
                    log_priors.append(mapping_log_prior)
                    if include_vector:
                        atom_ids = torch.as_tensor(valid_indices, device=device, dtype=torch.long)
                        atom_profile = batch["X"][b, atom_ids].float().mean(dim=0)
                        fragment_bonds = A0[b].index_select(0, atom_ids).index_select(1, atom_ids)
                        bond_profile = torch.zeros(
                            int(cfg.dataset.num_bond_types), device=device, dtype=torch.float32
                        )
                        if len(valid_indices) > 1:
                            local_i, local_j = torch.triu_indices(
                                len(valid_indices), len(valid_indices), offset=1, device=device
                            )
                            bond_ids = fragment_bonds[local_i, local_j].argmax(dim=-1)
                            bond_profile = F.one_hot(
                                bond_ids, num_classes=int(cfg.dataset.num_bond_types)
                            ).float().mean(dim=0)
                        internal_adjacency = fragment_bonds[..., 1:].sum(dim=-1)
                        degree = internal_adjacency.sum(dim=-1).round().long().clamp(max=5)
                        degree_profile = F.one_hot(degree, num_classes=6).float().mean(dim=0)
                        edge_count = torch.triu(internal_adjacency, diagonal=1).sum()
                        cycle_rank = ((edge_count - len(valid_indices) + 1).clamp(min=0)
                                      / max(len(valid_indices), 1)).view(1)
                        size_feature = torch.tensor(
                            [math.log1p(len(valid_indices)) / math.log(101.0)],
                            device=device,
                            dtype=torch.float32,
                        )
                        descriptor_targets.append(
                            torch.cat(
                                [atom_profile, bond_profile, degree_profile, cycle_rank, size_feature],
                                dim=0,
                            )
                        )

            if not membership_rows:
                continue
            membership = torch.as_tensor(membership_rows, device=device, dtype=torch.float32)
            inside = membership.unsqueeze(2) * membership.unsqueeze(1)
            membership_bce = binary_cross_entropy(
                m_hat[b, k, :n, :n].unsqueeze(0), inside
            )
            L_comem = (membership_bce * valid_pairs).sum(dim=(1, 2)) / pair_count

            bond_mask = inside * valid_pairs
            ce_bond = -(
                A0[b, :n, :n].unsqueeze(0)
                * torch.log(b_hat[b, k, :n, :n].unsqueeze(0) + eps)
            ).sum(dim=-1)
            L_bond = (ce_bond * bond_mask).sum(dim=(1, 2)) / bond_mask.sum(
                dim=(1, 2)
            ).clamp(min=1.0)

            is_cut = (membership.unsqueeze(2) - membership.unsqueeze(1)).abs()
            boundary = adjacency.unsqueeze(0) * is_cut
            boundary_count = (boundary * valid_pairs).sum(dim=(1, 2))
            pos_weight = torch.where(
                boundary_count > 0,
                (pair_count - boundary_count) / boundary_count.clamp(min=1.0),
                torch.ones_like(boundary_count),
            )
            pred_boundary = c_hat[b, k, :n, :n].unsqueeze(0)
            boundary_bce = -(
                pos_weight[:, None, None] * boundary * torch.log(pred_boundary + eps)
                + (1.0 - boundary) * torch.log(1.0 - pred_boundary + eps)
            )
            L_bound = (boundary_bce * valid_pairs).sum(dim=(1, 2)) / pair_count
            losses = weights[0] * L_comem + weights[1] * L_bond + weights[2] * L_bound
            log_prior = torch.as_tensor(log_priors, device=device, dtype=losses.dtype)
            posterior_logits = log_prior - losses
            L_frag = -torch.logsumexp(posterior_logits, dim=0)
            posterior = F.softmax(posterior_logits, dim=0)
            if include_vector:
                predicted_descriptor = out["fragment_descriptor"][b, k].float().unsqueeze(0)
                targets = torch.stack(descriptor_targets)
                descriptor_losses = F.smooth_l1_loss(
                    predicted_descriptor.expand_as(targets), targets, reduction="none"
                ).mean(dim=-1)
                L_vector = -torch.logsumexp(log_prior - descriptor_losses, dim=0)
            else:
                L_vector = out["fragment_descriptor"].sum() * 0.0
            component_values["L_frag"].append(L_frag)
            component_values["L_vector"].append(L_vector)
            for key, value in zip(
                ("L_comem", "L_bond", "L_bound"),
                (
                    (posterior * L_comem).sum(),
                    (posterior * L_bond).sum(),
                    (posterior * L_bound).sum(),
                ),
            ):
                component_values[key].append(value)

    zero = A0.sum() * 0.0 + out["fragment_descriptor"].sum() * 0.0
    reduced = {
        key: torch.stack(values).mean() if values else zero
        for key, values in component_values.items()
    }
    return reduced["L_frag"], reduced


def compute_losses(
    out: dict, batch: dict, cfg, training: bool = False
) -> tuple[torch.Tensor, dict[str, float]]:
    """按表示与引导开关计算对应监督；无注释样本只贡献扩散项。"""
    bs, _, _ = batch["X"].shape
    p_mask = pair_mask(batch["node_mask"])  # (bs,n,n)
    A0 = batch["A"]
    M_valid = batch["M_valid"]  # (bs,K)
    ablation = str(cfg.model.get("ablation", "full"))
    use_fragment_supervision = ablation not in ("global_only", "no_fragment_supervision")

    nll = -(A0 * torch.log(out["guided_probs"].float() + EPS)).sum(-1)
    L_diff = (nll * p_mask).sum() / p_mask.sum().clamp(min=1)
    L_diff = L_diff + out.get("parameter_anchor", L_diff * 0)
    alignment_term = out.get("alignment_loss", L_diff * 0) if use_fragment_supervision else L_diff * 0
    if not use_fragment_supervision:
        losses = {
            "L_diff": L_diff.item(),
            "L_comem": 0.0,
            "L_bond": 0.0,
            "L_bound": 0.0,
            "L_frag": 0.0,
            "L_vector": 0.0,
            "L_alignment": 0.0,
            "L_total": L_diff.item(),
        }
        return L_diff, losses

    if "candidate_mappings" in batch:
        L_frag, fragment_losses = _candidate_fragment_losses(
            out,
            batch,
            cfg,
            include_vector=ablation != "no_fragment_vector",
            sample_mappings=training,
        )
        L_vector = fragment_losses["L_vector"]
        total = L_diff + L_frag + float(cfg.model.get("loss_alpha_vector", 0.5)) * L_vector + alignment_term
        losses = {
            "L_alignment": alignment_term.item(),
            "L_diff": L_diff.item(),
            "L_comem": fragment_losses["L_comem"].item(),
            "L_bond": fragment_losses["L_bond"].item(),
            "L_bound": fragment_losses["L_bound"].item(),
            "L_frag": L_frag.item(),
            "L_vector": L_vector.item(),
            "L_total": total.item(),
        }
        return total, losses

    ev = out["evidence"]
    m_hat, b_hat, c_hat = ev["m"].float(), ev["b"].float(), ev["c"].float()
    M_co = batch["M_co"]
    B_cleave = batch["B_cleave"]
    A_frag = batch["A_frag"]

    # 2) 成对共属 BCE
    bce_m = binary_cross_entropy(m_hat, M_co)
    mask_m = M_valid.view(bs, -1, 1, 1) * p_mask.unsqueeze(1)
    L_comem = (bce_m * mask_m).sum() / mask_m.sum().clamp(min=1)

    # 3) 碎片内部键 CE（仅对 M*_{k,ij}=1 的原子对）
    ce_b = -(A_frag * torch.log(b_hat + EPS)).sum(-1)
    mask_b = M_valid.view(bs, -1, 1, 1) * M_co * p_mask.unsqueeze(1)
    L_bond = (ce_b * mask_b).sum() / mask_b.sum().clamp(min=1)

    # 4) 边界断裂 BCE
    bce_c = binary_cross_entropy(c_hat, B_cleave)
    mask_c = M_valid.view(bs, -1, 1, 1) * p_mask.unsqueeze(1)
    L_bound = (bce_c * mask_c).sum() / mask_c.sum().clamp(min=1)

    total = (
        L_diff
        + float(cfg.model.loss_alpha1) * L_comem
        + float(cfg.model.loss_alpha2) * L_bond
        + float(cfg.model.loss_alpha3) * L_bound
        + alignment_term
        + out["fragment_descriptor"].sum() * 0.0
    )
    losses = {
        "L_alignment": alignment_term.item(),
        "L_diff": L_diff.item(),
        "L_comem": L_comem.item(),
        "L_bond": L_bond.item(),
        "L_bound": L_bound.item(),
        "L_frag": 0.0,
        "L_vector": 0.0,
        "L_total": total.item(),
    }
    return total, losses


def _sync_joined_optimizer_state(optimizer, device: torch.device, local_steps: int) -> None:
    """Keep AdamW state aligned after DDP ranks process uneven stream lengths."""
    local_count = torch.tensor([local_steps], dtype=torch.long, device=device)
    step_counts = [torch.zeros_like(local_count) for _ in range(dist.get_world_size())]
    dist.all_gather(step_counts, local_count)
    counts = [int(value.item()) for value in step_counts]
    source_rank = max(range(len(counts)), key=lambda rank: (counts[rank], -rank))
    if counts[source_rank] == 0:
        return

    params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if not params:
        return

    total_numel = sum(parameter.numel() for parameter in params)
    if dist.get_rank() == source_rank:
        states = [optimizer.state.get(parameter, {}) for parameter in params]
        if any("exp_avg" not in state or "exp_avg_sq" not in state for state in states):
            raise RuntimeError("无法同步 AdamW 状态：活跃 rank 缺少参数动量")
        step_values = {int(state["step"].item()) for state in states}
        if len(step_values) != 1:
            raise RuntimeError("AdamW 参数步数不一致，无法安全同步流式 DDP 状态")
        step_value = next(iter(step_values))
        flat_avg = torch.cat([state["exp_avg"].reshape(-1) for state in states])
        flat_avg_sq = torch.cat([state["exp_avg_sq"].reshape(-1) for state in states])
    else:
        step_value = 0
        flat_avg = torch.empty(total_numel, dtype=params[0].dtype, device=device)
        flat_avg_sq = torch.empty_like(flat_avg)

    step_tensor = torch.tensor([step_value], dtype=torch.long, device=device)
    dist.broadcast(step_tensor, src=source_rank)
    dist.broadcast(flat_avg, src=source_rank)
    dist.broadcast(flat_avg_sq, src=source_rank)

    offset = 0
    for parameter in params:
        state = optimizer.state[parameter]
        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(parameter)
            state["exp_avg_sq"] = torch.zeros_like(parameter)
        size = parameter.numel()
        state["exp_avg"].copy_(flat_avg[offset:offset + size].view_as(parameter))
        state["exp_avg_sq"].copy_(flat_avg_sq[offset:offset + size].view_as(parameter))
        state["step"] = torch.tensor(float(step_tensor.item()), dtype=torch.float32)
        offset += size


def run_epoch(
    model,
    loader,
    schedule,
    transition,
    optimizer,
    device,
    cfg,
    training: bool,
    rank: int = 0,
    distributed: bool = False,
    uneven_inputs: bool = False,
):
    """Run one epoch with concise output and globally reduced loss summaries."""
    model.train(training)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sums: dict[str, float] = {}
    sample_count = 0
    batch_count = 0
    amp_enabled = bool(cfg.train.get("amp", True)) and device.type == "cuda"
    amp_dtype_name = str(cfg.train.get("amp_dtype", "bfloat16")).lower()
    amp_dtype = torch.float16 if amp_dtype_name == "float16" else torch.bfloat16
    max_grad_norm = float(cfg.train.get("grad_clip", 1.0))

    def process_batch(batch):
        nonlocal sample_count, batch_count
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        batch["conditions"] = {k: v.to(device) for k, v in batch.get("conditions", {}).items()}

        if training:
            P = random_permutation_matrix(batch["node_mask"])
            batch = apply_permutation(batch, P)
            optimizer.zero_grad(set_to_none=True)

        bs = batch["X"].shape[0]
        T = int(cfg.model.timesteps)
        t_int = torch.randint(1, T + 1, (bs,), device=device)  # 离散步 t ∈ [1, T]
        t = t_int.float() / T  # 归一化时间，供模型 PE/λ 使用
        alpha_bar_t = schedule.get_alpha_bar_int(t_int)
        E_t = apply_noise(batch["A"], alpha_bar_t, transition, batch["node_mask"])

        autocast = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if amp_enabled else nullcontext()
        )
        with torch.set_grad_enabled(training):
            with autocast:
                out = model(
                    X=batch["X"],
                    E=E_t,
                    S=batch["S"],
                    peak_mask=batch["peak_mask"],
                    node_mask=batch["node_mask"],
                    t=t,
                    M_valid=batch["M_valid"],
                    conditions=batch.get("conditions"),
                    supervision=batch if training or "candidate_mappings" in batch else None,
                )

            loss, losses = compute_losses(out, batch, cfg, training=training)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + v * bs
        sample_count += bs
        batch_count += 1

    join_context = (
        model.join()
        if training and uneven_inputs and isinstance(model, DistributedDataParallel)
        else nullcontext()
    )
    with join_context:
        for batch in loader:
            process_batch(batch)

    if training and uneven_inputs and distributed:
        _sync_joined_optimizer_state(optimizer, device, batch_count)

    keys = ["L_diff", "L_comem", "L_bond", "L_bound", "L_frag", "L_vector", "L_alignment", "L_total"]
    values = [sums.get(key, 0.0) for key in keys] + [float(sample_count)]
    summary = torch.tensor(values, dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(summary, op=dist.ReduceOp.SUM)
    total_samples = float(summary[-1].item())
    denominator = max(total_samples, 1.0)
    result = {key: float(summary[index].item()) / denominator for index, key in enumerate(keys)}
    if total_samples == 0:
        raise ValueError("数据集中没有有效谱图和母体结构，无法训练或评估")
    result["n_samples"] = total_samples
    result["samples_per_second"] = total_samples / max(time.perf_counter() - started, 1e-6)
    result["peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
    return result


def _init_distributed(device_name: str) -> tuple[torch.device, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return get_device(device_name), 0, 1, False

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available() and device_name.startswith("cuda"):
        visible_gpus = torch.cuda.device_count()
        if local_rank >= visible_gpus:
            raise RuntimeError(
                f"torchrun LOCAL_RANK={local_rank} 超出当前可见 GPU 数 {visible_gpus}；"
                "请用 CUDA_VISIBLE_DEVICES 选择 GPU，并将 --nproc_per_node 设为可见卡数。"
            )
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend=backend)
    return device, rank, world_size, True


def _make_annotation_dataset(path, cfg, rank, world_size, shuffle):
    return FEGDiffAnnotationDataset(
        annotation_path=str(path),
        atom_types=list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types),
        max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        rank=rank,
        world_size=world_size,
        shuffle=shuffle,
        shuffle_buffer_size=int(cfg.dataset.get("shuffle_buffer_size", 256)),
        seed=int(cfg.general.seed),
        retain_unannotated=bool(cfg.dataset.get("retain_unannotated", True)),
    )


def _log_line(path: str, message: str, echo: bool = True) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(message + "\n")
    if echo:
        print(message, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--data-path", type=str, default=None, help="覆盖数据集目录")
    parser.add_argument("--train-annotations", type=str, default=None)
    parser.add_argument("--val-annotations", type=str, default=None)
    parser.add_argument("--test-annotations", type=str, default=None)
    parser.add_argument("--pretrained-encoder", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None, help="覆盖配置随机种子，便于重复消融")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数，便于小规模试跑")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖每张 GPU 的 batch size")
    parser.add_argument("--outdir", type=str, default=None, help="覆盖训练产物根目录（默认 checkpoints）")
    parser.add_argument(
        "--ablation",
        choices=ABLATION_MODES,
        default=None,
        help="选择端到端扩散消融模式；默认读取 model.ablation",
    )
    parser.add_argument("--set", nargs="*", default=[], help="配置覆盖，如 model.backbone=mpnn")
    parser.add_argument("--resume", type=str, default=None, help="检查点路径")
    args = parser.parse_args()

    config_dir = os.path.dirname(args.config) or "configs"
    config_name = os.path.basename(args.config)
    cfg = load_config(config_dir, config_name, overrides=args.set)
    if "ablation" not in cfg.model:
        cfg.model.ablation = "full"
    if args.ablation is not None:
        cfg.model.ablation = args.ablation
    if args.seed is not None:
        cfg.general.seed = args.seed
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs 必须大于 0")
        cfg.train.num_epochs = args.epochs
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size 必须大于 0")
        cfg.train.batch_size = args.batch_size
    if args.outdir is not None:
        cfg.general.outdir = args.outdir

    if args.data_path:
        cfg.dataset.data_path = args.data_path
    train_annotation = args.train_annotations or cfg.dataset.get("train_annotations")
    val_annotation = args.val_annotations or cfg.dataset.get("val_annotations")
    test_annotation = args.test_annotations or cfg.dataset.get("test_annotations")
    cfg.dataset.train_annotations = train_annotation
    cfg.dataset.val_annotations = val_annotation
    cfg.dataset.test_annotations = test_annotation
    annotation_mode = bool(train_annotation or val_annotation)
    if annotation_mode and not (train_annotation and val_annotation):
        raise ValueError("使用碎片注释数据时，train_annotations 与 val_annotations 必须同时提供")
    if not annotation_mode and cfg.dataset.data_path is None:
        raise ValueError("请提供 --data-path，或配置 train_annotations/val_annotations")

    device, rank, world_size, distributed = _init_distributed(str(cfg.general.device))
    set_seed(int(cfg.general.seed) + rank)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    is_main = rank == 0

    if annotation_mode:
        train_ds = _make_annotation_dataset(train_annotation, cfg, rank, world_size, shuffle=True)
        val_ds = _make_annotation_dataset(val_annotation, cfg, rank, world_size, shuffle=False)
        test_ds = (
            _make_annotation_dataset(test_annotation, cfg, rank, world_size, shuffle=False)
            if test_annotation else None
        )
        train_sampler = val_sampler = test_sampler = None
        loader_workers = 0
    else:
        train_ds = FEGDiffDataset.from_pickle(os.path.join(cfg.dataset.data_path, "train.pkl"))
        val_ds = FEGDiffDataset.from_pickle(os.path.join(cfg.dataset.data_path, "val.pkl"))
        test_path = os.path.join(cfg.dataset.data_path, "test.pkl")
        test_ds = FEGDiffDataset.from_pickle(test_path) if os.path.isfile(test_path) else None
        train_sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
        val_sampler = DistributedSampler(val_ds, shuffle=False) if distributed else None
        test_sampler = DistributedSampler(test_ds, shuffle=False) if distributed and test_ds else None
        loader_workers = int(cfg.train.num_workers)

    batch_size = int(cfg.train.batch_size)
    collate_fn = FEGDiffDataset.collate_fn
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None and not annotation_mode,
        num_workers=loader_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=loader_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=batch_size,
            sampler=test_sampler,
            shuffle=False,
            num_workers=loader_workers,
            collate_fn=collate_fn,
            pin_memory=device.type == "cuda",
        )
        if test_ds is not None else None
    )

    if annotation_mode:
        if is_main:
            e_marginals = train_ds.compute_edge_marginals()
        else:
            e_marginals = torch.zeros(int(cfg.dataset.num_bond_types), dtype=torch.float32)
        if distributed:
            e_marginals = e_marginals.to(device)
            dist.broadcast(e_marginals, src=0)
            e_marginals = e_marginals.cpu()
    else:
        e_marginals = compute_edge_marginals(
            [sample["A"] for sample in train_ds.samples],
            int(cfg.dataset.num_bond_types),
        )

    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), int(cfg.model.timesteps), e_marginals
    )
    model = FEGDiffModel(cfg, e_marginals, device).to(device)
    pretrained_encoder = args.pretrained_encoder or cfg.model.get("pretrained_spectra_encoder")
    if pretrained_encoder:
        model.load_pretrained_spectra_encoder(str(pretrained_encoder))
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.get("weight_decay", 1e-4)),
    )
    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(model, args.resume, optimizer) or 0
    train_model = (
        DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
        if distributed else model
    )

    base_outdir = str(cfg.general.outdir)
    if args.resume:
        run_dir = os.path.dirname(os.path.abspath(args.resume))
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") if is_main else ""
        if distributed:
            payload = [timestamp]
            dist.broadcast_object_list(payload, src=0)
            timestamp = payload[0]
        run_dir = os.path.join(
            base_outdir,
            training_run_name(cfg, timestamp),
        )
    log_path = os.path.join(run_dir, "train.log")
    if is_main:
        os.makedirs(run_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(run_dir, "run_config.yaml"))
        _log_line(
            log_path,
            f"启动端到端训练: ablation={cfg.model.ablation}, device={device}, world_size={world_size}, "
            f"batch_size_per_gpu={batch_size}, train_source="
            f"{train_annotation or cfg.dataset.data_path}",
        )
        _log_line(log_path, f"键类别先验: {e_marginals.tolist()}")
        if annotation_mode:
            _log_line(
                log_path,
                "注释监督上限: "
                f"peaks={cfg.dataset.max_peaks}, "
                f"candidates_per_peak={cfg.dataset.get('max_candidates_per_peak', 16)}, "
                f"source_mappings_per_candidate={cfg.dataset.get('max_mappings_per_candidate', 16)}, "
                f"loss_mappings_per_candidate={cfg.model.get('loss_max_mappings_per_candidate', 4)}",
            )

    best_val = float("inf")
    best_epoch = start_epoch
    best_validation_losses: dict[str, float] = {}
    num_epochs = int(cfg.train.num_epochs)
    for epoch in range(start_epoch, num_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if annotation_mode:
            train_ds.set_epoch(epoch)
        train_losses = run_epoch(
            train_model, train_loader, schedule, transition, optimizer, device, cfg,
            training=True, rank=rank, distributed=distributed,
            uneven_inputs=annotation_mode,
        )
        val_losses = run_epoch(
            model, val_loader, schedule, transition, None, device, cfg,
            training=False, rank=rank, distributed=distributed,
        )
        if is_main:
            log = {f"train/{key}": value for key, value in train_losses.items()}
            log.update({f"val/{key}": value for key, value in val_losses.items()})
            log_str = "  ".join(f"{key}={value:.4f}" for key, value in log.items())
            _log_line(log_path, f"[epoch {epoch + 1}/{num_epochs}] {log_str}")
            val_total = val_losses.get("L_total", float("inf"))
            if val_total < best_val:
                best_val = val_total
                best_epoch = epoch + 1
                best_validation_losses = dict(val_losses)
                save_checkpoint(model, os.path.join(run_dir, "best.pt"), optimizer, epoch + 1)
            if (epoch + 1) % int(cfg.train.save_interval) == 0 or epoch == num_epochs - 1:
                ckpt = os.path.join(run_dir, f"checkpoint_epoch{epoch + 1}.pt")
                save_checkpoint(model, ckpt, optimizer, epoch + 1)
                _log_line(log_path, f"检查点已保存: {ckpt}")
        if distributed:
            dist.barrier()

    if test_loader is not None:
        best_checkpoint = os.path.join(run_dir, "best.pt")
        if os.path.isfile(best_checkpoint):
            load_checkpoint(model, best_checkpoint)
        test_losses = run_epoch(
            model, test_loader, schedule, transition, None, device, cfg,
            training=False, rank=rank, distributed=distributed,
        )
        if is_main:
            _log_line(
                log_path,
                "[test] " + "  ".join(f"{key}={value:.4f}" for key, value in test_losses.items()),
            )
    else:
        test_losses = None
    if is_main:
        metrics_payload = {
            "experiment": experiment_signature(cfg),
            "task": "spectrum_conditioned_graph_diffusion",
            "ablation_mode": str(cfg.model.ablation),
            "seed": int(cfg.general.seed),
            "best_epoch": best_epoch,
            "best_validation_loss": best_val,
            "metrics": best_validation_losses,
            "test_metrics": test_losses,
            "checkpoint": "best.pt",
        }
        with open(os.path.join(run_dir, "eval_metrics.json"), "w", encoding="utf-8") as stream:
            json.dump(metrics_payload, stream, ensure_ascii=False, indent=2)
        _log_line(log_path, f"训练结束，日志和检查点目录: {run_dir}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
