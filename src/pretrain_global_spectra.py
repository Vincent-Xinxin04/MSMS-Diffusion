"""全局谱表征多任务预训练脚本 (Global Spectra Representation Pre-training)。

支持完整的双塔自监督预训练与消融实验体系：
1. 谱图端自监督建模 (MSM Scheme A)：掩码谱峰连续 m/z 与相对丰度物理 Smooth L1 重构；
2. 分子端自监督建模 (MMM)：原子级 SMILES 掩码 Token 重构与单同位素精确质量回归；
3. 跨模态对称对比学习 (Symmetric InfoNCE)，涵盖 6 组架构消融模式：
   - Exp 1: 常规加权谱图编码器 vs Morgan 指纹编码器 (BaseSpec + MorganFP)
   - Exp 2: 掩码谱图 Transformer vs Morgan 指纹编码器 (MaskSpec + MorganFP)
   - Exp 3: 常规加权谱图编码器 vs 掩码分子 Transformer (BaseSpec + MaskMol)
   - Exp 4: 掩码谱图 Transformer vs 掩码分子 Transformer (无辅助) (MaskSpec + MaskMol NoAux)
   - Exp 5: 常规加权谱图编码器 vs 掩码分子 Transformer + Morgan 辅助 (BaseSpec + MaskMol MorganAux)
   - Exp 6: 掩码谱图 Transformer vs 掩码分子 Transformer + Morgan 辅助 (Full Ours 完整方案 - 默认模式 6)
4. 每个分子的一组全部谱图共同训练；能量一致性只比较同一分子的不同能量组；
5. 谱图到分子检索按唯一分子构造候选，批内其他分子参与身份检索；
6. 加合状态分类保留，同分子同加合的谱图才参与加合表征拉近；
7. 基于分子化学指纹 Tanimoto 连续相似度的谱-分子几何拓扑软对齐蒸馏；
8. 输出表征向量维度消融 (128, 256, 512, 768 维) 与双塔 Transformer 深度消融 (2L, 4L, 6L, 8L)。

用法示例：
    # 完整方案预训练 (默认模式 6 - Full Ours)
    python -m src.pretrain_global_spectra --config configs/pretrain_global_spectra.yaml

    # 运行 6 组对比消融实验之一 (例如模式 1 或模式 6)
    python -m src.pretrain_global_spectra --ablation 6

    # 运行输出表征维度消融 (测试 128, 256, 512, 768 维)
    python -m src.pretrain_global_spectra --dim-ablation

    # 运行分子 Transformer 深度消融 (测试 2, 4, 6, 8 层)
    python -m src.pretrain_global_spectra --mol-depth-ablation

    # 调试模式 (快速验证)
    python -m src.pretrain_global_spectra --debug
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gc
import json
import math
import os
import sys
import time
import warnings
from typing import Any

# 处理 Windows OpenMP 冲突与屏蔽冗余警告
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*find_unused_parameters.*")
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.*")
warnings.filterwarnings("ignore", message=".*Detected call of.*lr_scheduler.step.*")

# 确保项目根目录在 sys.path 中，支持以脚本方式直接运行 (python src/pretrain_global_spectra.py)
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.pretrain_dataset import (
    MoleculeBatchIterableDataset,
    load_split_molecule_index,
)
from src.datasets.condition_vocab import (
    ENERGY_FLAG_EV,
    ENERGY_FLAG_NCE,
    EV_NORMALIZATION_SCALE,
    NCE_NORMALIZATION_SCALE,
    UNK_ADDUCT_ID,
)
from src.models.pretrain_heads import (
    PretrainSpectraDualTower,
)
from src.utils import get_device, set_seed


# =============================================================================
# 步骤 2, 3, 4, 5 全套评价指标计算函数
# =============================================================================

def compute_rank(x: np.ndarray) -> np.ndarray:
    """Return average ranks for ties, as required by Spearman correlation."""
    order = np.argsort(x, kind="mergesort")
    sorted_values = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return ranks


def compute_pearson_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """计算两组一维特征的 Pearson 与 Spearman 相关系数。"""
    if len(x) < 2:
        return 0.0, 0.0
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    x_std = float(np.std(x)) + 1e-8
    y_std = float(np.std(y)) + 1e-8
    pearson = float(np.mean((x - x_mean) * (y - y_mean)) / (x_std * y_std))

    rx = compute_rank(x)
    ry = compute_rank(y)
    rx_mean = float(np.mean(rx))
    ry_mean = float(np.mean(ry))
    rx_std = float(np.std(rx)) + 1e-8
    ry_std = float(np.std(ry)) + 1e-8
    spearman = float(np.mean((rx - rx_mean) * (ry - ry_mean)) / (rx_std * ry_std))
    return pearson, spearman


def compute_classification_metrics(
    targets: list[int], predictions: list[int], prefix: str
) -> dict[str, float]:
    """Return accuracy, balanced accuracy and macro-F1 over observed target classes."""
    if not targets:
        return {f"acc_{prefix}": 0.0, f"balanced_acc_{prefix}": 0.0, f"macro_f1_{prefix}": 0.0}
    truth = np.asarray(targets, dtype=np.int64)
    predicted = np.asarray(predictions, dtype=np.int64)
    if truth.shape != predicted.shape:
        raise ValueError(f"{prefix} 分类指标的预测和标签数量不一致。")
    recalls: list[float] = []
    for label in np.unique(truth):
        true_positive = int(np.count_nonzero((truth == label) & (predicted == label)))
        false_negative = int(np.count_nonzero((truth == label) & (predicted != label)))
        recalls.append(true_positive / max(true_positive + false_negative, 1))
    f1_scores: list[float] = []
    for label in np.union1d(truth, predicted):
        true_positive = int(np.count_nonzero((truth == label) & (predicted == label)))
        false_positive = int(np.count_nonzero((truth != label) & (predicted == label)))
        false_negative = int(np.count_nonzero((truth == label) & (predicted != label)))
        f1_scores.append(
            2.0 * true_positive / max(2 * true_positive + false_positive + false_negative, 1)
        )
    return {
        f"acc_{prefix}": float(np.mean(truth == predicted) * 100.0),
        f"balanced_acc_{prefix}": float(np.mean(recalls) * 100.0),
        f"macro_f1_{prefix}": float(np.mean(f1_scores) * 100.0),
    }


def compute_retrieval_metrics(
    z_S: torch.Tensor,
    z_M: torch.Tensor,
    inchikeys: list[str] | None = None,
    topk: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """步骤 2 评估指标：计算谱-分子双向零样本检索 Recall@K 与 MRR。

    :param z_S: (N, d) 归一化谱图表征
    :param z_M: (N, d) 归一化分子表征
    :param inchikeys: (N,) 每个样本对应的规范分子 InChIKey (化学等价判定)
    """
    sim_matrix = z_S @ z_M.T  # (N, N)
    N = sim_matrix.shape[0]
    metrics: dict[str, float] = {}

    if inchikeys is not None and len(inchikeys) == N:
        # 化学等价真实命中率 (InChIKey-Equivalence Hit Rate):
        # 相同分子的不同谱图属于同一化学实体，检索出的候选只要是目标分子即判定为命中
        ikey_arr = np.array(inchikeys)
        _, top_indices = sim_matrix.topk(min(max(topk), N), dim=-1)
        top_np = top_indices.cpu().numpy()

        for k in topk:
            if k <= N:
                retrieved_ikeys = ikey_arr[top_np[:, :k]]  # (N, k)
                hits = (retrieved_ikeys == ikey_arr[:, None]).any(axis=-1)
                metrics[f"recall_s2m@{k}"] = float(np.mean(hits) * 100.0)

        # MRR：首次出现目标分子 InChIKey 的倒数排名
        sorted_indices = sim_matrix.argsort(dim=-1, descending=True).cpu().numpy()
        sorted_ikeys = ikey_arr[sorted_indices]
        match_mask = (sorted_ikeys == ikey_arr[:, None])
        first_match = np.argmax(match_mask, axis=-1)  # 0-based rank
        mrr_s2m = float(np.mean(1.0 / (first_match + 1.0)))
        metrics["mrr_s2m"] = mrr_s2m

        # 分子检索谱图 (Molecule -> Spectrum)
        _, top_indices_m2s = sim_matrix.T.topk(min(max(topk), N), dim=-1)
        top_m2s_np = top_indices_m2s.cpu().numpy()
        for k in topk:
            if k <= N:
                retrieved_ikeys_m2s = ikey_arr[top_m2s_np[:, :k]]
                hits_m2s = (retrieved_ikeys_m2s == ikey_arr[:, None]).any(axis=-1)
                metrics[f"recall_m2s@{k}"] = float(np.mean(hits_m2s) * 100.0)

        sorted_m2s = sim_matrix.T.argsort(dim=-1, descending=True).cpu().numpy()
        match_m2s = (ikey_arr[sorted_m2s] == ikey_arr[:, None])
        first_m2s = np.argmax(match_m2s, axis=-1)
        metrics["mrr_m2s"] = float(np.mean(1.0 / (first_m2s + 1.0)))
    else:
        # 回退至单纯序号索引对齐
        labels = torch.arange(N, device=sim_matrix.device)
        _, top_indices = sim_matrix.topk(min(max(topk), N), dim=-1)
        for k in topk:
            if k <= N:
                correct = (top_indices[:, :k] == labels.unsqueeze(1)).any(dim=-1).float().mean()
                metrics[f"recall_s2m@{k}"] = float(correct.item() * 100.0)

        ranks = (sim_matrix.argsort(dim=-1, descending=True) == labels.unsqueeze(1)).nonzero(as_tuple=True)[1]
        mrr_s2m = (1.0 / (ranks.float() + 1.0)).mean().item()
        metrics["mrr_s2m"] = float(mrr_s2m)

        _, top_indices_m2s = sim_matrix.T.topk(min(max(topk), N), dim=-1)
        for k in topk:
            if k <= N:
                correct_m2s = (top_indices_m2s[:, :k] == labels.unsqueeze(1)).any(dim=-1).float().mean()
                metrics[f"recall_m2s@{k}"] = float(correct_m2s.item() * 100.0)

        ranks_m2s = (sim_matrix.T.argsort(dim=-1, descending=True) == labels.unsqueeze(1)).nonzero(as_tuple=True)[1]
        mrr_m2s = (1.0 / (ranks_m2s.float() + 1.0)).mean().item()
        metrics["mrr_m2s"] = float(mrr_m2s)

    return metrics


def compute_grouped_retrieval_metrics(
    z_s: torch.Tensor,
    z_m: torch.Tensor,
    z_group: torch.Tensor,
    spectrum_keys: list[str],
    molecule_keys: list[str],
    topk: tuple[int, ...] = (1, 5, 10),
    show_progress: bool = False,
) -> dict[str, float]:
    """Measure spectrum-to-molecule, molecule-to-spectrum-group and molecule-to-spectrum retrieval."""
    if not spectrum_keys or not molecule_keys:
        return {}
    molecule_index = {key: index for index, key in enumerate(molecule_keys)}
    labels_np = np.asarray([molecule_index[key] for key in spectrum_keys], dtype=np.int64)
    labels = torch.as_tensor(labels_np, device=z_s.device)
    metrics: dict[str, float] = {
        "retrieval_candidate_molecules": float(len(molecule_keys)),
        "retrieval_candidate_spectra": float(len(spectrum_keys)),
    }
    molecule_spectrum_counts = torch.bincount(labels, minlength=len(molecule_keys)).to(torch.float64)
    hit_sums = {k: torch.zeros(len(molecule_keys), dtype=torch.float64, device=z_s.device) for k in topk}
    reciprocal_sums = torch.zeros(len(molecule_keys), dtype=torch.float64, device=z_s.device)
    reciprocal_total = 0.0
    spectrum_count = 0
    candidate_positions = torch.arange(len(molecule_keys), device=z_s.device).unsqueeze(0)

    s2m_starts = range(0, z_s.shape[0], 256)
    s2m_progress = tqdm(
        s2m_starts,
        total=math.ceil(z_s.shape[0] / 256),
        desc="评测指标 S→M 检索",
        unit="块",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
        disable=not show_progress,
    )
    for start in s2m_progress:
        stop = min(start + 256, z_s.shape[0])
        labels_chunk = labels[start:stop]
        similarities = z_s[start:stop] @ z_m.T
        positive_scores = similarities.gather(1, labels_chunk[:, None])
        # Deterministic tie rule: equal scores rank by ascending candidate index.
        ranks = (similarities > positive_scores).sum(dim=1)
        ranks += ((similarities == positive_scores) & (candidate_positions < labels_chunk[:, None])).sum(dim=1)
        reciprocal = 1.0 / (ranks.to(torch.float64) + 1.0)
        reciprocal_total += float(reciprocal.sum().item())
        reciprocal_sums.index_add_(0, labels_chunk, reciprocal)
        spectrum_count += stop - start

        for k in topk:
            k_eff = min(k, len(molecule_keys))
            hits = ranks < k_eff
            metrics.setdefault(f"recall_s2m@{k}", 0.0)
            metrics[f"recall_s2m@{k}"] += float(hits.sum().item())
            hit_sums[k].index_add_(0, labels_chunk, hits.to(torch.float64))

    for k in topk:
        metrics[f"recall_s2m@{k}"] = metrics[f"recall_s2m@{k}"] / max(spectrum_count, 1) * 100.0
        valid_molecules = molecule_spectrum_counts > 0
        per_molecule = hit_sums[k][valid_molecules] / molecule_spectrum_counts[valid_molecules]
        metrics[f"macro_recall_s2m@{k}"] = float(per_molecule.mean().item() * 100.0) if per_molecule.numel() else 0.0
    metrics["mrr_s2m"] = reciprocal_total / max(spectrum_count, 1)
    valid_molecules = molecule_spectrum_counts > 0
    molecule_mrr = reciprocal_sums[valid_molecules] / molecule_spectrum_counts[valid_molecules]
    metrics["macro_mrr_s2m"] = float(molecule_mrr.mean().item()) if molecule_mrr.numel() else 0.0

    molecule_labels = torch.arange(len(molecule_keys), device=z_m.device)
    m2s_reciprocal_total = 0.0
    for k in topk:
        metrics[f"recall_m2s@{k}"] = 0.0
    m2s_starts = range(0, z_m.shape[0], 256)
    m2s_progress = tqdm(
        m2s_starts,
        total=math.ceil(z_m.shape[0] / 256),
        desc="评测指标 M→谱图组检索",
        unit="块",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
        disable=not show_progress,
    )
    for start in m2s_progress:
        stop = min(start + 256, z_m.shape[0])
        labels_chunk = molecule_labels[start:stop]
        similarities = z_m[start:stop] @ z_group.T
        positive_scores = similarities.gather(1, labels_chunk[:, None])
        ranks = (similarities > positive_scores).sum(dim=1)
        ranks += ((similarities == positive_scores) & (candidate_positions < labels_chunk[:, None])).sum(dim=1)
        m2s_reciprocal_total += float((1.0 / (ranks.to(torch.float64) + 1.0)).sum().item())
        for k in topk:
            k_eff = min(k, len(molecule_keys))
            hits = ranks < k_eff
            metrics[f"recall_m2s@{k}"] += float(hits.sum().item())
    for k in topk:
        metrics[f"recall_m2s@{k}"] = metrics[f"recall_m2s@{k}"] / max(len(molecule_keys), 1) * 100.0
    metrics["mrr_m2s"] = m2s_reciprocal_total / max(len(molecule_keys), 1)

    # Exact reverse retrieval over individual spectra. A molecule is a hit if
    # any spectrum of that molecule appears in the top-k candidates; MRR uses
    # the rank of its first spectrum.
    molecule_labels = torch.arange(len(molecule_keys), device=z_m.device)
    spectrum_positions = torch.arange(len(spectrum_keys), device=z_s.device).unsqueeze(0)
    m2s_spectrum_reciprocal_total = 0.0
    for k in topk:
        metrics[f"recall_m2s_spectrum@{k}"] = 0.0
    spectrum_starts = range(0, z_m.shape[0], 256)
    spectrum_progress = tqdm(
        spectrum_starts,
        total=math.ceil(z_m.shape[0] / 256),
        desc="评测指标 M→单谱检索",
        unit="块",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
        disable=not show_progress,
    )
    for start in spectrum_progress:
        stop = min(start + 256, z_m.shape[0])
        query_labels = molecule_labels[start:stop]
        similarities = z_m[start:stop] @ z_s.T
        positive = labels.unsqueeze(0) == query_labels.unsqueeze(1)
        positive_scores = similarities.masked_fill(~positive, -torch.inf)
        best_positive = positive_scores.max(dim=1).values
        first_positive_positions = torch.where(
            positive & (similarities == best_positive[:, None]),
            spectrum_positions,
            len(spectrum_keys),
        ).min(dim=1).values
        ranks = (similarities > best_positive[:, None]).sum(dim=1)
        ranks += (
            (similarities == best_positive[:, None])
            & (spectrum_positions < first_positive_positions[:, None])
        ).sum(dim=1)
        m2s_spectrum_reciprocal_total += float(
            (1.0 / (ranks.to(torch.float64) + 1.0)).sum().item()
        )
        for k in topk:
            k_eff = min(k, len(spectrum_keys))
            metrics[f"recall_m2s_spectrum@{k}"] += float((ranks < k_eff).sum().item())
    for k in topk:
        metrics[f"recall_m2s_spectrum@{k}"] *= 100.0 / max(len(molecule_keys), 1)
    metrics["mrr_m2s_spectrum"] = m2s_spectrum_reciprocal_total / max(len(molecule_keys), 1)
    return metrics


def _mean_distinct_pair_cosine(features: torch.Tensor) -> float:
    """Mean cosine over distinct rows, excluding the diagonal/self-pairs."""
    if features.shape[0] < 2:
        return 0.0
    features = F.normalize(features.float(), dim=-1)
    n = features.shape[0]
    ordered_pair_sum = features.sum(dim=0).square().sum() - features.square().sum()
    return float((ordered_pair_sum / (n * (n - 1))).item())


def compute_intra_molecule_spectrum_metrics(
    z_s: torch.Tensor,
    spectrum_keys: list[str],
    molecule_keys: list[str],
    show_progress: bool = False,
) -> dict[str, float]:
    """Measure distinct within-molecule spectrum pairs, with both macro and micro means."""
    by_molecule: dict[str, list[int]] = {}
    for index, key in enumerate(spectrum_keys):
        by_molecule.setdefault(key, []).append(index)

    molecule_pair_means: list[float] = []
    pair_weighted_sum = 0.0
    pair_count = 0
    eligible_molecules = 0
    groups = tqdm(
        by_molecule.items(),
        total=len(by_molecule),
        desc="评测指标 分子内多谱图一致性",
        unit="分子",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
        disable=not show_progress,
    )
    for _, indices in groups:
        n = len(indices)
        if n < 2:
            continue
        pair_mean = _mean_distinct_pair_cosine(z_s[indices])
        pairs = n * (n - 1) // 2
        molecule_pair_means.append(pair_mean)
        pair_weighted_sum += pair_mean * pairs
        pair_count += pairs
        eligible_molecules += 1

    return {
        "intra_molecule_spectrum_cos": float(np.mean(molecule_pair_means)) if molecule_pair_means else 0.0,
        "intra_molecule_spectrum_cos_micro": pair_weighted_sum / pair_count if pair_count else 0.0,
        "intra_molecule_spectrum_pair_count": float(pair_count),
        "intra_molecule_spectrum_molecule_coverage": (
            float(eligible_molecules / max(len(molecule_keys), 1) * 100.0)
        ),
    }


def compute_intra_molecule_energy_metrics(
    z_s: torch.Tensor,
    spectrum_keys: list[str],
    energy_signatures: list[str],
    energy_valid: torch.Tensor,
    show_progress: bool = False,
) -> dict[str, float]:
    """Compare all observed energy strata within each molecule; this is not an S1/S2 pair metric."""
    by_molecule: dict[str, dict[str, list[int]]] = {}
    valid_cpu = energy_valid.detach().cpu().tolist()
    for index, key in enumerate(spectrum_keys):
        if valid_cpu[index] and energy_signatures[index] != "unknown":
            by_molecule.setdefault(key, {}).setdefault(energy_signatures[index], []).append(index)

    molecule_similarities: list[float] = []
    pair_count = 0
    covered_molecules = 0
    same_energy_molecule_similarities: list[float] = []
    same_energy_pair_count = 0
    paired_energy_gaps: list[float] = []
    energy_groups_iter = tqdm(
        by_molecule.values(),
        total=len(by_molecule),
        desc="评测指标 能量一致性",
        unit="分子",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
        disable=not show_progress,
    )
    for energy_groups in energy_groups_iter:
        within_energy_values: list[float] = []
        for indices in energy_groups.values():
            if len(indices) >= 2:
                within_energy_values.append(_mean_distinct_pair_cosine(z_s[indices]))
                same_energy_pair_count += len(indices) * (len(indices) - 1) // 2
        if within_energy_values:
            same_energy_molecule_cos = float(np.mean(within_energy_values))
            same_energy_molecule_similarities.append(same_energy_molecule_cos)
        else:
            same_energy_molecule_cos = None

        if len(energy_groups) < 2:
            continue
        covered_molecules += 1
        centroids = [F.normalize(z_s[indices].mean(dim=0), dim=0) for indices in energy_groups.values()]
        centroid_tensor = torch.stack(centroids)
        similarities = centroid_tensor @ centroid_tensor.T
        upper = torch.triu(torch.ones_like(similarities, dtype=torch.bool), diagonal=1)
        cross_energy_molecule_cos = float(similarities[upper].mean().item())
        molecule_similarities.append(cross_energy_molecule_cos)
        pair_count += int(upper.sum().item())
        if same_energy_molecule_cos is not None:
            paired_energy_gaps.append(abs(cross_energy_molecule_cos - same_energy_molecule_cos))

    cross_energy_cos = float(np.mean(molecule_similarities)) if molecule_similarities else 0.0
    same_energy_cos = (
        float(np.mean(same_energy_molecule_similarities))
        if same_energy_molecule_similarities else 0.0
    )

    return {
        "cross_energy_pos_cos": cross_energy_cos,
        "cross_energy_pair_count": float(pair_count),
        "cross_energy_molecule_coverage": float(
            covered_molecules / max(len(set(spectrum_keys)), 1) * 100.0
        ),
        "same_energy_intra_cos": same_energy_cos,
        "same_energy_pair_count": float(same_energy_pair_count),
        "same_energy_molecule_coverage": float(
            len(same_energy_molecule_similarities) / max(len(set(spectrum_keys)), 1) * 100.0
        ),
        "energy_consistency_abs_gap": float(np.mean(paired_energy_gaps)) if paired_energy_gaps else 0.0,
        "energy_consistency_pair_coverage": float(
            len(paired_energy_gaps) / max(len(set(spectrum_keys)), 1) * 100.0
        ),
    }


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            moved[key] = {
                name: tensor.to(device, non_blocking=True) if isinstance(tensor, torch.Tensor) else tensor
                for name, tensor in value.items()
            }
        else:
            moved[key] = value
    return moved


def freeze_inactive_pretrain_branches(model: torch.nn.Module) -> int:
    """Freeze input branches that the grouped pretraining path never calls."""
    frozen_parameters = 0
    inactive_modules = (
        (getattr(model, "spectra_encoder", None), ("adduct_embed", "mode_embed", "energy_mlp", "cond_proj")),
        # Grouped pretraining always provides SMILES strings to the molecular
        # Transformer; its floating-point fingerprint fallback is not on-path.
        (getattr(model, "molecule_encoder", None), ("fp_fallback",)),
    )
    for parent_module, module_names in inactive_modules:
        for module_name in module_names:
            inactive_module = getattr(parent_module, module_name, None)
            if isinstance(inactive_module, torch.nn.Module):
                for parameter in inactive_module.parameters():
                    if parameter.requires_grad:
                        parameter.requires_grad_(False)
                        frozen_parameters += parameter.numel()
    return frozen_parameters


def scale_ddp_loss_sums(
    loss_sums: dict[str, torch.Tensor],
    loss_counts: dict[str, torch.Tensor],
    loss_weights: dict[str, float],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Scale local loss sums so DDP's gradient average equals each global mean."""
    names = sorted(loss_sums)
    counts = torch.stack([
        torch.as_tensor(loss_counts[name], dtype=torch.int64, device=device).reshape(())
        for name in names
    ])
    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if distributed else 1
    if distributed:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    total_loss = torch.zeros((), device=device)
    global_counts = {}
    for index, name in enumerate(names):
        global_count = counts[index]
        global_counts[name] = global_count
        denominator = global_count.to(dtype=torch.float32)
        scaled_sum = torch.where(
            denominator > 0,
            loss_sums[name] * (world_size / denominator.clamp_min(1.0)),
            loss_sums[name] * 0.0,
        )
        total_loss = total_loss + loss_weights.get(name.replace("loss_", ""), 1.0) * scaled_sum
    return total_loss, global_counts


def compute_cross_energy_metrics(
    z_S1: torch.Tensor,
    z_S2: torch.Tensor,
    inchikeys: list[str] | None = None,
    tanimoto_mat: torch.Tensor | None = None,
) -> dict[str, float]:
    """Legacy S1/S2 helper; the active grouped evaluator does not call this function."""
    del inchikeys, tanimoto_mat
    if z_S1.shape != z_S2.shape or z_S1.shape[0] == 0:
        return {"cross_energy_pos_cos": 0.0, "cross_energy_pair_count": 0.0}
    pair_cosine = F.cosine_similarity(z_S1, z_S2, dim=-1)
    return {
        "cross_energy_pos_cos": float(pair_cosine.mean().item()),
        "cross_energy_pair_count": float(pair_cosine.numel()),
    }


def compute_adduct_clustering_metrics(
    z_S: torch.Tensor,
    adduct_ids: torch.Tensor,
    molecule_keys_per_spectrum: list[str],
    k_neighbors: int = 5,
    show_progress: bool = False,
) -> dict[str, float]:
    """Evaluate same-molecule adduct consistency, excluding unknown adduct labels."""
    N = z_S.shape[0]
    if len(adduct_ids) != N or len(molecule_keys_per_spectrum) != N:
        raise ValueError("加合评测要求每张谱图都有对应的加合标签和 InChIKey。")

    adduct_cpu = adduct_ids.detach().cpu().tolist()
    by_molecule: dict[str, list[int]] = {}
    known_spectra = 0
    for index, (molecule_key, adduct_id) in enumerate(zip(molecule_keys_per_spectrum, adduct_cpu)):
        if adduct_id == UNK_ADDUCT_ID:
            continue
        known_spectra += 1
        by_molecule.setdefault(molecule_key, []).append(index)

    intra_sum = inter_sum = 0.0
    intra_count = inter_count = 0
    correct = knn_count = 0
    molecule_groups = tqdm(
        by_molecule.items(),
        total=len(by_molecule),
        desc="评测指标 同分子加合一致性",
        unit="分子",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
        disable=not show_progress,
    )
    for _, indices in molecule_groups:
        if len(indices) < 2:
            continue
        index_tensor = torch.as_tensor(indices, dtype=torch.long, device=z_S.device)
        group_adducts = adduct_ids[index_tensor]
        similarities = F.normalize(z_S[index_tensor].float(), dim=-1)
        similarities = similarities @ similarities.T
        upper = torch.triu(torch.ones_like(similarities, dtype=torch.bool), diagonal=1)
        same_adduct = group_adducts[:, None] == group_adducts[None, :]
        same_pairs = upper & same_adduct
        different_pairs = upper & ~same_adduct
        if same_pairs.any():
            intra_sum += float(similarities[same_pairs].sum().item())
            intra_count += int(same_pairs.sum().item())
        if different_pairs.any():
            inter_sum += float(similarities[different_pairs].sum().item())
            inter_count += int(different_pairs.sum().item())

        if group_adducts.unique().numel() < 2:
            continue
        neighbor_count = min(k_neighbors, len(indices) - 1)
        similarities.fill_diagonal_(-torch.inf)
        neighbors = similarities.topk(neighbor_count, dim=-1).indices
        neighbor_adducts = group_adducts[neighbors]
        correct += int((neighbor_adducts.mode(dim=-1).values == group_adducts).sum().item())
        knn_count += len(indices)

    intra_sim = intra_sum / intra_count if intra_count else 0.0
    inter_sim = inter_sum / inter_count if inter_count else 0.0
    cluster_ratio = (
        (intra_sim + 1.0 + 1e-6) / (inter_sim + 1.0 + 1e-6)
        if intra_count and inter_count else 0.0
    )
    knn_acc = correct / knn_count * 100.0 if knn_count else 0.0

    return {
        "adduct_intra_cos": float(intra_sim),
        "adduct_inter_cos": float(inter_sim),
        "adduct_cluster_ratio": float(cluster_ratio),
        "adduct_cluster_gap": float(intra_sim - inter_sim) if intra_count and inter_count else 0.0,
        "adduct_knn_acc": float(knn_acc),
        "adduct_intra_pair_count": float(intra_count),
        "adduct_inter_pair_count": float(inter_count),
        "adduct_knn_coverage": float(knn_count / max(known_spectra, 1) * 100.0),
        "adduct_known_coverage": float(known_spectra / max(N, 1) * 100.0),
    }


def compute_tanimoto_alignment_metrics(
    z_S: torch.Tensor,
    z_M: torch.Tensor,
    molecule_fp: torch.Tensor,
    max_pairs: int = 1_000_000,
    seed: int = 42,
    show_progress: bool = False,
) -> dict[str, float]:
    """Compare chemical alignment on all pairs when small, else a fixed-seed sample."""
    molecule_count = min(z_S.shape[0], z_M.shape[0], molecule_fp.shape[0])
    if molecule_count == 0:
        return {"fp_align_spearman": 0.0, "fp_align_pearson": 0.0, "fp_align_mae": 0.0, "fp_align_pairs": 0.0}

    # Directed, non-self molecule pairs preserve both cross-tower directions
    # while preventing identical self-pairs from inflating the alignment score.
    total_pairs = molecule_count * max(molecule_count - 1, 0)
    if total_pairs == 0:
        return {"fp_align_spearman": 0.0, "fp_align_pearson": 0.0, "fp_align_mae": 0.0, "fp_align_pairs": 0.0}
    pair_count = min(total_pairs, max_pairs)
    if total_pairs <= max_pairs:
        flat_indices = np.arange(total_pairs, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        flat_indices = rng.choice(total_pairs, size=pair_count, replace=False)
    left_indices = flat_indices // (molecule_count - 1)
    right_offsets = flat_indices % (molecule_count - 1)
    right_indices = right_offsets + (right_offsets >= left_indices)

    z_s_np = z_S[:molecule_count].detach().cpu()
    z_m_np = z_M[:molecule_count].detach().cpu()
    fingerprint_bits = (molecule_fp[:molecule_count, :2048].detach().cpu().numpy() > 0.5).astype(np.uint8)
    predicted = np.empty(pair_count, dtype=np.float32)
    target = np.empty(pair_count, dtype=np.float32)
    pair_starts = range(0, pair_count, 4096)
    pair_progress = tqdm(
        pair_starts,
        total=math.ceil(pair_count / 4096),
        desc="评测指标 指纹对齐",
        unit="块",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
        disable=not show_progress,
    )
    for start in pair_progress:
        stop = min(start + 4096, pair_count)
        left = left_indices[start:stop]
        right = right_indices[start:stop]
        predicted[start:stop] = (z_s_np[left] * z_m_np[right]).sum(dim=-1).numpy()
        left_bits = fingerprint_bits[left]
        right_bits = fingerprint_bits[right]
        intersection = np.einsum("ij,ij->i", left_bits, right_bits, dtype=np.int32)
        left_count = left_bits.sum(axis=-1, dtype=np.int32)
        right_count = right_bits.sum(axis=-1, dtype=np.int32)
        union = left_count + right_count - intersection
        target[start:stop] = intersection / np.maximum(union, 1)

    p_corr, s_corr = compute_pearson_spearman(predicted, target)
    mae = float(np.mean(np.abs(predicted - target)))

    return {
        "fp_align_spearman": float(s_corr),
        "fp_align_pearson": float(p_corr),
        "fp_align_mae": float(mae),
        "fp_align_pairs": float(pair_count),
    }


# =============================================================================
# 验证集全量评测
# =============================================================================

@torch.no_grad()
def evaluate(
    model: PretrainSpectraDualTower,
    val_loader: DataLoader,
    device: torch.device,
    loss_weights: dict[str, float],
    max_eval_samples: int | None = None,
    desc: str = "全量评测",
    split_name: str = "validation",
) -> dict[str, float]:
    """Evaluate complete molecule groups; optional cap is reserved for debug runs."""
    model.eval()
    eval_loss_sums: dict[str, float] = {}
    eval_loss_counts: dict[str, float] = {}
    z_s_all: list[torch.Tensor] = []
    z_group_all: list[torch.Tensor] = []
    z_m_all: list[torch.Tensor] = []
    z_adduct_all: list[torch.Tensor] = []
    adduct_ids_all: list[torch.Tensor] = []
    molecule_fp_all: list[torch.Tensor] = []
    spectrum_keys: list[str] = []
    molecule_keys: list[str] = []
    energy_signatures: list[str] = []
    energy_valid_all: list[torch.Tensor] = []
    evaluated_molecules = 0
    adduct_targets: list[int] = []
    adduct_predictions: list[int] = []
    mode_targets: list[int] = []
    mode_predictions: list[int] = []
    energy_regime_targets: list[int] = []
    energy_regime_predictions: list[int] = []
    energy_abs_errors: list[float] = []
    energy_ev_abs_errors: list[float] = []
    energy_ev_squared_errors: list[float] = []
    energy_nce_abs_errors: list[float] = []
    energy_nce_squared_errors: list[float] = []
    mass_abs_errors: list[float] = []
    maccs_cosines: list[float] = []
    maccs_tp = torch.zeros(166, dtype=torch.int64)
    maccs_fp = torch.zeros(166, dtype=torch.int64)
    maccs_fn = torch.zeros(166, dtype=torch.int64)
    maccs_hamming_correct = 0
    maccs_exact_match = 0
    maccs_spectrum_count = 0

    eval_pbar = tqdm(
        val_loader,
        desc=f">> {desc}",
        unit="batch",
        position=0,
        dynamic_ncols=True,
        leave=False,
        mininterval=1.0,
    )
    for batch in eval_pbar:
        if max_eval_samples is not None and evaluated_molecules >= max_eval_samples:
            break
        batch_gpu = _move_batch_to_device(batch, device)
        out = model(batch_gpu, compute_loss=True)
        for name, value in out.get("loss_sums", {}).items():
            eval_loss_sums[name] = eval_loss_sums.get(name, 0.0) + float(value.detach().item())
            count = out.get("loss_counts", {}).get(name)
            eval_loss_counts[name] = eval_loss_counts.get(name, 0.0) + (float(count.item()) if count is not None else 0.0)

        evaluated_molecules += len(batch["inchikeys"])
        z_s_all.append(out["z_S"].detach().cpu())
        z_group_all.append(out["z_group"].detach().cpu())
        z_m_all.append(out["z_M"].detach().cpu())
        z_adduct_all.append(out["z_adduct"].detach().cpu())
        adduct_ids_all.append(batch_gpu["conditions1"]["adduct_id"].detach().cpu())
        molecule_fp_all.append(batch_gpu["molecule_fp"].detach().cpu())
        molecule_keys.extend(batch["inchikeys"])
        spectrum_keys.extend(batch["spectrum_inchikeys"])
        energy_signatures.extend(batch["energy_signatures"])
        energy_valid_all.append(batch_gpu["conditions1"]["energy_valid"].detach().cpu())

        conditions = batch_gpu["conditions1"]
        adduct_target = conditions["adduct_id"]
        adduct_prediction = out["pred_adduct"].argmax(dim=-1)
        adduct_targets.extend(adduct_target.detach().cpu().tolist())
        adduct_predictions.extend(adduct_prediction.detach().cpu().tolist())

        valid_mode = conditions["ion_mode"] < 2
        if valid_mode.any():
            mode_targets.extend(conditions["ion_mode"][valid_mode].detach().cpu().tolist())
            mode_predictions.extend(out["pred_mode"][valid_mode].argmax(dim=-1).detach().cpu().tolist())

        valid_energy = conditions["energy_valid"]
        if valid_energy.any():
            regime_target = conditions["energy_regime"][valid_energy]
            regime_prediction = out["pred_energy_regime"][valid_energy].argmax(dim=-1)
            energy_regime_targets.extend(regime_target.detach().cpu().tolist())
            energy_regime_predictions.extend(regime_prediction.detach().cpu().tolist())
            predicted_energy_norm = out["pred_energy_val"][valid_energy].float().clamp(0.0, 1.0 - 1e-6)
            target_energy_norm = conditions["energy_norm"][valid_energy].float().clamp(0.0, 1.0 - 1e-6)
            energy_flags = conditions["energy_flag"][valid_energy]
            energy_abs_errors.extend((predicted_energy_norm - target_energy_norm).abs().cpu().tolist())
            ev_mask = energy_flags == ENERGY_FLAG_EV
            if ev_mask.any():
                ev_predicted = EV_NORMALIZATION_SCALE * predicted_energy_norm[ev_mask] / (1.0 - predicted_energy_norm[ev_mask])
                ev_target = EV_NORMALIZATION_SCALE * target_energy_norm[ev_mask] / (1.0 - target_energy_norm[ev_mask])
                ev_errors = (ev_predicted - ev_target).abs()
                energy_ev_abs_errors.extend(ev_errors.cpu().tolist())
                energy_ev_squared_errors.extend(ev_errors.square().cpu().tolist())
            nce_mask = energy_flags == ENERGY_FLAG_NCE
            if nce_mask.any():
                nce_predicted = NCE_NORMALIZATION_SCALE * predicted_energy_norm[nce_mask] / (1.0 - predicted_energy_norm[nce_mask])
                nce_target = NCE_NORMALIZATION_SCALE * target_energy_norm[nce_mask] / (1.0 - target_energy_norm[nce_mask])
                nce_errors = (nce_predicted - nce_target).abs()
                energy_nce_abs_errors.extend(nce_errors.cpu().tolist())
                energy_nce_squared_errors.extend(nce_errors.square().cpu().tolist())
        valid_mass = conditions["exact_mass"] > 0
        if valid_mass.any():
            mass_abs_errors.extend(
                (
                    (out["pred_exact_mass"][valid_mass] - conditions["exact_mass"][valid_mass] / 1000.0)
                    .abs() * 1000.0
                ).cpu().tolist()
            )
        spectrum_to_molecule = batch_gpu["spectrum_to_molecule"]
        target_maccs = batch_gpu["maccs_fp"][spectrum_to_molecule]
        predicted_maccs = torch.sigmoid(out["pred_maccs"]) >= 0.5
        target_maccs_binary = target_maccs >= 0.5
        maccs_tp += (predicted_maccs & target_maccs_binary).sum(dim=0).detach().cpu()
        maccs_fp += (predicted_maccs & ~target_maccs_binary).sum(dim=0).detach().cpu()
        maccs_fn += (~predicted_maccs & target_maccs_binary).sum(dim=0).detach().cpu()
        maccs_hamming_correct += int((predicted_maccs == target_maccs_binary).sum().item())
        maccs_exact_match += int((predicted_maccs == target_maccs_binary).all(dim=-1).sum().item())
        maccs_spectrum_count += int(target_maccs_binary.shape[0])
        maccs_cosines.extend(
            F.cosine_similarity(torch.sigmoid(out["pred_maccs"]), target_maccs, dim=-1)
            .cpu().tolist()
        )
        eval_pbar.set_postfix(
            molecules=evaluated_molecules,
            spectra=len(spectrum_keys),
        )
    eval_pbar.close()

    eval_loss_means = {
        name: total / eval_loss_counts[name]
        for name, total in eval_loss_sums.items()
        if eval_loss_counts.get(name, 0.0) > 0.0
    }
    split_prefix = "test" if split_name == "test" else "val"
    eval_loss_key = f"{split_prefix}_loss"
    summary: dict[str, float] = {
        eval_loss_key: float(sum(
            loss_weights.get(name.replace("loss_", ""), 1.0) * value
            for name, value in eval_loss_means.items()
        )),
        "loss_spec_msm": float(eval_loss_means.get("loss_spec_msm", 0.0)),
        "loss_mol_mmm": float(eval_loss_means.get("loss_mol_mmm", 0.0)),
        "acc_adduct": 0.0,
        "acc_energy_regime": 0.0,
        "mae_energy_norm": float(np.mean(energy_abs_errors)) if energy_abs_errors else 0.0,
        "rmse_energy_norm": float(np.sqrt(np.mean(np.square(energy_abs_errors)))) if energy_abs_errors else 0.0,
        "mae_energy_ev": float(np.mean(energy_ev_abs_errors)) if energy_ev_abs_errors else 0.0,
        "rmse_energy_ev": float(np.sqrt(np.mean(energy_ev_squared_errors))) if energy_ev_squared_errors else 0.0,
        "mae_energy_nce": float(np.mean(energy_nce_abs_errors)) if energy_nce_abs_errors else 0.0,
        "rmse_energy_nce": float(np.sqrt(np.mean(energy_nce_squared_errors))) if energy_nce_squared_errors else 0.0,
        "mae_exact_mass_da": float(np.mean(mass_abs_errors)) if mass_abs_errors else 0.0,
        "rmse_exact_mass_da": float(np.sqrt(np.mean(np.square(mass_abs_errors)))) if mass_abs_errors else 0.0,
        "maccs_cosine_sim": float(np.mean(maccs_cosines)) if maccs_cosines else 0.0,
        "maccs_micro_f1": float(2 * maccs_tp.sum() / max(int(2 * maccs_tp.sum() + maccs_fp.sum() + maccs_fn.sum()), 1) * 100.0),
        "maccs_macro_f1": float((2 * maccs_tp / (2 * maccs_tp + maccs_fp + maccs_fn).clamp_min(1)).float().mean().item() * 100.0),
        "maccs_hamming_accuracy": float(maccs_hamming_correct / max(maccs_spectrum_count * 166, 1) * 100.0),
        "maccs_exact_match": float(maccs_exact_match / max(maccs_spectrum_count, 1) * 100.0),
        "num_eval_molecules": float(len(molecule_keys)),
        "num_eval_spectra": float(len(spectrum_keys)),
        "energy_valid_coverage": float(len(energy_signatures) - energy_signatures.count("unknown")) / max(len(spectrum_keys), 1) * 100.0,
        "ion_mode_valid_coverage": float(len(mode_targets) / max(len(spectrum_keys), 1) * 100.0),
        "adduct_known_coverage": float(sum(value != UNK_ADDUCT_ID for value in adduct_targets) / max(len(adduct_targets), 1) * 100.0),
        "exact_mass_coverage": float(len(mass_abs_errors) / max(len(spectrum_keys), 1) * 100.0),
    }
    summary.update(compute_classification_metrics(adduct_targets, adduct_predictions, "adduct"))
    known_adduct_pairs = [
        (target, prediction)
        for target, prediction in zip(adduct_targets, adduct_predictions)
        if target != UNK_ADDUCT_ID
    ]
    summary.update(compute_classification_metrics(
        [pair[0] for pair in known_adduct_pairs],
        [pair[1] for pair in known_adduct_pairs],
        "adduct_known",
    ))
    unknown_targets = [
        (target, prediction)
        for target, prediction in zip(adduct_targets, adduct_predictions)
        if target == UNK_ADDUCT_ID
    ]
    summary["acc_adduct_unknown"] = float(
        np.mean([target == prediction for target, prediction in unknown_targets]) * 100.0
    ) if unknown_targets else 0.0
    summary.update(compute_classification_metrics(mode_targets, mode_predictions, "ion_mode"))
    summary.update(compute_classification_metrics(
        energy_regime_targets, energy_regime_predictions, "energy_regime"
    ))
    for name, value in eval_loss_means.items():
        summary[f"{split_prefix}_component_{name.removeprefix('loss_')}"] = float(value)
    if not molecule_keys:
        return summary

    z_s = torch.cat(z_s_all, dim=0)
    z_group = torch.cat(z_group_all, dim=0)
    z_m = torch.cat(z_m_all, dim=0)
    z_adduct = torch.cat(z_adduct_all, dim=0)
    adduct_ids = torch.cat(adduct_ids_all, dim=0)
    molecule_fp = torch.cat(molecule_fp_all, dim=0)
    energy_valid = torch.cat(energy_valid_all, dim=0)

    # Evaluation embeddings are small compared with model activations. Keep the
    # exact metrics unchanged, but run their pairwise/chunked math on the active
    # accelerator so the CPU does not appear idle for a long time after the
    # validation batch bar reaches 100%.
    metric_device = device if device.type == "cuda" else z_s.device
    z_s_metric = z_s.to(device=metric_device, dtype=torch.float32)
    z_group_metric = z_group.to(device=metric_device, dtype=torch.float32)
    z_m_metric = z_m.to(device=metric_device, dtype=torch.float32)
    z_adduct_metric = z_adduct.to(device=metric_device, dtype=torch.float32)
    adduct_ids_metric = adduct_ids.to(metric_device)
    molecule_fp_metric = molecule_fp.to(metric_device)
    energy_valid_metric = energy_valid.to(metric_device)

    summary.update(compute_grouped_retrieval_metrics(
        z_s_metric, z_m_metric, z_group_metric, spectrum_keys, molecule_keys, show_progress=True
    ))
    summary.update(
        compute_intra_molecule_energy_metrics(
            z_s_metric, spectrum_keys, energy_signatures, energy_valid_metric, show_progress=True
        )
    )
    summary.update(compute_intra_molecule_spectrum_metrics(
        z_s_metric, spectrum_keys, molecule_keys, show_progress=True
    ))
    summary["mean_spectra_per_molecule"] = float(len(spectrum_keys) / max(len(molecule_keys), 1))
    summary.update(compute_adduct_clustering_metrics(
        z_adduct_metric, adduct_ids_metric, spectrum_keys, show_progress=True
    ))
    summary.update(compute_tanimoto_alignment_metrics(
        z_group_metric, z_m_metric, molecule_fp_metric, show_progress=True
    ))
    return summary

# =============================================================================
# 独立实验专属日志记录器
# =============================================================================

class ExperimentLogger:
    """每个独立小实验与消融模式的专属日志记录器。

    功能：
    1. 同步将所有关键信息输出到控制台并持久化到 train.log，自动添加时间戳；
    2. 将每轮 (Epoch) 损失与 15+ 维细粒度验证指标记录至 metrics_history.csv；
    3. 保留最优指标并保存 eval_metrics.json。
    """
    def __init__(self, session_root: str, output_dir: str, mode_title: str, is_main: bool = True):
        self.session_root = session_root
        self.output_dir = output_dir
        self.mode_title = mode_title
        self.is_main = is_main
        if not self.is_main:
            return

        os.makedirs(session_root, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)
        self.master_log_file = os.path.join(session_root, "train.log")
        self.spectra_log_file = os.path.join(output_dir, "spectra_encoder_train.log")
        self.molecule_log_file = os.path.join(output_dir, "molecule_encoder_train.log")
        self.dual_tower_log_file = os.path.join(output_dir, "dual_tower_train.log")
        self.csv_file = os.path.join(output_dir, "metrics_history.csv")
        self.csv_header_written = os.path.exists(self.csv_file)

        with open(self.master_log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 85}\n")
            f.write(f"实验启动时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"实验名称/模式: {mode_title}\n")
            f.write(f"子实验目录: {os.path.abspath(output_dir)}\n")
            f.write(f"{'=' * 85}\n")
        for log_path, heading in (
            (self.spectra_log_file, "Spectrum encoder and spectrum-side auxiliary losses"),
            (self.molecule_log_file, "Molecule encoder self-supervised losses"),
            (self.dual_tower_log_file, "Dual-tower alignment losses"),
        ):
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n{heading} | {mode_title}\n")

    def info(self, msg: str, echo_console: bool = True) -> None:
        """输出并持久化日志行到最外层总日志 train.log"""
        if not self.is_main:
            return
        if echo_console:
            print(msg)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.master_log_file, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {msg}\n")

    def log_epoch_csv(self, epoch: int, train_loss: float, metrics: dict[str, float]) -> None:
        """记录每轮指标到 metrics_history.csv"""
        if not self.is_main:
            return
        row: dict[str, int | float] = {"epoch": epoch, "train_loss": round(train_loss, 6)}
        row.update({
            key: round(float(value), 6)
            for key, value in metrics.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        })
        existing_fields: list[str] | None = None
        existing_rows: list[dict[str, str]] = []
        if self.csv_header_written:
            try:
                with open(self.csv_file, "r", newline="", encoding="utf-8") as source:
                    reader = csv.DictReader(source)
                    existing_fields = reader.fieldnames
                    if existing_fields:
                        existing_rows = list(reader)
            except OSError:
                existing_fields = None
            if not existing_fields:
                self.csv_header_written = False
        fieldnames = existing_fields or list(row.keys())
        added_fields = [field for field in row if field not in fieldnames]
        if existing_fields and added_fields:
            # Resume old runs without silently dropping newly added metrics.
            fieldnames = [*existing_fields, *added_fields]
            with open(self.csv_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(existing_rows)
        with open(self.csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not self.csv_header_written:
                writer.writeheader()
                self.csv_header_written = True
            writer.writerow({field: row.get(field, "") for field in fieldnames})

    def log_encoder_epoch(self, epoch: int, losses: dict[str, float], metrics: dict[str, float]) -> None:
        if not self.is_main:
            return
        groups = {
            self.spectra_log_file: {
                "loss_spec_msm", "loss_adduct", "loss_mode", "loss_energy_regime",
                "loss_energy_val", "loss_mass", "loss_maccs", "loss_adduct_supcon",
            },
            self.molecule_log_file: {"loss_mol_mmm", "loss_mol_mass"},
            self.dual_tower_log_file: {"loss_clip", "loss_cross_cond", "loss_fp_soft", "total_loss"},
        }
        for log_path, keys in groups.items():
            values = {key: losses.get(key, 0.0) for key in sorted(keys)}
            if "total_loss" in keys:
                values["total_loss"] = losses.get("total_loss", 0.0)
            values["val_loss"] = metrics.get("val_loss", 0.0)
            values["recall_s2m@1"] = metrics.get("recall_s2m@1", 0.0)
            values["mrr_s2m"] = metrics.get("mrr_s2m", 0.0)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"epoch={epoch:03d} " + " ".join(f"{key}={value:.6f}" for key, value in values.items()) + "\n")


# =============================================================================
# 主训练脚本
# =============================================================================

def build_ablation_experiments(
    groups: list[str],
    arch_modes: list[int] | None,
    hyperparameter_types: list[str] | None,
    dims: list[int],
    spec_depths: list[int],
    mol_depths: list[int],
    aux_loss_ablations: list[str] | None,
    dim_default: int,
    spec_layers_default: int,
    mol_layers_default: int,
    exp_type_names: dict[int, str],
    mode_descs: dict[int, str],
    skip_arch_ablations: bool = False,
) -> list[dict[str, Any]]:
    """Build a selectable experiment matrix while sharing the Exp 6 reference run."""
    experiments: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_experiment(
        exp_type: str,
        title: str,
        *,
        ablation_mode: int = 6,
        hidden_dim: int = dim_default,
        spec_layers: int = spec_layers_default,
        mol_layers: int = mol_layers_default,
        loss_weight_overrides: dict[str, float] | None = None,
    ) -> None:
        if exp_type in seen:
            return
        seen.add(exp_type)
        experiments.append({
            "ablation_mode": ablation_mode,
            "hidden_dim": hidden_dim,
            "spec_layers": spec_layers,
            "mol_layers": mol_layers,
            "exp_type": exp_type,
            "title": title,
            "loss_weight_overrides": loss_weight_overrides or {},
        })

    if "architecture" in groups:
        modes = [6] if skip_arch_ablations else (arch_modes or [1, 2, 3, 4, 5, 6])
        for mode in modes:
            add_experiment(
                exp_type_names[mode], mode_descs[mode], ablation_mode=mode,
            )

    if "hyperparameter" in groups:
        # Hyperparameter comparisons always include the unmodified Exp 6 reference.
        add_experiment(exp_type_names[6], mode_descs[6])
        hp_types = set(
            ["dim", "spec_depth", "mol_depth"]
            if hyperparameter_types is None else hyperparameter_types
        )
        for dim in dims if "dim" in hp_types else []:
            if dim != dim_default:
                add_experiment(
                    f"dim_{dim}",
                    f"【维度消融】输出表征向量 {dim} 维 (Full Ours {spec_layers_default}L+{mol_layers_default}L)",
                    hidden_dim=dim,
                )
        for layers in spec_depths if "spec_depth" in hp_types else []:
            if layers != spec_layers_default:
                add_experiment(
                    f"spec_depth_{layers}L",
                    f"【谱图深度消融】谱图 Transformer {layers} 层 (Spec {layers}L + Mol {mol_layers_default}L, {dim_default}维)",
                    spec_layers=layers,
                )
        for layers in mol_depths if "mol_depth" in hp_types else []:
            if layers != mol_layers_default:
                add_experiment(
                    f"mol_depth_{layers}L",
                    f"【分子深度消融】分子 Transformer {layers} 层 (Spec {spec_layers_default}L + Mol {layers}L, {dim_default}维)",
                    mol_layers=layers,
                )

    if "auxiliary" in groups:
        # The full-loss baseline is shared with the architecture/hyperparameter groups.
        add_experiment(exp_type_names[6], mode_descs[6])
        aux_variants = {
            "no_adduct_family": (
                "【条件损失消融】关闭加合家族 (加合/极性预测 + 同加合一致性)",
                {"adduct": 0.0, "mode": 0.0, "adduct_supcon": 0.0},
            ),
            "no_energy_family": (
                "【条件损失消融】关闭能量家族 (能量分级/回归 + 跨能量一致性)",
                {"energy_regime": 0.0, "energy_val": 0.0, "cross_cond": 0.0},
            ),
            "no_condition_families": (
                "【条件损失消融】同时关闭加合家族与能量家族",
                {
                    "adduct": 0.0,
                    "mode": 0.0,
                    "adduct_supcon": 0.0,
                    "energy_regime": 0.0,
                    "energy_val": 0.0,
                    "cross_cond": 0.0,
                },
            ),
        }
        aliases = {
            "no_adduct_aux": "no_adduct_family",
            "no_energy_aux": "no_energy_family",
            "no_auxiliary": "no_condition_families",
        }
        for requested_variant in aux_loss_ablations or list(aux_variants):
            variant = aliases.get(requested_variant, requested_variant)
            if variant not in aux_variants:
                raise ValueError(f"未知的条件损失消融名称：{requested_variant}")
            title, overrides = aux_variants[variant]
            add_experiment(
                f"aux_{variant}", title,
                loss_weight_overrides=overrides,
            )

    return experiments


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="全局谱表征多任务预训练 (Global Spectra Pretraining)")
    parser.add_argument("--config", type=str, default="configs/pretrain_global_spectra.yaml", help="配置文件路径")
    parser.add_argument("--ablation", type=int, choices=[1, 2, 3, 4, 5, 6], default=None,
                        help="消融模式: 1(BaseSpec+MorganFP), 2(MaskSpec+MorganFP), 3(BaseSpec+MaskMol), 4(MaskSpec+MaskMol NoAux), 5(BaseSpec+MaskMol MorganAux), 6(Full Ours)")
    parser.add_argument("--dim", type=int, choices=[128, 256, 512, 768], default=None, help="覆盖隐藏表征维度 (128, 256, 512, 768)")
    parser.add_argument("--mol-depth", type=int, choices=[2, 4, 6, 8], default=None, help="覆盖分子 Transformer 层数 (2, 4, 6, 8)")
    parser.add_argument("--spec-depth", type=int, choices=[2, 4, 6, 8], default=None, help="覆盖谱图 Transformer 层数 (2, 4, 6, 8)")
    parser.add_argument("--dim-ablation", action="store_true", help="一键启动输出表征维度消融矩阵 (测试 128, 256, 512, 768 维)")
    parser.add_argument("--mol-depth-ablation", action="store_true", help="一键启动分子 Transformer 深度消融矩阵 (测试 2, 4, 6, 8 层)")
    parser.add_argument("--spec-depth-ablation", "--depth-ablation", dest="spec_depth_ablation", action="store_true", help="一键启动谱图 Transformer 深度消融矩阵 (测试 2, 4, 6, 8 层)")
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8], help="深度消融待测试层数列表 (默认: 2 4 6 8)")
    parser.add_argument("--dims", type=int, nargs="+", default=[128, 256, 512, 768], help="维度消融待测试列表 (默认: 128 256 512 768)")
    parser.add_argument("--spec-depths", type=int, nargs="+", default=[2, 4, 6, 8], help="谱图 Transformer 深度消融待测试列表 (默认: 2 4 6 8)")
    parser.add_argument("--mol-depths", type=int, nargs="+", default=[2, 4, 6, 8], help="分子 Transformer 深度消融待测试列表 (默认: 2 4 6 8)")
    parser.add_argument("--skip-arch-ablations", "--skip-arch", action="store_true",
                        help="架构类别中跳过 Exp 1~5，仅保留 Exp 6 完整方案作为基线；其他已选类别仍照常执行")
    parser.add_argument("--all-ablations", "--full-matrix", action="store_true",
                        help="运行三类消融的完整矩阵：架构、超参数和辅助损失；可与 --ablation-groups 一起用于筛选类别")
    parser.add_argument("--ablation-groups", nargs="+", choices=["architecture", "hyperparameter", "auxiliary"], default=None,
                        help="选择消融类别，可多选：architecture / hyperparameter / auxiliary")
    parser.add_argument("--arch-modes", nargs="+", type=int, choices=[1, 2, 3, 4, 5, 6], default=None,
                        help="架构消融中要跑的 Exp 编号子集；不指定时跑 1~6")
    parser.add_argument("--hyperparameter-types", nargs="+", choices=["dim", "spec_depth", "mol_depth"], default=None,
                        help="超参数消融轴的子集；不指定时测试维度、谱图层数和分子层数")
    parser.add_argument(
        "--aux-loss-ablations",
        nargs="+",
        choices=[
            "no_adduct_family", "no_energy_family", "no_condition_families",
            "no_adduct_aux", "no_energy_aux", "no_auxiliary",
        ],
        default=None,
        help="条件损失族消融：关闭加合/极性预测及同加合一致性、关闭能量预测及跨能量一致性、或两族都关闭；默认三项全跑。旧名称 no_adduct_aux/no_energy_aux/no_auxiliary 仍可用。",
    )
    parser.add_argument("--debug", action="store_true", help="启用调试模式 (少量数据快速试跑)")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖每批分子组数；组内每张谱图都会进入模型")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数 (建议 15~20 轮)")
    parser.add_argument("--lr", type=float, default=None, help="覆盖初始/最高峰值学习率 (默认从 config 读取或 5e-4)")
    parser.add_argument("--min-lr", type=float, default=None, help="覆盖最低学习率 (默认从 config 读取或 3e-5)")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="步级预热阶段占总步数比例 (默认 0.05，即前 5%% 步数快速升温)")
    parser.add_argument("--scheduler", type=str, choices=["cosine", "onecycle", "linear"], default="cosine",
                        help="学习率动态调度策略: cosine (余弦退火), onecycle (单周期大步探索后退火), linear (线性退火)")
    parser.add_argument("--patience", type=int, default=None, help="早停容忍轮数 (默认从 config 读取或 5)")
    parser.add_argument("--device", type=str, default=None, help="指定设备 (cuda 或 cpu)")
    parser.add_argument("--all-spectra", action="store_true", help="兼容旧参数；当前使用配置指定的 train/validation/test 划分")
    parser.add_argument("--use-subsets", action="store_true", help="兼容旧参数；当前使用配置指定的 train/validation/test 划分")
    parser.add_argument("--max-records", type=int, default=None, help="最大抽样加载谱图记录数 (用于快速小规模测试)")
    parser.add_argument("--exp-name", type=str, default=None, help="自定义小实验名称 (创建专属子文件夹并输出独立日志)")
    parser.add_argument("--save-every-epoch", type=int, default=None, help="每隔多少轮保存一次模型检查点与细粒度评测 (默认 2)")
    parser.add_argument("--num-layers", type=int, default=None, help="覆盖双塔 Transformer 默认层数 (默认读取 config: 4)")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="指定统一总输出文件夹路径 (默认: checkpoints/pretrain_global_spectra)")
    parser.add_argument("--resume", nargs="?", const="auto", default=None,
                        help="启用断点续训。可指定已存在的检查点目录 (例如 checkpoints/pretrain_global_spectra_xxx)；若仅指定 --resume 则自动寻找最新的检查点目录。支持跳过已跑完的实验，并对被中断的实验无缝从上次的 Epoch 继续。")
    parser.add_argument("--no-depth", action="store_true", help="跳过谱图/分子编码器深度这两组超参数消融")
    parser.add_argument("--overwrite", action="store_true", help="若目录已存在，强制覆盖旧实验")
    args = parser.parse_args()

    # 1. 加载配置与命令行覆盖
    cfg = OmegaConf.load(args.config)
    if args.save_every_epoch is not None:
        cfg.output.save_every_epoch = args.save_every_epoch
    if args.num_layers is not None:
        cfg.model.num_layers = args.num_layers
    if args.dim is not None:
        cfg.model.hidden_dim = args.dim
    if args.mol_depth is not None:
        cfg.model.mol_layers = args.mol_depth
    if args.spec_depth is not None:
        cfg.model.spec_layers = args.spec_depth

    if args.batch_size is not None:
        cfg.train.molecules_per_batch = args.batch_size
    elif args.debug:
        cfg.train.molecules_per_batch = min(int(cfg.train.get("molecules_per_batch", 32)), 4)

    if args.epochs is not None:
        cfg.train.max_epochs = args.epochs
    elif args.debug:
        cfg.train.max_epochs = 1

    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.min_lr is not None:
        cfg.train.min_lr = args.min_lr
    if args.patience is not None:
        cfg.train.early_stop_patience = args.patience
    if args.device is not None:
        cfg.train.device = args.device

    exp_type_names = {
        1: "exp1_base_spec_morgan_fp",
        2: "exp2_mask_spec_morgan_fp",
        3: "exp3_base_spec_mask_mol",
        4: "exp4_mask_spec_mask_mol_no_aux",
        5: "exp5_base_spec_mask_mol_morgan_aux",
        6: "exp6_full_ours",
    }

    mode_descs = {
        1: "【消融 Exp 1】常规加权谱图编码器 vs Morgan 指纹编码器 (BaseSpec + MorganFP)",
        2: "【消融 Exp 2】掩码谱图 Transformer vs Morgan 指纹编码器 (MaskSpec + MorganFP)",
        3: "【消融 Exp 3】常规加权谱图编码器 vs 掩码分子 Transformer (BaseSpec + MaskMol)",
        4: "【消融 Exp 4】掩码谱图 Transformer vs 掩码分子 Transformer (MaskSpec + MaskMol NoAux)",
        5: "【消融 Exp 5】常规加权谱图编码器 vs 掩码分子 Transformer + Morgan 辅助 (BaseSpec + MaskMol MorganAux)",
        6: "【终极 Exp 6】掩码谱图 Transformer vs 掩码分子 Transformer + Morgan 辅助 (Full Ours - 完整方案)",
    }

    dim_default = int(cfg.model.hidden_dim)
    spec_l_default = int(cfg.model.get("spec_layers", cfg.model.num_layers))
    mol_l_default = int(cfg.model.get("mol_layers", cfg.model.num_layers))

    target_dims = [int(d) for d in args.dims] if args.dims else [128, 256, 512, 768]
    target_spec_depths = [int(d) for d in args.spec_depths] if args.spec_depths else [2, 4, 6, 8]
    target_mol_depths = [int(d) for d in args.mol_depths] if args.mol_depths else [2, 4, 6, 8]

    # Select one or more experiment families. The legacy individual matrix flags remain supported.
    selected_groups: list[str] = []
    if args.all_ablations or args.ablation_groups:
        selected_groups = args.ablation_groups or ["architecture", "hyperparameter", "auxiliary"]
        hp_types = args.hyperparameter_types
        if args.no_depth:
            hp_types = [t for t in (hp_types or ["dim", "spec_depth", "mol_depth"]) if t == "dim"]
        experiments = build_ablation_experiments(
            groups=selected_groups,
            arch_modes=args.arch_modes,
            hyperparameter_types=hp_types,
            dims=target_dims,
            spec_depths=target_spec_depths,
            mol_depths=target_mol_depths,
            aux_loss_ablations=args.aux_loss_ablations,
            dim_default=dim_default,
            spec_layers_default=spec_l_default,
            mol_layers_default=mol_l_default,
            exp_type_names=exp_type_names,
            mode_descs=mode_descs,
            skip_arch_ablations=args.skip_arch_ablations,
        )
        if not experiments:
            parser.error("根据当前消融选择没有生成任何实验，请检查类别及参数子集。")
    elif args.dim_ablation:
        experiments = [
            {
                "ablation_mode": 6,
                "hidden_dim": d,
                "spec_layers": spec_l_default,
                "mol_layers": mol_l_default,
                "exp_type": f"dim_{d}" if d != dim_default else "exp6_full_ours",
                "title": f"【维度消融 Exp】输出表征向量 {d} 维 (Full Ours {spec_l_default}L+{mol_l_default}L)",
            }
            for d in target_dims
        ]
    elif args.mol_depth_ablation:
        experiments = [
            {
                "ablation_mode": 6,
                "hidden_dim": dim_default,
                "spec_layers": spec_l_default,
                "mol_layers": l,
                "exp_type": f"mol_depth_{l}L" if l != mol_l_default else "exp6_full_ours",
                "title": f"【分子深度消融 Exp】分子 Transformer {l} 层 (Spec {spec_l_default}L + Mol {l}L, {dim_default}维)",
            }
            for l in target_mol_depths
        ]
    elif args.spec_depth_ablation:
        experiments = [
            {
                "ablation_mode": 6,
                "hidden_dim": dim_default,
                "spec_layers": l,
                "mol_layers": mol_l_default,
                "exp_type": f"spec_depth_{l}L" if l != spec_l_default else "exp6_full_ours",
                "title": f"【谱图深度消融 Exp】谱图 Transformer {l} 层 (Spec {l}L + Mol {mol_l_default}L, {dim_default}维)",
            }
            for l in target_spec_depths
        ]
    elif args.ablation is not None:
        tag = exp_type_names.get(args.ablation, f"mode_{args.ablation}")
        if args.dim:
            tag += f"_dim{dim_default}"
        if args.mol_depth:
            tag += f"_mol{mol_l_default}L"
        if args.spec_depth:
            tag += f"_spec{spec_l_default}L"
        experiments = [
            {
                "ablation_mode": args.ablation,
                "hidden_dim": dim_default,
                "spec_layers": spec_l_default,
                "mol_layers": mol_l_default,
                "exp_type": tag,
                "title": mode_descs.get(args.ablation, f"Mode {args.ablation}"),
            }
        ]
    else:
        # 默认模式：一键顺序执行 6 组核心架构消融 (Exp 1 ~ Exp 6)
        experiments = [
            {
                "ablation_mode": m,
                "hidden_dim": dim_default,
                "spec_layers": spec_l_default,
                "mol_layers": mol_l_default,
                "exp_type": exp_type_names[m],
                "title": mode_descs[m],
            }
            for m in [1, 2, 3, 4, 5, 6]
        ]

    # 分布式 DDP 环境检测与初始化 (支持 torchrun 多卡数据并行与单卡透明兼容)
    is_distributed = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if is_distributed:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
        visible_gpu_count = torch.cuda.device_count()
        if not torch.cuda.is_available() or visible_gpu_count < 1:
            raise RuntimeError("检测到 torchrun 多进程启动，但当前进程没有可见 CUDA GPU。")
        if local_world_size > visible_gpu_count or local_rank >= visible_gpu_count:
            raise RuntimeError(
                "DDP 进程数与当前进程可见 GPU 数不匹配："
                f"本机进程数={local_world_size}，可见 GPU 数={visible_gpu_count}，LOCAL_RANK={local_rank}。"
                "请用 CUDA_VISIBLE_DEVICES 选择要用的卡，并让 torchrun --nproc_per_node 等于可见卡数。"
            )
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = get_device(str(cfg.train.device))
    is_main_process = (rank == 0)

    # 保证分布式所有进程共享完全一致的实验批次时间戳与输出目录
    session_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if is_distributed:
        ts_list = [session_timestamp]
        dist.broadcast_object_list(ts_list, src=0)
        session_timestamp = ts_list[0]

    resume_dir = None
    if is_main_process:
        if args.resume is not None:
            if args.resume != "auto" and os.path.exists(args.resume):
                resume_dir = os.path.abspath(args.resume)
            elif args.checkpoint_dir and os.path.exists(args.checkpoint_dir):
                resume_dir = os.path.abspath(args.checkpoint_dir)
            else:
                # 自动在 checkpoints 目录下寻找最新的 pretrain 目录
                base_search = os.path.dirname(str(cfg.output.checkpoint_dir)) or "checkpoints"
                if os.path.exists(base_search):
                    candidates = [
                        os.path.join(parent, name)
                        for parent, directories, _ in os.walk(base_search)
                        for name in directories
                        if "pretrain" in name
                        and os.path.isfile(os.path.join(parent, name, "run_config.yaml"))
                    ]
                    if candidates:
                        candidates.sort(key=lambda x: os.path.getmtime(x), reverse=True)
                        resume_dir = os.path.abspath(candidates[0])

    if is_distributed:
        resume_list = [resume_dir]
        dist.broadcast_object_list(resume_list, src=0)
        resume_dir = resume_list[0]

    if resume_dir:
        session_root = resume_dir
        if is_main_process:
            master_log(f">> [断点续训模式激活] 目标会话目录锁定: {session_root}")
    elif args.checkpoint_dir:
        session_root = str(args.checkpoint_dir)
    else:
        base_dir = str(cfg.output.checkpoint_dir)
        tag = args.exp_name if args.exp_name else ("debug" if args.debug else "")
        # 历史预训练入口也使用时间戳和实际主损失权重命名，独立于当前扩散流程。
        def weight_text(value):
            return format(float(value), '.6g').replace('.', 'p').replace('-', 'm')
        weight_tag = '_'.join(f"{key}{weight_text(cfg.loss_weights.get(key, 0))}" for key in ('clip', 'cross_cond', 'adduct_supcon'))
        label = f"{session_timestamp}_pretrain_{weight_tag}"
        if tag:
            label += f"_{tag}"
        session_root = os.path.join(base_dir, label)

    if is_main_process:
        os.makedirs(session_root, exist_ok=True)
        # 备份当前运行配置 run_config.yaml
        try:
            cfg_save_path = os.path.join(session_root, "run_config.yaml")
            cfg.ablation_run = OmegaConf.create({
                "groups": selected_groups or ["legacy_single_matrix"],
                "experiments": [
                    {
                        "name": exp["exp_type"],
                        "title": exp["title"],
                        "ablation_mode": exp["ablation_mode"],
                        "hidden_dim": exp.get("hidden_dim", dim_default),
                        "spec_layers": exp.get("spec_layers", spec_l_default),
                        "mol_layers": exp.get("mol_layers", mol_l_default),
                        "loss_weight_overrides": exp.get("loss_weight_overrides", {}),
                    }
                    for exp in experiments
                ],
            })
            with open(cfg_save_path, "w", encoding="utf-8") as f:
                OmegaConf.save(config=cfg, f=f)
        except Exception:
            pass

    if is_distributed:
        dist.barrier()

    def master_log(msg: str) -> None:
        if is_main_process:
            print(msg)
            try:
                with open(os.path.join(session_root, "train.log"), "a", encoding="utf-8") as f:
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    f.write(f"[{ts}] {msg}\n")
            except Exception:
                pass

    if is_main_process:
        master_log(f"\n{'=' * 85}")
        if is_distributed:
            master_log(
                f">> DDP 使用当前可见的 {torch.cuda.device_count()} 张 GPU；"
                f"本机进程数={int(os.environ.get('LOCAL_WORLD_SIZE', world_size))}，"
                f"全局进程数={world_size}。可通过 CUDA_VISIBLE_DEVICES 选择卡号。"
            )
        if args.all_ablations or args.ablation_groups:
            group_names = {
                "architecture": "编码器结构",
                "hyperparameter": "超参数",
                "auxiliary": "辅助预测损失",
            }
            master_log(">> [分类消融流水线启动]")
            master_log(f"   - 选择类别: {[group_names[g] for g in selected_groups]}")
            master_log(f"   - 待执行实验总数: {len(experiments)} 个")
        elif args.spec_depth_ablation:
            master_log(">> [谱图 Transformer 深度消融流水线启动]")
            master_log(f"   - 待测试谱图层数序列: {[e.get('spec_layers', e.get('num_layers')) for e in experiments]}")
        elif args.dim_ablation:
            master_log(">> [输出表征向量维度消融流水线启动]")
            master_log(f"   - 待测试维度序列: {[e['hidden_dim'] for e in experiments]}")
        elif args.mol_depth_ablation:
            master_log(">> [分子 Transformer 深度消融流水线启动]")
            master_log(f"   - 待测试分子层数序列: {[e['mol_layers'] for e in experiments]}")
        elif args.ablation is not None:
            master_log(f">> [单组消融实验启动: Exp {args.ablation}]")
            master_log(f"   - 模式说明: {experiments[0]['title']}")
        else:
            master_log(">> [6 组核心架构消融流水线启动 (Exp 1 ~ Exp 6)]")
            master_log(f"   - 待执行模式序列: {[e['ablation_mode'] for e in experiments]}")
        mode_desc = f"DDP 分布式数据并行 (共 {world_size} 张 GPU 并行加速)" if is_distributed else f"单设备模式 ({device})"
        master_log(f"   - 运行计算模式: {mode_desc}")
        master_log(f"   - 实验批次时间戳: {session_timestamp}")
        master_log(f"   - 本次运行总根目录: {os.path.abspath(session_root)}")
        master_log(f"   - 总训练日志文件: {os.path.abspath(os.path.join(session_root, 'train.log'))}")
        master_log(f"{'=' * 85}\n")

    # 2. Use the supplied molecule-level train/validation/test splits directly.
    data_root = str(cfg.data.get("split_dir", "data/Processed data/NIST20_json_split_seed42"))
    if not os.path.isabs(data_root):
        data_root = os.path.join(_PROJECT_ROOT, data_root)
    train_split_path = os.path.join(data_root, str(cfg.data.get("train_file", "train.json")))
    val_split_path = os.path.join(data_root, str(cfg.data.get("validation_file", "validation.json")))
    test_split_path = os.path.join(data_root, str(cfg.data.get("test_file", "test.json")))
    sdf_path = str(cfg.data.get(
        "sdf_file", os.path.join("data", "Raw data", "NIST20 Data", "hr_msms_nist.SDF")
    ))
    if not os.path.isabs(sdf_path):
        sdf_path = os.path.join(_PROJECT_ROOT, sdf_path)
    if args.max_records is not None:
        max_records = int(args.max_records)
    elif args.debug:
        max_records = 1000
    else:
        max_records = cfg.data.get("max_records")
    missing_split_paths = [
        path for path in (train_split_path, val_split_path, test_split_path)
        if not os.path.isfile(path)
    ]
    if missing_split_paths:
        raise FileNotFoundError(
            "需要已有的分子级 train/validation/test 划分文件；缺失："
            + ", ".join(missing_split_paths)
        )

    if is_main_process:
        master_log(">> 从 train.json / validation.json / test.json 恢复 SDF 规范结构，不再二次随机划分。")
        master_log(f">> 结构数据来源：{sdf_path}")
    val_max_records = cfg.data.get("max_val_records")
    if args.debug and val_max_records is None:
        val_max_records = 200
    test_max_records = cfg.data.get("max_test_records")
    if args.debug and test_max_records is None:
        test_max_records = 200
    split_paths = {
        "train": train_split_path,
        "validation": val_split_path,
        "test": test_split_path,
    }
    split_record_limits = {
        "train": max_records,
        "validation": val_max_records,
        "test": test_max_records,
    }
    if is_distributed:
        structure_payload: list[Any] = [None, None]
        if is_main_process:
            structure_payload = list(load_split_molecule_index(
                split_paths,
                sdf_path,
                max_spectra_by_split=split_record_limits,
                show_progress=True,
            ))
        dist.broadcast_object_list(structure_payload, src=0)
        mol_dict, split_stats = structure_payload
    else:
        mol_dict, split_stats = load_split_molecule_index(
            split_paths,
            sdf_path,
            max_spectra_by_split=split_record_limits,
            show_progress=True,
        )

    train_group_count = split_stats["train"]["valid_molecules"]
    val_group_count = split_stats["validation"]["valid_molecules"]
    test_group_count = split_stats["test"]["valid_molecules"]
    if train_group_count < 1 or val_group_count < 1 or test_group_count < 1:
        raise RuntimeError(
            "train/validation/test 至少一个划分没有可用的有效分子结构："
            f"train={train_group_count}, validation={val_group_count}, test={test_group_count}。"
        )
    molecules_per_batch = int(cfg.train.get("molecules_per_batch", 32))
    train_dataset = MoleculeBatchIterableDataset(
        split_path=train_split_path,
        molecule_dict=mol_dict,
        num_molecules=train_group_count,
        max_peaks=int(cfg.data.max_peaks),
        molecules_per_batch=molecules_per_batch,
        shuffle=True,
        seed=int(cfg.data.seed),
        max_records=max_records,
        shuffle_buffer_size=int(cfg.data.get("shuffle_buffer_size", 128)),
        rank=rank if is_distributed else 0,
        world_size=world_size if is_distributed else 1,
        progress_label="训练集流式读取" if is_main_process else None,
    )
    val_dataset = MoleculeBatchIterableDataset(
        split_path=val_split_path,
        molecule_dict=mol_dict,
        num_molecules=val_group_count,
        max_peaks=int(cfg.data.max_peaks),
        molecules_per_batch=molecules_per_batch,
        shuffle=False,
        seed=int(cfg.data.seed),
        max_records=val_max_records,
        shuffle_buffer_size=1,
        rank=0,
        world_size=1,
        progress_label="验证集流式读取" if is_main_process else None,
    )
    test_dataset = MoleculeBatchIterableDataset(
        split_path=test_split_path,
        molecule_dict=mol_dict,
        num_molecules=test_group_count,
        max_peaks=int(cfg.data.max_peaks),
        molecules_per_batch=molecules_per_batch,
        shuffle=False,
        seed=int(cfg.data.seed),
        max_records=test_max_records,
        shuffle_buffer_size=1,
        rank=0,
        world_size=1,
        progress_label="测试集流式读取" if is_main_process else None,
    )
    if is_main_process:
        master_log(
            f">> 有效分子/谱图：train {split_stats['train']['valid_molecules']}/{split_stats['train']['valid_spectra']}，"
            f"validation {split_stats['validation']['valid_molecules']}/{split_stats['validation']['valid_spectra']}，"
            f"test {split_stats['test']['valid_molecules']}/{split_stats['test']['valid_spectra']}；"
            f"每批 {molecules_per_batch} 个分子组，组内所有谱图同时训练。"
        )
        for split_name in ("train", "validation", "test"):
            stats = split_stats[split_name]
            if stats.get("invalid_smiles", 0) or stats.get("missing_structures", 0):
                master_log(
                    f">> {split_name} 结构过滤：无效 SMILES={stats.get('invalid_smiles', 0)}，"
                    f"无法恢复结构={stats.get('missing_structures', 0)}。"
                )
        if args.debug:
            master_log(
                f">> 调试评测上限：validation={val_max_records} 条谱图，test={test_max_records} 条谱图；"
                "调试集指标不作为正式结果。"
            )
        if is_distributed:
            master_log(
                f">> DDP 分子分片：每卡每轮 {train_dataset.molecules_per_rank} 个分子组，"
                f"共 {len(train_dataset)} 批；每轮随机略过 {train_dataset.distributed_drop_count} 个余数分子组，"
                f"按各分子谱图数平衡后的每卡谱图负载={train_dataset.rank_spectrum_counts}，"
                "以保证各卡批次数一致并降低计算负载差异。"
            )
            master_log(
                f">> DDP 检索候选池：每次更新最多汇集 {molecules_per_batch * world_size} 个唯一分子，"
                "双塔检索与 Tanimoto 对齐使用跨卡候选。"
            )

    max_epochs = int(cfg.train.max_epochs)
    warmup_epochs = int(cfg.train.warmup_epochs)
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    loss_weights: dict[str, float] = {k: float(v) for k, v in cfg.loss_weights.items()}

    completed_folders: list[str] = []

    # 3. 循环执行待训练的实验序列 (普通架构消融、维度消融或深度消融)
    for idx, exp_cfg in enumerate(experiments, 1):
        ablation_mode = int(exp_cfg["ablation_mode"])
        exp_dim = int(exp_cfg.get("hidden_dim", cfg.model.hidden_dim))
        exp_spec_layers = int(exp_cfg.get("spec_layers", cfg.model.get("spec_layers", 4)))
        exp_mol_layers = int(exp_cfg.get("mol_layers", cfg.model.get("mol_layers", 4)))
        mode_title = str(exp_cfg["title"])
        exp_type = str(exp_cfg["exp_type"])
        exp_loss_weights = loss_weights.copy()
        loss_weight_overrides = {
            str(key): float(value)
            for key, value in exp_cfg.get("loss_weight_overrides", {}).items()
        }
        unknown_loss_weights = set(loss_weight_overrides) - set(exp_loss_weights)
        if unknown_loss_weights:
            raise ValueError(f"实验 {exp_type} 使用了未配置的损失权重: {sorted(unknown_loss_weights)}")
        exp_loss_weights.update(loss_weight_overrides)

        output_dir = os.path.join(session_root, exp_type)
        metrics_file = os.path.join(output_dir, "eval_metrics.json")
        latest_dual_path = os.path.join(output_dir, "latest_pretrain_dual_tower.pt")

        # 检查是否已完成训练 (断点续训时跳过已跑完的实验)
        is_completed = False
        test_only_resume = False
        latest_ep_done = 0
        if not args.overwrite and os.path.exists(metrics_file):
            try:
                with open(metrics_file, "r", encoding="utf-8") as f:
                    old_m = json.load(f)
                latest_ep_done = int(old_m.get("latest_epoch", 0))
                old_patience = int(old_m.get("patience_counter", 0))
                if latest_ep_done >= max_epochs or old_patience >= int(cfg.train.get("early_stop_patience", 3)):
                    same_eval_scope = bool(old_m.get("test_is_debug_subset", False)) == bool(args.debug)
                    if isinstance(old_m.get("test_metrics"), dict) and same_eval_scope:
                        is_completed = True
                    elif not isinstance(old_m.get("test_metrics"), dict):
                        test_only_resume = True
            except Exception:
                is_completed = False

        if is_distributed:
            status_tensor = torch.tensor(
                [int(is_completed), int(test_only_resume)], dtype=torch.int64, device=device
            )
            completed_tensor = status_tensor[:1].clone()
            dist.all_reduce(completed_tensor, op=dist.ReduceOp.MIN)
            test_only_tensor = status_tensor[1:].clone()
            dist.all_reduce(test_only_tensor, op=dist.ReduceOp.MAX)
            is_completed = bool(completed_tensor.item() > 0)
            test_only_resume = bool(test_only_tensor.item() > 0) and not is_completed

        if is_completed:
            if is_main_process:
                master_log(f"\n{'=' * 85}")
                master_log(f">> [断点续训 - 跳过已完成实验] [{idx}/{len(experiments)}] {mode_title}")
                master_log(f">> 目录: {output_dir}")
                master_log(f">> 历史记录显示已完成 {latest_ep_done}/{max_epochs} 轮训练并归档，直接跳过并计入汇总！")
                master_log(f"{'=' * 85}\n")
                completed_folders.append(exp_type)
            if is_distributed:
                dist.barrier()
            continue

        logger = ExperimentLogger(session_root, output_dir, mode_title, is_main=is_main_process)

        spec_arch_desc = (
            f"掩码谱图 Transformer ({exp_spec_layers} 层, {exp_dim}维)"
            if ablation_mode in (2, 4, 6)
            else f"常规加权谱图编码器 ({exp_dim}维)"
        )
        mol_arch_desc = (
            f"掩码分子 Transformer ({exp_mol_layers} 层, {exp_dim}维)"
            if ablation_mode in (3, 4, 5, 6)
            else f"Morgan 指纹编码器 ({exp_dim}维)"
        )
        aux_desc = "已开启 (Tanimoto 指纹相似度软对齐)" if (ablation_mode in (5, 6)) else "未开启"

        if is_main_process:
            logger.info(
                f"[{idx}/{len(experiments)}] {exp_type} | dim={exp_dim} | "
                f"谱图={spec_arch_desc} | 分子={mol_arch_desc} | "
                f"辅助={aux_desc} | {world_size} GPU | 输出={output_dir}"
            )
            logger.info(f"损失权重覆盖：{loss_weight_overrides or '配置默认值'}", echo_console=False)

        set_seed(int(cfg.data.seed) + ablation_mode * 10 + exp_spec_layers + exp_mol_layers)

        # Each iterable dataset item is already a variable-spectrum molecule batch.
        # Keep workers at zero so the large split JSON streams once per process.
        use_pinned_memory = device.type == "cuda"
        train_loader = DataLoader(
            train_dataset, batch_size=None, num_workers=0, pin_memory=use_pinned_memory
        )
        val_loader = DataLoader(
            val_dataset, batch_size=None, num_workers=0, pin_memory=use_pinned_memory
        )
        test_loader = DataLoader(
            test_dataset, batch_size=None, num_workers=0, pin_memory=use_pinned_memory
        )
        loader_len_t = torch.tensor(len(train_loader), device=device)
        if is_distributed:
            loader_lengths = [torch.zeros_like(loader_len_t) for _ in range(world_size)]
            dist.all_gather(loader_lengths, loader_len_t)
            if len({int(value.item()) for value in loader_lengths}) != 1:
                raise RuntimeError("DDP 各进程的流式分子批次数不一致。")
        if is_main_process:
            logger.info(
                f">> 多谱图批次：每批最多按 {molecules_per_batch} 个分子组打包；"
                f"每个分子本轮的所有谱图都会进入训练，共 {len(train_loader)} 批/轮。"
            )

        if is_main_process:
            logger.info(f">> 初始化 PretrainSpectraDualTower (模式: {ablation_mode}, 维度: {exp_dim}, 谱图: {spec_arch_desc}, 分子: {mol_arch_desc})...")
        model = PretrainSpectraDualTower(
            hidden_dim=exp_dim,
            spec_layers=exp_spec_layers,
            mol_layers=exp_mol_layers,
            num_heads=int(cfg.model.num_heads) if cfg.model.get("num_heads") else None,
            dropout=float(cfg.model.dropout),
            temperature=float(cfg.model.temperature),
            ablation_mode=ablation_mode,
        ).to(device)

        # The active molecule-group path passes conditions=None by design.
        # Freeze the disconnected condition-input branch before DDP wrapping.
        freeze_inactive_pretrain_branches(model)

        if is_distributed:
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
                broadcast_buffers=False,
            )

        raw_model = model.module if hasattr(model, "module") else model
        total_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        if is_main_process:
            logger.info(f">> 可训练参数总量: {total_params:,} ({total_params / 1e6:.2f} M)")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg.train.lr),
            weight_decay=float(cfg.train.weight_decay),
        )

        # 计算全局总训练步数与步级预热调度器 (支持 Cosine / OneCycle / Linear 动态调度，先大后小)
        total_steps = max(1, max_epochs * len(train_loader))
        warmup_ratio = float(args.warmup_ratio) if args.warmup_ratio is not None else float(cfg.train.get("warmup_ratio", 0.05))
        warmup_steps = max(1, int(total_steps * warmup_ratio))
        warmup_steps = min(warmup_steps, max(1, total_steps // 2))

        min_lr_val = float(cfg.train.get("min_lr", 3e-5))
        base_lr_val = float(cfg.train.lr)
        min_lr_ratio = max(0.001, min_lr_val / max(base_lr_val, 1e-8))
        scheduler_type = str(args.scheduler).lower()

        if scheduler_type == "onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=base_lr_val,
                total_steps=total_steps,
                pct_start=warmup_ratio,
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=max(1.0, base_lr_val / max(min_lr_val, 1e-8)),
            )
        else:
            def step_lr_lambda(current_step: int) -> float:
                if current_step < warmup_steps:
                    # 预热升温：从 0.1 * base_lr 迅速升温至 1.0 * base_lr
                    return 0.1 + 0.9 * (float(current_step + 1) / float(max(1, warmup_steps)))
                progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
                if scheduler_type == "linear":
                    decay = 1.0 - progress
                else:  # cosine (默认余弦退火)
                    decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * decay

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, step_lr_lambda)

        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        start_epoch = 1
        best_recall_1 = -1.0
        best_epoch = 1
        best_metrics: dict[str, float] = {}
        epoch_history: list[dict] = []
        save_every_epoch = int(cfg.output.get("save_every_epoch", 2))
        early_stop_patience = int(cfg.train.get("early_stop_patience", 5))
        patience_counter = 0

        # 断点续训：检查是否有中途被杀/中断的未完成检查点
        can_resume = False
        if not args.overwrite and not test_only_resume and os.path.exists(latest_dual_path):
            can_resume = True

        if is_distributed:
            res_tensor = torch.tensor(1 if can_resume else 0, device=device)
            dist.all_reduce(res_tensor, op=dist.ReduceOp.MIN)
            can_resume = bool(res_tensor.item() > 0)

        if can_resume:
            try:
                ckpt = torch.load(latest_dual_path, map_location=device)
                saved_epoch = int(ckpt.get("epoch", 0))
                if 1 <= saved_epoch < max_epochs:
                    raw_model.load_state_dict(ckpt["model_state_dict"])
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    start_epoch = saved_epoch + 1

                    # 从 eval_metrics.json 恢复历史指标与早停计数
                    if os.path.exists(metrics_file):
                        try:
                            with open(metrics_file, "r", encoding="utf-8") as f:
                                old_m = json.load(f)
                            best_recall_1 = float(old_m.get("best_recall_1", -1.0))
                            best_epoch = int(old_m.get("best_epoch", 1))
                            best_metrics = old_m.get("metrics", {})
                            epoch_history = old_m.get("epoch_history", [])
                            patience_counter = int(old_m.get("patience_counter", 0))
                        except Exception:
                            pass

                    # 快速对齐步级学习率调度器状态
                    start_step = saved_epoch * len(train_loader)
                    for _ in range(start_step):
                        scheduler.step()

                    if is_main_process:
                        logger.info(f">> [断点续训 - 成功恢复] 成功载入 {exp_type} 已完成的 Epoch {saved_epoch:02d} 权重与优化器状态！")
                        logger.info(f">> 历史最佳 S->M R@1: {best_recall_1:.2f}% (来自 Epoch {best_epoch:02d})，早停计数: {patience_counter}/{early_stop_patience}")
                        logger.info(f">> 自动从 Epoch {start_epoch:02d} 继续训练至第 {max_epochs:02d} 轮！")
            except Exception as e:
                if is_main_process:
                    logger.info(f">> [断点续训提示] 检查点加载异常 ({e})，将从第 1 轮重新开始训练。")
                start_epoch = 1

        if test_only_resume:
            try:
                with open(metrics_file, "r", encoding="utf-8") as f:
                    old_m = json.load(f)
                best_recall_1 = float(old_m.get("best_recall_1", -1.0))
                best_epoch = int(old_m.get("best_epoch", 1))
                best_metrics = old_m.get("metrics", {})
                epoch_history = old_m.get("epoch_history", [])
                best_checkpoint_path = os.path.join(output_dir, "best_pretrain_dual_tower.pt")
                best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
                raw_model.load_state_dict(best_checkpoint["model_state_dict"])
                start_epoch = max_epochs + 1
                if is_main_process:
                    logger.info(">> 已完成历史训练但缺少测试集指标；载入验证集最佳权重，仅补做测试集评估。")
            except Exception as exc:
                raise RuntimeError(f"无法从已完成的实验恢复最佳权重并补做测试集评估：{exc}") from exc

        # 当前消融模式的 Epoch 训练循环 (支持断点续训)
        for epoch in range(start_epoch, max_epochs + 1):
            train_dataset.set_epoch(epoch)

            model.train()
            epoch_loss_sums: dict[str, float] = {}
            epoch_loss_counts: dict[str, float] = {}
            pbar = (
                tqdm(
                    train_loader,
                    desc=f"实验 {idx}/{len(experiments)} [{exp_type}] Epoch {epoch:02d}/{max_epochs:02d}",
                    unit="batch",
                    position=0,
                    dynamic_ncols=True,
                    leave=True,
                    mininterval=1.0,
                )
                if is_main_process else train_loader
            )

            for batch in pbar:
                batch_gpu = _move_batch_to_device(batch, device)

                optimizer.zero_grad()
                try:
                    autocast_ctx = torch.amp.autocast("cuda", enabled=use_amp)
                except (AttributeError, TypeError):
                    autocast_ctx = torch.cuda.amp.autocast(enabled=use_amp)

                with autocast_ctx:
                    out = model(batch_gpu, compute_loss=True)
                    losses = out["losses"]
                    local_loss_sums = out.get("loss_sums", losses)
                    local_loss_counts = out.get("loss_counts") or {
                        name: torch.ones((), dtype=torch.int64, device=device)
                        for name in local_loss_sums
                    }
                    total_loss, _ = scale_ddp_loss_sums(
                        local_loss_sums,
                        local_loss_counts,
                        exp_loss_weights,
                        device,
                    )

                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                for loss_name, loss_sum in local_loss_sums.items():
                    epoch_loss_sums[loss_name] = epoch_loss_sums.get(loss_name, 0.0) + float(loss_sum.detach().item())
                    epoch_loss_counts[loss_name] = epoch_loss_counts.get(loss_name, 0.0) + float(
                        torch.as_tensor(local_loss_counts[loss_name]).item()
                    )

                if is_main_process and hasattr(pbar, "set_postfix"):
                    current_lr = optimizer.param_groups[0]["lr"]
                    pbar_dict = {
                        "lr": f"{current_lr:.1e}",
                        "mol": len(batch["inchikeys"]),
                        "spec": int(batch["S1"].shape[0]),
                        "loss": f"{float(total_loss.detach().float().item()):.3f}",
                        "clip": f"{float(losses['loss_clip'].detach().float().item()):.3f}"
                        if "loss_clip" in losses else "-",
                    }
                    pbar.set_postfix(pbar_dict)

            if not epoch_loss_sums:
                raise RuntimeError("训练数据没有产生任何分子批次，请检查 train.json、SMILES 与结构映射。")
            component_names = sorted(epoch_loss_sums)
            reduced_values = torch.tensor(
                [
                    value
                    for name in component_names
                    for value in (epoch_loss_sums[name], epoch_loss_counts[name])
                ],
                dtype=torch.float64,
                device=device,
            )
            if is_distributed:
                sync_pbar = tqdm(
                    total=1,
                    desc="DDP 汇总训练损失",
                    unit="步",
                    position=0,
                    dynamic_ncols=True,
                    leave=False,
                    mininterval=1.0,
                    disable=not is_main_process,
                )
                dist.all_reduce(reduced_values, op=dist.ReduceOp.SUM)
                sync_pbar.update(1)
                sync_pbar.close()
            avg_component_losses = {}
            for index, name in enumerate(component_names):
                total_sum = float(reduced_values[index * 2].item())
                total_count = float(reduced_values[index * 2 + 1].item())
                if total_count > 0.0:
                    avg_component_losses[name] = total_sum / total_count
            avg_train_loss = float(sum(
                exp_loss_weights.get(name.replace("loss_", ""), 1.0) * value
                for name, value in avg_component_losses.items()
            ))
            avg_component_losses["total_loss"] = avg_train_loss

            # 验证集评估在主进程统一计算，防止多卡竞争显存与死锁
            raw_model = model.module if hasattr(model, "module") else model
            if is_main_process:
                logger.info(f"Epoch {epoch:02d}/{max_epochs:02d} | 开始验证与指标计算")
                val_metrics = evaluate(
                    raw_model,
                    val_loader,
                    device,
                    exp_loss_weights,
                    desc=f"[{exp_type}] 验证集评测",
                )
                msm_log = f" | MSM重构损失={val_metrics.get('loss_spec_msm', 0.0):.4f}" if val_metrics.get("loss_spec_msm", 0.0) > 0 else ""
                logger.info(
                    f"Epoch {epoch:02d}/{max_epochs:02d} | "
                    f"loss train={avg_train_loss:.4f} val={val_metrics['val_loss']:.4f} | "
                    f"S→M R@1={val_metrics.get('recall_s2m@1', 0.0):.2f}% "
                    f"R@5={val_metrics.get('recall_s2m@5', 0.0):.2f}% "
                    f"MRR={val_metrics.get('mrr_s2m', 0.0):.4f} | "
                    f"adduct kNN={val_metrics.get('adduct_knn_acc', 0.0):.2f}%"
                )
                logger.info(f"  - 总损失: Train={avg_train_loss:.4f} | Val={val_metrics['val_loss']:.4f}{msm_log}", echo_console=False)
                logger.info(f"  - [步骤 2 检索] S->M R@1={val_metrics.get('recall_s2m@1', 0.0):.2f}% | R@5={val_metrics.get('recall_s2m@5', 0.0):.2f}% | MRR={val_metrics.get('mrr_s2m', 0.0):.4f} | M->谱图组 R@1={val_metrics.get('recall_m2s@1', 0.0):.2f}%", echo_console=False)
                logger.info(
                    f"  - [同分子能量一致性] 跨能量组余弦={val_metrics.get('cross_energy_pos_cos', 0.0):.4f} | "
                    f"覆盖分子={val_metrics.get('cross_energy_molecule_coverage', 0.0):.2f}% | "
                    f"能量组对={int(val_metrics.get('cross_energy_pair_count', 0))}", echo_console=False
                )
                logger.info(
                    f"  - [新增多谱图指标] 宏平均 S->M R@1={val_metrics.get('macro_recall_s2m@1', 0.0):.2f}% | "
                    f"分子内谱图余弦={val_metrics.get('intra_molecule_spectrum_cos', 0.0):.4f} | "
                    f"评测分子/谱图={int(val_metrics.get('num_eval_molecules', 0))}/"
                    f"{int(val_metrics.get('num_eval_spectra', 0))}", echo_console=False
                )
                logger.info(f"  - [步骤 4 同加合] 聚类比率={val_metrics.get('adduct_cluster_ratio', 0.0):.2f} | kNN准确率={val_metrics.get('adduct_knn_acc', 0.0):.2f}%", echo_console=False)
                logger.info(f"  - [步骤 5 指纹对齐] Spearman={val_metrics.get('fp_align_spearman', 0.0):.4f} | 对齐MAE={val_metrics.get('fp_align_mae', 0.0):.4f}", echo_console=False)
                logger.info(f"  - [辅助物理任务] 加合分类={val_metrics['acc_adduct']:.2f}% | 能量等级={val_metrics['acc_energy_regime']:.2f}% | 质量MAE={val_metrics['mae_exact_mass_da']:.2f} Da", echo_console=False)

                logger.log_epoch_csv(epoch, avg_train_loss, val_metrics)
                logger.log_encoder_epoch(epoch, avg_component_losses, val_metrics)

                # 记录本轮指标到专属 json 并加入全流程历史追踪列表
                epoch_data = {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "train_loss_components": avg_component_losses,
                    "val_loss": val_metrics["val_loss"],
                    "metrics": val_metrics,
                }
                epoch_history.append(epoch_data)

                # 保留当前单轮指标独立文件
                epoch_metrics_file = os.path.join(output_dir, f"metrics_epoch_{epoch:02d}.json")
                with open(epoch_metrics_file, "w", encoding="utf-8") as f:
                    json.dump({
                        "experiment_type": exp_type,
                        "ablation_mode": ablation_mode,
                        "hidden_dim": exp_dim,
                        "spec_layers": exp_spec_layers,
                        "mol_layers": exp_mol_layers,
                        "mode_title": mode_title,
                        "epoch": epoch,
                        "train_loss": avg_train_loss,
                        "train_loss_components": avg_component_losses,
                        "loss_weights": exp_loss_weights,
                        "metrics": val_metrics,
                    }, f, indent=2, ensure_ascii=False)

                # 刷新全轮次历史指标记录 (metrics_history.json)
                history_json_file = os.path.join(output_dir, "metrics_history.json")
                with open(history_json_file, "w", encoding="utf-8") as f:
                    json.dump(epoch_history, f, indent=2, ensure_ascii=False)

                # 保存当前轮次独立模型权重 (按 save_every_epoch 频率或最终轮次)
                if epoch % save_every_epoch == 0 or epoch == max_epochs:
                    epoch_dual_path = os.path.join(output_dir, f"dual_tower_epoch_{epoch:02d}.pt")
                    torch.save({
                        "epoch": epoch,
                        "ablation_mode": ablation_mode,
                        "hidden_dim": raw_model.hidden_dim,
                        "spec_layers": raw_model.spec_layers,
                        "mol_layers": raw_model.mol_layers,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss_weights": exp_loss_weights,
                        "train_loss": avg_train_loss,
                        "val_metrics": val_metrics,
                    }, epoch_dual_path)

                    epoch_spec_path = os.path.join(output_dir, f"spectra_encoder_epoch_{epoch:02d}.pt")
                    torch.save({
                        "epoch": epoch,
                        "ablation_mode": ablation_mode,
                        "spectra_encoder_state_dict": raw_model.spectra_encoder.state_dict(),
                        "loss_weights": exp_loss_weights,
                        "val_metrics": val_metrics,
                        "hidden_dim": raw_model.hidden_dim,
                        "spec_layers": raw_model.spec_layers,
                    }, epoch_spec_path)

                # 保存最新轮次检查点 (支持恢复与快速评估)
                latest_dual_path = os.path.join(output_dir, "latest_pretrain_dual_tower.pt")
                torch.save({
                    "epoch": epoch,
                    "ablation_mode": ablation_mode,
                    "hidden_dim": raw_model.hidden_dim,
                    "spec_layers": raw_model.spec_layers,
                    "mol_layers": raw_model.mol_layers,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss_weights": exp_loss_weights,
                    "val_metrics": val_metrics,
                }, latest_dual_path)

                # 更新最优模型检查点 (以 S->M Recall@1 为最高准则选优)
                curr_recall_1 = val_metrics.get("recall_s2m@1", 0.0)
                is_best = curr_recall_1 > best_recall_1

                if is_best:
                    best_recall_1 = curr_recall_1
                    best_epoch = epoch
                    best_metrics = val_metrics
                    patience_counter = 0
                    logger.info(f">> [最佳模型刷新] Epoch {epoch:02d} S->M R@1 达到历史最佳: {best_recall_1:.2f}% (保存最优权重)")

                    dual_tower_path = os.path.join(output_dir, "best_pretrain_dual_tower.pt")
                    torch.save({
                        "epoch": epoch,
                        "ablation_mode": ablation_mode,
                        "hidden_dim": raw_model.hidden_dim,
                        "spec_layers": raw_model.spec_layers,
                        "mol_layers": raw_model.mol_layers,
                        "model_state_dict": raw_model.state_dict(),
                        "val_metrics": val_metrics,
                        "loss_weights": exp_loss_weights,
                        "best_metric": "recall_s2m@1",
                        "best_recall_1": best_recall_1,
                    }, dual_tower_path)

                    spectra_encoder_path = os.path.join(output_dir, "best_global_spectra_encoder.pt")
                    torch.save({
                        "epoch": epoch,
                        "ablation_mode": ablation_mode,
                        "spectra_encoder_state_dict": raw_model.spectra_encoder.state_dict(),
                        "spectra_proj_state_dict": raw_model.spectra_proj.state_dict(),
                        "adduct_proj_state_dict": raw_model.adduct_proj.state_dict(),
                        "loss_weights": exp_loss_weights,
                        "val_metrics": val_metrics,
                        "hidden_dim": raw_model.hidden_dim,
                        "spec_layers": raw_model.spec_layers,
                        "best_metric": "recall_s2m@1",
                        "best_recall_1": best_recall_1,
                    }, spectra_encoder_path)

                    molecule_encoder_path = os.path.join(output_dir, "best_molecule_encoder.pt")
                    torch.save({
                        "epoch": epoch,
                        "ablation_mode": ablation_mode,
                        "molecule_encoder_state_dict": raw_model.molecule_encoder.state_dict(),
                        "loss_weights": exp_loss_weights,
                        "val_metrics": val_metrics,
                        "hidden_dim": raw_model.hidden_dim,
                        "mol_layers": raw_model.mol_layers,
                        "best_metric": "recall_s2m@1",
                        "best_recall_1": best_recall_1,
                    }, molecule_encoder_path)
                else:
                    patience_counter += 1
                    logger.info(
                        f">> [早停追踪] S->M R@1 ({curr_recall_1:.2f}%) 未能刷新历史最佳 ({best_recall_1:.2f}%)，"
                        f"早停计数: {patience_counter}/{early_stop_patience}"
                    )

                # 实时更新 eval_metrics.json (包含最优指标以及完整的各轮次结果历史)
                metrics_file = os.path.join(output_dir, "eval_metrics.json")
                with open(metrics_file, "w", encoding="utf-8") as f:
                    json.dump({
                        "experiment_type": exp_type,
                        "ablation_mode": ablation_mode,
                        "hidden_dim": exp_dim,
                        "spec_layers": exp_spec_layers,
                        "mol_layers": exp_mol_layers,
                        "num_layers": exp_spec_layers,
                        "total_params": total_params,
                        "mode_title": mode_title,
                        "epoch": best_epoch,
                        "best_epoch": best_epoch,
                        "best_metric": "recall_s2m@1",
                        "best_recall_1": best_recall_1,
                        "metrics": best_metrics if best_metrics else val_metrics,
                        "latest_epoch": epoch,
                        "latest_train_loss_components": avg_component_losses,
                        "latest_metrics": val_metrics,
                        "loss_weights": exp_loss_weights,
                        "loss_weight_overrides": loss_weight_overrides,
                        "patience_counter": patience_counter,
                        "epoch_history": epoch_history,
                    }, f, indent=2, ensure_ascii=False)

            # 分布式 DDP 早停广播同步 (防止 Rank 0 退出导致多卡死锁)
            stop_flag = 1 if (is_main_process and patience_counter >= early_stop_patience) else 0
            stop_signal = torch.tensor(stop_flag, device=device)
            if is_distributed:
                sync_pbar = tqdm(
                    total=2,
                    desc="DDP 同步验证结果",
                    unit="步",
                    position=0,
                    dynamic_ncols=True,
                    leave=False,
                    mininterval=1.0,
                    disable=not is_main_process,
                )
                dist.broadcast(stop_signal, src=0)
                sync_pbar.update(1)
                dist.barrier()
                sync_pbar.update(1)
                sync_pbar.close()

            if stop_signal.item() == 1:
                if is_main_process:
                    logger.info(f"\n>> [早停触发] S->M R@1 连续 {early_stop_patience} 轮未提升，提前终止本轮实验 (触发轮次: Epoch {epoch:02d})。")
                    logger.info(f">> [最优模型锁定] 最终归档模型锁定来自 Epoch {best_epoch:02d} (S->M R@1 = {best_recall_1:.2f}%)。")
                break

        if is_main_process:
            best_checkpoint_path = os.path.join(output_dir, "best_pretrain_dual_tower.pt")
            if not os.path.isfile(best_checkpoint_path):
                raise RuntimeError(
                    f"实验 {exp_type} 没有保存验证集最优权重，无法进行测试集最终评测：{best_checkpoint_path}"
                )
            best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
            raw_model.load_state_dict(best_checkpoint["model_state_dict"])
            test_metrics = evaluate(
                raw_model,
                test_loader,
                device,
                exp_loss_weights,
                max_eval_samples=None,
                desc=f"[{exp_type}] 测试集最终评测",
                split_name="test",
            )
            logger.info(
                f">> 测试集最终结果（验证集最佳 Epoch {best_epoch:02d}）："
                f"S->M R@1={test_metrics.get('recall_s2m@1', 0.0):.2f}% | "
                f"R@5={test_metrics.get('recall_s2m@5', 0.0):.2f}% | "
                f"MRR={test_metrics.get('mrr_s2m', 0.0):.4f} | "
                f"候选分子={int(test_metrics.get('retrieval_candidate_molecules', 0))} | "
                f"测试谱图={int(test_metrics.get('num_eval_spectra', 0))}"
            )
            try:
                with open(metrics_file, "r", encoding="utf-8") as f:
                    result_payload = json.load(f)
            except (OSError, json.JSONDecodeError):
                result_payload = {}
            result_payload["test_metrics"] = test_metrics
            result_payload["test_metrics_checkpoint_epoch"] = best_epoch
            result_payload["test_split"] = os.path.basename(test_split_path)
            result_payload["test_is_debug_subset"] = bool(args.debug)
            with open(metrics_file, "w", encoding="utf-8") as f:
                json.dump(result_payload, f, indent=2, ensure_ascii=False)

        if is_distributed:
            dist.barrier()

        if is_main_process:
            logger.info(f"\n================== 预训练完成: {mode_title} =================")
            logger.info(f">> 最优评测指标已归档: {metrics_file}")
            completed_folders.append(exp_type)

        # 释放显存与对象
        del model, optimizer, scheduler, train_loader, val_loader, test_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        if is_distributed:
            dist.barrier()

    # 4. 全部模式执行完成后，自动进行综合消融对比并打印学术三线表 (仅 Rank 0 执行)
    if is_main_process:
        master_log(f"\n{'=' * 85}")
        master_log(f">> [全部预训练实验执行完毕] (共完成 {len(completed_folders)} 个模式/配置)！")
        master_log(f">> 实验结果与模型总归档目录: {session_root}")
        master_log(f">> 总训练日志文件: {os.path.join(session_root, 'train.log')}")
        master_log(f"{'=' * 85}")

        try:
            from src.analysis.evaluate_ablations import generate_combined_markdown_report

            summary_md = os.path.join(session_root, "ablation_summary.md")
            generate_combined_markdown_report(
                base_dir=session_root,
                folders=completed_folders,
                output_md=summary_md,
            )
        except Exception as e:
            print(f">> 综合报表生成提示: {e}")

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

