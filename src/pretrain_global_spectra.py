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
from src.models.pretrain_heads import (
    PretrainSpectraDualTower,
    compute_tanimoto_matrix,
)
from src.utils import get_device, set_seed


# =============================================================================
# 步骤 2, 3, 4, 5 全套评价指标计算函数
# =============================================================================

def compute_rank(x: np.ndarray) -> np.ndarray:
    """计算一维数组的秩。"""
    temp = x.argsort()
    ranks = np.empty_like(temp, dtype=float)
    ranks[temp] = np.arange(len(x), dtype=float)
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
) -> dict[str, float]:
    """Evaluate retrieval with one candidate per molecule and all spectra as queries."""
    if not spectrum_keys or not molecule_keys:
        return {}
    molecule_index = {key: index for index, key in enumerate(molecule_keys)}
    labels_np = np.asarray([molecule_index[key] for key in spectrum_keys], dtype=np.int64)
    labels = torch.as_tensor(labels_np, device=z_s.device)
    sim_s2m = z_s @ z_m.T
    rank_s2m = sim_s2m.argsort(dim=-1, descending=True)
    metrics: dict[str, float] = {"retrieval_candidate_molecules": float(len(molecule_keys))}
    for k in topk:
        k_eff = min(k, len(molecule_keys))
        if k_eff:
            hits = (rank_s2m[:, :k_eff] == labels[:, None]).any(dim=-1).float()
            metrics[f"recall_s2m@{k}"] = float(hits.mean().item() * 100.0)
            per_molecule = []
            for molecule_id in range(len(molecule_keys)):
                molecule_hits = hits[labels == molecule_id]
                if molecule_hits.numel():
                    per_molecule.append(molecule_hits.mean().item())
            metrics[f"macro_recall_s2m@{k}"] = float(np.mean(per_molecule) * 100.0) if per_molecule else 0.0
    match_ranks = (rank_s2m == labels[:, None]).float().argmax(dim=-1)
    reciprocal = 1.0 / (match_ranks.float() + 1.0)
    metrics["mrr_s2m"] = float(reciprocal.mean().item())
    per_molecule_mrr = []
    for molecule_id in range(len(molecule_keys)):
        values = reciprocal[labels == molecule_id]
        if values.numel():
            per_molecule_mrr.append(values.mean().item())
    metrics["macro_mrr_s2m"] = float(np.mean(per_molecule_mrr)) if per_molecule_mrr else 0.0

    sim_m2s = z_m @ z_group.T
    rank_m2s = sim_m2s.argsort(dim=-1, descending=True)
    molecule_labels = torch.arange(len(molecule_keys), device=z_m.device)
    for k in topk:
        k_eff = min(k, len(molecule_keys))
        if k_eff:
            hits = (rank_m2s[:, :k_eff] == molecule_labels[:, None]).any(dim=-1).float()
            metrics[f"recall_m2s@{k}"] = float(hits.mean().item() * 100.0)
    ranks_m2s = (rank_m2s == molecule_labels[:, None]).float().argmax(dim=-1)
    metrics["mrr_m2s"] = float((1.0 / (ranks_m2s.float() + 1.0)).mean().item())
    return metrics


def compute_intra_molecule_energy_metrics(
    z_s: torch.Tensor,
    spectrum_keys: list[str],
    energy_signatures: list[str],
    energy_valid: torch.Tensor,
) -> dict[str, float]:
    """Compare energy strata only within each molecule; no cross-molecule negatives."""
    by_molecule: dict[str, dict[str, list[int]]] = {}
    valid_cpu = energy_valid.detach().cpu().tolist()
    for index, key in enumerate(spectrum_keys):
        if valid_cpu[index] and energy_signatures[index] != "unknown":
            by_molecule.setdefault(key, {}).setdefault(energy_signatures[index], []).append(index)

    molecule_similarities: list[float] = []
    pair_count = 0
    covered_molecules = 0
    for energy_groups in by_molecule.values():
        if len(energy_groups) < 2:
            continue
        covered_molecules += 1
        centroids = [F.normalize(z_s[indices].mean(dim=0), dim=0) for indices in energy_groups.values()]
        centroid_tensor = torch.stack(centroids)
        similarities = centroid_tensor @ centroid_tensor.T
        upper = torch.triu(torch.ones_like(similarities, dtype=torch.bool), diagonal=1)
        molecule_similarities.append(float(similarities[upper].mean().item()))
        pair_count += int(upper.sum().item())

    return {
        "cross_energy_pos_cos": float(np.mean(molecule_similarities)) if molecule_similarities else 0.0,
        "cross_energy_pair_count": float(pair_count),
        "cross_energy_molecule_coverage": float(covered_molecules / max(len(by_molecule), 1) * 100.0),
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


def compute_cross_energy_metrics(
    z_S1: torch.Tensor,
    z_S2: torch.Tensor,
    inchikeys: list[str] | None = None,
    tanimoto_mat: torch.Tensor | None = None,
) -> dict[str, float]:
    """Legacy paired-view metric; only compare the aligned same-molecule rows."""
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
    k_neighbors: int = 5,
) -> dict[str, float]:
    """步骤 4 评估指标：同一加合离子状态的聚类质量与近邻一致性。"""
    N = z_S.shape[0]
    if N <= 1:
        return {
            "adduct_intra_cos": 0.0,
            "adduct_inter_cos": 0.0,
            "adduct_cluster_ratio": 1.0,
            "adduct_knn_acc": 0.0,
        }

    sim = z_S @ z_S.T  # (N, N)
    diag_mask = torch.eye(N, dtype=torch.bool, device=z_S.device)
    pos_mask = (adduct_ids.unsqueeze(1) == adduct_ids.unsqueeze(0)) & (~diag_mask)
    neg_mask = (adduct_ids.unsqueeze(1) != adduct_ids.unsqueeze(0))

    intra_sim = sim[pos_mask].mean().item() if pos_mask.any() else 0.0
    inter_sim = sim[neg_mask].mean().item() if neg_mask.any() else 0.0
    cluster_ratio = intra_sim / max(inter_sim, 1e-4)

    # k-NN 预测加合类别准确率
    sim_no_self = sim.masked_fill(diag_mask, -1e4)
    k = min(k_neighbors, max(1, N - 1))
    _, topk_indices = sim_no_self.topk(k, dim=-1)  # (N, k)
    neighbor_adducts = adduct_ids[topk_indices]    # (N, k)

    # 多数表决
    mode_adducts = neighbor_adducts.mode(dim=-1).values
    knn_acc = (mode_adducts == adduct_ids).float().mean().item() * 100.0

    return {
        "adduct_intra_cos": float(intra_sim),
        "adduct_inter_cos": float(inter_sim),
        "adduct_cluster_ratio": float(cluster_ratio),
        "adduct_knn_acc": float(knn_acc),
    }


def compute_tanimoto_alignment_metrics(
    z_S: torch.Tensor,
    z_M: torch.Tensor,
    tanimoto_mat: torch.Tensor,
) -> dict[str, float]:
    """步骤 5 评估指标：谱-分子相似度与分子化学指纹 Tanimoto 的秩相关与误差。"""
    sim_pred = (z_S @ z_M.T).cpu().numpy().flatten()
    tanimoto_flat = tanimoto_mat.cpu().numpy().flatten()

    p_corr, s_corr = compute_pearson_spearman(sim_pred, tanimoto_flat)
    mae = float(np.mean(np.abs(sim_pred - tanimoto_flat)))

    return {
        "fp_align_spearman": float(s_corr),
        "fp_align_pearson": float(p_corr),
        "fp_align_mae": float(mae),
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
    max_eval_samples: int = 1500,
    desc: str = "验证集全量评测",
) -> dict[str, float]:
    """Evaluate all spectra while keeping one retrieval candidate per molecule."""
    model.eval()
    val_losses: list[float] = []
    msm_losses: list[float] = []
    mmm_losses: list[float] = []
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
    adduct_correct = adduct_total = 0
    energy_correct = energy_total = 0
    energy_abs_errors: list[float] = []
    mass_abs_errors: list[float] = []
    maccs_cosines: list[float] = []

    for batch in tqdm(val_loader, desc=f">> {desc}", leave=False):
        if evaluated_molecules >= max_eval_samples:
            break
        batch_gpu = _move_batch_to_device(batch, device)
        out = model(batch_gpu, compute_loss=True)
        losses = out["losses"]
        total_loss = sum(
            float(loss_weights.get(key.replace("loss_", ""), 1.0)) * value
            for key, value in losses.items()
        )
        val_losses.append(float(total_loss.item()))
        if "loss_spec_msm" in losses:
            msm_losses.append(float(losses["loss_spec_msm"].item()))
        if "loss_mol_mmm" in losses:
            mmm_losses.append(float(losses["loss_mol_mmm"].item()))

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
        adduct_correct += int((out["pred_adduct"].argmax(dim=-1) == adduct_target).sum().item())
        adduct_total += int(adduct_target.numel())
        valid_energy = conditions["energy_valid"]
        if valid_energy.any():
            regime_target = conditions["energy_regime"][valid_energy]
            energy_correct += int(
                (out["pred_energy_regime"][valid_energy].argmax(dim=-1) == regime_target).sum().item()
            )
            energy_total += int(regime_target.numel())
            energy_abs_errors.extend(
                (out["pred_energy_val"][valid_energy] - conditions["energy_norm"][valid_energy])
                .abs().cpu().tolist()
            )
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
        maccs_cosines.extend(
            F.cosine_similarity(torch.sigmoid(out["pred_maccs"]), target_maccs + 1e-8, dim=-1)
            .cpu().tolist()
        )

    summary: dict[str, float] = {
        "val_loss": float(np.mean(val_losses)) if val_losses else 0.0,
        "loss_spec_msm": float(np.mean(msm_losses)) if msm_losses else 0.0,
        "loss_mol_mmm": float(np.mean(mmm_losses)) if mmm_losses else 0.0,
        "acc_adduct": float(adduct_correct / max(adduct_total, 1) * 100.0),
        "acc_energy_regime": float(energy_correct / max(energy_total, 1) * 100.0),
        "mae_energy_norm": float(np.mean(energy_abs_errors)) if energy_abs_errors else 0.0,
        "mae_exact_mass_da": float(np.mean(mass_abs_errors)) if mass_abs_errors else 0.0,
        "maccs_cosine_sim": float(np.mean(maccs_cosines)) if maccs_cosines else 0.0,
        "num_eval_molecules": float(len(molecule_keys)),
        "num_eval_spectra": float(len(spectrum_keys)),
    }
    if not molecule_keys:
        return summary

    z_s = torch.cat(z_s_all, dim=0)
    z_group = torch.cat(z_group_all, dim=0)
    z_m = torch.cat(z_m_all, dim=0)
    z_adduct = torch.cat(z_adduct_all, dim=0)
    adduct_ids = torch.cat(adduct_ids_all, dim=0)
    molecule_fp = torch.cat(molecule_fp_all, dim=0)
    energy_valid = torch.cat(energy_valid_all, dim=0)

    summary.update(compute_grouped_retrieval_metrics(z_s, z_m, z_group, spectrum_keys, molecule_keys))
    summary.update(
        compute_intra_molecule_energy_metrics(z_s, spectrum_keys, energy_signatures, energy_valid)
    )
    key_to_group = {key: index for index, key in enumerate(molecule_keys)}
    spectrum_group_ids = torch.tensor([key_to_group[key] for key in spectrum_keys], dtype=torch.long)
    group_features_per_spectrum = z_group[spectrum_group_ids]
    summary["intra_molecule_spectrum_cos"] = float(
        (z_s * group_features_per_spectrum).sum(dim=-1).mean().item()
    )
    summary["mean_spectra_per_molecule"] = float(len(spectrum_keys) / max(len(molecule_keys), 1))
    summary.update(compute_adduct_clustering_metrics(z_adduct, adduct_ids))
    tanimoto = compute_tanimoto_matrix(molecule_fp)
    summary.update(compute_tanimoto_alignment_metrics(z_group, z_m, tanimoto))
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
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(metrics.get("val_loss", 0.0), 4),
            "recall_s2m@1": round(metrics.get("recall_s2m@1", 0.0), 2),
            "recall_s2m@5": round(metrics.get("recall_s2m@5", 0.0), 2),
            "mrr_s2m": round(metrics.get("mrr_s2m", 0.0), 4),
            "recall_m2s@1": round(metrics.get("recall_m2s@1", 0.0), 2),
            "recall_m2s@5": round(metrics.get("recall_m2s@5", 0.0), 2),
            "mrr_m2s": round(metrics.get("mrr_m2s", 0.0), 4),
            "cross_energy_pos_cos": round(metrics.get("cross_energy_pos_cos", 0.0), 4),
            "cross_energy_pair_count": int(metrics.get("cross_energy_pair_count", 0)),
            "cross_energy_molecule_coverage": round(metrics.get("cross_energy_molecule_coverage", 0.0), 2),
            "macro_recall_s2m@1": round(metrics.get("macro_recall_s2m@1", 0.0), 2),
            "macro_mrr_s2m": round(metrics.get("macro_mrr_s2m", 0.0), 4),
            "intra_molecule_spectrum_cos": round(metrics.get("intra_molecule_spectrum_cos", 0.0), 4),
            "num_eval_molecules": int(metrics.get("num_eval_molecules", 0)),
            "num_eval_spectra": int(metrics.get("num_eval_spectra", 0)),
            "adduct_intra_cos": round(metrics.get("adduct_intra_cos", 0.0), 4),
            "adduct_inter_cos": round(metrics.get("adduct_inter_cos", 0.0), 4),
            "adduct_cluster_ratio": round(metrics.get("adduct_cluster_ratio", 0.0), 2),
            "adduct_knn_acc": round(metrics.get("adduct_knn_acc", 0.0), 2),
            "fp_align_spearman": round(metrics.get("fp_align_spearman", 0.0), 4),
            "fp_align_pearson": round(metrics.get("fp_align_pearson", 0.0), 4),
            "fp_align_mae": round(metrics.get("fp_align_mae", 0.0), 4),
            "acc_adduct": round(metrics.get("acc_adduct", 0.0), 2),
            "acc_energy_regime": round(metrics.get("acc_energy_regime", 0.0), 2),
            "mae_energy_norm": round(metrics.get("mae_energy_norm", 0.0), 4),
            "mae_exact_mass_da": round(metrics.get("mae_exact_mass_da", 0.0), 2),
        }
        with open(self.csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self.csv_header_written:
                writer.writeheader()
                self.csv_header_written = True
            writer.writerow(row)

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
            "no_adduct_aux": (
                "【辅助损失消融】关闭加合状态辅助分类 (adduct + mode)",
                {"adduct": 0.0, "mode": 0.0},
            ),
            "no_energy_aux": (
                "【辅助损失消融】关闭能量辅助预测 (energy_regime + energy_val)",
                {"energy_regime": 0.0, "energy_val": 0.0},
            ),
            "no_auxiliary": (
                "【辅助损失消融】关闭加合状态与能量辅助预测",
                {"adduct": 0.0, "mode": 0.0, "energy_regime": 0.0, "energy_val": 0.0},
            ),
        }
        for variant in aux_loss_ablations or list(aux_variants):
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
    parser.add_argument("--aux-loss-ablations", nargs="+", choices=["no_adduct_aux", "no_energy_aux", "no_auxiliary"], default=None,
                        help="辅助损失消融子集：关闭加合状态辅助、关闭能量辅助、或两类都关闭；默认三项全跑")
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
    parser.add_argument("--all-spectra", action="store_true", help="兼容旧参数；当前仍使用指定的 train.json/validation.json")
    parser.add_argument("--use-subsets", action="store_true", help="兼容旧参数；当前仍使用指定的 train.json/validation.json")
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
        cfg.train.molecules_per_batch = min(int(cfg.train.get("molecules_per_batch", 16)), 4)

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
                        os.path.join(base_search, d)
                        for d in os.listdir(base_search)
                        if (d.startswith("pretrain_global_spectra") or d.startswith("pretrain_spectra"))
                        and os.path.isdir(os.path.join(base_search, d))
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
        if tag:
            session_root = f"{base_dir}_{tag}_{session_timestamp}"
        else:
            session_root = f"{base_dir}_{session_timestamp}"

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

    # 2. Use the supplied molecule-level train/validation split directly.
    data_root = str(cfg.data.get("split_dir", "data/Processed data/NIST20_json_split_seed42"))
    if not os.path.isabs(data_root):
        data_root = os.path.join(_PROJECT_ROOT, data_root)
    train_split_path = os.path.join(data_root, str(cfg.data.get("train_file", "train.json")))
    val_split_path = os.path.join(data_root, str(cfg.data.get("validation_file", "validation.json")))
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
    if not os.path.isfile(train_split_path) or not os.path.isfile(val_split_path):
        raise FileNotFoundError(
            f"需要已有的分子级划分文件：train={train_split_path}, validation={val_split_path}"
        )

    if is_main_process:
        master_log(">> 从 train.json / validation.json 恢复 SDF 规范结构，不再二次随机划分。")
        master_log(f">> 结构数据来源：{sdf_path}")
    val_max_records = cfg.data.get("max_val_records")
    if args.debug and val_max_records is None:
        val_max_records = 200
    if is_distributed:
        structure_payload: list[Any] = [None, None]
        if is_main_process:
            structure_payload = list(load_split_molecule_index(
                {"train": train_split_path, "validation": val_split_path},
                sdf_path,
                max_spectra_by_split={"train": max_records, "validation": val_max_records},
            ))
        dist.broadcast_object_list(structure_payload, src=0)
        mol_dict, split_stats = structure_payload
    else:
        mol_dict, split_stats = load_split_molecule_index(
            {"train": train_split_path, "validation": val_split_path},
            sdf_path,
            max_spectra_by_split={"train": max_records, "validation": val_max_records},
        )

    train_group_count = split_stats["train"]["valid_molecules"]
    val_group_count = split_stats["validation"]["valid_molecules"]
    molecules_per_batch = int(cfg.train.get("molecules_per_batch", 16))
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
    )
    if is_main_process:
        master_log(
            f">> 有效分子/谱图：train {split_stats['train']['valid_molecules']}/{split_stats['train']['valid_spectra']}，"
            f"validation {split_stats['validation']['valid_molecules']}/{split_stats['validation']['valid_spectra']}；"
            f"每批 {molecules_per_batch} 个分子组，组内所有谱图同时训练。"
        )
        if is_distributed:
            master_log(
                f">> DDP 分子分片：每卡每轮 {train_dataset.molecules_per_rank} 个分子组，"
                f"共 {len(train_dataset)} 批；每轮随机略过 {train_dataset.distributed_drop_count} 个余数分子组，"
                "以保证各卡批次数一致。"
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
        latest_ep_done = 0
        if not args.overwrite and os.path.exists(metrics_file):
            try:
                with open(metrics_file, "r", encoding="utf-8") as f:
                    old_m = json.load(f)
                latest_ep_done = int(old_m.get("latest_epoch", 0))
                old_patience = int(old_m.get("patience_counter", 0))
                if latest_ep_done >= max_epochs or old_patience >= int(cfg.train.get("early_stop_patience", 3)):
                    is_completed = True
            except Exception:
                is_completed = False

        if is_distributed:
            comp_tensor = torch.tensor(1 if is_completed else 0, device=device)
            dist.all_reduce(comp_tensor, op=dist.ReduceOp.MAX)
            is_completed = bool(comp_tensor.item() > 0)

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
            logger.info(f"\n{'#' * 85}")
            logger.info(f"# [{idx}/{len(experiments)}] 启动实验: {mode_title}")
            logger.info(f"# 实验标识: {exp_type} | 维度: {exp_dim} | 谱图: {spec_arch_desc} | 分子: {mol_arch_desc} | 先验辅助: {aux_desc}")
            logger.info(f"# 本实验损失权重覆盖: {loss_weight_overrides or '无（使用配置文件权重）'}")
            logger.info(f"# 归档目录: {output_dir}")
            if is_distributed:
                logger.info(f"# 硬件加速: 启用 DDP 分布式并行 (共 {world_size} 张 GPU)")
            else:
                logger.info(f"# 硬件设备: 单设备模式 ({device})")
            logger.info(f"{'#' * 85}")

        set_seed(int(cfg.data.seed) + ablation_mode * 10 + exp_spec_layers + exp_mol_layers)

        # Each iterable dataset item is already a variable-spectrum molecule batch.
        # Keep workers at zero so the large split JSON streams once per process.
        train_loader = DataLoader(train_dataset, batch_size=None, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=None, num_workers=0)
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

        if is_distributed:
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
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
        if not args.overwrite and os.path.exists(latest_dual_path):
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

        # 当前消融模式的 Epoch 训练循环 (支持断点续训)
        for epoch in range(start_epoch, max_epochs + 1):
            train_dataset.set_epoch(epoch)

            model.train()
            train_losses: list[float] = []
            train_loss_components: dict[str, list[float]] = {}
            pbar = tqdm(train_loader, desc=f"[{exp_type}] Epoch {epoch:02d}/{max_epochs:02d}") if is_main_process else train_loader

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

                    total_loss = torch.tensor(0.0, device=device)
                    for k, v in losses.items():
                        short_k = k.replace("loss_", "")
                        w = exp_loss_weights.get(short_k, 1.0)
                        total_loss = total_loss + w * v

                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                train_losses.append(total_loss.item())
                for loss_name, loss_value in losses.items():
                    train_loss_components.setdefault(loss_name, []).append(float(loss_value.detach().item()))

                if is_main_process and hasattr(pbar, "set_postfix"):
                    current_lr = optimizer.param_groups[0]["lr"]
                    pbar_dict = {
                        "lr": f"{current_lr:.1e}",
                        "loss": f"{total_loss.item():.3f}",
                        "clip": f"{losses.get('loss_clip', torch.tensor(0.0)).item():.3f}",
                        "cross": f"{losses.get('loss_cross_cond', torch.tensor(0.0)).item():.3f}",
                        "ad_sup": f"{losses.get('loss_adduct_supcon', torch.tensor(0.0)).item():.3f}",
                        "fp_soft": f"{losses.get('loss_fp_soft', torch.tensor(0.0)).item():.3f}",
                    }
                    if "loss_spec_msm" in losses:
                        pbar_dict["msm"] = f"{losses['loss_spec_msm'].item():.3f}"
                    if "loss_mol_mmm" in losses:
                        pbar_dict["mmm"] = f"{losses['loss_mol_mmm'].item():.3f}"
                    if "loss_mol_mass" in losses:
                        pbar_dict["m_mass"] = f"{losses['loss_mol_mass'].item():.3f}"
                    pbar.set_postfix(pbar_dict)

            if not train_losses:
                raise RuntimeError("训练数据没有产生任何分子批次，请检查 train.json、SMILES 与结构映射。")
            avg_train_loss = float(np.mean(train_losses))
            avg_component_losses = {
                key: float(np.mean(values)) for key, values in train_loss_components.items() if values
            }
            if is_distributed:
                component_names = sorted(avg_component_losses)
                reduced_values = torch.tensor(
                    [avg_train_loss] + [avg_component_losses[name] for name in component_names],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(reduced_values, op=dist.ReduceOp.SUM)
                reduced_values /= world_size
                avg_train_loss = float(reduced_values[0].item())
                avg_component_losses = {
                    name: float(reduced_values[index + 1].item())
                    for index, name in enumerate(component_names)
                }
            avg_component_losses["total_loss"] = avg_train_loss

            # 验证集评估在主进程统一计算，防止多卡竞争显存与死锁
            raw_model = model.module if hasattr(model, "module") else model
            if is_main_process:
                val_metrics = evaluate(
                    raw_model,
                    val_loader,
                    device,
                    exp_loss_weights,
                    desc=f"[{exp_type}] 验证集评测",
                )
                msm_log = f" | MSM重构损失={val_metrics.get('loss_spec_msm', 0.0):.4f}" if val_metrics.get("loss_spec_msm", 0.0) > 0 else ""
                logger.info(f"\n[Epoch {epoch:02d}/{max_epochs:02d} 评测报告 ({mode_title})]")
                logger.info(f"  - 总损失: Train={avg_train_loss:.4f} | Val={val_metrics['val_loss']:.4f}{msm_log}")
                logger.info(f"  - [步骤 2 检索] S->M R@1={val_metrics.get('recall_s2m@1', 0.0):.2f}% | R@5={val_metrics.get('recall_s2m@5', 0.0):.2f}% | MRR={val_metrics.get('mrr_s2m', 0.0):.4f} | M->S R@1={val_metrics.get('recall_m2s@1', 0.0):.2f}%")
                logger.info(
                    f"  - [同分子能量一致性] 跨能量组余弦={val_metrics.get('cross_energy_pos_cos', 0.0):.4f} | "
                    f"覆盖分子={val_metrics.get('cross_energy_molecule_coverage', 0.0):.2f}% | "
                    f"能量组对={int(val_metrics.get('cross_energy_pair_count', 0))}"
                )
                logger.info(
                    f"  - [新增多谱图指标] 宏平均 S->M R@1={val_metrics.get('macro_recall_s2m@1', 0.0):.2f}% | "
                    f"分子内谱图余弦={val_metrics.get('intra_molecule_spectrum_cos', 0.0):.4f} | "
                    f"评测分子/谱图={int(val_metrics.get('num_eval_molecules', 0))}/"
                    f"{int(val_metrics.get('num_eval_spectra', 0))}"
                )
                logger.info(f"  - [步骤 4 同加合] 聚类比率={val_metrics.get('adduct_cluster_ratio', 0.0):.2f} | kNN准确率={val_metrics.get('adduct_knn_acc', 0.0):.2f}%")
                logger.info(f"  - [步骤 5 指纹对齐] Spearman={val_metrics.get('fp_align_spearman', 0.0):.4f} | 对齐MAE={val_metrics.get('fp_align_mae', 0.0):.4f}")
                logger.info(f"  - [辅助物理任务] 加合分类={val_metrics['acc_adduct']:.2f}% | 能量等级={val_metrics['acc_energy_regime']:.2f}% | 质量MAE={val_metrics['mae_exact_mass_da']:.2f} Da")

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
                dist.broadcast(stop_signal, src=0)

            if is_distributed:
                dist.barrier()

            if stop_signal.item() == 1:
                if is_main_process:
                    logger.info(f"\n>> [早停触发] S->M R@1 连续 {early_stop_patience} 轮未提升，提前终止本轮实验 (触发轮次: Epoch {epoch:02d})。")
                    logger.info(f">> [最优模型锁定] 最终归档模型锁定来自 Epoch {best_epoch:02d} (S->M R@1 = {best_recall_1:.2f}%)。")
                break

        if is_main_process:
            logger.info(f"\n================== 预训练完成: {mode_title} =================")
            logger.info(f">> 最优评测指标已归档: {metrics_file}")
            completed_folders.append(exp_type)

        # 释放显存与对象
        del model, optimizer, scheduler, train_loader, val_loader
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

