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
4. 同分子跨能量拉近 + 基于化学指纹差异的异质负样本加权排斥 (容忍相似分子假负样本，强排斥异质无关分子)；
5. 同加合离子状态谱图表征拉近监督对比学习 (Supervised Contrastive Learning)；
6. 基于分子化学指纹 Tanimoto 连续相似度的谱-分子几何拓扑软对齐蒸馏 (Soft Distillation Alignment)；
7. 输出表征向量维度消融 (128, 256, 512, 768 维) 与双塔 Transformer 深度消融 (2L, 4L, 6L, 8L)。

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
from torch.utils.data.distributed import DistributedSampler
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.pretrain_dataset import (
    AdductBatchSampler,
    PretrainSpectraDataset,
    load_molecule_index,
    load_spectra_from_subsets,
    load_spectra_from_file,
    pretrain_collate_fn,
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


def compute_cross_energy_metrics(
    z_S1: torch.Tensor,
    z_S2: torch.Tensor,
    inchikeys: list[str] | None = None,
    tanimoto_mat: torch.Tensor | None = None,
) -> dict[str, float]:
    """步骤 3 评估指标：同分子跨能量一致性与异质指纹分子排斥效果。"""
    sim_matrix = z_S1 @ z_S2.T  # (N, N)
    N = sim_matrix.shape[0]

    if inchikeys is not None and len(inchikeys) == N:
        ikey_arr = np.array(inchikeys)
        top1_idx = sim_matrix.argmax(dim=-1).cpu().numpy()
        acc = float(np.mean(ikey_arr[top1_idx] == ikey_arr) * 100.0)
    else:
        labels = torch.arange(N, device=sim_matrix.device)
        top1 = sim_matrix.argmax(dim=-1)
        acc = (top1 == labels).float().mean().item() * 100.0

    diag_sim = sim_matrix.diag().mean().item()
    mask_off = ~torch.eye(N, dtype=torch.bool, device=sim_matrix.device)
    neg_sim = sim_matrix[mask_off].mean().item() if mask_off.any() else 0.0

    metrics = {
        "cross_energy_top1": float(acc),
        "cross_energy_pos_cos": float(diag_sim),
        "cross_energy_neg_cos": float(neg_sim),
    }

    # 验证分子指纹相异度 (1 - T) 是否与谱图距离 (1 - Cos) 呈正相关
    if tanimoto_mat is not None and N > 1:
        fp_diff = (1.0 - tanimoto_mat)[mask_off].cpu().numpy()
        spec_dist = (1.0 - sim_matrix)[mask_off].cpu().numpy()
        p_corr, s_corr = compute_pearson_spearman(fp_diff, spec_dist)
        metrics["repel_fp_spearman"] = float(s_corr)
        metrics["repel_fp_pearson"] = float(p_corr)

    return metrics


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
    """验证集完整评测 (覆盖五大步骤所有指标与辅助任务)。"""
    model.eval()
    val_losses: list[float] = []

    all_z_S1: list[torch.Tensor] = []
    all_z_S2: list[torch.Tensor] = []
    all_z_M: list[torch.Tensor] = []
    all_z_adduct: list[torch.Tensor] = []
    all_adducts: list[torch.Tensor] = []
    all_mol_fps: list[torch.Tensor] = []
    all_inchikeys: list[str] = []

    correct_adduct = 0
    total_adduct = 0
    correct_regime = 0
    total_regime = 0
    energy_mae_list: list[float] = []
    mass_mae_list: list[float] = []
    maccs_cosine_list: list[float] = []

    pbar = tqdm(val_loader, desc=f">> {desc}", leave=False)
    msm_loss_list: list[float] = []
    mmm_loss_list: list[float] = []

    for batch in pbar:
        batch_gpu: dict[str, Any] = {
            "S1": batch["S1"].to(device),
            "peak_mask1": batch["peak_mask1"].to(device),
            "conditions1": {k: v.to(device) for k, v in batch["conditions1"].items()},
            "molecule_fp": batch["molecule_fp"].to(device),
            "maccs_fp": batch["maccs_fp"].to(device),
            "smiles": batch.get("smiles", []),
            "inchikeys": batch.get("inchikeys", []),
        }
        if "S2" in batch:
            batch_gpu["S2"] = batch["S2"].to(device)
            batch_gpu["peak_mask2"] = batch["peak_mask2"].to(device)
            batch_gpu["conditions2"] = {k: v.to(device) for k, v in batch["conditions2"].items()}

        out = model(batch_gpu, compute_loss=True)
        losses = out["losses"]

        # 计算加权总损失
        total_loss = torch.tensor(0.0, device=device)
        for k, v in losses.items():
            short_k = k.replace("loss_", "")
            w = loss_weights.get(short_k, 1.0)
            total_loss = total_loss + w * v
        val_losses.append(total_loss.item())

        if "loss_spec_msm" in losses:
            msm_loss_list.append(losses["loss_spec_msm"].item())
        if "loss_mol_mmm" in losses:
            mmm_loss_list.append(losses["loss_mol_mmm"].item())

        # 收集表征 (控制最大评估样本数防止超显存)
        curr_collected = sum(x.shape[0] for x in all_z_S1)
        if curr_collected < max_eval_samples:
            all_z_S1.append(out["z_S"].cpu())
            if "z_adduct" in out:
                all_z_adduct.append(out["z_adduct"].cpu())
            if "z_M" in out:
                all_z_M.append(out["z_M"].cpu())
            if "z_S2" in out:
                all_z_S2.append(out["z_S2"].cpu())
            all_adducts.append(batch_gpu["conditions1"]["adduct_id"].cpu())
            all_mol_fps.append(batch["molecule_fp"])
            all_inchikeys.extend(batch.get("inchikeys", []))

        # 辅助任务：加合离子分类精度
        target_adduct = batch_gpu["conditions1"]["adduct_id"]
        pred_adduct = out["pred_adduct"].argmax(dim=-1)
        correct_adduct += (pred_adduct == target_adduct).sum().item()
        total_adduct += target_adduct.size(0)

        # 辅助任务：能量等级精度与连续回归 MAE
        target_regime = batch_gpu["conditions1"]["energy_regime"]
        pred_regime = out["pred_energy_regime"].argmax(dim=-1)
        correct_regime += (pred_regime == target_regime).sum().item()
        total_regime += target_regime.size(0)

        target_energy_val = batch_gpu["conditions1"]["energy_norm"]
        pred_energy_val = out["pred_energy_val"]
        energy_mae = F.l1_loss(pred_energy_val, target_energy_val).item()
        energy_mae_list.append(energy_mae)

        # 辅助任务：前体质量预测误差
        target_mass = batch_gpu["conditions1"]["exact_mass"] / 1000.0
        pred_mass = out["pred_exact_mass"]
        mass_mae_list.append(F.l1_loss(pred_mass, target_mass).item() * 1000.0)

        # 辅助任务：MACCS 官能团预测余弦相似度
        pred_maccs_prob = torch.sigmoid(out["pred_maccs"])
        target_maccs = batch_gpu["maccs_fp"]
        cosine_sim = F.cosine_similarity(pred_maccs_prob, target_maccs + 1e-8, dim=-1)
        maccs_cosine_list.append(cosine_sim.mean().item())

    # 基础汇总指标
    summary: dict[str, float] = {
        "val_loss": float(np.mean(val_losses)),
        "loss_spec_msm": float(np.mean(msm_loss_list)) if msm_loss_list else 0.0,
        "loss_mol_mmm": float(np.mean(mmm_loss_list)) if mmm_loss_list else 0.0,
        "acc_adduct": float(correct_adduct / max(total_adduct, 1) * 100.0),
        "acc_energy_regime": float(correct_regime / max(total_regime, 1) * 100.0),
        "mae_energy_norm": float(np.mean(energy_mae_list)),
        "mae_exact_mass_da": float(np.mean(mass_mae_list)),
        "maccs_cosine_sim": float(np.mean(maccs_cosine_list)),
    }

    # 聚合全局特征张量
    cat_S1 = torch.cat(all_z_S1, dim=0) if all_z_S1 else None
    cat_M = torch.cat(all_z_M, dim=0) if all_z_M else None
    cat_S2 = torch.cat(all_z_S2, dim=0) if all_z_S2 else None
    cat_adduct = torch.cat(all_adducts, dim=0) if all_adducts else None
    cat_fp = torch.cat(all_mol_fps, dim=0) if all_mol_fps else None

    # 计算批次内分子 Tanimoto 矩阵
    tanimoto_mat = None
    if cat_fp is not None:
        tanimoto_mat = compute_tanimoto_matrix(cat_fp)

    # 步骤 2 指标：双向跨模态零样本检索 (带化学等价真实判定)
    if cat_S1 is not None and cat_M is not None:
        ret_metrics = compute_retrieval_metrics(cat_S1, cat_M, inchikeys=all_inchikeys)
        summary.update(ret_metrics)

    # 步骤 3 指标：同分子跨能量一致性与指纹难负样本排斥
    if cat_S1 is not None and cat_S2 is not None:
        cross_metrics = compute_cross_energy_metrics(cat_S1, cat_S2, inchikeys=all_inchikeys, tanimoto_mat=tanimoto_mat)
        summary.update(cross_metrics)

    # 步骤 4 指标：同加合状态谱图聚类指标 (优先使用加合流形空间表征，若无则使用全局谱表征)
    cat_adduct_feat = torch.cat(all_z_adduct, dim=0) if all_z_adduct else cat_S1
    if cat_adduct_feat is not None and cat_adduct is not None:
        adduct_metrics = compute_adduct_clustering_metrics(cat_adduct_feat, cat_adduct)
        summary.update(adduct_metrics)

    # 步骤 5 指标：化学指纹连续软对齐相关性
    if cat_S1 is not None and cat_M is not None and tanimoto_mat is not None:
        fp_metrics = compute_tanimoto_alignment_metrics(cat_S1, cat_M, tanimoto_mat)
        summary.update(fp_metrics)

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
        self.csv_file = os.path.join(output_dir, "metrics_history.csv")
        self.csv_header_written = os.path.exists(self.csv_file)

        with open(self.master_log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 85}\n")
            f.write(f"实验启动时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"实验名称/模式: {mode_title}\n")
            f.write(f"子实验目录: {os.path.abspath(output_dir)}\n")
            f.write(f"{'=' * 85}\n")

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
            "cross_energy_top1": round(metrics.get("cross_energy_top1", 0.0), 2),
            "cross_energy_delta_cos": round(float(metrics.get("cross_energy_pos_cos") or 0.0) - float(metrics.get("cross_energy_neg_cos") or 0.0), 4),
            "repel_fp_spearman": round(metrics.get("repel_fp_spearman", 0.0), 4),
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


# =============================================================================
# 主训练脚本
# =============================================================================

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
                        help="跳过 Exp 1~5 简易基线架构消融，仅以 Exp 6 (Full Ours: MaskSpec+MaskMol+MorganAux) 为全量基线，并继续执行维度与深度的消融矩阵")
    parser.add_argument("--all-ablations", "--full-matrix", action="store_true",
                        help="一键启动全套消融大满贯 (默认架构 6 组 + 维度消融 + 谱图深度 + 分子深度，配合 --skip-arch 可只跑全量模型及其维度/深度矩阵)")
    parser.add_argument("--debug", action="store_true", help="启用调试模式 (少量数据快速试跑)")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖批次大小")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数 (建议 15~20 轮)")
    parser.add_argument("--lr", type=float, default=None, help="覆盖初始/最高峰值学习率 (默认从 config 读取或 5e-4)")
    parser.add_argument("--min-lr", type=float, default=None, help="覆盖最低学习率 (默认从 config 读取或 3e-5)")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="步级预热阶段占总步数比例 (默认 0.05，即前 5% 步数快速升温)")
    parser.add_argument("--scheduler", type=str, choices=["cosine", "onecycle", "linear"], default="cosine",
                        help="学习率动态调度策略: cosine (余弦退火), onecycle (单周期大步探索后退火), linear (线性退火)")
    parser.add_argument("--patience", type=int, default=None, help="早停容忍轮数 (默认从 config 读取或 5)")
    parser.add_argument("--device", type=str, default=None, help="指定设备 (cuda 或 cpu)")
    parser.add_argument("--all-spectra", action="store_true", help="启用全量 102 万张谱图训练 (读取 all_spectra.jsonl)")
    parser.add_argument("--use-subsets", action="store_true", help="强制从 80 个核心子集加载 (用于小数据量快速测试)")
    parser.add_argument("--max-records", type=int, default=None, help="最大抽样加载谱图记录数 (用于快速小规模测试)")
    parser.add_argument("--exp-name", type=str, default=None, help="自定义小实验名称 (创建专属子文件夹并输出独立日志)")
    parser.add_argument("--save-every-epoch", type=int, default=None, help="每隔多少轮保存一次模型检查点与细粒度评测 (默认 2)")
    parser.add_argument("--num-layers", type=int, default=None, help="覆盖双塔 Transformer 默认层数 (默认读取 config: 4)")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="指定统一总输出文件夹路径 (默认: checkpoints/pretrain_global_spectra)")
    parser.add_argument("--resume", nargs="?", const="auto", default=None,
                        help="启用断点续训。可指定已存在的检查点目录 (例如 checkpoints/pretrain_global_spectra_xxx)；若仅指定 --resume 则自动寻找最新的检查点目录。支持跳过已跑完的实验，并对被中断的实验无缝从上次的 Epoch 继续。")
    parser.add_argument("--no-depth", action="store_true", help="若指定，则仅执行架构消融，不执行额外深度消融")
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

    if args.all_spectra:
        cfg.data.spectra_file = "all_spectra.jsonl"
    elif args.use_subsets:
        cfg.data.spectra_file = None
    elif args.debug and not args.all_spectra:
        cfg.data.spectra_file = None

    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    elif args.debug and int(cfg.train.batch_size) > 32:
        cfg.train.batch_size = 16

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

    # 确定消融执行序列
    if args.all_ablations:
        experiments = []
        # 1. 架构消融组 (若指定 --skip-arch-ablations，则跳过 Exp 1~5，只保留 Exp 6 完整全量模型作为基准)
        arch_modes = [6] if args.skip_arch_ablations else [1, 2, 3, 4, 5, 6]
        for m in arch_modes:
            experiments.append({
                "ablation_mode": m,
                "hidden_dim": dim_default,
                "spec_layers": spec_l_default,
                "mol_layers": mol_l_default,
                "exp_type": exp_type_names[m],
                "title": mode_descs[m],
            })
        # 2. 向量维度消融 (以 Exp 6 为基准，测试其余维度)
        for d in target_dims:
            if d == dim_default:
                continue
            experiments.append({
                "ablation_mode": 6,
                "hidden_dim": d,
                "spec_layers": spec_l_default,
                "mol_layers": mol_l_default,
                "exp_type": f"dim_{d}",
                "title": f"【维度消融 Exp】输出表征向量 {d} 维 (Full Ours {spec_l_default}L+{mol_l_default}L)",
            })
        # 3. 谱图 Transformer 深度消融 (以 Exp 6 为基准，测试其余深度)
        for l in target_spec_depths:
            if l == spec_l_default:
                continue
            experiments.append({
                "ablation_mode": 6,
                "hidden_dim": dim_default,
                "spec_layers": l,
                "mol_layers": mol_l_default,
                "exp_type": f"spec_depth_{l}L",
                "title": f"【谱图深度消融 Exp】谱图 Transformer {l} 层 (Spec {l}L + Mol {mol_l_default}L, {dim_default}维)",
            })
        # 4. 分子 Transformer 深度消融 (以 Exp 6 为基准，测试其余深度)
        for l in target_mol_depths:
            if l == mol_l_default:
                continue
            experiments.append({
                "ablation_mode": 6,
                "hidden_dim": dim_default,
                "spec_layers": spec_l_default,
                "mol_layers": l,
                "exp_type": f"mol_depth_{l}L",
                "title": f"【分子深度消融 Exp】分子 Transformer {l} 层 (Spec {spec_l_default}L + Mol {l}L, {dim_default}维)",
            })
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
        if args.all_ablations:
            master_log(">> [全套消融大满贯流水线启动 (共 15 组实验)]")
            master_log("   - 包含: 架构消融 6 组 + 维度消融 3 组 + 谱图深度 3 组 + 分子深度 3 组")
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

    # 2. 一次性加载数据集 (在内存中复用，极大避免重复读取大文件造成 I/O 浪费)
    data_root = str(cfg.data.data_root)
    top_k = 5 if args.debug else int(cfg.data.top_k_subsets)
    if args.max_records is not None:
        max_records = int(args.max_records)
    elif args.debug:
        max_records = 1000
    else:
        max_records = cfg.data.get("max_records")

    if is_main_process:
        master_log(f">> 正在加载规范分子结构库 (molecule_structures.jsonl)...")
    mol_dict = load_molecule_index(os.path.join(data_root, "molecule_structures.jsonl"))
    if is_main_process:
        master_log(f">> 成功解析分子结构库: {len(mol_dict)} 个规范分子")

    spectra_file = cfg.data.get("spectra_file", None)
    if spectra_file and os.path.exists(os.path.join(data_root, spectra_file)):
        full_spec_path = os.path.join(data_root, spectra_file)
        if is_main_process:
            master_log(f">> [数据源: 全量单文件] 正在加载: {full_spec_path} ...")
        spectra_records = load_spectra_from_file(full_spec_path, max_records=max_records)
    else:
        if is_main_process:
            master_log(f">> [数据源: 核心子集抽样] 正在从 {data_root} 加载前 {top_k} 个核心加合-能量子集...")
        spectra_records = load_spectra_from_subsets(
            data_root=data_root,
            top_k_subsets=top_k,
            max_records=max_records,
        )
    if is_main_process:
        master_log(f">> 成功抽取实验质谱: {len(spectra_records)} 张")

    # 划分训练集与验证集 (必须使用 sorted 消除 Python 哈希种子随机化，并通过主进程广播保证各卡完全一致)
    if is_distributed:
        if is_main_process:
            set_seed(int(cfg.data.seed))
            all_keys = sorted(list(set(r.get("inchikey") for r in spectra_records if r.get("inchikey") in mol_dict)))
            np.random.shuffle(all_keys)
            val_size = max(1, int(len(all_keys) * float(cfg.data.val_ratio)))
            val_keys_list = all_keys[:val_size]
            train_keys_list = all_keys[val_size:]
            split_payload = [train_keys_list, val_keys_list]
        else:
            split_payload = [None, None]

        dist.broadcast_object_list(split_payload, src=0)
        train_keys = set(split_payload[0])
        val_keys = set(split_payload[1])
    else:
        set_seed(int(cfg.data.seed))
        all_keys = sorted(list(set(r.get("inchikey") for r in spectra_records if r.get("inchikey") in mol_dict)))
        np.random.shuffle(all_keys)
        val_size = max(1, int(len(all_keys) * float(cfg.data.val_ratio)))
        val_keys = set(all_keys[:val_size])
        train_keys = set(all_keys[val_size:])

    train_records = [r for r in spectra_records if r.get("inchikey") in train_keys]
    val_records = [r for r in spectra_records if r.get("inchikey") in val_keys]

    if is_distributed:
        # 校验所有 Rank 的训练记录数与批次数必须 100% 一致，杜绝末尾死锁
        cnt_tensor = torch.tensor(len(train_records), device=device)
        gathered_cnts = [torch.zeros_like(cnt_tensor) for _ in range(world_size)]
        dist.all_gather(gathered_cnts, cnt_tensor)
        distinct_cnts = set(int(c.item()) for c in gathered_cnts)
        if len(distinct_cnts) > 1:
            raise RuntimeError(f"DDP 各卡训练样本数不一致: {[int(c.item()) for c in gathered_cnts]}")
        if is_main_process:
            master_log(f">> [DDP 同步验证] 共 {world_size} 张 GPU 训练样本数 100% 对齐 (每张卡均为 {len(train_records)} 条)")

    if is_main_process:
        master_log(f">> 数据划分: 训练集 {len(train_keys)} 个分子 ({len(train_records)} 谱图), 验证集 {len(val_keys)} 个分子 ({len(val_records)} 谱图)\n")

    train_dataset = PretrainSpectraDataset(
        spectra_records=train_records,
        molecule_dict=mol_dict,
        max_peaks=int(cfg.data.max_peaks),
        multi_view=bool(cfg.data.multi_view),
    )
    val_dataset = PretrainSpectraDataset(
        spectra_records=val_records,
        molecule_dict=mol_dict,
        max_peaks=int(cfg.data.max_peaks),
        multi_view=bool(cfg.data.multi_view),
    )

    batch_size = int(cfg.train.batch_size)
    use_adduct_sampler = bool(cfg.train.get("use_adduct_sampler", True))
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
        aux_desc = "已开启 (Tanimoto软对齐+异质排斥)" if (ablation_mode in (5, 6)) else "未开启 (硬对比)"

        if is_main_process:
            logger.info(f"\n{'#' * 85}")
            logger.info(f"# [{idx}/{len(experiments)}] 启动实验: {mode_title}")
            logger.info(f"# 实验标识: {exp_type} | 维度: {exp_dim} | 谱图: {spec_arch_desc} | 分子: {mol_arch_desc} | 先验辅助: {aux_desc}")
            logger.info(f"# 归档目录: {output_dir}")
            if is_distributed:
                logger.info(f"# 硬件加速: 启用 DDP 分布式并行 (共 {world_size} 张 GPU)")
            else:
                logger.info(f"# 硬件设备: 单设备模式 ({device})")
            logger.info(f"{'#' * 85}")

        set_seed(int(cfg.data.seed) + ablation_mode * 10 + exp_spec_layers + exp_mol_layers)

        if is_distributed:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=True,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                sampler=train_sampler,
                collate_fn=pretrain_collate_fn,
                num_workers=2,
                pin_memory=True,
                drop_last=True,
            )
            loader_len_t = torch.tensor(len(train_loader), device=device)
            g_lens = [torch.zeros_like(loader_len_t) for _ in range(world_size)]
            dist.all_gather(g_lens, loader_len_t)
            if is_main_process:
                logger.info(f">> [DDP 批次同步] 共 {world_size} 张 GPU 每轮批次数 100% 对齐 (每张卡均为 {int(loader_len_t.item())} 批次)")
        elif use_adduct_sampler:
            sampler = AdductBatchSampler(
                train_dataset,
                batch_size=batch_size,
                samples_per_adduct=int(cfg.train.get("samples_per_adduct", 4)),
                shuffle=True,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_sampler=sampler,
                collate_fn=pretrain_collate_fn,
            )
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=pretrain_collate_fn,
                drop_last=True,
            )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=pretrain_collate_fn,
            num_workers=2,
            pin_memory=True,
            drop_last=False,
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
            if is_distributed:
                train_sampler.set_epoch(epoch)

            model.train()
            train_losses: list[float] = []
            pbar = tqdm(train_loader, desc=f"[{exp_type}] Epoch {epoch:02d}/{max_epochs:02d}") if is_main_process else train_loader

            for batch in pbar:
                batch_gpu = {
                    "S1": batch["S1"].to(device),
                    "peak_mask1": batch["peak_mask1"].to(device),
                    "conditions1": {k: v.to(device) for k, v in batch["conditions1"].items()},
                    "molecule_fp": batch["molecule_fp"].to(device),
                    "maccs_fp": batch["maccs_fp"].to(device),
                    "smiles": batch.get("smiles", []),
                    "inchikeys": batch.get("inchikeys", []),
                }
                if "S2" in batch:
                    batch_gpu["S2"] = batch["S2"].to(device)
                    batch_gpu["peak_mask2"] = batch["peak_mask2"].to(device)
                    batch_gpu["conditions2"] = {k: v.to(device) for k, v in batch["conditions2"].items()}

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
                        w = loss_weights.get(short_k, 1.0)
                        total_loss = total_loss + w * v

                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                train_losses.append(total_loss.item())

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

            avg_train_loss = float(np.mean(train_losses))

            # 验证集评估在主进程统一计算，防止多卡竞争显存与死锁
            raw_model = model.module if hasattr(model, "module") else model
            if is_main_process:
                val_metrics = evaluate(
                    raw_model,
                    val_loader,
                    device,
                    loss_weights,
                    desc=f"[{exp_type}] 验证集评测",
                )
                msm_log = f" | MSM重构损失={val_metrics.get('loss_spec_msm', 0.0):.4f}" if val_metrics.get("loss_spec_msm", 0.0) > 0 else ""
                logger.info(f"\n[Epoch {epoch:02d}/{max_epochs:02d} 评测报告 ({mode_title})]")
                logger.info(f"  - 总损失: Train={avg_train_loss:.4f} | Val={val_metrics['val_loss']:.4f}{msm_log}")
                logger.info(f"  - [步骤 2 检索] S->M R@1={val_metrics.get('recall_s2m@1', 0.0):.2f}% | R@5={val_metrics.get('recall_s2m@5', 0.0):.2f}% | MRR={val_metrics.get('mrr_s2m', 0.0):.4f} | M->S R@1={val_metrics.get('recall_m2s@1', 0.0):.2f}%")
                logger.info(f"  - [步骤 3 跨能量] 同分子跨能量 Top-1={val_metrics.get('cross_energy_top1', 0.0):.2f}%")
                logger.info(f"  - [步骤 4 同加合] 聚类比率={val_metrics.get('adduct_cluster_ratio', 0.0):.2f} | kNN准确率={val_metrics.get('adduct_knn_acc', 0.0):.2f}%")
                logger.info(f"  - [步骤 5 指纹对齐] Spearman={val_metrics.get('fp_align_spearman', 0.0):.4f} | 对齐MAE={val_metrics.get('fp_align_mae', 0.0):.4f}")
                logger.info(f"  - [辅助物理任务] 加合分类={val_metrics['acc_adduct']:.2f}% | 能量等级={val_metrics['acc_energy_regime']:.2f}% | 质量MAE={val_metrics['mae_exact_mass_da']:.2f} Da")

                logger.log_epoch_csv(epoch, avg_train_loss, val_metrics)

                # 记录本轮指标到专属 json 并加入全流程历史追踪列表
                epoch_data = {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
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
                        "train_loss": avg_train_loss,
                        "val_metrics": val_metrics,
                    }, epoch_dual_path)

                    epoch_spec_path = os.path.join(output_dir, f"spectra_encoder_epoch_{epoch:02d}.pt")
                    torch.save({
                        "epoch": epoch,
                        "ablation_mode": ablation_mode,
                        "spectra_encoder_state_dict": raw_model.spectra_encoder.state_dict(),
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
                        "best_metric": "recall_s2m@1",
                        "best_recall_1": best_recall_1,
                    }, dual_tower_path)

                    spectra_encoder_path = os.path.join(output_dir, "best_global_spectra_encoder.pt")
                    torch.save({
                        "epoch": epoch,
                        "ablation_mode": ablation_mode,
                        "spectra_encoder_state_dict": raw_model.spectra_encoder.state_dict(),
                        "val_metrics": val_metrics,
                        "hidden_dim": raw_model.hidden_dim,
                        "spec_layers": raw_model.spec_layers,
                        "best_metric": "recall_s2m@1",
                        "best_recall_1": best_recall_1,
                    }, spectra_encoder_path)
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
                        "latest_metrics": val_metrics,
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

