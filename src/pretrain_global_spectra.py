"""全局谱表征多任务预训练脚本 (Global Spectra Representation Pre-training)。

支持完整的五步预训练方案与消融实验体系：
1. 谱图编码器与分子编码器联合预训练；
2. 跨模态对比学习 (4 组消融模式：Our Spec vs Base Mol, Base Spec vs Our Mol, Base Spec vs Base Mol, Our Spec vs Our Mol)；
3. 同分子跨能量拉近 + 分子指纹异质性难负样本强排斥；
4. 同加合离子状态谱图表征拉近 (Supervised Contrastive Learning)；
5. 基于分子化学指纹 Tanimoto 连续相似度的谱-分子几何拓扑蒸馏对齐。

用法示例：
    # 完整方案预训练 (默认模式 4)
    python -m src.pretrain_global_spectra --config configs/pretrain_global_spectra.yaml

    # 运行 4 组对比消融实验之一 (例如模式 1)
    python -m src.pretrain_global_spectra --ablation 1 --debug

    # 调试模式 (快速验证)
    python -m src.pretrain_global_spectra --debug
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any

# 处理 Windows OpenMP 冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    topk: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """步骤 2 评估指标：计算谱-分子双向零样本检索 Recall@K 与 MRR。

    :param z_S: (N, d) 归一化谱图表征
    :param z_M: (N, d) 归一化分子表征 (对角线为真实配对正样本)
    """
    sim_matrix = z_S @ z_M.T  # (N, N)
    N = sim_matrix.shape[0]
    labels = torch.arange(N, device=sim_matrix.device)

    # 谱检索分子 (Spectrum -> Molecule)
    _, top_indices = sim_matrix.topk(min(max(topk), N), dim=-1)
    metrics: dict[str, float] = {}
    for k in topk:
        if k <= N:
            correct = (top_indices[:, :k] == labels.unsqueeze(1)).any(dim=-1).float().mean()
            metrics[f"recall_s2m@{k}"] = float(correct.item() * 100.0)

    # 计算 MRR (Mean Reciprocal Rank)
    ranks = (sim_matrix.argsort(dim=-1, descending=True) == labels.unsqueeze(1)).nonzero(as_tuple=True)[1]
    mrr_s2m = (1.0 / (ranks.float() + 1.0)).mean().item()
    metrics["mrr_s2m"] = float(mrr_s2m)

    # 分子检索谱图 (Molecule -> Spectrum)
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
    tanimoto_mat: torch.Tensor | None = None,
) -> dict[str, float]:
    """步骤 3 评估指标：同分子跨能量一致性与异质指纹分子排斥效果。"""
    sim_matrix = z_S1 @ z_S2.T  # (N, N)
    N = sim_matrix.shape[0]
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
    sim_no_self = sim.masked_fill(diag_mask, -1e9)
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
) -> dict[str, float]:
    """验证集完整评测 (覆盖五大步骤所有指标与辅助任务)。"""
    model.eval()
    val_losses: list[float] = []

    all_z_S1: list[torch.Tensor] = []
    all_z_S2: list[torch.Tensor] = []
    all_z_M: list[torch.Tensor] = []
    all_adducts: list[torch.Tensor] = []
    all_mol_fps: list[torch.Tensor] = []

    correct_adduct = 0
    total_adduct = 0
    correct_regime = 0
    total_regime = 0
    energy_mae_list: list[float] = []
    mass_mae_list: list[float] = []
    maccs_cosine_list: list[float] = []

    for batch in val_loader:
        batch_gpu: dict[str, Any] = {
            "S1": batch["S1"].to(device),
            "peak_mask1": batch["peak_mask1"].to(device),
            "conditions1": {k: v.to(device) for k, v in batch["conditions1"].items()},
            "molecule_fp": batch["molecule_fp"].to(device),
            "maccs_fp": batch["maccs_fp"].to(device),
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

        # 收集表征 (控制最大评估样本数防止超显存)
        curr_collected = sum(x.shape[0] for x in all_z_S1)
        if curr_collected < max_eval_samples:
            all_z_S1.append(out["z_S"].cpu())
            if "z_M" in out:
                all_z_M.append(out["z_M"].cpu())
            if "z_S2" in out:
                all_z_S2.append(out["z_S2"].cpu())
            all_adducts.append(batch_gpu["conditions1"]["adduct_id"].cpu())
            all_mol_fps.append(batch["molecule_fp"])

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

    # 步骤 2 指标：双向跨模态零样本检索
    if cat_S1 is not None and cat_M is not None:
        ret_metrics = compute_retrieval_metrics(cat_S1, cat_M)
        summary.update(ret_metrics)

    # 步骤 3 指标：同分子跨能量一致性与指纹难负样本排斥
    if cat_S1 is not None and cat_S2 is not None:
        cross_metrics = compute_cross_energy_metrics(cat_S1, cat_S2, tanimoto_mat)
        summary.update(cross_metrics)

    # 步骤 4 指标：同加合状态谱图聚类指标
    if cat_S1 is not None and cat_adduct is not None:
        adduct_metrics = compute_adduct_clustering_metrics(cat_S1, cat_adduct)
        summary.update(adduct_metrics)

    # 步骤 5 指标：化学指纹连续软对齐相关性
    if cat_S1 is not None and cat_M is not None and tanimoto_mat is not None:
        fp_metrics = compute_tanimoto_alignment_metrics(cat_S1, cat_M, tanimoto_mat)
        summary.update(fp_metrics)

    return summary


# =============================================================================
# 主训练脚本
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="全局谱表征多任务预训练 (Global Spectra Pretraining)")
    parser.add_argument("--config", type=str, default="configs/pretrain_global_spectra.yaml", help="配置文件路径")
    parser.add_argument("--ablation", type=int, choices=[1, 2, 3, 4], default=None,
                        help="消融实验模式: 1(Our Spec vs Base Mol), 2(Base Spec vs Our Mol), 3(Base Spec vs Base Mol), 4(Full Model)")
    parser.add_argument("--debug", action="store_true", help="启用调试模式 (少量数据快速试跑)")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖批次大小")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="覆盖初始学习率")
    parser.add_argument("--device", type=str, default=None, help="指定设备 (cuda 或 cpu)")
    args = parser.parse_args()

    # 1. 加载配置与命令行覆盖
    cfg = OmegaConf.load(args.config)
    if args.ablation is not None:
        cfg.model.ablation_mode = args.ablation
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.epochs is not None:
        cfg.train.max_epochs = args.epochs
    if args.lr is not None:
        cfg.train.lr = args.lr
    if args.device is not None:
        cfg.train.device = args.device

    ablation_mode = int(cfg.model.get("ablation_mode", 4))
    ablation_descs = {
        1: "【消融 1】我们的谱图编码器 vs 常规分子编码器 (Our Spec vs Base Mol)",
        2: "【消融 2】常规谱图编码器 vs 我们的分子编码器 (Base Spec vs Our Mol)",
        3: "【消融 3】常规谱图编码器 vs 常规分子编码器 (Base Spec vs Base Mol)",
        4: "【完整方案】我们的谱图编码器 vs 我们的分子编码器 (Our Spec vs Our Mol)",
    }
    mode_title = ablation_descs.get(ablation_mode, f"Custom Mode {ablation_mode}")

    set_seed(int(cfg.data.seed))
    device = get_device(str(cfg.train.device))
    print(f"=== [全局谱表征预训练] 模式: {mode_title} | 设备: {device} ===")

    # 2. 加载数据集
    data_root = str(cfg.data.data_root)
    top_k = 5 if args.debug else int(cfg.data.top_k_subsets)
    max_records = 1000 if args.debug else cfg.data.get("max_records")

    print(f">> 正在从 {data_root} 加载分子结构与前 {top_k} 个核心加合-能量子集...")
    mol_dict = load_molecule_index(os.path.join(data_root, "molecule_structures.jsonl"))
    print(f">> 成功解析分子结构库: {len(mol_dict)} 个规范分子")

    spectra_file = cfg.data.get("spectra_file", None)
    if spectra_file and os.path.exists(os.path.join(data_root, spectra_file)):
        full_spec_path = os.path.join(data_root, spectra_file)
        print(f">> 正在从指定单文件加载实验质谱: {full_spec_path} ...")
        spectra_records = load_spectra_from_file(full_spec_path, max_records=max_records)
    else:
        spectra_records = load_spectra_from_subsets(
            data_root=data_root,
            top_k_subsets=top_k,
            max_records=max_records,
        )
    print(f">> 成功抽取实验质谱: {len(spectra_records)} 张")

    # 划分训练集与验证集 (严格按分子结构切分)
    all_keys = list(set(r.get("inchikey") for r in spectra_records if r.get("inchikey") in mol_dict))
    np.random.shuffle(all_keys)
    val_size = max(1, int(len(all_keys) * float(cfg.data.val_ratio)))
    val_keys = set(all_keys[:val_size])
    train_keys = set(all_keys[val_size:])

    train_records = [r for r in spectra_records if r.get("inchikey") in train_keys]
    val_records = [r for r in spectra_records if r.get("inchikey") in val_keys]
    print(f">> 数据划分: 训练集 {len(train_keys)} 个分子 ({len(train_records)} 谱图), 验证集 {len(val_keys)} 个分子 ({len(val_records)} 谱图)")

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

    # 步骤 4 加合平衡采样器集成
    use_adduct_sampler = bool(cfg.train.get("use_adduct_sampler", True))
    if use_adduct_sampler:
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
        drop_last=False,
    )

    # 3. 构建模型 (传入 ablation_mode)
    print(f">> 初始化 PretrainSpectraDualTower (消融模式: {ablation_mode})...")
    model = PretrainSpectraDualTower(
        hidden_dim=int(cfg.model.hidden_dim),
        num_layers=int(cfg.model.num_layers),
        num_heads=int(cfg.model.num_heads),
        dropout=float(cfg.model.dropout),
        temperature=float(cfg.model.temperature),
        ablation_mode=ablation_mode,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f">> 可训练参数总量: {total_params:,} ({total_params / 1e6:.2f} M)")

    # 4. 优化器与学习率调度器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )
    max_epochs = 2 if args.debug else int(cfg.train.max_epochs)
    warmup_epochs = int(cfg.train.warmup_epochs)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch - warmup_epochs) / float(max(max_epochs - warmup_epochs, 1))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    loss_weights: dict[str, float] = {k: float(v) for k, v in cfg.loss_weights.items()}
    output_dir = os.path.join(str(cfg.output.checkpoint_dir), f"ablation_mode_{ablation_mode}")
    os.makedirs(output_dir, exist_ok=True)

    best_val_loss = float("inf")
    best_recall_s2m1 = 0.0

    # 5. 预训练主循环
    print(f"\n================== 开始预训练: {mode_title} =================")
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses: list[float] = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{max_epochs:02d}")

        for batch in pbar:
            batch_gpu = {
                "S1": batch["S1"].to(device),
                "peak_mask1": batch["peak_mask1"].to(device),
                "conditions1": {k: v.to(device) for k, v in batch["conditions1"].items()},
                "molecule_fp": batch["molecule_fp"].to(device),
                "maccs_fp": batch["maccs_fp"].to(device),
            }
            if "S2" in batch:
                batch_gpu["S2"] = batch["S2"].to(device)
                batch_gpu["peak_mask2"] = batch["peak_mask2"].to(device)
                batch_gpu["conditions2"] = {k: v.to(device) for k, v in batch["conditions2"].items()}

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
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

            train_losses.append(total_loss.item())

            pbar.set_postfix({
                "loss": f"{total_loss.item():.3f}",
                "clip": f"{losses.get('loss_clip', torch.tensor(0.0)).item():.3f}",
                "cross": f"{losses.get('loss_cross_cond', torch.tensor(0.0)).item():.3f}",
                "ad_sup": f"{losses.get('loss_adduct_supcon', torch.tensor(0.0)).item():.3f}",
                "fp_soft": f"{losses.get('loss_fp_soft', torch.tensor(0.0)).item():.3f}",
            })

        scheduler.step()
        avg_train_loss = float(np.mean(train_losses))

        # 6. 验证与全套指标评测
        val_metrics = evaluate(model, val_loader, device, loss_weights)
        print(f"\n[Epoch {epoch:02d} 评测报告 ({mode_title})]")
        print(f"  - 总损失: Train={avg_train_loss:.4f} | Val={val_metrics['val_loss']:.4f}")
        print(f"  - [步骤 2 跨模态检索] S->M Recall@1={val_metrics.get('recall_s2m@1', 0.0):.2f}% | Recall@5={val_metrics.get('recall_s2m@5', 0.0):.2f}% | MRR={val_metrics.get('mrr_s2m', 0.0):.4f}")
        print(f"  - [步骤 2 跨模态检索] M->S Recall@1={val_metrics.get('recall_m2s@1', 0.0):.2f}% | Recall@5={val_metrics.get('recall_m2s@5', 0.0):.2f}% | MRR={val_metrics.get('mrr_m2s', 0.0):.4f}")
        print(f"  - [步骤 3 跨能量/排斥] 同分子跨能量 Top-1={val_metrics.get('cross_energy_top1', 0.0):.2f}% | 正负相似度差={val_metrics.get('cross_energy_pos_cos', 0.0) - val_metrics.get('cross_energy_neg_cos', 0.0):.4f}")
        if "repel_fp_spearman" in val_metrics:
            print(f"  - [步骤 3 难负样本排斥] 指纹差异与谱图距离相关性 Spearman={val_metrics['repel_fp_spearman']:.4f}")
        print(f"  - [步骤 4 同加合聚类] 类内余弦={val_metrics.get('adduct_intra_cos', 0.0):.4f} | 类间余弦={val_metrics.get('adduct_inter_cos', 0.0):.4f} | 聚类比率={val_metrics.get('adduct_cluster_ratio', 0.0):.2f} | kNN准确率={val_metrics.get('adduct_knn_acc', 0.0):.2f}%")
        print(f"  - [步骤 5 指纹软对齐] 谱-分子与指纹相关性 Spearman={val_metrics.get('fp_align_spearman', 0.0):.4f} | Pearson={val_metrics.get('fp_align_pearson', 0.0):.4f} | 对齐MAE={val_metrics.get('fp_align_mae', 0.0):.4f}")
        print(f"  - [辅助物理任务] 加合分类={val_metrics['acc_adduct']:.2f}% | 能量等级={val_metrics['acc_energy_regime']:.2f}% | 能量MAE={val_metrics['mae_energy_norm']:.4f} | 质量MAE={val_metrics['mae_exact_mass_da']:.2f} Da")

        # 7. 保存当前消融模式的指标与检查点
        metrics_file = os.path.join(output_dir, "eval_metrics.json")
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump({
                "ablation_mode": ablation_mode,
                "mode_title": mode_title,
                "epoch": epoch,
                "metrics": val_metrics,
            }, f, indent=2, ensure_ascii=False)

        curr_loss = val_metrics["val_loss"]
        if curr_loss < best_val_loss:
            best_val_loss = curr_loss

            # 保存完整双塔模型
            dual_tower_path = os.path.join(output_dir, "best_pretrain_dual_tower.pt")
            torch.save({
                "epoch": epoch,
                "ablation_mode": ablation_mode,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_metrics,
            }, dual_tower_path)

            # 保存核心 SpectraEncoder 权重 (供下游 FEG-Diff 扩散模型即插即用)
            spectra_encoder_path = os.path.join(output_dir, "best_global_spectra_encoder.pt")
            torch.save({
                "epoch": epoch,
                "ablation_mode": ablation_mode,
                "spectra_encoder_state_dict": model.spectra_encoder.state_dict(),
                "val_metrics": val_metrics,
                "hidden_dim": model.hidden_dim,
            }, spectra_encoder_path)
            print(f"  [+] 已更新该消融模式最优检查点: {spectra_encoder_path}")

    print(f"\n================== 预训练完成: {mode_title} =================")
    print(f"检查点与评测指标已归档至: {output_dir}")


if __name__ == "__main__":
    main()
