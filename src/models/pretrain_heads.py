"""全局谱表征预训练多任务头与双塔架构 (Pretraining Dual Tower & Multi-Task Heads)。

核心组件：
1. MoleculeEncoder: 增强型分子表征网络 (2048 维 Morgan ECFP4 + 166 维 MACCS 指纹融合与深层投影)；
2. BaselineSpectraEncoder & BaselineMoleculeEncoder: 消融对照基线；
3. 步骤 2：谱-分子跨模态对比损失 (Symmetric InfoNCE CLIP Loss) 与 4 组消融模式支持；
4. 步骤 3：同分子跨能量拉近 + 分子指纹异质性难负样本排斥 (Hard Negative Repel InfoNCE)；
5. 步骤 4：同加合状态谱图表征拉近监督对比损失 (Supervised Contrastive Loss for Adduct States)；
6. 步骤 5：基于分子化学指纹 Tanimoto 相似度的谱-分子软目标对齐蒸馏损失 (Soft-Target Distillation)；
7. 实验物理感知辅助预测头 (加合分类、能量等级与数值回归、前体质量回归、MACCS 重建)。
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets.condition_vocab import (
    NUM_ADDUCT_CLASSES,
    NUM_ENERGY_REGIMES,
)
from src.models.layers import MLP
from src.models.spectra_encoder import SpectraEncoder
from src.models.spectra_encoder_baseline import BaselineSpectraEncoder
from src.models.mol_encoder_baseline import BaselineMoleculeEncoder


class MoleculeEncoder(nn.Module):
    """增强型分子结构编码器：将 2048 维 Morgan ECFP4 与 166 维 MACCS 指纹编码为稠密分子表征 h_M。"""

    def __init__(self, hidden_dim: int, in_dim: int = 2048 + 166, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        """
        :param fp: (bs, in_dim) 的分子指纹浮点向量
        :return: (bs, hidden_dim) 的归一化分子表征向量
        """
        h = self.net(fp)
        h = self.proj(h)
        return F.normalize(h, p=2, dim=-1)


# =============================================================================
# 核心指标与损失函数 (Steps 2, 3, 4, 5)
# =============================================================================

def compute_tanimoto_matrix(fp: torch.Tensor, n_bits: int = 2048) -> torch.Tensor:
    """计算批次内分子指纹的两两 Tanimoto 相似度矩阵 (bs, bs)。

    :param fp: (bs, D) 二元指纹浮点张量
    :param n_bits: 用于计算 Tanimoto 的指纹位数 (默认截取前 2048 维 ECFP4)
    :return: (bs, bs) 连续数值 [0, 1] 的两两 Tanimoto 矩阵
    """
    if fp.shape[-1] >= n_bits:
        bits = (fp[:, :n_bits] > 0.5).float()
    else:
        bits = (fp > 0.5).float()

    intersection = bits @ bits.T  # (bs, bs)
    sums = bits.sum(dim=-1, keepdim=True)  # (bs, 1)
    union = sums + sums.T - intersection  # (bs, bs)
    tanimoto = intersection / union.clamp(min=1e-8)
    return tanimoto.clamp(0.0, 1.0)


def symmetric_infonce_loss(
    feat_a: torch.Tensor,
    feat_b: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """步骤 2：计算标准对称 InfoNCE 对比损失 (CLIP 损失)。"""
    logits_ab = (feat_a @ feat_b.T) / temperature
    logits_ba = logits_ab.T

    bs = feat_a.shape[0]
    labels = torch.arange(bs, device=feat_a.device)

    loss_ab = F.cross_entropy(logits_ab, labels)
    loss_ba = F.cross_entropy(logits_ba, labels)
    return 0.5 * (loss_ab + loss_ba)


def hard_negative_repel_contrastive_loss(
    feat_1: torch.Tensor,
    feat_2: torch.Tensor,
    tanimoto_sim: torch.Tensor,
    temperature: float = 0.07,
    repel_weight: float = 1.0,
) -> torch.Tensor:
    """步骤 3：拉近同分子不同能量视角，根据分子指纹差异对负样本施加排斥惩罚。

    对角线 (i, i) 为同分子不同碰撞能量或扰动视角 (正样本)；
    非对角线 (i, j) 负样本惩罚随化学差异 (1 - Tanimoto) 增强：
    logits_weighted_{ij} = logits_{ij} + log(1 + repel_weight * (1 - T_{ij}))

    :param feat_1: (bs, d) S1 归一化表征
    :param feat_2: (bs, d) S2 归一化表征
    :param tanimoto_sim: (bs, bs) 分子指纹 Tanimoto 相似度矩阵
    :param temperature: 温度超参
    :param repel_weight: 指纹异质性负样本排斥因子
    """
    bs = feat_1.shape[0]
    device = feat_1.device
    labels = torch.arange(bs, device=device)

    # 1. 基础余弦 logits
    logits_12 = (feat_1 @ feat_2.T) / temperature
    logits_21 = logits_12.T

    # 2. 构造负样本差异惩罚因子 (对角线为 0，非对角线为 (1 - T_{ij}))
    diff = (1.0 - tanimoto_sim).clamp(min=0.0, max=1.0)
    repel_penalty = torch.log1p(repel_weight * diff)
    repel_penalty.fill_diagonal_(0.0)

    # 3. 增强负样本在分母中的排斥力度
    weighted_12 = logits_12 + repel_penalty
    weighted_21 = logits_21 + repel_penalty.T

    loss_12 = F.cross_entropy(weighted_12, labels)
    loss_21 = F.cross_entropy(weighted_21, labels)
    return 0.5 * (loss_12 + loss_21)


def adduct_supervised_contrastive_loss(
    features: torch.Tensor,
    adduct_ids: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """步骤 4：拉近同一加合离子状态的谱图 (Supervised Contrastive Loss)。

    在 batch 内，凡具有相同 adduct_id 的非自身谱图均互为正样本，
    驱使编码器学习同一种离子化断裂机制的聚类流形。

    :param features: (bs, d) L2 归一化谱表征 z_S
    :param adduct_ids: (bs,) 整数加合类别索引
    :param temperature: 对比温度
    """
    bs = features.shape[0]
    if bs <= 1:
        return torch.tensor(0.0, device=features.device)

    # 两两余弦相似度
    sim = (features @ features.T) / temperature

    # 屏蔽对角线自身
    diag_mask = torch.eye(bs, dtype=torch.bool, device=features.device)
    sim_masked = sim.masked_fill(diag_mask, -1e4)

    # 找出相同加合类别且非自身的正样本掩码
    pos_mask = (adduct_ids.unsqueeze(1) == adduct_ids.unsqueeze(0)) & (~diag_mask)
    num_pos = pos_mask.sum(dim=1)
    valid_anchors = num_pos > 0

    if not valid_anchors.any():
        return torch.tensor(0.0, device=features.device)

    # 对所有负样本与正样本分母做 log_softmax
    log_probs = F.log_softmax(sim_masked, dim=-1)

    # 计算具有同加合正样本的锚点损失均值
    pos_log_probs = (log_probs * pos_mask.float()).sum(dim=1) / num_pos.clamp(min=1)
    loss = -pos_log_probs[valid_anchors].mean()
    return loss


def tanimoto_soft_alignment_loss(
    z_S: torch.Tensor,
    z_M: torch.Tensor,
    tanimoto_sim: torch.Tensor,
    temp_pred: float = 0.07,
    temp_target: float = 0.1,
) -> torch.Tensor:
    """步骤 5：根据分子指纹 Tanimoto 连续相似度对齐谱-分子几何拓扑 (Soft Distillation Loss)。

    1. 软交叉熵 (KL 散度)：逼近分子指纹相对概率分布；
    2. 相似度均方误差 (MSE)：逼近具体连续数值。

    :param z_S: (bs, d) 谱表征
    :param z_M: (bs, d) 分子表征
    :param tanimoto_sim: (bs, bs) 真实分子 Tanimoto 相似度矩阵
    """
    sim_pred = z_S @ z_M.T  # (bs, bs)

    # 目标分布与预测分布
    p_target_s2m = F.softmax(tanimoto_sim / temp_target, dim=-1)
    p_target_m2s = F.softmax(tanimoto_sim.T / temp_target, dim=-1)

    log_q_s2m = F.log_softmax(sim_pred / temp_pred, dim=-1)
    log_q_m2s = F.log_softmax(sim_pred.T / temp_pred, dim=-1)

    # KL / 交叉熵软对齐
    loss_soft_s2m = -(p_target_s2m * log_q_s2m).sum(dim=-1).mean()
    loss_soft_m2s = -(p_target_m2s * log_q_m2s).sum(dim=-1).mean()
    loss_soft = 0.5 * (loss_soft_s2m + loss_soft_m2s)

    # 连续值直接对齐
    loss_mse = F.mse_loss(sim_pred, tanimoto_sim)
    return loss_soft + 0.5 * loss_mse


# =============================================================================
# 预训练双塔与多任务整合模型
# =============================================================================

class PretrainSpectraDualTower(nn.Module):
    """全局谱表征多任务预训练顶层模型。

    支持 4 组消融模式 (ablation_mode):
    - 1: 我们的谱图编码器 vs 常规的分子编码器 (Our Spec vs Baseline Mol)
    - 2: 常规的谱图编码器 vs 我们的分子编码器 (Baseline Spec vs Our Mol)
    - 3: 常规的谱图编码器 vs 常规的分子编码器 (Baseline Spec vs Baseline Mol)
    - 4: 我们的谱图编码器 vs 我们的分子编码器 (Our Spec vs Our Mol - 完整方案)
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
        temperature: float = 0.07,
        num_adduct_classes: int = NUM_ADDUCT_CLASSES,
        fp_dim: int = 2048 + 166,
        ablation_mode: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ablation_mode = ablation_mode
        self.temperature = nn.Parameter(torch.tensor(temperature))

        # 1. 谱图编码器分支构建 (根据消融模式)
        if ablation_mode in (1, 4):
            # 我们的高分辨率物理感知 Transformer 谱图编码器
            self.spectra_encoder = SpectraEncoder(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_heads=num_heads,
                dropout=dropout,
                num_adducts=num_adduct_classes,
            )
        else:
            # 常规基准 MLP 谱图编码器
            self.spectra_encoder = BaselineSpectraEncoder(
                hidden_dim=hidden_dim,
                dropout=dropout,
            )

        # 2. 谱图全局表征投影头 (用于对比学习空间的对齐)
        self.spectra_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 3. 分子结构编码器分支构建 (根据消融模式)
        if ablation_mode in (2, 4):
            # 我们的多指纹残差归一化分子编码器 (ECFP4 + MACCS)
            self.molecule_encoder = MoleculeEncoder(
                hidden_dim=hidden_dim,
                in_dim=fp_dim,
                dropout=dropout,
            )
        else:
            # 常规基准单层/双层 MLP 分子编码器 (纯 ECFP4 2048 维)
            self.molecule_encoder = BaselineMoleculeEncoder(
                hidden_dim=hidden_dim,
                in_dim=2048,
                dropout=dropout,
            )

        # 4. 多任务物理条件与化学预测头 (从 g_S 预测)
        # 加合离子分类 (Top-K)
        self.head_adduct = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_adduct_classes),
        )
        # 离子极性分类 (0: pos, 1: neg)
        self.head_ion_mode = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        # 碰撞能量等级分类 (Low: 0, Mid: 1, High: 2)
        self.head_energy_regime = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, NUM_ENERGY_REGIMES),
        )
        # 碰撞能量数值回归 [0, 1]
        self.head_energy_val = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
        # 前体分子量回归 (预测 Exact Mass / 1000.0)
        self.head_exact_mass = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # 官能团指纹预测 (预测 166 维 MACCS 指纹是否存在)
        self.head_maccs = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 166),
        )

    def encode_spectrum(
        self,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
        conditions: Mapping[str, torch.Tensor] | None = None,
        precursor_mz: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向提取谱图特征。

        :return: (h_k, g_S, z_S)
            - h_k: 逐峰特征 (bs, K, d)
            - g_S: 全局谱表征 (bs, d)
            - z_S: 对比学习空间的 L2 归一化投影 (bs, d)
        """
        h_k, g_S = self.spectra_encoder(
            S, peak_mask, conditions=conditions, precursor_mz=precursor_mz
        )
        z_S = F.normalize(self.spectra_proj(g_S), p=2, dim=-1)
        return h_k, g_S, z_S

    def encode_molecule(self, fp: torch.Tensor) -> torch.Tensor:
        """提取分子表征。

        :param fp: (bs, in_dim) 分子指纹
        :return: (bs, d) 归一化分子表征
        """
        return self.molecule_encoder(fp)

    def forward(
        self,
        batch: Mapping[str, Any],
        compute_loss: bool = True,
    ) -> dict[str, Any]:
        """多任务前向与联合损失计算。

        支持单谱输入或同分子双谱视角 (S1, S2) 输入。
        包含步骤 2、3、4、5 完整损失与实验物理感知多任务损失。
        """
        device = next(self.parameters()).device
        temp = self.temperature.clamp(min=0.01, max=0.5)

        # 1. 第一视角谱图 S1 编码 (预训练期严格从裸谱提取物理特征)
        S1 = batch["S1"]
        mask1 = batch["peak_mask1"]
        cond1 = batch.get("conditions1")
        h_k1, g_S1, z_S1 = self.encode_spectrum(S1, mask1, conditions=None)

        out: dict[str, Any] = {
            "h_k": h_k1,
            "g_S": g_S1,
            "z_S": z_S1,
        }

        # 预测头计算 (在 S1 的全局表征 g_S1 上计算)
        pred_adduct = self.head_adduct(g_S1)
        pred_mode = self.head_ion_mode(g_S1)
        pred_energy_regime = self.head_energy_regime(g_S1)
        pred_energy_val = self.head_energy_val(g_S1).squeeze(-1)
        pred_exact_mass = self.head_exact_mass(g_S1).squeeze(-1)
        pred_maccs = self.head_maccs(g_S1)

        out.update(
            pred_adduct=pred_adduct,
            pred_mode=pred_mode,
            pred_energy_regime=pred_energy_regime,
            pred_energy_val=pred_energy_val,
            pred_exact_mass=pred_exact_mass,
            pred_maccs=pred_maccs,
        )

        if not compute_loss:
            return out

        # 2. 计算批次内分子指纹 Tanimoto 连续相似度矩阵 (步骤 3, 5 所需)
        tanimoto_matrix = None
        if "molecule_fp" in batch:
            tanimoto_matrix = compute_tanimoto_matrix(batch["molecule_fp"])
            out["tanimoto_matrix"] = tanimoto_matrix

        # 3. 损失函数集合计算
        losses: dict[str, torch.Tensor] = {}

        # 3.1 辅助任务：实验物理条件感知预测损失
        if cond1 is not None:
            # 加合离子分类
            target_adduct = cond1["adduct_id"]
            losses["loss_adduct"] = F.cross_entropy(pred_adduct, target_adduct)

            # 离子极性分类 (忽略 unknown=2 样本)
            target_mode = cond1["ion_mode"]
            valid_mode = target_mode < 2
            if valid_mode.any():
                losses["loss_mode"] = F.cross_entropy(
                    pred_mode[valid_mode], target_mode[valid_mode]
                )
            else:
                losses["loss_mode"] = torch.tensor(0.0, device=device)

            # 碰撞能量等级分类
            target_regime = cond1["energy_regime"]
            losses["loss_energy_regime"] = F.cross_entropy(
                pred_energy_regime, target_regime
            )

            # 碰撞能量连续值回归
            target_energy_val = cond1["energy_norm"]
            losses["loss_energy_val"] = F.smooth_l1_loss(
                pred_energy_val, target_energy_val
            )

            # 前体质量回归 (归一化到除以 1000.0)
            target_mass = cond1["exact_mass"] / 1000.0
            losses["loss_mass"] = F.smooth_l1_loss(pred_exact_mass, target_mass)

        # 3.2 辅助任务：官能团指纹重建损失 (MACCS 166 维)
        if "maccs_fp" in batch:
            target_maccs = batch["maccs_fp"].float()
            losses["loss_maccs"] = F.binary_cross_entropy_with_logits(
                pred_maccs, target_maccs
            )

        # 3.3 步骤 2：谱-分子跨模态对比损失 (S1 与 Molecule)
        if "molecule_fp" in batch:
            z_M = self.encode_molecule(batch["molecule_fp"])
            out["z_M"] = z_M
            losses["loss_clip"] = symmetric_infonce_loss(z_S1, z_M, temperature=temp)

        # 3.4 步骤 3：拉近同分子不同能量视角，拉远指纹不同的分子 (带 Tanimoto 排斥惩罚的对比损失)
        if "S2" in batch and batch["S2"] is not None:
            S2 = batch["S2"]
            mask2 = batch["peak_mask2"]
            _, _, z_S2 = self.encode_spectrum(S2, mask2, conditions=None)
            out["z_S2"] = z_S2

            if tanimoto_matrix is not None:
                losses["loss_cross_cond"] = hard_negative_repel_contrastive_loss(
                    z_S1, z_S2, tanimoto_sim=tanimoto_matrix, temperature=temp, repel_weight=1.0
                )
            else:
                losses["loss_cross_cond"] = symmetric_infonce_loss(
                    z_S1, z_S2, temperature=temp
                )

        # 3.5 步骤 4：拉近同一加合状态的谱图 (Adduct Supervised Contrastive Loss)
        if cond1 is not None and "adduct_id" in cond1:
            losses["loss_adduct_supcon"] = adduct_supervised_contrastive_loss(
                z_S1, cond1["adduct_id"], temperature=0.1
            )

        # 3.6 步骤 5：根据分子指纹软相似度拉近谱图和分子的拓扑分布 (Soft Alignment Distillation)
        if "z_M" in out and tanimoto_matrix is not None:
            losses["loss_fp_soft"] = tanimoto_soft_alignment_loss(
                z_S1, out["z_M"], tanimoto_sim=tanimoto_matrix, temp_pred=temp, temp_target=0.1
            )

        out["losses"] = losses
        return out
