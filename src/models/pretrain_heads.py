"""全局谱表征预训练多任务头与双塔架构 (Pretraining Dual Tower & Multi-Task Heads)。

支持 6 组消融模式与灵活超参数配置 (隐藏维度 128/256/512/768，双塔深度 2L/4L/6L/8L)：
- 模式 1 (BaseSpec_MorganFP): 常规加权谱图编码器 vs Morgan 指纹编码器 (无外部先验)
- 模式 2 (MaskSpec_MorganFP): 掩码谱图 Transformer vs Morgan 指纹编码器 (无外部先验)
- 模式 3 (BaseSpec_MaskMol): 常规加权谱图编码器 vs 掩码分子 Transformer (无外部先验)
- 模式 4 (MaskSpec_MaskMol_NoAux): 掩码谱图 Transformer vs 掩码分子 Transformer (无外部先验)
- 模式 5 (BaseSpec_MaskMol_MorganAux): 常规加权谱图编码器 vs 掩码分子 Transformer (开启 Morgan 指纹相似度辅助)
- 模式 6 (Full_Ours): 掩码谱图 Transformer vs 掩码分子 Transformer (开启 Morgan 指纹相似度辅助 - 完整方案)

损失体系：
1. loss_spec_msm: 掩码谱图建模 (MSM Scheme A: 连续 m/z 与丰度物理回归损失)；
2. loss_clip: 谱-分子双塔对称跨模态对比损失 (Symmetric InfoNCE)；
3. loss_cross_cond: 同分子跨能量拉近，若开启 Morgan 辅助则施加基于化学指纹差异的异质负样本自适应加权排斥 (容忍相似假负样本，强排斥异质无关分子)；
4. loss_adduct_supcon: 同加合状态谱图表征拉近监督对比损失；
5. loss_fp_soft: 基于分子化学指纹 Tanimoto 连续相似度的谱-分子几何拓扑软对齐蒸馏损失；
6. loss_mol_mmm & loss_mol_mass: 分子端原子掩码重构与自身精确质量回归；
7. 实验物理感知辅助预测头 (加合分类、极性分类、能量等级与数值回归、母离子质量回归、MACCS 重建)。
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from src.datasets.condition_vocab import (
    NUM_ADDUCT_CLASSES,
    NUM_ENERGY_REGIMES,
    UNK_ADDUCT_ID,
)
from src.models.layers import MLP
from src.models.spectra_encoder import SpectraEncoder
from src.models.spectra_encoder_baseline import BaselineSpectraEncoder
from src.models.mol_encoder_baseline import MorganFingerprintEncoder, BaselineMoleculeEncoder
from src.models.mol_transformer import (
    MaskedMolecularTransformer,
    MolecularTransformerEncoder,
    SMILES_TOKENS,
    SMILES_VOCAB,
    tokenize_smiles,
)

# 别名兼容
MoleculeEncoder = MaskedMolecularTransformer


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


class GatherLayer(torch.autograd.Function):
    """分布式跨卡特征汇总，且全规约反向传播梯度 (防止跨卡负样本梯度被丢弃)。"""

    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(input_tensor)
        world_size = dist.get_world_size()
        output_list = [torch.zeros_like(input_tensor) for _ in range(world_size)]
        dist.all_gather(output_list, input_tensor)
        return torch.cat(output_list, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # 全卡规约求和：保证每张卡均能接收到来自其余所有卡负样本的完整梯度惩罚
        grad_out_sum = grad_output.contiguous()
        dist.all_reduce(grad_out_sum, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        chunks = grad_out_sum.chunk(world_size, dim=0)
        return chunks[rank]


def ddp_gather_tensor(x: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and torch.is_grad_enabled():
        try:
            import torch.distributed.nn as dist_nn
            out_list = dist_nn.all_gather(x)
            return torch.cat(out_list, dim=0)
        except Exception:
            return GatherLayer.apply(x)
    return x


def symmetric_infonce_loss(
    feat_a: torch.Tensor,
    feat_b: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """步骤 2：计算标准对称 InfoNCE 对比损失 (支持分布式 DDP 跨卡聚合负样本)。"""
    bs = feat_a.shape[0]
    device = feat_a.device

    if dist.is_available() and dist.is_initialized() and torch.is_grad_enabled():
        rank = dist.get_rank()
        all_a = ddp_gather_tensor(feat_a)
        all_b = ddp_gather_tensor(feat_b)
        logits_ab = (feat_a @ all_b.T) / temperature
        logits_ba = (feat_b @ all_a.T) / temperature
        labels = torch.arange(rank * bs, (rank + 1) * bs, device=device)
    else:
        logits_ab = (feat_a @ feat_b.T) / temperature
        logits_ba = logits_ab.T
        labels = torch.arange(bs, device=device)

    loss_ab = F.cross_entropy(logits_ab, labels)
    loss_ba = F.cross_entropy(logits_ba, labels)
    return 0.5 * (loss_ab + loss_ba)


def chemical_aware_cross_energy_contrastive_loss(
    feat_1: torch.Tensor,
    feat_2: torch.Tensor,
    tanimoto_sim: torch.Tensor,
    temperature: float = 0.07,
    repel_weight: float = 1.0,
) -> torch.Tensor:
    """步骤 3：同分子跨能量视角一致性拉近 + 基于化学相似度的负样本重加权对比损失。

    化学流形保护机制：
    1. 正样本对角线 (i, i)：来自同一个分子的不同碰撞能量质谱视角 (S1, S2)，强制拉近以学习碰撞能量不变性；
    2. 负样本非对角线 (i, j)：来自不同分子的质谱对：
       - 当分子结构高度相似 (T_{ij} -> 1, 如结构异构体/同系物) 时，两者碎片峰天然高度重叠。
         标准对比学习会强行推开它们（即假负样本恶性排斥 False Negative Repulsion），破坏化学属性平滑性。
         此处额外排斥惩罚为 0，软化对其排斥；
       - 当分子结构完全不相关 (T_{ij} -> 0) 时，两者的谱图若在表征空间靠拢属于严重的几何折叠错误，
         施加最大惩罚权重 (log(1 + w * 1))，强力将其推开。
    公式：
        weighted_logits_{ij} = logits_{ij} + log(1 + repel_weight * (1 - T_{ij}))
    """
    bs = feat_1.shape[0]
    device = feat_1.device
    labels = torch.arange(bs, device=device)

    logits_12 = (feat_1 @ feat_2.T) / temperature
    logits_21 = logits_12.T

    sim = tanimoto_sim.to(device)
    diff = (1.0 - sim).clamp(min=0.0, max=1.0)
    repel_penalty = torch.log1p(repel_weight * diff)
    repel_penalty.fill_diagonal_(0.0)

    weighted_12 = logits_12 + repel_penalty
    weighted_21 = logits_21 + repel_penalty.T

    loss_12 = F.cross_entropy(weighted_12, labels)
    loss_21 = F.cross_entropy(weighted_21, labels)
    return 0.5 * (loss_12 + loss_21)


# 保持兼容别名
hard_negative_repel_contrastive_loss = chemical_aware_cross_energy_contrastive_loss


def adduct_supervised_contrastive_loss(
    features: torch.Tensor,
    adduct_ids: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """步骤 4：拉近同一加合离子状态的谱图 (Supervised Contrastive Loss)。"""
    bs = features.shape[0]
    if bs <= 1:
        return torch.tensor(0.0, device=features.device)

    sim = (features @ features.T) / temperature
    diag_mask = torch.eye(bs, dtype=torch.bool, device=features.device)
    sim_masked = sim.masked_fill(diag_mask, -1e4)

    valid_adduct = (adduct_ids != UNK_ADDUCT_ID)
    pos_mask = (
        (adduct_ids.unsqueeze(1) == adduct_ids.unsqueeze(0))
        & (~diag_mask)
        & valid_adduct.unsqueeze(1)
        & valid_adduct.unsqueeze(0)
    )
    num_pos = pos_mask.sum(dim=1)
    valid_anchors = num_pos > 0

    if not valid_anchors.any():
        return 0.0 * features.sum()

    log_probs = F.log_softmax(sim_masked, dim=-1)
    pos_log_probs = (log_probs * pos_mask.float()).sum(dim=1) / num_pos.clamp(min=1)
    return -pos_log_probs[valid_anchors].mean()


def tanimoto_soft_alignment_loss(
    z_S: torch.Tensor,
    z_M: torch.Tensor,
    tanimoto_sim: torch.Tensor,
    temp_pred: float = 0.07,
    temp_target: float = 0.1,
) -> torch.Tensor:
    """步骤 5：根据分子指纹 Tanimoto 连续相似度对齐谱-分子几何拓扑 (Soft Distillation Loss)。"""
    sim_pred = z_S @ z_M.T  # (bs, bs)

    p_target_s2m = F.softmax(tanimoto_sim / temp_target, dim=-1)
    p_target_m2s = F.softmax(tanimoto_sim.T / temp_target, dim=-1)

    log_q_s2m = F.log_softmax(sim_pred / temp_pred, dim=-1)
    log_q_m2s = F.log_softmax(sim_pred.T / temp_pred, dim=-1)

    loss_soft_s2m = -(p_target_s2m * log_q_s2m).sum(dim=-1).mean()
    loss_soft_m2s = -(p_target_m2s * log_q_m2s).sum(dim=-1).mean()
    loss_soft = 0.5 * (loss_soft_s2m + loss_soft_m2s)

    loss_mse = F.mse_loss(sim_pred, tanimoto_sim)
    return loss_soft + 0.05 * loss_mse


# =============================================================================
# 预训练双塔与多任务整合模型
# =============================================================================

class PretrainSpectraDualTower(nn.Module):
    """全局谱表征多任务预训练顶层模型。

    支持 6 组消融模式 (ablation_mode):
    - 1: 常规谱图 + Morgan指纹 (BaseSpec + MorganFP, 无辅助)
    - 2: 掩码谱图Trans + Morgan指纹 (MaskSpec + MorganFP, 无辅助)
    - 3: 常规谱图 + 掩码分子Trans (BaseSpec + MaskMol, 无辅助)
    - 4: 双掩码Trans无先验 (MaskSpec + MaskMol NoAux, 无辅助)
    - 5: 常规谱图 + 掩码分子Trans + Morgan先验 (BaseSpec + MaskMol MorganAux)
    - 6: 完整方案 (Full Ours: MaskSpec + MaskMol + MorganAux)
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        spec_layers: int | None = None,
        mol_layers: int | None = None,
        num_heads: int | None = None,
        dropout: float = 0.1,
        temperature: float = 0.07,
        num_adduct_classes: int = NUM_ADDUCT_CLASSES,
        fp_dim: int = 2048 + 166,
        ablation_mode: int = 6,
        use_morgan_aux: bool | None = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ablation_mode = ablation_mode
        self.temperature = nn.Parameter(torch.tensor(temperature))

        # 层数解析：优先使用针对各塔指定的单独深度
        self.spec_layers = spec_layers if spec_layers is not None else num_layers
        self.mol_layers = mol_layers if mol_layers is not None else num_layers

        # Morgan 辅助先验开关解析：模式 5 与 6 默认开启，其余默认关闭
        if use_morgan_aux is not None:
            self.use_morgan_aux = bool(use_morgan_aux)
        else:
            self.use_morgan_aux = (ablation_mode in (5, 6))

        # 1. 谱图编码器构建 (模式 2, 4, 6 采用升级掩码谱图 Transformer；模式 1, 3, 5 采用常规加权谱图编码器)
        if ablation_mode in (2, 4, 6):
            self.spectra_encoder = SpectraEncoder(
                hidden_dim=hidden_dim,
                num_layers=self.spec_layers,
                num_heads=num_heads,
                dropout=dropout,
                num_adducts=num_adduct_classes,
            )
        else:
            self.spectra_encoder = BaselineSpectraEncoder(
                hidden_dim=hidden_dim,
                dropout=dropout,
            )

        # 2. 谱图全局表征投影头
        self.spectra_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 2.1 加合离子专用对比投影头
        self.adduct_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )

        # 3. 分子编码器构建 (模式 3, 4, 5, 6 采用升级掩码分子 Transformer；模式 1, 2 采用 Morgan 指纹编码器)
        if ablation_mode in (3, 4, 5, 6):
            self.molecule_encoder = MaskedMolecularTransformer(
                hidden_dim=hidden_dim,
                num_layers=self.mol_layers,
                num_heads=num_heads,
                dropout=dropout,
            )
        else:
            self.molecule_encoder = MorganFingerprintEncoder(
                hidden_dim=hidden_dim,
                in_dim=2048,
                dropout=dropout,
            )

        # 4. 多任务物理条件与化学预测头 (在 g_S 全局表征上计算)
        self.head_adduct = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_adduct_classes),
        )
        self.head_ion_mode = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.head_energy_regime = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, NUM_ENERGY_REGIMES),
        )
        self.head_energy_val = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.head_exact_mass = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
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
        mask_prob: float = 0.15,
        return_msm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        """前向提取谱图表征。

        :return: (h_k, g_S, z_S, z_adduct) 或 (h_k, g_S, z_S, z_adduct, msm_dict)
        """
        if return_msm and isinstance(self.spectra_encoder, SpectraEncoder):
            h_k, g_S, msm_dict = self.spectra_encoder(
                S, peak_mask, conditions=conditions, precursor_mz=precursor_mz,
                mask_prob=mask_prob, return_msm=True,
            )
            z_S = F.normalize(self.spectra_proj(g_S), p=2, dim=-1)
            z_adduct = F.normalize(self.adduct_proj(g_S), p=2, dim=-1)
            return h_k, g_S, z_S, z_adduct, msm_dict
        else:
            h_k, g_S = self.spectra_encoder(
                S, peak_mask, conditions=conditions, precursor_mz=precursor_mz
            )
            z_S = F.normalize(self.spectra_proj(g_S), p=2, dim=-1)
            z_adduct = F.normalize(self.adduct_proj(g_S), p=2, dim=-1)
            if return_msm:
                return h_k, g_S, z_S, z_adduct, None
            return h_k, g_S, z_S, z_adduct

    def encode_molecule(self, x: Any, device: torch.device | None = None) -> torch.Tensor:
        """提取分子全局表征。"""
        if isinstance(self.molecule_encoder, (MaskedMolecularTransformer, MolecularTransformerEncoder)):
            out = self.molecule_encoder(x, device=device)
            return out["z_M"]
        return self.molecule_encoder(x, device=device)

    def forward(
        self,
        batch: Mapping[str, Any],
        compute_loss: bool = True,
    ) -> dict[str, Any]:
        """多任务联合前向与损失计算。"""
        device = next(self.parameters()).device
        temp = self.temperature.clamp(min=0.01, max=0.5)

        # 1. 谱图 S1 编码 (训练期实施掩码谱图建模 MSM Scheme A)
        S1 = batch["S1"]
        mask1 = batch["peak_mask1"]
        cond1 = batch.get("conditions1")
        prec_mz1 = cond1.get("precursor_mz") if cond1 is not None else None

        res1 = self.encode_spectrum(
            S1, mask1, conditions=None, precursor_mz=prec_mz1,
            mask_prob=0.15, return_msm=compute_loss
        )
        if compute_loss:
            h_k1, g_S1, z_S1, z_adduct1, msm_dict1 = res1
        else:
            h_k1, g_S1, z_S1, z_adduct1 = res1
            msm_dict1 = None

        out: dict[str, Any] = {
            "h_k": h_k1,
            "g_S": g_S1,
            "z_S": z_S1,
            "z_adduct": z_adduct1,
        }

        # 物理感知辅助预测头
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

        # 2. 计算批次内分子指纹 Tanimoto 连续相似度矩阵
        tanimoto_matrix = None
        if "molecule_fp" in batch:
            tanimoto_matrix = compute_tanimoto_matrix(batch["molecule_fp"])
            out["tanimoto_matrix"] = tanimoto_matrix

        losses: dict[str, torch.Tensor] = {}

        # 3.1 谱图端自监督：掩码谱图建模损失 (MSM Scheme A: 连续 m/z 与丰度 Smooth L1 回归)
        if msm_dict1 is not None and "mask_indices" in msm_dict1:
            mask_idx = msm_dict1["mask_indices"]
            if mask_idx is not None and mask_idx.any():
                pred_p = msm_dict1["pred_peaks"][mask_idx]
                target_p = msm_dict1["target_peaks"][mask_idx]
                losses["loss_spec_msm"] = F.smooth_l1_loss(pred_p, target_p)
            elif msm_dict1.get("pred_peaks") is not None:
                losses["loss_spec_msm"] = 0.0 * msm_dict1["pred_peaks"].sum()

        # 3.2 辅助任务：实验物理条件感知预测损失
        if cond1 is not None:
            losses["loss_adduct"] = F.cross_entropy(pred_adduct, cond1["adduct_id"])

            target_mode = cond1["ion_mode"]
            valid_mode = target_mode < 2
            if valid_mode.any():
                losses["loss_mode"] = F.cross_entropy(
                    pred_mode[valid_mode], target_mode[valid_mode]
                )
            else:
                losses["loss_mode"] = 0.0 * pred_mode.sum()

            losses["loss_energy_regime"] = F.cross_entropy(
                pred_energy_regime, cond1["energy_regime"]
            )
            losses["loss_energy_val"] = F.smooth_l1_loss(
                pred_energy_val, cond1["energy_norm"]
            )
            target_mass = cond1["exact_mass"] / 1000.0
            losses["loss_mass"] = F.smooth_l1_loss(pred_exact_mass, target_mass)

        # 3.3 辅助任务：官能团指纹重建损失 (MACCS 166 维)
        if "maccs_fp" in batch:
            losses["loss_maccs"] = F.binary_cross_entropy_with_logits(
                pred_maccs, batch["maccs_fp"].float()
            )

        # 3.4 步骤 2：谱-分子跨模态对比损失 (S1 与 Molecule)
        if isinstance(self.molecule_encoder, (MaskedMolecularTransformer, MolecularTransformerEncoder)):
            smiles_input = batch.get("smiles")
            if smiles_input is not None and len(smiles_input) > 0 and isinstance(smiles_input[0], str):
                mol_in = smiles_input
            else:
                mol_in = batch.get("molecule_fp")

            mol_out = self.molecule_encoder(mol_in, device=device)
            z_M = mol_out["z_M"]
            out["z_M"] = z_M
            out["mol_out"] = mol_out
            losses["loss_clip"] = symmetric_infonce_loss(z_S1, z_M, temperature=temp)

            # 分子端自监督任务 1 (MMM: Masked Molecular Modeling)
            mask_idx = mol_out.get("mask_indices")
            if mol_out.get("pred_tokens") is not None:
                if mask_idx is not None and mask_idx.any():
                    logits = mol_out["pred_tokens"][mask_idx]
                    targets = mol_out["target_tokens"][mask_idx]
                    losses["loss_mol_mmm"] = F.cross_entropy(logits, targets)
                else:
                    losses["loss_mol_mmm"] = 0.0 * mol_out["pred_tokens"].sum()

            # 分子端自监督任务 2 (自身精确分子量回归，形成双塔质量共振)
            if mol_out.get("pred_mass") is not None:
                if cond1 is not None and "exact_mass" in cond1:
                    target_mass = cond1["exact_mass"] / 1000.0
                    losses["loss_mol_mass"] = F.smooth_l1_loss(mol_out["pred_mass"], target_mass)
                else:
                    losses["loss_mol_mass"] = 0.0 * mol_out["pred_mass"].sum()
        else:
            # Morgan 指纹编码器 (Modes 1, 2)
            if "molecule_fp" in batch:
                z_M = self.molecule_encoder(batch["molecule_fp"], device=device)
                out["z_M"] = z_M
                losses["loss_clip"] = symmetric_infonce_loss(z_S1, z_M, temperature=temp)

        # 3.5 步骤 3：同分子跨能量拉近 (若开启 Morgan 辅助则施加化学差异难负样本排斥)
        if "S2" in batch and batch["S2"] is not None:
            S2 = batch["S2"]
            mask2 = batch["peak_mask2"]
            cond2 = batch.get("conditions2")
            prec_mz2 = cond2.get("precursor_mz") if cond2 is not None else None
            _, _, z_S2, z_adduct2 = self.encode_spectrum(
                S2, mask2, conditions=None, precursor_mz=prec_mz2,
                mask_prob=0.0, return_msm=False
            )
            out["z_S2"] = z_S2
            out["z_adduct2"] = z_adduct2

            if self.use_morgan_aux and tanimoto_matrix is not None:
                losses["loss_cross_cond"] = chemical_aware_cross_energy_contrastive_loss(
                    z_S1, z_S2, tanimoto_sim=tanimoto_matrix, temperature=temp, repel_weight=1.0
                )
            else:
                losses["loss_cross_cond"] = symmetric_infonce_loss(
                    z_S1, z_S2, temperature=temp
                )

        # 3.6 步骤 4：同加合状态谱图表征拉近 (加合流形空间 z_adduct)
        if cond1 is not None and "adduct_id" in cond1:
            losses["loss_adduct_supcon"] = adduct_supervised_contrastive_loss(
                z_adduct1, cond1["adduct_id"], temperature=0.1
            )

        # 3.7 步骤 5：基于分子化学指纹 Tanimoto 连续相似度的谱-分子几何拓扑软对齐 (仅在开启 Morgan 辅助时生效)
        if self.use_morgan_aux and "z_M" in out and tanimoto_matrix is not None:
            losses["loss_fp_soft"] = tanimoto_soft_alignment_loss(
                z_S1, out["z_M"], tanimoto_sim=tanimoto_matrix, temp_pred=temp, temp_target=0.1
            )

        out["losses"] = losses
        return out
