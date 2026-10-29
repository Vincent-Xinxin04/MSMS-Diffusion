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
3. loss_cross_cond: 只拉近同一分子不同能量组的谱图表征，不构造跨分子能量负样本；
4. loss_adduct_supcon: 只拉近同一分子、同一加合状态的谱图表征；
5. loss_fp_soft: 基于分子化学指纹 Tanimoto 连续相似度的谱-分子几何拓扑软对齐蒸馏损失；
6. DDP 下双塔检索与 Tanimoto 对齐使用跨卡唯一分子候选，保留可微分的候选侧梯度；
7. loss_mol_mmm & loss_mol_mass: 分子端原子掩码重构与自身精确质量回归；
8. 实验物理感知辅助预测头 (加合分类、极性分类、能量等级与数值回归、母离子质量回归、MACCS 重建)。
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
        x = x.contiguous()
        try:
            import torch.distributed.nn as dist_nn
        except ImportError:
            return GatherLayer.apply(x)
        all_gather = getattr(dist_nn, "all_gather", None)
        if all_gather is None:
            return GatherLayer.apply(x)
        return torch.cat(all_gather(x), dim=0)
    return x


def ddp_gather_tensor_no_grad(x: torch.Tensor) -> torch.Tensor:
    """Gather equal-sized tensors for targets while avoiding collectives in evaluation."""
    if not (dist.is_available() and dist.is_initialized() and torch.is_grad_enabled()):
        return x
    x = x.contiguous()
    world_size = dist.get_world_size()
    local_count = torch.tensor([x.shape[0]], dtype=torch.long, device=x.device)
    counts = [torch.zeros_like(local_count) for _ in range(world_size)]
    dist.all_gather(counts, local_count)
    count_values = [int(count.item()) for count in counts]
    if len(set(count_values)) != 1:
        raise RuntimeError(f"跨卡 Tanimoto 对齐要求各 rank 分子数一致，当前为 {count_values}。")
    gathered = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(gathered, x)
    return torch.cat(gathered, dim=0)


def ddp_candidate_offset(local_count: int, device: torch.device) -> int:
    """Return this rank's label offset after confirming fixed-size global candidates."""
    if not (dist.is_available() and dist.is_initialized() and torch.is_grad_enabled()):
        return 0
    world_size = dist.get_world_size()
    local_size = torch.tensor([local_count], dtype=torch.long, device=device)
    sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(sizes, local_size)
    size_values = [int(size.item()) for size in sizes]
    if len(set(size_values)) != 1:
        raise RuntimeError(f"跨卡对比学习要求各 rank 分子组数量一致，当前为 {size_values}。")
    return dist.get_rank() * local_count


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
    """Legacy pair API; align its provided same-molecule spectra only."""
    del tanimoto_sim, temperature, repel_weight
    return (1.0 - F.cosine_similarity(feat_1, feat_2, dim=-1)).mean()


# 保持兼容别名
hard_negative_repel_contrastive_loss = chemical_aware_cross_energy_contrastive_loss


def adduct_supervised_contrastive_loss(
    features: torch.Tensor,
    adduct_ids: torch.Tensor,
    temperature: float = 0.1,
    molecule_ids: list[str] | None = None,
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
    if molecule_ids is not None and len(molecule_ids) == bs:
        same_molecule = torch.tensor(
            [[left == right for right in molecule_ids] for left in molecule_ids],
            dtype=torch.bool,
            device=features.device,
        )
        pos_mask &= same_molecule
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


def _group_mean_normalized(
    features: torch.Tensor, group_ids: torch.Tensor, num_groups: int
) -> tuple[torch.Tensor, torch.Tensor]:
    sums = features.new_zeros((num_groups, features.shape[-1]))
    counts = features.new_zeros((num_groups, 1))
    sums.index_add_(0, group_ids, features)
    counts.index_add_(0, group_ids, features.new_ones((features.shape[0], 1)))
    means = sums / counts.clamp_min(1.0)
    return F.normalize(means, p=2, dim=-1), counts.squeeze(-1)


def _per_molecule_means(values: torch.Tensor, group_ids: torch.Tensor, num_groups: int) -> torch.Tensor:
    sums = values.new_zeros(num_groups)
    counts = values.new_zeros(num_groups)
    sums.index_add_(0, group_ids, values)
    counts.index_add_(0, group_ids, values.new_ones(values.shape))
    valid = counts > 0
    return sums[valid] / counts[valid]


def _record_loss(
    losses: dict[str, torch.Tensor],
    loss_sums: dict[str, torch.Tensor],
    loss_counts: dict[str, torch.Tensor],
    name: str,
    loss_sum: torch.Tensor,
    count: int | torch.Tensor,
) -> None:
    """Store a local mean plus its numerator/count for exact DDP weighting."""
    loss_sum = loss_sum.reshape(())
    count_tensor = torch.as_tensor(count, dtype=torch.int64, device=loss_sum.device).reshape(())
    denominator = count_tensor.to(dtype=torch.float32).clamp_min(1.0)
    losses[name] = torch.where(count_tensor > 0, loss_sum / denominator, loss_sum * 0.0)
    loss_sums[name] = loss_sum
    loss_counts[name] = count_tensor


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

    def forward_molecule_groups(
        self,
        batch: Mapping[str, Any],
        compute_loss: bool = True,
    ) -> dict[str, Any]:
        """Train all spectra of each molecule together; molecule ids define positives."""
        device = next(self.parameters()).device
        # Legacy key S1 carries the complete flattened multi-spectrum batch;
        # no paired S1/S2 sampling is used by the active grouped trainer.
        spectra = batch["S1"]
        peak_mask = batch["peak_mask1"]
        conditions = batch["conditions1"]
        group_ids = batch["spectrum_to_molecule"].long()
        num_molecules = len(batch["inchikeys"])
        temperature = self.temperature.clamp(min=0.01, max=0.5)
        precursor_mz = conditions.get("precursor_mz")

        h_k, g_s, z_s, z_adduct, msm = self.encode_spectrum(
            spectra,
            peak_mask,
            conditions=None,
            precursor_mz=precursor_mz,
            mask_prob=0.15,
            return_msm=compute_loss,
        )
        z_group, group_counts = _group_mean_normalized(z_s, group_ids, num_molecules)

        smiles = batch.get("smiles", [])
        if isinstance(self.molecule_encoder, (MaskedMolecularTransformer, MolecularTransformerEncoder)):
            mol_out = self.molecule_encoder(smiles, device=device)
            z_m = mol_out["z_M"]
        else:
            mol_out = None
            z_m = self.molecule_encoder(batch["molecule_fp"].to(device), device=device)

        pred_adduct = self.head_adduct(g_s)
        pred_mode = self.head_ion_mode(g_s)
        pred_energy_regime = self.head_energy_regime(g_s)
        pred_energy_val = self.head_energy_val(g_s).squeeze(-1)
        pred_exact_mass = self.head_exact_mass(g_s).squeeze(-1)
        pred_maccs = self.head_maccs(g_s)
        out: dict[str, Any] = {
            "h_k": h_k,
            "g_S": g_s,
            "z_S": z_s,
            "z_group": z_group,
            "z_adduct": z_adduct,
            "z_M": z_m,
            "group_counts": group_counts,
            "pred_adduct": pred_adduct,
            "pred_mode": pred_mode,
            "pred_energy_regime": pred_energy_regime,
            "pred_energy_val": pred_energy_val,
            "pred_exact_mass": pred_exact_mass,
            "pred_maccs": pred_maccs,
        }
        if mol_out is not None:
            out["mol_out"] = mol_out
        if not compute_loss:
            return out

        losses: dict[str, torch.Tensor] = {}
        loss_sums: dict[str, torch.Tensor] = {}
        loss_counts: dict[str, torch.Tensor] = {}
        if msm is not None and msm.get("mask_indices") is not None:
            mask_indices = msm["mask_indices"]
            msm_values = F.smooth_l1_loss(
                msm["pred_peaks"][mask_indices],
                msm["target_peaks"][mask_indices],
                reduction="sum",
            )
            _record_loss(
                losses, loss_sums, loss_counts, "loss_spec_msm",
                msm_values, msm["pred_peaks"][mask_indices].numel(),
            )

        # Each local spectrum queries the global unique-molecule candidate pool.
        # Molecule groups have fixed per-rank counts, while spectra are variable
        # length, so only molecule-level representations are gathered.
        candidate_offset = ddp_candidate_offset(num_molecules, device)
        z_m_candidates = ddp_gather_tensor(z_m)
        z_group_candidates = ddp_gather_tensor(z_group)
        global_group_ids = group_ids + candidate_offset
        logits_s2m = (z_s @ z_m_candidates.T) / temperature
        s2m_per_spectrum = F.cross_entropy(logits_s2m, global_group_ids, reduction="none")
        s2m_per_molecule = _per_molecule_means(s2m_per_spectrum, group_ids, num_molecules)
        logits_m2s = (z_m @ z_group_candidates.T) / temperature
        molecule_labels = torch.arange(num_molecules, device=device) + candidate_offset
        loss_m2s_per_molecule = F.cross_entropy(logits_m2s, molecule_labels, reduction="none")
        clip_sum = 0.5 * (s2m_per_molecule.sum() + loss_m2s_per_molecule.sum())
        _record_loss(losses, loss_sums, loss_counts, "loss_clip", clip_sum, num_molecules)

        # Physical labels are learned from every spectrum. Unknown energy is
        # explicitly masked and never treated as a fabricated 25 eV target.
        adduct_target = conditions["adduct_id"]
        _record_loss(
            losses, loss_sums, loss_counts, "loss_adduct",
            F.cross_entropy(pred_adduct, adduct_target, reduction="sum"), adduct_target.numel(),
        )
        mode_target = conditions["ion_mode"]
        valid_mode = mode_target < 2
        _record_loss(
            losses, loss_sums, loss_counts, "loss_mode",
            F.cross_entropy(pred_mode[valid_mode], mode_target[valid_mode], reduction="sum"),
            valid_mode.sum(),
        )
        valid_energy = conditions.get("energy_valid", conditions["energy_flag"] != 2).bool()
        _record_loss(
            losses, loss_sums, loss_counts, "loss_energy_regime",
            F.cross_entropy(
                pred_energy_regime[valid_energy], conditions["energy_regime"][valid_energy], reduction="sum"
            ),
            valid_energy.sum(),
        )
        _record_loss(
            losses, loss_sums, loss_counts, "loss_energy_val",
            F.smooth_l1_loss(
                pred_energy_val[valid_energy], conditions["energy_norm"][valid_energy], reduction="sum"
            ),
            valid_energy.sum(),
        )

        # Per-spectrum mass and MACCS labels; molecule fingerprints are indexed
        # by the unique molecule group rather than duplicated candidates.
        target_mass_spectrum = conditions["exact_mass"] / 1000.0
        valid_mass = target_mass_spectrum > 0
        _record_loss(
            losses, loss_sums, loss_counts, "loss_mass",
            F.smooth_l1_loss(
                pred_exact_mass[valid_mass], target_mass_spectrum[valid_mass], reduction="sum"
            ),
            valid_mass.sum(),
        )
        target_maccs = batch["maccs_fp"].to(device)[group_ids]
        _record_loss(
            losses, loss_sums, loss_counts, "loss_maccs",
            F.binary_cross_entropy_with_logits(pred_maccs, target_maccs.float(), reduction="sum"),
            pred_maccs.numel(),
        )

        if mol_out is not None:
            mask_indices = mol_out.get("mask_indices")
            if mol_out.get("pred_tokens") is not None:
                if mask_indices is not None:
                    _record_loss(
                        losses, loss_sums, loss_counts, "loss_mol_mmm",
                        F.cross_entropy(
                            mol_out["pred_tokens"][mask_indices],
                            mol_out["target_tokens"][mask_indices],
                            reduction="sum",
                        ),
                        mask_indices.sum(),
                    )
                else:
                    _record_loss(losses, loss_sums, loss_counts, "loss_mol_mmm", mol_out["pred_tokens"].sum() * 0.0, 0)
            molecule_mass = batch["molecule_mass"].to(device) / 1000.0
            valid_molecule_mass = molecule_mass > 0
            _record_loss(
                losses, loss_sums, loss_counts, "loss_mol_mass",
                F.smooth_l1_loss(
                    mol_out["pred_mass"][valid_molecule_mass],
                    molecule_mass[valid_molecule_mass],
                    reduction="sum",
                ),
                valid_molecule_mass.sum(),
            )

        # Energy consistency is computed only between distinct energy strata
        # belonging to the same InChIKey. No cross-molecule spectrum pairs enter.
        energy_signatures = batch.get("energy_signatures", ["unknown"] * len(group_ids))
        condition_metadata_cpu = torch.stack(
            (group_ids, valid_energy.to(dtype=torch.long), adduct_target), dim=1
        ).detach().cpu().tolist()
        molecule_spectrum_indices: list[list[int]] = [[] for _ in range(num_molecules)]
        molecule_energy_indices: list[dict[str, list[int]]] = [dict() for _ in range(num_molecules)]
        molecule_adduct_counts: list[dict[int, int]] = [dict() for _ in range(num_molecules)]
        for spectrum_id, (molecule_id, energy_is_valid, adduct_id) in enumerate(condition_metadata_cpu):
            molecule_spectrum_indices[molecule_id].append(spectrum_id)
            if energy_is_valid:
                signature = str(energy_signatures[spectrum_id])
                molecule_energy_indices[molecule_id].setdefault(signature, []).append(spectrum_id)
            if adduct_id != UNK_ADDUCT_ID:
                counts = molecule_adduct_counts[molecule_id]
                counts[adduct_id] = counts.get(adduct_id, 0) + 1

        energy_losses: list[torch.Tensor] = []
        adduct_losses: list[torch.Tensor] = []
        for molecule_id in range(num_molecules):
            spectrum_indices = torch.as_tensor(molecule_spectrum_indices[molecule_id], dtype=torch.long, device=device)
            by_energy = molecule_energy_indices[molecule_id]
            if len(by_energy) > 1:
                energy_centroids = [
                    F.normalize(z_s[torch.as_tensor(ids, dtype=torch.long, device=device)].mean(dim=0), dim=0)
                    for ids in by_energy.values()
                ]
                centroids = torch.stack(energy_centroids)
                pair_mask = torch.triu(torch.ones_like(centroids @ centroids.T, dtype=torch.bool), diagonal=1)
                energy_losses.append((1.0 - (centroids @ centroids.T)[pair_mask]).mean())

            adduct_pair_count = sum(count * (count - 1) for count in molecule_adduct_counts[molecule_id].values())
            if adduct_pair_count > 0:
                molecule_adduct = adduct_target[spectrum_indices]
                molecule_z_adduct = z_adduct[spectrum_indices]
                valid_adduct = molecule_adduct != UNK_ADDUCT_ID
                same_adduct = (molecule_adduct[:, None] == molecule_adduct[None, :]) & valid_adduct[:, None] & valid_adduct[None, :]
                same_adduct &= ~torch.eye(len(spectrum_indices), dtype=torch.bool, device=device)
                adduct_losses.append((1.0 - (molecule_z_adduct @ molecule_z_adduct.T)[same_adduct]).mean())

        energy_loss_sum = torch.stack(energy_losses).sum() if energy_losses else z_s.sum() * 0.0
        adduct_loss_sum = torch.stack(adduct_losses).sum() if adduct_losses else z_adduct.sum() * 0.0
        _record_loss(losses, loss_sums, loss_counts, "loss_cross_cond", energy_loss_sum, len(energy_losses))
        _record_loss(losses, loss_sums, loss_counts, "loss_adduct_supcon", adduct_loss_sum, len(adduct_losses))

        if self.use_morgan_aux:
            molecule_fp = batch["molecule_fp"].to(device)
            molecule_fp_candidates = ddp_gather_tensor_no_grad(molecule_fp)
            tanimoto = compute_tanimoto_matrix(molecule_fp_candidates)
            out["tanimoto_matrix"] = tanimoto
            fp_soft_loss = tanimoto_soft_alignment_loss(
                z_group_candidates,
                z_m_candidates,
                tanimoto_sim=tanimoto,
                temp_pred=temperature,
                temp_target=0.1,
            )
            candidate_count = int(z_m_candidates.shape[0])
            _record_loss(
                losses, loss_sums, loss_counts, "loss_fp_soft",
                fp_soft_loss * candidate_count, candidate_count,
            )

        out["losses"] = losses
        out["loss_sums"] = loss_sums
        out["loss_counts"] = loss_counts
        return out

    def forward(
        self,
        batch: Mapping[str, Any],
        compute_loss: bool = True,
    ) -> dict[str, Any]:
        """多任务联合前向与损失计算。"""
        if "spectrum_to_molecule" in batch:
            return self.forward_molecule_groups(batch, compute_loss=compute_loss)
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

            valid_energy = cond1.get("energy_valid", cond1["energy_flag"] != 2).bool()
            if valid_energy.any():
                losses["loss_energy_regime"] = F.cross_entropy(
                    pred_energy_regime[valid_energy], cond1["energy_regime"][valid_energy]
                )
                losses["loss_energy_val"] = F.smooth_l1_loss(
                    pred_energy_val[valid_energy], cond1["energy_norm"][valid_energy]
                )
            else:
                losses["loss_energy_regime"] = 0.0 * pred_energy_regime.sum()
                losses["loss_energy_val"] = 0.0 * pred_energy_val.sum()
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
                losses["loss_cross_cond"] = (1.0 - F.cosine_similarity(z_S1, z_S2, dim=-1)).mean()

        # 3.6 步骤 4：同加合状态谱图表征拉近 (加合流形空间 z_adduct)
        if cond1 is not None and "adduct_id" in cond1:
            losses["loss_adduct_supcon"] = adduct_supervised_contrastive_loss(
                z_adduct1,
                cond1["adduct_id"],
                temperature=0.1,
                molecule_ids=batch.get("inchikeys"),
            )

        # 3.7 步骤 5：基于分子化学指纹 Tanimoto 连续相似度的谱-分子几何拓扑软对齐 (仅在开启 Morgan 辅助时生效)
        if self.use_morgan_aux and "z_M" in out and tanimoto_matrix is not None:
            losses["loss_fp_soft"] = tanimoto_soft_alignment_loss(
                z_S1, out["z_M"], tanimoto_sim=tanimoto_matrix, temp_pred=temp, temp_target=0.1
            )

        out["losses"] = losses
        return out
