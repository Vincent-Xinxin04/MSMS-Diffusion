"""端到端谱图编码器：逐峰表示与分子式/实验条件调制的全局表示。

使用原始 m/z、多尺度强度和经过可靠性检查的中性丢失。缺失前体不以
最高峰替代。缺失实验条件显式标记；分子式质量仅从给定分子式计算。
MSM 头保留供历史预训练工具调用，默认扩散训练不会启用该分支。
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets.condition_vocab import NUM_ADDUCT_CLASSES
from src.models.layers import MLP


class SinusoidalMassEmbedding(nn.Module):
    """用于高分辨连续质荷比 m/z 的频域位置编码。

    正弦与余弦频率覆盖从极低频 (大分子质量) 到极高频 (高分辨精确小数点后数位)。
    """

    def __init__(self, dim: int, max_mass: float = 2000.0):
        super().__init__()
        self.dim = dim
        self.max_mass = max_mass
        # 频率对数线性衰减
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """
        :param m: (bs, K) 或 (bs, K, 1) 的连续质荷比张量
        :return: (bs, K, dim) 连续频域编码
        """
        if m.dim() == 3:
            m = m.squeeze(-1)
        sinusoid_in = torch.einsum("bk,d->bkd", m, self.inv_freq)
        return torch.cat([sinusoid_in.sin(), sinusoid_in.cos()], dim=-1)


class SpectraEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 4,
        num_heads: int | None = None,
        dropout: float = 0.1,
        num_adducts: int = NUM_ADDUCT_CLASSES,
        max_peaks: int = 60,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        if num_heads is None:
            # 自动适配 128 (4头), 256 (4头), 512 (8头), 768 (12头)
            self.num_heads = max(4, hidden_dim // 64)
        else:
            self.num_heads = num_heads
        self.head_dim = hidden_dim // self.num_heads

        # 1. 峰级连续物理特征投影
        # m/z 正弦编码 (hidden_dim // 2) + 中性丢失正弦编码 (hidden_dim // 4) + 丰度特征 (3维)
        d_mz = hidden_dim // 2
        d_loss = hidden_dim // 4
        self.mass_emb = SinusoidalMassEmbedding(dim=d_mz)
        self.loss_emb = SinusoidalMassEmbedding(dim=d_loss)
        self.peak_proj = nn.Sequential(
            nn.Linear(d_mz + d_loss + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 2. 自监督掩码谱图建模 (MSM Scheme A: 掩码标记与连续谱峰重构头)
        self.mask_peak_embed = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.msm_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),  # 预测 [m/z / 1000.0, intensity] 连续物理值
        )

        # 3. 条件嵌入与融合 (加合离子、离子模式、碰撞能量)
        self.adduct_embed = nn.Embedding(num_adducts, hidden_dim // 2)
        self.mode_embed = nn.Embedding(3, hidden_dim // 4)
        self.energy_mlp = nn.Sequential(
            nn.Linear(4, hidden_dim // 4),  # [energy_norm, is_ev, is_nce, is_other]
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, hidden_dim // 4),
        )
        # 条件融合为单个与 hidden_dim 对齐的向量
        d_cond_raw = (hidden_dim // 2) + (hidden_dim // 4) + (hidden_dim // 4)
        self.cond_proj = nn.Sequential(
            nn.Linear(d_cond_raw, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 默认无条件时的全局虚拟 [CLS] 标记
        self.physical_proj = nn.Linear(15, hidden_dim)
        self.uncond_cls = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        # 4. 谱图 Transformer 层序列
        self.layers = nn.ModuleList(
            [SpectraTransformerLayer(hidden_dim, self.num_heads, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
        conditions: Mapping[str, torch.Tensor] | None = None,
        precursor_mz: torch.Tensor | None = None,
        mask_prob: float = 0.15,
        return_msm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """前向传播。

        :param S: (bs, K, 2)，第 0 维为原始 m/z (Da)，第 1 维为归一化强度 [0, 1]。
        :param peak_mask: (bs, K) 的 bool 掩码，True 表示有效真实峰。
        :param conditions: 可选的条件字典 (包含 adduct_id, ion_mode, energy_feat, precursor_mz 等)。
        :param precursor_mz: 可选的 (bs,) 前体荷质比。
        :param mask_prob: 掩码谱图建模随机遮蔽概率 (默认 0.15)
        :param return_msm: 是否返回 MSM 谱峰重构字典 (供预训练自监督损失使用)
        :return: (h_k, g_S) 或 (h_k, g_S, msm_dict)
        """
        bs, K, _ = S.shape
        device = S.device

        # 1. 提取输入通道
        mz = S[..., 0]
        intensity = S[..., 1].clamp(min=0.0)

        # Missing precursor information has its own representation. Only a
        # reliable singly charged protonation/deprotonation supports this loss
        # feature; other charge/adduct hypotheses remain explicitly unknown.
        values = conditions or {}
        zero = mz.new_zeros(bs)
        p_mz = values.get("precursor_mz", precursor_mz if precursor_mz is not None else zero).view(bs, 1)
        charge = values.get("charge", zero).view(bs, 1)
        adduct = values.get("adduct_id", torch.full((bs,), -1, device=device)).view(bs, 1)
        mass = values.get("exact_mass", zero).view(bs, 1)
        reliable = torch.isfinite(p_mz) & (p_mz > 0) & (charge.abs() == 1) & ((adduct == 0) | (adduct == 1)) & (mass > 0)
        reliable = reliable & values.get("neutral_loss_enabled", torch.ones(bs,device=device,dtype=torch.bool)).view(bs,1)
        neutral_fragment = mz - charge * 1.007276466621
        # Check precursor consistency with the formula before assigning physics.
        reliable = reliable & ((p_mz - charge * 1.007276466621 - mass).abs() < 0.05)
        neutral_loss = torch.where(reliable, mass - neutral_fragment, torch.zeros_like(mz))

        # 2. 连续物理特征与非线性丰度构造
        emb_mz = self.mass_emb(mz)          # (bs, K, d_mz)
        emb_loss = self.loss_emb(neutral_loss) * reliable.unsqueeze(-1)  # (bs, K, d_loss)

        # 多尺度丰度特征: [I, sqrt(I), log1p(10 * I)]
        i_lin = intensity.unsqueeze(-1)
        i_sqrt = torch.sqrt(i_lin + 1e-12)
        i_log = torch.log1p(10.0 * i_lin)
        intensity_feat = torch.cat([i_lin, i_sqrt, i_log], dim=-1)  # (bs, K, 3)

        peak_in = torch.cat([emb_mz, emb_loss, intensity_feat], dim=-1)
        h_peaks = self.peak_proj(peak_in)   # (bs, K, d)

        # 2.1 训练期实施峰级掩码谱图建模 (MSM Scheme A)
        masked_indices = torch.zeros_like(peak_mask, dtype=torch.bool)
        if self.training and mask_prob > 0.0 and return_msm:
            rand = torch.rand(bs, K, device=device)
            masked_indices = peak_mask & (rand < mask_prob)
            # 80% 替换为可学习 mask token，10% 添加扰动噪声，10% 保持不变
            replace_mask = masked_indices & (torch.rand(bs, K, device=device) < 0.8)
            noise_mask = (masked_indices & ~replace_mask) & (torch.rand(bs, K, device=device) < 0.5)

            h_peaks = torch.where(replace_mask.unsqueeze(-1), self.mask_peak_embed.expand(bs, K, -1), h_peaks)
            if noise_mask.any():
                noise_val = torch.randn_like(h_peaks) * 0.02
                h_peaks = torch.where(noise_mask.unsqueeze(-1), h_peaks + noise_val, h_peaks)

        # 3. 构造全局总结 Token ([CLS] 或 条件调制 Token)
        if conditions is not None and "adduct_id" in conditions:
            c_ad = self.adduct_embed(conditions["adduct_id"].clamp(min=0, max=self.adduct_embed.num_embeddings - 1))
            c_mo = self.mode_embed(conditions["ion_mode"].clamp(min=0, max=2))
            c_en = self.energy_mlp(conditions["energy_feat"])
            cond_vec = self.cond_proj(torch.cat([c_ad, c_mo, c_en], dim=-1))  # (bs, d)
            cls_token = cond_vec.unsqueeze(1)  # (bs, 1, d)
        else:
            cls_token = self.uncond_cls.expand(bs, 1, -1)  # (bs, 1, d)

        counts = values.get("formula_counts", mz.new_zeros(bs, 9)) / 100.0
        energy_valid = values.get("energy_valid", torch.zeros(bs, dtype=torch.bool, device=device))
        physical = torch.cat([counts, torch.nan_to_num(p_mz / 1000), charge / 3,
            mass / 1000, (p_mz > 0).float(), reliable.float(), energy_valid[:, None].float()], -1)
        cls_token = cls_token + self.physical_proj(physical).unsqueeze(1)

        # 拼接全局 Token 到序列首位 (bs, 1 + K, d)
        tokens = torch.cat([cls_token, h_peaks], dim=1)

        # 全序列掩码 (第 0 位 CLS 始终有效)
        cls_mask = torch.ones(bs, 1, dtype=torch.bool, device=device)
        full_mask = torch.cat([cls_mask, peak_mask], dim=1)  # (bs, 1 + K)

        # 4. 构造自注意力掩码 (仅允许有效峰之间以及与 CLS 相互作用)
        attn_mask = full_mask.unsqueeze(1).unsqueeze(2) * full_mask.unsqueeze(1).unsqueeze(3)
        attn_mask = attn_mask.expand(-1, self.num_heads, -1, -1)
        attn_mask = ~attn_mask.bool()

        # 5. Transformer 交互传递
        x = tokens
        for layer in self.layers:
            x = layer(x, attn_mask, full_mask)
        x = self.norm(x)

        # 6. 分离全局表征与逐峰特征
        g_S = x[:, 0, :]    # (bs, d) 全局谱表征
        h_k = x[:, 1:, :]   # (bs, K, d) 逐峰表征

        # 屏蔽无效 padding 峰特征
        h_k = h_k * peak_mask.unsqueeze(-1).float()

        if return_msm:
            pred_peaks = self.msm_head(h_k)  # (bs, K, 2)
            # 连续物理回归目标：m/z 归一化至 [0, 2] 量级 (m/z / 1000.0)，intensity 保持 [0, 1]
            target_peaks = torch.stack([mz / 1000.0, intensity], dim=-1)
            msm_dict = {
                "pred_peaks": pred_peaks,
                "target_peaks": target_peaks,
                "mask_indices": masked_indices,
            }
            return h_k, g_S, msm_dict

        return h_k, g_S


class SpectraTransformerLayer(nn.Module):
    """支持掩码的谱图自注意力交互层。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP([hidden_dim, hidden_dim * 2, hidden_dim])
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bs, seq_len, d = x.shape
        qkv = self.qkv(x).reshape(bs, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (bs, h, seq, d_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = attn.masked_fill(attn_mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = attn.masked_fill(torch.isnan(attn), 0.0)
        out = attn @ v  # (bs, h, seq, d_h)
        out = out.transpose(1, 2).reshape(bs, seq_len, d)
        out = self.out(out)

        x = self.norm1(x + F.dropout(out, p=self.dropout, training=self.training))
        x = x * valid_mask.unsqueeze(-1).float()
        x = self.norm2(x + F.dropout(self.mlp(x), p=self.dropout, training=self.training))
        return x * valid_mask.unsqueeze(-1).float()
