"""掩码分子 Transformer 编码器 (Masked Molecular Transformer)。

基于 SMILES 序列拓扑与原子级自注意力机制构建：
1. 动态输入：不再使用静态离散哈希指纹，输入为分子的原子/字符级连续拓扑序列；
2. 多层自注意力：支持可变层数 Transformer Encoder (2L, 4L, 6L, 8L)，动态多头注意力 (适应 128, 256, 512, 768 维)；
3. 自监督辅助任务 1 (MMM)：随机掩码 15% 的化学 Token，由输出头预测被遮蔽的原子符号 (Cross Entropy 损失)；
4. 自监督辅助任务 2 (Mass)：从全局 [CLS] 表征预测自身单同位素精确分子量 (Smooth L1 损失，与谱图端母离子回归形成物理共振)；
5. 端到端连续表征空间：通过训练动态进化出连续高维化学拓扑流形，反哺跨模态对比学习。
"""
from __future__ import annotations

import math
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# SMILES 词表与分词器 (涵盖常见有机小分子化学符号)
# =============================================================================

SMILES_TOKENS = [
    "[PAD]", "[UNK]", "[CLS]", "[MASK]",
    "C", "c", "N", "n", "O", "o", "S", "s", "P", "p", "F", "Cl", "Br", "I", "B", "Si", "H",
    "=", "#", "-", "+", ":", ".", "(", ")", "[", "]",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "@", "/", "\\", "%",
    # 手性中心与显式氢碳原子 (有机立体化学核心)
    "[C@H]", "[C@@H]", "[C@]", "[C@@]", "[CH]", "[CH2]",
    # 离子、杂原子与常见化学结构
    "[O-]", "[N+]", "[nH]", "[NH+]", "[NH2+]", "[NH3+]", "[S-]", "[S+]", "[Si]", "[B-]",
    "[n+]", "[s+]", "[o+]", "[P+]", "[S@]", "[S@@]", "[H]", "[2H]",
    "[Fe]", "[Na+]", "[Cl-]", "[Br-]", "[I-]", "[K+]", "[Ca+2]", "[OH-]"
]
SMILES_VOCAB: dict[str, int] = {tok: idx for idx, tok in enumerate(SMILES_TOKENS)}
SMILES_REGEX = re.compile(r"(\[[^\]]+]|Br|Cl|Si|Na|Ca|Fe|Se|se|as|As|[A-Za-z]|[\d()=\#\-+:.@/\\%])")


def tokenize_smiles(smiles: str, max_len: int = 128) -> list[int]:
    """将 SMILES 字符串转为定长 token 索引列表 (首位注入 [CLS])。"""
    if not smiles or not isinstance(smiles, str):
        return [SMILES_VOCAB["[CLS]"]] + [SMILES_VOCAB["[PAD]"]] * (max_len - 1)
    raw_tokens = SMILES_REGEX.findall(str(smiles).strip())
    tokens = ["[CLS]"] + raw_tokens
    if len(tokens) > max_len:
        tokens = tokens[:max_len]
    ids = [SMILES_VOCAB.get(t, SMILES_VOCAB["[UNK]"]) for t in tokens]
    if len(ids) < max_len:
        ids += [SMILES_VOCAB["[PAD]"]] * (max_len - len(ids))
    return ids


class MaskedMolecularTransformer(nn.Module):
    """掩码分子 Transformer 编码器 (Masked Molecular Transformer)。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int | None = None,
        max_len: int = 128,
        dropout: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_len = max_len
        self.num_layers = num_layers
        self.vocab_size = len(SMILES_TOKENS)

        # 动态自适应注意力头数 (128 -> 4, 256 -> 4, 512 -> 8, 768 -> 12)
        if num_heads is None:
            self.num_heads = max(4, hidden_dim // 64)
        else:
            self.num_heads = num_heads

        self.token_embed = nn.Embedding(self.vocab_size, hidden_dim, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

        # 跨模态对齐投影头 (归一化到超球面对比空间)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 自监督辅助头 1：掩码原子拓扑重构 (Masked Molecular Modeling, MMM)
        self.head_mmm = nn.Linear(hidden_dim, self.vocab_size)

        # 自监督辅助头 2：自身精确分子量回归 (预测 Exact Mass / 1000.0)
        self.head_mass = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # 异常输入回退投影头 (若直接传入一维浮点指纹向量)
        self.fp_fallback = nn.Sequential(
            nn.Linear(2048 + 166, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        smiles_input: list[str] | torch.Tensor,
        mask_prob: float = 0.15,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """前向传播。

        :param smiles_input: SMILES 字符串列表或 Token 索引张量 (bs, max_len)
        :param mask_prob: 训练时随机掩码概率 (默认 0.15)
        :param device: 目标计算设备
        :return: 包含全局表征 z_M 与自监督预测字典
        """
        # 兼容浮点指纹输入
        if isinstance(smiles_input, torch.Tensor) and smiles_input.dtype.is_floating_point:
            dev = smiles_input.device
            in_dim = smiles_input.shape[-1]
            if in_dim != 2048 + 166:
                pad_w = 2048 + 166 - in_dim
                smiles_input = F.pad(smiles_input, (0, max(0, pad_w)))
            h = self.fp_fallback(smiles_input)
            z_M = F.normalize(self.proj(h), p=2, dim=-1)
            return {
                "g_M": h,
                "z_M": z_M,
                "pred_tokens": None,
                "target_tokens": None,
                "mask_indices": None,
                "pred_mass": self.head_mass(h).squeeze(-1),
            }

        target_device = device or next(self.parameters()).device
        if isinstance(smiles_input, (list, tuple)):
            token_ids_list = [tokenize_smiles(s, self.max_len) for s in smiles_input]
            tokens = torch.tensor(
                token_ids_list,
                dtype=torch.long,
                device=target_device,
            )
        else:
            tokens = smiles_input.to(target_device)

        seq_len = tokens.shape[1]
        target_tokens = tokens.clone()

        # 训练期实施掩码原子拓扑建模 (MMM: Masked Molecular Modeling)
        if self.training and mask_prob > 0.0:
            rand = torch.rand(tokens.shape, device=tokens.device)
            # 排除 [PAD] (0), [UNK] (1) 和 [CLS] (2) 的遮蔽，避免预测无意义的未知标记
            maskable = (tokens != 0) & (tokens != 1) & (tokens != 2)
            mask_indices = maskable & (rand < mask_prob)
            tokens = tokens.masked_fill(mask_indices, SMILES_VOCAB["[MASK]"])
        else:
            mask_indices = torch.zeros_like(tokens, dtype=torch.bool)

        # 构建注意力 Padding Mask
        pad_mask = (tokens == 0)

        # 前向 Embedding 与自注意力
        x = self.token_embed(tokens) + self.pos_embed[:, :seq_len, :]
        h = self.transformer(x, src_key_padding_mask=pad_mask)
        h = self.norm(h)

        # 提取全局 [CLS] 特征
        g_M = h[:, 0, :]  # (bs, hidden_dim)
        z_M = F.normalize(self.proj(g_M), p=2, dim=-1)

        # 自监督辅助预测
        pred_tokens = self.head_mmm(h)  # (bs, seq_len, vocab_size)
        pred_mass = self.head_mass(g_M).squeeze(-1)  # (bs,)

        return {
            "g_M": g_M,
            "z_M": z_M,
            "h_seq": h,
            "pred_tokens": pred_tokens,
            "target_tokens": target_tokens,
            "mask_indices": mask_indices,
            "pred_mass": pred_mass,
        }


# 保持兼容别名
MolecularTransformerEncoder = MaskedMolecularTransformer
