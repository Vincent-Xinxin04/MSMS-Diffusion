"""物理证据估计器 f_φ。

基于边表征 h_ij、谱峰表征 h_k 与时间编码 PE(t)，预测三层拓扑证据：
1. 成对共属概率 m̂（sigmoid）
2. 碎片内部键相容分布 b̂（softmax over d_e）
3. 边界断裂键相容概率 ĉ（sigmoid）

并据此计算认知不确定性 u_k 与动态峰权重 w_k。

为控制显存，采用低秩分解：w^T[h_ij || h_k || PE(t)] =
⟨w_ij,h_ij⟩ + ⟨w_k,h_k⟩ + ⟨w_t,PE(t)⟩，避免显式物化 K×n×n×3d 张量。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import sinusoidal_embedding


class EvidenceEstimator(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_bond_types: int,
        kappa1: float = 1.0,
        kappa2: float = 1.0,
        uniform_peak_weights: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_bond_types = num_bond_types
        self.kappa1 = kappa1
        self.kappa2 = kappa2
        self.uniform_peak_weights = bool(uniform_peak_weights)

        # 成对共属（sigmoid 单值）
        self.wm_ij = nn.Linear(hidden_dim, 1, bias=False)
        self.wm_k = nn.Linear(hidden_dim, 1, bias=False)
        self.wm_t = nn.Linear(hidden_dim, 1, bias=False)
        self.wm_z = nn.Linear(hidden_dim, 1, bias=False)
        self.wm_pair = nn.Linear(hidden_dim, 32, bias=False)
        self.wm_fragment = nn.Linear(hidden_dim, 32, bias=False)

        # 碎片内部键（softmax over d_e）
        self.wb_ij = nn.Linear(hidden_dim, num_bond_types)
        self.wb_k = nn.Linear(hidden_dim, num_bond_types)
        self.wb_t = nn.Linear(hidden_dim, num_bond_types)
        self.wb_z = nn.Linear(hidden_dim, num_bond_types, bias=False)
        self.wb_pair = nn.Linear(hidden_dim, 32, bias=False)
        self.wb_fragment = nn.Linear(hidden_dim, 32, bias=False)
        self.bond_interaction_scale = nn.Parameter(torch.full((num_bond_types,), 0.01))

        # 边界断裂（sigmoid 单值）
        self.wc_ij = nn.Linear(hidden_dim, 1, bias=False)
        self.wc_k = nn.Linear(hidden_dim, 1, bias=False)
        self.wc_t = nn.Linear(hidden_dim, 1, bias=False)
        self.wc_z = nn.Linear(hidden_dim, 1, bias=False)
        self.wc_pair = nn.Linear(hidden_dim, 32, bias=False)
        self.wc_fragment = nn.Linear(hidden_dim, 32, bias=False)

    def forward(
        self,
        h_ij: torch.Tensor,
        h_k: torch.Tensor,
        intensity: torch.Tensor,
        t: torch.Tensor,
        node_mask: torch.Tensor,
        peak_mask: torch.Tensor | None = None,
        fragment_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        :param h_ij: 边表征 (bs, n, n, d)
        :param h_k: 谱峰表征 (bs, K, d)
        :param intensity: 归一化峰强度 (bs, K)
        :param t: 归一化时间 (bs,)
        :param node_mask: (bs, n)
        :return: {"m": (bs,K,n,n), "b": (bs,K,n,n,de), "c": (bs,K,n,n),
                  "u": (bs,K), "w": (bs,K)}
        """
        bs, n, _, d = h_ij.shape
        K = h_k.shape[1]
        de = self.num_bond_types
        if fragment_embedding is None:
            fragment_embedding = h_k

        t_emb = sinusoidal_embedding(t, d)  # (bs, d)

        # ---- 成对共属 ----
        sij = self.wm_ij(h_ij).unsqueeze(1)          # (bs,1,n,n,1)
        sk = self.wm_k(h_k).unsqueeze(2).unsqueeze(2)  # (bs,K,1,1,1)
        st = self.wm_t(t_emb).view(bs, 1, 1, 1, 1)     # (bs,1,1,1,1)
        sz = self.wm_z(fragment_embedding).unsqueeze(2).unsqueeze(2)
        q_m = self.wm_fragment(fragment_embedding)
        k_m = self.wm_pair(h_ij)
        pair_m = torch.einsum("bkr,bijn->bkij", q_m, k_m) / math.sqrt(q_m.shape[-1])
        logit_m = (sij + sk + st + sz).squeeze(-1) + pair_m  # (bs,K,n,n)
        m_hat = torch.sigmoid(logit_m)

        # ---- 碎片内部键 ----
        bij = self.wb_ij(h_ij).unsqueeze(1)           # (bs,1,n,n,de)
        bk = self.wb_k(h_k).unsqueeze(2).unsqueeze(2)  # (bs,K,1,1,de)
        bt = self.wb_t(t_emb).view(bs, 1, 1, 1, de)    # (bs,1,1,1,de)
        bz = self.wb_z(fragment_embedding).unsqueeze(2).unsqueeze(2)
        q_b = self.wb_fragment(fragment_embedding)
        k_b = self.wb_pair(h_ij)
        pair_b = torch.einsum("bkr,bijn->bkij", q_b, k_b) / math.sqrt(q_b.shape[-1])
        logit_b = (
            bij + bk + bt + bz
            + pair_b.unsqueeze(-1) * self.bond_interaction_scale.view(1, 1, 1, 1, de)
        )  # (bs,K,n,n,de)
        b_hat = F.softmax(logit_b, dim=-1)

        # ---- 边界断裂 ----
        cij = self.wc_ij(h_ij).unsqueeze(1)           # (bs,1,n,n,1)
        ck = self.wc_k(h_k).unsqueeze(2).unsqueeze(2)  # (bs,K,1,1,1)
        ct = self.wc_t(t_emb).view(bs, 1, 1, 1, 1)     # (bs,1,1,1,1)
        cz = self.wc_z(fragment_embedding).unsqueeze(2).unsqueeze(2)
        q_c = self.wc_fragment(fragment_embedding)
        k_c = self.wc_pair(h_ij)
        pair_c = torch.einsum("bkr,bijn->bkij", q_c, k_c) / math.sqrt(q_c.shape[-1])
        logit_c = (cij + ck + ct + cz).squeeze(-1) + pair_c  # (bs,K,n,n)
        c_hat = torch.sigmoid(logit_c)

        # ---- 有效原子对掩码（无序上三角） ----
        pair_mask = self._pair_mask(node_mask)  # (bs, n, n)

        m_hat = m_hat * pair_mask.unsqueeze(1)
        c_hat = c_hat * pair_mask.unsqueeze(1)
        b_hat = b_hat * pair_mask.unsqueeze(1).unsqueeze(-1)

        # ---- 认知不确定性与动态峰权重 ----
        u_k = self._compute_uncertainty(m_hat, pair_mask)  # (bs, K)
        w_k = self._compute_weights(u_k, intensity, peak_mask)  # (bs, K)

        return {"m": m_hat, "b": b_hat, "c": c_hat, "u": u_k, "w": w_k}

    @staticmethod
    def _pair_mask(node_mask: torch.Tensor) -> torch.Tensor:
        """Return a symmetric mask of valid off-diagonal atom pairs."""
        bs, n = node_mask.shape
        valid = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)  # (bs,n,n)
        off_diagonal = ~torch.eye(n, device=node_mask.device, dtype=torch.bool)
        return valid * off_diagonal.unsqueeze(0)

    def _compute_uncertainty(
        self, m_hat: torch.Tensor, pair_mask: torch.Tensor
    ) -> torch.Tensor:
        """计算每峰平均成对共属信息熵 u_k。"""
        eps = 1e-8
        entropy = -(m_hat * torch.log(m_hat + eps) + (1 - m_hat) * torch.log(1 - m_hat + eps))
        num_pairs = pair_mask.sum(dim=(1, 2)).unsqueeze(1).clamp(min=1)  # (bs,1)
        u_k = (entropy * pair_mask.unsqueeze(1)).sum(dim=(2, 3)) / num_pairs  # (bs,K)
        return u_k

    def _compute_weights(
        self,
        u_k: torch.Tensor,
        intensity: torch.Tensor,
        peak_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """计算动态峰权重 w_k = softmax(κ1 I_k - κ2 u_k)。"""
        if self.uniform_peak_weights:
            if peak_mask is None:
                return torch.full_like(u_k, 1.0 / max(u_k.shape[-1], 1))
            valid = peak_mask.to(dtype=u_k.dtype)
            return valid / valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        score = self.kappa1 * intensity - self.kappa2 * u_k
        if peak_mask is not None:
            score = score.masked_fill(~peak_mask.bool(), float("-inf"))
        score = score - score.max(dim=-1, keepdim=True).values  # 数值稳定
        w = torch.exp(score)
        w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
