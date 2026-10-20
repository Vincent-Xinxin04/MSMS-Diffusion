"""图 Transformer 骨干（DiGress 风格，仅边去噪）。

输入 (X, A^t, S, PE(t))，输出节点表征 h_i、对称边表征 h_ij 与基础边 Logits。
节点原子类型 X 全程固定，仅对边做去噪预测。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import MLP, FiLM, sinusoidal_embedding


class GraphTransformer(nn.Module):
    def __init__(
        self,
        num_layers: int,
        input_dims: dict,
        hidden_dim: int,
        num_heads: int,
        output_dims: dict,
        dropout: float = 0.0,
        use_global_cond: bool = True,
    ):
        """
        :param input_dims: {"X": dx, "E": de}
        :param output_dims: {"X": dx, "E": de}
        :param use_global_cond: 是否将全局谱表征作为条件注入 FiLM。
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_global_cond = use_global_cond

        self.mlp_in_X = MLP([input_dims["X"], hidden_dim, hidden_dim])
        self.mlp_in_E = MLP([input_dims["E"], hidden_dim, hidden_dim])

        self.time_mlp = MLP([hidden_dim, hidden_dim * 2, hidden_dim])
        cond_dim = hidden_dim * 2 if use_global_cond else hidden_dim
        self.global_mlp = MLP([cond_dim, hidden_dim * 2, hidden_dim])

        self.layers = nn.ModuleList(
            [
                GraphTransformerLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    cond_dim=hidden_dim,
                )
                for _ in range(num_layers)
            ]
        )

        self.mlp_out_X = MLP([hidden_dim, hidden_dim, output_dims["X"]])
        self.mlp_out_E = MLP([hidden_dim, hidden_dim, output_dims["E"]])

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        global_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        :param X: (bs, n, dx)
        :param E: (bs, n, n, de)
        :param node_mask: (bs, n)
        :param t: (bs,) 归一化时间
        :param global_cond: (bs, d_cond) 可选全局条件（谱池化）
        :return: (h_i, h_ij, edge_logits)
        """
        h = self.mlp_in_X(X)  # (bs, n, d)
        e = self.mlp_in_E(E)  # (bs, n, n, d)
        e = self._symmetrize(e)

        t_emb = sinusoidal_embedding(t, self.hidden_dim)  # (bs, d)
        t_emb = self.time_mlp(t_emb)

        if self.use_global_cond:
            global_cond = self._pad_cond(global_cond)
            cond_in = torch.cat([t_emb, global_cond], dim=-1)
        else:
            cond_in = t_emb
        cond = self.global_mlp(cond_in)  # (bs, d)

        for layer in self.layers:
            h, e = layer(h, e, node_mask, cond)

        node_out = self.mlp_out_X(h) * node_mask.unsqueeze(-1).float()
        edge_out = self.mlp_out_E(e)

        return h, e, edge_out

    @staticmethod
    def _symmetrize(e: torch.Tensor) -> torch.Tensor:
        return (e + e.transpose(1, 2)) / 2.0

    @staticmethod
    def _pad_cond(g: torch.Tensor | None) -> torch.Tensor:
        """确保全局条件非空。"""
        if g is None:
            raise ValueError("use_global_cond=True 时必须提供 global_cond")
        return g


class GraphTransformerLayer(nn.Module):
    """单层图 Transformer：带边偏置的多头自注意力 + 边更新 + FiLM。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float, cond_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Linear(hidden_dim, num_heads)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.film = FiLM(hidden_dim, cond_dim)

        self.edge_mlp = MLP([hidden_dim * 3, hidden_dim * 2, hidden_dim])
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.dropout = dropout

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        node_mask: torch.Tensor,
        cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bs, n, d = h.shape

        # ---- 节点自注意力 ----
        qkv = self.qkv(h).reshape(bs, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)  # (bs,h,n,n)
        bias = self.edge_bias(e).permute(0, 3, 1, 2)  # (bs,h,n,n)
        attn = attn + bias

        attn_mask = ~(node_mask.unsqueeze(1) * node_mask.unsqueeze(2)).bool()
        attn = attn.masked_fill(attn_mask.unsqueeze(1), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = attn.masked_fill(torch.isnan(attn), 0.0)

        h_out = attn @ v  # (bs,h,n,d_h)
        h_out = h_out.transpose(1, 2).reshape(bs, n, d)
        h_out = self.out(h_out)
        h = h + F.dropout(h_out, p=self.dropout, training=self.training)
        h = self.norm1(h)
        h = self.film(h, cond.unsqueeze(1)) * node_mask.unsqueeze(-1).float()

        # ---- 边更新（对称化） ----
        hi = h.unsqueeze(2).expand(-1, -1, n, -1)
        hj = h.unsqueeze(1).expand(-1, n, -1, -1)
        e_in = torch.cat([hi, hj, e], dim=-1)  # (bs,n,n,3d)
        e_out = self.edge_mlp(e_in)
        e_out = (e_out + e_out.transpose(1, 2)) / 2.0
        e = e + F.dropout(e_out, p=self.dropout, training=self.training)
        e = self.edge_norm(e)
        e = e * node_mask.unsqueeze(1).unsqueeze(-1) * node_mask.unsqueeze(2).unsqueeze(-1)

        return h, e
