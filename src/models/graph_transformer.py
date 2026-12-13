"""可切换的母体图去噪骨干：Transformer、边感知 MPNN 与混合模型。

节点类型由分子式固定；仅预测干净图键类别。局部消息根据当前噪声图
聚合，全局注意力覆盖全部有效原子对；输出节点、对称原子对与键 logits。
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
        backbone: str = "transformer",
        edge_input_residual: bool = False,
        stable_film: bool = False,
        spectrum_peak_cross_attention: bool = False,
    ):
        """
        :param input_dims: {"X": dx, "E": de}
        :param output_dims: {"X": dx, "E": de}
        :param use_global_cond: 是否将全局谱表征作为条件注入 FiLM。
        """
        super().__init__()
        if hidden_dim < 1 or num_heads < 1 or hidden_dim % num_heads:
            raise ValueError("hidden_dim 必须为正数且能被 num_heads 整除")
        self.hidden_dim = hidden_dim
        self.backbone = backbone
        self.use_global_cond = use_global_cond
        self.edge_input_residual = edge_input_residual
        self.stable_film = stable_film
        self.spectrum_peak_cross_attention = bool(spectrum_peak_cross_attention)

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
                    backbone=backbone,
                    stable_film=stable_film,
                    spectrum_peak_cross_attention=self.spectrum_peak_cross_attention,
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
        spectrum_peaks: torch.Tensor | None = None,
        spectrum_peak_mask: torch.Tensor | None = None,
        compute_edge_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        :param X: (bs, n, dx)
        :param E: (bs, n, n, de)
        :param node_mask: (bs, n)
        :param t: (bs,) 归一化时间
        :param global_cond: (bs, d_cond) 可选全局条件（谱池化）
        :param spectrum_peaks: (bs, k, d) 可选逐峰谱图表征
        :param spectrum_peak_mask: (bs, k) 有效谱峰掩码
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
        if self.stable_film:
            cond = F.layer_norm(cond.float(), (self.hidden_dim,)).to(cond.dtype)

        if self.spectrum_peak_cross_attention and (
            spectrum_peaks is None or spectrum_peak_mask is None
        ):
            raise ValueError(
                "启用 spectrum_peak_cross_attention 时必须提供逐峰表征和峰掩码"
            )

        for layer in self.layers:
            h, e = layer(
                h, e, node_mask, cond, E[..., 1:].sum(-1),
                spectrum_peaks=spectrum_peaks,
                spectrum_peak_mask=spectrum_peak_mask,
            )

        if not compute_edge_logits:
            return h, e, None

        edge_out = self.mlp_out_E(e)
        if self.edge_input_residual:
            if E.shape[-1] != edge_out.shape[-1]:
                raise ValueError("输入边类别与输出边类别维度必须一致")
            edge_out = edge_out + E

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

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float,
                 cond_dim: int, backbone: str = "transformer",
                 stable_film: bool = False,
                 spectrum_peak_cross_attention: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        if backbone not in ("transformer", "mpnn", "hybrid"):
            raise ValueError(f"Unknown backbone: {backbone}")
        self.backbone = backbone
        self.stable_film = stable_film
        self.local = MLP([hidden_dim * 2, hidden_dim, hidden_dim]) if backbone != "transformer" else None
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Linear(hidden_dim, num_heads)
        self.spectrum_cross_attention = (
            nn.MultiheadAttention(
                hidden_dim, num_heads, dropout=dropout, batch_first=True
            )
            if spectrum_peak_cross_attention else None
        )
        if self.spectrum_cross_attention is not None:
            # A zero scalar gate makes the new branch an exact no-op at warm start,
            # while allowing the gate itself to receive gradients on the first step.
            self.spectrum_peak_attention_gate = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("spectrum_peak_attention_gate", None)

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
        adjacency: torch.Tensor,
        spectrum_peaks: torch.Tensor | None = None,
        spectrum_peak_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bs, n, d = h.shape

        local_out = torch.zeros_like(h)
        if self.local is not None:
            valid = node_mask[:, :, None] & node_mask[:, None, :]
            off = ~torch.eye(n, device=h.device, dtype=torch.bool)
            weights = adjacency * valid * off
            messages = self.local(torch.cat([h[:, None].expand(-1, n, -1, -1), e], -1))
            local_out = (messages * weights.unsqueeze(-1)).sum(2) / weights.sum(2, keepdim=True).clamp_min(1)
        # ---- 节点自注意力 ----
        qkv = self.qkv(h).reshape(bs, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)  # (bs,h,n,n)
        bias = self.edge_bias(e).permute(0, 3, 1, 2)  # (bs,h,n,n)
        attn = attn + bias

        # Padded queries are zeroed below. Keep at least their diagonal key
        # available here; an all -inf row has undefined softmax gradients.
        valid_keys = node_mask[:, None, :].expand(-1, n, -1)
        valid_keys = valid_keys | torch.eye(n, device=h.device, dtype=torch.bool)
        attn = attn.masked_fill(~valid_keys.unsqueeze(1), float("-inf"))
        attn = F.softmax(attn, dim=-1)

        h_out = attn @ v  # (bs,h,n,d_h)
        h_out = h_out.transpose(1, 2).reshape(bs, n, d)
        h_out = self.out(h_out)
        h_out = local_out if self.backbone == "mpnn" else h_out + local_out
        h = h + F.dropout(h_out, p=self.dropout, training=self.training)
        h = self.norm1(h)
        if self.spectrum_cross_attention is not None:
            if spectrum_peaks is None or spectrum_peak_mask is None:
                raise ValueError(
                    "逐峰交叉注意力层必须接收逐峰表征和峰掩码"
                )
            peak_mask = spectrum_peak_mask.bool()
            if peak_mask.shape[1] == 0:
                raise ValueError("逐峰交叉注意力至少需要一个峰位槽")
            safe_peak_mask = peak_mask.clone()
            empty_spectra = ~safe_peak_mask.any(dim=-1)
            safe_peak_mask[:, 0] |= empty_spectra
            masked_peaks = spectrum_peaks.masked_fill(~peak_mask.unsqueeze(-1), 0.0)
            peak_context, _ = self.spectrum_cross_attention(
                query=h,
                key=masked_peaks,
                value=masked_peaks,
                key_padding_mask=~safe_peak_mask,
                need_weights=False,
            )
            peak_context = peak_context * (~empty_spectra).view(bs, 1, 1)
            gate = torch.tanh(self.spectrum_peak_attention_gate)
            h = h + gate * F.dropout(peak_context, p=self.dropout, training=self.training)
        h = self.film(h, cond.unsqueeze(1))
        if self.stable_film:
            h = F.layer_norm(h.float(), (self.hidden_dim,)).to(h.dtype)
        h = h * node_mask.unsqueeze(-1).float()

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
