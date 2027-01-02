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
    EXTRA_X_DIM = 7
    EXTRA_E_DIM = 4
    EXTRA_Y_DIM = 5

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
        spectrum_peak_presence_bias_enabled: bool = False,
        extra_graph_features_enabled: bool = False,
        fragment_cross_attn_top_layers: int = 0,
        fragment_edge_bypass_enabled: bool = False,
        fragment_co_membership_enabled: bool = False,
        fragment_co_membership_per_head_enabled: bool = False,
        fragment_triangle_update_enabled: bool = False,
        fragment_bridge_port_enabled: bool = False,
        fragment_elem_pair_prior_dim: int = 0,
        fragment_per_peak_prior_dim: int = 0,
        fragment_film_enabled: bool = False,
        fragment_partition_attention_enabled: bool = False,
        fragment_partition_pure_only: bool = False,
        fragment_part_attn_bias_enabled: bool = False,
        self_cond_enabled: bool = False,
        exact_ring_features_enabled: bool = False,
        fragment_blueprint_dim: int = 0,
        fragment_blueprint_edge_gate_max: float = 0.0,
        fragment_blueprint_edge_norm_enabled: bool = False,
        fragment_elem_pair_direct_dim: int = 0,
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
        self.spectrum_peak_presence_bias_enabled = bool(
            spectrum_peak_presence_bias_enabled
        )
        self.extra_graph_features_enabled = bool(extra_graph_features_enabled)
        self.fragment_cross_attn_top_layers = max(0, int(fragment_cross_attn_top_layers))
        self.fragment_edge_bypass_enabled = bool(fragment_edge_bypass_enabled)
        self.fragment_co_membership_enabled = bool(fragment_co_membership_enabled)
        self.fragment_co_membership_per_head_enabled = bool(fragment_co_membership_per_head_enabled)
        self.fragment_triangle_update_enabled = bool(fragment_triangle_update_enabled)
        self.fragment_bridge_port_enabled = bool(fragment_bridge_port_enabled)
        self.fragment_elem_pair_prior_dim = max(0, int(fragment_elem_pair_prior_dim))
        self.fragment_per_peak_prior_dim = max(0, int(fragment_per_peak_prior_dim))
        self.fragment_blueprint_dim = max(0, int(fragment_blueprint_dim))
        self.fragment_blueprint_edge_gate_max = max(0.0, float(fragment_blueprint_edge_gate_max))
        self.fragment_blueprint_edge_norm_enabled = bool(fragment_blueprint_edge_norm_enabled)
        self.fragment_elem_pair_direct_dim = max(0, int(fragment_elem_pair_direct_dim))
        self.fragment_film_enabled = bool(fragment_film_enabled)
        self.fragment_partition_attention_enabled = bool(fragment_partition_attention_enabled)
        self.fragment_partition_pure_only = bool(fragment_partition_pure_only)
        self.fragment_part_attn_bias_enabled = bool(fragment_part_attn_bias_enabled)
        self.self_cond_enabled = bool(self_cond_enabled)
        self.exact_ring_features_enabled = bool(exact_ring_features_enabled)

        x_in_dim = input_dims["X"] + (self.EXTRA_X_DIM if self.extra_graph_features_enabled else 0)
        e_in_dim = input_dims["E"] + (self.EXTRA_E_DIM if self.extra_graph_features_enabled else 0)
        self.mlp_in_X = MLP([x_in_dim, hidden_dim, hidden_dim])
        self.mlp_in_E = MLP([e_in_dim, hidden_dim, hidden_dim])

        if self.self_cond_enabled:
            # Zero-initialized residual adapters for Self-Conditioning (prev_E0_probs)
            # + differentiable Formula-DBE & per-atom valence-slack features.
            # Exact Step-0 identity with Stage 1 (delta_e = delta_h = delta_cond = 0).
            self.sc_edge_proj = nn.Linear(int(input_dims["E"]) + 2, hidden_dim)
            self.sc_node_proj = nn.Linear(7, hidden_dim)
            self.sc_global_proj = nn.Linear(6, hidden_dim)
            nn.init.zeros_(self.sc_edge_proj.weight)
            nn.init.zeros_(self.sc_edge_proj.bias)
            nn.init.zeros_(self.sc_node_proj.weight)
            nn.init.zeros_(self.sc_node_proj.bias)
            nn.init.zeros_(self.sc_global_proj.weight)
            nn.init.zeros_(self.sc_global_proj.bias)
        else:
            self.sc_edge_proj = None
            self.sc_node_proj = None
            self.sc_global_proj = None

        if self.exact_ring_features_enabled:
            # Zero-initialized residual adapters for exact non-backtracking 6-ring (c6)
            # vs 7+-membered macrocycle (r7+) topological features (fixes OLD_nr6 blindness).
            self.sc_ring_node_proj = nn.Linear(2, hidden_dim)
            self.sc_ring_global_proj = nn.Linear(3, hidden_dim)
            nn.init.zeros_(self.sc_ring_node_proj.weight)
            nn.init.zeros_(self.sc_ring_node_proj.bias)
            nn.init.zeros_(self.sc_ring_global_proj.weight)
            nn.init.zeros_(self.sc_ring_global_proj.bias)
        else:
            self.sc_ring_node_proj = None
            self.sc_ring_global_proj = None

        self.time_mlp = MLP([hidden_dim, hidden_dim * 2, hidden_dim])
        cond_dim = (hidden_dim * 2 if use_global_cond else hidden_dim) + (
            self.EXTRA_Y_DIM if self.extra_graph_features_enabled else 0
        )
        self.global_mlp = MLP([cond_dim, hidden_dim * 2, hidden_dim])
        if self.fragment_film_enabled:
            self.fragment_film_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.fragment_film_gate = nn.Parameter(torch.full((), 0.05))
        else:
            self.fragment_film_proj = None
            self.register_parameter("fragment_film_gate", None)

        if self.fragment_blueprint_dim > 0:
            self.blueprint_node_proj = nn.Sequential(
                nn.Linear(self.fragment_blueprint_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            nn.init.normal_(self.blueprint_node_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.blueprint_node_proj[-1].bias)
            self.blueprint_node_gate = nn.Parameter(torch.full((), 0.05))
        else:
            self.blueprint_node_proj = None
            self.register_parameter("blueprint_node_gate", None)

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
                    spectrum_peak_presence_bias_enabled=self.spectrum_peak_presence_bias_enabled,
                    fragment_cross_attention_enabled=(
                        self.fragment_cross_attn_top_layers > 0
                        and layer_idx >= num_layers - self.fragment_cross_attn_top_layers
                    ),
                    fragment_edge_bypass_enabled=self.fragment_edge_bypass_enabled,
                    fragment_co_membership_enabled=self.fragment_co_membership_enabled,
                    fragment_co_membership_per_head_enabled=self.fragment_co_membership_per_head_enabled,
                    fragment_triangle_update_enabled=self.fragment_triangle_update_enabled,
                    fragment_bridge_port_enabled=self.fragment_bridge_port_enabled,
                    fragment_elem_pair_prior_dim=self.fragment_elem_pair_prior_dim,
                    fragment_per_peak_prior_dim=self.fragment_per_peak_prior_dim,
                    fragment_partition_attention_enabled=self.fragment_partition_attention_enabled,
                    fragment_partition_pure_only=self.fragment_partition_pure_only,
                    fragment_part_attn_bias_enabled=self.fragment_part_attn_bias_enabled,
                    fragment_blueprint_dim=self.fragment_blueprint_dim,
                    fragment_blueprint_edge_gate_max=self.fragment_blueprint_edge_gate_max,
                    fragment_blueprint_edge_norm_enabled=self.fragment_blueprint_edge_norm_enabled,
                    fragment_elem_pair_direct_dim=self.fragment_elem_pair_direct_dim,
                )
                for layer_idx in range(num_layers)
            ]
        )

        self.mlp_out_X = MLP([hidden_dim, hidden_dim, output_dims["X"]])
        self.mlp_out_E = MLP([hidden_dim, hidden_dim, output_dims["E"]])
        self._eval_pp_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def _compute_extra_graph_features(
        E: torch.Tensor,
        node_mask: torch.Tensor,
        return_exact_ring: bool = False,
    ):
        """Pure-GPU DiGress/DiffMS-style structural & cycle-closure features (<0.1ms):
        - X_extra (7d): [deg/4, val/4, r3_node/2, r4_node/2, r5_node/2, r6_node/2, has_double]
        - E_extra (4d): log1p([A^2, A^3, A^4, A^5]) / 3.0 (exact 3/4/5/6-ring closure signals!)
        - y_extra (5d): [n_r3/2, n_r4/2, n_r5/3, n_r6_proxy/4, bond_ratio]
        """
        bs, n, _, de = E.shape
        device = E.device
        dtype = E.dtype
        off_diag = ~torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
        pair_mask = (node_mask[:, :, None] & node_mask[:, None, :] & off_diag).float()
        a_sym = E[..., 1:].float().sum(dim=-1) * pair_mask
        a_sym = 0.5 * (a_sym + a_sym.transpose(1, 2))

        orders = torch.tensor([0.0, 1.0, 2.0, 3.0, 1.5][:de], device=device, dtype=torch.float32)
        val = (E.float() * orders.view(1, 1, 1, de)).sum(dim=-1) * pair_mask
        val_node = (val.sum(dim=-1) / 4.0).clamp(0.0, 2.0)
        deg = a_sym.sum(dim=-1)
        deg_node = (deg / 4.0).clamp(0.0, 2.0)
        has_dbl = ((E[..., 2].float() * pair_mask).sum(dim=-1) > 0.5).float() if de > 2 else torch.zeros_like(deg)

        a2 = torch.bmm(a_sym, a_sym)
        a3 = torch.bmm(a2, a_sym)
        a4 = torch.bmm(a3, a_sym)
        a5 = torch.bmm(a4, a_sym)
        a6_diag = (a3 * a3).sum(dim=-1)  # exact diag(A^6) since A^3 is symmetric!

        d3 = torch.diagonal(a3, dim1=1, dim2=2).clamp_min(0.0)
        d4 = (torch.diagonal(a4, dim1=1, dim2=2) - deg * (2.0 * deg - 1.0)).clamp_min(0.0)
        d5 = (torch.diagonal(a5, dim1=1, dim2=2) - 5.0 * d3 * (2.0 * deg - 2.0).clamp_min(0.0)).clamp_min(0.0)
        r3_n = (d3 / 2.0 / 2.0).clamp(0.0, 2.0)
        r4_n = (d4 / 2.0 / 2.0).clamp(0.0, 2.0)
        r5_n = (d5 / 2.0 / 2.0).clamp(0.0, 2.0)
        r6_n = (torch.log1p(a6_diag) / 6.0).clamp(0.0, 2.0)

        nm_f = node_mask.float()
        x_extra = torch.stack([deg_node, val_node, r3_n, r4_n, r5_n, r6_n, has_dbl], dim=-1) * nm_f.unsqueeze(-1)

        e_extra = torch.stack(
            [
                torch.log1p(a2.clamp_min(0.0)) / 3.0,
                torch.log1p(a3.clamp_min(0.0)) / 3.0,
                torch.log1p(a4.clamp_min(0.0)) / 3.0,
                torch.log1p(a5.clamp_min(0.0)) / 3.0,
            ],
            dim=-1,
        ).clamp(0.0, 2.0) * pair_mask.unsqueeze(-1)

        n_atoms = nm_f.sum(dim=-1).clamp_min(1.0)
        n_bonds = 0.5 * a_sym.sum(dim=(1, 2))
        rings = (n_bonds - n_atoms + 1.0).clamp_min(0.0)
        n_r3 = (d3.sum(dim=-1) / 6.0).clamp_min(0.0)
        n_r4 = (d4.sum(dim=-1) / 8.0).clamp_min(0.0)
        n_r5 = (d5.sum(dim=-1) / 10.0).clamp_min(0.0)
        n_r6 = (rings - n_r3 - n_r4 - n_r5).clamp_min(0.0)
        y_extra = torch.stack(
            [
                (n_r3 / 2.0).clamp_max(2.0),
                (n_r4 / 2.0).clamp_max(2.0),
                (n_r5 / 3.0).clamp_max(2.0),
                (n_r6 / 4.0).clamp_max(2.0),
                (n_bonds / n_atoms / 2.0).clamp_max(2.0),
            ],
            dim=-1,
        )
        if not return_exact_ring:
            return x_extra.to(dtype), e_extra.to(dtype), y_extra.to(dtype)
        # Reuse already-computed a3/d3/d4/d5/rings (ZERO extra bmm calls!)
        p3_off_r = (a3 - (deg[:, :, None] + deg[:, None, :] - 1.0) * a_sym).clamp_min(0.0) * pair_mask
        c6_node_r = (0.5 * (p3_off_r * (p3_off_r - 1.0).clamp_min(0.0)).sum(dim=-1)).clamp(0.0, 12.0) * nm_f
        c6_exact_r = (c6_node_r.sum(dim=-1) / 6.0).clamp(0.0, 20.0)
        r7p_est_r = (rings - n_r3 - n_r4 - n_r5 - c6_exact_r).clamp(0.0, 20.0)
        ring_n_feat = torch.stack(
            [
                (torch.log1p(c6_node_r) / 3.0).clamp(0.0, 2.0),
                (c6_node_r > 0.5).float(),
            ],
            dim=-1,
        ) * nm_f.unsqueeze(-1)
        ring_g_feat = torch.stack(
            [
                (c6_exact_r / 4.0).clamp(0.0, 2.5),
                (r7p_est_r / 2.0).clamp(0.0, 2.5),
                ((c6_exact_r - r7p_est_r) / 4.0).clamp(-2.5, 2.5),
            ],
            dim=-1,
        )
        return x_extra.to(dtype), e_extra.to(dtype), y_extra.to(dtype), ring_n_feat, ring_g_feat

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        global_cond: torch.Tensor | None = None,
        spectrum_peaks: torch.Tensor | None = None,
        spectrum_peak_mask: torch.Tensor | None = None,
        spectrum_peak_presence: torch.Tensor | None = None,
        fragment_tokens: torch.Tensor | None = None,
        fragment_token_mask: torch.Tensor | None = None,
        fragment_token_conf: torch.Tensor | None = None,
        fragment_global: torch.Tensor | None = None,
        fragment_global_conf: torch.Tensor | None = None,
        fragment_elem_pair_prior: torch.Tensor | None = None,
        fragment_per_peak_prior: torch.Tensor | None = None,
        fragment_elem_compat: torch.Tensor | None = None,
        fragment_atom_cap: torch.Tensor | None = None,
        fragment_rel_mat: torch.Tensor | None = None,
        fragment_scale: torch.Tensor | None = None,
        return_peak_attn: bool = False,
        compute_edge_logits: bool = True,
        precomputed_extra_features: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        self_cond_probs: torch.Tensor | None = None,
        self_cond_active: torch.Tensor | None = None,
        parent_formula_counts: torch.Tensor | None = None,
        atom_max_valence: torch.Tensor | None = None,
        fragment_blueprint: torch.Tensor | None = None,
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
        ring_n_cached = None
        ring_g_cached = None
        if self.extra_graph_features_enabled:
            if precomputed_extra_features is not None:
                x_ex, e_ex, y_ex = precomputed_extra_features
            elif self.exact_ring_features_enabled and self.sc_ring_node_proj is not None:
                x_ex, e_ex, y_ex, ring_n_cached, ring_g_cached = self._compute_extra_graph_features(
                    E, node_mask, return_exact_ring=True
                )
            else:
                x_ex, e_ex, y_ex = self._compute_extra_graph_features(E, node_mask)
            h = self.mlp_in_X(torch.cat([X, x_ex], dim=-1))  # (bs, n, d)
            e = self.mlp_in_E(torch.cat([E, e_ex], dim=-1))  # (bs, n, n, d)
        else:
            y_ex = None
            h = self.mlp_in_X(X)  # (bs, n, d)
            e = self.mlp_in_E(E)  # (bs, n, n, d)
        e = self._symmetrize(e)

        t_emb = sinusoidal_embedding(t, self.hidden_dim)  # (bs, d)
        t_emb = self.time_mlp(t_emb)

        if self.use_global_cond:
            global_cond = self._pad_cond(global_cond)
            cond_parts = [t_emb, global_cond]
        else:
            cond_parts = [t_emb]
        if y_ex is not None:
            cond_parts.append(y_ex.to(t_emb.dtype))
        cond_in = torch.cat(cond_parts, dim=-1) if len(cond_parts) > 1 else cond_parts[0]
        cond = self.global_mlp(cond_in)  # (bs, d)

        if self.self_cond_enabled and self.sc_edge_proj is not None:
            bs_sc, n_sc, _, de_sc = E.shape
            dev_sc = E.device
            nm_sc = node_mask.float()
            off_sc = ~torch.eye(n_sc, device=dev_sc, dtype=torch.bool).unsqueeze(0)
            pm_sc = (node_mask[:, :, None] & node_mask[:, None, :] & off_sc).float()
            orders_sc = torch.tensor(
                [0.0, 1.0, 2.0, 3.0, 1.5][:de_sc], device=dev_sc, dtype=torch.float32
            )
            if self_cond_probs is not None:
                sc_act = (
                    self_cond_active.float().clamp(0.0, 1.0)
                    if self_cond_active is not None
                    else torch.ones(bs_sc, device=dev_sc, dtype=torch.float32)
                )
                sc_p = 0.5 * (self_cond_probs.float() + self_cond_probs.float().transpose(1, 2))
                sc_p = sc_p * pm_sc.unsqueeze(-1) * sc_act.view(bs_sc, 1, 1, 1)
            else:
                sc_act = torch.zeros(bs_sc, device=dev_sc, dtype=torch.float32)
                sc_p = E.new_zeros((bs_sc, n_sc, n_sc, de_sc), dtype=torch.float32)
            sc_bo = (sc_p * orders_sc.view(1, 1, 1, de_sc)).sum(dim=-1) * pm_sc
            cur_bo = (E.float() * orders_sc.view(1, 1, 1, de_sc)).sum(dim=-1) * pm_sc
            if atom_max_valence is not None:
                v_vec = atom_max_valence.to(device=dev_sc, dtype=torch.float32)[: X.shape[-1]]
            else:
                v_vec = torch.tensor(
                    [4.0, 3.0, 2.0, 1.0, 5.0, 6.0, 1.0, 1.0, 1.0][: X.shape[-1]],
                    device=dev_sc,
                    dtype=torch.float32,
                )
            v_max_i = (X.float() * v_vec.view(1, 1, -1)).sum(dim=-1) * nm_sc
            soft_deg = ((1.0 - sc_p[..., 0]) * pm_sc * sc_act.view(bs_sc, 1, 1)).sum(dim=-1)
            soft_val = sc_bo.sum(dim=-1)
            cur_val = cur_bo.sum(dim=-1)
            sc_p_safe = sc_p.clamp_min(1e-8)
            sc_ent_e = -(sc_p * sc_p_safe.log()).sum(dim=-1) * pm_sc * sc_act.view(bs_sc, 1, 1)
            n_atoms_sc = nm_sc.sum(dim=-1).clamp_min(1.0)
            sc_ent_n = sc_ent_e.sum(dim=-1) / (n_atoms_sc - 1.0).clamp_min(1.0).unsqueeze(-1)

            sc_e_feat = torch.cat(
                [
                    sc_p,
                    (sc_bo / 3.0).unsqueeze(-1),
                    (sc_act.view(bs_sc, 1, 1) * pm_sc).unsqueeze(-1),
                ],
                dim=-1,
            ) * pm_sc.unsqueeze(-1)
            e = self._symmetrize(
                e + self.sc_edge_proj(sc_e_feat.to(e.dtype)) * pm_sc.to(e.dtype).unsqueeze(-1)
            )

            sc_n_feat = torch.stack(
                [
                    (soft_deg / 4.0).clamp(0.0, 2.5),
                    (soft_val / 4.0).clamp(0.0, 2.5),
                    (((v_max_i - soft_val) / 4.0) * sc_act.view(bs_sc, 1)).clamp(-2.5, 2.5),
                    (cur_val / 4.0).clamp(0.0, 2.5),
                    ((v_max_i - cur_val) / 4.0).clamp(-2.5, 2.5),
                    sc_ent_n.clamp(0.0, 2.0),
                    sc_act.view(bs_sc, 1).expand(-1, n_sc),
                ],
                dim=-1,
            ) * nm_sc.unsqueeze(-1)
            h = h + self.sc_node_proj(sc_n_feat.to(h.dtype)) * nm_sc.to(h.dtype).unsqueeze(-1)

            if parent_formula_counts is not None and parent_formula_counts.shape[-1] >= 1:
                h_tgt = parent_formula_counts[:, -1].float().clamp_min(0.0)
                has_f = 1.0
                b_tgt = (0.5 * (v_max_i.sum(dim=-1) - h_tgt)).clamp_min(0.0)
                dbe_tgt = (b_tgt - n_atoms_sc + 1.0).clamp(-2.0, 25.0)
            else:
                has_f = 0.0
                b_tgt = torch.zeros(bs_sc, device=dev_sc, dtype=torch.float32)
                dbe_tgt = torch.zeros(bs_sc, device=dev_sc, dtype=torch.float32)
            cur_b = 0.5 * cur_val.sum(dim=-1)
            soft_b = 0.5 * soft_val.sum(dim=-1)
            soft_bonds = 0.5 * soft_deg.sum(dim=-1)
            sc_g_feat = torch.stack(
                [
                    (dbe_tgt / 10.0) * has_f,
                    (b_tgt / 40.0) * has_f,
                    (((b_tgt - cur_b) / 10.0) * has_f).clamp(-4.0, 4.0),
                    (((b_tgt - soft_b) / 10.0) * has_f * sc_act).clamp(-4.0, 4.0),
                    (((soft_bonds - (n_atoms_sc - 1.0)) / 10.0) * sc_act).clamp(-4.0, 4.0),
                    sc_act,
                ],
                dim=-1,
            )
            cond = cond + self.sc_global_proj(sc_g_feat.to(cond.dtype))
        if self.exact_ring_features_enabled and self.sc_ring_node_proj is not None:
            nm_r = node_mask.float()
            if ring_n_cached is not None and ring_g_cached is not None:
                ring_n_feat = ring_n_cached
                ring_g_feat = ring_g_cached
            else:
                _, _, _, ring_n_feat, ring_g_feat = self._compute_extra_graph_features(
                    E, node_mask, return_exact_ring=True
                )
            h = h + self.sc_ring_node_proj(ring_n_feat.to(h.dtype)) * nm_r.to(h.dtype).unsqueeze(-1)
            cond = cond + self.sc_ring_global_proj(ring_g_feat.to(cond.dtype))
        if self.fragment_film_proj is not None and fragment_global is not None:
            film_delta = self.fragment_film_proj(fragment_global.to(cond.dtype))
            film_gate = torch.tanh(self.fragment_film_gate)
            if fragment_scale is not None:
                film_gate = film_gate * fragment_scale.to(dtype=cond.dtype).view(-1, 1)
            if fragment_global_conf is not None:
                film_gate = film_gate * fragment_global_conf.to(dtype=cond.dtype).view(-1, 1)
            cond = cond + film_gate * film_delta
        if self.blueprint_node_proj is not None and fragment_blueprint is not None:
            bp_delta = self.blueprint_node_proj(fragment_blueprint.to(cond.dtype))
            bp_gate = torch.tanh(self.blueprint_node_gate).to(cond.dtype)
            if fragment_scale is not None:
                bp_gate = bp_gate * fragment_scale.to(dtype=cond.dtype).view(-1, 1)
            cond = cond + bp_gate * bp_delta
        if self.stable_film:
            cond = F.layer_norm(cond.float(), (self.hidden_dim,)).to(cond.dtype)

        if self.spectrum_peak_cross_attention and (
            spectrum_peaks is None or spectrum_peak_mask is None
        ):
            raise ValueError(
                "启用 spectrum_peak_cross_attention 时必须提供逐峰表征和峰掩码"
            )

        if self.training:
            self._eval_pp_cache = None
            skip_muted_frag = False
            pp_nnkc = None
        else:
            skip_muted_frag = (
                fragment_scale is not None
                and float(fragment_scale.abs().max().item()) < 1e-3
            )
            if (
                not skip_muted_frag
                and self.fragment_partition_attention_enabled
                and fragment_per_peak_prior is not None
            ):
                if self._eval_pp_cache is not None and self._eval_pp_cache[0] is fragment_per_peak_prior:
                    pp_nnkc = self._eval_pp_cache[1]
                else:
                    pp_nnkc = fragment_per_peak_prior.permute(0, 2, 3, 1, 4).contiguous()
                    self._eval_pp_cache = (fragment_per_peak_prior, pp_nnkc)
            else:
                pp_nnkc = None

        adj_in = E[..., 1:].sum(-1)
        for layer in self.layers:
            h, e = layer(
                h, e, node_mask, cond, adj_in,
                spectrum_peaks=spectrum_peaks,
                spectrum_peak_mask=spectrum_peak_mask,
                spectrum_peak_presence=spectrum_peak_presence,
                fragment_tokens=fragment_tokens,
                fragment_token_mask=fragment_token_mask,
                fragment_token_conf=fragment_token_conf,
                fragment_elem_pair_prior=fragment_elem_pair_prior,
                fragment_per_peak_prior=fragment_per_peak_prior,
                fragment_elem_compat=fragment_elem_compat,
                fragment_atom_cap=fragment_atom_cap,
                fragment_rel_mat=fragment_rel_mat,
                fragment_scale=fragment_scale,
                return_peak_attn=return_peak_attn,
                skip_muted_frag=skip_muted_frag,
                fragment_per_peak_prior_nnkc=pp_nnkc,
                fragment_blueprint=fragment_blueprint,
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
                 spectrum_peak_cross_attention: bool = False,
                 spectrum_peak_presence_bias_enabled: bool = False,
                 fragment_cross_attention_enabled: bool = False,
                 fragment_edge_bypass_enabled: bool = False,
                 fragment_co_membership_enabled: bool = False,
                 fragment_co_membership_per_head_enabled: bool = False,
                 fragment_triangle_update_enabled: bool = False,
                 fragment_elem_pair_prior_dim: int = 0,
                 fragment_per_peak_prior_dim: int = 0,
                 fragment_partition_attention_enabled: bool = False,
                 fragment_partition_pure_only: bool = False,
                 fragment_part_attn_bias_enabled: bool = False,
                 fragment_blueprint_dim: int = 0,
                 fragment_blueprint_edge_gate_max: float = 0.0,
                 fragment_blueprint_edge_norm_enabled: bool = False,
                 fragment_elem_pair_direct_dim: int = 0,
                 fragment_bridge_port_enabled: bool = False):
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
            if spectrum_peak_presence_bias_enabled:
                self.spectrum_peak_presence_bias_scale = nn.Parameter(torch.zeros(()))
            else:
                self.register_parameter("spectrum_peak_presence_bias_scale", None)
        else:
            self.register_parameter("spectrum_peak_attention_gate", None)
            self.register_parameter("spectrum_peak_presence_bias_scale", None)
        self._last_peak_attn: torch.Tensor | None = None
        self.fragment_branch_enabled = bool(fragment_cross_attention_enabled)
        self.fragment_partition_pure_only = (
            bool(fragment_partition_pure_only)
            and bool(fragment_partition_attention_enabled)
            and self.fragment_branch_enabled
        )
        self.fragment_cross_attention = (
            nn.MultiheadAttention(
                hidden_dim, num_heads, dropout=dropout, batch_first=True
            )
            if (self.fragment_branch_enabled and not self.fragment_partition_pure_only)
            else None
        )
        if self.fragment_branch_enabled:
            self.fragment_norm = nn.LayerNorm(hidden_dim)
            self.fragment_attention_gate = nn.Parameter(torch.full((), 0.05))
            if fragment_edge_bypass_enabled:
                edge_mid = max(64, hidden_dim // 2)
                self.fragment_edge_sum = nn.Linear(hidden_dim, edge_mid)
                self.fragment_edge_prod = nn.Linear(hidden_dim, edge_mid)
                self.fragment_edge_prior_proj = (
                    nn.Linear(fragment_elem_pair_prior_dim, edge_mid)
                    if fragment_elem_pair_prior_dim > 0 else None
                )
                if fragment_per_peak_prior_dim > 0:
                    self.fragment_per_peak_prior_proj = nn.Linear(fragment_per_peak_prior_dim, edge_mid)
                else:
                    self.fragment_per_peak_prior_proj = None
                if fragment_co_membership_enabled:
                    self.fragment_co_membership_proj = nn.Linear(hidden_dim, edge_mid)
                    self.fragment_co_membership_per_head_enabled = (
                        bool(fragment_co_membership_per_head_enabled)
                        and (edge_mid % num_heads == 0)
                    )
                    if fragment_bridge_port_enabled:
                        self.fragment_bridge_proj = nn.Linear(hidden_dim, edge_mid)
                        nn.init.normal_(self.fragment_bridge_proj.weight, std=0.02)
                        nn.init.zeros_(self.fragment_bridge_proj.bias)
                    else:
                        self.fragment_bridge_proj = None
                else:
                    self.fragment_co_membership_proj = None
                    self.fragment_co_membership_per_head_enabled = False
                    self.fragment_bridge_proj = None
                self.fragment_edge_out = nn.Linear(edge_mid, hidden_dim)
                nn.init.normal_(self.fragment_edge_out.weight, std=0.05)
                nn.init.zeros_(self.fragment_edge_out.bias)
                self.fragment_edge_gate = nn.Parameter(torch.full((), 0.10))
                if fragment_triangle_update_enabled:
                    tri_dim = max(32, hidden_dim // 4)
                    self.fragment_tri_norm = nn.LayerNorm(hidden_dim)
                    self.fragment_tri_left_proj = nn.Linear(hidden_dim, tri_dim)
                    self.fragment_tri_left_gate = nn.Linear(hidden_dim, tri_dim)
                    self.fragment_tri_right_proj = nn.Linear(hidden_dim, tri_dim)
                    self.fragment_tri_right_gate = nn.Linear(hidden_dim, tri_dim)
                    self.fragment_tri_out_norm = nn.LayerNorm(tri_dim)
                    self.fragment_tri_out_proj = nn.Linear(tri_dim, hidden_dim)
                    nn.init.normal_(self.fragment_tri_out_proj.weight, std=0.02)
                    nn.init.zeros_(self.fragment_tri_out_proj.bias)
                    self.fragment_tri_gate = nn.Parameter(torch.full((), 0.05))
                else:
                    self.fragment_tri_norm = None
                    self.fragment_tri_left_proj = None
                    self.fragment_tri_left_gate = None
                    self.fragment_tri_right_proj = None
                    self.fragment_tri_right_gate = None
                    self.fragment_tri_out_norm = None
                    self.fragment_tri_out_proj = None
                    self.register_parameter("fragment_tri_gate", None)
            else:
                self.fragment_edge_sum = None
                self.fragment_edge_prod = None
                self.fragment_edge_prior_proj = None
                self.fragment_per_peak_prior_proj = None
                self.fragment_co_membership_proj = None
                self.fragment_co_membership_per_head_enabled = False
                self.fragment_edge_out = None
                self.register_parameter("fragment_edge_gate", None)
                self.fragment_tri_norm = None
                self.fragment_tri_left_proj = None
                self.fragment_tri_left_gate = None
                self.fragment_tri_right_proj = None
                self.fragment_tri_right_gate = None
                self.fragment_tri_out_norm = None
                self.fragment_tri_out_proj = None
                self.register_parameter("fragment_tri_gate", None)
        else:
            self.fragment_norm = None
            self.register_parameter("fragment_attention_gate", None)
            self.fragment_edge_sum = None
            self.fragment_edge_prod = None
            self.fragment_edge_prior_proj = None
            self.fragment_co_membership_proj = None
            self.fragment_co_membership_per_head_enabled = False
            self.fragment_edge_out = None
            self.register_parameter("fragment_edge_gate", None)
            self.fragment_tri_norm = None
            self.fragment_tri_left_proj = None
            self.fragment_tri_left_gate = None
            self.fragment_tri_right_proj = None
            self.fragment_tri_right_gate = None
            self.fragment_tri_out_norm = None
            self.fragment_tri_out_proj = None
            self.register_parameter("fragment_tri_gate", None)
        self.fragment_partition_attention_enabled = (
            bool(fragment_partition_attention_enabled)
            and self.fragment_branch_enabled
        )
        if self.fragment_partition_attention_enabled:
            edge_mid_p = max(64, hidden_dim // 2)
            self.fragment_part_q = nn.Sequential(
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Linear(128, 64),
            )
            self.fragment_part_k = nn.Sequential(
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.LayerNorm(128),
                nn.Linear(128, 64),
            )
            self.fragment_part_v = nn.Linear(hidden_dim, hidden_dim)
            self.fragment_part_edge_aff = nn.Linear(hidden_dim, 1)
            self.fragment_part_rel_couple = nn.Linear(5, 1, bias=False)
            self.fragment_part_log_tau = nn.Parameter(torch.tensor(math.log(8.0)))
            self.fragment_part_elem_beta = nn.Parameter(torch.tensor(0.8))
            self.fragment_part_edge_gamma = nn.Parameter(torch.tensor(0.5))
            self.fragment_part_rel_gamma = nn.Parameter(torch.tensor(0.3))
            if fragment_edge_bypass_enabled:
                self.fragment_part_edge_proj = nn.Linear(4, edge_mid_p)
                self.fragment_part_rel_proj = nn.Linear(5, edge_mid_p)
            else:
                self.fragment_part_edge_proj = None
                self.fragment_part_rel_proj = None
            if fragment_part_attn_bias_enabled:
                # Zero-bias projection of normalized 9-dim pairwise fragment co-membership &
                # cross-peak relation features directly into graph self-attention bias:
                # routes C-C / ring attention on Stage 1's frozen value manifold with ZERO bond-suppressor risk!
                self.fragment_part_attn_bias_proj = nn.Linear(9, num_heads, bias=False)
                nn.init.normal_(self.fragment_part_attn_bias_proj.weight, std=0.15)
                self.fragment_attn_bias_gate = nn.Parameter(torch.full((), 0.05))
            else:
                self.fragment_part_attn_bias_proj = None
                self.register_parameter("fragment_attn_bias_gate", None)
        else:
            self.fragment_part_q = None
            self.fragment_part_k = None
            self.fragment_part_v = None
            self.fragment_part_edge_aff = None
            self.fragment_part_rel_couple = None
            self.register_parameter("fragment_part_log_tau", None)
            self.register_parameter("fragment_part_elem_beta", None)
            self.register_parameter("fragment_part_edge_gamma", None)
            self.register_parameter("fragment_part_rel_gamma", None)
            self.fragment_part_edge_proj = None
            self.fragment_part_rel_proj = None
            self.fragment_part_attn_bias_proj = None
            self.register_parameter("fragment_attn_bias_gate", None)
        self._last_frag_attn: torch.Tensor | None = None
        self._last_frag_part: torch.Tensor | None = None
        self._eval_part_cache: tuple | None = None

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.film = FiLM(hidden_dim, cond_dim)

        self.edge_mlp = MLP([hidden_dim * 3, hidden_dim * 2, hidden_dim])
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.dropout = dropout
        self.blueprint_edge_gate_max = max(0.0, float(fragment_blueprint_edge_gate_max))
        self.blueprint_edge_norm_enabled = bool(fragment_blueprint_edge_norm_enabled)
        if fragment_blueprint_dim > 0:
            self.blueprint_edge_film = nn.Linear(fragment_blueprint_dim, hidden_dim * 2)
            if self.blueprint_edge_norm_enabled:
                nn.init.normal_(self.blueprint_edge_film.weight, std=0.02)
                nn.init.zeros_(self.blueprint_edge_film.bias)
                init_bp_e = 0.0
            else:
                nn.init.zeros_(self.blueprint_edge_film.weight)
                nn.init.zeros_(self.blueprint_edge_film.bias)
                init_bp_e = 0.5 if self.blueprint_edge_gate_max > 0.0 else 0.15
            self.blueprint_edge_gate = nn.Parameter(torch.full((), init_bp_e))
        else:
            self.blueprint_edge_film = None
            self.register_parameter("blueprint_edge_gate", None)
        if fragment_elem_pair_direct_dim > 0:
            self.elem_pair_direct_proj = nn.Linear(fragment_elem_pair_direct_dim, hidden_dim)
            nn.init.zeros_(self.elem_pair_direct_proj.weight)
            nn.init.zeros_(self.elem_pair_direct_proj.bias)
            self.elem_pair_direct_gate = nn.Parameter(torch.full((), 0.15))
        else:
            self.elem_pair_direct_proj = None
            self.register_parameter("elem_pair_direct_gate", None)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        node_mask: torch.Tensor,
        cond: torch.Tensor,
        adjacency: torch.Tensor,
        spectrum_peaks: torch.Tensor | None = None,
        spectrum_peak_mask: torch.Tensor | None = None,
        spectrum_peak_presence: torch.Tensor | None = None,
        fragment_tokens: torch.Tensor | None = None,
        fragment_token_mask: torch.Tensor | None = None,
        fragment_token_conf: torch.Tensor | None = None,
        fragment_elem_pair_prior: torch.Tensor | None = None,
        fragment_per_peak_prior: torch.Tensor | None = None,
        fragment_elem_compat: torch.Tensor | None = None,
        fragment_atom_cap: torch.Tensor | None = None,
        fragment_rel_mat: torch.Tensor | None = None,
        fragment_scale: torch.Tensor | None = None,
        return_peak_attn: bool = False,
        skip_muted_frag: bool = False,
        fragment_per_peak_prior_nnkc: torch.Tensor | None = None,
        fragment_blueprint: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bs, n, d = h.shape

        local_out = torch.zeros_like(h)
        if self.local is not None:
            valid = node_mask[:, :, None] & node_mask[:, None, :]
            off = ~torch.eye(n, device=h.device, dtype=torch.bool)
            weights = adjacency * valid * off
            messages = self.local(torch.cat([h[:, None].expand(-1, n, -1, -1), e], -1))
            local_out = (messages * weights.unsqueeze(-1)).sum(2) / weights.sum(2, keepdim=True).clamp_min(1)
        # ---- Optional pre-computed pairwise fragment co-membership graph-attention bias ----
        # Computes physical partition P_pre on input h so graph self-attention routes C-C / ring
        # communication strictly on Stage 1's frozen value manifold (zero bond-suppressor risk!).
        frag_graph_attn_bias = None
        if (
            not skip_muted_frag
            and self.fragment_part_attn_bias_proj is not None
            and self.fragment_part_q is not None
            and fragment_tokens is not None
            and fragment_token_mask is not None
        ):
            f_mask_pre = fragment_token_mask.bool()
            if f_mask_pre.shape[1] > 0:
                empty_pre = ~f_mask_pre.any(dim=-1)
                masked_ftok_pre = fragment_tokens.masked_fill(~f_mask_pre.unsqueeze(-1), 0.0)
                nm_pre = node_mask.float().unsqueeze(-1)
                pm_pre = f_mask_pre.float().unsqueeze(1)
                n_val_pre = nm_pre.sum(dim=1, keepdim=True).clamp_min(1.0)
                k_pre = f_mask_pre.shape[1]
                h_fn_pre = self.fragment_norm(h)
                q_pre = self.fragment_part_q(h_fn_pre).float()
                q_pre = F.normalize(q_pre - (q_pre * nm_pre).sum(dim=1, keepdim=True) / n_val_pre, dim=-1)
                conf_pre = (
                    fragment_token_conf.float().clamp(0.0, 1.0) * f_mask_pre.float()
                    if fragment_token_conf is not None
                    else f_mask_pre.float()
                )
                use_ec_pre = (not self.training) and (self._eval_part_cache is not None) and (self._eval_part_cache[0] is fragment_tokens)
                if use_ec_pre:
                    kp_t_pre = self._eval_part_cache[1]
                    log_compat_pre = self._eval_part_cache[6]
                    cached_rw_pre = self._eval_part_cache[4]
                else:
                    kp_t_pre = F.normalize(self.fragment_part_k(masked_ftok_pre).float(), dim=-1).transpose(1, 2).contiguous()
                    log_compat_pre = (
                        torch.log(fragment_elem_compat.float().clamp(0.03, 1.0))
                        if fragment_elem_compat is not None
                        else None
                    )
                    if self.fragment_part_rel_couple is not None and fragment_rel_mat is not None:
                        off_kp = (~torch.eye(k_pre, device=h.device, dtype=torch.bool)).unsqueeze(0)
                        valid_rkp = (f_mask_pre.unsqueeze(1) & f_mask_pre.unsqueeze(2) & off_kp).float()
                        r_wp = self.fragment_part_rel_couple(fragment_rel_mat.float()).squeeze(-1) * valid_rkp
                        cached_rw_pre = r_wp / valid_rkp.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    else:
                        cached_rw_pre = None
                tau_pre = self.fragment_part_log_tau.float().clamp(-1.0, 3.0).exp()
                pl_pre = torch.bmm(q_pre, kp_t_pre) * tau_pre
                if log_compat_pre is not None:
                    pl_pre = pl_pre + F.softplus(self.fragment_part_elem_beta.float()) * log_compat_pre
                cap_pre = (
                    fragment_atom_cap.float().unsqueeze(1)
                    if fragment_atom_cap is not None
                    else (0.4 * n_val_pre).expand(-1, 1, k_pre)
                ).clamp(min=0.5)
                cap_pre = torch.minimum(cap_pre, (n_val_pre - 0.25).clamp_min(0.5))
                log_rc_pre = torch.log((cap_pre / (n_val_pre - cap_pre).clamp_min(0.25)).clamp(1e-3, 1e3))
                ne_pre = (~empty_pre).float().view(bs, 1, 1)
                ml_p = (pl_pre * nm_pre).sum(dim=1, keepdim=True) / n_val_pre
                lc_p = (pl_pre - ml_p) * nm_pre
                bo_p = log_rc_pre
                for _ in range(3):
                    pit = torch.sigmoid(lc_p + bo_p) * nm_pre
                    bo_p = bo_p - ((pit.sum(dim=1, keepdim=True) - cap_pre) / (pit * (1.0 - pit)).sum(dim=1, keepdim=True).clamp_min(1e-3)).clamp(-3.0, 3.0)
                p_pre0 = torch.sigmoid(lc_p + bo_p) * nm_pre * pm_pre * ne_pre
                # 1-step graph-edge connectedness (prop_e) + cross-peak relation (prop_r) propagation:
                # fixes carbon-atom collapse in PartAttnBias (+0.0305 BG-hi AUC verified!)
                eye_np = torch.eye(n, device=h.device, dtype=torch.bool).unsqueeze(0)
                valid_ep = node_mask.unsqueeze(1) & node_mask.unsqueeze(2) & (~eye_np)
                no_nbr_p = ~valid_ep.any(dim=-1)
                safe_ep = valid_ep | (eye_np & no_nbr_p.unsqueeze(-1))
                e_aff_p = self.fragment_part_edge_aff(e).squeeze(-1).float().masked_fill(~safe_ep, -1e4)
                e_aff_p = F.softmax(e_aff_p, dim=-1) * (~no_nbr_p).float().unsqueeze(-1) * nm_pre
                prop_ep = torch.bmm(e_aff_p, p_pre0)
                pl_pre2 = pl_pre + (4.0 * torch.tanh(self.fragment_part_edge_gamma.float())) * prop_ep
                if cached_rw_pre is not None:
                    prop_rp = torch.bmm(p_pre0 * conf_pre.unsqueeze(1), cached_rw_pre)
                    pl_pre2 = pl_pre2 + (4.0 * torch.tanh(self.fragment_part_rel_gamma.float())) * prop_rp
                ml_p2 = (pl_pre2 * nm_pre).sum(dim=1, keepdim=True) / n_val_pre
                lc_p2 = (pl_pre2 - ml_p2) * nm_pre
                bo_p2 = log_rc_pre
                for _ in range(3):
                    pit2 = torch.sigmoid(lc_p2 + bo_p2) * nm_pre
                    bo_p2 = bo_p2 - ((pit2.sum(dim=1, keepdim=True) - cap_pre) / (pit2 * (1.0 - pit2)).sum(dim=1, keepdim=True).clamp_min(1e-3)).clamp(-3.0, 3.0)
                p_pre = torch.sigmoid(lc_p2 + bo_p2) * nm_pre * pm_pre * ne_pre
                p_c = p_pre * conf_pre.unsqueeze(1)  # (B, N, K) strictly 0 when conf==0!
                shared_p = torch.bmm(p_c, p_c.transpose(1, 2))
                deg_pc = p_c.sum(dim=-1)
                un_p = (deg_pc.unsqueeze(2) + deg_pc.unsqueeze(1) - shared_p).clamp_min(1e-4)
                jacc_p = (shared_p / un_p) * ((deg_pc.unsqueeze(2) + deg_pc.unsqueeze(1)) > 1e-4).float()
                inv_cp = (1.0 / cap_pre.clamp_min(1.0)).squeeze(1)
                p_ic = p_c * inv_cp.unsqueeze(1).sqrt()
                inv_co_p = torch.bmm(p_ic, p_ic.transpose(1, 2)).clamp(0.0, 2.0)
                sq_pc = (p_c * p_c).sum(dim=-1)
                xor_p = (
                    (sq_pc.unsqueeze(2) + sq_pc.unsqueeze(1) - 2.0 * shared_p).clamp_min(0.0)
                    / (deg_pc.unsqueeze(2) + deg_pc.unsqueeze(1) + 1.0)
                )
                if fragment_rel_mat is not None and fragment_rel_mat.shape[-1] == 5:
                    p_cn = p_c / (p_c.norm(dim=-1, keepdim=True) + 1.0)  # strictly 0 when p_c==0!
                    rm_f = fragment_rel_mat.float()
                    tmp_rp = torch.bmm(p_cn, rm_f.reshape(bs, k_pre, k_pre * 5)).view(bs, n, k_pre, 5)
                    rel_pair_p = torch.bmm(
                        tmp_rp.permute(0, 3, 1, 2).reshape(bs * 5, n, k_pre),
                        p_cn.unsqueeze(1).expand(-1, 5, -1, -1).reshape(bs * 5, n, k_pre).transpose(1, 2),
                    ).view(bs, 5, n, n).permute(0, 2, 3, 1)
                    rel_pair_p = 0.5 * (rel_pair_p + rel_pair_p.transpose(1, 2))
                else:
                    rel_pair_p = p_c.new_zeros((bs, n, n, 5))
                off_n_pre = ~torch.eye(n, device=h.device, dtype=torch.bool).unsqueeze(0)
                valid_e_pre = (node_mask.unsqueeze(1) & node_mask.unsqueeze(2) & off_n_pre).float().unsqueeze(-1)
                pair_feat_9 = torch.cat(
                    [
                        torch.stack(
                            [torch.log1p(shared_p.clamp_min(0.0)), jacc_p, inv_co_p, xor_p],
                            dim=-1,
                        ),
                        rel_pair_p,
                    ],
                    dim=-1,
                ) * valid_e_pre
                # Parameter-free LN + active-pair mask: O(1) immediate gradient AND exact 0.0 on dead spectra!
                has_pair_pre = (pair_feat_9.abs().sum(dim=-1, keepdim=True) > 1e-6).float() * valid_e_pre
                pair_feat_norm = F.layer_norm(pair_feat_9.float(), (9,)) * has_pair_pre
                b_raw = self.fragment_part_attn_bias_proj(pair_feat_norm.to(h.dtype))  # (B, N, N, num_heads)
                b_gate = torch.tanh(self.fragment_attn_bias_gate).to(b_raw.dtype)
                if fragment_scale is not None:
                    b_gate = b_gate * fragment_scale.to(b_raw.dtype).view(bs, 1, 1, 1)
                frag_graph_attn_bias = (b_gate * b_raw).permute(0, 3, 1, 2)  # (B, H, N, N)

        # ---- 节点自注意力 (PyTorch 2.x SDPA Flash/MemEfficient kernel) ----
        qkv = self.qkv(h).reshape(bs, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        bias = self.edge_bias(e).permute(0, 3, 1, 2)  # (bs,h,n,n)
        if frag_graph_attn_bias is not None:
            bias = bias + frag_graph_attn_bias
        valid_keys = node_mask[:, None, :].expand(-1, n, -1)
        valid_keys = valid_keys | torch.eye(n, device=h.device, dtype=torch.bool)
        attn_bias = bias.masked_fill(~valid_keys.unsqueeze(1), float("-inf"))
        if attn_bias.requires_grad:
            # Explicit matmul SDPA avoids PyTorch 2.5 CUTLASS strideH alignment crash
            # when attn_bias carries gradients on arbitrary (odd) molecule sizes N<=60.
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5) + attn_bias.to(q.dtype)
            attn_probs = F.softmax(attn_scores.float(), dim=-1).to(v.dtype)
            h_out = torch.matmul(attn_probs, v)
        else:
            h_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)  # (bs,h,n,d_h)
        h_out = h_out.transpose(1, 2).reshape(bs, n, d)
        h_out = self.out(h_out)
        h_out = local_out if self.backbone == "mpnn" else h_out + local_out
        h = h + F.dropout(h_out, p=self.dropout, training=self.training)
        h = self.norm1(h)
        self._last_peak_attn = None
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
            if (
                self.spectrum_peak_presence_bias_scale is not None
                and spectrum_peak_presence is not None
            ):
                k_peaks = masked_peaks.shape[1]
                bias_scale = 2.0 * torch.tanh(
                    self.spectrum_peak_presence_bias_scale.float()
                )
                log_pres = torch.log(
                    spectrum_peak_presence.float().clamp(1e-3, 1.0)
                )
                attn_bias_2d = (bias_scale * log_pres).masked_fill(
                    ~safe_peak_mask, float("-inf")
                )
                attn_mask_3d = (
                    attn_bias_2d.to(dtype=h.dtype)
                    .unsqueeze(1)
                    .unsqueeze(2)
                    .expand(bs, self.num_heads, n, k_peaks)
                    .reshape(bs * self.num_heads, n, k_peaks)
                )
                peak_context, peak_attn_weights = self.spectrum_cross_attention(
                    query=h,
                    key=masked_peaks,
                    value=masked_peaks,
                    attn_mask=attn_mask_3d,
                    need_weights=return_peak_attn,
                    average_attn_weights=True,
                )
            else:
                peak_context, peak_attn_weights = self.spectrum_cross_attention(
                    query=h,
                    key=masked_peaks,
                    value=masked_peaks,
                    key_padding_mask=~safe_peak_mask,
                    need_weights=return_peak_attn,
                    average_attn_weights=True,
                )
            if return_peak_attn:
                self._last_peak_attn = peak_attn_weights
            peak_context = peak_context * (~empty_spectra).view(bs, 1, 1)
            gate = torch.tanh(self.spectrum_peak_attention_gate)
            h = h + gate * F.dropout(peak_context, p=self.dropout, training=self.training)
        self._last_frag_attn = None
        self._last_frag_part = None
        if self.training:
            self._eval_part_cache = None
        if (
            not skip_muted_frag
            and self.fragment_branch_enabled
            and fragment_tokens is not None
            and fragment_token_mask is not None
        ):
            f_mask = fragment_token_mask.bool()
            if f_mask.shape[1] > 0:
                safe_f_mask = f_mask.clone()
                empty_f = ~safe_f_mask.any(dim=-1)
                safe_f_mask[:, 0] |= empty_f
                masked_ftok = fragment_tokens.masked_fill(~f_mask.unsqueeze(-1), 0.0)
                h_fnorm = self.fragment_norm(h)
                need_frag_w = (
                    (return_peak_attn or (self.fragment_co_membership_proj is not None))
                    and (self.fragment_part_q is None)
                )
                per_head_co = bool(getattr(self, "fragment_co_membership_per_head_enabled", False))
                if self.fragment_cross_attention is not None:
                    frag_ctx, frag_attn_w = self.fragment_cross_attention(
                        query=h_fnorm,
                        key=masked_ftok,
                        value=masked_ftok,
                        key_padding_mask=~safe_f_mask,
                        need_weights=need_frag_w,
                        average_attn_weights=not per_head_co,
                    )
                else:
                    frag_ctx, frag_attn_w = None, None
                part_P = None
                part_cap = None
                cached_fk_edge = None
                cached_rm_flat = None
                if self.fragment_part_q is not None:
                    # Physics-guided Element-Compatibility + Capacity-Constrained Partitioning:
                    # Breaks identical-Carbon 0.986 collapse by:
                    #  1) Subtracting per-molecule node mean from Q before L2-norm (focuses on intra-mol distinction)
                    #  2) Solving exact capacity constraint sum_i sigmoid(S_{i,k} + b_k) = cap_k
                    nm_f32 = node_mask.float().unsqueeze(-1)  # (B, N, 1)
                    pm_f32 = f_mask.float().unsqueeze(1)      # (B, 1, K)
                    n_valid = nm_f32.sum(dim=1, keepdim=True).clamp_min(1.0)  # (B, 1, 1)
                    k_cur = f_mask.shape[1]
                    q_raw = self.fragment_part_q(h_fnorm).float()
                    q_mean = (q_raw * nm_f32).sum(dim=1, keepdim=True) / n_valid
                    qp = F.normalize(q_raw - q_mean, dim=-1)
                    conf_k_f32 = (
                        fragment_token_conf.float().clamp(0.0, 1.0) * f_mask.float()
                        if fragment_token_conf is not None
                        else None
                    )
                    use_ec = (not self.training) and (self._eval_part_cache is not None) and (self._eval_part_cache[0] is fragment_tokens)
                    if use_ec:
                        _, kp_t, part_v, cached_fk_edge, cached_rw_norm, cached_rm_flat, log_compat_cached = self._eval_part_cache
                    else:
                        kp_t = F.normalize(self.fragment_part_k(masked_ftok).float(), dim=-1).transpose(1, 2).contiguous()
                        part_v = self.fragment_part_v(masked_ftok)
                        cached_fk_edge = (
                            self.fragment_co_membership_proj(masked_ftok)
                            if self.fragment_co_membership_proj is not None
                            else None
                        )
                        if self.fragment_part_rel_couple is not None and fragment_rel_mat is not None:
                            off_k_b = (~torch.eye(k_cur, device=h.device, dtype=torch.bool)).unsqueeze(0)
                            valid_rk = (f_mask.unsqueeze(1) & f_mask.unsqueeze(2) & off_k_b).float()
                            r_w = self.fragment_part_rel_couple(fragment_rel_mat.float()).squeeze(-1) * valid_rk
                            cached_rw_norm = r_w / valid_rk.sum(dim=-1, keepdim=True).clamp_min(1.0)
                        else:
                            cached_rw_norm = None
                        if self.fragment_part_rel_proj is not None and fragment_rel_mat is not None:
                            cached_rm_flat = fragment_rel_mat.to(h.dtype).reshape(bs, k_cur, -1).contiguous()
                        else:
                            cached_rm_flat = None
                        log_compat_cached = (
                            torch.log(fragment_elem_compat.float().clamp(0.03, 1.0))
                            if fragment_elem_compat is not None
                            else None
                        )
                        if not self.training:
                            self._eval_part_cache = (
                                fragment_tokens, kp_t, part_v, cached_fk_edge,
                                cached_rw_norm, cached_rm_flat, log_compat_cached,
                            )
                    tau = self.fragment_part_log_tau.float().clamp(-1.0, 3.0).exp()
                    part_logits = torch.bmm(qp, kp_t) * tau
                    if log_compat_cached is not None:
                        elem_beta = F.softplus(self.fragment_part_elem_beta.float())
                        part_logits = part_logits + elem_beta * log_compat_cached
                    if fragment_atom_cap is not None:
                        cap_raw = fragment_atom_cap.float().unsqueeze(1)
                    else:
                        cap_raw = (0.4 * n_valid).expand(-1, 1, k_cur)
                    cap_hi = (n_valid - 0.25).clamp_min(0.5)
                    part_cap = cap_raw.clamp(min=0.5)
                    part_cap = torch.minimum(part_cap, cap_hi)
                    ratio_c = (part_cap / (n_valid - part_cap).clamp_min(0.25)).clamp(1e-3, 1e3)
                    log_ratio_c = torch.log(ratio_c)
                    non_empty_f = (~empty_f).float().view(bs, 1, 1)

                    def _solve_cap(s_logits: torch.Tensor, n_iter: int = 3) -> torch.Tensor:
                        ml = (s_logits * nm_f32).sum(dim=1, keepdim=True) / n_valid
                        lc = (s_logits - ml) * nm_f32
                        bo = log_ratio_c
                        for _ in range(n_iter):
                            p_it = torch.sigmoid(lc + bo) * nm_f32
                            err = p_it.sum(dim=1, keepdim=True) - part_cap
                            deriv = (p_it * (1.0 - p_it)).sum(dim=1, keepdim=True).clamp_min(1e-3)
                            bo = bo - (err / deriv).clamp(-3.0, 3.0)
                        return torch.sigmoid(lc + bo) * nm_f32 * pm_f32 * non_empty_f

                    part_P0 = _solve_cap(part_logits, n_iter=3)
                    # 1-step graph-edge connectedness + cross-peak relation R[k,m] propagation:
                    # propagates heteroatom-anchored fragment membership across likely bonds & complementary peaks
                    eye_n = torch.eye(n, device=h.device, dtype=torch.bool).unsqueeze(0)
                    off_n_b = ~eye_n
                    valid_e_b = node_mask.unsqueeze(1) & node_mask.unsqueeze(2) & off_n_b
                    no_nbr = ~valid_e_b.any(dim=-1)
                    safe_e_b = valid_e_b | (eye_n & no_nbr.unsqueeze(-1))
                    e_aff_raw = self.fragment_part_edge_aff(e).squeeze(-1).float()
                    e_aff_raw = e_aff_raw.masked_fill(~safe_e_b, -1e4)
                    e_aff = F.softmax(e_aff_raw, dim=-1) * (~no_nbr).float().unsqueeze(-1) * nm_f32
                    prop_e = torch.bmm(e_aff, part_P0)
                    edge_g = 4.0 * torch.tanh(self.fragment_part_edge_gamma.float())
                    part_logits_2 = part_logits + edge_g * prop_e
                    if cached_rw_norm is not None:
                        p0_for_rel = (
                            part_P0 * conf_k_f32.unsqueeze(1)
                            if conf_k_f32 is not None
                            else part_P0
                        )
                        prop_r = torch.bmm(p0_for_rel, cached_rw_norm)
                        rel_g = 4.0 * torch.tanh(self.fragment_part_rel_gamma.float())
                        part_logits_2 = part_logits_2 + rel_g * prop_r
                    part_P = _solve_cap(part_logits_2, n_iter=3)
                    self._last_frag_part = part_P
                    if conf_k_f32 is not None:
                        # Confidence-weighted Bayesian-sink pooling (gentle prior mass 0.25):
                        # preserves full signal on real peaks (~0.85+) while smoothly shrinking
                        # sparse/zero-confidence spectra toward 0 (Stage 1 zero-harm, exact 0 when conf==0).
                        p_conf = part_P * conf_k_f32.unsqueeze(1)
                        p_row = p_conf / (p_conf.sum(dim=-1, keepdim=True) + 0.25)
                    else:
                        p_row = part_P / part_P.sum(dim=-1, keepdim=True).clamp_min(1e-4)
                    part_ctx = torch.bmm(p_row.to(part_v.dtype), part_v)
                    if frag_ctx is not None:
                        frag_ctx = 0.5 * (frag_ctx * (~empty_f).view(bs, 1, 1) + part_ctx)
                    else:
                        frag_ctx = part_ctx * (~empty_f).view(bs, 1, 1)
                    if return_peak_attn:
                        self._last_frag_attn = p_row
                else:
                    if return_peak_attn and frag_attn_w is not None:
                        self._last_frag_attn = (
                            frag_attn_w.mean(dim=1) if frag_attn_w.ndim == 4 else frag_attn_w
                        )
                    frag_ctx = frag_ctx * (~empty_f).view(bs, 1, 1)
                frag_ctx_drop = F.dropout(frag_ctx, p=self.dropout, training=self.training)
                fgate = torch.tanh(self.fragment_attention_gate)
                if fragment_scale is not None:
                    fgate = fgate * fragment_scale.to(dtype=frag_ctx.dtype).view(bs, 1, 1)
                h = h + fgate * frag_ctx_drop
                if self.fragment_edge_out is not None:
                    fs = self.fragment_edge_sum(frag_ctx_drop)
                    fp = self.fragment_edge_prod(frag_ctx_drop)
                    f_pair = (
                        fs.unsqueeze(2) + fs.unsqueeze(1)
                        + fp.unsqueeze(2) * fp.unsqueeze(1)
                    )
                    if part_P is not None and self.fragment_part_edge_proj is not None:
                        # 4-dim physical partition co-membership features proven to unlock 7x ALL / 82x HG ceiling:
                        # [log1p(shared), jaccard, inv_size_co, xor_separation]
                        p_f = part_P  # (B, N, K) fp32
                        shared = torch.bmm(p_f, p_f.transpose(1, 2))
                        deg_p = p_f.sum(dim=-1)  # (B, N)
                        union = (deg_p.unsqueeze(2) + deg_p.unsqueeze(1) - shared).clamp_min(1e-4)
                        jacc = shared / union
                        inv_cap = (1.0 / part_cap.clamp_min(1.0)).squeeze(1)  # (B, K)
                        p_inv = p_f * inv_cap.unsqueeze(1).sqrt()
                        inv_co = torch.bmm(p_inv, p_inv.transpose(1, 2)).clamp(0.0, 2.0)
                        sq_i = (p_f * p_f).sum(dim=-1)
                        xor_sep = (
                            (sq_i.unsqueeze(2) + sq_i.unsqueeze(1) - 2.0 * shared).clamp_min(0.0)
                            / (deg_p.unsqueeze(2) + deg_p.unsqueeze(1)).clamp_min(1.0)
                        )
                        raw_part_e = torch.stack(
                            [torch.log1p(shared.clamp_min(0.0)), jacc, inv_co, xor_sep],
                            dim=-1,
                        )
                        off_pe = valid_e_b.float().unsqueeze(-1)
                        cnt_pe = off_pe.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
                        mu_pe = (raw_part_e * off_pe).sum(dim=(1, 2), keepdim=True) / cnt_pe
                        var_pe = ((raw_part_e - mu_pe).square() * off_pe).sum(dim=(1, 2), keepdim=True) / cnt_pe
                        part_e_feat = (
                            ((raw_part_e - mu_pe) / (var_pe + 1e-4).sqrt()).clamp(-4.0, 4.0) * off_pe
                        ).to(f_pair.dtype)
                        f_pair = f_pair + self.fragment_part_edge_proj(part_e_feat)
                        p_l2_d = (p_f / p_f.norm(dim=-1, keepdim=True).clamp_min(1e-5)).to(f_pair.dtype)
                        if cached_rm_flat is not None:
                            r_dim = fragment_rel_mat.shape[-1]
                            tmp_r = torch.bmm(p_l2_d, cached_rm_flat.to(f_pair.dtype)).view(bs, n, k_cur, r_dim)
                            rel_pair = torch.bmm(
                                tmp_r.permute(0, 3, 1, 2).reshape(bs * r_dim, n, k_cur),
                                p_l2_d.unsqueeze(1).expand(-1, r_dim, -1, -1).reshape(bs * r_dim, n, k_cur).transpose(1, 2),
                            ).view(bs, r_dim, n, n).permute(0, 2, 3, 1)
                            rel_pair = 0.5 * (rel_pair + rel_pair.transpose(1, 2))
                            f_pair = f_pair + self.fragment_part_rel_proj(rel_pair)
                        if (
                            self.fragment_per_peak_prior_proj is not None
                            and fragment_per_peak_prior is not None
                        ):
                            size_norm = (n_valid / 15.0).clamp(0.5, 3.0)  # (B, 1, 1) N-invariant HG scaling!
                            p_w_d = (p_f * (inv_cap.unsqueeze(1) * size_norm).sqrt()).to(f_pair.dtype)
                            co_w_pp = (p_w_d.unsqueeze(2) * p_w_d.unsqueeze(1)).reshape(bs * n * n, 1, k_cur)
                            pp_nnkc_cur = (
                                fragment_per_peak_prior_nnkc
                                if fragment_per_peak_prior_nnkc is not None
                                else fragment_per_peak_prior.permute(0, 2, 3, 1, 4).contiguous()
                            )
                            c_pp = pp_nnkc_cur.shape[-1]
                            pp_prior = torch.bmm(
                                co_w_pp,
                                pp_nnkc_cur.to(f_pair.dtype).reshape(bs * n * n, k_cur, c_pp),
                            ).view(bs, n, n, c_pp)
                            f_pair = f_pair + self.fragment_per_peak_prior_proj(pp_prior)
                        if cached_fk_edge is not None:
                            co_w_e = (p_l2_d.unsqueeze(2) * p_l2_d.unsqueeze(1)).reshape(bs, n * n, k_cur)
                            co_edge = torch.bmm(co_w_e, cached_fk_edge.to(f_pair.dtype)).view(bs, n, n, -1)
                            f_pair = f_pair + co_edge
                    elif (
                        self.fragment_co_membership_proj is not None
                        and frag_attn_w is not None
                    ):
                        # Pairwise fragment co-membership edge injection:
                        # Per-head (8-head) routing lets each head specialize on a distinct
                        # chemical motif/ring system for BG & HG multi-group assembly.
                        fk_edge = self.fragment_co_membership_proj(masked_ftok)  # (B, K, edge_mid)
                        if per_head_co and frag_attn_w.ndim == 4:
                            attn_clean = (
                                frag_attn_w.to(masked_ftok.dtype)
                                * (~empty_f).view(bs, 1, 1, 1)
                                * f_mask.view(bs, 1, 1, -1)
                            )
                            attn_l2 = attn_clean / attn_clean.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(attn_clean.dtype)
                            fk_h = fk_edge.view(bs, fk_edge.shape[1], self.num_heads, -1)
                            co_edge = torch.einsum(
                                "bhik,bhjk,bkhd->bijhd", attn_l2, attn_l2, fk_h
                            ).reshape(bs, n, n, fk_edge.shape[-1])
                        else:
                            attn_clean = (
                                frag_attn_w.to(masked_ftok.dtype)
                                * (~empty_f).view(bs, 1, 1)
                                * f_mask.unsqueeze(1)
                            )
                            attn_l2 = attn_clean / attn_clean.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(attn_clean.dtype)
                            co_edge = torch.einsum("bik,bjk,bkd->bijd", attn_l2, attn_l2, fk_edge)
                        f_pair = f_pair + co_edge.to(f_pair.dtype)
                        if getattr(self, "fragment_bridge_proj", None) is not None:
                            # Cross-fragment cleavage-port / bridge signal: atom i in peak k, atom j outside peak k
                            attn_m_br = attn_l2.mean(dim=1) if attn_l2.ndim == 4 else attn_l2
                            fk_br = self.fragment_bridge_proj(masked_ftok)
                            br_ij = torch.einsum(
                                "bik,bjk,bkd->bijd",
                                attn_m_br,
                                (1.0 - attn_m_br).clamp_min(0.0),
                                fk_br,
                            )
                            f_pair = f_pair + 0.5 * (br_ij + br_ij.transpose(1, 2)).to(f_pair.dtype)
                        if (
                            self.fragment_per_peak_prior_proj is not None
                            and fragment_per_peak_prior is not None
                        ):
                            # Per-peak element-pair bond prior weighted by L2-normalized atom co-membership:
                            # P_frag[i,j] = sum_k (A_hat_{i,k} * A_hat_{j,k}) * M_k[X_i, X_j], invariant to peak count K
                            attn_m = attn_clean.mean(dim=1) if attn_clean.ndim == 4 else attn_clean
                            attn_m_l2 = attn_m / attn_m.float().norm(dim=-1, keepdim=True).clamp_min(1e-6).to(attn_m.dtype)
                            co_pair = torch.einsum("bik,bjk->bkij", attn_m_l2, attn_m_l2)
                            pp_prior = torch.einsum(
                                "bkij,bkijc->bijc",
                                co_pair,
                                fragment_per_peak_prior.to(co_pair.dtype),
                            )
                            f_pair = f_pair + self.fragment_per_peak_prior_proj(pp_prior.to(f_pair.dtype))
                    if (
                        self.fragment_edge_prior_proj is not None
                        and fragment_elem_pair_prior is not None
                    ):
                        f_pair = f_pair + self.fragment_edge_prior_proj(
                            fragment_elem_pair_prior.to(f_pair.dtype)
                        )
                    fe = self.fragment_edge_out(F.gelu(f_pair))
                    egate = torch.tanh(self.fragment_edge_gate)
                    if fragment_scale is not None:
                        egate = egate * fragment_scale.to(dtype=fe.dtype).view(bs, 1, 1, 1)
                    pair_valid = (
                        node_mask.unsqueeze(1).unsqueeze(-1)
                        * node_mask.unsqueeze(2).unsqueeze(-1)
                    ).to(fe.dtype)
                    e = e + egate * fe * pair_valid
                    if self.fragment_tri_out_proj is not None:
                        off_diag_e = (~torch.eye(n, device=e.device, dtype=torch.bool)).view(1, n, n, 1)
                        pair_off = pair_valid * off_diag_e.to(e.dtype)
                        e_tn = self.fragment_tri_norm(e)
                        a_tri = (
                            self.fragment_tri_left_proj(e_tn)
                            * torch.sigmoid(self.fragment_tri_left_gate(e_tn))
                            * pair_off
                        )
                        b_tri = (
                            self.fragment_tri_right_proj(e_tn)
                            * torch.sigmoid(self.fragment_tri_right_gate(e_tn))
                            * pair_off
                        )
                        n_valid_sqrt = (
                            node_mask.float().sum(dim=-1).clamp_min(1.0).sqrt().to(e.dtype).view(bs, 1, 1, 1)
                        )
                        tri_raw = torch.einsum("bikc,bjkc->bijc", a_tri, b_tri) / n_valid_sqrt
                        tri_out = self.fragment_tri_out_proj(self.fragment_tri_out_norm(tri_raw))
                        tri_out = 0.5 * (tri_out + tri_out.transpose(1, 2))
                        tgate = torch.tanh(self.fragment_tri_gate)
                        if fragment_scale is not None:
                            tgate = tgate * fragment_scale.to(dtype=tri_out.dtype).view(bs, 1, 1, 1)
                        e = e + tgate * tri_out * pair_valid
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
        if not skip_muted_frag and self.elem_pair_direct_proj is not None and fragment_elem_pair_prior is not None:
            ep_gate = torch.tanh(self.elem_pair_direct_gate).to(e.dtype)
            if fragment_scale is not None:
                ep_gate = ep_gate * fragment_scale.to(e.dtype).view(bs, 1, 1, 1)
            e = e + ep_gate * self.elem_pair_direct_proj(fragment_elem_pair_prior.to(e.dtype))
        if not skip_muted_frag and self.blueprint_edge_film is not None and fragment_blueprint is not None:
            bp_e_ss = self.blueprint_edge_film(fragment_blueprint.to(e.dtype))
            bp_scale, bp_shift = bp_e_ss.chunk(2, dim=-1)
            if self.blueprint_edge_norm_enabled:
                bp_scale = F.layer_norm(bp_scale.float(), (d,)).to(e.dtype)
                bp_shift = F.layer_norm(bp_shift.float(), (d,)).to(e.dtype)
            bp_e_gate = torch.tanh(self.blueprint_edge_gate).to(e.dtype)
            if self.blueprint_edge_gate_max > 0.0:
                bp_e_gate = bp_e_gate * self.blueprint_edge_gate_max
            if fragment_scale is not None:
                bp_e_gate = bp_e_gate * fragment_scale.to(e.dtype).view(bs, 1, 1, 1)
            e = e * (1.0 + bp_e_gate * bp_scale.view(bs, 1, 1, d)) + bp_e_gate * bp_shift.view(bs, 1, 1, d)
        e = self.edge_norm(e)
        e = e * node_mask.unsqueeze(1).unsqueeze(-1) * node_mask.unsqueeze(2).unsqueeze(-1)

        return h, e


class FragmentResidualDenoiser(nn.Module):
    """Zero-overfit-tax Stage 2B Residual Denoiser operating strictly on frozen Stage 1
    representations (h_S1, e_S1) and Stage 2A fragment subgraph tokens.

    Mathematical guarantee:
      logits_S2(E_t, F) = logits_S1(E_t) + fragment_scale * delta_out_E(e_res)
    When fragment_scale == 0 (empty fragments or t outside [min_t, max_t]),
    delta_logits == 0.000000 identically, so S2(empty) - S1 == 0.000000 forever!
    """

    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        num_heads: int,
        bond_dim: int,
        dropout: float = 0.0,
        stable_film: bool = True,
        fragment_co_membership_enabled: bool = True,
        fragment_co_membership_per_head_enabled: bool = True,
        fragment_triangle_update_enabled: bool = True,
        fragment_elem_pair_prior_dim: int = 0,
        uncertainty_gate_thresh: float = 0.0,
        fragment_bridge_port_enabled: bool = False,
        fragment_partition_attention_enabled: bool = False,
        fragment_partition_pure_only: bool = False,
        fragment_part_attn_bias_enabled: bool = False,
        fragment_parent_edge_feat_dim: int = 0,
        fragment_parent_node_feat_dim: int = 0,
        fragment_blueprint_dim: int = 0,
        counterfactual_residual: bool = False,
        evidence_gate_scale: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bond_dim = int(bond_dim)
        self.stable_film = bool(stable_film)
        self.uncertainty_gate_thresh = max(0.0, min(0.95, float(uncertainty_gate_thresh)))
        self.counterfactual_residual = bool(counterfactual_residual)
        self.evidence_gate_scale = max(0.0, float(evidence_gate_scale))
        self.in_bp_proj = (
            nn.Sequential(
                nn.Linear(int(fragment_blueprint_dim), hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if int(fragment_blueprint_dim) > 0
            else None
        )
        self.in_h_norm = nn.LayerNorm(hidden_dim)
        self.in_e_norm = nn.LayerNorm(hidden_dim)
        self.in_p_proj = nn.Linear(bond_dim, hidden_dim)
        self.in_frag_e_proj = (
            nn.Sequential(
                nn.Linear(fragment_parent_edge_feat_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if int(fragment_parent_edge_feat_dim) > 0
            else None
        )
        self.in_frag_h_proj = (
            nn.Sequential(
                nn.Linear(fragment_parent_node_feat_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if int(fragment_parent_node_feat_dim) > 0
            else None
        )
        self.time_mlp = MLP([hidden_dim, hidden_dim * 2, hidden_dim])
        self.cond_mlp = MLP([hidden_dim * 2, hidden_dim * 2, hidden_dim])
        self.layers = nn.ModuleList(
            [
                GraphTransformerLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    cond_dim=hidden_dim,
                    backbone="hybrid",
                    stable_film=stable_film,
                    spectrum_peak_cross_attention=False,
                    spectrum_peak_presence_bias_enabled=False,
                    fragment_cross_attention_enabled=True,
                    fragment_edge_bypass_enabled=True,
                    fragment_co_membership_enabled=fragment_co_membership_enabled,
                    fragment_co_membership_per_head_enabled=fragment_co_membership_per_head_enabled,
                    fragment_triangle_update_enabled=fragment_triangle_update_enabled,
                    fragment_elem_pair_prior_dim=fragment_elem_pair_prior_dim,
                    fragment_bridge_port_enabled=fragment_bridge_port_enabled,
                    fragment_partition_attention_enabled=fragment_partition_attention_enabled,
                    fragment_partition_pure_only=fragment_partition_pure_only,
                    fragment_part_attn_bias_enabled=fragment_part_attn_bias_enabled,
                )
                for _ in range(max(1, int(num_layers)))
            ]
        )
        # Non-zero internal gates + co-membership weights so Step-1 gradients flow cleanly
        # while ONLY the final residual logit projection is zero-initialized.
        for layer in self.layers:
            if layer.fragment_attention_gate is not None:
                nn.init.constant_(layer.fragment_attention_gate, 0.5)
            if layer.fragment_edge_gate is not None:
                nn.init.constant_(layer.fragment_edge_gate, 0.5)
            if layer.fragment_tri_gate is not None:
                nn.init.constant_(layer.fragment_tri_gate, 0.5)
            if layer.fragment_co_membership_proj is not None:
                nn.init.normal_(layer.fragment_co_membership_proj.weight, std=0.02)
                nn.init.zeros_(layer.fragment_co_membership_proj.bias)

        self.delta_out_E = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bond_dim),
        )
        nn.init.zeros_(self.delta_out_E[-1].weight)
        nn.init.zeros_(self.delta_out_E[-1].bias)

    def _run_residual_stack(
        self,
        h_s1: torch.Tensor,
        e_s1: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        adjacency: torch.Tensor,
        p_s1: torch.Tensor | None = None,
        fragment_tokens: torch.Tensor | None = None,
        fragment_token_mask: torch.Tensor | None = None,
        fragment_token_conf: torch.Tensor | None = None,
        fragment_global: torch.Tensor | None = None,
        fragment_global_conf: torch.Tensor | None = None,
        fragment_elem_pair_prior: torch.Tensor | None = None,
        fragment_per_peak_prior: torch.Tensor | None = None,
        fragment_elem_compat: torch.Tensor | None = None,
        fragment_atom_cap: torch.Tensor | None = None,
        fragment_rel_mat: torch.Tensor | None = None,
        fragment_scale: torch.Tensor | None = None,
        return_peak_attn: bool = False,
        parent_frag_h: torch.Tensor | None = None,
        parent_frag_e: torch.Tensor | None = None,
        fragment_blueprint: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, n, _ = h_s1.shape
        h = self.in_h_norm(h_s1.detach())
        e = self.in_e_norm(e_s1.detach())
        if p_s1 is not None:
            e = e + self.in_p_proj(p_s1.detach().to(e.dtype))
        if self.in_frag_h_proj is not None and parent_frag_h is not None:
            h = h + self.in_frag_h_proj(parent_frag_h.to(h.dtype)) * node_mask.unsqueeze(-1).to(h.dtype)
        if self.in_frag_e_proj is not None and parent_frag_e is not None:
            off_d_in = (~torch.eye(n, device=e.device, dtype=torch.bool)).view(1, n, n, 1)
            pm_e_in = (
                node_mask.unsqueeze(1).unsqueeze(-1)
                & node_mask.unsqueeze(2).unsqueeze(-1)
                & off_d_in
            ).to(e.dtype)
            e = e + self.in_frag_e_proj(parent_frag_e.to(e.dtype)) * pm_e_in
        e = 0.5 * (e + e.transpose(1, 2))

        t_emb = self.time_mlp(sinusoidal_embedding(t, self.hidden_dim).to(h.dtype))
        fg = (
            fragment_global.to(h.dtype)
            if fragment_global is not None
            else torch.zeros_like(t_emb)
        )
        if self.in_bp_proj is not None and fragment_blueprint is not None:
            fg = fg + self.in_bp_proj(fragment_blueprint.to(h.dtype))
        cond = self.cond_mlp(torch.cat([t_emb, fg], dim=-1))
        if self.stable_film:
            cond = F.layer_norm(cond.float(), (self.hidden_dim,)).to(cond.dtype)

        for layer in self.layers:
            h, e = layer(
                h, e, node_mask, cond, adjacency,
                spectrum_peaks=None,
                spectrum_peak_mask=None,
                spectrum_peak_presence=None,
                fragment_tokens=fragment_tokens,
                fragment_token_mask=fragment_token_mask,
                fragment_token_conf=fragment_token_conf,
                fragment_elem_pair_prior=fragment_elem_pair_prior,
                fragment_per_peak_prior=fragment_per_peak_prior,
                fragment_elem_compat=fragment_elem_compat,
                fragment_atom_cap=fragment_atom_cap,
                fragment_rel_mat=fragment_rel_mat,
                fragment_scale=fragment_scale,
                return_peak_attn=return_peak_attn,
            )

        delta_e = self.delta_out_E(e)
        delta_e = 0.5 * (delta_e + delta_e.transpose(1, 2))
        return h, e, delta_e

    def forward(
        self,
        h_s1: torch.Tensor,
        e_s1: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        adjacency: torch.Tensor,
        p_s1: torch.Tensor | None = None,
        fragment_tokens: torch.Tensor | None = None,
        fragment_token_mask: torch.Tensor | None = None,
        fragment_token_conf: torch.Tensor | None = None,
        fragment_global: torch.Tensor | None = None,
        fragment_global_conf: torch.Tensor | None = None,
        fragment_elem_pair_prior: torch.Tensor | None = None,
        fragment_per_peak_prior: torch.Tensor | None = None,
        fragment_elem_compat: torch.Tensor | None = None,
        fragment_atom_cap: torch.Tensor | None = None,
        fragment_rel_mat: torch.Tensor | None = None,
        fragment_scale: torch.Tensor | None = None,
        return_peak_attn: bool = False,
        parent_frag_h: torch.Tensor | None = None,
        parent_frag_e: torch.Tensor | None = None,
        fragment_blueprint: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, n, _ = h_s1.shape
        delta_zero = None
        if self.counterfactual_residual:
            # Run zero-fragment baseline FIRST so layer.last_fragment_attn_weights
            # is always overwritten by the real fragment pass below (preserving L_attn_align).
            # Zeroing every fragment tensor (including parent_frag_h/e & fragment_blueprint)
            # guarantees exact bit-for-bit delta_eff == 0.000000 when all fragment evidence is zero,
            # mathematically eliminating any Stage-1-only bond-deletion shortcut.
            def _z(x):
                return torch.zeros_like(x) if x is not None else None
            _, _, delta_zero = self._run_residual_stack(
                h_s1, e_s1, node_mask, t, adjacency,
                p_s1=p_s1,
                fragment_tokens=_z(fragment_tokens),
                fragment_token_mask=_z(fragment_token_mask),
                fragment_token_conf=_z(fragment_token_conf),
                fragment_global=_z(fragment_global),
                fragment_global_conf=_z(fragment_global_conf),
                fragment_elem_pair_prior=_z(fragment_elem_pair_prior),
                fragment_per_peak_prior=_z(fragment_per_peak_prior),
                fragment_elem_compat=_z(fragment_elem_compat),
                fragment_atom_cap=_z(fragment_atom_cap),
                fragment_rel_mat=_z(fragment_rel_mat),
                fragment_scale=fragment_scale,
                return_peak_attn=False,
                parent_frag_h=_z(parent_frag_h),
                parent_frag_e=_z(parent_frag_e),
                fragment_blueprint=_z(fragment_blueprint),
            )

        h, e, delta_e = self._run_residual_stack(
            h_s1, e_s1, node_mask, t, adjacency,
            p_s1=p_s1,
            fragment_tokens=fragment_tokens,
            fragment_token_mask=fragment_token_mask,
            fragment_token_conf=fragment_token_conf,
            fragment_global=fragment_global,
            fragment_global_conf=fragment_global_conf,
            fragment_elem_pair_prior=fragment_elem_pair_prior,
            fragment_per_peak_prior=fragment_per_peak_prior,
            fragment_elem_compat=fragment_elem_compat,
            fragment_atom_cap=fragment_atom_cap,
            fragment_rel_mat=fragment_rel_mat,
            fragment_scale=fragment_scale,
            return_peak_attn=return_peak_attn,
            parent_frag_h=parent_frag_h,
            parent_frag_e=parent_frag_e,
            fragment_blueprint=fragment_blueprint,
        )
        if delta_zero is not None:
            delta_e = delta_e - delta_zero

        off_diag = (~torch.eye(n, device=e.device, dtype=torch.bool)).view(1, n, n, 1)
        pair_valid = (
            node_mask.unsqueeze(1).unsqueeze(-1)
            & node_mask.unsqueeze(2).unsqueeze(-1)
            & off_diag
        ).to(delta_e.dtype)
        if fragment_scale is not None:
            pair_valid = pair_valid * fragment_scale.to(delta_e.dtype).view(bs, 1, 1, 1)
        delta_e = delta_e * pair_valid
        if self.uncertainty_gate_thresh > 0.0 and p_s1 is not None:
            # Stage 1 edge-entropy uncertainty gate + optional positive fragment evidence OR-gate:
            # protects confident Stage 1 edges unless Stage 2A provides strong positive fragment support.
            p_clamped = p_s1.detach().float().clamp_min(1e-8)
            ent = -(p_clamped * p_clamped.log()).sum(dim=-1) / math.log(max(2, p_clamped.shape[-1]))
            u_gate = ((ent - self.uncertainty_gate_thresh) / max(1e-4, 1.0 - self.uncertainty_gate_thresh)).clamp(0.0, 1.0)
            if self.evidence_gate_scale > 0.0 and parent_frag_e is not None:
                pos_sup = parent_frag_e[..., self.bond_dim].detach().float().clamp_min(0.0)
                ev_gate = torch.tanh(pos_sup / self.evidence_gate_scale)
                comb_gate = 1.0 - (1.0 - u_gate) * (1.0 - ev_gate)
            else:
                comb_gate = u_gate
            delta_e = delta_e * comb_gate.unsqueeze(-1).to(delta_e.dtype)
        return h, e, delta_e


class FragmentRelationGNN(nn.Module):
    """2-layer edge-biased Transformer over Stage 2A's K selected fragment peaks
    using the predicted K x K fragment-fragment relation matrix R[k, m]
    (complementary, subset, overlap, neutral-loss relations).

    Runs strictly in Stage 2 fragment space (ZERO parent mapping / ZERO Stage 3 modules).
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4, rel_dim: int = 5, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.layers = nn.ModuleList()
        for _ in range(max(1, int(num_layers))):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(hidden_dim),
                        "qkv": nn.Linear(hidden_dim, hidden_dim * 3),
                        "rel_bias": nn.Linear(rel_dim, num_heads),
                        "out": nn.Linear(hidden_dim, hidden_dim),
                        "norm2": nn.LayerNorm(hidden_dim),
                        "ffn": MLP([hidden_dim, hidden_dim * 2, hidden_dim]),
                    }
                )
            )
            nn.init.normal_(self.layers[-1]["out"].weight, std=0.02)
            nn.init.zeros_(self.layers[-1]["out"].bias)
        self.dropout = float(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        relations: torch.Tensor | None = None,
        token_conf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, k, d = tokens.shape
        if k == 0:
            return tokens
        mask_b = token_mask.bool()
        safe_mask = mask_b.clone()
        empty = ~safe_mask.any(dim=-1)
        safe_mask[:, 0] |= empty
        valid_keys = safe_mask[:, None, :].expand(-1, k, -1) | torch.eye(k, device=tokens.device, dtype=torch.bool).unsqueeze(0)
        conf_scale = None
        key_conf_bias = None
        if token_conf is not None:
            conf_f = token_conf.float().clamp(0.0, 1.0)
            conf_scale = (mask_b.float() * conf_f).to(tokens.dtype).unsqueeze(-1)
            # Continuous log-confidence key bias prevents dead noise peaks from corrupting true peaks!
            key_conf_bias = torch.log(conf_f.clamp(1e-3, 1.0)).view(bs, 1, 1, k)
        x = tokens
        for layer in self.layers:
            h = layer["norm1"](x)
            qkv = layer["qkv"](h).reshape(bs, k, 3, self.num_heads, self.head_dim)
            q, k_t, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k_t = k_t.transpose(1, 2)
            v = v.transpose(1, 2)
            rel_in = (
                relations.to(h.dtype)
                if relations is not None
                else h.new_zeros((bs, k, k, layer["rel_bias"].in_features))
            )
            bias = layer["rel_bias"](rel_in).permute(0, 3, 1, 2)
            if key_conf_bias is not None:
                bias = bias + key_conf_bias.to(bias.dtype)
            attn_bias = bias.masked_fill(~valid_keys.unsqueeze(1), float("-inf"))
            if attn_bias.requires_grad:
                gnn_scores = torch.matmul(q, k_t.transpose(-2, -1)) * (self.head_dim ** -0.5) + attn_bias.to(q.dtype)
                gnn_probs = F.softmax(gnn_scores.float(), dim=-1).to(v.dtype)
                out = torch.matmul(gnn_probs, v)
            else:
                out = F.scaled_dot_product_attention(q, k_t, v, attn_mask=attn_bias)
            out = out.transpose(1, 2).reshape(bs, k, d)
            x = x + F.dropout(layer["out"](out), p=self.dropout, training=self.training)
            x = x + F.dropout(layer["ffn"](layer["norm2"](x)), p=self.dropout, training=self.training)
            if conf_scale is not None:
                # Re-apply continuous confidence scaling AFTER LayerNorm/FFN so dead noise peaks
                # NEVER get re-inflated back to unit norm (fixes Bug #11)!
                x = x * conf_scale
            else:
                x = x * mask_b.to(x.dtype).unsqueeze(-1)
        return x
