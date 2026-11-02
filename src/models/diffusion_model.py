"""端到端母体图扩散模型。

默认预测多槽位片段图，并在采样器中按完整图兼容性重加权反向提议。
独立键偏置和统计描述保留为对照。supervision 只计算训练/验证损失，
不改变任何预测张量；真实母体和注释映射不会成为推理条件。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fragment_alignment import FragmentAlignment, alignment_loss
from src.models.evidence_estimator import EvidenceEstimator
from src.models.graph_transformer import GraphTransformer
from src.models.spectra_encoder import SpectraEncoder

ABLATION_MODES = (
    "full",
    "global_only",
    "supervision_only",
    "no_fragment_supervision",
    "no_fragment_vector",
    "no_internal_guidance",
    "no_boundary_guidance",
    "uniform_peak_weights",
)


def lambda_guidance(t: torch.Tensor, lambda0: float, gamma: float) -> torch.Tensor:
    """时间退火调度 λ(t) = λ0 · (1 - t)^γ，t ∈ [0, 1] 归一化。"""
    t = t.float().clamp(0.0, 1.0)
    return lambda0 * ((1.0 - t) ** gamma)


class FEGDiffModel(nn.Module):
    def __init__(self, config, e_marginals: torch.Tensor, device: torch.device):
        super().__init__()
        self.cfg = config.model
        self.cfg_dataset = config.dataset
        self.device = device

        hidden = int(self.cfg.hidden_dim)
        num_layers = int(self.cfg.num_layers)
        num_heads = int(self.cfg.num_heads)
        dropout = float(self.cfg.dropout)
        dx = int(self.cfg_dataset.num_atom_types)
        de = int(self.cfg_dataset.num_bond_types)

        self.de = de
        self.ablation = str(self.cfg.get("ablation", "full"))
        if self.ablation not in ABLATION_MODES:
            raise ValueError(
                f"未知消融模式 {self.ablation!r}；可选值: {', '.join(ABLATION_MODES)}"
            )
        for name, options, default in (
            ("guidance", ("none", "independent", "structured"), "structured"),
            ("fragment_representation", ("statistics", "graph", "mapping", "relations"), "relations"),
            ("candidate_weights", ("uniform", "mass", "composite"), "composite"),
        ):
            if str(self.cfg.get(name,default)) not in options:
                raise ValueError(f"{name} 必须为 {options}")
        legacy_modes = ("no_fragment_vector", "no_internal_guidance", "no_boundary_guidance", "uniform_peak_weights")
        if self.ablation in legacy_modes and str(self.cfg.get("guidance","structured")) != "independent":
            raise ValueError("该旧消融只作用于独立偏置；请设置 model.guidance=independent，或使用新的模块配置开关")
        self.register_buffer("marginals", e_marginals.to(device))  # (de,)

        spec_heads_cfg = self.cfg.get("spectra_num_heads")
        spec_heads = int(spec_heads_cfg) if spec_heads_cfg is not None else max(4, hidden // 64)
        self.spectra_encoder = SpectraEncoder(
            hidden_dim=hidden,
            num_layers=int(self.cfg.get("spectra_layers", 4)),
            num_heads=spec_heads,
            dropout=dropout,
        )
        # 当前单阶段训练不使用历史 MSM 重构头；实验条件分支正常参与联合优化。
        self.spectra_encoder.mask_peak_embed.requires_grad_(False)
        for module_name in (
            "msm_head",
        ):
            for parameter in getattr(self.spectra_encoder, module_name).parameters():
                parameter.requires_grad_(False)
        self.backbone = GraphTransformer(
            num_layers=num_layers,
            input_dims={"X": dx, "E": de},
            hidden_dim=hidden,
            num_heads=num_heads,
            output_dims={"X": dx, "E": de},
            dropout=dropout,
            use_global_cond=True,
            backbone=str(self.cfg.get("backbone", "hybrid")),
        )
        # 原子类型由分子式固定；保留节点重构头便于旧模型兼容，但不训练它。
        for parameter in self.backbone.mlp_out_X.parameters():
            parameter.requires_grad_(False)
        self.alignment = FragmentAlignment(hidden, dx, de, int(self.cfg.get("fragment_slots", 4)), float(self.cfg.get("confidence_temperature", 1.0)))
        self.fragment_predictor = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
        )
        self.fragment_descriptor_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, dx + de + 8),
        )
        if self.ablation in ("global_only", "no_fragment_supervision", "no_fragment_vector"):
            for parameter in self.fragment_descriptor_head.parameters():
                parameter.requires_grad_(False)
        if self.ablation in ("global_only", "no_fragment_vector"):
            for parameter in self.fragment_predictor.parameters():
                parameter.requires_grad_(False)
        self.evidence_estimator = EvidenceEstimator(
            hidden_dim=hidden,
            num_bond_types=de,
            kappa1=float(self.cfg.kappa1),
            kappa2=float(self.cfg.kappa2),
            uniform_peak_weights=self.ablation == "uniform_peak_weights",
        )

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        M_valid: torch.Tensor | None = None,
        conditions: dict | None = None,
        supervision: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        :param X: (bs, n, dx) 固定节点 One-hot
        :param E: (bs, n, n, de) 当前（加噪）边 One-hot
        :param S: (bs, K, 2) 质谱峰 (原始 m/z/Da, 归一化强度)
        :param peak_mask: (bs, K)
        :param node_mask: (bs, n)
        :param t: (bs,) 归一化时间
        :param M_valid: 旧接口兼容参数；仅监督损失使用注释可用性掩码，本前向不读取它
        :param conditions: 分子式与可选实验条件张量，不包含真实拓扑
        :param supervision: 可选训练/验证标签，仅计算监督损失，不修改预测
        :return: 基础后验、旧证据对照、预测片段图与独立监督损失
        """
        bs, K, _ = S.shape

        # 1) 谱编码 + 图骨干特征提取
        # 只编码可见输入。分子式始终保留，可选实验条件在训练期随机遮蔽。
        if conditions is not None:
            conditions = dict(conditions)
            conditioning = str(self.cfg.get("conditioning", "full"))
            if conditioning not in ("full", "formula_only", "no_neutral_loss"):
                raise ValueError(f"未知条件消融: {conditioning}")
            if conditioning == "formula_only":
                for key,value in conditions.items():
                    if key not in ("formula_counts", "exact_mass"):
                        fill = self.spectra_encoder.adduct_embed.num_embeddings-1 if key == "adduct_id" else 2 if key == "ion_mode" else 0
                        conditions[key] = torch.full_like(value,fill)
            if conditioning == "no_neutral_loss":
                conditions["neutral_loss_enabled"] = torch.zeros(bs,device=S.device,dtype=torch.bool)
        if conditions is not None and self.training:
            conditions = dict(conditions)
            drop = torch.rand(bs, device=S.device) < float(self.cfg.get("metadata_dropout", 0.15))
            for key, value in conditions.items():
                if key not in ("formula_counts", "exact_mass"):
                    fill = self.spectra_encoder.adduct_embed.num_embeddings - 1 if key == "adduct_id" else 2 if key == "ion_mode" else 0
                    conditions[key] = torch.where(drop.view(bs, *([1] * (value.ndim - 1))), torch.full_like(value, fill), value)
        h_k, g_S = self.spectra_encoder(S, peak_mask, conditions=conditions)
        h_i, h_ij, base_logits = self.backbone(X, E, node_mask, t, global_cond=g_S)

        # 旧统计/逐边证据分支作为对照；下方独立计算新的片段图对齐。
        intensity = S[..., 1]  # (bs, K)
        if self.ablation == "global_only":
            evidence = {}
            bias = torch.zeros_like(base_logits)
            fragment_embedding = h_k.new_zeros(h_k.shape)
            fragment_descriptor = h_k.new_zeros(
                bs, K, int(self.cfg_dataset.num_atom_types) + self.de + 8
            )
        elif self.ablation == "no_fragment_vector":
            fragment_embedding = h_k.new_zeros(h_k.shape)
            fragment_descriptor = h_k.new_zeros(
                bs, K, int(self.cfg_dataset.num_atom_types) + self.de + 8
            )
            evidence = self.evidence_estimator(
                h_ij, h_k, intensity, t, node_mask,
                peak_mask=peak_mask, fragment_embedding=fragment_embedding,
            )
            include_internal = self.ablation != "no_internal_guidance"
            include_boundary = self.ablation != "no_boundary_guidance"
            bias = self.compute_dual_track_bias(
                evidence, peak_mask,
                include_internal=include_internal,
                include_boundary=include_boundary,
            )
        else:
            fragment_embedding = self.fragment_predictor(h_k)
            if self.ablation == "no_fragment_supervision":
                fragment_descriptor = h_k.new_zeros(
                    bs, K, int(self.cfg_dataset.num_atom_types) + self.de + 8
                )
            else:
                fragment_descriptor = self.fragment_descriptor_head(fragment_embedding)
            evidence = self.evidence_estimator(
                h_ij,
                h_k,
                intensity,
                t,
                node_mask,
                peak_mask=peak_mask,
                fragment_embedding=fragment_embedding,
            )
            # Annotation availability is a training label mask, never an
            # inference condition. Every observed peak participates in both.
            include_internal = self.ablation != "no_internal_guidance"
            include_boundary = self.ablation != "no_boundary_guidance"
            bias = self.compute_dual_track_bias(
                evidence,
                peak_mask,
                include_internal=include_internal,
                include_boundary=include_boundary,
            )

        alignment = self.alignment(h_k, h_i, h_ij, node_mask)
        # Structured mode guides the joint reverse transition in sample.py;
        # retain the original independent bias only as an explicit control.
        if str(self.cfg.get("guidance", "structured")) != "independent":
            bias = torch.zeros_like(base_logits)
        # 干净图后验：默认不加逐边偏置，整图引导由反向采样器执行。
        lam = lambda_guidance(t, float(self.cfg.lambda0), float(self.cfg.gamma))  # (bs,)
        if self.ablation in ("global_only", "supervision_only"):
            bias = torch.zeros_like(bias)
        guided_logits = base_logits + lam.view(bs, 1, 1, 1) * bias
        guided_probs = F.softmax(guided_logits, dim=-1)

        supervised_loss = base_logits.sum() * 0
        if supervision is not None and self.ablation not in ("global_only", "no_fragment_supervision"):
            with torch.autocast(device_type=X.device.type, enabled=False):
                supervised_loss = alignment_loss(self.alignment, alignment, supervision, self.cfg)
        # All ranks retain the same autograd graph, including batches without
        # annotations and ablations whose optional heads are unused.
        anchor = sum((p.reshape(-1)[0] * 0 for p in self.parameters() if p.requires_grad), base_logits.sum() * 0)
        return {
            "parameter_anchor": anchor,
            "alignment_loss": supervised_loss,
            "alignment": alignment,
            "h_i": h_i,
            "h_ij": h_ij,
            "h_k": h_k,
            "fragment_embedding": fragment_embedding,
            "fragment_descriptor": fragment_descriptor,
            "base_logits": base_logits,
            "guided_logits": guided_logits,
            "guided_probs": guided_probs,
            "bias": bias,
            "evidence": evidence,
        }

    def load_pretrained_spectra_encoder(self, checkpoint_path: str) -> None:
        """Load the spectrum tower saved by src.pretrain_global_spectra."""
        payload = torch.load(checkpoint_path, map_location="cpu")
        state = payload.get("spectra_encoder_state_dict")
        if state is None:
            model_state = payload.get("model_state_dict", payload.get("model", payload))
            normalized_state = {
                key.removeprefix("module."): value for key, value in model_state.items()
            }
            prefixed = {
                key.removeprefix("spectra_encoder."): value
                for key, value in normalized_state.items()
                if key.startswith("spectra_encoder.")
            }
            state = prefixed or normalized_state
        if not state:
            raise ValueError(
                f"检查点中没有找到谱图编码器权重: {checkpoint_path}"
            )
        saved_dim = payload.get("hidden_dim")
        saved_layers = payload.get("spec_layers")
        expected_layers = int(self.cfg.get("spectra_layers", 4))
        if saved_dim is not None and int(saved_dim) != self.spectra_encoder.hidden_dim:
            raise ValueError(
                f"预训练 hidden_dim={saved_dim} 与扩散模型 "
                f"hidden_dim={self.spectra_encoder.hidden_dim} 不一致"
            )
        if saved_layers is not None and int(saved_layers) != expected_layers:
            raise ValueError(
                f"预训练谱图编码器层数={saved_layers} 与配置 spectra_layers="
                f"{expected_layers} 不一致"
            )
        self.spectra_encoder.load_state_dict(state, strict=True)

    def compute_dual_track_bias(
        self,
        evidence: dict[str, torch.Tensor],
        peak_mask: torch.Tensor,
        include_internal: bool = True,
        include_boundary: bool = True,
    ) -> torch.Tensor:
        """计算双轨拓扑能量偏置 Δℓ = Δℓ_intra + Δℓ_bound。

        轨 A（内部凝聚）：C = Σ w M m̂；p̃ = Σ w M m̂ b̂ / (C + δ)；
            Δℓ_intra = tanh(β C) · log((p̃ + δ) / (m + δ))
        轨 B（外部缝合）：S = Σ w M ĉ；
            Δℓ_bound[r=0] = -η S；Δℓ_bound[r≥1] = +η S · m_r / Σ_{r'≥1} m_r'
        """
        m_hat = evidence["m"]  # (bs,K,n,n)
        b_hat = evidence["b"]  # (bs,K,n,n,de)
        c_hat = evidence["c"]  # (bs,K,n,n)
        w = evidence["w"] * peak_mask.to(evidence["w"].dtype)  # (bs,K)

        de = self.de
        marginals = self.marginals  # (de,)
        delta = 1e-8
        beta = float(self.cfg.beta_gate)
        eta = float(self.cfg.eta_bound)

        w4 = w.view(w.shape[0], w.shape[1], 1, 1)          # (bs,K,1,1)
        w5 = w.view(w.shape[0], w.shape[1], 1, 1, 1)       # (bs,K,1,1,1)

        # ---- 轨 A ----
        C = (w4 * m_hat).sum(dim=1)  # (bs,n,n)
        num = (w5 * m_hat.unsqueeze(-1) * b_hat).sum(dim=1)  # (bs,n,n,de)
        p_tilde = num / (C.unsqueeze(-1) + delta)
        log_ratio = torch.log((p_tilde + delta) / (marginals.view(1, 1, 1, de) + delta)).clamp(-5, 5)
        bias_intra = torch.tanh(beta * C).unsqueeze(-1) * log_ratio  # (bs,n,n,de)

        # ---- 轨 B ----
        S = (w4 * c_hat).sum(dim=1)  # (bs,n,n)
        mass_nonzero = (marginals[1:].sum() + delta)
        rel = marginals / mass_nonzero  # (de,)
        rel = rel.view(1, 1, 1, de)
        bias_bound = eta * S.unsqueeze(-1) * rel
        bias_bound[..., 0] = -eta * S  # r=0 分支

        if not include_internal:
            bias_intra = torch.zeros_like(bias_intra)
        if not include_boundary:
            bias_bound = torch.zeros_like(bias_bound)
        return bias_intra + bias_bound
