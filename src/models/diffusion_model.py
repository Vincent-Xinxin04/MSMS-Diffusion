"""FEG-Diff 顶层模型：整合谱编码、图去噪骨干与物理证据引导。

前向输出基础边 Logits、三层证据 (m̂, b̂, ĉ)、双轨拓扑偏置以及引导修正后的
干净图边类别后验。训练与推理均复用该前向。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.evidence_estimator import EvidenceEstimator
from src.models.graph_transformer import GraphTransformer
from src.models.spectra_encoder import SpectraEncoder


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
        self.register_buffer("marginals", e_marginals.to(device))  # (de,)

        spec_heads_cfg = self.cfg.get("spectra_num_heads")
        spec_heads = int(spec_heads_cfg) if spec_heads_cfg is not None else max(4, hidden // 64)
        self.spectra_encoder = SpectraEncoder(
            hidden_dim=hidden,
            num_layers=int(self.cfg.get("spectra_layers", 4)),
            num_heads=spec_heads,
            dropout=dropout,
        )
        # V1 consumes spectra without acquisition metadata and does not use the
        # spectrum-pretraining reconstruction head. Keep those unused branches
        # frozen so DDP sees a fully connected trainable graph.
        self.spectra_encoder.mask_peak_embed.requires_grad_(False)
        for module_name in (
            "msm_head",
            "adduct_embed",
            "mode_embed",
            "energy_mlp",
            "cond_proj",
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
        )
        # The V1 diffusion task predicts edge types while atom identities stay
        # fixed, so the unused node reconstruction head is kept for checkpoint
        # compatibility but is not part of optimization.
        for parameter in self.backbone.mlp_out_X.parameters():
            parameter.requires_grad_(False)
        self.evidence_estimator = EvidenceEstimator(
            hidden_dim=hidden,
            num_bond_types=de,
            kappa1=float(self.cfg.kappa1),
            kappa2=float(self.cfg.kappa2),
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
    ) -> dict[str, torch.Tensor]:
        """
        :param X: (bs, n, dx) 固定节点 One-hot
        :param E: (bs, n, n, de) 当前（加噪）边 One-hot
        :param S: (bs, K, 2) 质谱峰 (原始 m/z/Da, 归一化强度)
        :param peak_mask: (bs, K)
        :param node_mask: (bs, n)
        :param t: (bs,) 归一化时间
        :param M_valid: (bs, K) 谱峰证据掩码，默认等于 peak_mask
        :return: 前向结果字典
        """
        bs, K, _ = S.shape

        # 1) 谱编码 + 图骨干特征提取
        # V1 does not require adduct/energy metadata at inference. Raw m/z and
        # normalized intensity match the spectrum pretraining input contract.
        h_k, g_S = self.spectra_encoder(S, peak_mask)
        h_i, h_ij, base_logits = self.backbone(X, E, node_mask, t, global_cond=g_S)

        # 2) 物理证据估计
        intensity = S[..., 1]  # (bs, K)
        evidence = self.evidence_estimator(
            h_ij, h_k, intensity, t, node_mask, peak_mask=peak_mask
        )

        if M_valid is None:
            M_valid = peak_mask.to(dtype=torch.float32, device=S.device)
        M_valid = M_valid.to(S.device)

        # 3) 双轨拓扑偏置
        bias = self.compute_dual_track_bias(evidence, M_valid)  # (bs,n,n,de)

        # 4) 引导修正与干净图后验
        lam = lambda_guidance(t, float(self.cfg.lambda0), float(self.cfg.gamma))  # (bs,)
        guided_logits = base_logits + lam.view(bs, 1, 1, 1) * bias
        guided_probs = F.softmax(guided_logits, dim=-1)

        return {
            "h_i": h_i,
            "h_ij": h_ij,
            "h_k": h_k,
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
        M_valid: torch.Tensor,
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
        w = evidence["w"] * M_valid  # (bs,K)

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
        log_ratio = torch.log((p_tilde + delta) / (marginals.view(1, 1, 1, de) + delta))
        bias_intra = torch.tanh(beta * C).unsqueeze(-1) * log_ratio  # (bs,n,n,de)

        # ---- 轨 B ----
        S = (w4 * c_hat).sum(dim=1)  # (bs,n,n)
        mass_nonzero = (marginals[1:].sum() + delta)
        rel = marginals / mass_nonzero  # (de,)
        rel = rel.view(1, 1, 1, de)
        bias_bound = eta * S.unsqueeze(-1) * rel
        bias_bound[..., 0] = -eta * S  # r=0 分支

        return bias_intra + bias_bound
