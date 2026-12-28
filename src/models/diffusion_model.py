"""Spectrum-conditioned graph diffusion with sparse fragment-edge correction."""
from __future__ import annotations

from contextlib import nullcontext
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fragment_relation_encoder import FragmentRelationEncoder, fragment_relation_loss
from src.models.graph_transformer import GraphTransformer
from src.models.global_spectrum_encoder import GlobalSpectrumEncoder
from src.models.layers import apply_lora_to_linear_layers, set_lora_only_trainable


ABLATION_MODES = (
    "global_only",
    "cascade_masked",
    "cascade_unsupervised",
    "cascade_supervised",
)

CASCADE_MODES = frozenset({
    "cascade_masked", "cascade_unsupervised", "cascade_supervised",
})


class GlobalTopologyHead(nn.Module):
    """Predicts an 8-dim explicit molecular topology summary from global spectrum
    embedding g_S and injects it back via a zero-initialized residual projection.

    At step 0, ``g_S + topo_inject(z_topo) == g_S`` bit-exactly, preserving
    compatibility with frozen Base36 weights while giving g_S explicit ring,
    aromaticity, heterocycle, unsaturation, and branching awareness.
    """

    TOPOLOGY_DIM = 8

    def __init__(self, hidden_dim: int, topo_dim: int = TOPOLOGY_DIM):
        super().__init__()
        self.topo_dim = int(topo_dim)
        mid = max(hidden_dim // 2, 64)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, mid),
            nn.GELU(),
            nn.LayerNorm(mid),
            nn.Linear(mid, self.topo_dim),
        )
        self.topo_inject = nn.Linear(self.topo_dim, hidden_dim)
        nn.init.zeros_(self.topo_inject.weight)
        nn.init.zeros_(self.topo_inject.bias)

    def forward(self, global_cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_topo = self.predictor(global_cond)
        delta = self.topo_inject(z_topo)
        return global_cond + delta.to(global_cond.dtype), z_topo


class FragmentBackboneAdapter(nn.Module):
    """ControlNet-style zero-initialized time-gated dual adapter injecting peak
    fragment evidence e_k (and optional 6-dim physical peak summary) into the
    Graph Transformer denoiser's global (g_S) and per-peak (h_k) condition streams.

    When `min_t_cutoff > 0`, a smooth monotonic time gate alpha(t) = sigmoid((t - min_t_cutoff) / gate_width)
    keeps scaffold guidance active at high/mid noise (t = T -> min_t_cutoff) while
    attenuating smoothly to ~0 at low-noise refinement steps (e.g. t = 20) so
    fine-grained Base36 calibration is never perturbed out-of-distribution.
    """

    PEAK_SUMMARY_DIM = 6

    def __init__(
        self,
        hidden_dim: int,
        min_t_cutoff: float = 0.0,
        gate_width: float = 0.02,
        topk_peaks: int = 0,
        peak_summary_enabled: bool = False,
        sample_gate_enabled: bool = False,
    ):
        super().__init__()
        self.min_t_cutoff = float(min_t_cutoff)
        self.gate_width = max(float(gate_width), 1e-4)
        self.topk_peaks = max(0, int(topk_peaks))
        self.peak_summary_enabled = bool(peak_summary_enabled)
        self.sample_gate_enabled = bool(sample_gate_enabled)

        self.global_in = nn.Linear(hidden_dim, hidden_dim)
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.global_out = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)

        self.peak_in = nn.Linear(hidden_dim, hidden_dim)
        self.peak_norm = nn.LayerNorm(hidden_dim)
        self.peak_out = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.peak_out.weight)
        nn.init.zeros_(self.peak_out.bias)

        self.peak_summary_proj = (
            nn.Linear(self.PEAK_SUMMARY_DIM, hidden_dim)
            if self.peak_summary_enabled
            else None
        )
        if self.peak_summary_proj is not None:
            nn.init.zeros_(self.peak_summary_proj.weight)
            nn.init.zeros_(self.peak_summary_proj.bias)

        self.sample_gate = (
            nn.Sequential(
                nn.Linear(4, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            if self.sample_gate_enabled
            else None
        )
        if self.sample_gate is not None:
            nn.init.normal_(self.sample_gate[-1].weight, std=0.05)
            nn.init.constant_(self.sample_gate[-1].bias, 0.0)

    @staticmethod
    def build_peak_summary(local: dict[str, torch.Tensor]) -> torch.Tensor:
        """Build 6-dim physical summary per peak directly from Stage 2 outputs:
        [peak_presence_prob, active_frac, single_density, multi_density, arom_density, slot_conf].
        """
        conf = local["confidence"].float()  # (B, K, J)
        slot_conf = conf.max(dim=-1).values  # (B, K)
        p_pres = local.get("peak_presence_prob")
        if p_pres is None:
            p_pres = slot_conf
        else:
            p_pres = p_pres.float()
        choice = local["choice"].float().exp()  # (B, K, J)
        choice = choice / choice.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        local_active = local.get("local_active")
        if local_active is not None:
            active_frac = (local_active.float().mean(dim=-1) * choice).sum(dim=-1)
        else:
            active_frac = torch.zeros_like(slot_conf)

        local_edge_prob = local.get("local_edge_prob")
        if local_edge_prob is not None and local_edge_prob.shape[-1] >= 4:
            # local_edge_prob is (B, K, J, E_local, de) from top-k local edges,
            # or (B, K, J, L, L, de) when dense. Reduce all spatial/edge dims after J.
            ep = local_edge_prob.float()
            reduce_dims = tuple(range(3, ep.ndim - 1))
            single_d = (ep[..., 1].mean(dim=reduce_dims) * choice).sum(dim=-1)
            if ep.shape[-1] >= 5:
                multi_d = ((ep[..., 2] + ep[..., 3]).mean(dim=reduce_dims) * choice).sum(dim=-1)
                arom_d = (ep[..., 4].mean(dim=reduce_dims) * choice).sum(dim=-1)
            else:
                # 4-class Kekulized bonds: [none, single, double, triple]
                multi_d = (ep[..., 2].mean(dim=reduce_dims) * choice).sum(dim=-1)
                arom_d = (ep[..., 3].mean(dim=reduce_dims) * choice).sum(dim=-1)
        else:
            single_d = multi_d = arom_d = torch.zeros_like(slot_conf)

        return torch.stack(
            [p_pres, active_frac, single_d, multi_d, arom_d, slot_conf], dim=-1
        )

    def time_gate(self, t: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | float:
        if t is None or self.min_t_cutoff <= 0.0:
            return 1.0
        return torch.sigmoid((t.float() - self.min_t_cutoff) / self.gate_width).to(dtype=dtype)

    def forward(
        self,
        global_cond: torch.Tensor,
        spectrum_peaks: torch.Tensor,
        fragment_evidence: torch.Tensor,
        peak_confidence: torch.Tensor,
        peak_mask: torch.Tensor,
        t: torch.Tensor | None = None,
        peak_presence_prob: torch.Tensor | None = None,
        peak_summary: torch.Tensor | None = None,
        peak_indices: torch.Tensor | None = None,
        sample_gate_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask_f = peak_mask.to(fragment_evidence.dtype)
        conf_w = peak_confidence.to(fragment_evidence.dtype).mean(dim=-1) * mask_f
        rank_score = (
            peak_presence_prob.to(fragment_evidence.dtype) * mask_f
            if peak_presence_prob is not None
            else conf_w
        )
        # High-confidence sparse peak filter: block the ~70% low-confidence noise
        # peaks from flooding the denoiser with noisy fragment embeddings.
        if 0 < self.topk_peaks < rank_score.shape[1]:
            top_idx = rank_score.masked_fill(~peak_mask, -1e4).topk(self.topk_peaks, dim=1).indices
            keep = torch.zeros_like(mask_f)
            keep.scatter_(1, top_idx, 1.0)
            active_mask = mask_f * keep
            conf_w = conf_w * keep
        else:
            active_mask = mask_f

        # Confidence-weighted global fragment summary g_frag (permutation-invariant)
        denom = conf_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        g_frag = (fragment_evidence * conf_w.unsqueeze(-1)).sum(dim=1) / denom
        global_delta = self.global_out(F.gelu(self.global_norm(self.global_in(g_frag))))

        # Per-peak fragment residual for spectrum-peak cross-attention (filtered to top-K peaks)
        masked_ek = fragment_evidence * active_mask.unsqueeze(-1)
        peak_delta = self.peak_out(F.gelu(self.peak_norm(self.peak_in(masked_ek))))
        if self.peak_summary_proj is not None and peak_summary is not None:
            peak_delta = peak_delta + self.peak_summary_proj(
                peak_summary.to(peak_delta.dtype)
            )
        peak_delta = peak_delta * active_mask.unsqueeze(-1)

        alpha_t = self.time_gate(t, global_delta.dtype)
        if isinstance(alpha_t, torch.Tensor):
            global_delta = global_delta * alpha_t.view(-1, 1)
            peak_delta = peak_delta * alpha_t.view(-1, 1, 1)

        if self.sample_gate is not None and sample_gate_features is not None:
            g_sample = torch.sigmoid(
                self.sample_gate(sample_gate_features.to(global_delta.dtype))
            )
            global_delta = global_delta * g_sample
            peak_delta = peak_delta * g_sample.unsqueeze(-1)

        if peak_indices is not None:
            spectrum_peaks_out = spectrum_peaks.clone()
            spectrum_peaks_out.scatter_add_(
                1,
                peak_indices.unsqueeze(-1).expand(-1, -1, spectrum_peaks.shape[-1]),
                peak_delta.to(spectrum_peaks.dtype),
            )
        else:
            spectrum_peaks_out = spectrum_peaks + peak_delta.to(spectrum_peaks.dtype)

        return (
            global_cond + global_delta.to(global_cond.dtype),
            spectrum_peaks_out,
        )


class RelationalEdgeCorrectorBlock(nn.Module):
    """Lightweight edge-node-edge + low-rank triangle interaction for the corrector.

    Enables coordinated bond addition/removal across incident edges (respecting
    atom valence headroom) and shared-neighbor ring closure without modifying
    the frozen Base36 backbone. Zero-initialized output preserves exact Base36
    equivalence at step 0.
    """

    def __init__(
        self,
        hidden_dim: int,
        bond_dim: int,
        tri_rank: int = 32,
        chem_state_enabled: bool = False,
        chem_state_dim: int = 5,
    ):
        super().__init__()
        self.tri_rank = int(tri_rank)
        self.chem_state_enabled = bool(chem_state_enabled)
        self.chem_state_dim = int(chem_state_dim) if self.chem_state_enabled else 0
        self.node_update = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.tri_u = nn.Linear(hidden_dim, self.tri_rank)
        self.tri_v = nn.Linear(hidden_dim, self.tri_rank)
        self.edge_fuse = nn.Sequential(
            nn.Linear(2 * hidden_dim + self.tri_rank + 2 + self.chem_state_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        if self.chem_state_enabled:
            with torch.no_grad():
                self.edge_fuse[0].weight[:, -self.chem_state_dim:].zero_()
        self.out_head = nn.Linear(hidden_dim, bond_dim)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        edge_hidden: torch.Tensor,
        base_probs: torch.Tensor,
        positive_support: torch.Tensor,
        negative_support: torch.Tensor,
        valence_headroom: torch.Tensor,
        node_mask: torch.Tensor,
        chem_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, n, _, hidden = edge_hidden.shape
        off_diag = ~torch.eye(n, device=edge_hidden.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = (node_mask[:, :, None] & node_mask[:, None, :] & off_diag).to(edge_hidden.dtype)
        edge_sym = 0.5 * (edge_hidden + edge_hidden.transpose(1, 2)) * pair_mask.unsqueeze(-1)

        # 1. Valence-aware edge -> node pooling (weighted by base bond mass & fragment support)
        base_bond_weight = base_probs[..., 1:].sum(-1) * pair_mask
        pos_log = torch.log1p(positive_support.squeeze(-1).clamp_min(0))
        neg_log = torch.log1p(negative_support.squeeze(-1).clamp_min(0))
        frag_weight = pos_log * pair_mask

        base_pool = (edge_sym * base_bond_weight.unsqueeze(-1)).sum(dim=2) / base_bond_weight.sum(dim=2, keepdim=True).clamp_min(1.0)
        frag_pool = (edge_sym * frag_weight.unsqueeze(-1)).sum(dim=2) / frag_weight.sum(dim=2, keepdim=True).clamp_min(1.0)
        node_feat = self.node_update(torch.cat([base_pool, frag_pool, valence_headroom.unsqueeze(-1)], dim=-1))
        node_feat = node_feat * node_mask.unsqueeze(-1).to(node_feat.dtype)

        # 2. Low-rank symmetric triangle interaction over shared neighbors k
        u = self.tri_u(edge_sym) * pair_mask.unsqueeze(-1)
        v = self.tri_v(edge_sym) * pair_mask.unsqueeze(-1)
        denom = node_mask.float().sum(dim=-1).clamp_min(1.0).sqrt().view(batch, 1, 1, 1)
        tri = torch.einsum("bikr,bjkr->bijr", u, v) / denom.to(u.dtype)
        tri = 0.5 * (tri + tri.transpose(1, 2)) * pair_mask.unsqueeze(-1)

        # 3. Node -> edge broadcast + signed support channels (+ optional 5-dim chem-state) -> zero-init logit delta
        node_sum = node_feat[:, :, None, :] + node_feat[:, None, :, :]
        node_diff = (node_feat[:, :, None, :] - node_feat[:, None, :, :]).abs()
        fuse_inputs = [
            node_sum, node_diff, tri,
            pos_log.unsqueeze(-1), neg_log.unsqueeze(-1),
        ]
        if self.chem_state_enabled:
            if chem_state is None:
                chem_state = edge_hidden.new_zeros(batch, n, n, self.chem_state_dim)
            fuse_inputs.append(chem_state.to(node_sum.dtype) * pair_mask.unsqueeze(-1))
        fused = self.edge_fuse(torch.cat(fuse_inputs, dim=-1))
        delta_rel = self.out_head(fused) * pair_mask.unsqueeze(-1)
        return 0.5 * (delta_rel + delta_rel.transpose(1, 2))


class FEGDiffModel(nn.Module):
    """Encode a spectrum and route fragment evidence through the reverse chain."""

    def __init__(self, config, e_marginals: torch.Tensor, device: torch.device):
        super().__init__()
        self.cfg = config.model
        self.cfg_dataset = config.dataset
        self.cfg_train = config.train
        self.device = device

        hidden = int(self.cfg.hidden_dim)
        atom_dim = int(self.cfg_dataset.num_atom_types)
        bond_dim = int(self.cfg_dataset.num_bond_types)
        self.de = bond_dim
        self.atom_types = list(self.cfg_dataset.atom_types)
        self.ablation = str(self.cfg.get("ablation", "global_only"))
        if self.ablation not in ABLATION_MODES:
            raise ValueError(f"未知消融模式 {self.ablation!r}；可选值: {', '.join(ABLATION_MODES)}")
        if str(self.cfg.get("guidance", "structured")) not in ("none", "structured"):
            raise ValueError("guidance 当前只支持 'none' 或 'structured'")
        if str(self.cfg.get("correction_fusion", "logit")) not in (
            "logit", "evidence"
        ):
            raise ValueError("correction_fusion 当前只支持 'logit' 或 'evidence'")
        if str(self.cfg.get("fragment_evidence_control", "normal")) not in ("normal", "zero", "rotate"):
            raise ValueError("fragment_evidence_control 只支持 normal、zero 或 rotate")
        if str(self.cfg.get("selective_fragment_guidance", "none")) not in ("none", "support", "support_valence", "ranked_valence"):
            raise ValueError("selective_fragment_guidance 不支持该模式")
        if str(self.cfg.get("candidate_weights", "composite")) not in ("uniform", "mass", "composite"):
            raise ValueError("candidate_weights 必须为 uniform、mass 或 composite")
        self.correction_trust_gate_enabled = bool(
            self.cfg.get("correction_trust_gate_enabled", False)
        )
        self.correction_trust_gate_peak_count_feature_enabled = bool(
            self.cfg.get(
                "correction_trust_gate_peak_count_feature_enabled", False
            )
        )
        self.fragment_peak_time_gate_enabled = bool(
            self.cfg.get("fragment_peak_time_gate_enabled", False)
        )
        if self.fragment_peak_time_gate_enabled and self.ablation not in CASCADE_MODES:
            raise ValueError("峰级时间条件碎片门控只支持 cascade 消融模式")
        if self.correction_trust_gate_enabled and self.ablation not in CASCADE_MODES:
            raise ValueError("逐边碎片可信度门控只支持 cascade 消融模式")
        if (
            self.correction_trust_gate_enabled
            and str(self.cfg.get("guidance", "structured")) != "structured"
            and str(self.cfg_train.get("training_stage", "legacy")) not in ("backbone_adapt", "fragment_poe_train", "fragment_res_train", "fragment_guided_train")
        ):
            raise ValueError("逐边碎片可信度门控要求 model.guidance=structured")
        if (self.correction_trust_gate_peak_count_feature_enabled
                and not self.correction_trust_gate_enabled):
            raise ValueError(
                "独立峰数可信度特征要求 correction_trust_gate_enabled=true"
            )

        finite_parameters = {
            "lambda0": (1.0, 0.0, True),
            "gamma": (2.0, 0.0, True),
            "mass_sigma_ppm": (10.0, 0.0, False),
            "confidence_temperature": (1.0, 0.0, False),
            "confidence_loss_weight": (0.2, 0.0, True),
            "fragment_peak_presence_loss_weight": (0.0, 0.0, True),
            "fragment_membership_loss_weight": (1.0, 0.0, True),
            "fragment_formula_loss_weight": (0.25, 0.0, True),
            "fragment_local_bond_loss_weight": (0.5, 0.0, True),
            "fragment_boundary_loss_weight": (0.5, 0.0, True),
            "fragment_relation_loss_weight": (0.2, 0.0, True),
            "fragment_mapping_loss_weight": (0.5, 0.0, True),
            "projected_edge_ranking_loss_weight": (0.0, 0.0, True),
            "fragment_valence_weight": (0.1, 0.0, True),
            "base_valence_projection_weight": (0.1, 0.0, True),
        }
        for name, (default, minimum, inclusive) in finite_parameters.items():
            value = float(self.cfg.get(name, default))
            valid = value >= minimum if inclusive else value > minimum
            if not math.isfinite(value) or not valid:
                bound = "非负有限数" if inclusive else "有限正数"
                raise ValueError(f"{name} 必须是{bound}")
        self.register_buffer("marginals", e_marginals.to(device))

        spectrum_heads = self.cfg.get("global_spectrum_num_heads")
        spectrum_heads = int(spectrum_heads) if spectrum_heads is not None else max(4, hidden // 64)
        self.global_spectrum_encoder = GlobalSpectrumEncoder(
            hidden_dim=hidden,
            num_layers=int(self.cfg.get("global_spectrum_layers", 4)),
            num_heads=spectrum_heads,
            dropout=float(self.cfg.dropout),
        )
        # Stage-one auxiliary heads are trained from metadata labels only and are
        # not part of the inference interface. Keep their checkpoint shapes stable.
        for name in (
            "mask_token", "global_head", "peak_head", "mask_mass_head", "mask_intensity_head",
            "aux_instrument_head", "aux_ion_mode_head", "aux_adduct_head",
            "aux_energy_head", "aux_precursor_head",
        ):
            component = getattr(self.global_spectrum_encoder, name)
            if isinstance(component, nn.Parameter):
                component.requires_grad_(False)
            else:
                for parameter in component.parameters():
                    parameter.requires_grad_(False)

        self.backbone = GraphTransformer(
            num_layers=int(self.cfg.num_layers),
            input_dims={"X": atom_dim, "E": bond_dim},
            hidden_dim=hidden,
            num_heads=int(self.cfg.num_heads),
            output_dims={"X": atom_dim, "E": bond_dim},
            dropout=float(self.cfg.dropout),
            use_global_cond=True,
            backbone=str(self.cfg.get("backbone", "hybrid")),
            edge_input_residual=bool(self.cfg.get("edge_input_residual", False)),
            stable_film=bool(self.cfg.get("stable_film", False)),
            spectrum_peak_cross_attention=bool(
                self.cfg.get("spectrum_peak_cross_attention", False)
            ),
            spectrum_peak_presence_bias_enabled=bool(
                self.cfg.get("spectrum_peak_presence_bias_enabled", False)
            ),
            extra_graph_features_enabled=bool(
                self.cfg.get("extra_graph_features_enabled", False)
            ),
            fragment_cross_attn_top_layers=int(
                self.cfg.get("fragment_cross_attn_top_layers", 0)
            ),
            fragment_edge_bypass_enabled=bool(
                self.cfg.get("fragment_edge_bypass_enabled", False)
            ),
            fragment_elem_pair_prior_dim=(
                bond_dim
                if bool(self.cfg.get("fragment_elem_pair_prior_enabled", False))
                else 0
            ),
            fragment_film_enabled=bool(
                self.cfg.get("fragment_film_enabled", False)
            ),
        )
        for parameter in self.backbone.mlp_out_X.parameters():
            parameter.requires_grad_(False)

        self.fragment_relation_encoder = FragmentRelationEncoder(
            hidden_dim=hidden,
            atom_dim=atom_dim,
            bond_dim=bond_dim,
            slots=int(self.cfg.get("fragment_slots", 4)),
            local_nodes=int(self.cfg.get("fragment_local_nodes", 32)),
            relation_neighbors=int(self.cfg.get("relation_neighbors", 8)),
            mapping_topk=int(self.cfg.get("mapping_topk", 4)),
            max_local_edges=int(self.cfg.get("fragment_local_edges", 64)),
            projection_peak_chunk=int(self.cfg.get("projection_peak_chunk", 8)),
            local_bond_peak_chunk=int(self.cfg.get("fragment_local_bond_chunk", 16)),
            checkpoint_local_bond=bool(self.cfg.get("fragment_local_bond_checkpoint", False)),
            activation_checkpoint_local_bond_final=bool(
                self.cfg.get("fragment_local_bond_final_activation_checkpoint", True)
            ),
            factorized_local_bond_decoder=bool(
                self.cfg.get("fragment_local_bond_factorized", True)
            ),
            hypothesis_topk=int(self.cfg.get("fragment_hypothesis_topk", 0)),
            mapping_temperature=float(
                self.cfg.get("fragment_mapping_temperature", 1.0)
            ),
            mapping_assignment=str(
                self.cfg.get("fragment_mapping_assignment", "independent")
            ),
            mapping_sinkhorn_iterations=int(
                self.cfg.get("fragment_mapping_sinkhorn_iterations", 8)
            ),
            mapping_unmatched_bias=float(
                self.cfg.get("fragment_mapping_unmatched_bias", 0.0)
            ),
            learnable_dustbin=bool(
                self.cfg.get("fragment_learnable_dustbin_enabled", False)
            ),
            message_passes=int(self.cfg.get("fragment_message_passes", 1)),
            signed_evidence_enabled=bool(
                self.cfg.get("signed_fragment_evidence_enabled", False)
            ),
            parent_formula_conditioning=bool(
                self.cfg.get("fragment_parent_formula_conditioning_enabled", False)
            ),
            mapping_element_compatibility_scale=float(
                self.cfg.get("mapping_element_compatibility_scale", 1.0)
            ),
            separate_peak_presence_head=bool(
                self.cfg.get("fragment_separate_peak_presence_head_enabled", False)
            ),
            peak_relation_presence_residual=bool(
                self.cfg.get("fragment_peak_relation_presence_residual_enabled", False)
            ),
            structure_aware_projection_enabled=bool(
                self.cfg.get("structure_aware_projection_enabled", False)
            ),
            structure_align_beta_init=float(
                self.cfg.get("structure_align_beta_init", 0.0)
            ),
            peak_adapter_layers=int(
                self.cfg.get("fragment_peak_adapter_layers", 0)
            ),
            peak_presence_formula_conditioning=bool(
                self.cfg.get("fragment_peak_presence_formula_conditioning_enabled", False)
            ),
            physical_mass_relation_enabled=bool(
                self.cfg.get("fragment_physical_mass_relation_enabled", False)
            ),
            tree_consistent_projection_enabled=bool(
                self.cfg.get("tree_consistent_projection_enabled", False)
            ),
            confidence_temperature=float(self.cfg.get("confidence_temperature", 1.0)),
            atom_types=self.atom_types,
        )

        # Base edge state + projected fragment edge evidence + denoiser and
        # fragment node evidence at both endpoints + support/boundary/time.
        correction_input = 2 * bond_dim + 4 * hidden + 3
        self.edge_corrector = nn.Sequential(
            nn.Linear(correction_input, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, bond_dim),
        )
        self.edge_corrector_relational_enabled = bool(
            self.cfg.get("edge_corrector_relational_enabled", False)
        )
        self.edge_corrector_relational = (
            RelationalEdgeCorrectorBlock(
                hidden_dim=hidden,
                bond_dim=bond_dim,
                tri_rank=int(self.cfg.get("edge_corrector_tri_rank", 32)),
                chem_state_enabled=bool(
                    self.cfg.get("corrector_chem_state_enabled", False)
                ),
                chem_state_dim=int(self.cfg.get("corrector_chem_state_dim", 5)),
            )
            if self.edge_corrector_relational_enabled
            else None
        )
        self.global_topology_head_enabled = bool(
            self.cfg.get("global_topology_head_enabled", False)
        )
        topo_dim = int(self.cfg.get("global_topology_dim", GlobalTopologyHead.TOPOLOGY_DIM))
        self.global_topology_head = (
            GlobalTopologyHead(hidden_dim=hidden, topo_dim=topo_dim)
            if self.global_topology_head_enabled
            else None
        )
        self.global_topology_after_adapter = bool(
            self.cfg.get("global_topology_after_adapter", topo_dim > GlobalTopologyHead.TOPOLOGY_DIM)
        )
        self.fragment_backbone_adapter_enabled = bool(
            self.cfg.get("fragment_backbone_adapter_enabled", False)
        )
        self.fragment_backbone_adapter = (
            FragmentBackboneAdapter(
                hidden_dim=hidden,
                min_t_cutoff=float(self.cfg.get("backbone_adapter_min_t", 0.0)),
                gate_width=float(self.cfg.get("backbone_adapter_gate_width", 0.02)),
                topk_peaks=int(self.cfg.get("backbone_adapter_topk_peaks", 0)),
                peak_summary_enabled=bool(
                    self.cfg.get("backbone_adapter_peak_summary_enabled", False)
                ),
                sample_gate_enabled=bool(
                    self.cfg.get("backbone_adapter_sample_gate_enabled", False)
                ),
            )
            if self.fragment_backbone_adapter_enabled
            else None
        )
        # Structured fragment token projector for independent top-layer FragmentCrossAttention:
        # fuses [e_k (hidden), log1p(f_kj) (23d sub-formula), peak_summary (6d), R_mn_deg (5d)]
        self.fragment_cross_attn_top_layers = int(
            self.cfg.get("fragment_cross_attn_top_layers", 0)
        )
        if self.fragment_cross_attn_top_layers > 0:
            self.fragment_token_proj = nn.Sequential(
                nn.Linear(hidden + 23 + 6 + 5, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
            )
        else:
            self.fragment_token_proj = None
        if (
            bool(self.cfg.get("fragment_film_enabled", False))
            and bool(self.cfg.get("fragment_struct_stats_enabled", False))
        ):
            self.fragment_film_stat_proj = nn.Sequential(
                nn.Linear(8, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
        else:
            self.fragment_film_stat_proj = None
        # v15 Decoupled Dual-Stream Fragment PoE side denoiser:
        # Independent lightweight GraphTransformer conditioned ONLY on Stage 2A fragment
        # evidence (e_k, f_kj, peak_summary, R_mn_deg, M_elem, 8d struct stats), with zero
        # access to Stage 1 g_S / h_k or Stage 1 backbone (eliminates Shortcut completely).
        self.fragment_poe_branch_enabled = bool(
            self.cfg.get("fragment_poe_branch_enabled", False)
        )
        if self.fragment_poe_branch_enabled:
            poe_hidden = int(self.cfg.get("fragment_poe_hidden_dim", 192))
            poe_layers = int(self.cfg.get("fragment_poe_layers", 3))
            poe_heads = int(self.cfg.get("fragment_poe_num_heads", 6))
            self.fragment_side_denoiser = GraphTransformer(
                num_layers=poe_layers,
                input_dims={"X": atom_dim, "E": bond_dim},
                hidden_dim=poe_hidden,
                num_heads=poe_heads,
                output_dims={"X": atom_dim, "E": bond_dim},
                dropout=float(self.cfg.dropout),
                use_global_cond=True,
                backbone=str(self.cfg.get("backbone", "hybrid")),
                edge_input_residual=False,
                stable_film=True,
                spectrum_peak_cross_attention=False,
                spectrum_peak_presence_bias_enabled=False,
                extra_graph_features_enabled=bool(
                    self.cfg.get("extra_graph_features_enabled", True)
                ),
                fragment_cross_attn_top_layers=poe_layers,
                fragment_edge_bypass_enabled=True,
                fragment_elem_pair_prior_dim=bond_dim,
                fragment_film_enabled=False,
            )
            for parameter in self.fragment_side_denoiser.mlp_out_X.parameters():
                parameter.requires_grad_(False)
            # Independent side denoiser should actively read fragment tokens & M_elem from step 0
            with torch.no_grad():
                for layer in self.fragment_side_denoiser.layers:
                    if getattr(layer, "fragment_attention_gate", None) is not None:
                        layer.fragment_attention_gate.fill_(1.0)
                    if getattr(layer, "fragment_edge_gate", None) is not None:
                        layer.fragment_edge_gate.fill_(1.0)
            self.fragment_poe_token_proj = nn.Sequential(
                nn.Linear(hidden + 23 + 6 + 5, poe_hidden),
                nn.GELU(),
                nn.LayerNorm(poe_hidden),
                nn.Linear(poe_hidden, poe_hidden),
            )
            self.fragment_poe_global_proj = nn.Sequential(
                nn.Linear(poe_hidden + 8, poe_hidden),
                nn.GELU(),
                nn.LayerNorm(poe_hidden),
                nn.Linear(poe_hidden, poe_hidden),
            )
        else:
            self.fragment_side_denoiser = None
            self.fragment_poe_token_proj = None
            self.fragment_poe_global_proj = None
        # v16 Pure-Fragment Residual Denoiser on Frozen Stage 1:
        # Sees stopgrad(H_S1, p_S1) + E_t + Stage 2A (e_k, f_kj, M_elem, 8d struct stats),
        # outputs zero-init residual logit delta; anchored to 0 when F=empty so 100% of gain
        # comes strictly from Stage 2A fragment evidence while strictly beating Stage 1 L_base.
        self.fragment_res_denoiser_enabled = bool(
            self.cfg.get("fragment_res_denoiser_enabled", False)
        )
        if self.fragment_res_denoiser_enabled:
            res_hidden = int(self.cfg.get("fragment_res_hidden_dim", 256))
            res_layers = int(self.cfg.get("fragment_res_layers", 2))
            res_heads = int(self.cfg.get("fragment_res_num_heads", 8))
            self.fragment_res_denoiser = GraphTransformer(
                num_layers=res_layers,
                input_dims={"X": atom_dim + hidden, "E": 3 * bond_dim},
                hidden_dim=res_hidden,
                num_heads=res_heads,
                output_dims={"X": atom_dim, "E": bond_dim},
                dropout=float(self.cfg.dropout),
                use_global_cond=True,
                backbone=str(self.cfg.get("backbone", "hybrid")),
                edge_input_residual=False,
                stable_film=True,
                spectrum_peak_cross_attention=False,
                spectrum_peak_presence_bias_enabled=False,
                extra_graph_features_enabled=False,
                fragment_cross_attn_top_layers=res_layers,
                fragment_edge_bypass_enabled=True,
                fragment_elem_pair_prior_dim=bond_dim,
                fragment_film_enabled=False,
            )
            for parameter in self.fragment_res_denoiser.mlp_out_X.parameters():
                parameter.requires_grad_(False)
            # Zero-init final edge head so step 0 == exact Stage 1 bit-identically;
            # init fragment gates to 1.0 so residual layers read fragment evidence immediately.
            with torch.no_grad():
                last_e = self.fragment_res_denoiser.mlp_out_E.net[-1]
                nn.init.zeros_(last_e.weight)
                nn.init.zeros_(last_e.bias)
                for layer in self.fragment_res_denoiser.layers:
                    if getattr(layer, "fragment_attention_gate", None) is not None:
                        layer.fragment_attention_gate.fill_(1.0)
                    if getattr(layer, "fragment_edge_gate", None) is not None:
                        layer.fragment_edge_gate.fill_(1.0)
            if self.fragment_poe_token_proj is None:
                self.fragment_poe_token_proj = nn.Sequential(
                    nn.Linear(hidden + 23 + 6 + 5, res_hidden),
                    nn.GELU(),
                    nn.LayerNorm(res_hidden),
                    nn.Linear(res_hidden, res_hidden),
                )
            if self.fragment_poe_global_proj is None:
                self.fragment_poe_global_proj = nn.Sequential(
                    nn.Linear(res_hidden + 8, res_hidden),
                    nn.GELU(),
                    nn.LayerNorm(res_hidden),
                    nn.Linear(res_hidden, res_hidden),
                )
        else:
            self.fragment_res_denoiser = None
        # v18 Fragment-Supervised Parallel Guided Denoiser on Frozen Stage 1:
        # Full 6-layer GraphTransformer copy-initialized from frozen Stage 1 backbone,
        # augmented with Stage 2A fragment cross-attention + edge bypass + M_elem + FiLM
        # in ALL layers. Stage 1 backbone remains 100% frozen (L2 drift == 0.000000).
        self.fragment_guided_denoiser_enabled = bool(
            self.cfg.get("fragment_guided_denoiser_enabled", False)
        )
        if self.fragment_guided_denoiser_enabled:
            fg_layers = int(self.cfg.num_layers)
            fg_dropout = float(self.cfg.get("fragment_guided_dropout", self.cfg.dropout))
            self.fragment_guided_denoiser = GraphTransformer(
                num_layers=fg_layers,
                input_dims={"X": atom_dim, "E": bond_dim},
                hidden_dim=hidden,
                num_heads=int(self.cfg.num_heads),
                output_dims={"X": atom_dim, "E": bond_dim},
                dropout=fg_dropout,
                use_global_cond=True,
                backbone=str(self.cfg.get("backbone", "hybrid")),
                edge_input_residual=bool(self.cfg.get("edge_input_residual", False)),
                stable_film=bool(self.cfg.get("stable_film", False)),
                spectrum_peak_cross_attention=bool(
                    self.cfg.get("spectrum_peak_cross_attention", False)
                ),
                spectrum_peak_presence_bias_enabled=bool(
                    self.cfg.get("spectrum_peak_presence_bias_enabled", False)
                ),
                extra_graph_features_enabled=bool(
                    self.cfg.get("extra_graph_features_enabled", False)
                ),
                fragment_cross_attn_top_layers=fg_layers,
                fragment_edge_bypass_enabled=True,
                fragment_elem_pair_prior_dim=bond_dim,
                fragment_film_enabled=True,
            )
            for parameter in self.fragment_guided_denoiser.mlp_out_X.parameters():
                parameter.requires_grad_(False)
            if self.fragment_poe_token_proj is None:
                self.fragment_poe_token_proj = nn.Sequential(
                    nn.Linear(hidden + 23 + 6 + 5, hidden),
                    nn.GELU(),
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                )
            if self.fragment_poe_global_proj is None:
                self.fragment_poe_global_proj = nn.Sequential(
                    nn.Linear(hidden + 8, hidden),
                    nn.GELU(),
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                )
        else:
            self.fragment_guided_denoiser = None
        self.encoder_lora_rank = int(self.cfg.get("encoder_lora_rank", 0))
        self.encoder_lora_alpha = float(
            self.cfg.get("encoder_lora_alpha", max(2 * self.encoder_lora_rank, 1))
        )
        if self.encoder_lora_rank > 0:
            apply_lora_to_linear_layers(
                self.global_spectrum_encoder,
                rank=self.encoder_lora_rank,
                alpha=self.encoder_lora_alpha,
                target_suffixes=(
                    "qkv", "out", "mlp.net.0", "mlp.net.2",
                ),
            )
        self.denoiser_lora_rank = int(self.cfg.get("denoiser_lora_rank", 0))
        self.denoiser_lora_alpha = float(
            self.cfg.get("denoiser_lora_alpha", max(2 * self.denoiser_lora_rank, 1))
        )
        if self.denoiser_lora_rank > 0:
            apply_lora_to_linear_layers(
                self.backbone,
                rank=self.denoiser_lora_rank,
                alpha=self.denoiser_lora_alpha,
                target_suffixes=(
                    "qkv", "out", "edge_mlp.net.0", "edge_mlp.net.2",
                    "film.scale", "film.shift",
                ),
            )
        self.correction_trust_gate = None
        self.correction_trust_gate_size_coverage_enabled = bool(
            self.cfg.get("correction_trust_gate_size_coverage_enabled", False)
        )
        if self.correction_trust_gate_enabled:
            # Per-edge trust uses mapping, local-bond, candidate-margin, and
            # cross-peak consistency features. Cumulative support is excluded.
            # The optional count feature distinguishes one source peak from
            # repeated independent peak support without changing the residual MLP.
            # The optional size/coverage features let the gate attenuate unsupported
            # regions on large molecules (HA >= 19) where fragment ambiguity is high.
            # A zero final layer makes the multiplier exactly one at initialization,
            # so loading a trained cascade starts with identical correction logits.
            trust_feature_dim = (
                12
                + int(self.correction_trust_gate_peak_count_feature_enabled)
                + 2 * int(self.correction_trust_gate_size_coverage_enabled)
            )
            self.correction_trust_gate = nn.Sequential(
                nn.Linear(trust_feature_dim, 64), nn.GELU(), nn.LayerNorm(64),
                nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1),
            )
            nn.init.zeros_(self.correction_trust_gate[-1].weight)
            nn.init.zeros_(self.correction_trust_gate[-1].bias)
        self.fragment_peak_time_gate = None
        if self.fragment_peak_time_gate_enabled:
            # Preserve the original evidence scale at initialization. The gate
            # is evaluated for every reverse step, so different peaks can be
            # selected as the noisy parent graph becomes more informative.
            self.fragment_peak_time_gate = nn.Sequential(
                nn.Linear(hidden + 2, hidden), nn.GELU(), nn.LayerNorm(hidden),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.fragment_peak_time_gate[-1].weight)
            nn.init.zeros_(self.fragment_peak_time_gate[-1].bias)
        if self.ablation in CASCADE_MODES:
            # The first corrected prediction must equal the loaded base head.
            nn.init.zeros_(self.edge_corrector[-1].weight)
            nn.init.zeros_(self.edge_corrector[-1].bias)
        self.correction_row_chunk = max(1, int(self.cfg.get("correction_row_chunk", 16)))
        valence = {
            "C": 4.0, "N": 4.0, "O": 2.0, "S": 6.0, "P": 5.0,
            "F": 1.0, "Cl": 1.0, "Br": 1.0, "I": 1.0, "B": 3.0,
            "Si": 4.0, "Se": 6.0, "As": 5.0, "Ag": 2.0, "Au": 3.0,
            "Co": 6.0, "Cu": 4.0, "Fe": 6.0, "Pt": 6.0, "Sn": 4.0,
            "V": 5.0, "D": 1.0,
        }
        self.register_buffer("max_valence", torch.tensor(
            [valence.get(element, 4.0) for element in self.atom_types], dtype=torch.float32
        ))
        self.register_buffer("bond_order", torch.tensor(
            [0.0, 1.0, 2.0, 3.0, 1.5][:bond_dim], dtype=torch.float32
        ))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.get("freeze_spectrum_encoder", False):
            self.global_spectrum_encoder.eval()
        if self.cfg.get("freeze_fragment_relation_encoder", False):
            self.fragment_relation_encoder.eval()
        if self.cfg.get("freeze_edge_corrector", False):
            self.edge_corrector.eval()
        if (self.ablation in CASCADE_MODES
                and self.cfg.get("freeze_base_diffusion", True)):
            self.backbone.eval()
        if self.ablation == "cascade_masked":
            self.fragment_relation_encoder.eval()
        return self

    def copy_init_fragment_guided_from_backbone(self) -> int:
        """Copy-initialize v18 fragment_guided_denoiser from frozen Stage 1 backbone."""
        if self.fragment_guided_denoiser is None:
            return 0
        src_sd = self.backbone.state_dict()
        dst_sd = self.fragment_guided_denoiser.state_dict()
        copied = 0
        with torch.no_grad():
            for k, v in src_sd.items():
                if k in dst_sd and dst_sd[k].shape == v.shape:
                    dst_sd[k].copy_(v)
                    copied += 1
            gate_init = float(self.cfg.get("fragment_guided_gate_init", 0.05))
            for layer in self.fragment_guided_denoiser.layers:
                if getattr(layer, "fragment_attention_gate", None) is not None:
                    layer.fragment_attention_gate.fill_(gate_init)
                if getattr(layer, "fragment_edge_gate", None) is not None:
                    layer.fragment_edge_gate.fill_(gate_init)
            if getattr(self.fragment_guided_denoiser, "fragment_film_gate", None) is not None:
                self.fragment_guided_denoiser.fragment_film_gate.fill_(gate_init)
        return copied

    def encode_condition(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
        node_mask: torch.Tensor,
        conditions: dict | None = None,
        supervision: dict | None = None,
        skip_fragment_encoder: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Encode the fixed peak list and formula once for an entire reverse chain."""
        batch, peaks, _ = S.shape
        conditions = conditions or {}
        raw_formula = conditions.get("raw_formula", S.new_zeros(batch, 120))
        h_k, g_s = self.global_spectrum_encoder(S, peak_mask, raw_formula)
        if self.ablation in ("global_only", "cascade_masked") or skip_fragment_encoder:
            # Baselines and explicit oracle diagnostics must not decode local graphs.
            fragment_graph = {
                "relations": h_k.new_zeros(batch, peaks, peaks, 5),
                "evidence": h_k.new_zeros(batch, peaks, h_k.shape[-1]),
            }
        else:
            local_peak_indices = None
            if (
                supervision is not None
                and str(self.cfg_train.get("training_stage", "legacy"))
                == "fragment_pretrain"
                and bool(self.cfg.get("fragment_sparse_pretraining", False))
            ):
                candidate_mappings = supervision.get("candidate_mappings", [])
                metadata_batch = supervision.get("fragment_candidates", [])
                atom_counts = supervision.get("num_atoms", [])
                mapping_limit = max(
                    1, int(self.cfg.get("loss_max_mappings_per_candidate", 4))
                )
                max_local_nodes = int(self.cfg.get("fragment_local_nodes", 32))
                exclude_precursor = bool(
                    self.cfg.get("fragment_supervision_exclude_precursor", False)
                )

                def selected_mapping_indices(count: int) -> list[int]:
                    if count <= mapping_limit:
                        return list(range(count))
                    if mapping_limit == 1:
                        return [count // 2]
                    return [
                        round(i * (count - 1) / (mapping_limit - 1))
                        for i in range(mapping_limit)
                    ]

                local_peak_indices = []
                for sample_index, sample_peaks in enumerate(candidate_mappings):
                    sample_atom_count = (
                        int(atom_counts[sample_index])
                        if sample_index < len(atom_counts) else X.shape[1]
                    )
                    sample_metadata = (
                        metadata_batch[sample_index]
                        if sample_index < len(metadata_batch) else []
                    )
                    row = []
                    for peak_index, candidate_groups in enumerate(sample_peaks[:peaks]):
                        has_local_target = False
                        for candidate_index, mappings in enumerate(candidate_groups):
                            metadata = (
                                sample_metadata[peak_index][candidate_index]
                                if peak_index < len(sample_metadata)
                                and candidate_index < len(sample_metadata[peak_index])
                                else {}
                            )
                            if (
                                exclude_precursor
                                and metadata.get("candidate_role") == "precursor"
                            ):
                                continue
                            for mapping_index in selected_mapping_indices(len(mappings)):
                                mapping = mappings[mapping_index]
                                if (
                                    0 < len(mapping) <= max_local_nodes
                                    and min(mapping) >= 0
                                    and max(mapping) < sample_atom_count
                                ):
                                    has_local_target = True
                                    break
                            if has_local_target:
                                break
                        if has_local_target:
                            row.append(peak_index)
                    local_peak_indices.append(row)
            training_stage_now = str(self.cfg_train.get("training_stage", "legacy"))
            frozen_frag_forward = (
                (not self.training)
                or training_stage_now in ("fragment_poe_train", "fragment_res_train")
                or (
                    training_stage_now == "backbone_adapt"
                    and float(self.cfg.get("backbone_adapt_fragment_weight", 0.05)) <= 0.0
                )
                or (
                    training_stage_now == "corrector_train"
                    and bool(self.cfg.get("freeze_fragment_relation_encoder", False))
                )
            )
            early_topk_conf = 0
            early_topk_presence = 0
            if frozen_frag_forward and local_peak_indices is None and supervision is None:
                can_early_slice = True
                if self.fragment_backbone_adapter is not None:
                    if self.fragment_backbone_adapter.topk_peaks > 0:
                        early_topk_conf = int(self.fragment_backbone_adapter.topk_peaks)
                    else:
                        can_early_slice = False
                needs_proj = (
                    self.ablation not in ("global_only", "cascade_masked")
                    and not (
                        training_stage_now in ("backbone_adapt", "fragment_poe_train", "fragment_res_train")
                        and str(self.cfg.get("guidance", "structured")) == "none"
                    )
                )
                if needs_proj:
                    proj_topk = int(self.cfg.get("projection_topk_peaks", 0))
                    if proj_topk > 0:
                        early_topk_presence = proj_topk
                    else:
                        can_early_slice = False
                if not can_early_slice:
                    early_topk_conf = 0
                    early_topk_presence = 0
            if frozen_frag_forward and (
                training_stage_now in ("backbone_adapt", "fragment_poe_train", "fragment_res_train", "corrector_train")
                or not self.training
            ):
                with torch.no_grad():
                    fragment_graph = self.fragment_relation_encoder(
                        h_k.detach(), X, node_mask, peak_mask=peak_mask,
                        parent_formula_counts=conditions.get("formula_counts"),
                        use_relations=True,
                        local_peak_indices=None,
                        early_topk_conf=early_topk_conf,
                        early_topk_presence=early_topk_presence,
                        raw_peaks=S,
                    )
            else:
                fragment_graph = self.fragment_relation_encoder(
                    h_k, X, node_mask, peak_mask=peak_mask,
                    parent_formula_counts=conditions.get("formula_counts"),
                    use_relations=True,
                    local_peak_indices=local_peak_indices,
                    raw_peaks=S,
                )
        return {
            "h_k": h_k,
            "g_S": g_s,
            "peak_mask": peak_mask,
            "fragment_local": fragment_graph,
            "parent_formula_counts": (
                conditions.get("formula_counts") if conditions is not None else None
            ),
        }

    @staticmethod
    def _restore_sparse_fragment_peaks(
        compact: dict[str, torch.Tensor],
        full_local: dict[str, torch.Tensor],
        batch_size: int,
        peak_count: int,
        aggregate_projected_edges: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Scatter compact stage-2 local predictions into the full spectrum layout."""
        sample_index = compact["_sparse_batch_index"]
        peak_index = compact["_sparse_peak_index"]
        destination = sample_index * peak_count + peak_index
        compact_batch = int(sample_index.numel())
        full_context = {
            "relations", "sparse_relations", "relation_logits", "relational_peaks",
            "full_confidence", "full_peak_presence",
        }
        sample_context = {
            "node_evidence", "edge_evidence", "edge_support",
            "edge_negative_support", "edge_total_support",
            "edge_coverage_support",
        }
        result: dict[str, torch.Tensor] = {}
        for name, value in compact.items():
            if name.startswith("_sparse_"):
                continue
            if name in full_context or name == "peak_mask":
                result[name] = full_local[name]
            elif name in sample_context:
                if aggregate_projected_edges and name == "edge_evidence":
                    # map_to_parent normalizes by total support for signed
                    # evidence and by positive support for legacy evidence.
                    # edge_total_support equals edge_support in legacy mode.
                    support = compact["edge_total_support"].float()
                    numerator = value.float() * support
                    pooled_numerator = torch.zeros(
                        (batch_size, *numerator.shape[1:]), dtype=torch.float32,
                        device=value.device,
                    ).index_add(0, sample_index, numerator)
                    pooled_support = torch.zeros(
                        (batch_size, *support.shape[1:]), dtype=torch.float32,
                        device=value.device,
                    ).index_add(0, sample_index, support)
                    result[name] = pooled_numerator / pooled_support.clamp_min(1e-6)
                elif aggregate_projected_edges and name in (
                    "edge_support", "edge_negative_support", "edge_total_support",
                    "edge_coverage_support",
                ):
                    result[name] = value.new_zeros(
                        (batch_size, *value.shape[1:])
                    ).index_add(0, sample_index, value)
                else:
                    result[name] = value.new_zeros((batch_size, *value.shape[1:]))
            elif (
                isinstance(value, torch.Tensor)
                and value.ndim >= 2
                and value.shape[0] == compact_batch
                and value.shape[1] == 1
            ):
                flat_output = value.new_zeros(
                    (batch_size * peak_count, *value.shape[2:])
                ).index_copy(0, destination, value[:, 0])
                result[name] = flat_output.reshape(
                    batch_size, peak_count, *value.shape[2:]
                )
            else:
                result[name] = value
        return result

    def _correct_edge_distribution(
        self,
        base_logits: torch.Tensor,
        parent_nodes: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        fragment: dict[str, torch.Tensor],
        bypass_correction: bool = False,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor,
    ]:
        batch, n, _, de = base_logits.shape
        base_log_probs = F.log_softmax(base_logits.float(), dim=-1)
        global_only = self.ablation == "global_only"
        # Keep the old global_valence_projection key working for saved configs.
        base_valence_projection = bool(
            self.cfg.get("base_valence_projection", False)
            or self.cfg.get("global_valence_projection", False)
        )
        no_guidance = str(self.cfg.get("guidance", "structured")) == "none"
        if (global_only or no_guidance) and not base_valence_projection:
            probabilities = base_log_probs.exp()
            zero = parent_nodes.sum() * 0.0
            return (
                base_logits, probabilities, zero, probabilities,
                probabilities.new_ones(batch, n, n),
                torch.zeros_like(base_logits, dtype=torch.float32),
            )

        valid = node_mask[:, :, None] & node_mask[:, None, :]
        valid = valid & ~torch.eye(n, device=node_mask.device, dtype=torch.bool)

        def masked_probabilities(logits: torch.Tensor) -> torch.Tensor:
            probabilities = F.softmax(logits.float(), dim=-1)
            probabilities = probabilities * valid.unsqueeze(-1)
            no_bond = probabilities[..., :1] + (
                ~valid
            ).to(probabilities.dtype).unsqueeze(-1)
            probabilities = torch.cat(
                [no_bond, probabilities[..., 1:]], dim=-1
            )
            return probabilities

        def project_valence(
            reference_log_probs: torch.Tensor,
            atom_types: torch.Tensor,
            weight: float,
            iterations: int,
            atom_logits: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            max_valence = (
                atom_types.float() * self.max_valence.view(1, 1, -1)
            ).sum(-1)
            orders = self.bond_order.view(1, 1, 1, de)
            projected_logits = reference_log_probs
            for _ in range(iterations):
                probabilities = masked_probabilities(projected_logits)
                expected_valence = (probabilities * orders).sum(-1).sum(-1)
                excess = F.relu(expected_valence - max_valence)
                pair_penalty = (
                    excess.unsqueeze(-1) + excess.unsqueeze(-2)
                ).unsqueeze(-1) * orders
                projected_logits = atom_logits - weight * pair_penalty
            probabilities = masked_probabilities(projected_logits)
            probabilities = (probabilities + probabilities.transpose(1, 2)) / 2
            probabilities = probabilities / probabilities.sum(
                -1, keepdim=True
            ).clamp_min(1e-8)
            return probabilities.clamp_min(1e-8).log(), probabilities

        # Base36 uses a differentiable valence prior at inference. The cascade
        # must start from that same projected distribution; otherwise a
        # zero-initialized corrector still changes the loaded Base model.
        if base_valence_projection:
            base_reference_log_probs, base_probs = project_valence(
                base_log_probs,
                fragment["parent_atom_types"],
                float(self.cfg.get("base_valence_projection_weight", 0.1)),
                max(1, int(self.cfg.get("base_valence_projection_iterations", 3))),
                base_log_probs,
            )
        else:
            base_probs = masked_probabilities(base_log_probs)
            base_reference_log_probs = base_probs.clamp_min(1e-8).log()

        explicit_positive_correction = torch.zeros_like(
            base_logits, dtype=torch.float32
        )

        if global_only or no_guidance or bypass_correction:
            return (
                base_reference_log_probs,
                base_probs,
                parent_nodes.sum() * 0.0,
                base_probs,
                base_probs.new_ones(batch, n, n),
                explicit_positive_correction,
            )

        evidence = fragment["edge_evidence"].float()
        signed_evidence = bool(self.cfg.get("signed_fragment_evidence_enabled", False))
        positive_support = fragment["edge_support"].float().clamp_min(0)
        negative_support = fragment.get(
            "edge_negative_support", torch.zeros_like(positive_support)
        ).float().clamp_min(0)
        total_support = fragment.get(
            "edge_total_support", positive_support + negative_support
        ).float().clamp_min(0)
        if signed_evidence:
            support = torch.log1p(positive_support) - torch.log1p(negative_support)
        else:
            support = torch.log1p(positive_support)
        membership = fragment["parent_membership"].float().clamp(0, 1)
        boundary = fragment["parent_boundary"].float().clamp(0, 1)
        cross_boundary = (
            boundary.unsqueeze(2) * (1 - membership.unsqueeze(1))
            + boundary.unsqueeze(1) * (1 - membership.unsqueeze(2))
        ).clamp(0, 1)
        delta = base_logits.new_zeros(batch, n, n, de, dtype=torch.float32)
        edge_hidden = (
            base_logits.new_zeros(batch, n, n, parent_nodes.shape[-1], dtype=torch.float32)
            if (not global_only and self.edge_corrector_relational is not None)
            else None
        )
        time_feature = t.float().view(batch, 1, 1, 1).expand(-1, 1, n, 1)
        if not global_only:
            for start in range(0, n, self.correction_row_chunk):
                stop = min(n, start + self.correction_row_chunk)
                node_i = parent_nodes[:, start:stop, None, :].expand(-1, -1, n, -1)
                node_j = parent_nodes[:, None, :, :].expand(-1, stop - start, -1, -1)
                evidence_i = fragment["node_evidence"][:, start:stop, None, :].expand(-1, -1, n, -1)
                evidence_j = fragment["node_evidence"][:, None, :, :].expand(-1, stop - start, -1, -1)
                time_chunk = time_feature.expand(-1, stop - start, -1, -1)
                features = torch.cat([
                    base_log_probs[:, start:stop], evidence[:, start:stop],
                    node_i, node_j, evidence_i, evidence_j, support[:, start:stop],
                    cross_boundary[:, start:stop].unsqueeze(-1), time_chunk,
                ], -1)
                if edge_hidden is not None:
                    h_chunk = self.edge_corrector[:-1](features)
                    edge_hidden[:, start:stop] = h_chunk
                    delta[:, start:stop] = self.edge_corrector[-1](h_chunk)
                else:
                    delta[:, start:stop] = self.edge_corrector(features)
            if edge_hidden is not None:
                orders = self.bond_order.view(1, 1, 1, de).to(base_probs.dtype)
                atom_limits = (
                    fragment["parent_atom_types"].float()
                    * self.max_valence.view(1, 1, -1)
                ).sum(-1) * node_mask.float()
                base_expected_valence = (base_probs * orders).sum(-1).sum(-1) * node_mask.float()
                valence_headroom = ((atom_limits - base_expected_valence) / 4.0).clamp(-2.0, 2.0)
                chem_state = None
                if getattr(self.edge_corrector_relational, "chem_state_enabled", False):
                    # 5-dim symmetric differentiable chemical-state conditioning:
                    # [delta_B_global, 0.5*(dv_i+dv_j), |dv_i-dv_j|,
                    #  0.5*(a_{i\j}+a_{j\i}), |a_{i\j}-a_{j\i}|]
                    parent_fc = fragment.get("parent_formula_counts")
                    if parent_fc is not None and parent_fc.shape[-1] >= 1:
                        h_target = parent_fc[:, -1].float().clamp_min(0)
                        b_target = 0.5 * (atom_limits.sum(dim=-1) - h_target)
                        b_current = 0.5 * base_expected_valence.sum(dim=-1)
                        delta_b = ((b_target - b_current) / 4.0).clamp(-2.0, 2.0)
                        delta_b_pair = delta_b.view(batch, 1, 1).expand(batch, n, n)
                    else:
                        delta_b_pair = base_probs.new_zeros(batch, n, n)
                    dv_sum = 0.5 * (valence_headroom[:, :, None] + valence_headroom[:, None, :])
                    dv_diff = (valence_headroom[:, :, None] - valence_headroom[:, None, :]).abs()
                    if de >= 5:
                        arom_p = base_probs[..., 4].float() * valid.float()
                        arom_deg = arom_p.sum(dim=-1)  # (B, N)
                        # Other-neighbor aromatic degree excluding pair (i, j) itself:
                        # 0 for stray non-ring aromatic edge, ~1 for broken/intact aromatic ring!
                        a_i_excl_j = (arom_deg[:, :, None] - arom_p).clamp(0.0, 4.0) / 2.0
                        a_j_excl_i = (arom_deg[:, None, :] - arom_p).clamp(0.0, 4.0) / 2.0
                    else:
                        # 4-class Kekulized mode: other-neighbor double-bond degree
                        # captures conjugated/Kekule aromatic rings & missing double bonds.
                        dbl_p = base_probs[..., 2].float() * valid.float()
                        dbl_deg = dbl_p.sum(dim=-1)
                        a_i_excl_j = (dbl_deg[:, :, None] - dbl_p).clamp(0.0, 4.0) / 2.0
                        a_j_excl_i = (dbl_deg[:, None, :] - dbl_p).clamp(0.0, 4.0) / 2.0
                    arom_sum = 0.5 * (a_i_excl_j + a_j_excl_i)
                    arom_diff = (a_i_excl_j - a_j_excl_i).abs()
                    cs_list = [delta_b_pair, dv_sum, dv_diff, arom_sum, arom_diff]
                    cs_dim = int(getattr(self.edge_corrector_relational, "chem_state_dim", 5))
                    if cs_dim >= 7:
                        # Dim 5: soft 3-membered weird-ring indicator (A^2)_{ij} * A_{ij}
                        a_bond = base_probs[..., 1:].float().sum(dim=-1) * valid.float()
                        a2_bond = torch.bmm(a_bond, a_bond)
                        tri_edge = (a2_bond * a_bond).clamp(0.0, 2.0) / 2.0
                        # Dim 6: explicit dangling aromatic-ring endpoint pair (5-class),
                        # or 6-membered ring-closure path signal log1p((A^5)_{ij})/3 (4-class).
                        if de >= 5:
                            dangling_i = ((arom_deg > 0.4) & (arom_deg < 1.5)).float() * node_mask.float()
                            dangling_pair = 0.5 * (dangling_i[:, :, None] + dangling_i[:, None, :])
                        else:
                            a3_bond = torch.bmm(a2_bond, a_bond)
                            a5_bond = torch.bmm(a3_bond, a2_bond)
                            dangling_pair = (
                                torch.log1p(a5_bond.clamp_min(0.0)) / 3.0
                            ).clamp(0.0, 2.0) * valid.float()
                        cs_list.extend([tri_edge, dangling_pair])
                    chem_state = torch.stack(cs_list, dim=-1)
                delta = delta + self.edge_corrector_relational(
                    edge_hidden,
                    base_probs,
                    positive_support,
                    negative_support,
                    valence_headroom,
                    node_mask,
                    chem_state=chem_state,
                )
        delta = (delta + delta.transpose(1, 2)) / 2
        trust_scale = base_probs.new_ones(batch, n, n)
        if self.correction_trust_gate is not None:
            # Conditional bond-type distribution from the fragment projection.
            bond_evidence = evidence[..., 1:].clamp_min(0)
            bond_mass = bond_evidence.sum(-1, keepdim=True)
            bond_types = bond_evidence / bond_mass.clamp_min(1e-8)
            evidence_entropy = -(
                bond_types * bond_types.clamp_min(1e-8).log()
            ).sum(-1) / math.log(max(de - 1, 2))
            evidence_entropy = torch.where(
                bond_mass.squeeze(-1) > 0, evidence_entropy, torch.zeros_like(evidence_entropy)
            ).clamp(0, 1)
            evidence_max = bond_types.max(-1).values

            # Parent-level uncertainty is the contribution-weighted entropy of
            # each local atom's soft top-k mapping distribution.
            mapping_weights = fragment.get("mapping_weights")
            mapping_indices = fragment.get("mapping_indices")
            local_active = fragment.get("local_active")
            if (mapping_weights is not None and mapping_indices is not None
                    and local_active is not None):
                weights = mapping_weights.float().clamp_min(0)
                topk = weights.shape[-1]
                row_mass = weights.sum(-1, keepdim=True).clamp(0, 1)
                conditional_weights = weights / row_mass.clamp_min(1e-8)
                if topk > 1:
                    conditional_entropy = -(
                        conditional_weights
                        * conditional_weights.clamp_min(1e-8).log()
                    ).sum(-1) / math.log(topk)
                else:
                    conditional_entropy = weights.new_zeros(weights.shape[:-1])
                # Missing mass is the explicit unmatched/dustbin probability.
                # Treat it as uncertainty instead of applying entropy to a
                # sub-stochastic vector as though it were a probability row.
                local_entropy = (
                    1.0 - row_mass.squeeze(-1)
                    * (1.0 - conditional_entropy)
                ).clamp(0, 1)
                peak_mask = fragment.get("peak_mask")
                if peak_mask is None:
                    peak_mask = torch.ones_like(fragment["choice"], dtype=torch.bool)
                slot_weight = (
                    fragment["choice"].float().exp()
                    * fragment["confidence"].float()
                    * peak_mask.unsqueeze(-1)
                )
                contribution = (
                    slot_weight.unsqueeze(-1)
                    * local_active.float()
                ).unsqueeze(-1) * weights
                flat_indices = mapping_indices.reshape(batch, -1)
                parent_weight = weights.new_zeros(batch, n)
                parent_entropy = weights.new_zeros(batch, n)
                parent_weight.scatter_add_(1, flat_indices, contribution.reshape(batch, -1))
                parent_entropy.scatter_add_(
                    1, flat_indices,
                    (contribution * local_entropy.unsqueeze(-1)).reshape(batch, -1),
                )
                parent_entropy = parent_entropy / parent_weight.clamp_min(1e-8)
                mapping_uncertainty = 0.5 * (
                    parent_entropy[:, :, None] + parent_entropy[:, None, :]
                )
            else:
                mapping_uncertainty = base_probs.new_zeros(batch, n, n)

            base_entropy = -(
                base_probs.clamp_min(1e-8) * base_probs.clamp_min(1e-8).log()
            ).sum(-1) / math.log(max(de, 2))
            if signed_evidence:
                presence = positive_support / total_support.clamp_min(1e-8)
            else:
                presence = (-torch.expm1(-positive_support)).clamp(0, 1)
            fragment_probs = torch.cat(
                [(1 - presence), presence * bond_types], dim=-1
            ).clamp_min(1e-8)
            midpoint = 0.5 * (base_probs.clamp_min(1e-8) + fragment_probs)
            js_divergence = 0.5 * (
                base_probs.clamp_min(1e-8)
                * (base_probs.clamp_min(1e-8).log() - midpoint.log())
            ).sum(-1) + 0.5 * (
                fragment_probs * (fragment_probs.log() - midpoint.log())
            ).sum(-1)
            js_divergence = (js_divergence / math.log(2.0)).clamp(0, 1)
            mapping_confidence = fragment.get(
                "edge_mapping_confidence", torch.zeros_like(support)
            ).float().squeeze(-1).clamp(0, 1)
            local_bond_presence_confidence = fragment.get(
                "edge_local_bond_presence_confidence", torch.zeros_like(support)
            ).float().squeeze(-1).clamp(0, 1)
            local_bond_confidence = fragment.get(
                "edge_local_bond_confidence", torch.zeros_like(support)
            ).float().squeeze(-1).clamp(0, 1)
            candidate_margin = fragment.get(
                "edge_candidate_margin", torch.zeros_like(support)
            ).float().squeeze(-1).clamp(0, 1)
            cross_peak_consistency = fragment.get(
                "edge_cross_peak_consistency", torch.zeros_like(support)
            ).float().squeeze(-1).clamp(0, 1)
            gate_feature_values = [
                t.float().view(batch, 1, 1).expand(-1, n, n),
                local_bond_presence_confidence,
                cross_boundary,
                evidence_entropy,
                evidence_max,
                base_entropy,
                js_divergence,
                mapping_uncertainty,
                mapping_confidence,
                local_bond_confidence,
                candidate_margin,
                cross_peak_consistency,
            ]
            if self.correction_trust_gate_peak_count_feature_enabled:
                independent_peak_count = fragment.get(
                    "edge_independent_peak_count", torch.zeros_like(support)
                ).float().squeeze(-1).clamp_min(0)
                full_peak_count = fragment.get("_full_peak_count")
                if full_peak_count is not None:
                    peak_count_denominator = full_peak_count.float().clamp_min(1)
                else:
                    peak_mask = fragment.get("peak_mask")
                    if peak_mask is None:
                        peak_count_denominator = independent_peak_count.new_ones(batch)
                    else:
                        peak_count_denominator = peak_mask.bool().sum(-1).float().clamp_min(1)
                independent_peak_feature = (
                    torch.log1p(independent_peak_count)
                    / torch.log1p(peak_count_denominator).view(batch, 1, 1).clamp_min(1e-8)
                ).clamp(0, 1)
                gate_feature_values.append(independent_peak_feature)
            if self.correction_trust_gate_size_coverage_enabled:
                mol_size_feat = (
                    torch.log(node_mask.float().sum(dim=-1).clamp_min(1.0)) / math.log(40.0)
                ).clamp(0.0, 1.5).view(batch, 1, 1).expand(-1, n, n)
                endpoint_cov_feat = 0.5 * (membership.unsqueeze(2) + membership.unsqueeze(1))
                gate_feature_values.append(mol_size_feat)
                gate_feature_values.append(endpoint_cov_feat)
            gate_features = torch.stack(gate_feature_values, dim=-1)
            gate_logits = self.correction_trust_gate(gate_features).squeeze(-1)
            gate_logits = 0.5 * (gate_logits + gate_logits.transpose(1, 2))
            trust_scale = 2.0 * torch.sigmoid(gate_logits)
            if bool(self.cfg.get("correction_confident_edge_anchor", False)):
                conf_thresh = float(self.cfg.get("correction_confident_edge_threshold", 0.92))
                anchor_floor = float(self.cfg.get("correction_confident_edge_floor", 0.15))
                p_max = base_probs.max(dim=-1).values
                base_conf = torch.sigmoid((p_max - conf_thresh) / 0.02)
                orders_a = self.bond_order.view(1, 1, 1, de).to(base_probs.dtype)
                atom_lim_a = (
                    fragment["parent_atom_types"].float()
                    * self.max_valence.view(1, 1, -1)
                ).sum(-1) * node_mask.float()
                base_val_a = (base_probs * orders_a).sum(-1).sum(-1) * node_mask.float()
                val_hr_a = ((atom_lim_a - base_val_a) / 4.0).clamp(-2.0, 2.0)
                v_anom = torch.maximum(val_hr_a[:, :, None].abs(), val_hr_a[:, None, :].abs())
                chem_ok = torch.sigmoid((0.25 - v_anom) / 0.05)
                frag_strong = (1.0 - torch.exp(-total_support.squeeze(-1).clamp_min(0))) * js_divergence
                no_frag_contra = torch.sigmoid((0.20 - frag_strong) / 0.05)
                lock_prob = base_conf * chem_ok * no_frag_contra
                lock_prob = 0.5 * (lock_prob + lock_prob.transpose(1, 2))
                trust_scale = trust_scale * (1.0 - (1.0 - anchor_floor) * lock_prob)
            delta = delta * trust_scale.unsqueeze(-1)
        selective = "none" if global_only else str(
            self.cfg.get("selective_fragment_guidance", "none")
        )
        supported = None
        if selective == "ranked_valence":
            # Spend the positive-bond correction budget on the strongest
            # projected pairs. Negative bond-odds corrections remain available.
            ratio = float(self.cfg.get("ranked_support_ratio", 1.0))
            retain = float(self.cfg.get("ranked_positive_retain", 0.0))
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError("ranked_support_ratio 必须是有限正数")
            if not math.isfinite(retain) or not 0 <= retain <= 1:
                raise ValueError("ranked_positive_retain 必须在 0..1")
            upper = torch.triu(torch.ones(n, n, dtype=torch.bool, device=node_mask.device), diagonal=1)
            valid = node_mask[:, :, None] & node_mask[:, None, :] & upper
            scores = fragment["edge_support"].float().squeeze(-1)
            expected = ((1 - base_log_probs.exp()[..., 0]) * valid).sum((1, 2))
            selected = torch.zeros_like(valid)
            for row in range(batch):
                eligible = valid[row] & (scores[row] > 0)
                count = min(int(eligible.sum()), max(1, round(float(expected[row]) * ratio)))
                if count:
                    ranked = scores[row].masked_fill(~eligible, -1).flatten().topk(count).indices
                    selected[row].view(-1)[ranked] = True
            supported = (selected | selected.transpose(1, 2)).unsqueeze(-1)
            delta0 = delta[..., :1]
            bond_odds = delta[..., 1:] - delta0
            positive_scale = retain + (1 - retain) * supported.to(delta.dtype)
            delta = torch.cat([delta0, delta0 + bond_odds.clamp_max(0)
                               + positive_scale * bond_odds.clamp_min(0)], dim=-1)
        elif selective != "none":
            # Only projected local edges may receive a learned correction.
            supported_mass = total_support if signed_evidence else positive_support
            supported = supported_mass > 0
            delta = delta * supported.to(delta.dtype)
        if (self.correction_trust_gate is None
                and bool(self.cfg.get("fragment_support_gate_enabled", True))
                and str(self.cfg.get("correction_fusion", "logit")) != "evidence"):
            # A continuous Poisson-union gate suppresses unsupported residuals
            # while retaining a gradient at zero support. Do not use a detached
            # threshold here: an unprojected true edge must be able to gain mass.
            raw_support = total_support if signed_evidence else positive_support
            raw_support = raw_support.clamp_min(0)
            reliability_gate = (-torch.expm1(-raw_support)).clamp(0, 1)
            delta = delta * reliability_gate
        strength = float(self.cfg.get("lambda0", 1.0)) * (1 - t.float()).clamp(0, 1).pow(
            float(self.cfg.get("gamma", 2.0))
        )
        corrector_scale = fragment.get("_corrector_scale")
        if corrector_scale is not None:
            strength = strength * corrector_scale.to(device=strength.device, dtype=strength.dtype)
        if bool(self.cfg.get("correction_time_gate_enabled", False)):
            center = float(self.cfg.get("correction_time_gate_center", 0.2))
            width = float(self.cfg.get("correction_time_gate_width", 0.05))
            if not math.isfinite(center) or not 0.0 <= center <= 1.0:
                raise ValueError("correction_time_gate_center 必须在 [0, 1] 内")
            if not math.isfinite(width) or width <= 0.0:
                raise ValueError("correction_time_gate_width 必须是有限正数")
            time_gate = torch.exp(-0.5 * ((t.float() - center) / width).square())
            strength = strength * time_gate
        if bool(self.cfg.get("correction_low_noise_window_enabled", False)):
            cutoff = float(self.cfg.get("correction_cutoff_t", 0.30))
            width = float(self.cfg.get("correction_cutoff_width", 0.04))
            if not math.isfinite(cutoff) or not 0.0 <= cutoff <= 1.0:
                raise ValueError("correction_cutoff_t 必须在 [0, 1] 内")
            if not math.isfinite(width) or width <= 0.0:
                raise ValueError("correction_cutoff_width 必须是有限正数")
            low_noise_gate = torch.sigmoid((cutoff - t.float()) / width)
            strength = strength * low_noise_gate
        if global_only:
            strength = torch.zeros_like(strength)
        fusion = str(self.cfg.get("correction_fusion", "logit"))
        if fusion == "evidence":
            if signed_evidence:
                presence = positive_support / total_support.clamp_min(1e-8)
            else:
                presence = torch.expm1(-positive_support).neg().clamp(0, 1)
            bond_types = evidence[..., 1:]
            bond_types = bond_types / bond_types.sum(
                -1, keepdim=True
            ).clamp_min(1e-8)
            fragment_probs = torch.cat(
                [(1 - presence), presence * bond_types], dim=-1
            )
            # Signed trust: positive values move toward fragment evidence,
            # negative values suppress unreliable evidence. Zero is exactly the
            # frozen base prediction and has a non-zero initial gradient.
            gate = torch.tanh(delta[..., :1])
            correction_alpha = (
                strength[:, None, None, None] * gate * presence
            ).clamp(-1, 1)
            if supported is not None:
                correction_alpha = correction_alpha * supported.to(
                    correction_alpha.dtype
                )
            corrected_probabilities = (
                (1 - correction_alpha) * base_probs
                + correction_alpha * fragment_probs
            ).clamp_min(0)
            corrected_probabilities = corrected_probabilities / (
                corrected_probabilities.sum(-1, keepdim=True).clamp_min(1e-8)
            )
            corrected_logits = corrected_probabilities.clamp_min(1e-8).log()
        else:
            corrected_logits = (
                base_reference_log_probs
                + strength[:, None, None, None] * delta
            )
        if selective in ("support_valence", "ranked_valence"):
            # Penalize only the additional expected valence excess caused by
            # the correction. Existing excess in the frozen base is unchanged.
            orders = self.bond_order.view(1, 1, 1, de)
            atom_limits = (fragment["parent_atom_types"].float() *
                           self.max_valence.view(1, 1, -1)).sum(-1)
            base_excess = (base_probs * orders).sum(-1).sum(-1)
            base_excess = (base_excess - atom_limits).clamp_min(0)
            penalty_weight = (float(self.cfg.get("ranked_valence_weight", 1.0))
                              if selective == "ranked_valence" else 1.0)
            if not math.isfinite(penalty_weight) or penalty_weight < 0:
                raise ValueError("ranked_valence_weight 必须是有限非负数")
            for _ in range(2):
                current = (F.softmax(corrected_logits, -1) * orders).sum(-1).sum(-1)
                added_excess = ((current - atom_limits).clamp_min(0) - base_excess).clamp_min(0)
                pair_penalty = (added_excess.unsqueeze(2) + added_excess.unsqueeze(1))
                corrected_logits = (base_reference_log_probs
                                    + strength[:, None, None, None] * delta
                                    - penalty_weight * pair_penalty.unsqueeze(-1) * orders * supported)

        if bool(self.cfg.get(
                "explicit_positive_fragment_guidance_enabled", False)):
            positive_weight = float(self.cfg.get(
                "explicit_positive_fragment_guidance_weight", 1.0
            ))
            min_t = float(self.cfg.get(
                "explicit_positive_fragment_guidance_min_t", 0.1
            ))
            max_t = float(self.cfg.get(
                "explicit_positive_fragment_guidance_max_t", 0.7
            ))
            min_presence = float(self.cfg.get(
                "explicit_positive_fragment_guidance_min_presence", 0.5
            ))
            min_peak_support = float(self.cfg.get(
                "explicit_positive_fragment_guidance_min_peak_support", 0.5
            ))
            if not math.isfinite(positive_weight) or positive_weight < 0:
                raise ValueError(
                    "explicit_positive_fragment_guidance_weight 必须是有限非负数"
                )
            if (not math.isfinite(min_t) or not math.isfinite(max_t)
                    or min_t < 0 or max_t > 1 or min_t >= max_t):
                raise ValueError(
                    "explicit_positive_fragment_guidance 时间范围必须满足 0 <= min_t < max_t <= 1"
                )
            if (not math.isfinite(min_presence)
                    or not 0 <= min_presence < 1):
                raise ValueError(
                    "explicit_positive_fragment_guidance_min_presence 必须在 [0, 1)"
                )
            if (not math.isfinite(min_peak_support)
                    or not 0 <= min_peak_support <= 1):
                raise ValueError(
                    "explicit_positive_fragment_guidance_min_peak_support 必须在 [0, 1]"
                )
            if bool(self.cfg.get("signed_fragment_evidence_enabled", False)):
                raise ValueError(
                    "显式正向碎片修正筛选必须关闭 signed_fragment_evidence_enabled"
                )

            positive_type_mass = evidence[..., 1:].sum(-1, keepdim=True)
            positive_type_probs = evidence[..., 1:] / positive_type_mass.clamp_min(1e-8)
            positive_type_prior = self.marginals[1:].float().clamp_min(1e-8)
            positive_type_prior = positive_type_prior / positive_type_prior.sum().clamp_min(1e-8)
            type_log_likelihood_ratio = (
                positive_type_probs.clamp_min(1e-8).log()
                - positive_type_prior.view(1, 1, 1, -1).log()
            )

            mapping_confidence = fragment.get(
                "edge_mapping_confidence", torch.zeros_like(positive_support)
            ).float().squeeze(-1).clamp(0, 1)
            presence_confidence = fragment.get(
                "edge_local_bond_presence_confidence", torch.zeros_like(positive_support)
            ).float().squeeze(-1).clamp(0, 1)
            joint_bond_confidence = fragment.get(
                "edge_local_bond_confidence", torch.zeros_like(positive_support)
            ).float().squeeze(-1).clamp(0, 1)
            peak_support = fragment.get(
                "edge_supporting_peak_count", torch.zeros_like(positive_support)
            ).float().squeeze(-1).clamp(0, 1)
            peak_consistency = fragment.get(
                "edge_cross_peak_consistency", torch.zeros_like(positive_support)
            ).float().squeeze(-1).clamp(0, 1)

            base_uncertainty = (1 - base_probs.max(-1).values).clamp(0, 1)
            reliability = (
                mapping_confidence
                * torch.sqrt((presence_confidence * joint_bond_confidence).clamp_min(0))
                * peak_support
                * (0.5 + 0.5 * peak_consistency)
                * base_uncertainty
            )
            supported_positive = (
                (positive_support.squeeze(-1) > 0)
                & (positive_type_mass.squeeze(-1) > 1e-8)
                & (presence_confidence >= min_presence)
                & (peak_support >= min_peak_support)
                & valid
            )
            time_active = (
                (t.float() >= min_t) & (t.float() <= max_t)
            ).view(batch, 1, 1)
            positive_presence_log_odds = torch.logit(
                presence_confidence.clamp(min=1e-4, max=1 - 1e-6)
            )
            positive_log_likelihood_ratio = torch.cat((
                torch.zeros_like(positive_presence_log_odds).unsqueeze(-1),
                type_log_likelihood_ratio
                + positive_presence_log_odds.unsqueeze(-1),
            ), dim=-1)
            explicit_positive_correction = (
                positive_weight
                * time_active.unsqueeze(-1).to(base_logits.dtype)
                * supported_positive.unsqueeze(-1).to(base_logits.dtype)
                * reliability.unsqueeze(-1)
                * positive_log_likelihood_ratio
            )
            explicit_positive_correction = 0.5 * (
                explicit_positive_correction
                + explicit_positive_correction.transpose(1, 2)
            )
            corrected_logits = corrected_logits + explicit_positive_correction

        project_corrected_valence = (
            self.ablation in CASCADE_MODES
            and bool(self.cfg.get("cascade_valence_projection", False))
        )
        if not project_corrected_valence:
            probabilities = masked_probabilities(corrected_logits)
            probabilities = (probabilities + probabilities.transpose(1, 2)) / 2
            probabilities = probabilities / probabilities.sum(
                -1, keepdim=True
            ).clamp_min(1e-8)
            return (
                probabilities.clamp_min(1e-8).log(),
                probabilities,
                delta,
                base_probs,
                trust_scale,
                explicit_positive_correction,
            )

        # Couple edge marginals through iterative soft valence projection.
        reference_log_probs = corrected_logits
        valence_weight = float(
            self.cfg.get("fragment_valence_weight", 0.1)
        )
        projection_iterations = max(
            1, int(self.cfg.get("correction_iterations", 3))
        )
        orders = self.bond_order.view(1, 1, 1, de)
        max_valence = (
            fragment["parent_atom_types"].float()
            * self.max_valence.view(1, 1, -1)
        ).sum(-1)
        for _ in range(projection_iterations):
            probabilities = masked_probabilities(corrected_logits)
            expected_valence = (probabilities * orders).sum(-1).sum(-1)
            excess = F.relu(expected_valence - max_valence)
            pair_penalty = (
                excess.unsqueeze(-1) + excess.unsqueeze(-2)
            ).unsqueeze(-1) * orders
            corrected_logits = (
                reference_log_probs - valence_weight * pair_penalty
            )

        probabilities = masked_probabilities(corrected_logits)
        probabilities = (probabilities + probabilities.transpose(1, 2)) / 2
        probabilities = probabilities / probabilities.sum(
            -1, keepdim=True
        ).clamp_min(1e-8)
        corrected_logits = probabilities.clamp_min(1e-8).log()
        return (
            corrected_logits, probabilities, delta, base_probs, trust_scale,
            explicit_positive_correction,
        )

    def denoise(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        encoded: dict[str, torch.Tensor],
        fragment_override: dict[str, torch.Tensor] | None = None,
        unconditional: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Project fragment evidence and correct edges; optional validation oracle override."""
        local = encoded["fragment_local"]
        global_cond = encoded["g_S"]
        spectrum_peaks = encoded["h_k"]
        peak_mask_eff = encoded["peak_mask"]
        global_topology_pred = None
        cfg_drop_mask = None
        if unconditional:
            global_cond = torch.zeros_like(global_cond)
            spectrum_peaks = torch.zeros_like(spectrum_peaks)
            peak_mask_eff = torch.zeros_like(peak_mask_eff)
        else:
            adapter_scale = encoded.get("_adapter_scale") if not self.training else None
            if (
                not self.global_topology_after_adapter
                and self.global_topology_head is not None
                and fragment_override is None
            ):
                g_topo_out, global_topology_pred = self.global_topology_head(global_cond)
                if adapter_scale is not None:
                    global_cond = global_cond + adapter_scale.to(dtype=global_cond.dtype).view(-1, 1) * (g_topo_out - global_cond)
                else:
                    global_cond = g_topo_out
            if (
                self.fragment_backbone_adapter is not None
                and fragment_override is None
                and self.ablation not in ("global_only", "cascade_masked")
                and "evidence" in local
                and "confidence" in local
            ):
                adapter_cache = encoded.get("_eval_adapter_cache") if not self.training else None
                if adapter_cache is not None and adapter_cache[0].shape[0] == global_cond.shape[0]:
                    g_delta_base, p_delta_base = adapter_cache
                    alpha_t = self.fragment_backbone_adapter.time_gate(t, g_delta_base.dtype)
                    if isinstance(alpha_t, torch.Tensor):
                        g_delta = g_delta_base * alpha_t.view(-1, 1)
                        p_delta = p_delta_base * alpha_t.view(-1, 1, 1)
                    else:
                        g_delta, p_delta = g_delta_base, p_delta_base
                    if adapter_scale is not None:
                        s_a = adapter_scale.to(dtype=g_delta.dtype)
                        g_delta = g_delta * s_a.view(-1, 1)
                        p_delta = p_delta * s_a.view(-1, 1, 1)
                    global_cond = global_cond + g_delta.to(global_cond.dtype)
                    spectrum_peaks = spectrum_peaks + p_delta.to(spectrum_peaks.dtype)
                else:
                    peak_summary = (
                        FragmentBackboneAdapter.build_peak_summary(local)
                        if self.fragment_backbone_adapter.peak_summary_enabled
                        else None
                    )
                    sample_gate_features = None
                    if self.fragment_backbone_adapter.sample_gate_enabled:
                        n_atoms_g = node_mask.float().sum(dim=-1)
                        n_norm_g = (n_atoms_g / 40.0).clamp(0.0, 2.0)
                        atom_lim_g = (
                            X.float() * self.max_valence.view(1, 1, -1)
                        ).sum(-1) * node_mask.float()
                        pfc_g = encoded.get("parent_formula_counts")
                        if pfc_g is not None and pfc_g.shape[-1] >= 1:
                            h_cnt_g = pfc_g[:, -1].float().clamp_min(0)
                            b_tgt_g = 0.5 * (atom_lim_g.sum(dim=-1) - h_cnt_g)
                            dbe_g = (b_tgt_g - n_atoms_g + 1.0).clamp(0.0, 20.0)
                        else:
                            dbe_g = torch.zeros_like(n_atoms_g)
                        dbe_norm_g = dbe_g / 10.0
                        l_pm_g = (
                            local["peak_mask"] if "_early_peak_indices" in local else peak_mask_eff
                        ).float()
                        p_c_g = local.get("peak_presence_prob")
                        if p_c_g is None:
                            p_c_g = local["confidence"].float().max(dim=-1).values
                        else:
                            p_c_g = p_c_g.float()
                        denom_g = l_pm_g.sum(dim=-1).clamp_min(1.0)
                        mean_c_g = (p_c_g * l_pm_g).sum(dim=-1) / denom_g
                        high_c_g = ((p_c_g > 0.3).float() * l_pm_g).sum(dim=-1) / denom_g
                        sample_gate_features = torch.stack(
                            [n_norm_g, dbe_norm_g, mean_c_g, high_c_g], dim=-1
                        )
                    if not self.training:
                        g_adapted_1, s_adapted_1 = self.fragment_backbone_adapter(
                            global_cond,
                            spectrum_peaks,
                            local["evidence"],
                            local["confidence"],
                            local["peak_mask"] if "_early_peak_indices" in local else peak_mask_eff,
                            t=None,
                            peak_presence_prob=local.get("peak_presence_prob"),
                            peak_summary=peak_summary,
                            peak_indices=local.get("_early_peak_indices"),
                            sample_gate_features=sample_gate_features,
                        )
                        g_delta_base = g_adapted_1 - global_cond
                        p_delta_base = s_adapted_1 - spectrum_peaks
                        encoded["_eval_adapter_cache"] = (g_delta_base, p_delta_base)
                        alpha_t = self.fragment_backbone_adapter.time_gate(t, g_delta_base.dtype)
                        if isinstance(alpha_t, torch.Tensor):
                            g_delta = g_delta_base * alpha_t.view(-1, 1)
                            p_delta = p_delta_base * alpha_t.view(-1, 1, 1)
                        else:
                            g_delta, p_delta = g_delta_base, p_delta_base
                        if adapter_scale is not None:
                            s_a = adapter_scale.to(dtype=g_delta.dtype)
                            g_delta = g_delta * s_a.view(-1, 1)
                            p_delta = p_delta * s_a.view(-1, 1, 1)
                        global_cond = global_cond + g_delta.to(global_cond.dtype)
                        spectrum_peaks = spectrum_peaks + p_delta.to(spectrum_peaks.dtype)
                    else:
                        global_cond, spectrum_peaks = self.fragment_backbone_adapter(
                            global_cond,
                            spectrum_peaks,
                            local["evidence"],
                            local["confidence"],
                            local["peak_mask"] if "_early_peak_indices" in local else peak_mask_eff,
                            t=t,
                            peak_presence_prob=local.get("peak_presence_prob"),
                            peak_summary=peak_summary,
                            peak_indices=local.get("_early_peak_indices"),
                            sample_gate_features=sample_gate_features,
                        )
            if (
                self.global_topology_after_adapter
                and self.global_topology_head is not None
                and fragment_override is None
            ):
                g_topo_out, global_topology_pred = self.global_topology_head(global_cond)
                if adapter_scale is not None:
                    global_cond = global_cond + adapter_scale.to(dtype=global_cond.dtype).view(-1, 1) * (g_topo_out - global_cond)
                else:
                    global_cond = g_topo_out
            cfg_drop_prob = float(self.cfg.get("cfg_condition_drop_prob", 0.0))
            if self.training and cfg_drop_prob > 0.0 and fragment_override is None:
                cfg_drop_mask = torch.rand(X.shape[0], device=X.device) < cfg_drop_prob
                if cfg_drop_mask.any():
                    keep = (~cfg_drop_mask).to(global_cond.dtype)
                    global_cond = global_cond * keep[:, None]
                    spectrum_peaks = spectrum_peaks * keep[:, None, None]
                    peak_mask_eff = peak_mask_eff & (~cfg_drop_mask)[:, None]
        peak_pres_full = None
        if (
            bool(self.cfg.get("spectrum_peak_presence_bias_enabled", False))
            and not unconditional
            and fragment_override is None
        ):
            p_pres_raw = local.get("peak_presence_prob")
            if p_pres_raw is None:
                p_pres_raw = local.get("full_peak_presence")
            if p_pres_raw is not None:
                if p_pres_raw.shape[1] == spectrum_peaks.shape[1]:
                    peak_pres_full = p_pres_raw.detach()
                elif (
                    "_early_peak_indices" in local
                    and p_pres_raw.shape[1] == local["_early_peak_indices"].shape[1]
                ):
                    epi = local["_early_peak_indices"]
                    peak_pres_full = p_pres_raw.new_full(
                        (X.shape[0], spectrum_peaks.shape[1]), 0.05
                    )
                    peak_pres_full.scatter_(1, epi, p_pres_raw)
                    peak_pres_full = peak_pres_full.detach()
        frag_tokens = None
        frag_token_mask = None
        frag_global = None
        frag_elem_pair_prior = None
        frag_mean_conc = None
        frag_attn_peak_indices = None
        poe_tokens = None
        poe_global = None
        if (
            (self.fragment_token_proj is not None or self.fragment_side_denoiser is not None or self.fragment_res_denoiser is not None or self.fragment_guided_denoiser is not None)
            and not unconditional
            and fragment_override is None
            and self.ablation not in ("global_only", "cascade_masked")
            and "evidence" in local
            and "fragment_formula_counts" in local
        ):
            frag_tok_cache = encoded.get("_eval_frag_tok_cache") if not self.training else None
            if (
                frag_tok_cache is not None
                and frag_tok_cache[1] is not None
                and frag_tok_cache[1].shape[0] == global_cond.shape[0]
            ):
                (
                    frag_tokens,
                    frag_token_mask,
                    frag_global,
                    frag_elem_pair_prior,
                    frag_mean_conc,
                    frag_attn_peak_indices,
                    poe_tokens,
                    poe_global,
                ) = frag_tok_cache
            else:
                ek_t = local["evidence"]
                choice_w = local["choice"].float().exp()
                choice_w = choice_w / choice_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                slot_max_pi = choice_w.max(dim=-1).values  # (B, K_eff) in (0, 1]
                peak_conf_max = local["confidence"].float().max(dim=-1).values.clamp(0.0, 1.0)
                slot_conc = (peak_conf_max * slot_max_pi).clamp(0.0, 1.0)
                f_counts = (choice_w.unsqueeze(-1) * local["fragment_formula_counts"].float()).sum(dim=2)
                f_feat = torch.log1p(f_counts.clamp_min(0.0))  # (B, K_eff, 23)
                p_sum = FragmentBackboneAdapter.build_peak_summary(local)  # (B, K_eff, 6)
                loc_rel = local.get("local_relations")
                if loc_rel is None:
                    loc_rel = local.get("sparse_relations")
                if loc_rel is not None and loc_rel.shape[1] == ek_t.shape[1]:
                    r_deg = torch.log1p(loc_rel.float().sum(dim=2).clamp_min(0.0))  # (B, K_eff, 5)
                else:
                    r_deg = ek_t.new_zeros(ek_t.shape[0], ek_t.shape[1], 5, dtype=torch.float32)
                ft_in = torch.cat(
                    [ek_t.float(), f_feat, p_sum.float(), r_deg], dim=-1
                ).to(ek_t.dtype)
                frag_token_mask = (
                    local["peak_mask"] if "_early_peak_indices" in local else peak_mask_eff
                )
                frag_attn_peak_indices = local.get("_early_peak_indices")
                conc_weight_enabled = bool(
                    self.cfg.get("fragment_slot_concentration_weight_enabled", False)
                )
                frag_topk = int(self.cfg.get("fragment_cross_attn_topk_peaks", 0))
                top_idx_f = None
                if frag_topk > 0 and frag_topk < ft_in.shape[1]:
                    p_pres_f = local.get("peak_presence_prob")
                    if p_pres_f is None:
                        p_pres_f = local.get("full_peak_presence")
                    if p_pres_f is None:
                        p_pres_f = peak_conf_max
                    rank_f = p_pres_f.float() * (0.5 + 0.5 * slot_max_pi) if conc_weight_enabled else p_pres_f.float()
                    rank_f = rank_f.masked_fill(~frag_token_mask.bool(), -1e4)
                    top_idx_f = rank_f.topk(frag_topk, dim=1).indices
                    ft_in = torch.gather(
                        ft_in, 1, top_idx_f.unsqueeze(-1).expand(-1, -1, ft_in.shape[-1])
                    )
                    frag_token_mask = torch.gather(frag_token_mask, 1, top_idx_f)
                    slot_conc = torch.gather(slot_conc, 1, top_idx_f)
                    peak_conf_max = torch.gather(peak_conf_max, 1, top_idx_f)
                    if frag_attn_peak_indices is not None:
                        frag_attn_peak_indices = torch.gather(frag_attn_peak_indices, 1, top_idx_f)
                    else:
                        frag_attn_peak_indices = top_idx_f
                if self.fragment_token_proj is not None:
                    frag_tokens = self.fragment_token_proj(ft_in)
                    if conc_weight_enabled:
                        frag_tokens = frag_tokens * (0.25 + 0.75 * slot_conc).to(frag_tokens.dtype).unsqueeze(-1)
                if self.fragment_poe_token_proj is not None:
                    poe_tokens = self.fragment_poe_token_proj(ft_in)
                    if conc_weight_enabled:
                        poe_tokens = poe_tokens * (0.25 + 0.75 * slot_conc).to(poe_tokens.dtype).unsqueeze(-1)
                mask_f_tok = frag_token_mask.float()
                frag_mean_conc = (
                    (slot_conc * mask_f_tok).sum(dim=1) / mask_f_tok.sum(dim=1).clamp_min(1.0)
                ).clamp(0.0, 1.0)
                # Compute element-pair fragment bond prior M_elem[X_i, X_j] and 8-d fragment structural stats
                need_elem_prior = (
                    bool(self.cfg.get("fragment_elem_pair_prior_enabled", False))
                    or self.fragment_side_denoiser is not None
                    or self.fragment_res_denoiser is not None
                    or self.fragment_guided_denoiser is not None
                )
                need_struct_stats = (
                    self.fragment_film_stat_proj is not None
                    or self.fragment_side_denoiser is not None
                    or self.fragment_res_denoiser is not None
                    or self.fragment_guided_denoiser is not None
                )
                frag_struct_stats = None
                la_raw = local.get("local_atom_probs", local.get("local_atom_type"))
                if (need_elem_prior or need_struct_stats) and "local_bond" in local and la_raw is not None:
                    lb = local["local_bond"]  # (B, K, S, L, L, de)
                    la = la_raw  # (B, K, S, L, A)
                    lact = local["local_active"]  # (B, K, S, L)
                    ch_sel = choice_w
                    if top_idx_f is not None:
                        lb = torch.gather(lb, 1, top_idx_f[:, :, None, None, None, None].expand(-1, -1, lb.shape[2], lb.shape[3], lb.shape[4], lb.shape[5]))
                        la = torch.gather(la, 1, top_idx_f[:, :, None, None, None].expand(-1, -1, la.shape[2], la.shape[3], la.shape[4]))
                        lact = torch.gather(lact, 1, top_idx_f[:, :, None, None].expand(-1, -1, lact.shape[2], lact.shape[3]))
                        ch_sel = torch.gather(ch_sel, 1, top_idx_f[:, :, None].expand(-1, -1, ch_sel.shape[2]))
                    w_ks = (slot_conc.unsqueeze(-1) * ch_sel * mask_f_tok.unsqueeze(-1)).float()  # (B, K_sel, S)
                    act_f = lact.float()  # (B, K_sel, S, L)
                    l_sz = act_f.shape[-1]
                    off_l = (~torch.eye(l_sz, device=lb.device, dtype=torch.bool)).float()
                    pair_act = (act_f.unsqueeze(-1) * act_f.unsqueeze(-2)) * off_l  # (B, K_sel, S, L, L)
                    lb_f = lb.float() * pair_act.unsqueeze(-1)  # (B, K_sel, S, L, L, de)
                    ref_dtype = poe_tokens.dtype if poe_tokens is not None else frag_tokens.dtype
                    if need_elem_prior:
                        # Fast batched bmm aggregation to (B, A, A, de) (<0.2ms on A800)
                        b_sz, k_sz, s_sz, _, a_sz = la.shape
                        de_sz = lb_f.shape[-1]
                        la_m = (la.float() * act_f.unsqueeze(-1)).reshape(b_sz * k_sz * s_sz, l_sz, a_sz)
                        la_mt = la_m.transpose(1, 2)  # (B*M, A, L)
                        w_flat = w_ks.reshape(b_sz * k_sz * s_sz, 1, 1)
                        elem_slices = []
                        for c_idx in range(de_sz):
                            adj_c = lb_f[..., c_idx].reshape(b_sz * k_sz * s_sz, l_sz, l_sz) * w_flat
                            mat_c = torch.bmm(torch.bmm(la_mt, adj_c), la_m)  # (B*M, A, A)
                            elem_slices.append(mat_c.view(b_sz, k_sz * s_sz, a_sz, a_sz).sum(dim=1))
                        elem_mat = torch.stack(elem_slices, dim=-1)  # (B, A, A, de)
                        elem_mat = 0.5 * (elem_mat + elem_mat.transpose(1, 2))
                        elem_mat = torch.log1p(elem_mat.clamp_min(0.0))
                        # Lookup per parent atom pair (X_i, X_j)
                        xf = X.float()  # (B, N, A)
                        frag_elem_pair_prior = torch.einsum("bxyc,bix,bjy->bijc", elem_mat, xf, xf)
                        p_valid_m = (node_mask[:, :, None] & node_mask[:, None, :]).float().unsqueeze(-1)
                        frag_elem_pair_prior = (frag_elem_pair_prior * p_valid_m).to(ref_dtype)
                    if need_struct_stats:
                        w_sum = w_ks.sum(dim=(1, 2)).clamp_min(1e-4)
                        n_act_ks = act_f.sum(dim=-1)  # (B, K_sel, S)
                        b_exist_ks = 0.5 * lb_f[..., 1:].sum(dim=(-1, -2, -3))  # expected bonds per frag
                        rings_ks = (b_exist_ks - n_act_ks + 1.0).clamp_min(0.0) / n_act_ks.clamp_min(1.0)
                        sng_ks = 0.5 * lb_f[..., 1].sum(dim=(-1, -2)) / b_exist_ks.clamp_min(1.0)
                        dbl_ks = 0.5 * lb_f[..., 2].sum(dim=(-1, -2)) / b_exist_ks.clamp_min(1.0)
                        trp_ks = (0.5 * lb_f[..., 3].sum(dim=(-1, -2)) / b_exist_ks.clamp_min(1.0)) if lb_f.shape[-1] > 3 else torch.zeros_like(dbl_ks)
                        avg_rings = (rings_ks * w_ks).sum(dim=(1, 2)) / w_sum
                        avg_sng = (sng_ks * w_ks).sum(dim=(1, 2)) / w_sum
                        avg_dbl = (dbl_ks * w_ks).sum(dim=(1, 2)) / w_sum
                        avg_trp = (trp_ks * w_ks).sum(dim=(1, 2)) / w_sum
                        avg_sz = ((n_act_ks / float(max(l_sz, 1))) * w_ks).sum(dim=(1, 2)) / w_sum
                        max_sz = (n_act_ks.max(dim=-1).values * mask_f_tok).max(dim=-1).values / float(max(l_sz, 1))
                        high_c_frac = ((slot_conc > 0.25).float() * mask_f_tok).sum(dim=1) / mask_f_tok.sum(dim=1).clamp_min(1.0)
                        frag_struct_stats = torch.stack(
                            [avg_rings, avg_sng, avg_dbl, avg_trp, avg_sz, max_sz, high_c_frac, frag_mean_conc],
                            dim=-1,
                        ).to(ref_dtype)
                pool_w = (slot_conc if conc_weight_enabled else peak_conf_max.clamp_min(1e-3))
                pool_w = pool_w * mask_f_tok
                pool_denom = pool_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
                if frag_tokens is not None and getattr(self.backbone, "fragment_film_proj", None) is not None:
                    frag_global = (
                        (frag_tokens.float() * pool_w.unsqueeze(-1)).sum(dim=1) / pool_denom
                    ).to(frag_tokens.dtype)
                    if self.fragment_film_stat_proj is not None and frag_struct_stats is not None:
                        frag_global = frag_global + self.fragment_film_stat_proj(frag_struct_stats)
                if poe_tokens is not None and self.fragment_poe_global_proj is not None:
                    poe_pool = (poe_tokens.float() * pool_w.unsqueeze(-1)).sum(dim=1) / pool_denom
                    if frag_struct_stats is None:
                        st_f = poe_pool.new_zeros(poe_pool.shape[0], 8)
                    else:
                        st_f = frag_struct_stats.float()
                    poe_global = self.fragment_poe_global_proj(
                        torch.cat([poe_pool, st_f], dim=-1).to(poe_tokens.dtype)
                    )
                if not self.training:
                    encoded["_eval_frag_tok_cache"] = (
                        frag_tokens,
                        frag_token_mask,
                        frag_global,
                        frag_elem_pair_prior,
                        frag_mean_conc,
                        frag_attn_peak_indices,
                        poe_tokens,
                        poe_global,
                    )
        need_peak_attn = (
            self.training
            and str(self.cfg_train.get("training_stage", "legacy")) in ("backbone_adapt", "fragment_guided_train")
            and float(self.cfg.get("backbone_adapt_attn_align_weight", 0.0)) > 0.0
            and not unconditional
        )
        frag_scale_eff = encoded.get("_adapter_scale") if not self.training else None
        if (
            self.training
            and frag_tokens is not None
            and not unconditional
            and str(self.cfg_train.get("training_stage", "legacy")) == "backbone_adapt"
        ):
            frag_drop_p = float(self.cfg.get("fragment_bypass_drop_prob", 0.0))
            if frag_drop_p > 0.0:
                keep_f = (torch.rand(X.shape[0], device=X.device) >= frag_drop_p).float()
                keep_f[0] = 1.0  # guarantee active gradients on every rank for DDP
                frag_scale_eff = keep_f
        res_zero_anchor = None
        if (
            self.fragment_side_denoiser is not None
            and str(self.cfg_train.get("training_stage", "legacy")) == "fragment_poe_train"
            and not bool(encoded.get("_poe_eval_fusion", False))
        ):
            # v15 Decoupled PoE training: train ONLY the fragment-only side denoiser.
            # Stage 1 backbone is never called (0.000000 drift, 0% Shortcut, 2x faster).
            # Optional fragment dropout trains p_frag(E0 | Gt, empty) jointly for exact Bayesian LR.
            poe_g_in = poe_global
            poe_f_scale = None
            poe_drop_p = float(self.cfg.get("fragment_poe_drop_prob", 0.0))
            if self.training and poe_drop_p > 0.0 and poe_global is not None:
                keep_poe = (torch.rand(X.shape[0], device=X.device) >= poe_drop_p).float()
                keep_poe[0] = 1.0  # guarantee active gradients on every rank for DDP
                poe_g_in = poe_global * keep_poe.to(poe_global.dtype).view(-1, 1)
                poe_f_scale = keep_poe
            parent_nodes, _, base_logits = self.fragment_side_denoiser(
                X, E, node_mask, t,
                global_cond=poe_g_in,
                fragment_tokens=poe_tokens,
                fragment_token_mask=frag_token_mask,
                fragment_elem_pair_prior=frag_elem_pair_prior,
                fragment_scale=poe_f_scale,
                return_peak_attn=False,
            )
        else:
            stage_now_d = str(self.cfg_train.get("training_stage", "legacy"))
            corr_poe_scale = (
                float(self.cfg.get("corrector_poe_scale", 0.0))
                if (stage_now_d == "corrector_train" and not bool(encoded.get("_poe_eval_fusion", False)))
                else 0.0
            )
            eff_poe_scale = float(encoded.get("_poe_scale", 0.0)) if bool(encoded.get("_poe_eval_fusion", False)) else corr_poe_scale
            eff_poe_min_t = float(encoded.get("_poe_min_t", 0.0)) if bool(encoded.get("_poe_eval_fusion", False)) else float(self.cfg.get("corrector_poe_min_t", 0.10))
            eff_poe_max_t = float(encoded.get("_poe_max_t", 1.0)) if bool(encoded.get("_poe_eval_fusion", False)) else float(self.cfg.get("corrector_poe_max_t", 0.90))
            eff_poe_size_gamma = float(encoded.get("_poe_size_gamma", 0.0)) if bool(encoded.get("_poe_eval_fusion", False)) else float(self.cfg.get("corrector_poe_size_gamma", 0.60))
            poe_stride = max(1, int(encoded.get("_poe_stride", 1))) if bool(encoded.get("_poe_eval_fusion", False)) else 1
            stride_ok = True
            if poe_stride > 1:
                step_idx_approx = int(round(float(t.float()[0].item()) * int(self.cfg.timesteps)))
                stride_ok = (step_idx_approx % poe_stride == 0)
            poe_will_run = (
                (not self.training or corr_poe_scale > 1e-6)
                and not unconditional
                and fragment_override is None
                and self.fragment_side_denoiser is not None
                and poe_tokens is not None
                and stride_ok
                and eff_poe_scale > 1e-6
                and float(t.float().max().item()) >= eff_poe_min_t
                and float(t.float().min().item()) <= eff_poe_max_t
            )
            stage_now_fg = str(self.cfg_train.get("training_stage", "legacy"))
            is_fg_train = (
                self.fragment_guided_denoiser is not None
                and stage_now_fg == "fragment_guided_train"
                and not bool(encoded.get("_fg_eval_mode", False))
                and not unconditional
                and fragment_override is None
                and poe_tokens is not None
            )
            corr_fg_alpha = (
                float(self.cfg.get("corrector_fg_alpha", 0.0))
                if (self.training and stage_now_fg in ("corrector_train", "projection_corrector"))
                else 0.0
            )
            fg_eval_alpha = float(encoded.get("_fg_alpha", 0.0)) if bool(encoded.get("_fg_eval_mode", False)) else 0.0
            fg_alpha_vec = encoded.get("_fg_alpha_vec") if bool(encoded.get("_fg_eval_mode", False)) else None
            eff_fg_alpha = max(fg_eval_alpha, corr_fg_alpha)
            fg_eval_active = (
                not is_fg_train
                and self.fragment_guided_denoiser is not None
                and not unconditional
                and fragment_override is None
                and poe_tokens is not None
                and eff_fg_alpha > 1e-6
            )
            fg_ref_probs = None
            if is_fg_train:
                fg_drop_p = float(self.cfg.get("fragment_guided_drop_prob", 0.15))
                spec_drop_p = float(self.cfg.get("fragment_guided_spec_drop_prob", 0.0))
                if self.training and (fg_drop_p > 0.0 or spec_drop_p > 0.0):
                    u_r = torch.rand(X.shape[0], device=X.device)
                    keep_fg = (u_r >= fg_drop_p).float()
                    keep_spec = (~((u_r >= fg_drop_p) & (u_r < fg_drop_p + spec_drop_p))).float()
                    keep_fg[0] = 1.0
                    keep_spec[0] = 1.0
                elif bool(encoded.get("_fg_drop_fragment", False)):
                    keep_fg = torch.zeros(X.shape[0], device=X.device, dtype=torch.float32)
                    keep_spec = torch.ones(X.shape[0], device=X.device, dtype=torch.float32)
                else:
                    keep_fg = torch.ones(X.shape[0], device=X.device, dtype=torch.float32)
                    keep_spec = torch.ones(X.shape[0], device=X.device, dtype=torch.float32)
                fg_g_in = poe_global * keep_fg.to(poe_global.dtype).view(-1, 1)
                fg_m_in = (
                    frag_elem_pair_prior * keep_fg.to(frag_elem_pair_prior.dtype).view(-1, 1, 1, 1)
                    if frag_elem_pair_prior is not None
                    else None
                )
                g_spec_in = global_cond * keep_spec.to(global_cond.dtype).view(-1, 1)
                s_peaks_in = (
                    spectrum_peaks * keep_spec.to(spectrum_peaks.dtype).view(-1, 1, 1)
                    if spectrum_peaks is not None
                    else None
                )
                need_fg_kl = (
                    self.training
                    and float(self.cfg.get("backbone_adapt_base_kl_weight", 0.0)) > 0.0
                )
                fg_shared_extra = (
                    self.backbone._compute_extra_graph_features(E, node_mask)
                    if (need_fg_kl and self.backbone.extra_graph_features_enabled)
                    else None
                )
                if need_fg_kl:
                    with torch.no_grad():
                        _, _, ref_lg_s1 = self.backbone(
                            X, E, node_mask, t,
                            global_cond=global_cond,
                            spectrum_peaks=spectrum_peaks,
                            spectrum_peak_mask=peak_mask_eff,
                            spectrum_peak_presence=peak_pres_full,
                            fragment_tokens=None,
                            fragment_token_mask=None,
                            fragment_global=None,
                            fragment_elem_pair_prior=None,
                            fragment_scale=None,
                            return_peak_attn=False,
                            precomputed_extra_features=fg_shared_extra,
                        )
                        fg_ref_probs = F.softmax(ref_lg_s1.float(), dim=-1).detach()
                parent_nodes, _, base_logits = self.fragment_guided_denoiser(
                    X, E, node_mask, t,
                    global_cond=g_spec_in,
                    spectrum_peaks=s_peaks_in,
                    spectrum_peak_mask=peak_mask_eff,
                    spectrum_peak_presence=peak_pres_full,
                    fragment_tokens=poe_tokens,
                    fragment_token_mask=frag_token_mask,
                    fragment_global=fg_g_in,
                    fragment_elem_pair_prior=fg_m_in,
                    fragment_scale=keep_fg,
                    return_peak_attn=need_peak_attn,
                    precomputed_extra_features=fg_shared_extra,
                )
            elif fg_eval_active and fg_alpha_vec is None and eff_fg_alpha >= 0.999:
                # Pure Stage 2B forward (single pass, same speed as Stage 1)
                keep_fg = (
                    torch.zeros(X.shape[0], device=X.device, dtype=torch.float32)
                    if bool(encoded.get("_fg_drop_fragment", False))
                    else torch.ones(X.shape[0], device=X.device, dtype=torch.float32)
                )
                fg_g_in = poe_global * keep_fg.to(poe_global.dtype).view(-1, 1)
                fg_m_in = (
                    frag_elem_pair_prior * keep_fg.to(frag_elem_pair_prior.dtype).view(-1, 1, 1, 1)
                    if frag_elem_pair_prior is not None
                    else None
                )
                with torch.no_grad():
                    parent_nodes, _, base_logits = self.fragment_guided_denoiser(
                        X, E, node_mask, t,
                        global_cond=global_cond,
                        spectrum_peaks=spectrum_peaks,
                        spectrum_peak_mask=peak_mask_eff,
                        spectrum_peak_presence=peak_pres_full,
                        fragment_tokens=poe_tokens,
                        fragment_token_mask=frag_token_mask,
                        fragment_global=fg_g_in,
                        fragment_elem_pair_prior=fg_m_in,
                        fragment_scale=keep_fg,
                        return_peak_attn=False,
                    )
            else:
                shared_extra = (
                    self.backbone._compute_extra_graph_features(E, node_mask)
                    if ((poe_will_run or fg_eval_active) and self.backbone.extra_graph_features_enabled)
                    else None
                )
                backbone_ctx = (
                    torch.no_grad()
                    if (stage_now_d == "fragment_res_train" and not bool(encoded.get("_res_eval_mode", False)))
                    else nullcontext()
                )
                with backbone_ctx:
                    parent_nodes, _, base_logits = self.backbone(
                        X, E, node_mask, t,
                        global_cond=global_cond,
                        spectrum_peaks=spectrum_peaks,
                        spectrum_peak_mask=peak_mask_eff,
                        spectrum_peak_presence=peak_pres_full,
                        fragment_tokens=frag_tokens,
                        fragment_token_mask=frag_token_mask,
                        fragment_global=frag_global,
                        fragment_elem_pair_prior=frag_elem_pair_prior,
                        fragment_scale=frag_scale_eff,
                        return_peak_attn=need_peak_attn,
                        precomputed_extra_features=shared_extra,
                    )
                if fg_eval_active:
                    keep_fg = (
                        torch.zeros(X.shape[0], device=X.device, dtype=torch.float32)
                        if bool(encoded.get("_fg_drop_fragment", False))
                        else torch.ones(X.shape[0], device=X.device, dtype=torch.float32)
                    )
                    fg_g_in = poe_global * keep_fg.to(poe_global.dtype).view(-1, 1)
                    fg_m_in = (
                        frag_elem_pair_prior * keep_fg.to(frag_elem_pair_prior.dtype).view(-1, 1, 1, 1)
                        if frag_elem_pair_prior is not None
                        else None
                    )
                    with torch.no_grad():
                        fg_nodes, _, fg_logits = self.fragment_guided_denoiser(
                            X, E, node_mask, t,
                            global_cond=global_cond,
                            spectrum_peaks=spectrum_peaks,
                            spectrum_peak_mask=peak_mask_eff,
                            spectrum_peak_presence=peak_pres_full,
                            fragment_tokens=poe_tokens,
                            fragment_token_mask=frag_token_mask,
                            fragment_global=fg_g_in,
                            fragment_elem_pair_prior=fg_m_in,
                            fragment_scale=keep_fg,
                            return_peak_attn=False,
                            precomputed_extra_features=shared_extra,
                        )
                    if fg_alpha_vec is not None and fg_alpha_vec.shape[0] == X.shape[0]:
                        a_fg = fg_alpha_vec.to(device=X.device, dtype=torch.float32).view(-1, 1, 1, 1)
                    else:
                        a_fg = torch.full((X.shape[0], 1, 1, 1), eff_fg_alpha, device=X.device, dtype=torch.float32)
                    base_logits = ((1.0 - a_fg) * base_logits.float() + a_fg * fg_logits.float()).to(base_logits.dtype)
                    parent_nodes = ((1.0 - a_fg.squeeze(-1)) * parent_nodes.float() + a_fg.squeeze(-1) * fg_nodes.float()).to(parent_nodes.dtype)
            # v15 Decoupled Fragment-Branch fusion (lossless shared extra features + 2B batched bayes_lr):
            # Active at Row 2/3 inference AND optionally under no_grad during Stage 3 corrector_train
            # so Stage 3 learns strictly complementary corrections on top of Row 2's distribution.
            if poe_will_run:
                poe_scale = eff_poe_scale
                poe_min_t = eff_poe_min_t
                poe_max_t = eff_poe_max_t
                poe_mode = str(encoded.get("_poe_mode", "bayes_lr"))
                t_f = t.float()
                with torch.no_grad():
                    s1_log_p = F.log_softmax(base_logits.float(), dim=-1)
                    poe_scale_vec = encoded.get("_poe_scale_vec")
                    if poe_scale_vec is not None and poe_scale_vec.shape[0] == X.shape[0]:
                        lam = poe_scale_vec.to(device=X.device, dtype=torch.float32)
                    else:
                        lam = torch.full((X.shape[0],), poe_scale, device=X.device, dtype=torch.float32)
                    in_win = (t_f >= poe_min_t) & (t_f <= poe_max_t)
                    if bool(encoded.get("_poe_smooth_window", False)) and (poe_max_t > poe_min_t + 1e-4):
                        u_t = ((t_f - poe_min_t) / (poe_max_t - poe_min_t)).clamp(0.0, 1.0)
                        t_w = torch.sin(math.pi * u_t) * in_win.float()
                    else:
                        t_w = in_win.float()
                    lam = lam * t_w
                    if abs(eff_poe_size_gamma) > 1e-4:
                        n_ha = node_mask.float().sum(dim=-1)
                        size_mult = (1.0 + eff_poe_size_gamma * (n_ha - 15.0) / 15.0).clamp(0.85, 1.80)
                        lam = lam * size_mult
                    if bool(encoded.get("_poe_adaptive", False)) and frag_mean_conc is not None:
                        alpha_c = ((frag_mean_conc.float() - 0.10) / 0.35).clamp(0.15, 1.0)
                        lam = lam * alpha_c
                    lam_4d = lam.view(-1, 1, 1, 1)
                    if poe_mode == "bayes_lr":
                        bs_p = X.shape[0]
                        pre_ex_2 = (
                            (
                                shared_extra[0].repeat(2, 1, 1),
                                shared_extra[1].repeat(2, 1, 1, 1),
                                shared_extra[2].repeat(2, 1),
                            )
                            if (shared_extra is not None and self.fragment_side_denoiser.extra_graph_features_enabled)
                            else None
                        )
                        g_2 = (
                            torch.cat([poe_global, torch.zeros_like(poe_global)], dim=0)
                            if poe_global is not None else None
                        )
                        fscale_2 = torch.cat([
                            torch.ones(bs_p, device=X.device, dtype=torch.float32),
                            torch.zeros(bs_p, device=X.device, dtype=torch.float32),
                        ], dim=0)
                        _, _, side_both = self.fragment_side_denoiser(
                            X.repeat(2, 1, 1),
                            E.repeat(2, 1, 1, 1),
                            node_mask.repeat(2, 1),
                            t.repeat(2),
                            global_cond=g_2,
                            fragment_tokens=poe_tokens.repeat(2, 1, 1),
                            fragment_token_mask=frag_token_mask.repeat(2, 1),
                            fragment_elem_pair_prior=(
                                frag_elem_pair_prior.repeat(2, 1, 1, 1)
                                if frag_elem_pair_prior is not None else None
                            ),
                            fragment_scale=fscale_2,
                            return_peak_attn=False,
                            precomputed_extra_features=pre_ex_2,
                        )
                        side_logits, side_uncond_logits = side_both.chunk(2, dim=0)
                        side_log_p = F.log_softmax(side_logits.float(), dim=-1)
                        side_uncond_log_p = F.log_softmax(side_uncond_logits.float(), dim=-1)
                        fused = s1_log_p + lam_4d * (side_log_p - side_uncond_log_p)
                    else:
                        _, _, side_logits = self.fragment_side_denoiser(
                            X, E, node_mask, t,
                            global_cond=poe_global,
                            fragment_tokens=poe_tokens,
                            fragment_token_mask=frag_token_mask,
                            fragment_elem_pair_prior=frag_elem_pair_prior,
                            return_peak_attn=False,
                            precomputed_extra_features=(
                                shared_extra if self.fragment_side_denoiser.extra_graph_features_enabled else None
                            ),
                        )
                        side_log_p = F.log_softmax(side_logits.float(), dim=-1)
                        if poe_mode == "interp":
                            fused = (1.0 - lam_4d) * s1_log_p + lam_4d * side_log_p
                        else:
                            marg_log_p = self.marginals.float().clamp_min(1e-6).log().view(1, 1, 1, -1)
                            fused = s1_log_p + lam_4d * (side_log_p - marg_log_p)
                    base_logits = fused.to(base_logits.dtype)
            # v16 Pure-Fragment Residual Denoiser on Frozen Stage 1:
            # Computes delta(H_S1, p_S1, E_t, F) - delta(H_S1, p_S1, E_t, empty)
            # so 100% of logit update comes exclusively from Stage 2A fragment evidence.
            if (
                self.fragment_res_denoiser is not None
                and not unconditional
                and fragment_override is None
                and poe_tokens is not None
            ):
                stage_now_r = str(self.cfg_train.get("training_stage", "legacy"))
                is_res_train = (stage_now_r == "fragment_res_train" and not bool(encoded.get("_res_eval_mode", False)))
                res_scale_eval = float(encoded.get("_res_scale", 1.0)) if bool(encoded.get("_res_eval_mode", False)) else 1.0
                res_min_t = float(encoded.get("_res_min_t", 0.0)) if bool(encoded.get("_res_eval_mode", False)) else 0.0
                res_max_t = float(encoded.get("_res_max_t", 1.0)) if bool(encoded.get("_res_eval_mode", False)) else 1.0
                t_f_r = t.float()
                res_active = (
                    is_res_train
                    or (
                        res_scale_eval > 1e-6
                        and float(t_f_r.max().item()) >= res_min_t
                        and float(t_f_r.min().item()) <= res_max_t
                    )
                )
                if res_active:
                    h_s1_det = parent_nodes.detach()
                    p_s1_det = F.softmax(base_logits.detach().float(), dim=-1).to(E.dtype)
                    m_el_in = (
                        frag_elem_pair_prior.to(E.dtype)
                        if frag_elem_pair_prior is not None
                        else torch.zeros_like(E)
                    )
                    x_res_in = torch.cat([X.to(h_s1_det.dtype), h_s1_det], dim=-1)
                    e_res_in = torch.cat([E, p_s1_det, m_el_in], dim=-1)
                    if is_res_train:
                        res_drop_p = float(self.cfg.get("fragment_res_drop_prob", 0.15))
                        if self.training and res_drop_p > 0.0:
                            keep_r = (torch.rand(X.shape[0], device=X.device) >= res_drop_p).float()
                            keep_r[0] = 1.0
                            g_r_in = poe_global * keep_r.to(poe_global.dtype).view(-1, 1)
                            m_el_masked = m_el_in * keep_r.to(E.dtype).view(-1, 1, 1, 1)
                            e_res_in = torch.cat([E, p_s1_det, m_el_masked], dim=-1)
                            _, _, res_delta = self.fragment_res_denoiser(
                                x_res_in, e_res_in, node_mask, t,
                                global_cond=g_r_in,
                                fragment_tokens=poe_tokens,
                                fragment_token_mask=frag_token_mask,
                                fragment_elem_pair_prior=m_el_masked,
                                fragment_scale=keep_r,
                                return_peak_attn=False,
                            )
                            drop_mask_r = (keep_r < 0.5).float()
                            if drop_mask_r.sum() > 0:
                                pm_r = (node_mask[:, :, None] & node_mask[:, None, :]).float()
                                res_zero_anchor = (
                                    (res_delta.float().pow(2).mean(dim=-1) * pm_r * drop_mask_r.view(-1, 1, 1)).sum()
                                    / (pm_r * drop_mask_r.view(-1, 1, 1)).sum().clamp_min(1.0)
                                )
                            # Only apply delta on conditional samples; unconditional samples stay anchored to 0
                            base_logits = base_logits.detach() + res_delta.to(base_logits.dtype)
                        else:
                            _, _, res_delta = self.fragment_res_denoiser(
                                x_res_in, e_res_in, node_mask, t,
                                global_cond=poe_global,
                                fragment_tokens=poe_tokens,
                                fragment_token_mask=frag_token_mask,
                                fragment_elem_pair_prior=m_el_in,
                                return_peak_attn=False,
                            )
                            base_logits = base_logits.detach() + res_delta.to(base_logits.dtype)
                    else:
                        # Inference: exact pure-fragment residual delta(F) - delta(empty) via 2B batched forward
                        bs_r = X.shape[0]
                        zeros_m = torch.zeros_like(m_el_in)
                        e_res_uncond = torch.cat([E, p_s1_det, zeros_m], dim=-1)
                        e_res_2 = torch.cat([e_res_in, e_res_uncond], dim=0)
                        g_r_2 = torch.cat([poe_global, torch.zeros_like(poe_global)], dim=0)
                        m_el_2 = torch.cat([m_el_in, zeros_m], dim=0)
                        fscale_r2 = torch.cat([
                            torch.ones(bs_r, device=X.device, dtype=torch.float32),
                            torch.zeros(bs_r, device=X.device, dtype=torch.float32),
                        ], dim=0)
                        _, _, delta_both = self.fragment_res_denoiser(
                            x_res_in.repeat(2, 1, 1),
                            e_res_2,
                            node_mask.repeat(2, 1),
                            t.repeat(2),
                            global_cond=g_r_2,
                            fragment_tokens=poe_tokens.repeat(2, 1, 1),
                            fragment_token_mask=frag_token_mask.repeat(2, 1),
                            fragment_elem_pair_prior=m_el_2,
                            fragment_scale=fscale_r2,
                            return_peak_attn=False,
                        )
                        d_cond, d_uncond = delta_both.chunk(2, dim=0)
                        pure_delta = d_cond.float() - d_uncond.float()
                        res_scale_vec = encoded.get("_res_scale_vec")
                        if res_scale_vec is not None and res_scale_vec.shape[0] == bs_r:
                            lam_r = res_scale_vec.to(device=X.device, dtype=torch.float32)
                        else:
                            lam_r = torch.full((bs_r,), res_scale_eval, device=X.device, dtype=torch.float32)
                        lam_r = lam_r * ((t_f_r >= res_min_t) & (t_f_r <= res_max_t)).float()
                        res_sg = float(encoded.get("_res_size_gamma", 0.0))
                        if abs(res_sg) > 1e-4:
                            n_ha_r = node_mask.float().sum(dim=-1)
                            lam_r = lam_r * (1.0 + res_sg * (n_ha_r - 15.0) / 15.0).clamp(0.85, 1.80)
                        base_logits = (base_logits.float() + lam_r.view(-1, 1, 1, 1) * pure_delta).to(base_logits.dtype)
        # Fragment-Delta Guidance (Frag-CFG): amplify pure fragment log-likelihood ratio
        # logits_guided = logits_S1 + w_frag * (logits_S2 - logits_S1) at inference.
        # Optional Uncertainty-Aware mode scales w_frag smoothly by fragment certainty.
        if (
            not self.training
            and not unconditional
            and frag_tokens is not None
            and fragment_override is None
        ):
            frag_cfg_w = float(encoded.get("_frag_cfg_scale", 1.0))
            frag_cfg_max_t = float(encoded.get("_frag_cfg_max_t", 0.65))
            if abs(frag_cfg_w - 1.0) > 1e-4 and float(t.float().min().item()) <= frag_cfg_max_t:
                zeros_scale = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)
                _, _, s1_logits = self.backbone(
                    X, E, node_mask, t,
                    global_cond=global_cond,
                    spectrum_peaks=spectrum_peaks,
                    spectrum_peak_mask=peak_mask_eff,
                    spectrum_peak_presence=peak_pres_full,
                    fragment_tokens=frag_tokens,
                    fragment_token_mask=frag_token_mask,
                    fragment_global=frag_global,
                    fragment_elem_pair_prior=frag_elem_pair_prior,
                    fragment_scale=zeros_scale,
                    return_peak_attn=False,
                )
                if bool(encoded.get("_frag_cfg_adaptive", False)) and frag_mean_conc is not None:
                    alpha_c = ((frag_mean_conc - 0.15) / 0.35).clamp(0.0, 1.0)
                    w_eff = (1.0 + (frag_cfg_w - 1.0) * alpha_c).to(base_logits.dtype).view(-1, 1, 1, 1)
                else:
                    w_eff = frag_cfg_w
                base_logits = s1_logits + w_eff * (base_logits - s1_logits)
        peak_attn_weights = None
        use_frag_attn_indices = False
        attn_src_model = (
            self.fragment_guided_denoiser
            if (self.fragment_guided_denoiser is not None and str(self.cfg_train.get("training_stage", "legacy")) == "fragment_guided_train")
            else self.backbone
        )
        if need_peak_attn and hasattr(attn_src_model, "layers"):
            collected_frag_attn = []
            collected_peak_attn = []
            for layer in attn_src_model.layers:
                f_w = getattr(layer, "_last_frag_attn", None)
                if f_w is not None:
                    collected_frag_attn.append(f_w)
                layer._last_frag_attn = None
                attn_w = getattr(layer, "_last_peak_attn", None)
                if attn_w is not None:
                    collected_peak_attn.append(attn_w)
                layer._last_peak_attn = None
            if collected_frag_attn:
                peak_attn_weights = collected_frag_attn
                use_frag_attn_indices = True
            elif collected_peak_attn:
                peak_attn_weights = collected_peak_attn
        skip_muted_eval_correction = (
            (not self.training)
            and fragment_override is None
            and bool(self.cfg.get("correction_low_noise_window_enabled", False))
            and (
                float(t.float().min().item())
                > float(self.cfg.get("correction_cutoff_t", 0.30))
                + 3.5 * float(self.cfg.get("correction_cutoff_width", 0.04))
            )
        )
        if fragment_override is not None:
            # Explicitly bypass fragment prediction and mapping heads. This input
            # is reserved for annotation-leakage upper-bound diagnostics.
            fragment = {
                **fragment_override,
                "parent_atom_types": X,
                "parent_formula_counts": encoded.get("parent_formula_counts"),
            }
        elif (
            self.ablation in ("global_only", "cascade_masked")
            or skip_muted_eval_correction
            or unconditional
            or (
                str(self.cfg_train.get("training_stage", "legacy")) in ("backbone_adapt", "fragment_poe_train", "fragment_res_train")
                and str(self.cfg.get("guidance", "structured")) == "none"
            )
        ):
            batch, n, _, de = base_logits.shape
            fragment = {
                **local,
                "parent_atom_types": X,
                "parent_formula_counts": encoded.get("parent_formula_counts"),
                "membership": X.new_zeros(batch, local["relations"].shape[1], self.fragment_relation_encoder.slots, n),
                "boundary": X.new_zeros(batch, local["relations"].shape[1], self.fragment_relation_encoder.slots, n),
                "parent_membership": X.new_zeros(batch, n),
                "parent_boundary": X.new_zeros(batch, n),
                "node_evidence": parent_nodes.new_zeros(batch, n, parent_nodes.shape[-1]),
                "edge_evidence": base_logits.new_zeros(batch, n, n, de),
                "edge_support": base_logits.new_zeros(batch, n, n, 1),
                "edge_negative_support": base_logits.new_zeros(batch, n, n, 1),
                "edge_total_support": base_logits.new_zeros(batch, n, n, 1),
                "edge_coverage_support": base_logits.new_zeros(batch, n, n, 1),
                "edge_independent_peak_count": base_logits.new_zeros(batch, n, n, 1),
            }
        else:
            full_peak_count = encoded["peak_mask"].bool().sum(-1)
            use_eval_proj_cache = (
                (not self.training)
                and self.fragment_peak_time_gate is None
            )
            eval_cache = encoded.get("_eval_proj_cache") if use_eval_proj_cache else None
            if (
                eval_cache is not None
                and eval_cache[0]["local_nodes"].shape[0] == X.shape[0]
            ):
                local_for_proj, peak_evidence_weight = eval_cache
            else:
                peak_evidence_weight = None
                local_peak_mask = (
                    local["peak_mask"] if "_early_peak_indices" in local else encoded["peak_mask"]
                )
                if self.fragment_peak_time_gate is not None:
                    peak_confidence = (
                        local["choice"].float().exp() * local["confidence"].float()
                    ).sum(-1, keepdim=True)
                    hk_for_gate = encoded["h_k"]
                    if "_early_peak_indices" in local:
                        epi = local["_early_peak_indices"]
                        hk_for_gate = torch.gather(
                            hk_for_gate, 1, epi.unsqueeze(-1).expand(-1, -1, hk_for_gate.shape[-1])
                        )
                    peak_features = torch.cat((
                        hk_for_gate.float(),
                        t.float().view(hk_for_gate.shape[0], 1, 1).expand(
                            -1, local_peak_mask.shape[1], 1
                        ),
                        peak_confidence,
                    ), dim=-1)
                    peak_evidence_weight = 2.0 * torch.sigmoid(
                        self.fragment_peak_time_gate(peak_features).squeeze(-1)
                    )
                    peak_evidence_weight = peak_evidence_weight * local_peak_mask.to(
                        peak_evidence_weight.dtype
                    )
                proj_topk = int(self.cfg.get("projection_topk_peaks", 0))
                local_for_proj = local
                if proj_topk > 0 and proj_topk < local_peak_mask.shape[1]:
                    p_pres = local.get("peak_presence_prob")
                    if p_pres is None:
                        p_pres = local.get("full_peak_presence")
                    if p_pres is None:
                        p_pres = local["confidence"].max(dim=-1).values
                    score = p_pres.float()
                    if bool(self.cfg.get("fragment_slot_concentration_weight_enabled", False)):
                        ch_w = local["choice"].float().exp()
                        ch_w = ch_w / ch_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                        score = score * (0.5 + 0.5 * ch_w.max(dim=-1).values)
                    score = score.masked_fill(~local_peak_mask, -1e4)
                    top_idx = score.topk(proj_topk, dim=1).indices
                    # Physically slice per-peak tensors to top-K BEFORE map_to_parent
                    # (5x-8x faster projection & lower VRAM with bit-exact equivalence).
                    local_for_proj = self.fragment_relation_encoder.slice_peaks(local, top_idx)
                    if peak_evidence_weight is not None:
                        peak_evidence_weight = torch.gather(peak_evidence_weight, 1, top_idx)
                min_proj_conf = float(self.cfg.get("projection_min_confidence", 0.0))
                conf_power = float(self.cfg.get("projection_confidence_power", 0.0))
                if min_proj_conf > 0.0 or conf_power > 0.0:
                    p_conf_proj = local_for_proj.get("peak_presence_prob")
                    if p_conf_proj is None:
                        p_conf_proj = local_for_proj["confidence"].max(dim=-1).values
                    conf_gate = torch.ones_like(p_conf_proj.float())
                    if min_proj_conf > 0.0:
                        conf_gate = conf_gate * torch.sigmoid((p_conf_proj.float() - min_proj_conf) / 0.08)
                    if conf_power > 0.0:
                        conf_gate = conf_gate * p_conf_proj.float().clamp(0.0, 1.0).pow(conf_power)
                    if peak_evidence_weight is None:
                        peak_evidence_weight = conf_gate * local_for_proj["peak_mask"].to(conf_gate.dtype)
                    else:
                        peak_evidence_weight = peak_evidence_weight * conf_gate.to(peak_evidence_weight.dtype)
                if use_eval_proj_cache:
                    # Pre-cache static per-molecule projection tensors once across all reverse steps.
                    fre = self.fragment_relation_encoder
                    cached_local = dict(local_for_proj)
                    cached_local["_cached_local_query"] = fre.local_query(cached_local["local_nodes"])
                    atom_compat = torch.einsum(
                        "bkjla,bna->bkjln", cached_local["local_atom_probs"], X
                    ).clamp_min(1e-8)
                    cached_local["_cached_atom_compat_log"] = (
                        fre.mapping_element_compatibility_scale * atom_compat.log()
                    )
                    if fre.structure_align_beta is not None and "local_bond" in cached_local:
                        lc = cached_local["local_nodes"].shape[3]
                        off_local = ~torch.eye(lc, device=X.device, dtype=torch.bool)
                        la_f = cached_local["local_active"].float()
                        l_adj = (
                            (1.0 - cached_local["local_bond"][..., 0].float())
                            * la_f.unsqueeze(-1)
                            * la_f.unsqueeze(-2)
                            * off_local
                        )
                        cached_local["_cached_local_adj_norm"] = (
                            l_adj / l_adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
                        )
                    if fre.mapping_assignment == "partial_sinkhorn":
                        if fre.dustbin_head is not None:
                            cached_local["_cached_dustbin"] = (
                                fre.dustbin_head(cached_local["local_nodes"]).float()
                                / fre.mapping_temperature
                                + fre.mapping_unmatched_bias
                            )
                        else:
                            b_, p_, s_, lc_, _ = cached_local["local_nodes"].shape
                            cached_local["_cached_dustbin"] = torch.full(
                                (b_, p_, s_, lc_, 1),
                                fre.mapping_unmatched_bias,
                                dtype=torch.float32,
                                device=X.device,
                            )
                    local_for_proj = cached_local
                    encoded["_eval_proj_cache"] = (local_for_proj, peak_evidence_weight)
            parent_edge_probs = (
                F.softmax(base_logits.detach().float(), dim=-1)
                if self.fragment_relation_encoder.structure_align_beta is not None
                else None
            )
            fragment = self.fragment_relation_encoder.map_to_parent(
                local_for_proj, parent_nodes, X, node_mask,
                project_edges=str(self.cfg.get("guidance", "structured")) != "none",
                peak_evidence_weight=peak_evidence_weight,
                compute_reliability=(
                    self.correction_trust_gate is not None
                    or bool(getattr(self, "projection_reliability_diagnostics", False))
                    or bool(self.cfg.get(
                        "explicit_positive_fragment_guidance_enabled", False
                    ))
                ),
                joint_fragment_mapping=bool(self.cfg.get(
                    "joint_fragment_mapping_enabled", False
                )),
                parent_edge_probs=parent_edge_probs,
            )
            slot_weight = (fragment["choice"].exp() * fragment["confidence"]
                           * fragment["peak_mask"].unsqueeze(-1))
            if fragment.get("peak_evidence_weight") is not None:
                slot_weight = slot_weight * fragment[
                    "peak_evidence_weight"
                ].unsqueeze(-1).to(slot_weight.dtype)
            fragment["parent_membership"] = (
                fragment["membership"] * slot_weight.unsqueeze(-1)
            ).sum((1, 2)).clamp(0, 1)
            fragment["parent_boundary"] = (
                fragment["boundary"] * slot_weight.unsqueeze(-1)
            ).sum((1, 2)).clamp(0, 1)
            fragment["parent_atom_types"] = X
            fragment["parent_formula_counts"] = encoded.get("parent_formula_counts")
            fragment["_full_peak_count"] = full_peak_count

        control = str(self.cfg.get("fragment_evidence_control", "normal"))
        if (fragment_override is None and control != "normal"
                and self.ablation in ("cascade_unsupervised", "cascade_supervised")):
            fields = ("edge_evidence", "edge_support", "edge_negative_support",
                      "edge_total_support", "edge_coverage_support", "node_evidence",
                      "parent_membership", "parent_boundary",
                      *(('edge_independent_peak_count',)
                        if 'edge_independent_peak_count' in fragment else ()))
            if control == "zero":
                fragment = {**fragment, **{key: torch.zeros_like(fragment[key]) for key in fields}}
            else:
                # Move evidence to different parent atoms without consuming RNG.
                # X, the base prediction, and each spectrum's random stream stay fixed.
                batch, n = node_mask.shape
                positions = torch.arange(n, device=node_mask.device).expand(batch, -1)
                counts = node_mask.sum(-1, keepdim=True)
                shifted = torch.where(
                    positions < counts,
                    (positions + 1) % counts.clamp_min(1), positions,
                ).long()
                row = torch.arange(batch, device=node_mask.device)[:, None]
                square = torch.arange(batch, device=node_mask.device)[:, None, None]
                shuffled = {}
                for key in ("node_evidence", "parent_membership", "parent_boundary"):
                    shuffled[key] = fragment[key][row, shifted]
                edge_fields = ("edge_evidence", "edge_support", "edge_negative_support",
                               "edge_total_support", "edge_coverage_support")
                if "edge_independent_peak_count" in fragment:
                    edge_fields += ("edge_independent_peak_count",)
                for key in edge_fields:
                    shuffled[key] = fragment[key][square, shifted[:, :, None], shifted[:, None, :]]
                fragment = {**fragment, **shuffled}

        if not self.training and encoded.get("_corrector_scale") is not None:
            fragment["_corrector_scale"] = encoded["_corrector_scale"]
        (
            corrected_logits,
            guided_probs,
            correction,
            base_probs,
            trust_scale,
            explicit_positive_correction,
        ) = self._correct_edge_distribution(
            base_logits, parent_nodes, node_mask, t, fragment,
            bypass_correction=(skip_muted_eval_correction or unconditional),
        )
        return {
            "base_logits": base_logits,
            "base_probs": base_probs,
            "guided_logits": corrected_logits,
            "guided_probs": guided_probs,
            "edge_correction": correction,
            "global_topology_pred": global_topology_pred,
            "cfg_drop_mask": cfg_drop_mask,
            "explicit_positive_fragment_correction": explicit_positive_correction,
            "correction_trust_scale": trust_scale,
            "fragment_graph": fragment,
            "fragment_evidence": encoded["fragment_local"]["evidence"],
            "fragment_relations": encoded["fragment_local"]["relations"],
            "parent_nodes": parent_nodes,
            **(
                {"_ref_base_probs": fg_ref_probs}
                if fg_ref_probs is not None
                else {}
            ),
            **(
                {"peak_attn_weights": peak_attn_weights}
                if peak_attn_weights is not None
                else {}
            ),
            **(
                {"frag_attn_peak_indices": frag_attn_peak_indices}
                if (use_frag_attn_indices and frag_attn_peak_indices is not None)
                else {}
            ),
            **(
                {"parameter_anchor": float(self.cfg.get("fragment_res_zero_anchor_weight", 0.5)) * res_zero_anchor}
                if res_zero_anchor is not None
                else {}
            ),
        }

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        conditions: dict | None = None,
        supervision: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        """Training forward with label-only fragment supervision."""
        training_stage = str(self.cfg_train.get("training_stage", "legacy"))
        encoded = self.encode_condition(
            X, S, peak_mask, node_mask, conditions,
            supervision=(
                supervision if training_stage == "fragment_pretrain" else None
            ),
        )
        if (training_stage == "fragment_pretrain"
                and self.ablation == "cascade_supervised"):
            if supervision is None:
                raise ValueError("fragment_pretrain requires fragment annotation supervision")
            # Stage 2 learns local fragment structure and atom-to-parent mapping.
            # The frozen diffusion trunk is still needed to provide the exact
            # parent-node context used by map_to_parent, but its edge head and
            # all correction/projection computations are irrelevant here.
            need_struct_edge_probs = (
                self.fragment_relation_encoder.structure_align_beta is not None
            )
            with torch.no_grad():
                parent_nodes, _, stage2_base_logits = self.backbone(
                    X, E, node_mask, t,
                    global_cond=encoded["g_S"],
                    spectrum_peaks=encoded["h_k"],
                    spectrum_peak_mask=encoded["peak_mask"],
                    compute_edge_logits=need_struct_edge_probs,
                )
            stage2_parent_edge_probs = (
                F.softmax(stage2_base_logits.detach().float(), dim=-1)
                if (need_struct_edge_probs and stage2_base_logits is not None)
                else None
            )
            local_fragment = encoded["fragment_local"]
            stage2_projected_supervision = bool(
                self.cfg.get("fragment_stage2_projected_edge_supervision_enabled", False)
            )
            if "_sparse_batch_index" in local_fragment:
                sparse_batch_index = local_fragment["_sparse_batch_index"]
                compact_fragment = dict(local_fragment)
                compact_fragment["peak_mask"] = torch.ones(
                    sparse_batch_index.numel(), 1, dtype=torch.bool, device=X.device
                )
                compact_parent_nodes = parent_nodes.index_select(
                    0, sparse_batch_index
                )
                compact_X = X.index_select(0, sparse_batch_index)
                compact_node_mask = node_mask.index_select(
                    0, sparse_batch_index
                )
                compact_parent_edge_probs = (
                    stage2_parent_edge_probs.index_select(0, sparse_batch_index)
                    if stage2_parent_edge_probs is not None
                    else None
                )
                compact_mapped = self.fragment_relation_encoder.map_to_parent(
                    compact_fragment, compact_parent_nodes, compact_X,
                    compact_node_mask, project_edges=stage2_projected_supervision,
                    parent_edge_probs=compact_parent_edge_probs,
                )
                fragment = self._restore_sparse_fragment_peaks(
                    compact_mapped, local_fragment, X.shape[0], peak_mask.shape[1],
                    aggregate_projected_edges=stage2_projected_supervision,
                )
            else:
                fragment = self.fragment_relation_encoder.map_to_parent(
                    local_fragment, parent_nodes, X, node_mask,
                    project_edges=stage2_projected_supervision,
                    parent_edge_probs=stage2_parent_edge_probs,
                )
            with torch.autocast(device_type=X.device.type, enabled=False):
                relation_losses = fragment_relation_loss(
                    self.fragment_relation_encoder, fragment, supervision, self.cfg,
                    compute_local=True, compute_projection=stage2_projected_supervision,
                    vectorize_relation_targets=True,
                )
            zero = encoded["fragment_local"]["evidence"].sum() * 0.0
            relation_loss = relation_losses["total"] if relation_losses else zero
            projection_loss = (
                relation_losses.get("projection_total", zero)
                if relation_losses else zero
            )
            out = {
                "fragment_graph": fragment,
                "fragment_evidence": encoded["fragment_local"]["evidence"],
                "fragment_relations": encoded["fragment_local"]["relations"],
                "fragment_relation_loss": relation_loss,
                "fragment_local_loss": relation_losses["local_total"] if relation_losses else zero,
                "fragment_projection_loss": projection_loss,
                "fragment_graph_loss": relation_losses.get("graph", zero) if relation_losses else zero,
                "fragment_confidence_loss": relation_losses.get("confidence", zero) if relation_losses else zero,
                "fragment_relation_component_loss": relation_losses.get("relation", zero) if relation_losses else zero,
                "fragment_membership_loss": relation_losses.get("component_membership", zero) if relation_losses else zero,
                "fragment_descriptor_loss": relation_losses.get("component_descriptor", zero) if relation_losses else zero,
                "fragment_local_bond_component_loss": relation_losses.get("component_local_bond", zero) if relation_losses else zero,
                "fragment_local_bond_presence_loss": relation_losses.get("component_local_bond_presence", zero) if relation_losses else zero,
                "fragment_local_bond_type_loss": relation_losses.get("component_local_bond_type", zero) if relation_losses else zero,
                "fragment_local_atom_type_component_loss": relation_losses.get("component_local_atom_type", zero) if relation_losses else zero,
                "fragment_local_active_component_loss": relation_losses.get("component_local_active", zero) if relation_losses else zero,
                "fragment_formula_component_loss": relation_losses.get("component_formula", zero) if relation_losses else zero,
                "fragment_mass_component_loss": relation_losses.get("component_mass", zero) if relation_losses else zero,
                "fragment_boundary_component_loss": relation_losses.get("component_boundary", zero) if relation_losses else zero,
                "fragment_supervised_spectra": relation_losses.get("supervised_spectra", zero) if relation_losses else zero,
                "fragment_supervised_peaks": relation_losses.get("supervised_peaks", zero) if relation_losses else zero,
                "fragment_supervised_mappings": relation_losses.get("supervised_mappings", zero) if relation_losses else zero,
                "fragment_candidate_relation_pairs": relation_losses.get("candidate_relation_pairs", zero) if relation_losses else zero,
                "fragment_candidate_relation_observations": relation_losses.get("candidate_relation_observations", zero) if relation_losses else zero,
                "fragment_relation_consistency_weight": relation_losses["relation_consistency_weight"] if relation_losses else zero.detach(),
                "fragment_mapping_loss": relation_losses["mapping"] if relation_losses else zero,
                "fragment_peak_presence_loss": relation_losses["peak_presence"] if relation_losses else zero,
                "projection_presence_loss": relation_losses.get("projection_presence", zero),
                "projection_type_loss": relation_losses.get("projection_type", zero),
                "projection_ranking_loss": relation_losses.get("projection_ranking", zero),
                "projection_presence_precision": relation_losses.get("projection_presence_precision", zero.detach()),
                "projection_presence_recall": relation_losses.get("projection_presence_recall", zero.detach()),
                "projection_presence_brier": relation_losses.get("projection_presence_brier", zero.detach()),
                "projection_pair_coverage": relation_losses.get("projection_pair_coverage", zero.detach()),
                "projection_annotation_coverage": relation_losses.get("projection_annotation_coverage", zero.detach()),
                "projection_type_accuracy": relation_losses.get("projection_type_accuracy", zero.detach()),
            }
            anchor = sum(
                (parameter.reshape(-1)[0] * 0.0 for parameter in self.parameters()
                 if parameter.requires_grad), zero,
            )
            out["parameter_anchor"] = anchor
            out["h_k"] = encoded["h_k"]
            return out

        out = self.denoise(X, E, node_mask, t, encoded)
        relation_loss = out["base_logits"].sum() * 0.0
        skip_backbone_adapt_frag_loss = (
            training_stage in ("fragment_poe_train", "fragment_res_train")
            or (
                training_stage == "backbone_adapt"
                and float(self.cfg.get("backbone_adapt_fragment_weight", 0.05)) <= 0.0
            )
        )
        compute_corrector_proj_loss = (
            training_stage == "corrector_train"
            and bool(self.cfg.get("corrector_unfreeze_mapping_heads", False))
            and float(self.cfg.get("projection_stage3_loss_weight", 0.0)) > 0.0
        )
        if (supervision is not None
                and self.ablation == "cascade_supervised"
                and (training_stage != "corrector_train" or compute_corrector_proj_loss)
                and not skip_backbone_adapt_frag_loss):
            with torch.autocast(device_type=X.device.type, enabled=False):
                relation_losses = fragment_relation_loss(
                    self.fragment_relation_encoder, out["fragment_graph"], supervision, self.cfg,
                    compute_local=training_stage not in ("projection_corrector", "corrector_train"),
                    compute_projection=training_stage != "backbone_adapt",
                    vectorize_relation_targets=True,
                )
                relation_loss = relation_losses["total"]
                out["fragment_local_loss"] = relation_losses["local_total"]
                out["fragment_projection_loss"] = relation_losses["projection_total"]
                out["fragment_graph_loss"] = relation_losses["graph"]
                out["fragment_confidence_loss"] = relation_losses["confidence"]
                out["fragment_relation_component_loss"] = relation_losses["relation"]
                out["fragment_membership_loss"] = relation_losses["component_membership"]
                out["fragment_descriptor_loss"] = relation_losses["component_descriptor"]
                out["fragment_local_bond_component_loss"] = relation_losses["component_local_bond"]
                out["fragment_local_bond_presence_loss"] = relation_losses["component_local_bond_presence"]
                out["fragment_local_bond_type_loss"] = relation_losses["component_local_bond_type"]
                out["fragment_local_atom_type_component_loss"] = relation_losses["component_local_atom_type"]
                out["fragment_local_active_component_loss"] = relation_losses["component_local_active"]
                out["fragment_formula_component_loss"] = relation_losses["component_formula"]
                out["fragment_mass_component_loss"] = relation_losses["component_mass"]
                out["fragment_boundary_component_loss"] = relation_losses["component_boundary"]
                out["fragment_supervised_spectra"] = relation_losses["supervised_spectra"]
                out["fragment_supervised_peaks"] = relation_losses["supervised_peaks"]
                out["fragment_supervised_mappings"] = relation_losses["supervised_mappings"]
                out["fragment_candidate_relation_pairs"] = relation_losses["candidate_relation_pairs"]
                out["fragment_candidate_relation_observations"] = relation_losses["candidate_relation_observations"]
                out["fragment_relation_consistency_weight"] = relation_losses[
                    "relation_consistency_weight"
                ]
                out["fragment_mapping_loss"] = relation_losses["mapping"]
                out["fragment_peak_presence_loss"] = relation_losses[
                    "peak_presence"
                ]
                out["projection_presence_loss"] = relation_losses["projection_presence"]
                out["projection_type_loss"] = relation_losses["projection_type"]
                out["projection_ranking_loss"] = relation_losses["projection_ranking"]
                out["projection_presence_precision"] = relation_losses["projection_presence_precision"]
                out["projection_presence_recall"] = relation_losses["projection_presence_recall"]
                out["projection_presence_brier"] = relation_losses["projection_presence_brier"]
                out["projection_pair_coverage"] = relation_losses["projection_pair_coverage"]
                out["projection_annotation_coverage"] = relation_losses[
                    "projection_annotation_coverage"
                ]
                out["projection_type_accuracy"] = relation_losses["projection_type_accuracy"]
        anchor = sum(
            (parameter.reshape(-1)[0] * 0.0 for parameter in self.parameters() if parameter.requires_grad),
            out["base_logits"].sum() * 0.0,
        )
        out["fragment_relation_loss"] = relation_loss
        out["parameter_anchor"] = anchor
        out["h_k"] = encoded["h_k"]
        return out

    def load_global_spectrum_encoder_checkpoint(self, checkpoint_path: str) -> None:
        """Load a current peak/formula-only spectrum encoder checkpoint."""
        payload = torch.load(checkpoint_path, map_location="cpu")
        state = payload.get("encoder_state_dict")
        if not isinstance(state, dict) or not state:
            raise ValueError(f"检查点缺少 encoder_state_dict: {checkpoint_path}")
        config = payload.get("config", {})
        saved_config = config.get("model", {}) if isinstance(config, dict) else {}
        for key, expected in (
            ("hidden_dim", self.global_spectrum_encoder.hidden_dim),
            ("num_layers", self.global_spectrum_encoder.num_layers),
            ("num_heads", self.global_spectrum_encoder.num_heads),
            ("mass_bins", self.global_spectrum_encoder.mass_bins),
        ):
            saved = saved_config.get(key)
            if saved is not None and int(saved) != int(expected):
                raise ValueError(f"检查点 {key}={saved} 与当前编码器 {key}={expected} 不一致")
        if self.encoder_lora_rank > 0:
            missing, unexpected = self.global_spectrum_encoder.load_state_dict(state, strict=False)
            bad_missing = [k for k in missing if not (k.endswith(".lora_A") or k.endswith(".lora_B"))]
            if bad_missing or unexpected:
                raise ValueError(
                    f"全局谱图编码器权重不匹配: missing={bad_missing}, unexpected={unexpected}"
                )
        else:
            self.global_spectrum_encoder.load_state_dict(state, strict=True)
