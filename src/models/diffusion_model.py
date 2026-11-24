"""Spectrum-conditioned graph diffusion with sparse fragment-edge correction."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fragment_relation_encoder import FragmentRelationEncoder, fragment_relation_loss
from src.models.graph_transformer import GraphTransformer
from src.models.global_spectrum_encoder import GlobalSpectrumEncoder


ABLATION_MODES = (
    "global_only",
    "cascade_masked",
    "cascade_unsupervised",
    "cascade_supervised",
)

CASCADE_MODES = frozenset({
    "cascade_masked", "cascade_unsupervised", "cascade_supervised",
})


class FragmentGraphAdapter(nn.Module):
    """Exchange fragment-aware messages across the current parent graph."""

    def __init__(self, hidden: int, bond_dim: int):
        super().__init__()
        self.node_input = nn.Sequential(
            nn.Linear(2 * hidden + 2, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.node_update = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.edge_head = nn.Sequential(
            nn.Linear(2 * hidden + 2 * bond_dim + 2, hidden),
            nn.GELU(), nn.LayerNorm(hidden), nn.Linear(hidden, bond_dim),
        )
        nn.init.zeros_(self.edge_head[-1].weight)
        nn.init.zeros_(self.edge_head[-1].bias)

    def forward(self, parent_nodes, node_mask, base_probs, fragment, t):
        batch, n, hidden = parent_nodes.shape
        valid = node_mask[:, :, None] & node_mask[:, None, :]
        valid = valid & ~torch.eye(n, device=node_mask.device, dtype=torch.bool)
        support = torch.log1p(fragment["edge_support"].float().clamp_min(0))
        state = self.node_input(torch.cat([
            parent_nodes.float(), fragment["node_evidence"].float(),
            fragment["parent_membership"].float().unsqueeze(-1),
            fragment["parent_boundary"].float().unsqueeze(-1),
        ], -1))
        # Both the current model's bond belief and projected fragment evidence
        # participate. Normalization makes message scale stable across graph size.
        weight = ((1 - base_probs[..., 0]) + support.squeeze(-1)) * valid
        message = torch.bmm(weight, state) / weight.sum(-1, keepdim=True).clamp_min(1e-6)
        state = self.node_update(torch.cat([state, message], -1))
        state = state * node_mask.unsqueeze(-1)
        time = t.float().reshape(batch, 1, 1, 1).expand(-1, n, n, -1)
        pair = torch.cat([
            state[:, :, None, :] + state[:, None, :, :],
            state[:, :, None, :] * state[:, None, :, :],
            base_probs.float(), fragment["edge_evidence"].float(), support, time,
        ], -1)
        correction = self.edge_head(pair)
        return correction * valid.unsqueeze(-1)


class FEGDiffModel(nn.Module):
    """Encode fixed spectrum evidence, then correct every reverse-step edge matrix."""

    def __init__(self, config, e_marginals: torch.Tensor, device: torch.device):
        super().__init__()
        self.cfg = config.model
        self.cfg_dataset = config.dataset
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

        finite_parameters = {
            "lambda0": (1.0, 0.0, True),
            "gamma": (2.0, 0.0, True),
            "mass_sigma_ppm": (10.0, 0.0, False),
            "confidence_temperature": (1.0, 0.0, False),
            "confidence_loss_weight": (0.2, 0.0, True),
            "fragment_peak_presence_loss_weight": (0.0, 0.0, True),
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
            message_passes=int(self.cfg.get("fragment_message_passes", 1)),
            graph_conditioned_trust=bool(self.cfg.get("fragment_graph_conditioned_trust", False)),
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
        if self.ablation in CASCADE_MODES:
            # The first corrected prediction must equal the loaded base head.
            nn.init.zeros_(self.edge_corrector[-1].weight)
            nn.init.zeros_(self.edge_corrector[-1].bias)
        self.fragment_graph_adapter = None
        if self.ablation in CASCADE_MODES and bool(self.cfg.get("fragment_graph_correction", False)):
            # Keep the paired experiment's shared initialization and training
            # random stream identical when adding the neutral residual branch.
            with torch.random.fork_rng(devices=[]):
                self.fragment_graph_adapter = FragmentGraphAdapter(hidden, bond_dim)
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
        if self.ablation in CASCADE_MODES:
            self.backbone.eval()
        if self.ablation == "cascade_masked":
            self.fragment_relation_encoder.eval()
        return self

    def encode_condition(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
        node_mask: torch.Tensor,
        conditions: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode the fixed peak list and formula once for an entire reverse chain."""
        batch, peaks, _ = S.shape
        conditions = conditions or {}
        raw_formula = conditions.get("raw_formula", S.new_zeros(batch, 120))
        h_k, g_s = self.global_spectrum_encoder(S, peak_mask, raw_formula)
        if self.ablation in ("global_only", "cascade_masked"):
            # The baseline consumes only g_S. Avoid decoding unused local graphs.
            fragment_graph = {
                "relations": h_k.new_zeros(batch, peaks, peaks, 5),
                "evidence": h_k.new_zeros(batch, peaks, h_k.shape[-1]),
            }
        else:
            fragment_graph = self.fragment_relation_encoder(
                h_k, X, node_mask, peak_mask=peak_mask,
                parent_formula_counts=conditions.get("formula_counts"),
                use_relations=True,
            )
        return {
            "h_k": h_k,
            "g_S": g_s,
            "peak_mask": peak_mask,
            "fragment_local": fragment_graph,
        }

    def _correct_edge_distribution(
        self,
        base_logits: torch.Tensor,
        parent_nodes: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        fragment: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, n, _, de = base_logits.shape
        base_log_probs = F.log_softmax(base_logits.float(), dim=-1)
        global_only = self.ablation == "global_only"
        # Keep the old global_valence_projection key working for saved configs.
        base_valence_projection = bool(
            self.cfg.get("base_valence_projection", False)
            or self.cfg.get("global_valence_projection", False)
        )
        if ((global_only and not base_valence_projection)
                or str(self.cfg.get("guidance", "structured")) == "none"):
            probabilities = base_log_probs.exp()
            zero = parent_nodes.sum() * 0.0
            return base_logits, probabilities, zero, probabilities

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

        if global_only:
            return (
                base_reference_log_probs,
                base_probs,
                parent_nodes.sum() * 0.0,
                base_probs,
            )

        evidence = fragment["edge_evidence"].float()
        support = torch.log1p(fragment["edge_support"].float())
        membership = fragment["parent_membership"].float().clamp(0, 1)
        boundary = fragment["parent_boundary"].float().clamp(0, 1)
        cross_boundary = (
            boundary.unsqueeze(2) * (1 - membership.unsqueeze(1))
            + boundary.unsqueeze(1) * (1 - membership.unsqueeze(2))
        ).clamp(0, 1)
        delta = base_logits.new_zeros(batch, n, n, de, dtype=torch.float32)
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
                delta[:, start:stop] = self.edge_corrector(features)
        delta = (delta + delta.transpose(1, 2)) / 2
        if self.fragment_graph_adapter is not None:
            delta = delta + self.fragment_graph_adapter(
                parent_nodes, node_mask, base_probs, fragment, t
            )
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
            supported = fragment["edge_support"].float() > 0
            delta = delta * supported.to(delta.dtype)
        strength = float(self.cfg.get("lambda0", 1.0)) * (1 - t.float()).clamp(0, 1).pow(
            float(self.cfg.get("gamma", 2.0))
        )
        if global_only:
            strength = torch.zeros_like(strength)
        fusion = str(self.cfg.get("correction_fusion", "logit"))
        if fusion == "evidence":
            presence = torch.expm1(
                -fragment["edge_support"].float().clamp_min(0)
            ).neg().clamp(0, 1)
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
        return corrected_logits, probabilities, delta, base_probs

    def denoise(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
        encoded: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Re-map fixed local fragment graphs and correct the current edge matrix."""
        parent_nodes, _, base_logits = self.backbone(
            X, E, node_mask, t,
            global_cond=encoded["g_S"],
            spectrum_peaks=encoded["h_k"],
            spectrum_peak_mask=encoded["peak_mask"],
        )
        local = encoded["fragment_local"]
        if self.ablation in ("global_only", "cascade_masked"):
            batch, n, _, de = base_logits.shape
            fragment = {
                **local,
                "parent_atom_types": X,
                "membership": X.new_zeros(batch, local["relations"].shape[1], self.fragment_relation_encoder.slots, n),
                "boundary": X.new_zeros(batch, local["relations"].shape[1], self.fragment_relation_encoder.slots, n),
                "parent_membership": X.new_zeros(batch, n),
                "parent_boundary": X.new_zeros(batch, n),
                "node_evidence": parent_nodes.new_zeros(batch, n, parent_nodes.shape[-1]),
                "edge_evidence": base_logits.new_zeros(batch, n, n, de),
                "edge_support": base_logits.new_zeros(batch, n, n, 1),
            }
        else:
            fragment = self.fragment_relation_encoder.map_to_parent(
                local, parent_nodes, X, node_mask,
                project_edges=str(self.cfg.get("guidance", "structured")) != "none",
                t=t,
            )
            slot_weight = fragment.get("projection_slot_weight")
            if slot_weight is None:
                slot_weight = (fragment["choice"].exp() * fragment["confidence"]
                               * fragment["peak_mask"].unsqueeze(-1))
            fragment["parent_membership"] = (
                fragment["membership"] * slot_weight.unsqueeze(-1)
            ).sum((1, 2)).clamp(0, 1)
            fragment["parent_boundary"] = (
                fragment["boundary"] * slot_weight.unsqueeze(-1)
            ).sum((1, 2)).clamp(0, 1)
            fragment["parent_atom_types"] = X

        control = str(self.cfg.get("fragment_evidence_control", "normal"))
        if control != "normal" and self.ablation in ("cascade_unsupervised", "cascade_supervised"):
            fields = ("edge_evidence", "edge_support", "node_evidence",
                      "parent_membership", "parent_boundary")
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
                for key in ("edge_evidence", "edge_support"):
                    shuffled[key] = fragment[key][square, shifted[:, :, None], shifted[:, None, :]]
                fragment = {**fragment, **shuffled}

        (
            corrected_logits,
            guided_probs,
            correction,
            base_probs,
        ) = self._correct_edge_distribution(
            base_logits, parent_nodes, node_mask, t, fragment
        )
        return {
            "base_logits": base_logits,
            "base_probs": base_probs,
            "guided_logits": corrected_logits,
            "guided_probs": guided_probs,
            "edge_correction": correction,
            "fragment_graph": fragment,
            "fragment_evidence": encoded["fragment_local"]["evidence"],
            "fragment_relations": encoded["fragment_local"]["relations"],
            "parent_nodes": parent_nodes,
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
        encoded = self.encode_condition(X, S, peak_mask, node_mask, conditions)
        out = self.denoise(X, E, node_mask, t, encoded)
        relation_loss = out["base_logits"].sum() * 0.0
        if (supervision is not None
                and self.ablation == "cascade_supervised"):
            with torch.autocast(device_type=X.device.type, enabled=False):
                relation_losses = fragment_relation_loss(
                    self.fragment_relation_encoder, out["fragment_graph"], supervision, self.cfg
                )
                relation_loss = relation_losses["total"]
                out["fragment_mapping_loss"] = relation_losses["mapping"]
                out["fragment_local_atom_loss"] = relation_losses["local_atom"]
                out["fragment_local_activity_loss"] = relation_losses["local_activity"]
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
        self.global_spectrum_encoder.load_state_dict(state, strict=True)
