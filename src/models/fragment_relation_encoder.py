"""Peak-to-fragment local graph encoder and sparse parent-edge evidence projection."""
from __future__ import annotations

import math
import re
from contextlib import nullcontext
from functools import lru_cache

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.datasets.condition_vocab import FORMULA_ATOM_TYPES, FORMULA_ELEMENTS


FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def _formula_vector(counts: dict[str, int]) -> tuple[int, ...]:
    return tuple(int(counts.get(element, 0)) for element in FORMULA_ELEMENTS)


NEUTRAL_LOSSES = {
    "H2": _formula_vector({"H": 2}),
    "H2O": _formula_vector({"H": 2, "O": 1}),
    "CO": _formula_vector({"C": 1, "O": 1}),
    "CO2": _formula_vector({"C": 1, "O": 2}),
    "NH3": _formula_vector({"N": 1, "H": 3}),
    "CH2O": _formula_vector({"C": 1, "H": 2, "O": 1}),
}
NEUTRAL_LOSS_SET = frozenset(NEUTRAL_LOSSES.values())
_SLOT_ASSIGNMENT_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}

_ELEMENT_MASS_BY_SYMBOL = {
    "C": 12.000000, "N": 14.003074, "O": 15.994915, "S": 31.972071,
    "P": 30.973762, "F": 18.998403, "Cl": 34.968853, "Br": 78.918337,
    "I": 126.904473, "B": 11.009305, "Si": 27.976927, "Se": 79.916521,
    "As": 74.921595, "Ag": 106.905092, "Au": 196.966570, "Co": 58.933194,
    "Cu": 62.929597, "Fe": 55.934937, "Pt": 194.964791, "Sn": 119.902195,
    "V": 50.943957, "D": 2.014102, "H": 1.007825,
}
FORMULA_ELEMENT_MASSES = tuple(_ELEMENT_MASS_BY_SYMBOL[el] for el in FORMULA_ELEMENTS)


@lru_cache(maxsize=16384)
def _parse_fragment_formula_str(value: str):
    """Cached parser for fragment formula strings."""
    text = value.strip()
    if not text:
        return None
    text = text.replace("[", "").replace("]", "").replace("·", "")
    text = re.sub(r"(?:\^?\d*[+-]|[+-]\d*)$", "", text)
    parts = FORMULA_TOKEN.findall(text)
    if not parts or "".join(element + count for element, count in parts) != text:
        return None
    counts = {element: 0 for element in FORMULA_ELEMENTS}
    for element, count in parts:
        if element not in counts:
            return None
        try:
            atom_count = int(count or 1)
        except (ValueError, OverflowError):
            return None
        if atom_count < 0 or atom_count > 10000:
            return None
        counts[element] += atom_count
        if counts[element] > 10000:
            return None
    return tuple(counts[element] for element in FORMULA_ELEMENTS)


def parse_fragment_formula(value):
    """Parse a supported fragment formula into C,N,O,S,P,F,Cl,Br,H counts."""
    if not isinstance(value, str):
        return None
    return _parse_fragment_formula_str(value)


def _compute_molecular_blueprint_targets(
    X: torch.Tensor,
    A: torch.Tensor,
    node_mask: torch.Tensor,
    atom_types: tuple[str, ...] | list[str] | None = None,
) -> torch.Tensor:
    """Compute exact 12-dim molecular blueprint targets in log1p(count) space:
      [0] num_rings      [1] r5 (5-rings)   [2] r6 (6-rings)   [3] r7p (7+ rings)
      [4] num_bridged    [5] num_arom_rings [6] num_C=O        [7] num_C-O/-OH
      [8] num_C-N/C=N    [9] num_C=C        [10] num_triple    [11] num_branch_C (deg>=3)
    Computed strictly from training ground-truth graphs (X, A); never used at inference.
    """
    from rdkit import Chem

    atypes = tuple(atom_types) if atom_types is not None else FORMULA_ATOM_TYPES
    idx_c = atypes.index("C") if "C" in atypes else 0
    idx_n = atypes.index("N") if "N" in atypes else 1
    idx_o = atypes.index("O") if "O" in atypes else 2

    bs = X.shape[0]
    x_cls = X.detach().argmax(dim=-1).cpu().numpy()
    a_cls = A.detach().argmax(dim=-1).cpu().numpy()
    n_cnts = node_mask.detach().bool().sum(dim=-1).cpu().tolist()

    bond_map = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
    }
    targets = np.zeros((bs, 12), dtype=np.float32)
    for b in range(bs):
        n = int(n_cnts[b])
        if n <= 0:
            continue
        xc = x_cls[b, :n]
        ac = a_cls[b, :n, :n]
        # Bond-type & branching counts (exact)
        deg = (ac > 0).sum(axis=1)
        n_branch_c = int(((xc == idx_c) & (deg >= 3)).sum())
        iu, ju = np.triu_indices(n, k=1)
        bt = ac[iu, ju]
        xi, xj = xc[iu], xc[ju]
        is_co = ((xi == idx_c) & (xj == idx_o)) | ((xi == idx_o) & (xj == idx_c))
        is_cn = ((xi == idx_c) & (xj == idx_n)) | ((xi == idx_n) & (xj == idx_c))
        is_cc = (xi == idx_c) & (xj == idx_c)
        n_co_dbl = int((is_co & (bt == 2)).sum())
        n_co_sng = int((is_co & (bt == 1)).sum())
        n_cn = int((is_cn & (bt > 0)).sum())
        n_cc_dbl = int((is_cc & (bt == 2)).sum())
        n_triple = int((bt == 3).sum())

        # Exact ring topology & aromatic rings via RDKit RWMol
        n_rings = max(0, int((bt > 0).sum()) - n + 1)
        r5 = r6 = r7p = n_brg = n_arom = 0
        try:
            rw = Chem.RWMol()
            for a_i in range(n):
                sym = atypes[int(xc[a_i])] if int(xc[a_i]) < len(atypes) else "C"
                if sym == "D":
                    sym = "H"
                rw.AddAtom(Chem.Atom(sym))
            nz = np.nonzero(bt > 0)[0]
            for idx_e in nz:
                btype = bond_map.get(int(bt[idx_e]))
                if btype is not None:
                    rw.AddBond(int(iu[idx_e]), int(ju[idx_e]), btype)
            mol = rw.GetMol()
            Chem.FastFindRings(mol)
            ri = mol.GetRingInfo()
            ar = ri.AtomRings()
            n_rings = len(ar)
            r5 = sum(1 for r in ar if len(r) == 5)
            r6 = sum(1 for r in ar if len(r) == 6)
            r7p = sum(1 for r in ar if len(r) >= 7)
            n_brg = sum(1 for a_i in range(n) if ri.NumAtomRings(a_i) >= 2)
            try:
                Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_SETAROMATICITY)
                n_arom = sum(1 for r in ar if all(mol.GetAtomWithIdx(a_i).GetIsAromatic() for a_i in r))
            except Exception:
                n_arom = 0
        except Exception:
            pass
        targets[b] = [
            n_rings, r5, r6, r7p, n_brg, n_arom,
            n_co_dbl, n_co_sng, n_cn, n_cc_dbl, n_triple, n_branch_c,
        ]
    return torch.log1p(torch.from_numpy(targets).clamp_min(0.0))


class FragmentRelationEncoder(nn.Module):
    """Predict a few local fragment graphs per peak and relate peaks sparsely.

    Spectrum-dependent local graphs and the peak relation graph are encoded once.
    Mapping to parent atom slots is recomputed from the current denoiser node states;
    only top-k local-to-parent assignments and a single aggregated parent edge
    evidence matrix are materialized.
    """

    relation_names = (
        "shared_substructure", "left_contains_right", "right_contains_left",
        "left_to_right_neutral_loss", "right_to_left_neutral_loss",
    )

    def __init__(
        self,
        hidden_dim: int,
        atom_dim: int,
        bond_dim: int,
        slots: int = 4,
        local_nodes: int = 32,
        relation_neighbors: int = 8,
        mapping_topk: int = 4,
        max_local_edges: int = 64,
        projection_peak_chunk: int = 8,
        atom_types: list[str] | None = None,
        confidence_temperature: float = 1.0,
        local_bond_peak_chunk: int = 16,
        checkpoint_local_bond: bool = False,
        activation_checkpoint_local_bond_final: bool = True,
        factorized_local_bond_decoder: bool = True,
        hypothesis_topk: int = 0,
        mapping_temperature: float = 1.0,
        mapping_assignment: str = "partial_sinkhorn",
        mapping_sinkhorn_iterations: int = 8,
        mapping_unmatched_bias: float = 0.0,
        learnable_dustbin: bool = False,
        message_passes: int = 1,
        signed_evidence_enabled: bool = False,
        parent_formula_conditioning: bool = False,
        mapping_element_compatibility_scale: float = 1.0,
        separate_peak_presence_head: bool = False,
        peak_relation_presence_residual: bool = False,
        structure_aware_projection_enabled: bool = False,
        structure_align_beta_init: float = 0.0,
        peak_adapter_layers: int = 0,
        peak_adapter_dropout: float = 0.0,
        peak_input_phys_enabled: bool = False,
        peak_presence_formula_conditioning: bool = False,
        physical_mass_relation_enabled: bool = False,
        peak_presence_phys_v2_enabled: bool = False,
        tree_consistent_projection_enabled: bool = False,
        global_blueprint_enabled: bool = False,
    ):
        super().__init__()
        if confidence_temperature <= 0 or not math.isfinite(confidence_temperature):
            raise ValueError("confidence_temperature 必须是有限正数")
        if mapping_temperature <= 0 or not math.isfinite(mapping_temperature):
            raise ValueError("mapping_temperature 必须是有限正数")
        if mapping_assignment not in (
            "independent", "sinkhorn", "capacity_constrained", "partial_sinkhorn"
        ):
            raise ValueError(
                "mapping_assignment 必须为 independent、sinkhorn、capacity_constrained 或 partial_sinkhorn"
            )
        self.slots = max(1, int(slots))
        self.local_nodes = max(2, int(local_nodes))
        self.relation_neighbors = max(1, int(relation_neighbors))
        self.mapping_topk = max(1, int(mapping_topk))
        self.max_local_edges = max(1, min(int(max_local_edges), self.local_nodes * (self.local_nodes - 1) // 2))
        self.projection_peak_chunk = max(1, int(projection_peak_chunk))
        self.local_bond_peak_chunk = max(1, int(local_bond_peak_chunk))
        self.checkpoint_local_bond = bool(checkpoint_local_bond)
        self.activation_checkpoint_local_bond_final = bool(
            activation_checkpoint_local_bond_final
        )
        self.factorized_local_bond_decoder = bool(factorized_local_bond_decoder)
        self.hypothesis_topk = max(0, int(hypothesis_topk))
        self.mapping_temperature = float(mapping_temperature)
        self.mapping_assignment = str(mapping_assignment)
        self.mapping_sinkhorn_iterations = max(
            1, int(mapping_sinkhorn_iterations)
        )
        if not math.isfinite(mapping_unmatched_bias):
            raise ValueError("mapping_unmatched_bias 必须为有限数")
        self.mapping_unmatched_bias = float(mapping_unmatched_bias)
        self.learnable_dustbin = bool(learnable_dustbin)
        self.message_passes = max(1, int(message_passes))
        self.signed_evidence_enabled = bool(signed_evidence_enabled)
        self.parent_formula_conditioning = bool(parent_formula_conditioning)
        if not math.isfinite(mapping_element_compatibility_scale) or mapping_element_compatibility_scale < 0:
            raise ValueError("mapping_element_compatibility_scale 必须为非负有限数")
        self.mapping_element_compatibility_scale = float(mapping_element_compatibility_scale)
        self.separate_peak_presence_head = bool(separate_peak_presence_head)
        self.peak_relation_presence_residual = bool(peak_relation_presence_residual)
        self.structure_aware_projection_enabled = bool(structure_aware_projection_enabled)
        self.structure_align_beta_init = float(structure_align_beta_init)
        self.peak_adapter_layers = max(0, int(peak_adapter_layers))
        self.peak_adapter_dropout = float(peak_adapter_dropout)
        self.peak_input_phys_enabled = bool(peak_input_phys_enabled)
        self.peak_presence_formula_conditioning = bool(peak_presence_formula_conditioning)
        self.physical_mass_relation_enabled = bool(physical_mass_relation_enabled)
        self.peak_presence_phys_v2_enabled = bool(peak_presence_phys_v2_enabled)
        self.tree_consistent_projection_enabled = bool(tree_consistent_projection_enabled)
        self.register_buffer(
            "formula_element_masses",
            torch.tensor(FORMULA_ELEMENT_MASSES, dtype=torch.float32),
            persistent=False,
        )
        self.temperature = float(confidence_temperature)
        self.atom_types = tuple(atom_types or FORMULA_ATOM_TYPES)
        if self.atom_types != FORMULA_ATOM_TYPES:
            raise ValueError(
                "atom_types 顺序必须与 condition_vocab.FORMULA_ATOM_TYPES 一致，"
                "以保证元素组成监督逐列对齐"
            )
        self.atom_dim = int(atom_dim)
        self.bond_dim = int(bond_dim)
        self.hidden_dim = int(hidden_dim)

        if self.peak_input_phys_enabled:
            self.peak_input_phys_proj = nn.Sequential(
                nn.Linear(9, hidden_dim),
                nn.GELU(),
                nn.Dropout(self.peak_adapter_dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            nn.init.zeros_(self.peak_input_phys_proj[-1].weight)
            nn.init.zeros_(self.peak_input_phys_proj[-1].bias)
            self.peak_input_formula_proj = nn.Linear(len(FORMULA_ELEMENTS), hidden_dim)
            nn.init.zeros_(self.peak_input_formula_proj.weight)
            nn.init.zeros_(self.peak_input_formula_proj.bias)
        else:
            self.peak_input_phys_proj = None
            self.peak_input_formula_proj = None

        if self.peak_adapter_layers > 0:
            adapter_heads = max(4, hidden_dim // 64)
            adapter_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=adapter_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=self.peak_adapter_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.peak_adapter = nn.TransformerEncoder(
                adapter_layer, num_layers=self.peak_adapter_layers
            )
            self.peak_adapter_norm = nn.LayerNorm(hidden_dim)
        else:
            self.peak_adapter = None
            self.peak_adapter_norm = None

        self.relation_head = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 3)
        )
        if self.physical_mass_relation_enabled:
            # 14 canonical MS/MS neutral-loss masses (Da):
            # CH2, CH3, CH4, NH3, H2O, C2H2, CO, C2H4, CH2O, CH3OH, C2H2O, CO2, HCOOH, SO2
            self.register_buffer(
                "neutral_loss_masses",
                torch.tensor(
                    [
                        14.0157, 15.0235, 16.0313, 17.0265, 18.0106,
                        26.0157, 27.9949, 28.0313, 30.0106, 32.0262,
                        42.0106, 43.9898, 46.0055, 63.9619,
                    ],
                    dtype=torch.float32,
                ),
            )
            self.relation_mass_proj = nn.Linear(16, 3)
            nn.init.zeros_(self.relation_mass_proj.weight)
            nn.init.zeros_(self.relation_mass_proj.bias)
            if self.peak_presence_phys_v2_enabled:
                self.peak_presence_phys_proj = None
                self.peak_presence_phys_mlp = nn.Sequential(
                    nn.Linear(9, 32),
                    nn.GELU(),
                    nn.Linear(32, 1),
                )
                nn.init.zeros_(self.peak_presence_phys_mlp[-1].weight)
                nn.init.zeros_(self.peak_presence_phys_mlp[-1].bias)
            else:
                self.peak_presence_phys_proj = nn.Linear(5, 1)
                nn.init.zeros_(self.peak_presence_phys_proj.weight)
                nn.init.zeros_(self.peak_presence_phys_proj.bias)
                self.peak_presence_phys_mlp = None
        else:
            self.relation_mass_proj = None
            self.peak_presence_phys_proj = None
            self.peak_presence_phys_mlp = None
        self.relation_value = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in self.relation_names
        )
        self.relation_norm = nn.LayerNorm(hidden_dim)
        self.slot_query = nn.Linear(hidden_dim, hidden_dim)
        self.slot_seed = nn.Parameter(torch.randn(self.slots, hidden_dim) / math.sqrt(hidden_dim))
        if self.parent_formula_conditioning:
            self.parent_formula_proj = nn.Linear(len(FORMULA_ELEMENTS), hidden_dim)
            nn.init.zeros_(self.parent_formula_proj.weight)
            nn.init.zeros_(self.parent_formula_proj.bias)
        else:
            self.parent_formula_proj = None
        self.choice_head = nn.Linear(hidden_dim, 1)
        self.confidence_head = nn.Linear(hidden_dim, 1)
        self.peak_presence_head = (
            nn.Sequential(
                nn.Dropout(self.peak_adapter_dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(self.peak_adapter_dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
            if self.separate_peak_presence_head
            else None
        )
        self.peak_relation_presence_proj = (
            nn.Linear(len(self.relation_names), 1)
            if (self.peak_presence_head is not None and self.peak_relation_presence_residual)
            else None
        )
        if self.peak_relation_presence_proj is not None:
            nn.init.zeros_(self.peak_relation_presence_proj.weight)
            nn.init.zeros_(self.peak_relation_presence_proj.bias)
        if self.peak_presence_head is not None and self.peak_presence_formula_conditioning:
            self.peak_presence_formula_proj = nn.Linear(len(FORMULA_ELEMENTS), hidden_dim)
            nn.init.zeros_(self.peak_presence_formula_proj.weight)
            nn.init.zeros_(self.peak_presence_formula_proj.bias)
        else:
            self.peak_presence_formula_proj = None
        self.structure_align_beta = (
            nn.Parameter(torch.tensor(self.structure_align_beta_init, dtype=torch.float32))
            if self.structure_aware_projection_enabled
            else None
        )
        self.tree_proj_gamma = (
            nn.Parameter(torch.zeros((), dtype=torch.float32))
            if self.tree_consistent_projection_enabled
            else None
        )
        self.local_position = nn.Parameter(
            torch.randn(self.local_nodes, hidden_dim) / math.sqrt(hidden_dim)
        )
        self.local_init = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.local_atom_head = nn.Linear(hidden_dim, atom_dim)
        self.local_active_head = nn.Linear(hidden_dim, 1)
        self.local_boundary_head = nn.Linear(hidden_dim, 1)
        self.local_edge_mlp = nn.Sequential(
            nn.Linear(4 * hidden_dim, 2 * hidden_dim), nn.GELU(), nn.Linear(2 * hidden_dim, bond_dim)
        )
        self.local_message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.hydrogen_head = nn.Linear(hidden_dim, 1)
        self.parent_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.local_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mapping_norm = math.sqrt(hidden_dim)

        self.register_buffer("upper_local_i", torch.triu_indices(self.local_nodes, self.local_nodes, offset=1)[0])
        self.dustbin_head = nn.Linear(hidden_dim, 1) if self.learnable_dustbin else None
        if self.dustbin_head is not None:
            nn.init.zeros_(self.dustbin_head.weight)
            nn.init.zeros_(self.dustbin_head.bias)
        self.register_buffer("upper_local_j", torch.triu_indices(self.local_nodes, self.local_nodes, offset=1)[1])
        # 10 diagnostic neutral-loss masses (Da): CH3, NH3, H2O, CO, CH2O, CH3OH, HCl, C2H2O, CO2, HCOOH
        self.register_buffer(
            "nl_cal_masses",
            torch.tensor(
                [15.0235, 17.0265, 18.0106, 27.9949, 30.0106, 32.0262, 35.9767, 42.0106, 43.9898, 46.0055],
                dtype=torch.float32,
            ),
        )
        self.global_blueprint_enabled = bool(global_blueprint_enabled)
        if self.global_blueprint_enabled:
            self.blueprint_pool_attn = nn.Linear(hidden_dim + 1, 1)
            bp_in_dim = hidden_dim + len(FORMULA_ELEMENTS) + 1 + 10
            self.blueprint_head = nn.Sequential(
                nn.Linear(bp_in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.blueprint_pred = nn.Linear(hidden_dim, 12)
        else:
            self.blueprint_pool_attn = None
            self.blueprint_head = None
            self.blueprint_pred = None

    def _relation_graph(
        self,
        peaks: torch.Tensor,
        peak_mask: torch.Tensor,
        raw_peaks: torch.Tensor | None = None,
    ):
        batch, count, hidden = peaks.shape
        orig_batch = batch
        orig_parent_formula_counts = parent_formula_counts
        left = peaks[:, :, None, :].expand(-1, -1, count, -1)
        right = peaks[:, None, :, :].expand(-1, count, -1, -1)
        raw = self.relation_head(torch.cat([left, right, left * right, (left - right).abs()], -1))
        if self.relation_mass_proj is not None and raw_peaks is not None:
            mz = raw_peaks[:, :count, 0].float()
            diff_signed = mz[:, :, None] - mz[:, None, :]
            diff_abs = diff_signed.abs()
            nl_match = torch.exp(
                -0.5 * ((diff_abs.unsqueeze(-1) - self.neutral_loss_masses.view(1, 1, 1, -1)) / 0.05).square()
            )
            mass_feats = torch.cat(
                [
                    nl_match,
                    (torch.log1p(diff_abs) / 6.0).unsqueeze(-1),
                    (diff_signed / 500.0).clamp(-2.0, 2.0).unsqueeze(-1),
                ],
                dim=-1,
            ).to(raw.dtype)
            raw = raw + self.relation_mass_proj(mass_feats)
        shared = (raw[..., 0] + raw[..., 0].transpose(1, 2)) / 2
        logits = torch.stack([
            shared,
            raw[..., 1], raw[..., 1].transpose(1, 2),
            raw[..., 2], raw[..., 2].transpose(1, 2),
        ], -1)
        valid = peak_mask[:, :, None] & peak_mask[:, None, :]
        valid &= ~torch.eye(count, device=peaks.device, dtype=torch.bool)
        probabilities = logits.sigmoid() * valid.unsqueeze(-1)

        # Keep a sparse top-neighbor graph per relation channel.
        sparse = torch.zeros_like(probabilities)
        k = min(self.relation_neighbors, max(count - 1, 1))
        values, indices = probabilities.topk(k, dim=2)
        keep = torch.zeros_like(probabilities, dtype=torch.bool).scatter_(2, indices, True)
        sparse = probabilities * keep
        # Shared-substructure evidence is undirected.
        shared_sparse = torch.maximum(sparse[..., 0], sparse[..., 0].transpose(1, 2))
        sparse = torch.cat([shared_sparse.unsqueeze(-1), sparse[..., 1:]], -1)
        sparse = sparse * valid.unsqueeze(-1)

        messages = torch.zeros_like(peaks)
        for relation_type, value_layer in enumerate(self.relation_value):
            weights = sparse[..., relation_type]
            values = value_layer(peaks)
            messages = messages + torch.bmm(weights, values) / weights.sum(-1, keepdim=True).clamp_min(1.0)
        relational_peaks = self.relation_norm(peaks + messages / len(self.relation_value))
        relational_peaks = relational_peaks * peak_mask.unsqueeze(-1)
        return sparse, probabilities, logits, relational_peaks

    def _local_bond_logits(
        self,
        nodes: torch.Tensor,
        slot: torch.Tensor,
        *,
        checkpoint_override: bool | None = None,
    ) -> torch.Tensor:
        """Decode local atom pairs in peak chunks to bound the MLP activation size."""
        batch, peaks, slots, local_count, _ = nodes.shape

        def decode(node_chunk: torch.Tensor, slot_chunk: torch.Tensor) -> torch.Tensor:
            if self.factorized_local_bond_decoder:
                return self._decode_factorized_local_bonds(node_chunk, slot_chunk)
            left = node_chunk.unsqueeze(-2).expand(-1, -1, -1, -1, local_count, -1)
            right = node_chunk.unsqueeze(-3).expand(-1, -1, -1, local_count, -1, -1)
            slot_pair = slot_chunk[..., None, None, :].expand_as(left)
            features = torch.cat([left, right, left * right, slot_pair], -1)
            return self.local_edge_mlp(features)

        chunks = []
        for start in range(0, peaks, self.local_bond_peak_chunk):
            stop = min(peaks, start + self.local_bond_peak_chunk)
            node_chunk = nodes[:, start:stop]
            slot_chunk = slot[:, start:stop]
            checkpoint_enabled = (
                self.checkpoint_local_bond
                if checkpoint_override is None else checkpoint_override
            )
            if checkpoint_enabled and self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(decode, node_chunk, slot_chunk, use_reentrant=False))
            else:
                chunks.append(decode(node_chunk, slot_chunk))
        if not chunks:
            return nodes.new_zeros(batch, 0, slots, local_count, local_count, self.bond_dim)
        return torch.cat(chunks, dim=1)

    def _decode_factorized_local_bonds(
        self, nodes: torch.Tensor, slot: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the same symmetrized edge MLP with shared node projections.

        The first linear layer receives [left, right, left*right, slot]. Its
        node and slot projections are pair independent, so compute them once.
        Pair products are evaluated for one triangle; both orientations still
        pass through GELU and the output layer before their logits are averaged.
        """
        batch, peaks, slots, local_count, hidden = nodes.shape
        linear_in, activation, linear_out = self.local_edge_mlp
        autocast_enabled = nodes.device.type == "cuda" and torch.is_autocast_enabled()
        feature_dtype = (
            torch.get_autocast_gpu_dtype() if autocast_enabled else nodes.dtype
        )
        node_values = nodes.to(dtype=feature_dtype)
        slot_values = slot.to(dtype=feature_dtype)

        # Keep split projections in native AMP dtype (BF16 on Tensor Cores)
        # instead of forcing FP32 matmuls, cutting local bond decode time & VRAM
        # by 2x-3x across Stage 2A, Stage 2B, Stage 3, and inference.
        weight = linear_in.weight.to(dtype=feature_dtype)
        left_weight, right_weight, product_weight, slot_weight = weight.split(
            hidden, dim=1
        )
        upper_i = self.upper_local_i
        upper_j = self.upper_local_j
        pair_i = upper_i
        pair_j = upper_j
        pair_left = node_values.index_select(-2, pair_i)
        pair_right = node_values.index_select(-2, pair_j)
        pair_product = pair_left * pair_right

        left_projection = F.linear(node_values, left_weight)
        right_projection = F.linear(node_values, right_weight)
        slot_projection = F.linear(slot_values, slot_weight)
        product_projection = F.linear(pair_product, product_weight)

        left_i = left_projection.index_select(-2, pair_i)
        right_i = right_projection.index_select(-2, pair_i)
        left_j = left_projection.index_select(-2, pair_j)
        right_j = right_projection.index_select(-2, pair_j)
        shared = product_projection + slot_projection.unsqueeze(-2)
        if linear_in.bias is not None:
            shared = shared + linear_in.bias.to(dtype=feature_dtype)
        logits_ij = shared + left_i + right_j
        logits_ji = shared + left_j + right_i
        oriented = torch.stack((logits_ij, logits_ji), dim=-2).reshape(
            batch, peaks, slots, -1, 2 * hidden
        )
        oriented = activation(oriented)
        oriented = linear_out(oriented)
        oriented = oriented.reshape(
            batch, peaks, slots, pair_i.numel(), 2, self.bond_dim
        )
        symmetric_logits = oriented.mean(dim=-2)

        flat_logits = torch.zeros(
            batch, peaks, slots, local_count * local_count, self.bond_dim,
            device=nodes.device, dtype=feature_dtype,
        )
        symmetric_indices = torch.cat((
            upper_i * local_count + upper_j,
            upper_j * local_count + upper_i,
        ))
        symmetric_values = torch.cat((symmetric_logits, symmetric_logits), dim=-2)
        flat_logits = flat_logits.index_copy(-2, symmetric_indices, symmetric_values)
        return flat_logits.reshape(
            batch, peaks, slots, local_count, local_count, self.bond_dim
        )

    def _build_peak_phys_features(
        self,
        raw_peaks: torch.Tensor,
        peak_mask: torch.Tensor,
        parent_formula_counts: torch.Tensor | None,
        count: int,
    ) -> torch.Tensor:
        mz_raw = raw_peaks[:, :count, 0].float()
        # Per-spectrum max-intensity normalization recovers exact [0, 1] relative
        # intensity even when select_peaks() divided by a low-m/z noise peak
        # (~79% of spectra with <=64 peaks), without modifying frozen Stage 1 inputs.
        inten_raw = raw_peaks[:, :count, 1].float().clamp_min(0.0)
        inten_max = (inten_raw * peak_mask.float()).amax(dim=1, keepdim=True).clamp_min(1e-6)
        inten_p = (inten_raw / inten_max).clamp(0.0, 1.0)
        inten_sum = (inten_p * peak_mask.float()).sum(dim=1, keepdim=True).clamp_min(1e-6)
        if parent_formula_counts is not None:
            parent_mass = (
                parent_formula_counts.float()
                * self.formula_element_masses.to(raw_peaks.device)
            ).sum(dim=-1, keepdim=True).clamp_min(10.0)
        else:
            parent_mass = mz_raw.max(dim=1, keepdim=True).values.clamp_min(10.0)
        valid_cnt = peak_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        inten_masked = inten_p.masked_fill(~peak_mask, -1.0)
        inten_rank = (
            ((inten_masked.unsqueeze(2) > inten_masked.unsqueeze(1)) & peak_mask.unsqueeze(1))
            .float()
            .sum(dim=2)
            / valid_cnt
        ).clamp(0.0, 1.0)
        return torch.stack(
            [
                (mz_raw / 500.0).clamp(0.0, 4.0),
                (mz_raw / parent_mass).clamp(0.0, 1.5),
                ((parent_mass - mz_raw) / 500.0).clamp(-1.0, 3.0),
                (mz_raw > parent_mass + 2.5).float(),
                ((mz_raw - (parent_mass + 1.0078)).abs() < 2.5).float(),
                torch.sqrt(inten_p + 1e-8),
                torch.log1p(10.0 * inten_p) / 2.5,
                (inten_p / inten_sum).clamp(0.0, 1.0),
                inten_rank,
            ],
            dim=-1,
        )

    def forward(
        self,
        peaks: torch.Tensor,
        parent_atom_types: torch.Tensor,
        node_mask: torch.Tensor,
        peak_mask: torch.Tensor | None = None,
        parent_formula_counts: torch.Tensor | None = None,
        use_relations: bool = True,
        local_peak_indices: list[list[int]] | None = None,
        early_topk_conf: int = 0,
        early_topk_presence: int = 0,
        early_topk_clean_pres_gate: bool = False,
        raw_peaks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch, count, hidden = peaks.shape
        orig_batch = batch
        orig_parent_formula_counts = parent_formula_counts
        n = parent_atom_types.shape[1]
        if peak_mask is None:
            peak_mask = torch.ones(batch, count, dtype=torch.bool, device=peaks.device)
        phys_feats9_cached = None
        if raw_peaks is not None and (
            self.peak_input_phys_proj is not None or self.peak_presence_phys_mlp is not None
        ):
            phys_feats9_cached = self._build_peak_phys_features(
                raw_peaks, peak_mask, parent_formula_counts, count
            )
        if self.peak_input_phys_proj is not None and phys_feats9_cached is not None:
            peaks = peaks + self.peak_input_phys_proj(phys_feats9_cached.to(peaks.dtype))
            if self.peak_input_formula_proj is not None and parent_formula_counts is not None:
                pf_in = self.peak_input_formula_proj(
                    torch.log1p(parent_formula_counts.float().clamp_min(0))
                ).to(peaks.dtype)
                peaks = peaks + pf_in[:, None, :]
            peaks = peaks * peak_mask.unsqueeze(-1)
        if self.peak_adapter is not None:
            safe_pm = peak_mask.bool().clone()
            empty_pm = ~safe_pm.any(dim=-1)
            safe_pm[:, 0] |= empty_pm
            adapted = self.peak_adapter(
                peaks.masked_fill(~peak_mask.unsqueeze(-1), 0.0),
                src_key_padding_mask=~safe_pm,
            )
            peaks = self.peak_adapter_norm(peaks + adapted) * peak_mask.unsqueeze(-1)
        sparse_relations, relations, relation_logits, relational_peaks = self._relation_graph(
            peaks, peak_mask, raw_peaks=raw_peaks
        )
        if not use_relations:
            sparse_relations = torch.zeros_like(sparse_relations)
            relations = torch.zeros_like(relations)
            relational_peaks = peaks * peak_mask.unsqueeze(-1)

        # Keep the complete spectrum relation graph, then compact only the
        # independent per-peak local heads whose labels enter stage-2 loss.
        sparse_batch_index = sparse_peak_index = None
        early_peak_indices = None
        full_relations = relations
        full_sparse_relations = sparse_relations
        full_relation_logits = relation_logits
        full_relational_peaks = relational_peaks
        full_peak_mask = peak_mask
        if self.peak_presence_head is not None:
            pres_in = full_relational_peaks
            if self.peak_presence_formula_proj is not None and parent_formula_counts is not None:
                pres_fctx = self.peak_presence_formula_proj(
                    torch.log1p(parent_formula_counts.float().clamp_min(0))
                ).to(pres_in.dtype)
                pres_in = pres_in + pres_fctx[:, None, :]
            peak_presence_logits = self.peak_presence_head(pres_in).squeeze(-1)
            if self.peak_relation_presence_proj is not None:
                rel_denom = full_peak_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
                rel_strength = (full_sparse_relations.float().sum(dim=2) / rel_denom).to(
                    peak_presence_logits.dtype
                )
                peak_presence_logits = (
                    peak_presence_logits
                    + self.peak_relation_presence_proj(rel_strength).squeeze(-1)
                )
            if self.peak_presence_phys_mlp is not None and phys_feats9_cached is not None:
                peak_presence_logits = (
                    peak_presence_logits
                    + self.peak_presence_phys_mlp(
                        phys_feats9_cached.to(peak_presence_logits.dtype)
                    ).squeeze(-1)
                )
            elif self.peak_presence_phys_proj is not None and raw_peaks is not None:
                mz_p = (raw_peaks[:, :count, 0].float() / 500.0).clamp(0.0, 4.0)
                inten_raw = raw_peaks[:, :count, 1].float().clamp_min(0.0)
                inten_max = (inten_raw * full_peak_mask.float()).amax(dim=1, keepdim=True).clamp_min(1e-6)
                inten_p = (inten_raw / inten_max).clamp(0.0, 1.0)
                inten_sum = (inten_p * full_peak_mask.float()).sum(dim=1, keepdim=True).clamp_min(1e-6)
                phys_feats = torch.stack(
                    [
                        mz_p,
                        inten_p,
                        torch.sqrt(inten_p + 1e-8),
                        torch.log1p(10.0 * inten_p) / 2.5,
                        (inten_p / inten_sum).clamp(0.0, 1.0),
                    ],
                    dim=-1,
                ).to(peak_presence_logits.dtype)
                peak_presence_logits = (
                    peak_presence_logits
                    + self.peak_presence_phys_proj(phys_feats).squeeze(-1)
                )
            full_peak_presence = peak_presence_logits.sigmoid()
        else:
            full_peak_presence = None
        sliced_peak_presence = full_peak_presence
        full_confidence = None
        if local_peak_indices is not None:
            pairs = [
                (sample_index, int(peak_index))
                for sample_index, sample_peaks in enumerate(local_peak_indices)
                for peak_index in sample_peaks
                if 0 <= int(peak_index) < count
            ]
            if pairs:
                # Compute lightweight full-spectrum peak confidence before sparse
                # compaction so unannotated noise peaks still receive peak-presence
                # negative supervision without decoding 32x32 local bond tensors.
                full_slot_in = self.slot_query(full_relational_peaks).unsqueeze(2) + self.slot_seed
                if self.parent_formula_proj is not None and parent_formula_counts is not None:
                    full_fctx = self.parent_formula_proj(
                        torch.log1p(parent_formula_counts.float().clamp_min(0))
                    ).to(full_slot_in.dtype)
                    full_slot_in = full_slot_in + full_fctx[:, None, None, :]
                full_slot = F.gelu(full_slot_in)
                full_confidence = (
                    self.confidence_head(full_slot).squeeze(-1) / self.temperature
                ).sigmoid()
                sparse_batch_index = torch.as_tensor(
                    [sample_index for sample_index, _ in pairs],
                    dtype=torch.long, device=peaks.device,
                )
                sparse_peak_index = torch.as_tensor(
                    [peak_index for _, peak_index in pairs],
                    dtype=torch.long, device=peaks.device,
                )
                relational_peaks = relational_peaks[
                    sparse_batch_index, sparse_peak_index
                ].unsqueeze(1)
                peak_mask = peak_mask[
                    sparse_batch_index, sparse_peak_index
                ].unsqueeze(1)
                if parent_formula_counts is not None:
                    parent_formula_counts = parent_formula_counts.index_select(
                        0, sparse_batch_index
                    )
                batch, count = len(pairs), 1
        elif (early_topk_conf > 0 or early_topk_presence > 0) and count > 1:
            # Bit-exact early Top-K peak compaction before the heavy 4-slot 32x32
            # local graph decoder: computes lightweight slot confidence on all K
            # peaks (<0.1ms), then decodes only the union of Top-K peaks needed
            # by FragmentBackboneAdapter and map_to_parent (4x-5x faster).
            full_slot_in = self.slot_query(full_relational_peaks).unsqueeze(2) + self.slot_seed
            if self.parent_formula_proj is not None and parent_formula_counts is not None:
                full_fctx = self.parent_formula_proj(
                    torch.log1p(parent_formula_counts.float().clamp_min(0))
                ).to(full_slot_in.dtype)
                full_slot_in = full_slot_in + full_fctx[:, None, None, :]
            full_slot = F.gelu(full_slot_in)
            raw_conf_all = (
                self.confidence_head(full_slot).squeeze(-1) / self.temperature
            ).sigmoid()
            eff_conf_all = (
                raw_conf_all * full_peak_presence.unsqueeze(-1)
                if full_peak_presence is not None
                else raw_conf_all
            )
            keep_mask = torch.zeros(batch, count, dtype=torch.bool, device=peaks.device)
            if early_topk_conf > 0:
                k_c = min(int(early_topk_conf), count)
                conf_score = (
                    eff_conf_all.mean(dim=-1).float() * full_peak_mask.float()
                ).masked_fill(~full_peak_mask, -1e4)
                keep_mask.scatter_(1, conf_score.topk(k_c, dim=1).indices, True)
            if early_topk_presence > 0:
                k_p = min(int(early_topk_presence), count)
                pres_src = (
                    full_peak_presence.float()
                    if full_peak_presence is not None
                    else eff_conf_all.max(dim=-1).values.float()
                )
                if early_topk_clean_pres_gate:
                    full_choice_w = self.choice_head(full_slot).squeeze(-1).log_softmax(-1).exp()
                    full_choice_w = full_choice_w / full_choice_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    full_slot_max_pi = full_choice_w.max(dim=-1).values.float()
                    pres_src = pres_src * (0.7 + 0.3 * full_slot_max_pi)
                pres_score = pres_src.masked_fill(~full_peak_mask, -1e4)
                keep_mask.scatter_(1, pres_score.topk(k_p, dim=1).indices, True)
            k_keep = int(keep_mask.sum(dim=1).max().item())
            if 0 < k_keep < count:
                early_peak_indices = keep_mask.to(torch.int32).topk(k_keep, dim=1).indices
                relational_peaks = torch.gather(
                    full_relational_peaks,
                    1,
                    early_peak_indices.unsqueeze(-1).expand(-1, -1, hidden),
                )
                peak_mask = torch.gather(full_peak_mask, 1, early_peak_indices)
                if full_peak_presence is not None:
                    sliced_peak_presence = torch.gather(
                        full_peak_presence, 1, early_peak_indices
                    )
                count = k_keep

        slot_in = self.slot_query(relational_peaks).unsqueeze(2) + self.slot_seed
        if self.parent_formula_proj is not None and parent_formula_counts is not None:
            formula_ctx = self.parent_formula_proj(
                torch.log1p(parent_formula_counts.float().clamp_min(0))
            ).to(slot_in.dtype)
            slot_in = slot_in + formula_ctx[:, None, None, :]
        slot = F.gelu(slot_in)
        choice_logits = self.choice_head(slot).squeeze(-1)
        choice = choice_logits.log_softmax(-1)
        confidence_logits = self.confidence_head(slot).squeeze(-1)
        confidence = (confidence_logits / self.temperature).sigmoid()

        local_position = self.local_position.view(1, 1, 1, self.local_nodes, hidden)
        local_nodes = self.local_init(torch.cat([
            slot.unsqueeze(-2).expand(-1, -1, -1, self.local_nodes, -1),
            local_position.expand(batch, count, self.slots, -1, -1),
        ], -1))
        heavy_limit = None
        absent_atom_mask = None
        if self.parent_formula_conditioning and parent_formula_counts is not None:
            heavy_cols = len(FORMULA_ELEMENTS) - 1
            heavy_limit = parent_formula_counts[:, :heavy_cols].float().clamp_min(0)
            if heavy_cols <= self.atom_dim:
                absent_heavy = heavy_limit <= 0
                if heavy_cols < self.atom_dim:
                    pad = torch.zeros(
                        (batch, self.atom_dim - heavy_cols),
                        dtype=torch.bool,
                        device=peaks.device,
                    )
                    absent_atom_mask = torch.cat([absent_heavy, pad], dim=-1)
                else:
                    absent_atom_mask = absent_heavy
                # Keep at least one element unmasked in degenerate empty-formula inputs
                all_masked = absent_atom_mask.all(dim=-1, keepdim=True)
                absent_atom_mask = absent_atom_mask & (~all_masked)

        local_atom_logits = self.local_atom_head(local_nodes)
        if absent_atom_mask is not None:
            local_atom_logits = local_atom_logits.masked_fill(
                absent_atom_mask[:, None, None, None, :], -1e4
            )
        local_atom_probs = local_atom_logits.softmax(-1)
        local_active = self.local_active_head(local_nodes).squeeze(-1).sigmoid()
        local_boundary = self.local_boundary_head(local_nodes).squeeze(-1).sigmoid()

        local_bond_logits = self._local_bond_logits(
            local_nodes, slot,
            checkpoint_override=(
                self.checkpoint_local_bond
                if self.message_passes > 0
                else self.activation_checkpoint_local_bond_final
            ),
        )
        local_bond_logits = (local_bond_logits + local_bond_logits.transpose(3, 4)) / 2
        local_bond = local_bond_logits.softmax(-1)

        off = ~torch.eye(self.local_nodes, device=peaks.device, dtype=torch.bool)
        # Alternate local message passing and edge decoding. The layer is reused,
        # so enabling more passes does not change checkpoint tensor shapes.
        for message_pass in range(self.message_passes):
            local_adj = (
                local_bond[..., 1:].sum(-1)
                * local_active.unsqueeze(-1)
                * local_active.unsqueeze(-2)
            )
            local_adj = local_adj * off
            message = torch.einsum(
                "bksij,bksjh->bksih", local_adj,
                self.local_message(local_nodes),
            )
            local_nodes = self.local_norm(
                local_nodes
                + message / local_adj.sum(-1, keepdim=True).clamp_min(1.0)
            )
            local_atom_logits = self.local_atom_head(local_nodes)
            if absent_atom_mask is not None:
                local_atom_logits = local_atom_logits.masked_fill(
                    absent_atom_mask[:, None, None, None, :], -1e4
                )
            local_atom_probs = local_atom_logits.softmax(-1)
            local_active = (
                self.local_active_head(local_nodes).squeeze(-1).sigmoid()
            )
            local_boundary = (
                self.local_boundary_head(local_nodes).squeeze(-1).sigmoid()
            )
            local_bond_logits = self._local_bond_logits(
                local_nodes, slot,
                checkpoint_override=(
                    self.checkpoint_local_bond
                    if message_pass < self.message_passes - 1
                    else self.activation_checkpoint_local_bond_final
                ),
            )
            local_bond_logits = (
                local_bond_logits + local_bond_logits.transpose(3, 4)
            ) / 2
            local_bond = local_bond_logits.softmax(-1)
            local_bond = local_bond * off.view(
                1, 1, 1, self.local_nodes, self.local_nodes, 1
            )
        no_bond = local_bond[..., :1] + (~off).to(local_bond.dtype).view(1, 1, 1, self.local_nodes, self.local_nodes, 1)
        local_bond = torch.cat([no_bond, local_bond[..., 1:]], -1)

        active_pair = local_active.unsqueeze(-1) * local_active.unsqueeze(-2)
        atom_profile = (local_atom_probs * local_active.unsqueeze(-1)).sum(-2) / local_active.sum(-1, keepdim=True).clamp_min(1e-6)
        pair_weight = active_pair * off
        bond_profile = (local_bond * pair_weight.unsqueeze(-1)).sum((-3, -2)) / pair_weight.sum((-2, -1)).unsqueeze(-1).clamp_min(1.0)
        degree = (local_bond[..., 1:].sum(-1) * off).sum(-1)
        degree_profile = torch.stack([
            torch.exp(-0.5 * (degree - d) ** 2) for d in range(6)
        ], -1).mean(-2)
        edge_count = (local_bond[..., 1:].sum(-1) * pair_weight).sum((-2, -1)) / 2
        size = torch.log1p(local_active.sum(-1)) / math.log(1 + self.local_nodes)
        cycle_rank = ((edge_count - local_active.sum(-1) + 1).clamp_min(0)
                      / local_active.sum(-1).clamp_min(1))
        slot_descriptor = torch.cat([
            atom_profile, bond_profile, degree_profile,
            cycle_rank.unsqueeze(-1), size.unsqueeze(-1),
        ], -1)
        local_counts = torch.einsum(
            "bkjl,bkjle->bkje", local_active,
            local_atom_probs[..., :len(FORMULA_ELEMENTS) - 1],
        )
        if heavy_limit is not None:
            bound = heavy_limit[:, None, None, :].to(local_counts.dtype)
            local_counts = bound * torch.tanh(local_counts / bound.clamp_min(1.0))
        hydrogen = F.softplus(self.hydrogen_head(slot).squeeze(-1))
        hydrogen_index = len(FORMULA_ELEMENTS) - 1
        if parent_formula_counts is not None and parent_formula_counts.shape[-1] > hydrogen_index:
            hydrogen = torch.minimum(
                hydrogen, parent_formula_counts[:, hydrogen_index].view(batch, 1, 1) + 4.0
            )
        formula_counts = torch.cat([local_counts, hydrogen.unsqueeze(-1)], -1)
        formula_counts = formula_counts * peak_mask[:, :, None, None]

        local_evidence = (local_active.unsqueeze(-1) * local_nodes).sum(-2) / local_active.sum(-1, keepdim=True).clamp_min(1e-6)
        evidence = (choice.exp().unsqueeze(-1) * confidence.unsqueeze(-1) * local_evidence).sum(2)
        evidence = evidence * peak_mask.unsqueeze(-1)

        upper_i, upper_j = self.upper_local_i, self.upper_local_j
        active_upper = active_pair[..., upper_i, upper_j]
        pos_scores = local_bond[..., upper_i, upper_j, 1:].sum(-1) * active_upper
        edge_count_local = min(self.max_local_edges, pos_scores.shape[-1])
        if self.signed_evidence_enabled and edge_count_local >= 4:
            # Preserve all top positive-bond pairs (75% budget) while reserving
            # 25% of the budget for the most confident active no-bond pairs.
            pos_k = max(1, (edge_count_local * 3) // 4)
            neg_k = edge_count_local - pos_k
            pos_vals, pos_idx = pos_scores.topk(pos_k, dim=-1)
            neg_scores = local_bond[..., upper_i, upper_j, 0] * active_upper
            neg_scores = neg_scores.scatter(-1, pos_idx, -1.0)
            neg_vals, neg_idx = neg_scores.topk(neg_k, dim=-1)
            selected = torch.cat([pos_idx, neg_idx], dim=-1)
            selected_scores = torch.cat([pos_vals, neg_vals], dim=-1)
        else:
            selected_scores, selected = pos_scores.topk(edge_count_local, dim=-1)
        local_edge_index = torch.stack([upper_i[selected], upper_j[selected]], -1)
        gather_index = selected.unsqueeze(-1).expand(-1, -1, -1, -1, self.bond_dim)
        local_edge_prob = torch.gather(
            local_bond[..., upper_i, upper_j, :], -2, gather_index
        )

        result = {
            "relations": full_relations,
            "sparse_relations": full_sparse_relations,
            "relation_logits": full_relation_logits,
            "slot_embedding": slot,
            "choice": choice,
            "confidence": (
                confidence * (
                    full_peak_presence[sparse_batch_index, sparse_peak_index].unsqueeze(1).unsqueeze(-1)
                    if (full_peak_presence is not None and sparse_batch_index is not None)
                    else (
                        sliced_peak_presence.unsqueeze(-1)
                        if sliced_peak_presence is not None
                        else 1.0
                    )
                )
            ),
            "raw_confidence": confidence,
            "full_peak_presence": (
                sliced_peak_presence if early_peak_indices is not None else full_peak_presence
            ),
            "full_confidence": full_confidence if full_confidence is not None else confidence,
            "confidence_logits": confidence_logits,
            "local_nodes": local_nodes,
            "local_atom_logits": local_atom_logits,
            "local_atom_probs": local_atom_probs,
            "local_active": local_active,
            "local_boundary": local_boundary,
            "local_bond": local_bond,
            "local_bond_logits": local_bond_logits,
            "local_edge_index": local_edge_index,
            "local_edge_prob": local_edge_prob,
            "local_edge_scores": selected_scores,
            "fragment_formula_counts": formula_counts,
            "evidence": evidence,
            "slot_descriptor": slot_descriptor,
            "relational_peaks": (
                relational_peaks if early_peak_indices is not None else full_relational_peaks
            ),
            "peak_mask": peak_mask if early_peak_indices is not None else full_peak_mask,
        }
        if sparse_batch_index is not None:
            result["_sparse_batch_index"] = sparse_batch_index
            result["_sparse_peak_index"] = sparse_peak_index
        if early_peak_indices is not None:
            result["_early_peak_indices"] = early_peak_indices
            b_idx_r = torch.arange(batch, device=peaks.device)[:, None, None]
            result["local_relations"] = full_sparse_relations[
                b_idx_r, early_peak_indices[:, :, None], early_peak_indices[:, None, :]
            ]
            # Bit-exact full-spectrum relation degree before peak slicing
            full_rel_deg = full_sparse_relations.float().sum(dim=2)
            result["local_relation_deg"] = torch.gather(
                full_rel_deg, 1, early_peak_indices.unsqueeze(-1).expand(-1, -1, full_rel_deg.shape[-1])
            )
            result["full_peak_presence_all"] = full_peak_presence
        elif sparse_batch_index is None:
            result["local_relations"] = full_sparse_relations
        if self.global_blueprint_enabled and self.blueprint_head is not None:
            # 100% Stage-1-independent molecular blueprint from (parent formula + raw peaks + relational peaks)
            bp_mask = full_peak_mask.bool()
            bp_pres = (
                full_peak_presence.float()
                if full_peak_presence is not None
                else bp_mask.float()
            )
            attn_in = torch.cat(
                [full_relational_peaks.float(), bp_pres.unsqueeze(-1)], dim=-1
            ).to(self.blueprint_pool_attn.weight.dtype)
            attn_logits = self.blueprint_pool_attn(attn_in).squeeze(-1).float()
            attn_logits = attn_logits + torch.log(bp_pres.clamp(1e-3, 1.0))
            attn_logits = attn_logits.masked_fill(~bp_mask, -1e4)
            has_any_pk = bp_mask.any(dim=-1, keepdim=True)
            attn_w = F.softmax(attn_logits, dim=-1) * bp_mask.float() * has_any_pk.float()
            pooled_peaks = torch.bmm(
                attn_w.unsqueeze(1).to(full_relational_peaks.dtype),
                full_relational_peaks,
            ).squeeze(1).float()
            if orig_parent_formula_counts is not None:
                pfc_f = orig_parent_formula_counts.float().to(peaks.device)
                f_log = torch.log1p(pfc_f.clamp_min(0.0))
                idx_c = FORMULA_ELEMENTS.index("C")
                idx_n = FORMULA_ELEMENTS.index("N")
                idx_h = FORMULA_ELEMENTS.index("H")
                hal_sum = sum(pfc_f[:, FORMULA_ELEMENTS.index(el)] for el in ("F", "Cl", "Br", "I") if el in FORMULA_ELEMENTS)
                dbe = ((2.0 * pfc_f[:, idx_c] + 2.0 + pfc_f[:, idx_n] - pfc_f[:, idx_h] - hal_sum) * 0.5).clamp(-2.0, 40.0) / 10.0
                parent_mass_bp = (pfc_f * self.formula_element_masses.to(peaks.device)).sum(dim=-1, keepdim=True).clamp_min(10.0)
            else:
                f_log = peaks.new_zeros((orig_batch, len(FORMULA_ELEMENTS)), dtype=torch.float32)
                dbe = peaks.new_zeros((orig_batch,), dtype=torch.float32)
                parent_mass_bp = (
                    raw_peaks[:, :full_peak_mask.shape[1], 0].float().max(dim=1, keepdim=True).values.clamp_min(10.0)
                    if raw_peaks is not None
                    else peaks.new_full((orig_batch, 1), 200.0, dtype=torch.float32)
                )
            if raw_peaks is not None:
                mz_bp = raw_peaks[:, :full_peak_mask.shape[1], 0].float()
                loss_da = (parent_mass_bp + 1.0078) - mz_bp  # (orig_B, K)
                nl_kern = torch.exp(
                    -0.5 * ((loss_da.unsqueeze(-1) - self.nl_cal_masses.to(peaks.device).view(1, 1, -1)) / 0.15).square()
                )  # (orig_B, K, 10)
                nl_probs = (nl_kern * (bp_pres * bp_mask.float()).unsqueeze(-1)).amax(dim=1).clamp(0.0, 1.0)
            else:
                nl_probs = peaks.new_zeros((orig_batch, 10), dtype=torch.float32)
            bp_in = torch.cat([pooled_peaks, f_log, dbe.unsqueeze(-1), nl_probs], dim=-1).to(self.blueprint_head[0].weight.dtype)
            bp_embed = self.blueprint_head(bp_in)
            bp_pred = self.blueprint_pred(bp_embed)
            result["global_blueprint_embed"] = bp_embed
            result["global_blueprint_pred"] = bp_pred
            result["neutral_loss_probs"] = nl_probs
        return result

    @staticmethod
    def slice_peaks(
        fragment: dict[str, torch.Tensor],
        top_indices: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Physically slice per-peak tensors to top-K peaks before map_to_parent.

        Mathematically equivalent to zero-masking non-top-K peaks in
        peak_evidence_weight, while reducing projection compute/VRAM by K/K_top.
        """
        batch, k_top = top_indices.shape
        orig_peaks = fragment["local_nodes"].shape[1]
        per_peak_keys = (
            "slot_embedding", "choice", "confidence", "raw_confidence",
            "full_confidence", "confidence_logits", "full_peak_presence",
            "peak_presence_prob", "local_nodes", "local_atom_logits",
            "local_atom_probs", "local_active", "local_boundary",
            "local_bond", "local_bond_logits", "local_edge_index",
            "local_edge_prob", "local_edge_scores",
            "fragment_formula_counts", "evidence", "slot_descriptor",
            "relational_peaks", "peak_mask",
        )
        sliced = dict(fragment)
        for key in per_peak_keys:
            val = fragment.get(key)
            if (
                isinstance(val, torch.Tensor)
                and val.ndim >= 2
                and val.shape[0] == batch
                and val.shape[1] == orig_peaks
            ):
                view_shape = (batch, k_top) + (1,) * (val.ndim - 2)
                expand_shape = (batch, k_top) + val.shape[2:]
                sliced[key] = torch.gather(
                    val, 1, top_indices.view(view_shape).expand(expand_shape)
                )
        loc_rel = fragment.get("local_relations")
        if (
            isinstance(loc_rel, torch.Tensor)
            and loc_rel.ndim == 4
            and loc_rel.shape[0] == batch
            and loc_rel.shape[1] == orig_peaks
            and loc_rel.shape[2] == orig_peaks
        ):
            b_idx = torch.arange(batch, device=top_indices.device)[:, None, None]
            sliced["local_relations"] = loc_rel[
                b_idx, top_indices[:, :, None], top_indices[:, None, :]
            ]
        return sliced

    def map_to_parent(
        self,
        fragment: dict[str, torch.Tensor],
        parent_nodes: torch.Tensor,
        parent_atom_types: torch.Tensor,
        node_mask: torch.Tensor,
        project_edges: bool = True,
        peak_evidence_weight: torch.Tensor | None = None,
        compute_reliability: bool = False,
        joint_fragment_mapping: bool = False,
        parent_edge_probs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Map local evidence to the parent, optionally gating peaks per timestep."""
        batch, peaks, slots, local_count, _ = fragment["local_nodes"].shape
        n = parent_atom_types.shape[1]
        topk = min(self.mapping_topk, n)
        local = fragment.get("_cached_local_query")
        if local is None:
            local = self.local_query(fragment["local_nodes"])
        parent = self.parent_key(parent_nodes)
        scores = torch.einsum("bkjlh,bnh->bkjln", local, parent) / self.mapping_norm
        atom_compat_log = fragment.get("_cached_atom_compat_log")
        if atom_compat_log is None:
            atom_compatibility = torch.einsum(
                "bkjla,bna->bkjln", fragment["local_atom_probs"], parent_atom_types
            ).clamp_min(1e-8)
            atom_compat_log = self.mapping_element_compatibility_scale * atom_compatibility.log()
        scores = scores + atom_compat_log
        scores = scores.masked_fill(~node_mask[:, None, None, None, :], -1e4)
        if (
            self.structure_align_beta is not None
            and parent_edge_probs is not None
            and "local_bond" in fragment
        ):
            # 2-step structure-aware subgraph alignment S^(1):
            # reward mapping local atom u -> parent atom i when u's bonded local
            # neighbors v also map to i's bonded parent neighbors j under E_base^(t).
            off_parent = ~torch.eye(n, device=parent_nodes.device, dtype=torch.bool).unsqueeze(0)
            parent_adj = (
                parent_edge_probs.detach()[..., 1:].sum(-1).float()
                * (node_mask[:, :, None] & node_mask[:, None, :] & off_parent).float()
            )
            p0 = (scores.float() / self.mapping_temperature).softmax(-1)
            p0 = p0 * node_mask[:, None, None, None, :].float()
            local_adj_norm = fragment.get("_cached_local_adj_norm")
            if local_adj_norm is None:
                off_local = ~torch.eye(local_count, device=parent_nodes.device, dtype=torch.bool)
                local_act_f = fragment["local_active"].float()
                local_adj = (
                    (1.0 - fragment["local_bond"][..., 0].float())
                    * local_act_f.unsqueeze(-1)
                    * local_act_f.unsqueeze(-2)
                    * off_local
                )
                deg = local_adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
                local_adj_norm = local_adj / deg
            msg = torch.matmul(
                local_adj_norm,
                torch.matmul(p0, parent_adj.unsqueeze(1).unsqueeze(1)),
            )
            scores = scores + self.structure_align_beta.to(scores.dtype) * msg.to(scores.dtype)
            scores = scores.masked_fill(~node_mask[:, None, None, None, :], -1e4)
        if (
            self.tree_proj_gamma is not None
            and peaks > 1
            and "local_relations" in fragment
            and fragment["local_relations"].shape[1] == peaks
            and fragment["local_relations"].shape[2] == peaks
        ):
            # Tree-Consistent Joint Parent Projection:
            # Propagate high-confidence child-peak parent-atom coverage along
            # containment edges R_mn (m contains n) so parent and child fragments
            # align consistently onto overlapping parent subgraphs.
            p0_tree = (scores.float() / self.mapping_temperature).softmax(-1)
            p0_tree = p0_tree * node_mask[:, None, None, None, :].float()
            act_tree = fragment["local_active"].float().clamp(0.0, 1.0)
            slot_w_tree = fragment["choice"].float().exp()
            # Per-peak soft parent-atom coverage in [0, 1]: (B, K, N)
            peak_cov = (
                (p0_tree * act_tree.unsqueeze(-1)).sum(dim=-2) * slot_w_tree.unsqueeze(-1)
            ).sum(dim=2).clamp(0.0, 1.0)
            r_contain = fragment["local_relations"][..., 1].float()  # (B, K, K): m contains n
            r_contain = r_contain / r_contain.sum(dim=-1, keepdim=True).clamp_min(1.0)
            child_cov_for_m = torch.bmm(r_contain, peak_cov)  # (B, K, N)
            tree_scale = 2.0 * torch.tanh(self.tree_proj_gamma.float())
            scores = scores + (tree_scale * child_cov_for_m)[:, :, None, None, :].to(scores.dtype)
            scores = scores.masked_fill(~node_mask[:, None, None, None, :], -1e4)
        partial_assignment = None
        partial_assignment_logits = None
        partial_dustbin_probability = None
        partial_capacity_removed_probability = None
        if self.mapping_assignment == "sinkhorn":
            # Candidate fragments are injective parent-subgraph occurrences:
            # distinct local atoms should not all collapse onto one parent atom.
            # Normalize both local and parent marginals to encourage competition.
            for _ in range(self.mapping_sinkhorn_iterations):
                scores = scores - torch.logsumexp(scores, dim=-1, keepdim=True)
                scores = scores - torch.logsumexp(scores, dim=3, keepdim=True)
                # Column normalization can otherwise bring padded atoms back.
                scores = scores.masked_fill(~node_mask[:, None, None, None, :], -1e4)
        elif self.mapping_assignment == "partial_sinkhorn":
            # Partial entropic matching with an explicit unmatched destination.
            # Column dual prices are updated per peak/slot so active local atoms
            # compete for parent capacity; mass sent to the dustbin (and mass
            # removed by the final capacity projection) stays unmatched.
            active = fragment["local_active"].float().clamp(0, 1)
            logits = scores.float() / self.mapping_temperature
            dual = logits.new_zeros(batch, peaks, slots, n)
            dustbin = fragment.get("_cached_dustbin")
            if dustbin is None:
                if self.dustbin_head is not None:
                    dustbin = (
                        self.dustbin_head(fragment["local_nodes"]).float()
                        / self.mapping_temperature
                        + self.mapping_unmatched_bias
                    )
                else:
                    dustbin = logits.new_full(
                        (*logits.shape[:-1], 1), self.mapping_unmatched_bias
                    )
            for _ in range(self.mapping_sinkhorn_iterations):
                augmented = torch.cat(
                    [logits - dual.unsqueeze(-2), dustbin], dim=-1
                )
                assignment = augmented.softmax(-1)[..., :n]
                occupancy = (
                    assignment * active.unsqueeze(-1)
                ).sum(-2)
                dual = dual + occupancy.clamp_min(1.0).log()
            augmented = torch.cat(
                [logits - dual.unsqueeze(-2), dustbin], dim=-1
            )
            partial_assignment_logits = augmented
            augmented_probability = augmented.softmax(-1)
            partial_assignment = augmented_probability[..., :n]
            partial_dustbin_probability = augmented_probability[..., n]
            occupancy = (
                partial_assignment * active.unsqueeze(-1)
            ).sum(-2)
            parent_mass_before_capacity = partial_assignment.sum(-1)
            capacity_scale = occupancy.clamp_min(1.0).reciprocal()
            partial_assignment = partial_assignment * capacity_scale.unsqueeze(-2)
            partial_capacity_removed_probability = (
                parent_mass_before_capacity - partial_assignment.sum(-1)
            ).clamp_min(0)
        # The full scores are used only to align annotated candidate atoms to
        # unordered local slots during training. Matching is non-differentiable.
        mapping_scores = scores.detach()
        mapping_logits, mapping_indices = scores.topk(topk, dim=-1)
        if partial_assignment is None:
            mapping_weights = (
                mapping_logits / self.mapping_temperature
            ).softmax(-1)
        else:
            mapping_weights = partial_assignment.gather(-1, mapping_indices)
        mapping_weights = mapping_weights * node_mask.gather(
            1, mapping_indices.reshape(batch, -1)
        ).reshape_as(mapping_indices).to(mapping_weights.dtype)
        if partial_assignment is None:
            mapping_weights = mapping_weights / mapping_weights.sum(
                -1, keepdim=True
            ).clamp_min(1e-8)

        local_active = fragment["local_active"]
        capacity_removed_probability = mapping_weights.new_zeros(
            mapping_weights.shape[:-1]
        )
        if self.mapping_assignment == "capacity_constrained":
            # Limit expected active local-atom mass mapped to any parent atom
            # within each peak/slot. Excess assignment mass is left unmatched
            # instead of being redistributed to arbitrary parent atoms.
            active_mapping = (
                local_active.float().unsqueeze(-1) * mapping_weights.float()
            )
            parent_occupancy = parent_nodes.new_zeros(
                batch, peaks, slots, n, dtype=torch.float32
            )
            parent_occupancy.scatter_add_(
                -1,
                mapping_indices.flatten(-2),
                active_mapping.flatten(-2),
            )
            capacity_scale = parent_occupancy.clamp_min(1.0).reciprocal()
            parent_mass_before_capacity = mapping_weights.sum(-1)
            capacity_scale_for_mapping = capacity_scale.unsqueeze(-2).expand(
                -1, -1, -1, local_count, -1
            ).gather(-1, mapping_indices)
            mapping_weights = mapping_weights * capacity_scale_for_mapping.to(
                mapping_weights.dtype
            )
            capacity_removed_probability = (
                parent_mass_before_capacity - mapping_weights.sum(-1)
            ).clamp_min(0)

        selected_mapping_mass = mapping_weights.float().sum(-1).clamp(0, 1)
        mapping_unassigned_probability = (1.0 - selected_mapping_mass).clamp(0, 1)
        mapping_dustbin_probability = (
            partial_dustbin_probability
            if partial_dustbin_probability is not None
            else torch.zeros_like(mapping_unassigned_probability)
        )
        if partial_capacity_removed_probability is not None:
            # Partition missing mass into mutually exclusive causes. Capacity
            # removal applies to the full assignment, while top-k pruning is
            # the part of the post-capacity parent mass omitted from the
            # selected candidates. Keep the dustbin separate from both.
            capacity_removed_probability = partial_capacity_removed_probability
            post_capacity_mass = partial_assignment.sum(-1).clamp(0, 1)
            selected_post_capacity_mass = selected_mapping_mass
            mapping_topk_pruned_probability = (
                post_capacity_mass - selected_post_capacity_mass
            ).clamp_min(0)
        else:
            mapping_topk_pruned_probability = torch.zeros_like(
                mapping_unassigned_probability
            )

        active_mapping = local_active.float().unsqueeze(-1) * mapping_weights.float()
        parent_occupancy = parent_nodes.new_zeros(
            batch, peaks, slots, n, dtype=torch.float32
        )
        parent_occupancy.scatter_add_(
            -1, mapping_indices.flatten(-2), active_mapping.flatten(-2)
        )
        mapping_collision_mass = (parent_occupancy - 1.0).clamp_min(0).sum(-1).mean()
        active_mass = local_active.float().sum().clamp_min(1e-8)
        explicit_unmatched_probability = (
            mapping_dustbin_probability + capacity_removed_probability
        ).clamp(0, 1)
        mapping_unmatched_fraction = (
            local_active.float() * explicit_unmatched_probability
        ).sum() / active_mass
        mapping_unassigned_fraction = (
            local_active.float() * mapping_unassigned_probability
        ).sum() / active_mass

        peak_mask = fragment.get("peak_mask")
        if peak_mask is None:
            peak_mask = torch.ones(batch, peaks, dtype=torch.bool, device=parent_nodes.device)
        slot_weight = (fragment["choice"].exp() * fragment["confidence"]
                       * peak_mask.unsqueeze(-1))
        if peak_evidence_weight is not None:
            if tuple(peak_evidence_weight.shape) != (batch, peaks):
                raise ValueError(
                    "peak_evidence_weight must have shape (batch, peaks), got "
                    f"{tuple(peak_evidence_weight.shape)}"
                )
            slot_weight = slot_weight * peak_evidence_weight.unsqueeze(-1).to(
                slot_weight.dtype
            )
        if 0 < self.hypothesis_topk < slot_weight.shape[1] * slot_weight.shape[2]:
            flat_weight = slot_weight.reshape(batch, -1)
            keep = torch.zeros_like(flat_weight)
            indices = flat_weight.topk(self.hypothesis_topk, dim=-1).indices
            keep.scatter_(1, indices, 1.0)
            slot_weight = slot_weight * keep.reshape_as(slot_weight)
        # 多个局部节点可映射到同一母体槽位；按概率并集聚合，避免求和超过 1
        # 后在 BCE 中被截断而失去梯度。
        membership_contrib = (
            mapping_weights.float() * local_active.float().unsqueeze(-1)
        ).clamp(max=1 - 1e-6)
        boundary_contrib = (
            membership_contrib * fragment["local_boundary"].float().unsqueeze(-1)
        ).clamp(max=1 - 1e-6)
        membership_log_complement = parent_nodes.new_zeros(batch, peaks, slots, n, dtype=torch.float32)
        boundary_log_complement = parent_nodes.new_zeros(batch, peaks, slots, n, dtype=torch.float32)
        membership_log_complement.scatter_add_(
            -1, mapping_indices.flatten(-2),
            torch.log1p(-membership_contrib).flatten(-2),
        )
        boundary_log_complement.scatter_add_(
            -1, mapping_indices.flatten(-2),
            torch.log1p(-boundary_contrib).flatten(-2),
        )
        membership = -torch.expm1(membership_log_complement)
        boundary = -torch.expm1(boundary_log_complement)
        membership = membership * peak_mask[:, :, None, None]
        boundary = boundary * peak_mask[:, :, None, None]

        if not project_edges:
            # Mapping supervision uses the tensors above; edge projection is
            # consumed only by the correction branch.
            return {
                **fragment,
                "peak_evidence_weight": peak_evidence_weight,
                "mapping_indices": mapping_indices,
                "mapping_weights": mapping_weights,
                "edge_mapping_indices": mapping_indices,
                "edge_mapping_weights": mapping_weights,
                "edge_projection_slot_weight": slot_weight,
                "mapping_scores": mapping_scores,
                "mapping_logits": scores,
                "mapping_assignment_logits": partial_assignment_logits,
                "membership": membership,
                "boundary": boundary,
                "node_evidence": parent_nodes.new_zeros(batch, n, self.hidden_dim),
                "edge_evidence": parent_nodes.new_zeros(batch, n, n, self.bond_dim),
                "edge_support": parent_nodes.new_zeros(batch, n, n, 1),
                "edge_negative_support": parent_nodes.new_zeros(batch, n, n, 1),
                "edge_total_support": parent_nodes.new_zeros(batch, n, n, 1),
                "edge_coverage_support": parent_nodes.new_zeros(batch, n, n, 1),
                "mapping_unassigned_probability": mapping_unassigned_probability,
                "mapping_dustbin_probability": mapping_dustbin_probability,
                "mapping_capacity_removed_probability": capacity_removed_probability,
                "mapping_topk_pruned_probability": mapping_topk_pruned_probability,
                "mapping_unassigned_fraction": mapping_unassigned_fraction,
                "mapping_unmatched_fraction": mapping_unmatched_fraction,
            }

        node_evidence = parent_nodes.new_zeros(batch, n, self.hidden_dim)
        node_evidence_weight = parent_nodes.new_zeros(batch, n, 1)
        token_scale = (slot_weight.unsqueeze(-1).unsqueeze(-1)
                       * local_active.unsqueeze(-1) * mapping_weights)
        # Broadcast the compressed per-peak evidence back to mapped local nodes.
        # This makes e_k part of the parent-node evidence consumed by the edge
        # correction module instead of leaving it as an unused diagnostic vector.
        local_evidence_tokens = (
            fragment["local_nodes"]
            + fragment["evidence"].unsqueeze(2).unsqueeze(3)
        )
        token_values = local_evidence_tokens.unsqueeze(-2) * token_scale.unsqueeze(-1)
        flat_indices = mapping_indices.reshape(batch, -1)
        node_evidence.scatter_add_(
            1, flat_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim),
            token_values.reshape(batch, -1, self.hidden_dim),
        )
        node_evidence_weight.scatter_add_(
            1, flat_indices.unsqueeze(-1), token_scale.reshape(batch, -1, 1)
        )
        node_evidence = node_evidence / node_evidence_weight.clamp_min(1e-6)

        edge_evidence = parent_nodes.new_zeros(batch, n * n, self.bond_dim)
        edge_support = parent_nodes.new_zeros(batch, n * n, 1)
        signed_evidence = self.signed_evidence_enabled
        edge_negative_support = parent_nodes.new_zeros(batch, n * n, 1)
        edge_total_support = parent_nodes.new_zeros(batch, n * n, 1)
        edge_coverage_support = parent_nodes.new_zeros(batch, n * n, 1)
        if compute_reliability:
            edge_quality_weight = parent_nodes.new_zeros(batch, n * n, 1, dtype=torch.float32)
            edge_mapping_weight = parent_nodes.new_zeros(batch, n * n, 1, dtype=torch.float32)
            edge_mapping_confidence = parent_nodes.new_zeros(batch, n * n, 1, dtype=torch.float32)
            edge_local_bond_presence_confidence = parent_nodes.new_zeros(
                batch, n * n, 1, dtype=torch.float32
            )
            edge_local_bond_confidence = parent_nodes.new_zeros(batch, n * n, 1, dtype=torch.float32)
            edge_local_bond_type_confidence = parent_nodes.new_zeros(
                batch, n * n, 1, dtype=torch.float32
            )
            edge_candidate_margin = parent_nodes.new_zeros(batch, n * n, 1, dtype=torch.float32)
            cross_peak_vector = parent_nodes.new_zeros(batch, n * n, self.bond_dim - 1, dtype=torch.float32)
            cross_peak_vector_sq = parent_nodes.new_zeros(batch, n * n, dtype=torch.float32)
            cross_peak_norm = parent_nodes.new_zeros(batch, n * n, dtype=torch.float32)
            cross_peak_norm_sq = parent_nodes.new_zeros(batch, n * n, dtype=torch.float32)
            cross_peak_count_total = parent_nodes.new_zeros(batch, n * n, dtype=torch.float32)
            cross_peak_mapping_count_total = parent_nodes.new_zeros(
                batch, n * n, dtype=torch.float32
            )
        local_edges = fragment["local_edge_index"]
        local_edge_prob = fragment["local_edge_prob"]
        local_edge_count = local_edges.shape[-2]
        src_local, dst_local = local_edges[..., 0], local_edges[..., 1]
        edge_mapping_indices = mapping_indices
        edge_mapping_weights = mapping_weights
        if joint_fragment_mapping:
            # Project a fragment's edges through one injective atom mapping.
            # Independent endpoint marginals can otherwise combine mutually
            # incompatible assignments into apparently supported parent edges.
            best_position = mapping_weights.argmax(-1, keepdim=True)
            best_parent = mapping_indices.gather(-1, best_position)
            best_weight = mapping_weights.gather(-1, best_position).squeeze(-1)
            active_for_mapping = local_active.float() >= 0.5
            occupancy = parent_nodes.new_zeros(
                batch, peaks, slots, n, dtype=torch.float32
            )
            occupancy.scatter_add_(
                -1, best_parent.squeeze(-1), active_for_mapping.float()
            )
            collision_free = (occupancy <= 1.0).all(-1)
            active_count = active_for_mapping.float().sum(-1)
            mean_confidence = (
                (best_weight * active_for_mapping.float()).sum(-1)
                / active_count.clamp_min(1.0)
            )
            joint_weight = mean_confidence * collision_free.float()
            joint_weight = joint_weight * active_count.gt(0).float()
            edge_mapping_indices = best_parent
            edge_mapping_weights = torch.ones_like(best_weight).unsqueeze(-1)
            slot_weight = slot_weight * joint_weight

        edge_topk = edge_mapping_indices.shape[-1]
        expand_map = lambda idx: idx.unsqueeze(-1).expand(-1, -1, -1, -1, edge_topk)
        src_map_i = edge_mapping_indices.gather(3, expand_map(src_local))
        dst_map_i = edge_mapping_indices.gather(3, expand_map(dst_local))
        src_map_w = edge_mapping_weights.gather(3, expand_map(src_local))
        dst_map_w = edge_mapping_weights.gather(3, expand_map(dst_local))
        active_src = local_active.gather(3, src_local)
        active_dst = local_active.gather(3, dst_local)
        if compute_reliability:
            pair_mapping_confidence = (
                src_map_w.float()[..., :, None]
                * dst_map_w.float()[..., None, :]
            ).clamp_min(1e-8).clamp_max(1).sqrt()
            choice_probability = fragment["choice"].float().exp()
            if slots > 1:
                top_choice = choice_probability.topk(2, dim=-1).values
                peak_candidate_margin = (top_choice[..., 0] - top_choice[..., 1]).clamp(0, 1)
            else:
                peak_candidate_margin = choice_probability[..., 0].clamp(0, 1)

        class_ids = torch.arange(1, self.bond_dim, device=parent_nodes.device).view(1, 1, 1, 1, 1, -1)
        for start in range(0, peaks, self.projection_peak_chunk):
            stop = min(peaks, start + self.projection_peak_chunk)
            src_i = src_map_i[:, start:stop]
            dst_i = dst_map_i[:, start:stop]
            map_weight = src_map_w[:, start:stop, ..., :, None] * dst_map_w[:, start:stop, ..., None, :]
            pair_ids = src_i[..., :, None] * n + dst_i[..., None, :]
            pair_valid = (src_i[..., :, None] != dst_i[..., None, :])
            pair_weight = (
                map_weight
                * slot_weight[:, start:stop, :, None, None, None]
                * active_src[:, start:stop, :, :, None, None]
                * active_dst[:, start:stop, :, :, None, None]
                * pair_valid
            )
            bond_prob = local_edge_prob[:, start:stop, ..., 1:]
            values = pair_weight.unsqueeze(-1) * bond_prob[..., None, None, :]
            ids = pair_ids.unsqueeze(-1) * self.bond_dim + class_ids
            flat = edge_evidence.reshape(batch, -1)
            flat.scatter_add_(1, ids.reshape(batch, -1), values.reshape(batch, -1))
            reverse_pair_ids = dst_i[..., None, :] * n + src_i[..., :, None]
            reverse_ids = reverse_pair_ids.unsqueeze(-1) * self.bond_dim + class_ids
            flat.scatter_add_(1, reverse_ids.reshape(batch, -1), values.reshape(batch, -1))
            support_values = pair_weight * bond_prob.sum(-1)[..., None, None]
            support_flat = edge_support.reshape(batch, -1)
            support_flat.scatter_add_(1, pair_ids.reshape(batch, -1), support_values.reshape(batch, -1))
            support_flat.scatter_add_(1, reverse_pair_ids.reshape(batch, -1), support_values.reshape(batch, -1))
            coverage_flat = edge_coverage_support.reshape(batch, -1)
            coverage_flat.scatter_add_(
                1, pair_ids.reshape(batch, -1), pair_weight.reshape(batch, -1)
            )
            coverage_flat.scatter_add_(
                1, reverse_pair_ids.reshape(batch, -1), pair_weight.reshape(batch, -1)
            )
            no_bond_values = (
                pair_weight * local_edge_prob[:, start:stop, ..., 0][..., None, None]
            )
            negative_flat = edge_negative_support.reshape(batch, -1)
            negative_flat.scatter_add_(
                1, pair_ids.reshape(batch, -1), no_bond_values.reshape(batch, -1)
            )
            negative_flat.scatter_add_(
                1, reverse_pair_ids.reshape(batch, -1), no_bond_values.reshape(batch, -1)
            )
            if signed_evidence:
                no_bond_ids = pair_ids * self.bond_dim
                flat.scatter_add_(
                    1, no_bond_ids.reshape(batch, -1), no_bond_values.reshape(batch, -1)
                )
                reverse_no_bond_ids = reverse_pair_ids * self.bond_dim
                flat.scatter_add_(
                    1, reverse_no_bond_ids.reshape(batch, -1), no_bond_values.reshape(batch, -1)
                )
                total_flat = edge_total_support.reshape(batch, -1)
                total_flat.scatter_add_(
                    1, pair_ids.reshape(batch, -1), pair_weight.reshape(batch, -1)
                )
                total_flat.scatter_add_(
                    1, reverse_pair_ids.reshape(batch, -1), pair_weight.reshape(batch, -1)
                )

            if compute_reliability:
                # Keep bond existence, joint bond-class confidence, and
                # conditional bond-order confidence distinct. Cumulative
                # support remains evidence volume, not a correctness score.
                positive_mass = bond_prob.sum(-1).clamp_min(0)
                normalized_type = bond_prob / positive_mass.unsqueeze(-1).clamp_min(1e-8)
                local_type_confidence = normalized_type.max(-1).values
                quality_values = support_values.float()
                mapping_quality = quality_values * pair_mapping_confidence[:, start:stop]
                pair_weight_float = pair_weight.float()
                presence_quality = pair_weight_float * positive_mass[..., None, None]
                joint_bond_quality = pair_weight_float * bond_prob.max(-1).values[..., None, None]
                bond_type_quality = quality_values * local_type_confidence[..., None, None]
                margin_quality = quality_values * peak_candidate_margin[:, start:stop, None, None, None, None]
                for quality, accumulator in (
                    (pair_weight_float, edge_mapping_weight),
                    (presence_quality, edge_local_bond_presence_confidence),
                    (joint_bond_quality, edge_local_bond_confidence),
                ):
                    flat_accumulator = accumulator.reshape(batch, -1)
                    flat_accumulator.scatter_add_(
                        1, pair_ids.reshape(batch, -1), quality.reshape(batch, -1)
                    )
                    flat_accumulator.scatter_add_(
                        1, reverse_pair_ids.reshape(batch, -1), quality.reshape(batch, -1)
                    )
                for quality, accumulator in (
                    (mapping_quality, edge_mapping_confidence),
                    (bond_type_quality, edge_local_bond_type_confidence),
                    (margin_quality, edge_candidate_margin),
                ):
                    flat_accumulator = accumulator.reshape(batch, -1)
                    flat_accumulator.scatter_add_(
                        1, pair_ids.reshape(batch, -1), quality.reshape(batch, -1)
                    )
                    flat_accumulator.scatter_add_(
                        1, reverse_pair_ids.reshape(batch, -1), quality.reshape(batch, -1)
                    )
                quality_flat = edge_quality_weight.reshape(batch, -1)
                quality_flat.scatter_add_(1, pair_ids.reshape(batch, -1), quality_values.reshape(batch, -1))
                quality_flat.scatter_add_(1, reverse_pair_ids.reshape(batch, -1), quality_values.reshape(batch, -1))

                # Chunked per-peak projections support an explicit cross-peak
                # agreement score without a full spectra-by-edge temporary.
                chunk_peaks = stop - start
                per_peak = parent_nodes.new_zeros(
                    batch, chunk_peaks, n * n, self.bond_dim - 1, dtype=torch.float32
                )
                pair_ids_chunk = pair_ids.reshape(batch, chunk_peaks, -1)
                reverse_ids_chunk = reverse_pair_ids.reshape(batch, chunk_peaks, -1)
                value_chunk = values.float().reshape(batch, chunk_peaks, -1, self.bond_dim - 1)
                per_peak.scatter_add_(
                    2, pair_ids_chunk.unsqueeze(-1).expand_as(value_chunk), value_chunk
                )
                per_peak.scatter_add_(
                    2, reverse_ids_chunk.unsqueeze(-1).expand_as(value_chunk), value_chunk
                )
                peak_mass = per_peak.sum(-1)
                peak_norm = per_peak.norm(dim=-1)
                cross_peak_vector.add_(per_peak.sum(1))
                cross_peak_vector_sq.add_(per_peak.square().sum(-1).sum(1))
                cross_peak_norm.add_(peak_norm.sum(1))
                cross_peak_norm_sq.add_(peak_norm.square().sum(1))
                cross_peak_count_total.add_(peak_mass.gt(0).sum(1).float())
                per_peak_mapping_support = parent_nodes.new_zeros(
                    batch, chunk_peaks, n * n, dtype=torch.float32
                )
                mapping_weight_chunk = pair_weight.float().reshape(
                    batch, chunk_peaks, -1
                )
                per_peak_mapping_support.scatter_add_(
                    2, pair_ids_chunk, mapping_weight_chunk
                )
                per_peak_mapping_support.scatter_add_(
                    2, reverse_ids_chunk, mapping_weight_chunk
                )
                # Fractional effective independent-source count. Each peak
                # contributes at most one vote to a parent pair, while diffuse
                # or low-mass assignments contribute proportionally less.
                cross_peak_mapping_count_total.add_(
                    per_peak_mapping_support.clamp(0, 1).sum(1)
                )

        edge_evidence = edge_evidence.reshape(batch, n, n, self.bond_dim)
        edge_support = edge_support.reshape(batch, n, n, 1)
        edge_negative_support = edge_negative_support.reshape(batch, n, n, 1)
        edge_total_support = edge_total_support.reshape(batch, n, n, 1)
        edge_coverage_support = edge_coverage_support.reshape(batch, n, n, 1)
        evidence_normalizer = (
            edge_total_support if signed_evidence else edge_support
        )
        edge_evidence = edge_evidence / evidence_normalizer.clamp_min(1e-6)
        edge_evidence = (edge_evidence + edge_evidence.transpose(1, 2)) / 2
        edge_support = (edge_support + edge_support.transpose(1, 2)) / 2
        edge_negative_support = (
            edge_negative_support + edge_negative_support.transpose(1, 2)
        ) / 2
        edge_total_support = (edge_total_support + edge_total_support.transpose(1, 2)) / 2
        edge_coverage_support = (
            edge_coverage_support + edge_coverage_support.transpose(1, 2)
        ) / 2
        if not signed_evidence:
            edge_total_support = edge_support
        reliability_features = {}
        if compute_reliability:
            quality_denominator = edge_quality_weight.clamp_min(1e-8)
            mapping_denominator = edge_mapping_weight.clamp_min(1e-8)
            mapping_confidence = (edge_mapping_confidence / quality_denominator).clamp(0, 1)
            local_bond_presence_confidence = (
                edge_local_bond_presence_confidence / mapping_denominator
            ).clamp(0, 1)
            local_bond_confidence = (edge_local_bond_confidence / mapping_denominator).clamp(0, 1)
            local_bond_type_confidence = (
                edge_local_bond_type_confidence / quality_denominator
            ).clamp(0, 1)
            candidate_margin = (edge_candidate_margin / quality_denominator).clamp(0, 1)
            vector_norm_sq = cross_peak_vector.square().sum(-1)
            pair_weight_denominator = (
                cross_peak_norm.square() - cross_peak_norm_sq
            ).clamp_min(1e-8)
            pairwise_agreement = (
                (vector_norm_sq - cross_peak_vector_sq).clamp_min(0)
                / pair_weight_denominator
            ).clamp(0, 1)
            cross_peak_consistency = pairwise_agreement
            cross_peak_count = (-torch.expm1(
                -cross_peak_count_total.reshape(batch, n, n, 1).clamp_min(0)
            )).clamp(0, 1)
            independent_peak_count = cross_peak_mapping_count_total.reshape(
                batch, n, n, 1
            )
            mapping_confidence = mapping_confidence.reshape(batch, n, n, 1)
            local_bond_presence_confidence = local_bond_presence_confidence.reshape(
                batch, n, n, 1
            )
            local_bond_confidence = local_bond_confidence.reshape(batch, n, n, 1)
            local_bond_type_confidence = local_bond_type_confidence.reshape(
                batch, n, n, 1
            )
            candidate_margin = candidate_margin.reshape(batch, n, n, 1)
            cross_peak_consistency = cross_peak_consistency.reshape(batch, n, n, 1)
            mapping_confidence = (mapping_confidence + mapping_confidence.transpose(1, 2)) / 2
            local_bond_presence_confidence = (
                local_bond_presence_confidence
                + local_bond_presence_confidence.transpose(1, 2)
            ) / 2
            local_bond_confidence = (local_bond_confidence + local_bond_confidence.transpose(1, 2)) / 2
            local_bond_type_confidence = (
                local_bond_type_confidence
                + local_bond_type_confidence.transpose(1, 2)
            ) / 2
            candidate_margin = (candidate_margin + candidate_margin.transpose(1, 2)) / 2
            cross_peak_consistency = (cross_peak_consistency + cross_peak_consistency.transpose(1, 2)) / 2
            cross_peak_count = (cross_peak_count + cross_peak_count.transpose(1, 2)) / 2
            independent_peak_count = (
                independent_peak_count + independent_peak_count.transpose(1, 2)
            ) / 2
            reliability_features = {
                "edge_mapping_confidence": mapping_confidence,
                "edge_local_bond_presence_confidence": local_bond_presence_confidence,
                "edge_local_bond_confidence": local_bond_confidence,
                "edge_local_bond_type_confidence": local_bond_type_confidence,
                "edge_candidate_margin": candidate_margin,
                "edge_cross_peak_consistency": cross_peak_consistency,
                "edge_supporting_peak_count": cross_peak_count,
                "edge_independent_peak_count": independent_peak_count,
            }
        return {
            **fragment,
            "peak_evidence_weight": peak_evidence_weight,
            "mapping_indices": mapping_indices,
            "mapping_weights": mapping_weights,
            "edge_mapping_indices": edge_mapping_indices,
            "edge_mapping_weights": edge_mapping_weights,
            "edge_projection_slot_weight": slot_weight,
            "mapping_scores": mapping_scores,
            "mapping_logits": scores,
            "mapping_assignment_logits": partial_assignment_logits,
            "mapping_collision_mass": mapping_collision_mass,
            "mapping_unmatched_fraction": mapping_unmatched_fraction,
            "membership": membership,
            "boundary": boundary,
            "node_evidence": node_evidence,
            "edge_evidence": edge_evidence,
            "edge_support": edge_support,
            "edge_negative_support": edge_negative_support,
            "edge_total_support": edge_total_support,
            "edge_coverage_support": edge_coverage_support,
            "mapping_unassigned_probability": mapping_unassigned_probability,
            "mapping_dustbin_probability": mapping_dustbin_probability,
            "mapping_capacity_removed_probability": capacity_removed_probability,
            "mapping_topk_pruned_probability": mapping_topk_pruned_probability,
            "mapping_unassigned_fraction": mapping_unassigned_fraction,
            **reliability_features,
        }


def _candidate_quality(meta: dict, mappings: list, cfg) -> float:
    ppm = meta.get("mass_error_ppm")
    sigma = max(float(cfg.get("mass_sigma_ppm", 10.0)), 1e-3)
    try:
        ppm = float(ppm)
    except (TypeError, ValueError, OverflowError):
        ppm = float("nan")
    if math.isfinite(ppm):
        ratio = abs(ppm) / sigma
        mass_logp = -0.5 * ratio * ratio if math.isfinite(ratio) and ratio < math.sqrt(60.0) else -30.0
    else:
        mass_logp = -2.0
    weight = math.exp(max(mass_logp, -30.0))
    mode = str(cfg.get("candidate_weights", "composite"))
    if mode == "uniform":
        weight = 1.0
    elif mode == "composite":
        weight *= 1.0 if meta.get("complete") else 0.7
        weight *= 0.25 if meta.get("topology_compatible") is False else 1.0
        weight /= math.sqrt(max(len(mappings), 1))

    # Evidence-tier priority is an ordinal reliability hint, not a calibrated
    # probability. A zero decay preserves historical behavior; positive values
    # apply a soft relative prior to local-graph candidate hypotheses.
    tier_decay = float(cfg.get("fragment_evidence_tier_prior_decay", 0.0))
    if not math.isfinite(tier_decay) or tier_decay < 0:
        raise ValueError("fragment_evidence_tier_prior_decay 必须为有限非负数")
    try:
        tier_priority = float(meta.get("evidence_tier_priority"))
    except (TypeError, ValueError, OverflowError):
        tier_priority = float("nan")
    if math.isfinite(tier_priority) and tier_priority >= 0:
        weight *= math.exp(-tier_decay * tier_priority)
    return max(weight, 1e-12)


def _loss_mapping_indices(mapping_count: int, limit: int) -> list[int]:
    """Choose a deterministic, evenly spaced subset of source atom mappings."""
    if mapping_count <= limit:
        return list(range(mapping_count))
    if limit == 1:
        return [mapping_count // 2]
    return [
        round(index * (mapping_count - 1) / (limit - 1))
        for index in range(limit)
    ]


def _mapping_pair_coverage(
    mappings: list[list[int]], atom_count: int, device: torch.device
) -> torch.Tensor:
    """Return parent atom pairs whose bond state is observed by a fragment map.

    Two atoms in the same mapped fragment have an observed parent bond label,
    including an observed absence of a bond. Pairs spanning different
    fragments remain unobserved because an incomplete fragment is not evidence
    that a parent edge is absent.
    """
    if not mappings or atom_count <= 1:
        return torch.zeros(atom_count, atom_count, dtype=torch.bool, device=device)
    indicator = np.zeros((len(mappings), atom_count), dtype=np.float32)
    for row_index, mapping in enumerate(mappings):
        if mapping:
            indicator[row_index, mapping] = 1.0
    cooccur = indicator.T @ indicator
    np.fill_diagonal(cooccur, 0.0)
    return torch.as_tensor(cooccur > 0.0, dtype=torch.bool, device=device)


def _stack_pair_coverage(
    coverages: list[torch.Tensor],
) -> torch.Tensor:
    """Pad per-molecule square coverage masks to the largest graph in a batch."""
    if not coverages:
        return torch.zeros(0, 0, 0, dtype=torch.bool)
    width = max(int(coverage.shape[0]) for coverage in coverages)
    padded = coverages[0].new_zeros(
        len(coverages), width, width, dtype=torch.bool
    )
    for sample_index, coverage in enumerate(coverages):
        size = int(coverage.shape[0])
        if tuple(coverage.shape) != (size, size):
            raise ValueError("碎片原子对覆盖率必须是方阵")
        padded[sample_index, :size, :size] = coverage
    return padded


def _source_graph_descriptor(x: torch.Tensor, edges: torch.Tensor, ids: torch.Tensor,
                             bond_dim: int, local_nodes: int) -> torch.Tensor:
    sub_x = x[ids].float()
    sub_e = edges[ids[:, None], ids[None, :]].float()
    atom_profile = sub_x.mean(0)
    bond_profile = torch.zeros(bond_dim, device=x.device)
    if ids.numel() > 1:
        i, j = torch.triu_indices(ids.numel(), ids.numel(), offset=1, device=x.device)
        bond_profile = F.one_hot(sub_e[i, j].argmax(-1), num_classes=bond_dim).float().mean(0)
    adjacency = sub_e[..., 1:].sum(-1)
    degree = adjacency.sum(-1).round().long().clamp(max=5)
    degree_profile = F.one_hot(degree, num_classes=6).float().mean(0)
    edge_count = torch.triu(adjacency, diagonal=1).sum()
    cycle = ((edge_count - ids.numel() + 1).clamp_min(0) / max(ids.numel(), 1)).view(1)
    size = torch.tensor([math.log1p(ids.numel()) / math.log1p(local_nodes)], device=x.device)
    return torch.cat([atom_profile, bond_profile, degree_profile, cycle, size])


def _batched_mapping_targets(
    x: torch.Tensor,
    edges: torch.Tensor,
    adjacency: torch.Tensor,
    mappings: list[list[int]],
    bond_dim: int,
    local_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build membership, boundary, and source-graph targets for many maps at once.

    The maps are padded to a common local width. Padding is excluded from every
    reduction, preserving the per-map target definitions while avoiding dozens
    of tiny GPU allocations and launches for each spectrum.
    """
    count = len(mappings)
    atom_count = x.shape[0]
    max_size = max(len(mapping) for mapping in mappings)
    device = x.device
    lengths = torch.as_tensor([len(mapping) for mapping in mappings], dtype=torch.long)
    padded_ids = [
        [int(atom) for atom in mapping] + [0] * (max_size - len(mapping))
        for mapping in mappings
    ]
    ids = torch.as_tensor(padded_ids, dtype=torch.long, device=device)
    valid = torch.arange(max_size, device=device).unsqueeze(0) < lengths.to(device).unsqueeze(1)

    membership = torch.zeros((count, atom_count), dtype=torch.float32, device=device)
    membership.scatter_add_(1, ids, valid.to(torch.float32))
    membership.clamp_(max=1.0)
    outside = 1.0 - membership
    # This equals the original per-map boundary target: mapped atoms with at
    # least one adjacent atom outside the mapped set.
    boundary_hits = torch.bmm(adjacency.expand(count, -1, -1), outside.unsqueeze(-1)).squeeze(-1)
    boundary = (boundary_hits > 0).to(torch.float32) * membership

    x_float = x.float()
    edge_float = edges.float()
    gathered_x = x_float[ids]
    valid_float = valid.unsqueeze(-1).to(torch.float32)
    atom_profile = (gathered_x * valid_float).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    gathered_edges = edge_float[ids.unsqueeze(-1), ids.unsqueeze(-2)]
    local_adjacency = gathered_edges[..., 1:].sum(-1)
    local_pair_mask = valid.unsqueeze(1) & valid.unsqueeze(2)
    local_adjacency = local_adjacency * local_pair_mask
    degree = local_adjacency.sum(-1).round().long().clamp(max=5)
    degree_profile = (
        F.one_hot(degree, num_classes=6).float() * valid_float
    ).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    left, right = torch.triu_indices(max_size, max_size, offset=1, device=device)
    pair_valid = valid[:, left] & valid[:, right]
    pair_bonds = gathered_edges[:, left, right].argmax(-1)
    bond_one_hot = F.one_hot(pair_bonds, num_classes=bond_dim).float()
    bond_profile = (bond_one_hot * pair_valid.unsqueeze(-1)).sum(1)
    bond_profile = bond_profile / pair_valid.sum(1, keepdim=True).clamp_min(1)

    edge_count = (
        torch.triu(local_adjacency, diagonal=1)
    ).sum((1, 2))
    sizes = valid.sum(1).to(torch.float32)
    cycle = ((edge_count - sizes + 1).clamp_min(0) / sizes.clamp_min(1)).unsqueeze(-1)
    size_feature = (torch.log1p(sizes) / math.log1p(local_nodes)).unsqueeze(-1)
    descriptor = torch.cat([atom_profile, bond_profile, degree_profile, cycle, size_feature], dim=-1)
    return membership, boundary, descriptor


def _candidate_local_bond_loss(
    prediction: dict, parent_edges: torch.Tensor,
    b: int, k: int, positive_weight: float, mapping_scores_cpu: np.ndarray,
    activity_cpu: np.ndarray, active_weights: torch.Tensor,
    candidate_indices: list[int],
    mapping_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match unordered candidate atoms to slots, then score bonds and mappings."""
    slot_logits = prediction["local_bond_logits"][b, k].float()
    mapping_logits = prediction["mapping_logits"][b, k]
    if mapping_loss_weight == 0.0:
        # Mapping CE is still reported below, but it is metric-only when its
        # objective weight is zero. Detaching once avoids building its graph
        # and avoids switching grad mode repeatedly inside the slot loop.
        mapping_logits = mapping_logits.detach()
    mapping_logits = mapping_logits.float()
    if len(candidate_indices) < 2:
        zero = slot_logits.sum(dim=(-1, -2, -3)) * 0.0
        mapping_zero = mapping_logits.sum() * 0.0
        return zero, mapping_zero
    slot_losses = []
    mapping_losses = []
    assignment_rows = []
    assignment_parent_ids = []
    candidate_indices_array = np.asarray(candidate_indices, dtype=np.int64)
    for slot_id in range(slot_logits.shape[0]):
        scores = (mapping_scores_cpu[b, k, slot_id][:, candidate_indices]
                  + np.log(np.clip(activity_cpu[b, k, slot_id], 1e-8, 1))[:, None])
        local_rows_cpu, candidate_columns = linear_sum_assignment(-scores)
        assignment_rows.append(local_rows_cpu)
        assignment_parent_ids.append(candidate_indices_array[candidate_columns])

    # The Hungarian assignments are independent of the model graph. Transfer
    # every slot's compact index pair together instead of issuing one tiny
    # host-to-device copy per slot.
    assignment_indices = torch.as_tensor(
        np.stack((np.stack(assignment_rows), np.stack(assignment_parent_ids)), axis=1),
        device=slot_logits.device,
        dtype=torch.long,
    )
    pair_count = assignment_indices.shape[-1]
    left, right = torch.triu_indices(
        pair_count, pair_count, 1, device=slot_logits.device
    )
    slot_ids = torch.arange(slot_logits.shape[0], device=slot_logits.device)
    local_rows, parent_ids = assignment_indices[:, 0], assignment_indices[:, 1]
    labels = parent_edges[parent_ids[:, left], parent_ids[:, right]].argmax(-1)
    pair_logits = slot_logits[
        slot_ids[:, None], local_rows[:, left], local_rows[:, right]
    ]
    pair_losses = F.cross_entropy(
        pair_logits.reshape(-1, pair_logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    positive = labels != 0
    positive_count = positive.sum(-1)
    negative_count = (~positive).sum(-1)
    positive_mean = (pair_losses * positive).sum(-1) / positive_count.clamp_min(1)
    negative_mean = (pair_losses * ~positive).sum(-1) / negative_count.clamp_min(1)
    both = (positive_count > 0) & (negative_count > 0)
    balanced = positive_weight * positive_mean + (1 - positive_weight) * negative_mean
    slot_losses = torch.where(both, balanced, pair_losses.mean(-1))

    target_parent = parent_ids.detach()
    row_logits = mapping_logits[slot_ids[:, None], local_rows]
    row_loss = F.cross_entropy(
        row_logits.reshape(-1, row_logits.shape[-1]),
        target_parent.reshape(-1),
        reduction="none",
    ).reshape_as(target_parent)
    row_weight = active_weights[slot_ids[:, None], local_rows]
    mapping_losses = (row_loss * row_weight).sum(-1) / row_weight.sum(-1).clamp_min(1e-6)
    return slot_losses, mapping_losses


def _batched_candidate_local_losses(
    prediction: dict,
    parent_edges: torch.Tensor,
    parent_atom_types: torch.Tensor,
    b: int,
    peak_indices: list[int],
    positive_weight: float,
    mapping_scores_cpu: np.ndarray,
    activity_cpu: np.ndarray,
    active_weights: torch.Tensor,
    candidates: list[list[int]],
    mapping_loss_weight: float,
    atom_type_loss_weight: float,
    supervise_singleton_mappings: bool,
    compute_active_loss: bool = True,
    supervise_unmatched_mappings: bool = False,
    supervise_matched_assignment_rows: bool = False,
    bond_order_weights: list[float] | tuple[float, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute separate bond-presence and conditional bond-order objectives."""
    count = len(candidates)
    slot_logits = prediction["local_bond_logits"][b, peak_indices].float()
    mapping_logits = prediction["mapping_logits"][b, peak_indices]
    assignment_logits = prediction.get("mapping_assignment_logits")
    if assignment_logits is not None:
        assignment_logits = assignment_logits[b, peak_indices].float()
    atom_logits = prediction["local_atom_logits"][b, peak_indices].float()
    if mapping_loss_weight == 0.0:
        mapping_logits = mapping_logits.detach()
        if assignment_logits is not None:
            assignment_logits = assignment_logits.detach()
    mapping_logits = mapping_logits.float()
    _, slots, local_nodes = slot_logits.shape[:3]
    lengths = np.asarray([len(candidate) for candidate in candidates], dtype=np.int64)
    max_size = int(lengths.max())
    assignment_rows = np.zeros((count, slots, max_size), dtype=np.int64)
    assignment_parents = np.zeros((count, slots, max_size), dtype=np.int64)
    active_targets = (
        np.zeros((count, slots, local_nodes), dtype=np.float32)
        if compute_active_loss else None
    )

    log_activity_b = activity_cpu[b]
    scores_b = mapping_scores_cpu[b]
    build_assignment_targets = (
        (supervise_unmatched_mappings or supervise_matched_assignment_rows)
        and assignment_logits is not None
    )
    if build_assignment_targets:
        dustbin_class = int(mapping_logits.shape[-1])
        assignment_target_np = np.full((count, slots, local_nodes), -1, dtype=np.int64)
        valid_candidate_mask = np.zeros(count, dtype=bool)
        slot_grid = np.arange(slots, dtype=np.int64)[:, None]
    else:
        dustbin_class = 0
        assignment_target_np = None
        valid_candidate_mask = None
        slot_grid = None

    for candidate_index, candidate in enumerate(candidates):
        cand_len = len(candidate)
        if cand_len < 1 or (
            cand_len == 1
            and not supervise_singleton_mappings
            and atom_type_loss_weight <= 0
        ):
            continue
        candidate_array = np.asarray(candidate, dtype=np.int64)
        k = peak_indices[candidate_index]
        scores_bk_cand = scores_b[k][:, :, candidate_array] + log_activity_b[k][:, :, None]
        for slot_id in range(slots):
            local_rows_s, candidate_columns = linear_sum_assignment(-scores_bk_cand[slot_id])
            pair_count = len(local_rows_s)
            assignment_rows[candidate_index, slot_id, :pair_count] = local_rows_s
            assignment_parents[candidate_index, slot_id, :pair_count] = candidate_array[candidate_columns]
            if active_targets is not None:
                active_targets[candidate_index, slot_id, local_rows_s] = 1.0
        if build_assignment_targets and cand_len <= local_nodes:
            valid_candidate_mask[candidate_index] = True
            if supervise_unmatched_mappings:
                assignment_target_np[candidate_index] = dustbin_class
            rows_slice = assignment_rows[candidate_index, :, :cand_len]
            parents_slice = assignment_parents[candidate_index, :, :cand_len]
            assignment_target_np[candidate_index, slot_grid, rows_slice] = parents_slice

    device = slot_logits.device
    local_rows = torch.as_tensor(assignment_rows, dtype=torch.long, device=device)
    parent_ids = torch.as_tensor(assignment_parents, dtype=torch.long, device=device)
    lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=device)
    valid_position = torch.arange(max_size, device=device)[None, :] < lengths_t[:, None]
    if compute_active_loss:
        assert active_targets is not None
        active_target_tensor = torch.as_tensor(active_targets, dtype=torch.float32, device=device)
        active_prediction = prediction["local_active"][b, peak_indices].float().clamp(1e-6, 1 - 1e-6)
        active_bce = F.binary_cross_entropy(
            active_prediction, active_target_tensor, reduction="none"
        )
        active_positive = active_target_tensor.bool()
        active_negative = ~active_positive
        active_positive_count = active_positive.sum(-1)
        active_negative_count = active_negative.sum(-1)
        active_positive_mean = (
            (active_bce * active_positive).sum(-1) / active_positive_count.clamp_min(1)
        )
        active_negative_mean = (
            (active_bce * active_negative).sum(-1) / active_negative_count.clamp_min(1)
        )
        active_losses = 0.5 * (active_positive_mean + active_negative_mean)
    else:
        active_losses = slot_logits.sum(dim=(-1, -2, -3)) * 0.0
    left, right = torch.triu_indices(max_size, max_size, offset=1, device=device)
    valid_pair = (valid_position[:, left] & valid_position[:, right])[:, None, :]
    slot_ids = torch.arange(slots, device=device)[None, :, None]
    local_left, local_right = local_rows[:, :, left], local_rows[:, :, right]
    parent_left, parent_right = parent_ids[:, :, left], parent_ids[:, :, right]

    labels = parent_edges[parent_left, parent_right].argmax(-1)
    map_ids = torch.arange(count, device=device)[:, None, None]
    pair_logits = slot_logits[map_ids, slot_ids, local_left, local_right]
    valid_pair = valid_pair.expand_as(labels)
    positive = (labels != 0) & valid_pair
    negative = (~(labels != 0)) & valid_pair
    positive_count = positive.sum(-1)
    negative_count = negative.sum(-1)
    presence_logit = torch.logsumexp(pair_logits[..., 1:], dim=-1) - pair_logits[..., 0]
    presence_bce = F.binary_cross_entropy_with_logits(
        presence_logit, positive.float(), reduction="none"
    )
    presence_ordinary = (presence_bce * valid_pair).sum(-1) / valid_pair.sum(-1).clamp_min(1)
    if positive_weight <= 0.0:
        # Unbiased per-pair BCE + normalized local bond-count calibration
        # (eliminates 5x-11x dense-hairball bond inflation on large fragments)
        pred_b_cnt = (torch.sigmoid(presence_logit) * valid_pair.float()).sum(-1)
        true_b_cnt = positive_count.float()
        cnt_cal = F.smooth_l1_loss(pred_b_cnt, true_b_cnt, reduction="none") / lengths_t[:, None].float().clamp_min(1.0)
        presence_losses = presence_ordinary + 0.20 * cnt_cal
    else:
        positive_mean = (presence_bce * positive).sum(-1) / positive_count.clamp_min(1)
        negative_mean = (presence_bce * negative).sum(-1) / negative_count.clamp_min(1)
        both = (positive_count > 0) & (negative_count > 0)
        presence_balanced = positive_weight * positive_mean + (1 - positive_weight) * negative_mean
        presence_losses = torch.where(both, presence_balanced, presence_ordinary)
    positive_order_logits = pair_logits[..., 1:]
    order_targets = (labels - 1).clamp_min(0)
    order_ce = F.cross_entropy(
        positive_order_logits.reshape(-1, positive_order_logits.shape[-1]),
        order_targets.reshape(-1), reduction="none",
    ).reshape_as(labels)
    if bond_order_weights is not None:
        order_w_table = order_ce.new_tensor(bond_order_weights)
        if order_w_table.numel() == positive_order_logits.shape[-1] + 1:
            order_w_table = order_w_table[1:]
        order_w = order_w_table[order_targets] * positive.float()
        order_losses = (order_ce * order_w).sum(-1) / order_w.sum(-1).clamp_min(1.0)
    else:
        order_losses = (order_ce * positive).sum(-1) / positive_count.clamp_min(1)
    bond_losses = 0.5 * (presence_losses + order_losses)

    row_logits = mapping_logits[map_ids, slot_ids, local_rows]
    row_loss = F.cross_entropy(
        row_logits.reshape(-1, row_logits.shape[-1]),
        parent_ids.reshape(-1),
        reduction="none",
    ).reshape_as(parent_ids)
    row_weight = active_weights[map_ids, slot_ids, local_rows]
    row_weight = row_weight * valid_position[:, None, :]
    if build_assignment_targets:
        assignment_target = torch.as_tensor(assignment_target_np, dtype=torch.long, device=device)
        valid_cand_t = torch.as_tensor(valid_candidate_mask, dtype=torch.bool, device=device)[:, None, None]
        if supervise_matched_assignment_rows and not supervise_unmatched_mappings:
            # A candidate's omitted local rows are outside that fragment's
            # annotated atom set. The local-active loss supervises those rows
            # as inactive. They are not evidence that an active atom has no
            # parent, so do not use them as dustbin negatives here.
            supervised = (
                valid_cand_t
                & (assignment_target >= 0)
                & (assignment_target < dustbin_class)
            )
        else:
            supervised = valid_cand_t & (assignment_target >= 0)
        mapping_zero = mapping_logits.sum(dim=(-1, -2, -3)) * 0.0
        safe_assignment_target = assignment_target.clamp_min(0)
        full_ce = F.cross_entropy(
            assignment_logits.reshape(-1, assignment_logits.shape[-1]),
            safe_assignment_target.reshape(-1), reduction="none",
        ).reshape(count, slots, local_nodes)
        matched = supervised & (safe_assignment_target < mapping_logits.shape[-1])
        unmatched = supervised & (safe_assignment_target == mapping_logits.shape[-1])
        matched_mean = (full_ce * matched).sum(-1) / matched.sum(-1).clamp_min(1)
        unmatched_mean = (full_ce * unmatched).sum(-1) / unmatched.sum(-1).clamp_min(1)
        if supervise_unmatched_mappings:
            mapping_losses = torch.where(
                matched.any(-1) & unmatched.any(-1),
                0.5 * (matched_mean + unmatched_mean),
                torch.where(matched.any(-1), matched_mean, unmatched_mean),
            )
        else:
            mapping_losses = matched_mean
        mapping_losses = torch.where(supervised.any(-1), mapping_losses, mapping_zero[:, None])
    else:
        mapping_losses = (row_loss * row_weight).sum(-1) / row_weight.sum(-1).clamp_min(1e-6)

    has_pair = (lengths_t >= 2)[:, None]
    has_mapping = (lengths_t >= (1 if supervise_singleton_mappings else 2))[:, None]
    bond_zero = slot_logits.sum(dim=(-1, -2, -3)) * 0.0
    presence_losses = torch.where(has_pair, presence_losses, bond_zero)
    order_losses = torch.where(has_pair, order_losses, bond_zero)
    bond_losses = torch.where(has_pair, bond_losses, bond_zero)
    mapping_zero = mapping_logits.sum(dim=(-1, -2, -3)) * 0.0
    mapping_losses = torch.where(has_mapping, mapping_losses, mapping_zero[:, None])

    if atom_type_loss_weight > 0:
        atom_targets = parent_atom_types[parent_ids].argmax(-1)
        atom_ce = F.cross_entropy(
            atom_logits[map_ids, slot_ids, local_rows].reshape(-1, atom_logits.shape[-1]),
            atom_targets.reshape(-1), reduction="none",
        ).reshape_as(atom_targets)
        atom_weights = active_weights[map_ids, slot_ids, local_rows] * valid_position[:, None, :]
        atom_type_losses = (
            (atom_ce * atom_weights).sum(-1)
            / atom_weights.sum(-1).clamp_min(1e-6)
        )
        atom_type_losses = torch.where(
            lengths_t[:, None] > 0, atom_type_losses, mapping_zero[:, None]
        )
    else:
        atom_type_losses = mapping_zero[:, None].expand(-1, slots)
    return (
        bond_losses, presence_losses, order_losses, mapping_losses,
        atom_type_losses, active_losses,
    )


def _injective_candidate_slot_marginal(
    candidate_slot_losses: torch.Tensor,
    choice_probabilities: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Marginalize candidate-to-slot assignments while preventing slot reuse.

    Returns a normalized negative log likelihood and posterior assignment mass
    with shape ``[candidate_count, slot_count]``. Candidate and slot ordering do
    not define chemical labels.
    """
    if candidate_slot_losses.ndim != 2:
        raise ValueError("candidate_slot_losses must have shape [candidates, slots]")
    candidate_count, slot_count = candidate_slot_losses.shape
    if candidate_count < 1 or slot_count < candidate_count:
        raise ValueError("injective assignment requires 1 <= candidates <= slots")
    if choice_probabilities.shape != (slot_count,):
        raise ValueError("choice_probabilities must have one value per slot")

    log_choice = choice_probabilities.float().clamp_min(1e-12).log()
    cache_key = (candidate_count, slot_count, str(candidate_slot_losses.device))
    assignment_tensor = _SLOT_ASSIGNMENT_CACHE.get(cache_key)
    if assignment_tensor is None:
        # Four slots require at most 24 assignments. Cache the tiny index table
        # so the per-peak loss avoids repeated CPU enumeration and device copies.
        assignment_rows = []

        def build_assignments(prefix: tuple[int, ...], available: tuple[int, ...]):
            if len(prefix) == candidate_count:
                assignment_rows.append(prefix)
                return
            for slot_index in available:
                build_assignments(
                    prefix + (slot_index,),
                    tuple(value for value in available if value != slot_index),
                )

        build_assignments((), tuple(range(slot_count)))
        assignment_tensor = torch.as_tensor(
            assignment_rows, dtype=torch.long, device=candidate_slot_losses.device
        )
        _SLOT_ASSIGNMENT_CACHE[cache_key] = assignment_tensor
    candidate_indices = torch.arange(candidate_count, device=assignment_tensor.device)
    prior_scores = log_choice[assignment_tensor].sum(-1)
    joint_scores = prior_scores - candidate_slot_losses[
        candidate_indices[None, :], assignment_tensor
    ].sum(-1)
    log_prior_normalizer = torch.logsumexp(prior_scores, dim=0)
    log_joint_normalizer = torch.logsumexp(joint_scores, dim=0)
    assignment_posterior = torch.softmax(joint_scores.detach(), dim=0)
    slot_marginals = candidate_slot_losses.new_zeros(candidate_count, slot_count)
    for candidate_index in range(candidate_count):
        slot_marginals[candidate_index].scatter_add_(
            0, assignment_tensor[:, candidate_index], assignment_posterior
        )
    return log_prior_normalizer - log_joint_normalizer, slot_marginals


def _injective_candidate_slot_marginal_batch(
    candidate_slot_losses: torch.Tensor,
    log_choice: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched version of ``_injective_candidate_slot_marginal``.

    Args:
        candidate_slot_losses: ``[P, C, S]`` per-peak candidate-by-slot losses.
        log_choice: ``[P, S]`` log slot choice probabilities.
    Returns:
        ``(graph_losses [P], slot_marginals [P, C, S])``.
    """
    peak_count, candidate_count, slot_count = candidate_slot_losses.shape
    clamped_log_choice = log_choice.float().clamp_min(math.log(1e-12))
    cache_key = (candidate_count, slot_count, str(candidate_slot_losses.device))
    assignment_tensor = _SLOT_ASSIGNMENT_CACHE.get(cache_key)
    if assignment_tensor is None:
        assignment_rows = []

        def build_assignments(prefix: tuple[int, ...], available: tuple[int, ...]):
            if len(prefix) == candidate_count:
                assignment_rows.append(prefix)
                return
            for slot_index in available:
                build_assignments(
                    prefix + (slot_index,),
                    tuple(value for value in available if value != slot_index),
                )

        build_assignments((), tuple(range(slot_count)))
        assignment_tensor = torch.as_tensor(
            assignment_rows, dtype=torch.long, device=candidate_slot_losses.device
        )
        _SLOT_ASSIGNMENT_CACHE[cache_key] = assignment_tensor
    candidate_indices = torch.arange(candidate_count, device=assignment_tensor.device)
    prior_scores = clamped_log_choice[:, assignment_tensor].sum(-1)  # [P, A]
    joint_scores = prior_scores - candidate_slot_losses[
        :, candidate_indices[None, :], assignment_tensor
    ].sum(-1)  # [P, A]
    log_prior_normalizer = torch.logsumexp(prior_scores, dim=1)
    log_joint_normalizer = torch.logsumexp(joint_scores, dim=1)
    assignment_posterior = torch.softmax(joint_scores.detach(), dim=1)  # [P, A]
    slot_marginals = candidate_slot_losses.new_zeros(peak_count, candidate_count, slot_count)
    expanded_assign = assignment_tensor.unsqueeze(0).expand(peak_count, -1, -1)  # [P, A, C]
    for candidate_index in range(candidate_count):
        slot_marginals[:, candidate_index, :].scatter_add_(
            1, expanded_assign[:, :, candidate_index], assignment_posterior
        )
    return log_prior_normalizer - log_joint_normalizer, slot_marginals


_RELATION_POSITION_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _relation_pair_positions(
    left_count: int, right_count: int, relation_limit: int
) -> tuple[np.ndarray, np.ndarray]:
    key = (left_count, right_count, relation_limit)
    cached = _RELATION_POSITION_CACHE.get(key)
    if cached is not None:
        return cached
    total = left_count * right_count
    if total <= relation_limit:
        positions = np.arange(total, dtype=np.int64)
    else:
        count = relation_limit
        positions = np.asarray(
            [round(i * (total - 1) / max(count - 1, 1)) for i in range(count)],
            dtype=np.int64,
        )
    result = (positions // right_count, positions % right_count)
    if len(_RELATION_POSITION_CACHE) < 16384:
        _RELATION_POSITION_CACHE[key] = result
    return result


def _slot_pair_relation_logits(
    module, left_slot_embeddings: torch.Tensor, right_slot_embeddings: torch.Tensor
) -> torch.Tensor:
    """Apply the existing relation head to every ordered pair of local slots."""
    squeeze_pair_axis = left_slot_embeddings.ndim == 2 and right_slot_embeddings.ndim == 2
    if squeeze_pair_axis:
        left_slot_embeddings = left_slot_embeddings.unsqueeze(0)
        right_slot_embeddings = right_slot_embeddings.unsqueeze(0)
    if (left_slot_embeddings.ndim != 3 or right_slot_embeddings.ndim != 3
            or left_slot_embeddings.shape != right_slot_embeddings.shape):
        raise ValueError("slot embeddings must have matching [pairs, slots, hidden] shapes")
    left_slot_embeddings = left_slot_embeddings.float()
    right_slot_embeddings = right_slot_embeddings.float()
    left = left_slot_embeddings[:, :, None, :].expand(
        -1, -1, right_slot_embeddings.shape[1], -1
    )
    right = right_slot_embeddings[:, None, :, :].expand(
        -1, left_slot_embeddings.shape[1], -1, -1
    )
    product = left * right
    difference = (left - right).abs()
    forward = module.relation_head(
        torch.cat([left, right, product, difference], dim=-1)
    )
    reverse = module.relation_head(
        torch.cat([right, left, product, difference], dim=-1)
    )
    shared = 0.5 * (forward[..., 0] + reverse[..., 0])
    logits = torch.stack([
        shared,
        forward[..., 1], reverse[..., 1],
        forward[..., 2], reverse[..., 2],
    ], dim=-1)
    return logits.squeeze(0) if squeeze_pair_axis else logits


def _candidate_conditioned_relation_pair_loss(
    module,
    left_slot_embeddings: torch.Tensor,
    right_slot_embeddings: torch.Tensor,
    left_choices: list[tuple[int, set[int], tuple[int, ...] | None, float]],
    right_choices: list[tuple[int, set[int], tuple[int, ...] | None, float]],
    left_slot_posteriors: dict[int, torch.Tensor],
    right_slot_posteriors: dict[int, torch.Tensor],
    *,
    same_precursor_state: bool,
    mapping_pair_limit: int = 1,
    precomputed_slot_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, int, int]:
    """Train five relation channels against matched candidate-slot pairs."""
    slot_logits = (
        precomputed_slot_logits.float()
        if precomputed_slot_logits is not None
        else _slot_pair_relation_logits(
            module, left_slot_embeddings, right_slot_embeddings
        ).float()
    )
    left_by_candidate: dict[int, list[tuple[set[int], tuple[int, ...] | None, float]]] = {}
    right_by_candidate: dict[int, list[tuple[set[int], tuple[int, ...] | None, float]]] = {}
    for candidate_id, atom_set, formula, weight in left_choices:
        if candidate_id in left_slot_posteriors:
            left_by_candidate.setdefault(candidate_id, []).append((atom_set, formula, weight))
    for candidate_id, atom_set, formula, weight in right_choices:
        if candidate_id in right_slot_posteriors:
            right_by_candidate.setdefault(candidate_id, []).append((atom_set, formula, weight))

    candidate_pair_losses = []
    observation_count = 0
    relation_cache: dict[tuple[tuple[int, ...] | None, tuple[int, ...] | None], tuple[bool, bool]] = {}
    for left_candidate, left_mappings in left_by_candidate.items():
        for right_candidate, right_mappings in right_by_candidate.items():
            mapping_pairs = [
                (left, right)
                for left in left_mappings
                for right in right_mappings
            ]
            if not mapping_pairs:
                continue
            take = min(len(mapping_pairs), max(1, int(mapping_pair_limit)))
            if take == len(mapping_pairs):
                positions = list(range(len(mapping_pairs)))
            elif module.training:
                positions = np.random.permutation(len(mapping_pairs))[:take].tolist()
            else:
                positions = [
                    round(index * (len(mapping_pairs) - 1) / max(take - 1, 1))
                    for index in range(take)
                ]

            target_rows = []
            mask_rows = []
            row_weights = []
            left_posterior = left_slot_posteriors[left_candidate].detach().float()
            right_posterior = right_slot_posteriors[right_candidate].detach().float()
            for position in positions:
                (left_atoms, left_formula, left_weight), (
                    right_atoms, right_formula, right_weight
                ) = mapping_pairs[position]
                neutral_key = (left_formula, right_formula)
                known = (
                    left_formula is not None
                    and right_formula is not None
                    and same_precursor_state
                )
                if neutral_key not in relation_cache:
                    if known:
                        difference = tuple(
                            left_value - right_value
                            for left_value, right_value in zip(left_formula, right_formula)
                        )
                        reverse_difference = tuple(-value for value in difference)
                        relation_cache[neutral_key] = (
                            difference in NEUTRAL_LOSS_SET,
                            reverse_difference in NEUTRAL_LOSS_SET,
                        )
                    else:
                        relation_cache[neutral_key] = (False, False)
                neutral_left, neutral_right = relation_cache[neutral_key]
                target_rows.append([
                    len(left_atoms & right_atoms) / max(len(left_atoms | right_atoms), 1),
                    float(right_atoms.issubset(left_atoms)),
                    float(left_atoms.issubset(right_atoms)),
                    float(neutral_left), float(neutral_right),
                ])
                mask_rows.append([True, True, True, known, known])
                row_weights.append(max(left_weight * right_weight, 1e-12))
            observation_count += len(positions)

            targets = slot_logits.new_tensor(target_rows)
            masks = torch.as_tensor(mask_rows, dtype=torch.bool, device=slot_logits.device)
            weights = slot_logits.new_tensor(row_weights)
            weights = weights / weights.sum().clamp_min(1e-12)
            left_prob = left_posterior.to(slot_logits.device)
            right_prob = right_posterior.to(slot_logits.device)
            slot_assignment_mass = left_prob[:, None] * right_prob[None, :]
            logits = slot_logits.unsqueeze(0).expand(len(positions), -1, -1, -1)
            bce = F.binary_cross_entropy_with_logits(
                logits, targets[:, None, None, :].expand_as(logits), reduction="none"
            )
            masked_bce = bce * masks[:, None, None, :]
            per_slot_loss = masked_bce.sum(-1) / masks.sum(-1).clamp_min(1)[:, None, None]
            per_mapping_loss = (per_slot_loss * slot_assignment_mass[None]).sum((-1, -2))
            candidate_pair_losses.append((per_mapping_loss * weights).sum())

    if not candidate_pair_losses:
        return None, 0, 0
    return torch.stack(candidate_pair_losses).mean(), len(candidate_pair_losses), observation_count


def _component_term_for_diagnostics(
    value: torch.Tensor, preserve_gradients: bool = False,
) -> torch.Tensor:
    value = value.reshape(-1)
    return value if preserve_gradients else value.detach()


def fragment_relation_loss(
    module,
    prediction,
    batch,
    cfg,
    *,
    compute_local=True,
    compute_projection=True,
    vectorize_relation_targets=False,
):
    """Marginal local supervision plus optional direct parent-edge projection losses."""
    zero = prediction["evidence"].sum() * 0.0
    graph_terms, confidence_terms, confidence_neg_terms, peak_presence_terms, relation_terms = [], [], [], [], []
    component_terms = {
        "membership": [], "descriptor": [], "local_bond": [],
        "local_bond_presence": [], "local_bond_type": [],
        "local_atom_type": [], "local_active": [], "formula": [],
        "mass": [], "boundary": [],
    }
    preserve_component_gradients = bool(
        cfg.get("fragment_component_gradients_for_diagnostics", False)
    )

    def record_component(value: torch.Tensor) -> torch.Tensor:
        return _component_term_for_diagnostics(
            value, preserve_component_gradients
        )
    mapping_terms, projection_ranking_terms = [], []
    relation_consistency_weight_terms = []
    projection_presence_terms, projection_type_terms = [], []
    supervised_spectrum_count = 0
    supervised_peak_count = 0
    supervised_mapping_count = 0
    candidate_relation_pair_count = 0
    candidate_relation_observation_count = 0
    projection_true_positive = zero.detach().clone()
    projection_predicted_positive = zero.detach().clone()
    projection_target_positive = zero.detach().clone()
    projection_type_correct = zero.detach().clone()
    projection_type_count = zero.detach().clone()
    projection_presence_brier = zero.detach().clone()
    projection_presence_pair_count = zero.detach().clone()
    projection_presence_projected_pair_count = zero.detach().clone()
    projection_annotation_pair_count = zero.detach().clone()
    projection_coverage_by_sample: list[torch.Tensor] = []
    metadata_batch = batch.get("fragment_candidates", [])
    candidate_mappings_batch = batch.get("candidate_mappings", [])
    relation_consistency_enabled = bool(
        cfg.get("fragment_relation_consistency_weighting", False)
    )
    vectorize_relation_targets = (
        bool(vectorize_relation_targets) and not relation_consistency_enabled
    )
    formula_weight = float(cfg.get("fragment_formula_loss_weight", 0.25))
    formula_size_scale = float(cfg.get("fragment_formula_size_scale", 0.0))
    mass_weight = float(cfg.get("fragment_mass_loss_weight", 0.0))
    local_active_count_weight = float(
        cfg.get("fragment_local_active_count_loss_weight", 0.0)
    )
    boundary_weight = float(cfg.get("fragment_boundary_loss_weight", 0.5))
    membership_weight = float(cfg.get("fragment_membership_loss_weight", 1.0))
    local_bond_weight = float(cfg.get("fragment_local_bond_loss_weight", 0.5))
    mapping_weight = float(cfg.get("fragment_mapping_loss_weight", 0.5))
    local_active_weight = float(cfg.get("fragment_local_active_loss_weight", 0.0))
    mapping_unmatched_supervision = bool(
        cfg.get("fragment_mapping_unmatched_supervision_enabled", False)
    )
    mapping_matched_assignment_supervision = bool(
        cfg.get("fragment_mapping_matched_assignment_supervision_enabled", False)
    )
    if (mapping_unmatched_supervision or mapping_matched_assignment_supervision) and prediction.get("mapping_assignment_logits") is None:
        raise ValueError(
            "mapping assignment supervision requires partial_sinkhorn mapping logits"
        )
    slot_matching_enabled = bool(cfg.get("fragment_candidate_slot_matching_enabled", False))
    candidate_conditioned_relation_enabled = bool(
        cfg.get("fragment_candidate_conditioned_relation_loss_enabled", False)
    )
    local_atom_type_weight = float(cfg.get("fragment_local_atom_type_loss_weight", 0.0))
    supervise_singleton_mappings = bool(
        cfg.get("fragment_mapping_singleton_loss_enabled", False)
    )
    peak_presence_weight = float(
        cfg.get("fragment_peak_presence_loss_weight", 0.0)
    )
    peak_presence_positive_weight = float(
        cfg.get("fragment_peak_presence_positive_weight", 0.5)
    )
    confidence_negative_weight = float(
        cfg.get("fragment_confidence_negative_weight", 0.0)
    )
    positive_bond_weight = float(cfg.get("fragment_positive_bond_weight", 0.5))
    raw_bond_order_weights = cfg.get("fragment_local_bond_order_weights", None)
    bond_order_weights = (
        [float(w) for w in raw_bond_order_weights]
        if raw_bond_order_weights is not None else None
    )
    if not 0 <= positive_bond_weight < 1:
        raise ValueError("fragment_positive_bond_weight 必须在 [0, 1) 之间（0 表示无偏标准 BCE）")
    if peak_presence_weight < 0:
        raise ValueError("fragment_peak_presence_loss_weight 必须为非负数")
    if local_atom_type_weight < 0:
        raise ValueError("fragment_local_atom_type_loss_weight 必须为非负数")
    if local_active_weight < 0:
        raise ValueError("fragment_local_active_loss_weight 必须为非负数")
    if candidate_conditioned_relation_enabled and not slot_matching_enabled:
        raise ValueError(
            "候选条件关系损失要求 fragment_candidate_slot_matching_enabled=true"
        )
    if candidate_conditioned_relation_enabled and relation_consistency_enabled:
        raise ValueError(
            "候选条件关系损失已经逐候选监督，不能再启用 relation consistency variance weighting"
        )
    if candidate_conditioned_relation_enabled and "slot_embedding" not in prediction:
        raise ValueError("候选条件关系损失需要 prediction['slot_embedding']")
    if not 0 < peak_presence_positive_weight < 1:
        raise ValueError("fragment_peak_presence_positive_weight 必须在 0 与 1 之间")
    loss_mapping_limit = int(cfg.get("loss_max_mappings_per_candidate", 4))
    exclude_precursor = bool(cfg.get("fragment_supervision_exclude_precursor", False))
    candidate_quality_cfg = {
        "mass_sigma_ppm": cfg.get("mass_sigma_ppm", 10.0),
        "candidate_weights": cfg.get("candidate_weights", "composite"),
        "fragment_evidence_tier_prior_decay": cfg.get(
            "fragment_evidence_tier_prior_decay", 0.0
        ),
    }
    if loss_mapping_limit < 1:
        raise ValueError("loss_max_mappings_per_candidate 必须至少为 1")
    bond_dim = prediction["local_bond"].shape[-1]

    if compute_local:
        # One host transfer per batch avoids a GPU synchronization for every
        # candidate and slot in the non-differentiable assignment step.
        mapping_scores_cpu = prediction["mapping_scores"].float().cpu().numpy()
        activity_cpu = np.log(
            np.clip(prediction["local_active"].detach().float().cpu().numpy(), 1e-8, 1.0)
        )
        raw_conf_tensor = prediction.get("raw_confidence", prediction["confidence"])

        # Validate once per batch. Checking every candidate mapping below forces a
        # CUDA-to-host synchronization for each Python boolean conversion.
        if not torch.isfinite(prediction["membership"]).all():
            bad = (~torch.isfinite(prediction["membership"])).sum().item()
            raise FloatingPointError(f"Non-finite membership predictions: bad={bad}")

        for b, peaks in enumerate(candidate_mappings_batch):
            n = int(batch["num_atoms"][b]) if "num_atoms" in batch else int(batch["node_mask"][b].sum())
            x, edges = batch["X"][b, :n].float(), batch["A"][b, :n, :n].float()
            parent_edges_padded = batch["A"][b].float()
            coverage_mappings: list[list[int]] = []
            adjacency = edges[..., 1:].sum(-1).clamp(max=1.0)
            metadata = metadata_batch[b] if metadata_batch else []
            condition_rows = batch.get("supervision_metadata", [])
            spectrum_condition = condition_rows[b] if b < len(condition_rows) else {}
            supervised = []
            candidate_slot_posteriors: dict[int, dict[int, torch.Tensor]] = {}
            peak_loss_records = []
            all_mapping_records = []
            for k, candidate_groups in enumerate(peaks):
                if not candidate_groups:
                    continue
                start = len(all_mapping_records)
                prepared_candidates = []
                for c, mappings in enumerate(candidate_groups):
                    meta = metadata[k][c] if k < len(metadata) and c < len(metadata[k]) else {}
                    if exclude_precursor and meta.get("candidate_role") == "precursor":
                        continue
                    selected_mapping_indices = _loss_mapping_indices(
                        len(mappings), loss_mapping_limit
                    )
                    valid_mappings = []
                    for mapping_index in selected_mapping_indices:
                        mapping = mappings[mapping_index]
                        if (not mapping or len(mapping) > module.local_nodes
                                or min(mapping) < 0 or max(mapping) >= n):
                            continue
                        valid_mappings.append(mapping)
                    if not valid_mappings:
                        continue
                    mapping_signature = None
                    if slot_matching_enabled:
                        mapping_signature = tuple(sorted(
                            tuple(sorted(int(atom) for atom in mapping))
                            for mapping in valid_mappings
                        ))
                    if slot_matching_enabled and any(
                        item["mapping_signature"] == mapping_signature
                        for item in prepared_candidates
                    ):
                        continue
                    prepared_candidates.append({
                        "candidate_index": c,
                        "mappings": valid_mappings,
                        "quality": _candidate_quality(meta, mappings, candidate_quality_cfg),
                        "formula": parse_fragment_formula(meta.get("formula")),
                        "mapping_signature": mapping_signature,
                        "prior_mapping_count": len(selected_mapping_indices),
                    })
                max_candidates = int(module.slots)
                if slot_matching_enabled and len(prepared_candidates) > max_candidates:
                    if module.training:
                        sampled = np.random.permutation(
                            len(prepared_candidates)
                        )[:max_candidates].tolist()
                    else:
                        sampled = sorted(
                            range(len(prepared_candidates)),
                            key=lambda index: (
                                -prepared_candidates[index]["quality"],
                                prepared_candidates[index]["mapping_signature"],
                            ),
                        )[:max_candidates]
                    prepared_candidates = [prepared_candidates[index] for index in sampled]
                for candidate in prepared_candidates:
                    c = candidate["candidate_index"]
                    quality = candidate["quality"]
                    formula_target = candidate["formula"]
                    mappings = candidate["mappings"]
                    selected_count = (
                        len(mappings) if slot_matching_enabled
                        else candidate["prior_mapping_count"]
                    )
                    for mapping in mappings:
                        coverage_mappings.append([int(atom) for atom in mapping])
                        all_mapping_records.append((
                            k, c, mapping, formula_target, quality,
                            selected_count,
                        ))
                peak_loss_records.append((k, candidate_groups, start, len(all_mapping_records)))

            if all_mapping_records:
                supervised_spectrum_count += 1
                supervised_mapping_count += len(all_mapping_records)
                all_mappings = [record[2] for record in all_mapping_records]
                peak_indices = [record[0] for record in all_mapping_records]
                target_memberships, target_boundaries, target_descriptors = (
                    _batched_mapping_targets(
                        x, edges, adjacency, all_mappings, bond_dim, module.local_nodes
                    )
                )
                active_weights = torch.stack([
                    prediction["local_active"][b, k].detach().float()
                    for k in peak_indices
                ])
                bond_losses, bond_presence_losses, bond_type_losses, mapping_losses, atom_type_losses, active_losses = _batched_candidate_local_losses(
                    prediction, parent_edges_padded, x, b, peak_indices, positive_bond_weight,
                    mapping_scores_cpu, activity_cpu, active_weights,
                    all_mappings, mapping_weight, local_atom_type_weight,
                    supervise_singleton_mappings,
                    compute_active_loss=local_active_weight > 0,
                    supervise_unmatched_mappings=mapping_unmatched_supervision,
                    supervise_matched_assignment_rows=mapping_matched_assignment_supervision,
                    bond_order_weights=bond_order_weights,
                )

                record_count = len(all_mapping_records)
                peak_index_tensor = torch.as_tensor(
                    peak_indices, dtype=torch.long,
                    device=prediction["membership"].device,
                )
                pred_membership = prediction["membership"][b].index_select(
                    0, peak_index_tensor
                )[:, :, :n].float().clamp(1e-6, 1 - 1e-6)
                pred_boundary = prediction["boundary"][b].index_select(
                    0, peak_index_tensor
                )[:, :, :n].float().clamp(1e-6, 1 - 1e-6)
                descriptor_pred = prediction["slot_descriptor"][b].index_select(
                    0, peak_index_tensor
                ).float()
                formula_pred = prediction["fragment_formula_counts"][b].index_select(
                    0, peak_index_tensor
                ).float()
                membership_loss = F.binary_cross_entropy(
                    pred_membership,
                    target_memberships[:, None, :].expand(-1, pred_membership.shape[1], -1),
                    reduction="none",
                ).mean(-1)
                boundary_pos = target_boundaries.sum(-1)
                boundary_neg = n - boundary_pos
                boundary_pos_weight = (
                    boundary_neg / boundary_pos.clamp_min(1)
                ).clamp(max=50.0)
                boundary_bce = -(
                    boundary_pos_weight[:, None, None]
                    * target_boundaries[:, None, :]
                    * pred_boundary.log()
                    + (1 - target_boundaries[:, None, :])
                    * torch.log1p(-pred_boundary)
                )
                boundary_loss = boundary_bce.mean(-1)
                descriptor_loss = F.smooth_l1_loss(
                    descriptor_pred, target_descriptors[:, None, :].expand_as(descriptor_pred),
                    reduction="none",
                ).mean(-1)
                formula_dim = prediction["fragment_formula_counts"].shape[-1]
                formula_valid_values = [
                    formula_target is not None and len(formula_target) == formula_dim
                    for _, _, _, formula_target, _, _ in all_mapping_records
                ]
                formula_targets = torch.as_tensor([
                    formula_target if valid else [0] * formula_dim
                    for (_, _, _, formula_target, _, _), valid
                    in zip(all_mapping_records, formula_valid_values)
                ], dtype=formula_pred.dtype, device=formula_pred.device)
                formula_valid = torch.as_tensor(
                    formula_valid_values, dtype=torch.bool, device=formula_pred.device
                )
                formula_loss = F.smooth_l1_loss(
                    formula_pred,
                    formula_targets[:, None, :].expand_as(formula_pred),
                    reduction="none",
                ).mean(-1) * formula_valid[:, None]
                if formula_size_scale > 0.0:
                    size_mult = 1.0 + formula_size_scale * min(max((float(n) - 15.0) / 15.0, 0.0), 1.5)
                    formula_loss = formula_loss * size_mult
                active_count_loss = formula_loss.new_zeros(formula_loss.shape)
                if local_active_count_weight > 0:
                    pred_active_sum = prediction["local_active"][b].index_select(
                        0, peak_index_tensor
                    ).float().sum(-1)
                    target_active_count = torch.as_tensor(
                        [float(len(m)) for m in all_mappings],
                        dtype=pred_active_sum.dtype,
                        device=pred_active_sum.device,
                    )
                    active_count_loss = F.smooth_l1_loss(
                        pred_active_sum,
                        target_active_count[:, None].expand_as(pred_active_sum),
                        reduction="none",
                    )
                mass_loss = formula_loss.new_zeros(formula_loss.shape)
                if mass_weight > 0 and "S" in batch and batch["S"] is not None:
                    element_masses = formula_pred.new_tensor(FORMULA_ELEMENT_MASSES[:formula_dim])
                    pred_mass = (formula_pred * element_masses.view(1, 1, -1)).sum(-1)
                    obs_mz = batch["S"][b, :, 0].index_select(0, peak_index_tensor).float()
                    mz_valid = obs_mz > 1e-4
                    mass_loss = F.smooth_l1_loss(
                        pred_mass / 100.0,
                        (obs_mz / 100.0)[:, None].expand_as(pred_mass),
                        reduction="none",
                    ) * mz_valid[:, None]
                    if mz_valid.any():
                        component_terms["mass"].append(
                            record_component(mass_loss[mz_valid[:, None].expand_as(mass_loss)])
                        )
                component_terms["membership"].append(
                    record_component(membership_loss)
                )
                component_terms["descriptor"].append(
                    record_component(descriptor_loss)
                )
                component_terms["local_bond"].append(
                    record_component(bond_losses)
                )
                component_terms["local_bond_presence"].append(
                    record_component(bond_presence_losses)
                )
                component_terms["local_bond_type"].append(
                    record_component(bond_type_losses)
                )
                component_terms["local_atom_type"].append(
                    record_component(atom_type_losses)
                )
                component_terms["local_active"].append(
                    record_component(active_losses)
                )
                component_terms["boundary"].append(
                    record_component(boundary_loss)
                )
                valid_formula_slots = formula_valid[:, None].expand_as(formula_loss)
                if any(formula_valid_values):
                    component_terms["formula"].append(
                        record_component(formula_loss[valid_formula_slots])
                    )
                all_map_losses = (
                    membership_weight * membership_loss + descriptor_loss
                    + local_bond_weight * bond_losses
                    + mapping_weight * mapping_losses
                    + local_active_weight * active_losses
                    + local_active_count_weight * active_count_loss
                    + local_atom_type_weight * atom_type_losses
                    + formula_weight * formula_loss
                    + mass_weight * mass_loss
                    + boundary_weight * boundary_loss
                )
                mapping_terms.append(mapping_losses.mean(-1))

                slot_buckets: dict[int, tuple[list[int], list[torch.Tensor], list[list[float]], list[list[int]], list[float]]] = {}
                peak_ambiguity_weight_enabled = bool(
                    cfg.get("fragment_peak_ambiguity_weighting_enabled", False)
                )
                for k, candidate_groups, start, end in peak_loss_records:
                    if start == end:
                        continue
                    supervised_peak_count += 1
                    raw_cand_count = max(len(candidate_groups), 1)
                    peak_purity_w = (
                        1.0 / math.sqrt(float(raw_cand_count))
                        if peak_ambiguity_weight_enabled
                        else 1.0
                    )
                    records = all_mapping_records[start:end]
                    losses = all_map_losses[start:end]
                    if slot_matching_enabled:
                        # Records for each candidate are contiguous in all_mapping_records[start:end].
                        candidate_ids = []
                        candidate_losses = []
                        candidate_qualities = []
                        idx = 0
                        rec_len = len(records)
                        while idx < rec_len:
                            cid = records[idx][1]
                            jdx = idx + 1
                            while jdx < rec_len and records[jdx][1] == cid:
                                jdx += 1
                            candidate_ids.append(cid)
                            candidate_qualities.append(records[idx][4])
                            span = jdx - idx
                            if span == 1:
                                candidate_losses.append(losses[idx])
                            else:
                                candidate_losses.append(
                                    math.log(span) - torch.logsumexp(-losses[idx:jdx], dim=0)
                                )
                            idx = jdx
                        cand_count = len(candidate_ids)
                        bucket = slot_buckets.get(cand_count)
                        if bucket is None:
                            bucket = ([], [], [], [], [])
                            slot_buckets[cand_count] = bucket
                        bucket[0].append(k)
                        bucket[1].append(torch.stack(candidate_losses, dim=0))
                        bucket[2].append(candidate_qualities)
                        if candidate_conditioned_relation_enabled:
                            bucket[3].append(candidate_ids)
                        bucket[4].append(peak_purity_w)
                    else:
                        log_choice = prediction["choice"][b, k].float()
                        map_priors = [
                            math.log(quality) - math.log(max(selected_count, 1))
                            for _, _, _, _, quality, selected_count in records
                        ]
                        map_qualities = [record[4] for record in records]
                        log_prior = x.new_tensor(map_priors).log_softmax(0)
                        joint = log_prior[:, None] + log_choice[None, :] - losses
                        graph_terms.append((-torch.logsumexp(joint.reshape(-1), 0)) * peak_purity_w)
                        posterior = joint.detach().reshape(-1).softmax(0).reshape_as(joint)
                        slot_mass = posterior.sum(0)
                        confidence_target = (
                            (posterior * x.new_tensor(map_qualities)[:, None]).sum(0)
                            / slot_mass.clamp_min(1e-8)
                        ).clamp(0, 1)
                        slot_conf = raw_conf_tensor[b, k].float().clamp(1e-6, 1 - 1e-6)
                        confidence_terms.append(
                            F.binary_cross_entropy(
                                slot_conf,
                                confidence_target,
                            ) * peak_purity_w
                        )
                    relation_choices = []
                    for candidate_index, mappings in enumerate(candidate_groups):
                        meta = metadata[k][candidate_index] if k < len(metadata) and candidate_index < len(metadata[k]) else {}
                        if exclude_precursor and meta.get("candidate_role") == "precursor":
                            continue
                        ion_formula = parse_fragment_formula(meta.get("ion_formula"))
                        selected = [
                            mapping_index
                            for mapping_index in _loss_mapping_indices(
                                len(mappings), loss_mapping_limit
                            )
                            if (0 < len(mappings[mapping_index]) <= module.local_nodes
                                and min(mappings[mapping_index]) >= 0
                                and max(mappings[mapping_index]) < n)
                        ]
                        if not selected:
                            continue
                        quality = _candidate_quality(meta, mappings, candidate_quality_cfg) / len(selected)
                        if vectorize_relation_targets and not candidate_conditioned_relation_enabled:
                            relation_choices.extend(
                                (candidate_index, mappings[mapping_index], ion_formula, quality)
                                for mapping_index in selected
                            )
                        else:
                            relation_choices.extend(
                                (candidate_index, set(mappings[mapping_index]), ion_formula, quality)
                                for mapping_index in selected
                            )
                    if relation_choices:
                        supervised.append((k, relation_choices))

                if slot_buckets:
                    choice_b = prediction["choice"][b]
                    raw_conf_b = raw_conf_tensor[b]
                    for cand_count, (b_ks, b_losses, b_quals, b_cids, b_pws) in slot_buckets.items():
                        batched_losses = torch.stack(b_losses, dim=0)  # [P, C, S]
                        batched_log_choice = choice_b[b_ks].float()  # [P, S]
                        b_graph_losses, b_slot_post = _injective_candidate_slot_marginal_batch(
                            batched_losses, batched_log_choice
                        )
                        pw_t = batched_losses.new_tensor(b_pws)
                        graph_terms.append(b_graph_losses * pw_t)
                        if candidate_conditioned_relation_enabled:
                            for p_idx, k_val in enumerate(b_ks):
                                candidate_slot_posteriors[k_val] = {
                                    int(cid): b_slot_post[p_idx, c_idx]
                                    for c_idx, cid in enumerate(b_cids[p_idx])
                                }
                        qual_t = batched_losses.new_tensor(b_quals)  # [P, C]
                        slot_mass = b_slot_post.sum(1)  # [P, S]
                        conf_target = (
                            (b_slot_post * qual_t.unsqueeze(-1)).sum(1)
                            / slot_mass.clamp_min(1e-8)
                        ).clamp(0, 1)
                        slot_conf = raw_conf_b[b_ks].float().clamp(1e-6, 1 - 1e-6)
                        confidence_terms.append(
                            F.binary_cross_entropy(
                                slot_conf, conf_target, reduction="none"
                            ).mean(-1) * pw_t
                        )

            if peak_presence_weight > 0:
                peak_mask = prediction["peak_mask"][b].bool()
                max_peaks_b = int(peak_mask.shape[0])
                has_evidence = torch.zeros(
                    max_peaks_b, dtype=torch.bool, device=prediction["confidence"].device
                )
                for k, candidate_groups in enumerate(peaks[:max_peaks_b]):
                    if any(
                        not (exclude_precursor and k < len(metadata)
                             and c < len(metadata[k])
                             and metadata[k][c].get("candidate_role") == "precursor")
                        for c, _ in enumerate(candidate_groups)
                    ):
                        has_evidence[k] = True
                full_pp = prediction.get("full_peak_presence")
                if full_pp is not None:
                    presence = full_pp[b].float().clamp(1e-6, 1 - 1e-6)
                else:
                    full_conf = prediction.get("full_confidence", prediction["confidence"])
                    hypothesis_confidence = full_conf[b].float().clamp(
                        1e-6, 1 - 1e-6
                    )
                    presence = 1 - torch.prod(1 - hypothesis_confidence, dim=-1)
                    presence = presence.clamp(1e-6, 1 - 1e-6)
                positive = peak_mask & has_evidence
                negative = peak_mask & ~has_evidence
                pp_ls = float(cfg.get("fragment_peak_presence_label_smoothing", 0.0)) if module.training else 0.0
                t_pos = 1.0 - pp_ls
                t_neg = pp_ls
                nl_pos_weight = float(cfg.get("fragment_peak_presence_nl_pos_weight", 0.0))
                if positive.any():
                    pos_bce_all = -(t_pos * presence.log() + (1.0 - t_pos) * torch.log1p(-presence))
                    if nl_pos_weight > peak_presence_positive_weight and "S" in batch and batch["S"] is not None:
                        s_b_pos = batch["S"][b, :max_peaks_b].to(presence.device)
                        mz_b_pos = s_b_pos[:, 0].float()
                        conds_bp = batch.get("conditions")
                        pfc_bp = conds_bp.get("formula_counts") if isinstance(conds_bp, dict) else None
                        if pfc_bp is not None:
                            pmass_bp = (pfc_bp[b].float().to(presence.device) * module.formula_element_masses.to(presence.device)).sum().clamp_min(10.0)
                        else:
                            pmass_bp = mz_b_pos.max().clamp_min(10.0)
                        loss_da_pos = (pmass_bp + 1.0078) - mz_b_pos
                        is_nl = ((loss_da_pos.unsqueeze(-1) - module.nl_cal_masses.to(presence.device).view(1, -1)).abs().amin(dim=-1) < 0.18)
                        nl_boost = float(nl_pos_weight / max(peak_presence_positive_weight, 1e-4))
                        w_pos = torch.where(is_nl, torch.full_like(pos_bce_all, nl_boost), torch.ones_like(pos_bce_all)) * positive.float()
                        # Divide by positive count (NOT w_pos.sum()) so NL peaks genuinely get nl_pos_weight vs negative_loss!
                        positive_loss = (pos_bce_all * w_pos).sum() / positive.float().sum().clamp_min(1.0)
                    else:
                        positive_loss = pos_bce_all[positive].mean()
                else:
                    positive_loss = zero
                pu_enabled = bool(cfg.get("fragment_peak_presence_pu_enabled", False))
                neg_w = None
                if pu_enabled and negative.any() and "S" in batch and batch["S"] is not None:
                    pu_low = float(cfg.get("fragment_peak_presence_pu_low", 0.05))
                    pu_high = float(cfg.get("fragment_peak_presence_pu_high", 0.12))
                    s_b = batch["S"][b, :max_peaks_b].to(presence.device)
                    mz_b = s_b[:, 0].float()
                    inten_raw_b = s_b[:, 1].float().clamp_min(0.0)
                    inten_max_b = (inten_raw_b * peak_mask.float()).max().clamp_min(1e-6)
                    rel_inten_b = (inten_raw_b / inten_max_b).clamp(0.0, 1.0)
                    conds_b = batch.get("conditions")
                    pfc_batch = conds_b.get("formula_counts") if isinstance(conds_b, dict) else None
                    if pfc_batch is not None:
                        parent_mass_b = (
                            pfc_batch[b].float().to(presence.device)
                            * module.formula_element_masses.to(presence.device)
                        ).sum().clamp_min(10.0)
                    else:
                        parent_mass_b = mz_b.max().clamp_min(10.0)
                    w_inten = ((pu_high - rel_inten_b) / max(pu_high - pu_low, 1e-6)).clamp(0.0, 1.0)
                    # Precursor/isotope/adduct peaks (>= parent_mass - 2.5) stay strict negatives.
                    w_pu = torch.where(mz_b >= (parent_mass_b - 2.5), torch.ones_like(w_inten), w_inten)
                    neg_w = w_pu * negative.float()
                    has_neg = bool((neg_w.sum() > 1e-6).item())
                else:
                    has_neg = bool(negative.any().item())
                if has_neg:
                    neg_bce_all = -((1.0 - t_neg) * torch.log1p(-presence) + t_neg * presence.log())
                    if neg_w is not None:
                        negative_loss = (neg_bce_all * neg_w).sum() / neg_w.sum().clamp_min(1e-6)
                    else:
                        negative_loss = neg_bce_all[negative].mean()
                else:
                    negative_loss = zero
                if positive.any() and has_neg:
                    per_sample = (
                        peak_presence_positive_weight * positive_loss
                        + (1 - peak_presence_positive_weight) * negative_loss
                    )
                elif positive.any() or has_neg:
                    per_sample = positive_loss + negative_loss
                else:
                    per_sample = zero
                peak_presence_terms.append(per_sample)
                if confidence_negative_weight > 0 and has_neg:
                    full_conf_neg = prediction.get("full_confidence", prediction["confidence"])[b].float().clamp(1e-6, 1 - 1e-6)
                    conf_neg_bce = -((1.0 - t_neg) * torch.log1p(-full_conf_neg) + t_neg * full_conf_neg.log())
                    if neg_w is not None:
                        confidence_neg_terms.append(
                            (conf_neg_bce.mean(dim=-1) * neg_w).sum() / neg_w.sum().clamp_min(1e-6)
                        )
                    else:
                        confidence_neg_terms.append(conf_neg_bce[negative].mean())

            projection_coverage_by_sample.append(
                _mapping_pair_coverage(
                    coverage_mappings, parent_edges_padded.shape[0], x.device
                )
            )

            relation_limit = max(1, int(cfg.get("relation_pair_limit", 64)))
            train_relations = True
            same_precursor_state = (
                bool(spectrum_condition.get("precursor_type"))
                and bool(spectrum_condition.get("ion_mode"))
            )
            neutral_loss_pair_cache = {}
            relation_observation_rows = []
            relation_observation_weight_rows = []
            relation_peak_pairs = []
            relation_known_rows = []
            supervised_peak_pairs = [
                (left, right)
                for left_index, left in enumerate(supervised if train_relations else [])
                for right in (supervised if train_relations else [])[left_index + 1:]
            ]
            if candidate_conditioned_relation_enabled:
                peak_pair_limit = max(1, int(cfg.get(
                    "fragment_candidate_relation_peak_pair_limit", 64
                )))
                if len(supervised_peak_pairs) > peak_pair_limit:
                    if module.training:
                        selected_pair_ids = np.random.permutation(
                            len(supervised_peak_pairs)
                        )[:peak_pair_limit].tolist()
                    else:
                        selected_pair_ids = [
                            round(index * (len(supervised_peak_pairs) - 1)
                                  / max(peak_pair_limit - 1, 1))
                            for index in range(peak_pair_limit)
                        ]
                    supervised_peak_pairs = [
                        supervised_peak_pairs[index] for index in selected_pair_ids
                    ]
                mapping_pairs_per_candidate = max(1, int(cfg.get(
                    "fragment_candidate_relation_mappings_per_pair", 1
                )))
                if supervised_peak_pairs:
                    left_slot_batch = torch.stack([
                        prediction["slot_embedding"][b, left[0]]
                        for left, _ in supervised_peak_pairs
                    ])
                    right_slot_batch = torch.stack([
                        prediction["slot_embedding"][b, right[0]]
                        for _, right in supervised_peak_pairs
                    ])
                    all_slot_pair_logits = _slot_pair_relation_logits(
                        module, left_slot_batch, right_slot_batch
                    )
                else:
                    all_slot_pair_logits = prediction["slot_embedding"].new_zeros(
                        0, module.slots, module.slots, len(module.relation_names)
                    )
                for peak_pair_index, ((k, left_choices), (l, right_choices)) in enumerate(
                    supervised_peak_pairs
                ):
                    relation_pair_loss, candidate_pair_count, observation_count = _candidate_conditioned_relation_pair_loss(
                        module,
                        prediction["slot_embedding"][b, k],
                        prediction["slot_embedding"][b, l],
                        left_choices,
                        right_choices,
                        candidate_slot_posteriors.get(k, {}),
                        candidate_slot_posteriors.get(l, {}),
                        same_precursor_state=same_precursor_state,
                        mapping_pair_limit=mapping_pairs_per_candidate,
                        precomputed_slot_logits=all_slot_pair_logits[peak_pair_index],
                    )
                    if relation_pair_loss is not None:
                        relation_terms.append(relation_pair_loss)
                        candidate_relation_pair_count += candidate_pair_count
                        candidate_relation_observation_count += observation_count
                        relation_consistency_weight_terms.append(
                            relation_pair_loss.detach().new_ones(())
                        )
            elif vectorize_relation_targets and train_relations and len(supervised) >= 2:
                # Vectorized NumPy relation target computation: one BLAS GEMM for
                # all pairwise atom-set intersections + tiny unique-formula lookup
                # + reduceat aggregation (exact match to the Python set loop).
                sup_peaks = [k for k, _ in supervised]
                sup_counts = [len(choices) for _, choices in supervised]
                total_choices = sum(sup_counts)
                choice_indicator = np.zeros((total_choices, n), dtype=np.float32)
                choice_weights = np.empty(total_choices, dtype=np.float32)
                choice_fids = np.full(total_choices, -1, dtype=np.int32)
                formula_to_id: dict[tuple[int, ...], int] = {}
                unique_formulas: list[tuple[int, ...]] = []
                offsets = []
                cursor = 0
                for _, choices in supervised:
                    offsets.append(cursor)
                    for _, atom_list, ion_formula, weight in choices:
                        if atom_list:
                            choice_indicator[cursor, atom_list] = 1.0
                        choice_weights[cursor] = weight
                        if same_precursor_state and ion_formula is not None:
                            fid = formula_to_id.get(ion_formula)
                            if fid is None:
                                fid = len(unique_formulas)
                                formula_to_id[ion_formula] = fid
                                unique_formulas.append(ion_formula)
                            choice_fids[cursor] = fid
                        cursor += 1
                choice_sizes = choice_indicator.sum(axis=1)
                inter_mat = choice_indicator @ choice_indicator.T  # [C, C]

                num_unique = len(unique_formulas)
                if num_unique > 0:
                    nl_lr_mat = np.zeros((num_unique, num_unique), dtype=np.float32)
                    nl_rl_mat = np.zeros((num_unique, num_unique), dtype=np.float32)
                    for ui, uf in enumerate(unique_formulas):
                        for vi, vf in enumerate(unique_formulas):
                            diff = tuple(a_i - z_i for a_i, z_i in zip(uf, vf))
                            if diff in NEUTRAL_LOSS_SET:
                                nl_lr_mat[ui, vi] = 1.0
                            rev = tuple(-v for v in diff)
                            if rev in NEUTRAL_LOSS_SET:
                                nl_rl_mat[ui, vi] = 1.0
                else:
                    nl_lr_mat = np.zeros((1, 1), dtype=np.float32)
                    nl_rl_mat = np.zeros((1, 1), dtype=np.float32)

                left_idx_chunks = []
                right_idx_chunks = []
                pair_starts = []
                peak_pair_k = []
                peak_pair_l = []
                obs_cursor = 0
                num_sup = len(supervised)
                for left_pos in range(num_sup):
                    l_cnt = sup_counts[left_pos]
                    if l_cnt == 0:
                        continue
                    l_off = offsets[left_pos]
                    k_val = sup_peaks[left_pos]
                    for right_pos in range(left_pos + 1, num_sup):
                        r_cnt = sup_counts[right_pos]
                        if r_cnt == 0:
                            continue
                        l_rel, r_rel = _relation_pair_positions(l_cnt, r_cnt, relation_limit)
                        left_idx_chunks.append(l_off + l_rel)
                        right_idx_chunks.append(offsets[right_pos] + r_rel)
                        pair_starts.append(obs_cursor)
                        peak_pair_k.append(k_val)
                        peak_pair_l.append(sup_peaks[right_pos])
                        obs_cursor += len(l_rel)

                if pair_starts:
                    all_l = np.concatenate(left_idx_chunks)
                    all_r = np.concatenate(right_idx_chunks)
                    iv = inter_mat[all_l, all_r]
                    sz_l = choice_sizes[all_l]
                    sz_r = choice_sizes[all_r]
                    uv = np.maximum(sz_l + sz_r - iv, 1.0)
                    f_l = choice_fids[all_l]
                    f_r = choice_fids[all_r]
                    known_obs = (f_l >= 0) & (f_r >= 0)
                    safe_fl = np.maximum(f_l, 0)
                    safe_fr = np.maximum(f_r, 0)
                    nl_lr = np.where(known_obs, nl_lr_mat[safe_fl, safe_fr], 0.0)
                    nl_rl = np.where(known_obs, nl_rl_mat[safe_fl, safe_fr], 0.0)

                    obs_w = np.maximum(choice_weights[all_l] * choice_weights[all_r], 1e-12)
                    obs_5 = np.stack(
                        (
                            iv / uv,
                            (iv == sz_r).astype(np.float32),
                            (iv == sz_l).astype(np.float32),
                            nl_lr,
                            nl_rl,
                        ),
                        axis=1,
                    )
                    starts_arr = np.asarray(pair_starts, dtype=np.int64)
                    weight_sums = np.add.reduceat(obs_w, starts_arr)
                    weighted_sums = np.add.reduceat(obs_5 * obs_w[:, None], starts_arr, axis=0)
                    target_values = np.clip(
                        weighted_sums / np.maximum(weight_sums[:, None], 1e-12),
                        0.0,
                        1.0,
                    ).astype(np.float32)
                    known_counts = np.add.reduceat(known_obs.astype(np.int32), starts_arr)

                    rel_dev = prediction["relations"].device
                    target_tensor = torch.as_tensor(target_values, dtype=torch.float32, device=rel_dev)
                    k_tensor = torch.as_tensor(peak_pair_k, dtype=torch.long, device=rel_dev)
                    l_tensor = torch.as_tensor(peak_pair_l, dtype=torch.long, device=rel_dev)
                    known_tensor = torch.as_tensor(known_counts > 0, dtype=torch.bool, device=rel_dev)
                    relation_mask = torch.ones((len(pair_starts), 5), dtype=torch.bool, device=rel_dev)
                    relation_mask[:, 3:] = known_tensor[:, None]
                    predicted = prediction["relations"][b, k_tensor, l_tensor].float().clamp(1e-6, 1 - 1e-6)
                    relation_bce = F.binary_cross_entropy(predicted, target_tensor, reduction="none")
                    per_pair_loss = (
                        (relation_bce * relation_mask).sum(-1)
                        / relation_mask.sum(-1).clamp_min(1)
                    )
                    relation_terms.append(per_pair_loss)
            elif not vectorize_relation_targets:
                for left_pos, (k, left_choices) in enumerate(supervised if train_relations else []):
                    for l, right_choices in supervised[left_pos + 1:]:
                        observations = []
                        observation_weights = []
                        total = len(left_choices) * len(right_choices)
                        if total == 0:
                            continue
                        count = min(total, relation_limit)
                        positions = (
                            range(total) if total <= relation_limit else
                            [round(i * (total - 1) / max(count - 1, 1)) for i in range(count)]
                        )
                        for position in positions:
                            _, a, left_formula, left_weight = left_choices[
                                position // len(right_choices)
                            ]
                            _, z, right_formula, right_weight = right_choices[
                                position % len(right_choices)
                            ]
                            loss_left = loss_right = 0.0
                            if left_formula is not None and right_formula is not None and same_precursor_state:
                                formula_pair = (left_formula, right_formula)
                                cached_losses = neutral_loss_pair_cache.get(formula_pair)
                                if cached_losses is None:
                                    difference = tuple(
                                        a_i - z_i for a_i, z_i in zip(left_formula, right_formula)
                                    )
                                    reverse_difference = tuple(-value for value in difference)
                                    cached_losses = (
                                        difference in NEUTRAL_LOSS_SET,
                                        reverse_difference in NEUTRAL_LOSS_SET,
                                    )
                                    neutral_loss_pair_cache[formula_pair] = cached_losses
                                loss_left, loss_right = map(float, cached_losses)
                            loss_relation_known = (
                                left_formula is not None and right_formula is not None and same_precursor_state
                            )
                            observations.append([
                                len(a & z) / max(len(a | z), 1),
                                float(z.issubset(a)), float(a.issubset(z)),
                                loss_left, loss_right,
                                float(loss_relation_known),
                            ])
                            observation_weights.append(left_weight * right_weight)
                        relation_known = any(
                            observation[5] > 0 for observation in observations
                        )
                        if vectorize_relation_targets:
                            relation_observation_rows.append(observations)
                            relation_observation_weight_rows.append(observation_weights)
                            relation_peak_pairs.append((k, l))
                            relation_known_rows.append(relation_known)
                            continue
                        observation_tensor = x.new_tensor(observations)
                        relation_weights = x.new_tensor(observation_weights).clamp_min(1e-12)
                        relation_weights = relation_weights / relation_weights.sum()
                        target = (
                            observation_tensor * relation_weights[:, None]
                        ).sum(0).clamp(0.0, 1.0)
                        relation_mask = torch.tensor(
                            [True, True, True, relation_known, relation_known],
                            device=x.device,
                        )
                        predicted = prediction["relations"][b, k, l].float().clamp(1e-6, 1 - 1e-6)
                        if relation_consistency_enabled:
                            # Candidate/mapping disagreement makes this relation target
                            # uncertain. Normalize variance to [0, 1] for labels in
                            # [0, 1], so unanimous targets keep full weight and maximal
                            # disagreement (variance 0.25) contributes no gradient.
                            relation_bce = F.binary_cross_entropy(
                                predicted[relation_mask], target[:5][relation_mask],
                                reduction="none",
                            )
                            target_variance = (
                                relation_weights[:, None]
                                * (observation_tensor[:, :5] - target[:5]).square()
                            ).sum(0)
                            consistency_weight = (1.0 - 4.0 * target_variance).clamp(0, 1)
                            active_consistency = consistency_weight[relation_mask]
                            relation_terms.append((relation_bce * active_consistency).mean())
                            relation_consistency_weight_terms.append(
                                active_consistency.detach().mean()
                            )
                        else:
                            relation_terms.append(F.binary_cross_entropy(
                                predicted[relation_mask], target[:5][relation_mask]
                            ))

            if (vectorize_relation_targets and relation_observation_rows
                    and not candidate_conditioned_relation_enabled):
                row_count = len(relation_observation_rows)
                observation_counts = np.asarray(
                    [len(row) for row in relation_observation_rows], dtype=np.int64
                )
                max_observations = int(observation_counts.max())
                observation_values = np.zeros(
                    (row_count, max_observations, 6), dtype=np.float32
                )
                observation_weights = np.zeros(
                    (row_count, max_observations), dtype=np.float32
                )
                for row_index, (values, weights) in enumerate(zip(
                    relation_observation_rows, relation_observation_weight_rows
                )):
                    count = len(values)
                    observation_values[row_index, :count] = np.asarray(
                        values, dtype=np.float32
                    )
                    observation_weights[row_index, :count] = np.asarray(
                        weights, dtype=np.float32
                    )
                valid_observations = (
                    np.arange(max_observations)[None, :] < observation_counts[:, None]
                )
                observation_weights = np.where(
                    valid_observations,
                    np.maximum(observation_weights, 1e-12),
                    0.0,
                )
                weight_sums = observation_weights.sum(axis=1, keepdims=True)
                normalized_weights = observation_weights / np.maximum(
                    weight_sums, 1e-12
                )
                target_values = np.sum(
                    observation_values * normalized_weights[:, :, None],
                    axis=1,
                    dtype=np.float32,
                )
                target_values = np.clip(target_values, 0.0, 1.0)
                target_tensor = torch.as_tensor(
                    target_values[:, :5],
                    dtype=torch.float32,
                    device=prediction["relations"].device,
                )
                peak_pair_tensor = torch.as_tensor(
                    relation_peak_pairs,
                    dtype=torch.long,
                    device=prediction["relations"].device,
                )
                known_tensor = torch.as_tensor(
                    relation_known_rows,
                    dtype=torch.bool,
                    device=prediction["relations"].device,
                )
                relation_mask = torch.ones(
                    (row_count, 5), dtype=torch.bool,
                    device=prediction["relations"].device,
                )
                relation_mask[:, 3:] = known_tensor[:, None]
                predicted = prediction["relations"][
                    b, peak_pair_tensor[:, 0], peak_pair_tensor[:, 1]
                ].float().clamp(1e-6, 1 - 1e-6)
                relation_bce = F.binary_cross_entropy(
                    predicted, target_tensor, reduction="none"
                )
                per_pair_loss = (
                    (relation_bce * relation_mask).sum(-1)
                    / relation_mask.sum(-1).clamp_min(1)
                )
                relation_terms.append(per_pair_loss)

    else:
        # Projection supervision only needs the union of atom pairs covered by
        # valid, non-precursor annotated mappings. Do not build local loss targets,
        # transfer mapping scores to CPU, or run relation-pair loops in stage 3.
        for b, peaks in enumerate(candidate_mappings_batch):
            n = int(batch["num_atoms"][b]) if "num_atoms" in batch else int(batch["node_mask"][b].sum())
            metadata = metadata_batch[b] if metadata_batch else []
            coverage_mappings = []
            for k, candidate_groups in enumerate(peaks):
                for c, mappings in enumerate(candidate_groups):
                    meta = metadata[k][c] if k < len(metadata) and c < len(metadata[k]) else {}
                    if exclude_precursor and meta.get("candidate_role") == "precursor":
                        continue
                    for mapping_index in _loss_mapping_indices(len(mappings), loss_mapping_limit):
                        mapping = mappings[mapping_index]
                        if (0 < len(mapping) <= module.local_nodes
                                and min(mapping) >= 0 and max(mapping) < n):
                            coverage_mappings.append([int(atom) for atom in mapping])
            projection_coverage_by_sample.append(
                _mapping_pair_coverage(coverage_mappings, batch["A"].shape[1], prediction["membership"].device)
            )

    projection_presence_weight = float(cfg.get("projected_edge_presence_loss_weight", 0.0))
    projection_type_weight = float(cfg.get("projected_edge_type_loss_weight", 0.0))
    projection_ranking_weight = float(
        cfg.get("projected_edge_ranking_loss_weight", 0.0)
    )
    projection_presence_scope = str(
        cfg.get("projected_edge_presence_loss_scope", "all_pairs")
    )
    if (projection_presence_weight < 0 or projection_type_weight < 0
            or projection_ranking_weight < 0):
        raise ValueError("母体边投影损失权重必须为非负数")
    if projection_presence_scope not in (
        "all_pairs", "projected_pairs", "annotation_pairs"
    ):
        raise ValueError(
            "projected_edge_presence_loss_scope 必须为 "
            "all_pairs、projected_pairs 或 annotation_pairs"
        )
    if (compute_projection
            and (projection_presence_weight > 0 or projection_type_weight > 0
                 or projection_ranking_weight > 0)
            and "edge_support" in prediction and "edge_evidence" in prediction):
        parent_edges = batch["A"].float()
        node_mask = batch["node_mask"].bool()
        batch_size, n, _, _ = parent_edges.shape
        upper = torch.triu(
            torch.ones(n, n, dtype=torch.bool, device=parent_edges.device), diagonal=1
        )
        valid_pairs = (node_mask[:, :, None] & node_mask[:, None, :] & upper)
        target_classes = parent_edges.argmax(-1)
        target_presence = target_classes != 0
        projected_support = prediction["edge_support"].float().squeeze(-1).clamp_min(0)
        projected_pairs = valid_pairs & (projected_support.detach() > 1e-6)
        projection_presence_projected_pair_count = projected_pairs.sum().detach().float()
        annotation_pairs = (
            _stack_pair_coverage(projection_coverage_by_sample).to(valid_pairs.device)
            & valid_pairs
        )
        projection_annotation_pair_count = annotation_pairs.sum().detach().float()
        # edge_support sums independent peak/slot/mapping contributions; the
        # Poisson-union transform gives a smooth, bounded presence probability.
        projected_presence = (-torch.expm1(-(projected_support + 1e-6))).clamp(max=1 - 1e-6)
        predicted_presence = projected_presence >= 0.5
        projection_true_positive = (
            (predicted_presence & target_presence & valid_pairs).sum().detach().float()
        )
        projection_predicted_positive = (
            (predicted_presence & valid_pairs).sum().detach().float()
        )
        projection_target_positive = (
            (target_presence & valid_pairs).sum().detach().float()
        )
        projection_presence_brier = (
            ((projected_presence - target_presence.float()).square() * valid_pairs).sum()
            .detach().float()
        )
        projection_presence_pair_count = valid_pairs.sum().detach().float()
        supervised_pairs = valid_pairs
        if projection_presence_scope == "projected_pairs":
            # Fragment annotations cover only part of the parent graph.
            # Use the model's predicted support as an exploratory mask.
            # This can be self-reinforcing, so it is not the default.
            supervised_pairs = projected_pairs
        elif projection_presence_scope == "annotation_pairs":
            # Within a mapped candidate fragment every atom pair has a
            # known parent bond label. Cross-fragment and unmapped pairs
            # remain unobserved rather than being treated as negatives.
            supervised_pairs = annotation_pairs
        if projection_presence_weight > 0:
            positive = supervised_pairs & target_presence
            negative = supervised_pairs & ~target_presence
            positive_count = positive.sum((-1, -2))
            negative_count = negative.sum((-1, -2))
            positive_loss = (
                (-projected_presence.log() * positive).sum((-1, -2))
                / positive_count.clamp_min(1)
            )
            negative_loss = (
                (-torch.log1p(-projected_presence) * negative).sum((-1, -2))
                / negative_count.clamp_min(1)
            )
            all_loss = (
                (-projected_presence.log() * positive
                 - torch.log1p(-projected_presence) * negative).sum((-1, -2))
                / supervised_pairs.sum((-1, -2)).clamp_min(1)
            )
            proj_pos_weight = float(
                cfg.get("projected_edge_presence_positive_weight", positive_bond_weight)
            )
            if proj_pos_weight <= 0.0:
                per_sample_loss = all_loss
            else:
                balanced_loss = (
                    proj_pos_weight * positive_loss
                    + (1 - proj_pos_weight) * negative_loss
                )
                has_both = (positive_count > 0) & (negative_count > 0)
                per_sample_loss = torch.where(has_both, balanced_loss, all_loss)
            active_samples = supervised_pairs.any((-1, -2))
            projection_presence_terms.append(
                (per_sample_loss * active_samples).sum()
                / active_samples.sum().clamp_min(1)
            )
        if projection_type_weight > 0:
            projected_types = prediction["edge_evidence"].float()[..., 1:]
            projected_types = projected_types / projected_types.sum(-1, keepdim=True).clamp_min(1e-8)
            projected_types = projected_types.clamp_min(1e-8)
            projected_types = projected_types / projected_types.sum(-1, keepdim=True).clamp_min(1e-8)
            type_targets = (target_classes - 1).clamp_min(0)
            type_nll = -projected_types.log().gather(
                -1, type_targets.unsqueeze(-1)
            ).squeeze(-1)
            type_prediction = projected_types.argmax(-1) + 1
            supported_bonds = (
                valid_pairs & target_presence & (projected_support > 1e-6)
            )
            supported_counts = supported_bonds.sum((-1, -2))
            per_sample_type_loss = (
                (type_nll * supported_bonds).sum((-1, -2)) / supported_counts.clamp_min(1)
            )
            supported_samples = supported_counts > 0
            projection_type_terms.append(
                (per_sample_type_loss * supported_samples).sum()
                / supported_samples.sum().clamp_min(1)
            )
            projection_type_correct = (
                (type_prediction == target_classes).logical_and(supported_bonds)
                .sum().detach().float()
            )
            projection_type_count = supported_counts.sum().detach().float()
        if projection_ranking_weight > 0:
            support_scores = torch.log1p(projected_support)
            for sample_index in range(batch_size):
                sample_pairs = supervised_pairs[sample_index]
                positive_scores = support_scores[sample_index][
                    sample_pairs & target_presence[sample_index]
                ]
                negative_scores = support_scores[sample_index][
                    sample_pairs & ~target_presence[sample_index]
                ]
                if positive_scores.numel() and negative_scores.numel():
                    all_scores = torch.cat((positive_scores, negative_scores))
                    projection_ranking_terms.append(
                        torch.logsumexp(all_scores, 0)
                        - torch.logsumexp(positive_scores, 0)
                    )

    graph_loss = (
        torch.cat([term.reshape(-1) for term in graph_terms]).mean()
        if graph_terms else zero
    )
    mapping_loss = (
        torch.cat([term.reshape(-1) for term in mapping_terms]).mean()
        if mapping_terms else zero
    )
    confidence_loss = (
        torch.cat([term.reshape(-1) for term in confidence_terms]).mean()
        if confidence_terms else zero
    )
    peak_presence_loss = (
        torch.stack(peak_presence_terms).mean() if peak_presence_terms else zero
    )
    relation_loss = (
        torch.cat([term.reshape(-1) for term in relation_terms]).mean()
        if relation_terms else zero
    )
    relation_consistency_weight = (
        torch.stack(relation_consistency_weight_terms).mean()
        if relation_consistency_weight_terms else zero.detach()
    )
    projection_presence_loss = (
        torch.stack(projection_presence_terms).mean() if projection_presence_terms else zero
    )
    projection_type_loss = (
        torch.stack(projection_type_terms).mean() if projection_type_terms else zero
    )
    projection_ranking_loss = (
        torch.stack(projection_ranking_terms).mean()
        if projection_ranking_terms else zero
    )
    component_losses = {
        name: (torch.cat(values).mean() if values else zero.detach())
        for name, values in component_terms.items()
    }
    projection_presence_precision = projection_true_positive / projection_predicted_positive.clamp_min(1)
    projection_presence_recall = projection_true_positive / projection_target_positive.clamp_min(1)
    projection_type_accuracy = projection_type_correct / projection_type_count.clamp_min(1)
    projection_presence_brier = (
        projection_presence_brier / projection_presence_pair_count.clamp_min(1)
    )
    projection_pair_coverage = (
        projection_presence_projected_pair_count
        / projection_presence_pair_count.clamp_min(1)
    )
    projection_annotation_coverage = (
        projection_annotation_pair_count
        / projection_presence_pair_count.clamp_min(1)
    )
    tree_mono_weight = float(cfg.get("fragment_tree_monotonicity_loss_weight", 0.0))
    tree_mono_loss = zero
    if (
        compute_local
        and tree_mono_weight > 0.0
        and "fragment_formula_counts" in prediction
        and "choice" in prediction
        and "sparse_relations" in prediction
        and prediction["fragment_formula_counts"].shape[1] == prediction["sparse_relations"].shape[1]
    ):
        f_peak = (
            prediction["choice"].float().exp().unsqueeze(-1)
            * prediction["fragment_formula_counts"].float()
        ).sum(dim=2)  # (B, K, 23)
        has_f = (f_peak.detach().sum(dim=-1) > 0.5).float()  # (B, K)
        r_cont = prediction["sparse_relations"][..., 1].detach().float()  # (B, K, K): m contains n
        r_mask = (r_cont > 0.30).float() * r_cont * has_f[:, :, None] * has_f[:, None, :]
        if r_mask.sum() > 0:
            # Penalize child peak n having more atoms of any element than parent peak m
            violation = F.relu(f_peak[:, None, :, :] - f_peak[:, :, None, :])  # (B, K_m, K_n, 23)
            tree_mono_loss = (
                (violation.mean(dim=-1) * r_mask).sum() / r_mask.sum().clamp_min(1.0)
            )

    decorr_weight = float(cfg.get("fragment_evidence_decorr_weight", 0.0))
    decorr_loss = zero
    if compute_local and decorr_weight > 0.0 and "evidence" in prediction:
        ev = prediction["evidence"].float()
        if ev.ndim == 3 and ev.shape[1] > 1:
            ev_sq = (ev * ev).sum(dim=-1)
            ev_valid = (ev_sq > 1e-8) & prediction["peak_mask"].bool()
            ev_norm = torch.sqrt(ev_sq.clamp_min(1e-8))
            ev_unit = ev / ev_norm.unsqueeze(-1)
            cos_mat = torch.bmm(ev_unit, ev_unit.transpose(1, 2))
            off_k = ~torch.eye(ev.shape[1], device=ev.device, dtype=torch.bool).unsqueeze(0)
            pair_valid = ev_valid[:, :, None] & ev_valid[:, None, :] & off_k
            if pair_valid.any():
                decorr_loss = (
                    F.relu(cos_mat - 0.25).square() * pair_valid.float()
                ).sum() / pair_valid.float().sum().clamp_min(1.0)

    blueprint_loss_w = float(cfg.get("fragment_global_blueprint_loss_weight", 0.0))
    blueprint_loss = zero
    if (
        compute_local
        and blueprint_loss_w > 0.0
        and "global_blueprint_pred" in prediction
        and "X" in batch
        and "A" in batch
    ):
        bp_pred = prediction["global_blueprint_pred"].float()
        bp_tgt = _compute_molecular_blueprint_targets(
            batch["X"], batch["A"], batch["node_mask"], getattr(module, "atom_types", None)
        ).to(device=bp_pred.device, dtype=torch.float32)
        blueprint_loss = F.smooth_l1_loss(bp_pred, bp_tgt, beta=0.2)

    confidence_neg_loss = (
        torch.stack(confidence_neg_terms).mean() if confidence_neg_terms else zero
    )
    local_total = (
        graph_loss
        + float(cfg.get("confidence_loss_weight", 0.2)) * confidence_loss
        + confidence_negative_weight * confidence_neg_loss
        + peak_presence_weight * peak_presence_loss
        + float(cfg.get("fragment_relation_loss_weight", 0.2)) * relation_loss
        + tree_mono_weight * tree_mono_loss
        + decorr_weight * decorr_loss
        + blueprint_loss_w * blueprint_loss
    )
    projection_total = (
        projection_presence_weight * projection_presence_loss
        + projection_type_weight * projection_type_loss
        + projection_ranking_weight * projection_ranking_loss
    )
    total = local_total + projection_total
    return {
        "total": total,
        "local_total": local_total,
        "projection_total": projection_total,
        "graph": graph_loss.detach(),
        "confidence": confidence_loss.detach(),
        "relation": relation_loss.detach(),
        "component_membership": component_losses["membership"],
        "component_descriptor": component_losses["descriptor"],
        "component_local_bond": component_losses["local_bond"],
        "component_local_bond_presence": component_losses["local_bond_presence"],
        "component_local_bond_type": component_losses["local_bond_type"],
        "component_local_atom_type": component_losses["local_atom_type"],
        "component_local_active": component_losses["local_active"],
        "component_formula": component_losses["formula"],
        "component_mass": component_losses["mass"],
        "component_boundary": component_losses["boundary"],
        "component_blueprint": blueprint_loss.detach(),
        "supervised_spectra": torch.tensor(
            float(supervised_spectrum_count), dtype=torch.float32,
            device=zero.device,
        ),
        "supervised_peaks": torch.tensor(
            float(supervised_peak_count), dtype=torch.float32,
            device=zero.device,
        ),
        "supervised_mappings": torch.tensor(
            float(supervised_mapping_count), dtype=torch.float32,
            device=zero.device,
        ),
        "candidate_relation_pairs": torch.tensor(
            float(candidate_relation_pair_count), dtype=torch.float32,
            device=zero.device,
        ),
        "candidate_relation_observations": torch.tensor(
            float(candidate_relation_observation_count), dtype=torch.float32,
            device=zero.device,
        ),
        "mapping": mapping_loss,
        "relation_consistency_weight": relation_consistency_weight,
        "peak_presence": peak_presence_loss,
        "projection_presence": projection_presence_loss,
        "projection_type": projection_type_loss,
        "projection_ranking": projection_ranking_loss,
        "projection_presence_precision": projection_presence_precision,
        "projection_presence_recall": projection_presence_recall,
        "projection_presence_brier": projection_presence_brier,
        "projection_pair_coverage": projection_pair_coverage,
        "projection_annotation_coverage": projection_annotation_coverage,
        "projection_type_accuracy": projection_type_accuracy,
    }
