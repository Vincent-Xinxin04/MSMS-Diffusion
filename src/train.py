"""Base diffusion and frozen-backbone fragment-cascade training.

The global-only stage trains the base edge head. Cascade stages initialize from
its checkpoint and freeze the backbone, then train edge correction; the
spectrum encoder remains frozen by default but may be fine-tuned from config.
The supervised arm also trains fragment structure with sparse annotations.
Unannotated samples still contribute to the correction loss.
支持 torchrun 可见设备分片、BF16、日志、检查点保存与恢复。
"""
from __future__ import annotations

import argparse
import copy
import cProfile
import datetime
import glob
import json
import math
import os
import pstats
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.datasets.fegdif_dataset import (
    FEGDiffAnnotationDataset,
    annotation_shard_record_count,
    collate_fegdif_batch,
    prepare_annotation_rank_shards,
)
from src.diffusion.diffusion_utils import (
    apply_noise,
    reverse_posterior_given_clean,
    sample_edges_from_distribution,
)
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import ABLATION_MODES, CASCADE_MODES, FEGDiffModel
from src.models.layers import set_lora_only_trainable
from src.utils import (
    capture_rng_state,
    training_run_name,
    experiment_signature,
    get_device,
    load_config,
    load_checkpoint,
    restore_rng_state,
    set_seed,
)

EPS = 1e-8


def _load_initial_model_state(model, state, ignore_prefixes: tuple[str, ...] = ()) -> None:
    """Require complete weights, except explicitly enabled zero-init modules."""
    state = {
        name: value for name, value in state.items()
        if not any(name.startswith(prefix) for prefix in ignore_prefixes)
    }
    target = model.state_dict()
    if bool(model.cfg.get(
            "correction_trust_gate_peak_count_feature_enabled", False)):
        weight_name = "correction_trust_gate.0.weight"
        source_weight = state.get(weight_name)
        target_weight = target.get(weight_name)
        if (source_weight is not None and target_weight is not None
                and source_weight.ndim == target_weight.ndim == 2
                and source_weight.shape[0] == target_weight.shape[0]
                and source_weight.shape[1] + 1 == target_weight.shape[1]):
            expanded_weight = source_weight.new_zeros(target_weight.shape)
            expanded_weight[:, :source_weight.shape[1]] = source_weight
            state[weight_name] = expanded_weight
    if bool(model.cfg.get("corrector_chem_state_enabled", False)):
        weight_name = "edge_corrector_relational.edge_fuse.0.weight"
        source_weight = state.get(weight_name)
        target_weight = target.get(weight_name)
        if (source_weight is not None and target_weight is not None
                and source_weight.ndim == target_weight.ndim == 2
                and source_weight.shape[0] == target_weight.shape[0]
                and source_weight.shape[1] + 5 == target_weight.shape[1]):
            expanded_weight = source_weight.new_zeros(target_weight.shape)
            expanded_weight[:, :source_weight.shape[1]] = source_weight
            state[weight_name] = expanded_weight
    missing = set(target) - set(state)
    unexpected = set(state) - set(target)
    allowed = {
        name for name in target
        if any(name.startswith(prefix) for prefix in ignore_prefixes)
    }
    if model.ablation == "global_only" and bool(model.cfg.get("spectrum_peak_cross_attention", False)):
        allowed.update(name for name in target if (
            ".spectrum_cross_attention." in name or ".spectrum_peak_attention_gate" in name
        ))
    if bool(model.cfg.get("correction_trust_gate_enabled", False)):
        allowed.update(name for name in target if name.startswith("correction_trust_gate."))
    if bool(model.cfg.get("fragment_peak_time_gate_enabled", False)):
        allowed.update(
            name for name in target if name.startswith("fragment_peak_time_gate.")
        )
    if bool(model.cfg.get("edge_corrector_relational_enabled", False)):
        allowed.update(
            name for name in target if name.startswith("edge_corrector_relational.")
        )
    if bool(model.cfg.get("fragment_backbone_adapter_enabled", False)):
        allowed.update(
            name for name in target if name.startswith("fragment_backbone_adapter.")
        )
    if bool(model.cfg.get("global_topology_head_enabled", False)):
        allowed.update(
            name for name in target if name.startswith("global_topology_head.")
        )
    if bool(model.cfg.get("fragment_learnable_dustbin_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("fragment_relation_encoder.dustbin_head.")
        )
    if bool(model.cfg.get("fragment_parent_formula_conditioning_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("fragment_relation_encoder.parent_formula_proj.")
        )
    if bool(model.cfg.get("fragment_separate_peak_presence_head_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("fragment_relation_encoder.peak_presence_head.")
        )
    if bool(model.cfg.get("fragment_peak_relation_presence_residual_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("fragment_relation_encoder.peak_relation_presence_proj.")
        )
    if bool(model.cfg.get("structure_aware_projection_enabled", False)):
        allowed.update(
            name for name in target
            if name == "fragment_relation_encoder.structure_align_beta"
        )
    if int(model.cfg.get("fragment_peak_adapter_layers", 0)) > 0:
        allowed.update(
            name for name in target
            if name.startswith("fragment_relation_encoder.peak_adapter.")
            or name.startswith("fragment_relation_encoder.peak_adapter_norm.")
        )
    if bool(model.cfg.get("fragment_peak_presence_formula_conditioning_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("fragment_relation_encoder.peak_presence_formula_proj.")
        )
    if bool(model.cfg.get("fragment_physical_mass_relation_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("fragment_relation_encoder.relation_mass_proj.")
            or name.startswith("fragment_relation_encoder.peak_presence_phys_proj.")
            or name.startswith("fragment_relation_encoder.peak_presence_phys_mlp.")
            or name == "fragment_relation_encoder.neutral_loss_masses"
        )
    if bool(model.cfg.get("tree_consistent_projection_enabled", False)):
        allowed.update(
            name for name in target
            if name == "fragment_relation_encoder.tree_proj_gamma"
        )
    if int(model.cfg.get("fragment_cross_attn_top_layers", 0)) > 0:
        allowed.update(
            name for name in target
            if name.startswith("fragment_token_proj.")
            or ".fragment_cross_attention." in name
            or ".fragment_norm." in name
            or name.endswith(".fragment_attention_gate")
            or ".fragment_edge_sum." in name
            or ".fragment_edge_prod." in name
            or ".fragment_edge_prior_proj." in name
            or ".fragment_edge_out." in name
            or name.endswith(".fragment_edge_gate")
        )
    if bool(model.cfg.get("fragment_film_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("backbone.fragment_film_proj.")
            or name == "backbone.fragment_film_gate"
            or name.startswith("fragment_film_stat_proj.")
        )
    if bool(model.cfg.get("fragment_guided_denoiser_enabled", False)):
        allowed.update(
            name for name in target
            if name.startswith("fragment_guided_denoiser.")
            or name.startswith("fragment_poe_token_proj.")
            or name.startswith("fragment_poe_global_proj.")
            or name.startswith("fragment_relation_gnn.")
            or name.startswith("fragment_guided_sample_gate.")
        )
    if bool(model.cfg.get("spectrum_peak_presence_bias_enabled", False)):
        allowed.update(
            name for name in target
            if name.endswith(".spectrum_peak_presence_bias_scale")
        )
    if int(model.cfg.get("encoder_lora_rank", 0)) > 0:
        allowed.update(
            name for name in target
            if name.startswith("global_spectrum_encoder.")
            and (name.endswith(".lora_A") or name.endswith(".lora_B"))
        )
    if int(model.cfg.get("denoiser_lora_rank", 0)) > 0:
        allowed.update(
            name for name in target
            if name.startswith("backbone.")
            and (name.endswith(".lora_A") or name.endswith(".lora_B"))
        )
    if not bool(model.cfg.get("fragment_backbone_adapter_enabled", False)):
        unexpected = {
            name for name in unexpected
            if not name.startswith("fragment_backbone_adapter.")
        }
        state = {
            name: tensor for name, tensor in state.items()
            if not name.startswith("fragment_backbone_adapter.")
        }
    unexpected = {
        name for name in unexpected
        if ".fragment_bridge_proj." not in name
    }
    state = {
        name: tensor for name, tensor in state.items()
        if ".fragment_bridge_proj." not in name
    }
    if ignore_prefixes:
        allowed.update(
            name for name in target
            if any(name.startswith(prefix) for prefix in ignore_prefixes)
        )
    if unexpected or not missing.issubset(allowed):
        raise ValueError(
            "初始化权重差异超出已启用的可选模块: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    # Zero-pad newly added chem_state / trust_gate input columns when warm-starting Stage 3
    for pad_key in (
        "edge_corrector_relational.edge_fuse.0.weight",
        "correction_trust_gate.0.weight",
    ):
        if pad_key in state and pad_key in target:
            src_w = state[pad_key]
            dst_w = target[pad_key]
            if (
                src_w.ndim == 2
                and dst_w.ndim == 2
                and src_w.shape[0] == dst_w.shape[0]
                and src_w.shape[1] < dst_w.shape[1]
            ):
                padded = torch.zeros_like(dst_w, dtype=src_w.dtype)
                padded[:, :src_w.shape[1]] = src_w
                state = dict(state)
                state[pad_key] = padded
    fuse_key = "__already_handled__"
    if fuse_key in state and fuse_key in target:
        src_w = state[fuse_key]
        dst_w = target[fuse_key]
        if (
            src_w.ndim == 2
            and dst_w.ndim == 2
            and src_w.shape[0] == dst_w.shape[0]
            and src_w.shape[1] < dst_w.shape[1]
        ):
            padded = torch.zeros_like(dst_w, dtype=src_w.dtype)
            padded[:, : src_w.shape[1]] = src_w
            state = dict(state)
            state[fuse_key] = padded
    # Drop zero-initialized frozen LoRA tensors from an earlier stage when upgrading lora_rank (e.g. 8 -> 16)
    lora_drop = [
        k for k in list(state.keys())
        if (k.endswith(".lora_A") or k.endswith(".lora_B"))
        and k in target
        and state[k].shape != target[k].shape
    ]
    if lora_drop:
        state = {k: v for k, v in state.items() if k not in lora_drop}
    # Shape mismatches still raise. Every existing backbone/encoder tensor is
    # required in cascade mode; no partially initialized base can slip through.
    model.load_state_dict(state, strict=False)


def _atomic_save(payload: dict, path: str) -> None:
    temporary = f"{path}.{os.getpid()}.tmp"
    with open(temporary, "wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name != "nt":
        try:
            directory_fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass


def _prune_step_checkpoints(run_dir: str, keep: int = 3) -> None:
    checkpoints = sorted(glob.glob(os.path.join(run_dir, "checkpoint_step_*.pt")))
    for old in checkpoints[:-keep]:
        os.remove(old)


def pair_mask(node_mask: torch.Tensor) -> torch.Tensor:
    """无序有效原子对掩码 (bs, n, n)（上三角）。"""
    bs, n = node_mask.shape
    valid = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    triu = torch.triu(torch.ones(n, n, device=node_mask.device), diagonal=1).bool()
    return valid * triu.unsqueeze(0)


def random_atom_permutation(
    node_mask: torch.Tensor, num_atoms: list[int] | None = None
) -> tuple[torch.Tensor, list[list[int]]]:
    """Build atom gather indices without CUDA nonzero or host synchronization."""
    bs, n = node_mask.shape
    device = node_mask.device
    permutation_cpu_batch = torch.empty(bs, n, dtype=torch.long)
    new_to_old_by_sample = []
    if num_atoms is None:
        # Backward-compatible path; training batches provide host-side sizes.
        num_atoms = node_mask.sum(-1).cpu().tolist()
    for b in range(bs):
        count = int(num_atoms[b])
        permutation_cpu = torch.randperm(count)
        permutation_cpu_batch[b, :count] = permutation_cpu
        permutation_cpu_batch[b, count:] = torch.arange(count, n)
        new_to_old_by_sample.append(
            permutation_cpu.tolist() + list(range(count, n))
        )
    return permutation_cpu_batch.to(device=device), new_to_old_by_sample


def apply_permutation(
    batch: dict, permutation: torch.Tensor, new_to_old_by_sample: list[list[int]]
) -> dict:
    """Gather permuted graph tensors and remap sparse fragment atom indices."""
    batch_size, node_count = permutation.shape
    X = batch["X"].gather(
        1, permutation.unsqueeze(-1).expand(-1, -1, batch["X"].shape[-1])
    )
    row_indices = permutation.unsqueeze(-1).expand(-1, -1, node_count)
    column_indices = permutation.unsqueeze(1).expand(-1, node_count, -1)
    batch_indices = torch.arange(batch_size, device=permutation.device)[:, None, None]
    A = batch["A"][batch_indices, row_indices, column_indices]
    node_mask = batch["node_mask"].gather(1, permutation)

    batch = dict(batch)
    batch.update(X=X, A=A, node_mask=node_mask)
    if "candidate_mappings" in batch:
        # P[new, old] = 1, so invert its row-wise old-index lookup.
        remapped = []
        for b, sample_peaks in enumerate(batch["candidate_mappings"]):
            new_to_old = new_to_old_by_sample[b]
            old_to_new = [0] * len(new_to_old)
            for new_index, old_index in enumerate(new_to_old):
                old_to_new[old_index] = new_index
            remapped.append([
                [
                    [sorted(old_to_new[i] for i in mapping) for mapping in candidate]
                    for candidate in peak
                ]
                for peak in sample_peaks
            ])
        batch["candidate_mappings"] = remapped
    return batch


def correction_error_focus_loss(
    out: dict, clean_edges: torch.Tensor, node_pair_mask: torch.Tensor,
    edge_nll: torch.Tensor, *, signed_evidence: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Train the correction on supported base errors and hard no-bond pairs."""
    zero = edge_nll.sum() * 0.0
    fragment = out.get("fragment_graph", {})
    if "edge_support" not in fragment or "base_probs" not in out:
        return zero, zero.detach()
    target_class = clean_edges.argmax(-1)
    base_probs = out["base_probs"].detach().float()
    base_class = base_probs.argmax(-1)
    positive_support = fragment["edge_support"].detach().float().squeeze(-1).clamp_min(0)
    if signed_evidence:
        total_support = fragment.get(
            "edge_total_support", positive_support
        ).detach().float().squeeze(-1).clamp_min(0)
    else:
        total_support = positive_support
    eligible = node_pair_mask & (total_support > 1e-6)
    if signed_evidence:
        base_errors = eligible & (base_class != target_class)
    else:
        base_errors = eligible & (target_class != 0) & (base_class != target_class)
    no_bonds = eligible & (target_class == 0) & (base_class == 0)
    hardness = (1 - base_probs[..., 0]) + 0.25 * (total_support / (1 + total_support))
    terms = []
    selected_pairs = 0
    for row in range(clean_edges.shape[0]):
        positive = base_errors[row]
        count = int(positive.sum())
        if not count:
            continue
        negative_count = min(int(no_bonds[row].sum()), 2 * count)
        if not negative_count:
            terms.append(edge_nll[row][positive].mean())
            selected_pairs += count
            continue
        ranked = hardness[row].masked_fill(~no_bonds[row], float("-inf"))
        hard_negative = ranked.flatten().topk(negative_count).indices
        positive_nll = edge_nll[row][positive].mean()
        negative_nll = edge_nll[row].flatten()[hard_negative].mean()
        terms.append((positive_nll + negative_nll) * 0.5)
        selected_pairs += count + negative_count
    if not terms:
        return zero, zero.detach()
    return torch.stack(terms).mean(), edge_nll.new_tensor(float(selected_pairs))


def correction_no_harm_loss(
    out: dict, clean_edges: torch.Tensor, node_pair_mask: torch.Tensor,
    *, signed_evidence: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve Base predictions when supported fragment evidence is wrong."""
    zero = clean_edges.sum() * 0.0
    fragment = out.get("fragment_graph", {})
    required = ("edge_support", "edge_evidence")
    if (not all(key in fragment for key in required)
            or "base_probs" not in out or "guided_probs" not in out):
        return zero, zero.detach()

    base_probs = out["base_probs"].detach().float().clamp_min(1e-8)
    base_probs = base_probs / base_probs.sum(-1, keepdim=True).clamp_min(1e-8)
    guided_probs = out["guided_probs"].float().clamp_min(1e-8)
    guided_probs = guided_probs / guided_probs.sum(-1, keepdim=True).clamp_min(1e-8)
    positive_support = fragment["edge_support"].detach().float().squeeze(-1).clamp_min(0)
    total_support = (
        fragment.get("edge_total_support", positive_support).detach().float().squeeze(-1).clamp_min(0)
        if signed_evidence else positive_support
    )
    edge_evidence = fragment["edge_evidence"].detach().float()
    bond_types = edge_evidence[..., 1:].clamp_min(0)
    bond_types = bond_types / bond_types.sum(-1, keepdim=True).clamp_min(1e-8)
    if signed_evidence:
        presence = (positive_support / total_support.clamp_min(1e-8)).clamp(0, 1)
    else:
        presence = (-torch.expm1(-positive_support)).clamp(0, 1)
    fragment_probs = torch.cat(
        ((1 - presence).unsqueeze(-1), presence.unsqueeze(-1) * bond_types),
        dim=-1,
    )

    target_class = clean_edges.argmax(-1)
    base_correct = base_probs.argmax(-1) == target_class
    fragment_wrong = fragment_probs.argmax(-1) != target_class
    protected_pairs = (
        node_pair_mask & (total_support > 1e-6) & base_correct & fragment_wrong
    )
    kl_base_guided = (
        base_probs * (base_probs.log() - guided_probs.log())
    ).sum(-1).clamp_min(0)
    counts = protected_pairs.sum(-1)
    per_sample = (kl_base_guided * protected_pairs).sum(-1) / counts.clamp_min(1)
    active = counts > 0
    loss = (per_sample * active).sum() / active.sum().clamp_min(1)
    return loss, protected_pairs.sum().detach().to(loss.dtype)


def global_topology_targets(
    atom_one_hot: torch.Tensor,
    clean_edges: torch.Tensor,
    node_mask: torch.Tensor,
    node_pair_mask: torch.Tensor,
    atom_types: list[str],
    topo_dim: int = 8,
) -> torch.Tensor:
    """Compute exact 8-dim or 20-dim normalized molecular topology targets directly
    on GPU from (X, A, node_mask) with zero RDKit CPU overhead.
    """
    edge_cls = clean_edges.argmax(dim=-1)  # (B, N, N)
    upper = node_pair_mask
    sym = upper | upper.transpose(1, 2)
    n_atoms = node_mask.float().sum(dim=-1).clamp_min(1.0)
    is_bond = (edge_cls != 0) & upper
    n_bonds = is_bond.float().sum(dim=(1, 2))
    rings = (n_bonds - n_atoms + 1.0).clamp_min(0.0)

    de = int(clean_edges.shape[-1])
    if de >= 5:
        is_arom_upper = (edge_cls == 4) & upper
        n_arom_bonds = is_arom_upper.float().sum(dim=(1, 2))
        atom_arom_deg = ((edge_cls == 4) & sym).float().sum(dim=-1) * node_mask.float()
    else:
        # 4-class Kekulized bonds: conjugated double bonds serve as unsaturation/aromatic proxy
        is_arom_upper = (edge_cls == 2) & upper
        n_arom_bonds = is_arom_upper.float().sum(dim=(1, 2))
        atom_arom_deg = ((edge_cls == 2) & sym).float().sum(dim=-1) * node_mask.float()
    atom_has_arom = (atom_arom_deg > 0.5) & node_mask
    arom_atom_frac = atom_has_arom.float().sum(dim=-1) / n_atoms

    atom_cls = atom_one_hot.argmax(dim=-1)
    carbon_idx = atom_types.index("C") if "C" in atom_types else 0
    is_non_c = (atom_cls != carbon_idx) & node_mask
    hetero_arom_frac = (atom_has_arom & is_non_c).float().sum(dim=-1) / n_atoms

    n_multi_bonds = (((edge_cls == 2) | (edge_cls == 3)) & upper).float().sum(dim=(1, 2))
    mean_deg = (2.0 * n_bonds / n_atoms) / 3.0

    feats = [
        rings / 4.0,
        n_arom_bonds / 12.0,
        arom_atom_frac,
        (rings >= 2.0).float(),
        (rings >= 3.0).float(),
        hetero_arom_frac,
        n_multi_bonds / 6.0,
        mean_deg,
    ]
    if int(topo_dim) >= 20:
        a_sym = ((edge_cls != 0) & sym).float()
        deg = a_sym.sum(dim=-1)
        a2 = torch.bmm(a_sym, a_sym)
        a3 = torch.bmm(a2, a_sym)
        a4 = torch.bmm(a3, a_sym)
        a5 = torch.bmm(a4, a_sym)
        a3_diag = torch.diagonal(a3, dim1=1, dim2=2)
        tr3 = a3_diag.sum(dim=-1)
        tr4 = torch.diagonal(a4, dim1=1, dim2=2).sum(dim=-1)
        tr5 = torch.diagonal(a5, dim1=1, dim2=2).sum(dim=-1)
        n_r3 = (tr3 / 6.0).clamp_min(0.0)
        n_r4 = ((tr4 - (deg * (2.0 * deg - 1.0)).sum(dim=-1)) / 8.0).clamp_min(0.0)
        n_r5 = ((tr5 - 5.0 * (a3_diag * (2.0 * deg - 2.0).clamp_min(0.0)).sum(dim=-1)) / 10.0).clamp_min(0.0)
        n_r6_proxy = (rings - n_r3 - n_r4 - n_r5).clamp_min(0.0)
        arom_deg2_frac = ((atom_arom_deg > 1.5) & (atom_arom_deg < 2.5)).float().sum(dim=-1) / n_atoms
        arom_fused_junc = (atom_arom_deg >= 2.5).float().sum(dim=-1)
        n_arom_rings_est = (n_arom_bonds / 5.5).floor()
        n_aliph_rings_est = (rings - n_arom_rings_est).clamp_min(0.0)
        n_single = ((edge_cls == 1) & upper).float().sum(dim=(1, 2))
        n_double = ((edge_cls == 2) & upper).float().sum(dim=(1, 2))

        oxy_idx = atom_types.index("O") if "O" in atom_types else -1
        nit_idx = atom_types.index("N") if "N" in atom_types else -1
        is_c = (atom_cls == carbon_idx) & node_mask
        is_o = (atom_cls == oxy_idx) & node_mask if oxy_idx >= 0 else torch.zeros_like(is_c)
        is_n = (atom_cls == nit_idx) & node_mask if nit_idx >= 0 else torch.zeros_like(is_c)
        co_pair = ((is_c[:, :, None] & is_o[:, None, :]) | (is_o[:, :, None] & is_c[:, None, :])) & upper
        cn_pair = ((is_c[:, :, None] & is_n[:, None, :]) | (is_n[:, :, None] & is_c[:, None, :])) & upper
        n_co_double = (co_pair & (edge_cls == 2)).float().sum(dim=(1, 2))
        n_co_single = (co_pair & (edge_cls == 1)).float().sum(dim=(1, 2))
        n_cn_bonds = (cn_pair & (edge_cls != 0)).float().sum(dim=(1, 2))

        feats.extend([
            (n_r3 / 2.0).clamp_max(2.0),
            (n_r4 / 2.0).clamp_max(2.0),
            (n_r5 / 3.0).clamp_max(2.0),
            (n_r6_proxy / 4.0).clamp_max(2.0),
            arom_deg2_frac,
            (arom_fused_junc / 4.0).clamp_max(2.0),
            (n_aliph_rings_est / 3.0).clamp_max(2.0),
            (n_single / 24.0).clamp_max(2.0),
            (n_double / 6.0).clamp_max(2.0),
            (n_co_double / 3.0).clamp_max(2.0),
            (n_co_single / 6.0).clamp_max(2.0),
            (n_cn_bonds / 6.0).clamp_max(2.0),
        ])
    return torch.stack(feats, dim=-1)


def ring_topology_regularization_loss(
    base_probs: torch.Tensor,
    clean_edges: torch.Tensor,
    node_mask: torch.Tensor,
    node_pair_mask: torch.Tensor,
) -> torch.Tensor:
    """Differentiable anti-weird-ring & aromatic-closure regularizer on predicted clean
    edge probabilities (zero inference cost, pure GPU tensor ops):
      1. Penalize soft 3-membered rings tr(A^3)/(6*N) on molecules whose GT has 0 3-rings.
      2. Penalize dangling aromatic endpoints (arom_deg ~ 1.0) to encourage closed aromatic rings.
    """
    sym = (node_pair_mask | node_pair_mask.transpose(1, 2)).float()
    n_atoms = node_mask.float().sum(dim=-1).clamp_min(1.0)
    a_gt = ((clean_edges.argmax(dim=-1) != 0).float()) * sym
    gt_tr3 = torch.diagonal(torch.bmm(torch.bmm(a_gt, a_gt), a_gt), dim1=1, dim2=2).sum(dim=-1)
    no_r3_mask = (gt_tr3 < 0.5).float()

    a_pred = base_probs[..., 1:].float().sum(dim=-1) * sym
    pred_tr3 = torch.diagonal(torch.bmm(torch.bmm(a_pred, a_pred), a_pred), dim1=1, dim2=2).sum(dim=-1)
    r3_pen = ((pred_tr3 / (6.0 * n_atoms)) * no_r3_mask).sum() / no_r3_mask.sum().clamp_min(1.0)

    if base_probs.shape[-1] >= 5:
        arom_deg = (base_probs[..., 4].float() * sym).sum(dim=-1)
        # Gaussian bump peaked at arom_deg == 1.0 (broken ring), ~0 at 0, 2, 3
        dangling_pen = (
            torch.exp(-((arom_deg - 1.0) / 0.35) ** 2) * node_mask.float()
        ).sum() / n_atoms.sum().clamp_min(1.0)
    else:
        dangling_pen = r3_pen * 0.0
    return r3_pen + 0.5 * dangling_pen


def apply_three_in_one_neural_repair_corruption(
    clean_edges: torch.Tensor,
    e_t: torch.Tensor,
    t_norm: torch.Tensor,
    node_mask: torch.Tensor,
    repair_prob: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace `repair_prob` fraction of a Stage 3 batch with realistic low-t (0.04..0.16)
    structural defects matching Masked Neural Gibbs inference:
      - 50%: Masked-Ring Infilling (mask 1-2 GT aromatic bonds -> no-bond)
      - 33%: Formula / Bond-Order Repair (flip 1-2 single <-> double bonds)
      - 17%: Weird-Ring Removal (add 1 spurious 3-ring chord between distance-2 atoms)
    Pure vectorized GPU tensor ops (<0.3 ms/batch, zero RDKit).
    """
    bs, n, _, de = clean_edges.shape
    device = clean_edges.device
    sel_mask = torch.rand(bs, device=device) < float(repair_prob)
    if not sel_mask.any():
        return e_t, t_norm

    e_out = e_t.clone()
    t_out = t_norm.clone()
    clean_cls = clean_edges.argmax(dim=-1)
    triu = torch.triu(
        torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1
    ).unsqueeze(0)
    valid_upper = (node_mask[:, :, None] & node_mask[:, None, :]) & triu
    sym_mask = valid_upper | valid_upper.transpose(1, 2)
    a_clean = ((clean_cls != 0) & sym_mask).float()
    dist2_upper = (torch.bmm(a_clean, a_clean) > 0.5) & (clean_cls == 0) & valid_upper

    sel_indices = sel_mask.nonzero(as_tuple=True)[0]
    for b_idx in sel_indices.tolist():
        cls_b = clean_cls[b_idx].clone()
        u_task = float(torch.rand(1, device=device).item())
        t_ref = 0.04 + 0.12 * float(torch.rand(1, device=device).item())

        if u_task < 0.35:
            # Task 1: Masked-Ring Infilling (5-class: aromatic bonds; 4-class: double bonds only -> no-bond)
            target_cls = 4 if de >= 5 else 2
            cand = ((cls_b == target_cls) & valid_upper[b_idx]).nonzero(as_tuple=False)
            if cand.numel() == 0:
                cand = ((cls_b != 0) & valid_upper[b_idx]).nonzero(as_tuple=False)
            if cand.numel() > 0:
                k = min(int(torch.randint(1, 3, (1,), device=device).item()), cand.shape[0])
                perm = torch.randperm(cand.shape[0], device=device)[:k]
                chosen = cand[perm]
                cls_b[chosen[:, 0], chosen[:, 1]] = 0
                cls_b[chosen[:, 1], chosen[:, 0]] = 0
        elif u_task < 0.65:
            # Task 2: Formula / Bond-Order Repair (flip 1-2 single <-> double bonds)
            cand = (((cls_b == 1) | (cls_b == 2)) & valid_upper[b_idx]).nonzero(as_tuple=False)
            if cand.numel() > 0:
                k = min(int(torch.randint(1, 3, (1,), device=device).item()), cand.shape[0])
                perm = torch.randperm(cand.shape[0], device=device)[:k]
                chosen = cand[perm]
                old_v = cls_b[chosen[:, 0], chosen[:, 1]]
                new_v = torch.where(old_v == 1, torch.full_like(old_v, 2), torch.full_like(old_v, 1))
                cls_b[chosen[:, 0], chosen[:, 1]] = new_v
                cls_b[chosen[:, 1], chosen[:, 0]] = new_v
        elif u_task < 0.85:
            # Task 3: Broken Bridge / Connectivity Repair (mask 1-2 single bonds to teach reconnection)
            cand = ((cls_b == 1) & valid_upper[b_idx]).nonzero(as_tuple=False)
            if cand.numel() > 0:
                k = min(int(torch.randint(1, 3, (1,), device=device).item()), cand.shape[0])
                perm = torch.randperm(cand.shape[0], device=device)[:k]
                chosen = cand[perm]
                cls_b[chosen[:, 0], chosen[:, 1]] = 0
                cls_b[chosen[:, 1], chosen[:, 0]] = 0
        else:
            # Task 4: Weird-Ring Removal (add 1 spurious 3-ring chord)
            cand = dist2_upper[b_idx].nonzero(as_tuple=False)
            if cand.numel() > 0:
                pick = cand[int(torch.randint(0, cand.shape[0], (1,), device=device).item())]
                cls_b[pick[0], pick[1]] = 1
                cls_b[pick[1], pick[0]] = 1

        e_out[b_idx] = F.one_hot(cls_b, num_classes=de).to(dtype=e_t.dtype)
        t_out[b_idx] = t_ref
    return e_out, t_out


def compute_losses(
    out: dict, batch: dict, cfg, training: bool = False,
    t_normalized: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Score clean edges; optionally add supervised fragment loss in cascade C."""
    training_stage = str(cfg.train.get("training_stage", "legacy"))
    if training_stage == "fragment_pretrain":
        if "fragment_relation_loss" not in out:
            raise ValueError("fragment_pretrain 要求局部碎片监督输出")
        local_loss = out.get("fragment_local_loss", out["fragment_relation_loss"])
        projection_loss = out.get("fragment_projection_loss", local_loss * 0)
        total = local_loss + projection_loss + out.get("parameter_anchor", local_loss * 0)
        zero = total.detach() * 0
        return total, {
            "L_base": zero,
            "L_diff": zero,
            "L_relation": local_loss.detach(),
            "L_fragment_raw": out["fragment_relation_loss"].detach(),
            "L_fragment_local": local_loss.detach(),
            "L_fragment_graph": out.get("fragment_graph_loss", zero).detach(),
            "L_fragment_confidence": out.get("fragment_confidence_loss", zero).detach(),
            "L_fragment_membership": out.get("fragment_membership_loss", zero).detach(),
            "L_fragment_descriptor": out.get("fragment_descriptor_loss", zero).detach(),
            "L_fragment_local_bond": out.get("fragment_local_bond_component_loss", zero).detach(),
            "L_fragment_local_bond_presence": out.get("fragment_local_bond_presence_loss", zero).detach(),
            "L_fragment_local_bond_type": out.get("fragment_local_bond_type_loss", zero).detach(),
            "L_fragment_local_atom_type": out.get("fragment_local_atom_type_component_loss", zero).detach(),
            "L_fragment_local_active": out.get("fragment_local_active_component_loss", zero).detach(),
            "L_fragment_formula": out.get("fragment_formula_component_loss", zero).detach(),
            "L_fragment_mass": out.get("fragment_mass_component_loss", zero).detach(),
            "L_fragment_peak_presence": out.get("fragment_peak_presence_loss", zero).detach(),
            "L_fragment_boundary": out.get("fragment_boundary_component_loss", zero).detach(),
            "L_fragment_relation_component": out.get("fragment_relation_component_loss", zero).detach(),
            "fragment_supervised_spectra_per_sample": out.get("fragment_supervised_spectra", zero).detach(),
            "fragment_supervised_peaks_per_sample": out.get("fragment_supervised_peaks", zero).detach(),
            "fragment_supervised_mappings_per_sample": out.get("fragment_supervised_mappings", zero).detach(),
            "fragment_candidate_relation_pairs": out.get("fragment_candidate_relation_pairs", zero).detach(),
            "fragment_candidate_relation_observations": out.get("fragment_candidate_relation_observations", zero).detach(),
            "L_fragment_projection": projection_loss.detach(),
            "L_mapping": out.get("fragment_mapping_loss", zero).detach(),
            "L_projection_presence": out.get("projection_presence_loss", zero).detach(),
            "L_projection_type": out.get("projection_type_loss", zero).detach(),
            "L_projection_ranking": out.get("projection_ranking_loss", zero).detach(),
            "projection_presence_precision": out.get("projection_presence_precision", zero).detach(),
            "projection_presence_recall": out.get("projection_presence_recall", zero).detach(),
            "projection_presence_brier": out.get("projection_presence_brier", zero).detach(),
            "projection_pair_coverage": out.get("projection_pair_coverage", zero).detach(),
            "projection_annotation_coverage": out.get("projection_annotation_coverage", zero).detach(),
            "projection_type_accuracy": out.get("projection_type_accuracy", zero).detach(),
            "L_total": total.detach(),
        }

    node_pair_mask = pair_mask(batch["node_mask"])
    clean_edges = batch["A"]
    ablation = str(cfg.model.get("ablation", "global_only"))
    use_fragment_supervision = ablation == "cascade_supervised"

    edge_nll = -(clean_edges * torch.log(out["guided_probs"].float() + EPS)).sum(-1)
    positive_weight = float(cfg.model.get("bond_positive_weight", 1.0))
    if positive_weight < 1.0:
        raise ValueError("model.bond_positive_weight 必须至少为 1.0")
    configured_high_noise_weight = cfg.model.get("high_noise_bond_positive_weight")
    high_noise_positive_weight = (
        positive_weight if configured_high_noise_weight is None
        else float(configured_high_noise_weight)
    )
    high_noise_threshold = float(cfg.model.get("high_noise_bond_threshold", 0.5))
    if high_noise_positive_weight < 1.0:
        raise ValueError("model.high_noise_bond_positive_weight 必须至少为 1.0")
    if not 0.0 <= high_noise_threshold <= 1.0:
        raise ValueError("model.high_noise_bond_threshold 必须在 [0, 1] 内")
    if t_normalized is not None:
        positive_weight_by_graph = torch.where(
            t_normalized >= high_noise_threshold,
            torch.full_like(t_normalized, high_noise_positive_weight),
            torch.full_like(t_normalized, positive_weight),
        ).view(-1, 1, 1)
    else:
        positive_weight_by_graph = edge_nll.new_full((edge_nll.shape[0], 1, 1), positive_weight)
    edge_weights = 1.0 + (positive_weight_by_graph - 1.0) * (clean_edges[..., 0] < 0.5).float()
    arom_focus_weight = float(cfg.model.get("corrector_aromatic_focus_weight", 1.0))
    if (
        training_stage == "corrector_train"
        and arom_focus_weight > 1.0
        and clean_edges.shape[-1] >= 5
    ):
        is_arom = (clean_edges[..., 4] > 0.5).float()
        edge_weights = edge_weights * (1.0 + (arom_focus_weight - 1.0) * is_arom)
    weighted_mask = edge_weights * node_pair_mask
    loss_diffusion = (edge_nll * weighted_mask).sum() / weighted_mask.sum().clamp(min=1)
    loss_diffusion = loss_diffusion + out.get("parameter_anchor", loss_diffusion * 0)

    # Diagnose the dominant no-bond class separately. These metrics do not
    # change the optimization objective and use only upper-triangle atom pairs.
    true_bond = clean_edges[..., 0] < 0.5
    predicted_class = out["guided_probs"].detach().argmax(-1)
    predicted_bond = predicted_class != 0
    true_positive = (true_bond & predicted_bond & node_pair_mask).sum()
    predicted_count = (predicted_bond & node_pair_mask).sum()
    true_count = (true_bond & node_pair_mask).sum()
    class_correct = ((predicted_class == clean_edges.argmax(-1))
                     & true_bond & node_pair_mask).sum()
    bond_loss = (edge_nll * true_bond * node_pair_mask).sum() / true_count.clamp(min=1)
    no_bond_count = (node_pair_mask & ~true_bond).sum()
    no_bond_loss = (edge_nll * ~true_bond * node_pair_mask).sum() / no_bond_count.clamp(min=1)
    batch_size = clean_edges.shape[0]
    expected_bonds = ((1 - out["guided_probs"].detach()[..., 0])
                      * node_pair_mask).sum() / batch_size

    loss_relation = (
        out.get("fragment_relation_loss", loss_diffusion * 0)
        if use_fragment_supervision else loss_diffusion * 0
    )
    if ablation == "cascade_supervised":
        loss_relation = loss_relation * float(cfg.model.get("cascade_fragment_weight", 0.1))
    signed_evidence = bool(cfg.model.get("signed_fragment_evidence_enabled", False))
    focus_weight = float(cfg.model.get("correction_error_focus_weight", 0.0))
    if focus_weight < 0:
        raise ValueError("model.correction_error_focus_weight 必须为非负数")
    focus_loss = loss_diffusion * 0.0
    focus_pairs = focus_loss.detach()
    if focus_weight > 0 and use_fragment_supervision:
        focus_loss, focus_pairs = correction_error_focus_loss(
            out, clean_edges, node_pair_mask, edge_nll,
            signed_evidence=signed_evidence,
        )
    no_harm_weight = float(cfg.model.get("correction_no_harm_weight", 0.0))
    if no_harm_weight < 0:
        raise ValueError("model.correction_no_harm_weight 必须为非负数")
    no_harm_loss = loss_diffusion * 0.0
    no_harm_pairs = no_harm_loss.detach()
    if no_harm_weight > 0 and use_fragment_supervision:
        no_harm_loss, no_harm_pairs = correction_no_harm_loss(
            out, clean_edges, node_pair_mask,
            signed_evidence=signed_evidence,
        )
    local_fragment_loss = out.get("fragment_local_loss", loss_diffusion * 0)
    projection_loss = out.get("fragment_projection_loss", loss_diffusion * 0)
    base_nll = -(clean_edges * torch.log(out.get("base_probs", out["guided_probs"]).float() + EPS)).sum(-1)
    base_loss = (base_nll * node_pair_mask).sum() / node_pair_mask.sum().clamp(min=1)
    base_loss_weight = float(cfg.model.get("backbone_adapter_base_loss_weight", 0.0))
    if base_loss_weight < 0:
        raise ValueError("model.backbone_adapter_base_loss_weight 必须为非负数")
    use_adapter_base_loss = (
        base_loss_weight > 0
        and bool(cfg.model.get("fragment_backbone_adapter_enabled", False))
        and "base_probs" in out
    )
    base_loss_aux = (
        base_loss_weight * ((base_nll * weighted_mask).sum() / weighted_mask.sum().clamp(min=1))
        if use_adapter_base_loss
        else loss_diffusion * 0.0
    )
    topo_weight = float(cfg.model.get("global_topology_loss_weight", 0.0))
    if topo_weight < 0:
        raise ValueError("model.global_topology_loss_weight 必须为非负数")
    loss_global_topology = loss_diffusion * 0.0
    if (
        topo_weight > 0
        and out.get("global_topology_pred") is not None
        and training_stage in ("backbone_adapt", "joint_finetune")
    ):
        topo_pred = out["global_topology_pred"]
        topo_targets = global_topology_targets(
            batch["X"], clean_edges, batch["node_mask"], node_pair_mask,
            list(cfg.dataset.atom_types),
            topo_dim=int(topo_pred.shape[-1]),
        ).to(topo_pred.dtype)
        cfg_drop = out.get("cfg_drop_mask")
        if cfg_drop is not None and cfg_drop.any():
            keep_m = (~cfg_drop).float()
            per_elem = F.smooth_l1_loss(topo_pred.float(), topo_targets.float(), reduction="none").mean(dim=-1)
            loss_global_topology = (per_elem * keep_m).sum() / keep_m.sum().clamp_min(1.0)
        else:
            loss_global_topology = F.smooth_l1_loss(
                topo_pred.float(), topo_targets.float()
            )

    ring_reg_weight = float(cfg.model.get("ring_topology_reg_weight", 0.0))
    loss_ring_reg = loss_diffusion * 0.0
    if (
        ring_reg_weight > 0
        and training_stage == "backbone_adapt"
        and "base_probs" in out
    ):
        loss_ring_reg = ring_topology_regularization_loss(
            out["base_probs"], clean_edges, batch["node_mask"], node_pair_mask
        )

    loss_base_kl = loss_diffusion * 0.0
    loss_attn_align = loss_diffusion * 0.0
    if training_stage == "corrector_train":
        # The spectrum encoder, backbone, and fragment branch are frozen by
        # --training-stage; L_diff + focus + no_harm (+ optional projection loss
        # + optional differentiable chemical validity loss) updates the correction module.
        proj_s3_weight = float(cfg.model.get("projection_stage3_loss_weight", 0.0))
        proj_term = (
            proj_s3_weight * projection_loss
            if (proj_s3_weight > 0 and bool(cfg.model.get("corrector_unfreeze_mapping_heads", False)))
            else loss_diffusion * 0.0
        )
        chem_valid_w = float(cfg.model.get("correction_chem_valid_loss_weight", 0.0))
        chem_valid_term = loss_diffusion * 0.0
        if chem_valid_w > 0.0 and "guided_probs" in out:
            gp = out["guided_probs"].float()
            de_c = gp.shape[-1]
            # Standard bond orders: [0, 1, 2, 3] (4-class) or [0, 1, 2, 3, 1.5] (5-class)
            bo_vals = [0.0, 1.0, 2.0, 3.0] if de_c == 4 else [0.0, 1.0, 2.0, 3.0, 1.5][:de_c]
            orders_c = gp.new_tensor(bo_vals).view(1, 1, 1, de_c)
            nm_c = batch["node_mask"].float()
            # Max valence matching FEGDiffModel.max_valence
            _val_map = {
                "C": 4.0, "N": 4.0, "O": 2.0, "S": 6.0, "P": 5.0,
                "F": 1.0, "Cl": 1.0, "Br": 1.0, "I": 1.0, "B": 3.0,
                "Si": 4.0, "Se": 6.0, "As": 5.0, "Ag": 2.0, "Au": 3.0,
                "Co": 6.0, "Cu": 4.0, "Fe": 6.0, "Pt": 6.0, "Sn": 4.0,
                "V": 5.0, "D": 1.0,
            }
            mv_vec = gp.new_tensor([_val_map.get(a, 4.0) for a in cfg.dataset.atom_types])
            max_val_c = (batch["X"].float() * mv_vec.view(1, 1, -1)).sum(-1) * nm_c
            sym_pm_c3 = (node_pair_mask | node_pair_mask.transpose(1, 2)).float()
            val_guided = ((gp * orders_c).sum(-1) * sym_pm_c3).sum(-1) * nm_c
            excess_l = F.relu(val_guided - max_val_c).square().sum() / nm_c.sum().clamp_min(1.0)
            b_tgt_c = 0.5 * ((clean_edges.float() * orders_c).sum(-1) * sym_pm_c3).sum(dim=(1, 2))
            b_gui_c = 0.5 * val_guided.sum(dim=-1)
            budget_l = ((b_gui_c - b_tgt_c) / nm_c.sum(dim=-1).clamp_min(1.0)).square().mean()
            deg_guided = ((1.0 - gp[..., 0]) * sym_pm_c3).sum(-1) * nm_c
            min_deg_l = (F.relu(1.0 - deg_guided).square() * nm_c).sum() / nm_c.sum().clamp_min(1.0)
            chem_valid_term = chem_valid_w * (excess_l + 0.4 * budget_l + 0.3 * min_deg_l)
        total = (
            loss_diffusion
            + base_loss_aux
            + proj_term
            + chem_valid_term
            + focus_weight * focus_loss
            + no_harm_weight * no_harm_loss
        )
    elif training_stage in ("backbone_adapt", "fragment_guided_train"):
        # Link 3 decoupled stage: train Time-Gated Adapter + Denoiser LoRA / Top Layers
        # directly on L_base (+ optional Trust-Region Base KL Anchor + decoupled TopoHead)
        # with the backend edge corrector frozen/bypassed to eliminate tug-of-war.
        big_mol_w = float(cfg.model.get("backbone_adapt_big_mol_weight", 1.0))
        if big_mol_w > 1.0 and "node_mask" in batch:
            n_ha_b = batch["node_mask"].sum(dim=-1)
            sample_w = torch.where(
                n_ha_b >= 15,
                weighted_mask.new_full((n_ha_b.shape[0],), big_mol_w),
                weighted_mask.new_ones((n_ha_b.shape[0],)),
            ).view(-1, 1, 1)
            eff_w_mask = weighted_mask * sample_w
        else:
            eff_w_mask = weighted_mask
        # Build fragment-covered pair mask & subgraph membership matrix from training annotations
        frag_focus_w = (
            float(cfg.model.get("fragment_guided_frag_edge_focus_weight", 1.0))
            if training_stage == "fragment_guided_train"
            else 1.0
        )
        frag_sub_w = (
            float(cfg.model.get("fragment_guided_subgraph_loss_weight", 0.0))
            if training_stage == "fragment_guided_train"
            else 0.0
        )
        selective_kl = (
            bool(cfg.model.get("fragment_guided_selective_kl_enabled", False))
            if training_stage == "fragment_guided_train"
            else False
        )
        frag_covered_pair = None
        m_sub_cpu = None
        sub_valid_cpu = None
        max_subs_per_mol = 12
        if (
            (frag_focus_w > 1.0 or frag_sub_w > 0.0 or selective_kl)
            and "candidate_mappings" in batch
        ):
            bs_fc, n_fc = batch["node_mask"].shape
            cov_atom_np = np.zeros((bs_fc, n_fc), dtype=np.bool_)
            m_sub_np = np.zeros((bs_fc, max_subs_per_mol, n_fc), dtype=np.float32) if frag_sub_w > 0.0 else None
            sub_valid_np = np.zeros((bs_fc, max_subs_per_mol), dtype=np.float32) if frag_sub_w > 0.0 else None
            for b_i, sample_peaks in enumerate(batch["candidate_mappings"]):
                if b_i >= bs_fc or not sample_peaks:
                    continue
                seen_subs = set()
                sub_cnt = 0
                for peak_cands in sample_peaks:
                    if not peak_cands:
                        continue
                    for cand in peak_cands:
                        if not cand:
                            continue
                        for mapping in cand:
                            atoms = [a for a in mapping if 0 <= a < n_fc]
                            if len(atoms) >= 2:
                                key_s = tuple(sorted(set(atoms)))
                                if key_s not in seen_subs:
                                    seen_subs.add(key_s)
                                    for a_idx in key_s:
                                        cov_atom_np[b_i, a_idx] = True
                                    if m_sub_np is not None and sub_cnt < max_subs_per_mol:
                                        for a_idx in key_s:
                                            m_sub_np[b_i, sub_cnt, a_idx] = 1.0
                                        sub_valid_np[b_i, sub_cnt] = 1.0
                                        sub_cnt += 1
                        break  # top candidate per peak for clean coverage
            cov_atom_t = torch.from_numpy(cov_atom_np).to(device=eff_w_mask.device, non_blocking=True)
            frag_covered_pair = cov_atom_t[:, :, None] & cov_atom_t[:, None, :]
            if m_sub_np is not None:
                m_sub_cpu = torch.from_numpy(m_sub_np)
                sub_valid_cpu = torch.from_numpy(sub_valid_np)
        if frag_focus_w > 1.0 and frag_covered_pair is not None:
            # Upweight BOTH bond and no-bond pairs in fragment-covered regions equally
            # so gradient focuses on fragment subgraphs with ZERO Bayes class-prior bias!
            frag_pair_boost = torch.where(
                frag_covered_pair,
                eff_w_mask.new_full(eff_w_mask.shape, frag_focus_w),
                eff_w_mask.new_ones(eff_w_mask.shape),
            )
            eff_w_mask = eff_w_mask * frag_pair_boost
        hard_ent_w = (
            float(cfg.model.get("fragment_guided_hard_edge_entropy_weight", 0.0))
            if training_stage == "fragment_guided_train"
            else 0.0
        )
        if hard_ent_w > 0.0 and ("_ref_base_probs" in out or "base_logits" in out):
            p_ent_fg = (
                out["_ref_base_probs"].detach().float().clamp_min(EPS)
                if "_ref_base_probs" in out
                else F.softmax(out["base_logits"].detach().float(), dim=-1).clamp_min(EPS)
            )
            norm_ent_fg = -(p_ent_fg * p_ent_fg.log()).sum(dim=-1) / math.log(max(p_ent_fg.shape[-1], 2))
            eff_w_mask = eff_w_mask * (1.0 + hard_ent_w * norm_ent_fg)
        s1_err_focus_w = (
            float(cfg.model.get("fragment_guided_s1_error_focus_weight", 0.0))
            if training_stage == "fragment_guided_train"
            else 0.0
        )
        if s1_err_focus_w > 0.0 and "_ref_base_probs" in out:
            p_ref_ef = out["_ref_base_probs"].float().clamp_min(EPS)
            e0_ef = (
                F.one_hot(clean_edges.long(), num_classes=p_ref_ef.shape[-1]).float()
                if clean_edges.ndim == 3
                else clean_edges.float()
            )
            p_ref_true_ef = (p_ref_ef * e0_ef).sum(dim=-1)
            eff_w_mask = eff_w_mask * (1.0 + s1_err_focus_w * (1.0 - p_ref_true_ef))
        base_diff_loss = (
            (base_nll * eff_w_mask).sum() / eff_w_mask.sum().clamp(min=1)
        ) + out.get("parameter_anchor", loss_diffusion * 0)
        aux_frag_w = float(cfg.model.get("backbone_adapt_fragment_weight", 0.05))
        base_kl_w = float(cfg.model.get("backbone_adapt_base_kl_weight", 0.0))
        if base_kl_w > 0.0 and "_ref_base_probs" in out:
            p_ref = out["_ref_base_probs"].float().clamp_min(EPS)
            p_cur = F.softmax(out["base_logits"].float(), dim=-1).clamp_min(EPS)
            kl_edge = (p_ref * (p_ref.log() - p_cur.log())).sum(dim=-1)
            if bool(cfg.model.get("fragment_guided_anti_harm_kl_enabled", False)):
                # Anti-Harm KL: lock edges where frozen Stage 1 is ALREADY right & confident
                # (slashes Lost on SM & BG), while leaving uncertain/wrong edges 100% free for Gained!
                anti_harm_thresh = float(cfg.model.get("fragment_guided_anti_harm_kl_threshold", 0.70))
                e0_kl = (
                    F.one_hot(clean_edges.long(), num_classes=p_ref.shape[-1]).float()
                    if clean_edges.ndim == 3
                    else clean_edges.float()
                )
                p_ref_true = (p_ref * e0_kl).sum(dim=-1)
                kl_mask = node_pair_mask & (p_ref_true >= anti_harm_thresh)
            else:
                kl_mask = (
                    node_pair_mask & (~frag_covered_pair)
                    if (selective_kl and frag_covered_pair is not None)
                    else node_pair_mask
                )
            loss_base_kl = (kl_edge * kl_mask).sum() / kl_mask.sum().clamp_min(1.0)
        # Fully vectorized fragment-subgraph internal bond-type consistency loss (0 GPU stalls)
        loss_fg_subgraph = loss_diffusion * 0.0
        if frag_sub_w > 0.0 and m_sub_cpu is not None and sub_valid_cpu is not None:
            m_sub = m_sub_cpu.to(device=eff_w_mask.device, non_blocking=True)       # (B, M, N)
            sub_v = sub_valid_cpu.to(device=eff_w_mask.device, non_blocking=True)   # (B, M)
            if sub_v.sum() > 0:
                p0_sub = F.softmax(out["base_logits"].float(), dim=-1)
                e0_sub = (
                    F.one_hot(clean_edges.long(), num_classes=p0_sub.shape[-1]).float()
                    if clean_edges.ndim == 3
                    else clean_edges.float()
                )
                sym_pm_sub = (node_pair_mask | node_pair_mask.transpose(1, 2)).float().unsqueeze(-1)
                p_b_sub = p0_sub[..., 1:] * sym_pm_sub
                e_b_sub = e0_sub[..., 1:] * sym_pm_sub
                sz_sub = m_sub.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, M, 1)
                pred_c = 0.5 * torch.einsum("bmi,bmj,bijc->bmc", m_sub, m_sub, p_b_sub) / sz_sub
                true_c = 0.5 * torch.einsum("bmi,bmj,bijc->bmc", m_sub, m_sub, e_b_sub) / sz_sub
                sub_err = F.smooth_l1_loss(pred_c, true_c, reduction="none").mean(dim=-1)  # (B, M)
                w_tk = (
                    ((t_normalized.to(device=p0_sub.device).float() <= 0.35).float()
                     * (1.0 - t_normalized.to(device=p0_sub.device).float()).clamp(0.05, 1.0)).unsqueeze(-1)
                    if t_normalized is not None
                    else sub_v.new_ones((sub_v.shape[0], 1))
                )
                w_sub = sub_v * w_tk
                loss_fg_subgraph = (sub_err * w_sub).sum() / w_sub.sum().clamp_min(1.0)
        # Pure training-time differentiable chemical validity constraint (0 inference rules):
        # valence non-excess + EXACT total bond-order budget + min-degree connectivity
        fg_chem_w = (
            float(cfg.model.get("fragment_guided_chem_valid_weight", 0.0))
            if training_stage == "fragment_guided_train"
            else 0.0
        )
        loss_fg_chem = loss_diffusion * 0.0
        if fg_chem_w > 0.0 and "base_logits" in out:
            chem_max_t = float(cfg.model.get("fragment_guided_chem_valid_max_t", 0.35))
            if t_normalized is not None:
                t_f = t_normalized.to(device=out["base_logits"].device).float()
                w_chem_t = ((chem_max_t - t_f) / max(chem_max_t, 1e-4)).clamp(0.0, 1.0)
            else:
                w_chem_t = out["base_logits"].new_ones((out["base_logits"].shape[0],), dtype=torch.float32)
            if (w_chem_t > 0.0).any():
                p0_c = F.softmax(out["base_logits"].float(), dim=-1)
                de_c = p0_c.shape[-1]
                bo_vals = [0.0, 1.0, 2.0, 3.0] if de_c == 4 else [0.0, 1.0, 2.0, 3.0, 1.5][:de_c]
                orders_c = p0_c.new_tensor(bo_vals).view(1, 1, 1, de_c)
                nm_c = batch["node_mask"].float()
                sym_pm_c = (node_pair_mask | node_pair_mask.transpose(1, 2)).float()
                _val_map = {
                    "C": 4.0, "N": 4.0, "O": 2.0, "S": 6.0, "P": 5.0,
                    "F": 1.0, "Cl": 1.0, "Br": 1.0, "I": 1.0, "B": 3.0,
                    "Si": 4.0, "Se": 6.0, "As": 5.0, "Ag": 2.0, "Au": 3.0,
                    "Co": 6.0, "Cu": 4.0, "Fe": 6.0, "Pt": 6.0, "Sn": 4.0,
                    "V": 5.0, "D": 1.0,
                }
                mv_vec = p0_c.new_tensor([_val_map.get(a, 4.0) for a in cfg.dataset.atom_types])
                max_val_c = (batch["X"].float() * mv_vec.view(1, 1, -1)).sum(-1) * nm_c
                val_pred = ((p0_c * orders_c).sum(-1) * sym_pm_c).sum(-1) * nm_c
                n_ha_c = nm_c.sum(dim=-1).clamp_min(1.0)
                ex_per = (F.relu(val_pred - max_val_c).square() * nm_c).sum(dim=-1) / n_ha_c
                deg_pred = ((1.0 - p0_c[..., 0]) * sym_pm_c).sum(-1) * nm_c
                deg_per = (F.relu(1.0 - deg_pred).square() * nm_c).sum(dim=-1) / n_ha_c
                # Exact total bond-order target directly from clean_edges (handles N/S/P/charged accurately!)
                b_tgt_c = 0.5 * ((clean_edges.float() * orders_c).sum(-1) * sym_pm_c).sum(dim=(1, 2))
                b_pred_c = 0.5 * val_pred.sum(dim=-1)
                bud_per = (b_pred_c - b_tgt_c).square() / n_ha_c
                if bool(cfg.model.get("fragment_guided_chem_dbe_only", False)):
                    vex_ratio = float(cfg.model.get("fragment_guided_chem_vex_ratio", 0.0))
                    chem_per = bud_per + vex_ratio * ex_per if vex_ratio > 0.0 else bud_per
                else:
                    chem_per = ex_per + 0.5 * bud_per + 0.3 * deg_per
                loss_fg_chem = (
                    (chem_per * w_chem_t).sum()
                    / w_chem_t.sum().clamp_min(1.0)
                )
        attn_align_w = float(cfg.model.get("backbone_adapt_attn_align_weight", 0.0))
        peak_attn_weights = out.get("peak_attn_weights")
        if (
            attn_align_w > 0.0
            and peak_attn_weights
            and "candidate_mappings" in batch
        ):
            bs_a, n_a, k_a = peak_attn_weights[0].shape
            device_a = peak_attn_weights[0].device
            frag_peak_idx = out.get("frag_attn_peak_indices")
            k_full = int(batch["peak_mask"].shape[1]) if frag_peak_idx is not None else k_a
            b_idx_list: list[int] = []
            n_idx_list: list[int] = []
            k_idx_list: list[int] = []
            for b_i, sample_peaks in enumerate(batch["candidate_mappings"]):
                if b_i >= bs_a or not sample_peaks:
                    continue
                for k_i, peak_cands in enumerate(sample_peaks):
                    if k_i >= k_full or not peak_cands:
                        continue
                    for cand in peak_cands:
                        if not cand:
                            continue
                        for mapping in cand:
                            for atom_i in mapping:
                                if 0 <= atom_i < n_a:
                                    b_idx_list.append(b_i)
                                    n_idx_list.append(atom_i)
                                    k_idx_list.append(k_i)
            if b_idx_list:
                target_m = torch.zeros(
                    (bs_a, n_a, k_full), device=device_a, dtype=torch.float32
                )
                target_m[
                    torch.tensor(b_idx_list, device=device_a, dtype=torch.long),
                    torch.tensor(n_idx_list, device=device_a, dtype=torch.long),
                    torch.tensor(k_idx_list, device=device_a, dtype=torch.long),
                ] = 1.0
                target_m = (
                    target_m
                    * batch["node_mask"].float().unsqueeze(-1)
                    * batch["peak_mask"][:, :k_full].float().unsqueeze(1)
                )
                if frag_peak_idx is not None:
                    gather_idx = frag_peak_idx.to(device=device_a).unsqueeze(1).expand(-1, n_a, -1)
                    target_m = torch.gather(target_m, 2, gather_idx)
                row_sum = target_m.sum(dim=-1, keepdim=True)
                sup_atom_mask = (row_sum.squeeze(-1) > 0.5) & batch["node_mask"].bool()
                attn_max_t = float(cfg.model.get("backbone_adapt_attn_align_max_t", 0.45))
                if t_normalized is not None and attn_max_t < 1.0:
                    sup_atom_mask = sup_atom_mask & (
                        t_normalized.to(device=device_a).float().view(-1, 1) <= attn_max_t
                    )
                if sup_atom_mask.any():
                    target_p = target_m / row_sum.clamp_min(1.0)
                    target_ent = -(
                        target_p * target_p.clamp_min(1e-8).log()
                    ).sum(dim=-1)
                    sup_f = sup_atom_mask.float()
                    sup_denom = sup_f.sum().clamp_min(1.0)
                    layer_losses = []
                    for attn_l in peak_attn_weights:
                        ce_l = -(
                            target_p * attn_l.float().clamp_min(1e-6).log()
                        ).sum(dim=-1)
                        kl_l = (ce_l - target_ent).clamp_min(0.0)
                        layer_losses.append((kl_l * sup_f).sum() / sup_denom)
                    loss_attn_align = torch.stack(layer_losses).mean()
                else:
                    loss_attn_align = sum(a.sum() * 0.0 for a in peak_attn_weights)
            else:
                loss_attn_align = sum(a.sum() * 0.0 for a in peak_attn_weights)
        part_loss_w = (
            float(cfg.model.get("fragment_partition_loss_weight", 0.0))
            if training_stage == "fragment_guided_train"
            else 0.0
        )
        loss_partition = loss_diffusion * 0.0
        part_probs_list = out.get("frag_partition_probs")
        if (
            part_loss_w > 0.0
            and part_probs_list
            and "candidate_mappings" in batch
        ):
            p_last = part_probs_list[-1].detach().float()
            bs_p, n_p, k_sel_p = p_last.shape
            dev_p = p_last.device
            frag_peak_idx_p = out.get("frag_attn_peak_indices")
            part_max_t = float(cfg.model.get("fragment_partition_loss_max_t", 0.70))
            t_ok_cpu = (
                (t_normalized.detach().float().cpu() <= part_max_t).tolist()
                if t_normalized is not None
                else [True] * bs_p
            )
            pm_cpu = batch["peak_mask"].detach().bool().cpu()
            peak_idx_cpu = (
                frag_peak_idx_p.detach().long().cpu()
                if frag_peak_idx_p is not None
                else None
            )
            max_m_cand = 8
            slot_b_list: list[int] = []
            slot_k_list: list[int] = []
            cand_rows: list[list[list[int]]] = []
            for b_i, sample_peaks in enumerate(batch["candidate_mappings"]):
                if b_i >= bs_p or not t_ok_cpu[b_i] or not sample_peaks:
                    continue
                k_map = (
                    peak_idx_cpu[b_i].tolist()
                    if peak_idx_cpu is not None
                    else list(range(k_sel_p))
                )
                n_peaks_b = len(sample_peaks)
                for k_s, k_orig in enumerate(k_map):
                    if k_orig < 0 or k_orig >= n_peaks_b or k_orig >= pm_cpu.shape[1]:
                        continue
                    if not bool(pm_cpu[b_i, k_orig]):
                        continue
                    peak_cands = sample_peaks[k_orig]
                    if not peak_cands:
                        continue
                    seen_sets: set[tuple[int, ...]] = set()
                    uniq_maps: list[list[int]] = []
                    for cand in peak_cands:
                        if not cand:
                            continue
                        for mapping in cand:
                            atoms = tuple(sorted({int(a) for a in mapping if 0 <= int(a) < n_p}))
                            if not atoms or atoms in seen_sets:
                                continue
                            seen_sets.add(atoms)
                            uniq_maps.append(list(atoms))
                            if len(uniq_maps) >= max_m_cand:
                                break
                        if len(uniq_maps) >= max_m_cand:
                            break
                    if uniq_maps:
                        slot_b_list.append(b_i)
                        slot_k_list.append(k_s)
                        cand_rows.append(uniq_maps)
            if slot_b_list:
                n_slots = len(slot_b_list)
                cand_masks_cpu = torch.zeros((n_slots, max_m_cand, n_p), dtype=torch.float32)
                cand_valid_cpu = torch.zeros((n_slots, max_m_cand), dtype=torch.bool)
                for s_i, maps_s in enumerate(cand_rows):
                    for m_i, atoms_m in enumerate(maps_s):
                        cand_masks_cpu[s_i, m_i, atoms_m] = 1.0
                        cand_valid_cpu[s_i, m_i] = True
                slot_b_t = torch.tensor(slot_b_list, device=dev_p, dtype=torch.long)
                slot_k_t = torch.tensor(slot_k_list, device=dev_p, dtype=torch.long)
                cand_masks = cand_masks_cpu.to(device=dev_p)
                cand_valid = cand_valid_cpu.to(device=dev_p)
                nm_slots = batch["node_mask"][slot_b_t].float()  # (S, N)
                nm_denom = nm_slots.sum(dim=-1).clamp_min(1.0)  # (S,)
                p_ref = p_last[slot_b_t, :, slot_k_t].clamp(1e-5, 1.0 - 1e-5)  # (S, N)
                bce_m = -(
                    cand_masks * p_ref.unsqueeze(1).log()
                    + (1.0 - cand_masks) * (1.0 - p_ref.unsqueeze(1)).log()
                )
                bce_m = (bce_m * nm_slots.unsqueeze(1)).sum(dim=-1) / nm_denom.unsqueeze(1)
                bce_m = bce_m.masked_fill(~cand_valid, 1e9)
                best_m = bce_m.argmin(dim=1)  # (S,)
                y_best = cand_masks[torch.arange(n_slots, device=dev_p), best_m]  # (S, N)
                # Build molecule-level best-of-M binary partition tensor for Jaccard supervision
                y_mol = torch.zeros((bs_p, n_p, k_sel_p), device=dev_p, dtype=torch.float32)
                ann_slot_mask = torch.zeros((bs_p, k_sel_p), device=dev_p, dtype=torch.float32)
                y_mol[slot_b_t, :, slot_k_t] = y_best
                ann_slot_mask[slot_b_t, slot_k_t] = 1.0
                shared_t = torch.einsum("bik,bjk->bij", y_mol, y_mol)
                deg_t = y_mol.sum(dim=-1)
                union_t = (deg_t.unsqueeze(2) + deg_t.unsqueeze(1) - shared_t).clamp_min(1e-4)
                jacc_t = shared_t / union_t
                off_p = (~torch.eye(n_p, device=dev_p, dtype=torch.bool)).unsqueeze(0)
                nm_b = batch["node_mask"].bool()
                mol_has_2p = (ann_slot_mask.sum(dim=-1) >= 1.5).view(bs_p, 1, 1)
                pair_cov = (deg_t.unsqueeze(2) + deg_t.unsqueeze(1)) > 0.5
                jacc_pair_mask = (
                    nm_b.unsqueeze(1) & nm_b.unsqueeze(2) & off_p & mol_has_2p & pair_cov
                ).float()
                jacc_pair_denom = jacc_pair_mask.sum().clamp_min(1.0)
                jacc_w = float(cfg.model.get("fragment_partition_jaccard_weight", 1.0))
                layer_part_losses = []
                for p_l in part_probs_list:
                    p_lf = p_l.float()
                    p_s = p_lf[slot_b_t, :, slot_k_t].clamp(1e-5, 1.0 - 1e-5)
                    bce_s = -(y_best * p_s.log() + (1.0 - y_best) * (1.0 - p_s).log())
                    l_bce_l = ((bce_s * nm_slots).sum(dim=-1) / nm_denom).mean()
                    if jacc_w > 0.0 and jacc_pair_mask.sum() > 0.5:
                        p_ann = p_lf * ann_slot_mask.unsqueeze(1)
                        sh_p = torch.einsum("bik,bjk->bij", p_ann, p_ann)
                        dg_p = p_ann.sum(dim=-1)
                        un_p = (dg_p.unsqueeze(2) + dg_p.unsqueeze(1) - sh_p).clamp_min(1e-4)
                        jacc_p = sh_p / un_p
                        l_jacc_l = (
                            F.smooth_l1_loss(jacc_p, jacc_t, beta=0.1, reduction="none")
                            * jacc_pair_mask
                        ).sum() / jacc_pair_denom
                        layer_part_losses.append(l_bce_l + jacc_w * l_jacc_l)
                    else:
                        layer_part_losses.append(l_bce_l)
                loss_partition = torch.stack(layer_part_losses).mean()
            else:
                loss_partition = sum(p.sum() * 0.0 for p in part_probs_list)
        fg_struct_w = (
            float(cfg.model.get("fragment_guided_struct_loss_weight", 0.0))
            if training_stage == "fragment_guided_train"
            else 0.0
        )
        loss_fg_struct = loss_diffusion * 0.0
        if fg_struct_w > 0.0:
            p0_fg = F.softmax(out["base_logits"].float(), dim=-1)
            e0_fg = (
                F.one_hot(clean_edges.long(), num_classes=p0_fg.shape[-1]).float()
                if clean_edges.ndim == 3
                else clean_edges.float()
            )
            bs_s, n_s, _, c_s = p0_fg.shape
            upper_s = torch.triu(
                torch.ones((n_s, n_s), device=p0_fg.device, dtype=torch.bool),
                diagonal=1,
            )
            nm_s = batch["node_mask"].bool()
            pm_s = (upper_s.unsqueeze(0) & nm_s.unsqueeze(1) & nm_s.unsqueeze(2)).float()
            sym_pm_s = pm_s + pm_s.transpose(1, 2)
            n_ha_s = nm_s.float().sum(dim=-1).clamp_min(1.0)
            w_t_s = (
                (1.0 - t_normalized.to(device=p0_fg.device).float()).clamp(0.05, 1.0)
                if t_normalized is not None
                else p0_fg.new_ones((bs_s,))
            )
            p_b_u = p0_fg[..., 1:] * pm_s.unsqueeze(-1)
            e_b_u = e0_fg[..., 1:] * pm_s.unsqueeze(-1)
            # 1) Total bond count (NumRings) & bond-type counts
            exp_bt_s = p_b_u.sum(dim=(1, 2))
            tru_bt_s = e_b_u.sum(dim=(1, 2))
            l_tot_s = F.smooth_l1_loss(
                exp_bt_s.sum(dim=-1) / n_ha_s,
                tru_bt_s.sum(dim=-1) / n_ha_s,
                reduction="none",
            )
            l_bt_s = F.smooth_l1_loss(
                exp_bt_s / n_ha_s.unsqueeze(-1),
                tru_bt_s / n_ha_s.unsqueeze(-1),
                reduction="none",
            ).mean(dim=-1)
            # 2) Element-pair x bond-type counts (first 9 organic elements)
            xf_s = batch["X"].float()[..., :9] * nm_s.float().unsqueeze(-1)
            exp_ep_s = torch.einsum("bia,bijc,bjd->badc", xf_s, p_b_u, xf_s)
            tru_ep_s = torch.einsum("bia,bijc,bjd->badc", xf_s, e_b_u, xf_s)
            exp_ep_s = exp_ep_s + exp_ep_s.transpose(1, 2)
            tru_ep_s = tru_ep_s + tru_ep_s.transpose(1, 2)
            l_ep_s = F.smooth_l1_loss(
                exp_ep_s / n_ha_s.view(bs_s, 1, 1, 1),
                tru_ep_s / n_ha_s.view(bs_s, 1, 1, 1),
                reduction="none",
            ).sum(dim=(1, 2, 3)) * 0.1
            # 3) C/N/O atom-environment hybridization moments (sum dt^2, sum d1^2, sum d1*d2)
            p_sym_s = p0_fg[..., 1:] * sym_pm_s.unsqueeze(-1)
            e_sym_s = e0_fg[..., 1:] * sym_pm_s.unsqueeze(-1)
            pd_s = p_sym_s.sum(dim=2)
            ed_s = e_sym_s.sum(dim=2)
            p_dt, e_dt = pd_s.sum(dim=-1), ed_s.sum(dim=-1)
            cno_m = batch["X"].float()[..., :3] * nm_s.float().unsqueeze(-1)  # (B, N, 3) C,N,O
            p_m1 = (p_dt.pow(2).unsqueeze(-1) * cno_m).sum(dim=1)
            e_m1 = (e_dt.pow(2).unsqueeze(-1) * cno_m).sum(dim=1)
            p_m2 = (pd_s[..., 0].pow(2).unsqueeze(-1) * cno_m).sum(dim=1)
            e_m2 = (ed_s[..., 0].pow(2).unsqueeze(-1) * cno_m).sum(dim=1)
            p_m4 = ((pd_s[..., 0] * pd_s[..., 1]).unsqueeze(-1) * cno_m).sum(dim=1)
            e_m4 = ((ed_s[..., 0] * ed_s[..., 1]).unsqueeze(-1) * cno_m).sum(dim=1)
            denom_m = (n_ha_s.unsqueeze(-1) * 4.0)
            l_env_s = (
                F.smooth_l1_loss(p_m1 / denom_m, e_m1 / denom_m, reduction="none")
                + F.smooth_l1_loss(p_m2 / denom_m, e_m2 / denom_m, reduction="none")
                + F.smooth_l1_loss(p_m4 / denom_m, e_m4 / denom_m, reduction="none")
            ).mean(dim=-1)
            loss_fg_struct = ((l_tot_s + l_bt_s + l_ep_s + l_env_s) * w_t_s).mean()
        fg_r7_w = (
            float(cfg.model.get("fragment_guided_r7_penalty_weight", 0.0))
            if training_stage == "fragment_guided_train"
            else 0.0
        )
        loss_fg_r7 = loss_diffusion * 0.0
        if fg_r7_w > 0.0 and "base_logits" in out:
            r7_max_t = float(cfg.model.get("fragment_guided_r7_penalty_max_t", 0.40))
            if t_normalized is not None:
                t_r7 = t_normalized.to(device=out["base_logits"].device).float()
                w_r7_t = ((r7_max_t - t_r7) / max(r7_max_t, 1e-4)).clamp(0.0, 1.0)
            else:
                w_r7_t = out["base_logits"].new_ones((out["base_logits"].shape[0],), dtype=torch.float32)
            if (w_r7_t > 0.0).any():
                from src.models.graph_transformer import GraphTransformer as _GT_R7
                p0_r7 = F.softmax(out["base_logits"].float(), dim=-1)
                e0_r7 = (
                    F.one_hot(clean_edges.long(), num_classes=p0_r7.shape[-1]).float()
                    if clean_edges.ndim == 3
                    else clean_edges.float()
                )
                _, _, _, _, rg_pred = _GT_R7._compute_extra_graph_features(
                    p0_r7, batch["node_mask"], return_exact_ring=True
                )
                with torch.no_grad():
                    _, _, _, _, rg_gt = _GT_R7._compute_extra_graph_features(
                        e0_r7, batch["node_mask"], return_exact_ring=True
                    )
                # ring_g_feat[:, 1] is exact differentiable r7+ / 2.0; penalize excess only!
                r7_exc = F.relu(rg_pred[:, 1] - rg_gt[:, 1]).square()
                loss_fg_r7 = (r7_exc * w_r7_t).sum() / w_r7_t.sum().clamp_min(1.0)
        total = (
            base_diff_loss
            + fg_struct_w * loss_fg_struct
            + frag_sub_w * loss_fg_subgraph
            + fg_chem_w * loss_fg_chem
            + fg_r7_w * loss_fg_r7
            + base_kl_w * loss_base_kl
            + attn_align_w * loss_attn_align
            + part_loss_w * loss_partition
            + topo_weight * loss_global_topology
            + ring_reg_weight * loss_ring_reg
            + (
                aux_frag_w * local_fragment_loss
                if aux_frag_w > 0 and use_fragment_supervision
                else loss_diffusion * 0.0
            )
        )
    elif training_stage == "projection_corrector":
        proj_s3_weight = float(cfg.model.get("projection_stage3_loss_weight", 1.0))
        if proj_s3_weight < 0:
            raise ValueError("model.projection_stage3_loss_weight 必须为非负数")
        total = (
            loss_diffusion
            + base_loss_aux
            + proj_s3_weight * projection_loss
            + focus_weight * focus_loss
            + no_harm_weight * no_harm_loss
        )
    elif training_stage == "joint_finetune":
        proj_s3_weight = float(cfg.model.get("projection_stage3_loss_weight", 1.0))
        if proj_s3_weight < 0:
            raise ValueError("model.projection_stage3_loss_weight 必须为非负数")
        total = (
            loss_diffusion
            + base_loss_aux
            + float(cfg.model.get("cascade_fragment_weight", 0.1))
            * local_fragment_loss
            + proj_s3_weight * projection_loss
            + focus_weight * focus_loss
            + no_harm_weight * no_harm_loss
        )
    else:
        total = loss_diffusion + loss_relation + focus_weight * focus_loss
    fragment = out.get("fragment_graph", {})
    fragment_confidence = loss_diffusion.new_zeros(())
    fragment_bond_probability = loss_diffusion.new_zeros(())
    fragment_support = loss_diffusion.new_zeros(())
    fragment_negative_support = loss_diffusion.new_zeros(())
    fragment_coverage_support = loss_diffusion.new_zeros(())
    mapping_collision_mass = loss_diffusion.new_zeros(())
    mapping_unmatched_fraction = loss_diffusion.new_zeros(())
    mapping_unassigned_fraction = loss_diffusion.new_zeros(())
    if "local_edge_prob" in fragment:
        valid_peaks = fragment.get("peak_mask", batch["peak_mask"]).float()
        confidence = fragment["confidence"].detach().float()
        fragment_confidence = ((confidence * valid_peaks.unsqueeze(-1)).sum()
                               / (valid_peaks.sum() * confidence.shape[-1]).clamp_min(1))
        bond_probability = fragment["local_edge_prob"].detach().float()[..., 1:].sum(-1)
        fragment_bond_probability = (
            (bond_probability * valid_peaks[:, :, None, None]).sum()
            / (valid_peaks.sum() * bond_probability.shape[-1] * bond_probability.shape[-2]).clamp_min(1)
        )
        fragment_support = ((fragment["edge_support"].detach().squeeze(-1) * node_pair_mask).sum()
                            / node_pair_mask.sum().clamp_min(1))
        fragment_negative_support = (
            fragment.get("edge_negative_support", torch.zeros_like(fragment["edge_support"]))
            .detach().squeeze(-1).mul(node_pair_mask).sum()
            / node_pair_mask.sum().clamp_min(1)
        )
        fragment_coverage_support = (
            fragment.get("edge_coverage_support", fragment["edge_support"])
            .detach().squeeze(-1).mul(node_pair_mask).sum()
            / node_pair_mask.sum().clamp_min(1)
        )
        mapping_collision_mass = fragment.get(
            "mapping_collision_mass", mapping_collision_mass
        ).detach()
        mapping_unmatched_fraction = fragment.get(
            "mapping_unmatched_fraction", mapping_unmatched_fraction
        ).detach()
        mapping_unassigned_fraction = fragment.get(
            "mapping_unassigned_fraction", mapping_unassigned_fraction
        ).detach()
    return total, {
        "L_base": base_loss.detach(),
        "L_diff": loss_diffusion.detach(),
        "L_diff_bond": bond_loss.detach(),
        "L_diff_none": no_bond_loss.detach(),
        "bond_presence_precision": (true_positive / predicted_count.clamp(min=1)).float(),
        "bond_presence_recall": (true_positive / true_count.clamp(min=1)).float(),
        "bond_type_accuracy": (class_correct / true_count.clamp(min=1)).float(),
        "true_bonds_per_molecule": (true_count / batch_size).float(),
        "pred_bonds_per_molecule": (predicted_count / batch_size).float(),
        "expected_bonds_per_molecule": expected_bonds.detach(),
        "L_relation": loss_relation.detach(),
        "L_fragment_raw": out.get(
            "fragment_relation_loss", loss_diffusion * 0
        ).detach(),
        "L_fragment_local": local_fragment_loss.detach(),
        "L_fragment_graph": out.get("fragment_graph_loss", loss_diffusion * 0).detach(),
        "L_fragment_confidence": out.get("fragment_confidence_loss", loss_diffusion * 0).detach(),
        "L_fragment_membership": out.get("fragment_membership_loss", loss_diffusion * 0).detach(),
        "L_fragment_descriptor": out.get("fragment_descriptor_loss", loss_diffusion * 0).detach(),
        "L_fragment_local_bond": out.get("fragment_local_bond_component_loss", loss_diffusion * 0).detach(),
        "L_fragment_local_bond_presence": out.get("fragment_local_bond_presence_loss", loss_diffusion * 0).detach(),
        "L_fragment_local_bond_type": out.get("fragment_local_bond_type_loss", loss_diffusion * 0).detach(),
        "L_fragment_local_atom_type": out.get("fragment_local_atom_type_component_loss", loss_diffusion * 0).detach(),
        "L_fragment_local_active": out.get("fragment_local_active_component_loss", loss_diffusion * 0).detach(),
        "L_fragment_formula": out.get("fragment_formula_component_loss", loss_diffusion * 0).detach(),
        "L_fragment_mass": out.get("fragment_mass_component_loss", loss_diffusion * 0).detach(),
        "L_fragment_boundary": out.get("fragment_boundary_component_loss", loss_diffusion * 0).detach(),
        "L_fragment_relation_component": out.get("fragment_relation_component_loss", loss_diffusion * 0).detach(),
        "fragment_supervised_spectra_per_sample": out.get("fragment_supervised_spectra", loss_diffusion * 0).detach(),
        "fragment_supervised_peaks_per_sample": out.get("fragment_supervised_peaks", loss_diffusion * 0).detach(),
        "fragment_supervised_mappings_per_sample": out.get("fragment_supervised_mappings", loss_diffusion * 0).detach(),
        "fragment_candidate_relation_pairs": out.get("fragment_candidate_relation_pairs", loss_diffusion * 0).detach(),
        "fragment_candidate_relation_observations": out.get("fragment_candidate_relation_observations", loss_diffusion * 0).detach(),
        "L_fragment_projection": projection_loss.detach(),
        "L_relation_consistency_weight": out.get(
            "fragment_relation_consistency_weight", loss_diffusion * 0
        ).detach(),
        "L_correction_focus": focus_loss.detach(),
        "correction_focus_pairs": focus_pairs.detach(),
        "L_correction_no_harm": no_harm_loss.detach(),
        "correction_no_harm_pairs": no_harm_pairs.detach(),
        "L_global_topology": loss_global_topology.detach(),
        "L_base_kl": loss_base_kl.detach(),
        "L_attn_align": loss_attn_align.detach(),
        "L_partition": (loss_partition.detach() if "loss_partition" in locals() else loss_diffusion * 0),
        "L_mapping": out.get("fragment_mapping_loss", loss_diffusion * 0).detach(),
        "L_fragment_peak_presence": out.get(
            "fragment_peak_presence_loss", loss_diffusion * 0
        ).detach(),
        "L_projection_presence": out.get("projection_presence_loss", loss_diffusion * 0).detach(),
        "L_projection_type": out.get("projection_type_loss", loss_diffusion * 0).detach(),
        "L_projection_ranking": out.get(
            "projection_ranking_loss", loss_diffusion * 0
        ).detach(),
        "projection_presence_precision": out.get("projection_presence_precision", loss_diffusion * 0).detach(),
        "projection_presence_recall": out.get("projection_presence_recall", loss_diffusion * 0).detach(),
        "projection_presence_brier": out.get("projection_presence_brier", loss_diffusion * 0).detach(),
        "projection_pair_coverage": out.get("projection_pair_coverage", loss_diffusion * 0).detach(),
        "projection_annotation_coverage": out.get(
            "projection_annotation_coverage", loss_diffusion * 0
        ).detach(),
        "projection_type_accuracy": out.get("projection_type_accuracy", loss_diffusion * 0).detach(),
        "fragment_valid_confidence": fragment_confidence,
        "fragment_local_bond_probability": fragment_bond_probability,
        "fragment_support_per_pair": fragment_support,
        "fragment_negative_support_per_pair": fragment_negative_support,
        "fragment_coverage_support_per_pair": fragment_coverage_support,
        "mapping_collision_mass": mapping_collision_mass,
        "mapping_unmatched_fraction": mapping_unmatched_fraction,
        "mapping_unassigned_fraction": mapping_unassigned_fraction,
        "correction_trust_scale_mean": out[
            "correction_trust_scale"
        ].detach().float().mean(),
        "correction_trust_scale_min": out[
            "correction_trust_scale"
        ].detach().float().amin(),
        "correction_trust_scale_max": out[
            "correction_trust_scale"
        ].detach().float().amax(),
        "L_total": total.detach(),
    }


def diagnose_nonfinite_backward(model, batch, noisy_edges, t, cfg, rank: int) -> None:
    """Replay a failed batch locally to locate its first invalid gradient op.

    A separate model copy avoids DDP reducer hooks and never changes the
    optimizer or the live model. This runs only immediately before failure.
    """
    local_model = copy.deepcopy(model.module if isinstance(model, DistributedDataParallel) else model)
    local_model.train()
    for branch in ("diffusion", "fragment", "combined"):
        local_model.zero_grad(set_to_none=True)
        linear_trace: dict[str, dict[str, float]] = {}
        handles = []
        for name, layer in local_model.named_modules():
            if not (name.startswith("backbone.layers.") and name.endswith(".out")
                    and isinstance(layer, torch.nn.Linear)):
                continue

            def capture_linear(module, inputs, output, *, layer_name=name):
                trace = linear_trace.setdefault(layer_name, {})
                trace["input_max"] = inputs[0].detach().abs().max().item()
                trace["weight_max"] = module.weight.detach().abs().max().item()
                if output.requires_grad:
                    output.register_hook(
                        lambda grad, entry=trace: entry.update(
                            upstream_grad_max=grad.detach().abs().max().item()
                        )
                    )

            handles.append(layer.register_forward_hook(capture_linear))
        try:
            with torch.autograd.detect_anomaly(check_nan=True):
                out = local_model(
                    X=batch["X"], E=noisy_edges, S=batch["S"],
                    peak_mask=batch["peak_mask"], node_mask=batch["node_mask"],
                    t=t, conditions=batch.get("conditions"), supervision=batch,
                )
                if branch == "diffusion":
                    valid_pairs = pair_mask(batch["node_mask"])
                    nll = -(batch["A"] * torch.log(out["guided_probs"].float() + EPS)).sum(-1)
                    branch_loss = (nll * valid_pairs).sum() / valid_pairs.sum().clamp(min=1)
                elif branch == "fragment":
                    branch_loss = out["fragment_relation_loss"]
                else:
                    branch_loss, _ = compute_losses(
                        out, batch, cfg, training=True, t_normalized=t
                    )
                branch_loss.backward()
            named_grads = [
                (name, parameter.grad) for name, parameter in local_model.named_parameters()
                if parameter.grad is not None
            ]
            bad_names = [
                name for name, grad in named_grads if not torch.isfinite(grad).all().item()
            ]
            max_abs_grad = max(
                (grad.detach().abs().max().item() for _, grad in named_grads),
                default=0.0,
            )
            print(
                f"[rank{rank}] FP32 本卡 {branch} 反传: "
                f"loss={branch_loss.detach().item():.6g}, "
                f"max_abs_grad={max_abs_grad:.6g}, "
                f"非有限梯度参数={bad_names[:12]}",
                flush=True,
            )
        except RuntimeError as exc:
            # detect_anomaly prints the offending forward stack to stderr.
            print(f"[rank{rank}] FP32 {branch} 异常运算: {exc}", flush=True)
        finally:
            for handle in handles:
                handle.remove()
            print(
                f"[rank{rank}] FP32 {branch} backbone attention out 幅度: {linear_trace}",
                flush=True,
            )


def _initialize_data_loader_worker(_worker_id: int) -> None:
    """Avoid each CPU loader process creating a large intra-op thread pool."""
    torch.set_num_threads(1)


def _sync_joined_optimizer_state(optimizer, device: torch.device, local_steps: int) -> None:
    """Keep AdamW state aligned after DDP ranks process uneven stream lengths."""
    local_count = torch.tensor([local_steps], dtype=torch.long, device=device)
    step_counts = [torch.zeros_like(local_count) for _ in range(dist.get_world_size())]
    dist.all_gather(step_counts, local_count)
    counts = [int(value.item()) for value in step_counts]
    source_rank = max(range(len(counts)), key=lambda rank: (counts[rank], -rank))
    if counts[source_rank] == 0:
        return

    params = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if not params:
        return

    total_numel = sum(parameter.numel() for parameter in params)
    if dist.get_rank() == source_rank:
        states = [optimizer.state.get(parameter, {}) for parameter in params]
        if any("exp_avg" not in state or "exp_avg_sq" not in state for state in states):
            raise RuntimeError("无法同步 AdamW 状态：活跃 rank 缺少参数动量")
        step_values = {int(state["step"].item()) for state in states}
        if len(step_values) != 1:
            raise RuntimeError("AdamW 参数步数不一致，无法安全同步流式 DDP 状态")
        step_value = next(iter(step_values))
        flat_avg = torch.cat([state["exp_avg"].reshape(-1) for state in states])
        flat_avg_sq = torch.cat([state["exp_avg_sq"].reshape(-1) for state in states])
    else:
        step_value = 0
        flat_avg = torch.empty(total_numel, dtype=params[0].dtype, device=device)
        flat_avg_sq = torch.empty_like(flat_avg)

    step_tensor = torch.tensor([step_value], dtype=torch.long, device=device)
    dist.broadcast(step_tensor, src=source_rank)
    dist.broadcast(flat_avg, src=source_rank)
    dist.broadcast(flat_avg_sq, src=source_rank)

    offset = 0
    for parameter in params:
        state = optimizer.state[parameter]
        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(parameter)
            state["exp_avg_sq"] = torch.zeros_like(parameter)
        size = parameter.numel()
        state["exp_avg"].copy_(flat_avg[offset:offset + size].view_as(parameter))
        state["exp_avg_sq"].copy_(flat_avg_sq[offset:offset + size].view_as(parameter))
        is_fused = any(bool(g.get("fused", False)) for g in optimizer.param_groups)
        state["step"] = torch.tensor(
            float(step_tensor.item()),
            dtype=torch.float32,
            device=(device if is_fused else None),
        )
        offset += size


def learning_rate_for_step(
    base_lr: float,
    step: int,
    warmup_steps: int,
    total_steps: int = 0,
    schedule: str = "constant",
    min_lr_ratio: float = 0.05,
) -> float:
    """Linear warmup in optimizer updates, followed by constant or cosine decay."""
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * min(1.0, max(1, step) / warmup_steps)
    if schedule == "cosine" and total_steps > warmup_steps:
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
    return base_lr


class ModelEMA:
    """Lightweight EMA tracking only trainable parameters (zero frozen-backbone overhead)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        d = self.decay
        shadows: list[torch.Tensor] = []
        params: list[torch.Tensor] = []
        for name, param in raw_model.named_parameters():
            shadow = self.shadow.get(name)
            if shadow is not None:
                shadows.append(shadow)
                params.append(param.detach().float())
        if shadows:
            torch._foreach_mul_(shadows, d)
            torch._foreach_add_(shadows, params, alpha=1.0 - d)

    @contextmanager
    def apply_to(self, model: torch.nn.Module):
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in raw_model.named_parameters():
                shadow = self.shadow.get(name)
                if shadow is not None:
                    backup[name] = param.detach().clone()
                    param.copy_(shadow.to(dtype=param.dtype, device=param.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in raw_model.named_parameters():
                    orig = backup.get(name)
                    if orig is not None:
                        param.copy_(orig)


def apply_targeted_structural_defects(
    clean_edges: torch.Tensor,
    noisy_edges: torch.Tensor,
    t_int: torch.Tensor,
    node_mask: torch.Tensor,
    prob: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% vectorized GPU structural-defect augmentation for corrector_train.

    On a `prob` fraction of molecules, replaces E_t with a low-noise clean graph
    perturbed by one of three realistic decoding defects so the corrector learns
    exact repair via pure supervised CE to clean E_0:
      - 50%: Broken aromatic ring (1-2 aromatic bonds -> none/single/double)
      - 25%: Stray non-ring aromatic bond (1-2 non-arom edges at arom_deg==0 -> arom)
      - 25%: +-1 bond-order formula error (single <-> double)
    """
    bs, n, _, de = clean_edges.shape
    if prob <= 0.0 or de < 5 or n < 2:
        return noisy_edges, t_int
    device = clean_edges.device
    defect_mask = torch.rand(bs, device=device) < float(prob)
    if not defect_mask.any():
        return noisy_edges, t_int

    upper = torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1).unsqueeze(0)
    valid_upper = (node_mask[:, :, None] & node_mask[:, None, :]) & upper
    gt_cls = clean_edges.argmax(dim=-1)  # (B, N, N)
    corrupted = gt_cls.clone()

    r = torch.rand(bs, device=device)
    m_break_arom = defect_mask & (r < 0.50)
    m_stray_arom = defect_mask & (r >= 0.50) & (r < 0.75)
    m_order_shift = defect_mask & (r >= 0.75)

    applied = torch.zeros(bs, device=device, dtype=torch.bool)

    # Type A: Break 1-2 aromatic bonds -> {0=none, 1=single, 2=double}
    elig_a = valid_upper & (gt_cls == 4) & m_break_arom[:, None, None]
    if elig_a.any():
        scores_a = torch.rand(bs, n, n, device=device).masked_fill(~elig_a, -1.0)
        k_a = min(2, n * n)
        vals_a, idx_a = scores_a.reshape(bs, -1).topk(k_a, dim=-1)
        # Randomly keep 1 or 2 edges per molecule
        keep_second = (torch.rand(bs, 1, device=device) < 0.5)
        slot_ok = torch.ones((bs, k_a), device=device, dtype=torch.bool)
        if k_a > 1:
            slot_ok[:, 1:2] = keep_second
        hit_a = (vals_a > 0) & slot_ok
        new_cls_a = torch.randint(0, 3, (bs, k_a), device=device)  # 0, 1, or 2
        flat_corr = corrupted.reshape(bs, -1)
        cur_vals = flat_corr.gather(1, idx_a)
        flat_corr.scatter_(1, idx_a, torch.where(hit_a, new_cls_a, cur_vals))
        applied |= hit_a.any(dim=-1)

    # Type B: Stray non-ring aromatic bond at endpoints with 0 aromatic neighbors
    arom_deg = ((gt_cls == 4) & (node_mask[:, :, None] & node_mask[:, None, :])).sum(dim=-1)
    zero_arom_ends = (arom_deg[:, :, None] == 0) & (arom_deg[:, None, :] == 0)
    elig_b = valid_upper & (gt_cls != 4) & (gt_cls > 0) & zero_arom_ends & m_stray_arom[:, None, None]
    if elig_b.any():
        scores_b = torch.rand(bs, n, n, device=device).masked_fill(~elig_b, -1.0)
        k_b = min(2, n * n)
        vals_b, idx_b = scores_b.reshape(bs, -1).topk(k_b, dim=-1)
        hit_b = vals_b > 0
        flat_corr = corrupted.reshape(bs, -1)
        cur_vals = flat_corr.gather(1, idx_b)
        flat_corr.scatter_(1, idx_b, torch.where(hit_b, torch.full_like(cur_vals, 4), cur_vals))
        applied |= hit_b.any(dim=-1)

    # Type C: +-1 bond-order defect (single <-> double)
    elig_c = valid_upper & ((gt_cls == 1) | (gt_cls == 2)) & m_order_shift[:, None, None]
    if elig_c.any():
        scores_c = torch.rand(bs, n, n, device=device).masked_fill(~elig_c, -1.0)
        vals_c, idx_c = scores_c.reshape(bs, -1).topk(1, dim=-1)
        hit_c = vals_c > 0
        flat_corr = corrupted.reshape(bs, -1)
        cur_vals = flat_corr.gather(1, idx_c)
        flipped = torch.where(cur_vals == 1, torch.full_like(cur_vals, 2), torch.full_like(cur_vals, 1))
        flat_corr.scatter_(1, idx_c, torch.where(hit_c, flipped, cur_vals))
        applied |= hit_c.any(dim=-1)

    if not applied.any():
        return noisy_edges, t_int

    # Symmetrize corrupted upper triangle -> full graph one-hot
    upper_vals = torch.triu(corrupted, diagonal=1)
    sym_cls = upper_vals + upper_vals.transpose(1, 2)
    defect_onehot = F.one_hot(sym_cls, num_classes=de).to(dtype=noisy_edges.dtype)
    out_edges = torch.where(applied[:, None, None, None], defect_onehot, noisy_edges)
    low_t = torch.randint(1, 21, (bs,), device=device)
    out_t = torch.where(applied, low_t, t_int)
    return out_edges, out_t


def run_epoch(
    model,
    loader,
    schedule,
    transition,
    optimizer,
    device,
    cfg,
    training: bool,
    rank: int = 0,
    distributed: bool = False,
    uneven_inputs: bool = False,
    description: str = "",
    progress_total: int | None = None,
    initial_batch: int = 0,
    step_callback=None,
    max_batches: int | None = None,
    precision_state: dict | None = None,
    global_step_start: int = 0,
    warmup_steps: int = 0,
    total_lr_steps: int = 0,
    lr_schedule: str = "constant",
    min_lr_ratio: float = 0.05,
    ema: ModelEMA | None = None,
    profile_steps: int = 0,
    profile_summary_path: str | None = None,
    python_profile_steps: int = 0,
    python_profile_summary_path: str | None = None,
    base_ref_model: nn.Module | None = None,
    grad_accum_steps: int = 1,
):
    """Run one epoch with concise output and globally reduced loss summaries."""
    if max_batches is not None:
        progress_total = min(progress_total, max_batches) if progress_total is not None else max_batches
    model.train(training)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sums: dict[str, torch.Tensor] = {}
    sample_count = 0
    batch_count = 0
    update_count = 0
    accum_counter = 0
    grad_accum_steps = max(1, int(grad_accum_steps))
    fp32_retries = 0
    fp32_batches = 0
    if precision_state is None:
        precision_state = {"force_fp32": False, "bf16_failure_count": 0}
    amp_enabled = bool(cfg.train.get("amp", True)) and device.type == "cuda"
    amp_dtype_name = str(cfg.train.get("amp_dtype", "bfloat16")).lower()
    amp_dtype = torch.float16 if amp_dtype_name == "float16" else torch.bfloat16
    max_grad_norm = float(cfg.train.get("grad_clip", 1.0))
    profile_active = training and profile_steps > 0
    profile_regions: dict[str, dict[str, float]] = {}
    python_profiler = cProfile.Profile() if training and python_profile_steps > 0 else None
    python_profile_completed = 0

    @contextmanager
    def timed_profile_region(name: str, synchronize_cuda: bool = True):
        use_cuda_timing = synchronize_cuda and device.type == "cuda"
        if use_cuda_timing:
            torch.cuda.synchronize(device)
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
        wall_start = time.perf_counter()
        try:
            yield
        finally:
            cuda_seconds = 0.0
            if use_cuda_timing:
                event_end.record()
                torch.cuda.synchronize(device)
                cuda_seconds = event_start.elapsed_time(event_end) / 1000.0
            elapsed = time.perf_counter() - wall_start
            totals = profile_regions.setdefault(
                name, {"calls": 0.0, "wall_seconds": 0.0, "cuda_seconds": 0.0}
            )
            totals["calls"] += 1
            totals["wall_seconds"] += elapsed
            totals["cuda_seconds"] += cuda_seconds

    def profile_region(name: str, synchronize_cuda: bool = True):
        if not profile_active:
            return nullcontext()
        return timed_profile_region(name, synchronize_cuda)

    def write_profile_summary() -> None:
        if not profile_summary_path:
            return
        summary = {
            "profile_steps_requested": profile_steps,
            "profile_steps_completed": min(batch_count, profile_steps),
            "rank": rank,
            "device": str(device),
            "regions": profile_regions,
            "timing_note": "CUDA regions are synchronized for measurement; this diagnostic intentionally perturbs timing and is not a throughput benchmark.",
        }
        path = Path(profile_summary_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def process_batch(batch):
        nonlocal sample_count, batch_count, update_count, accum_counter, fp32_retries, fp32_batches
        with profile_region("batch_to_device"):
            batch = {
                key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            batch["conditions"] = {k: v.to(device) for k, v in batch.get("conditions", {}).items()}

        with profile_region("augment_and_noise"):
            if training:
                permutation, new_to_old = random_atom_permutation(
                    batch["node_mask"], batch.get("num_atoms")
                )
                batch = apply_permutation(batch, permutation, new_to_old)
                if accum_counter == 0:
                    optimizer.zero_grad(set_to_none=True)

            bs = batch["X"].shape[0]
            T = int(cfg.model.timesteps)
            stage_max_t = T
            stage_name = str(cfg.train.get("training_stage", "legacy"))
            if stage_name == "fragment_pretrain":
                pretrain_max_t = int(cfg.model.get("fragment_pretrain_max_t", T))
                if 1 <= pretrain_max_t < T:
                    stage_max_t = pretrain_max_t
            elif stage_name == "corrector_train":
                corrector_max_t = int(cfg.model.get("corrector_train_max_t", T))
                if 1 <= corrector_max_t < T:
                    stage_max_t = corrector_max_t
            elif stage_name == "fragment_guided_train":
                fg_max_t_int = int(cfg.model.get("fragment_guided_train_max_t", T))
                if 1 <= fg_max_t_int < T:
                    stage_max_t = fg_max_t_int
            t_int = torch.randint(1, stage_max_t + 1, (bs,), device=device)  # 离散步 t ∈ [1, stage_max_t]
            if training and stage_name in ("backbone_adapt", "fragment_guided_train"):
                mid_t_prob = float(cfg.model.get("backbone_adapt_mid_t_prob", 0.0))
                if mid_t_prob > 0.0:
                    lo_t = max(1, int(round(0.10 * T)))
                    hi_t = min(stage_max_t, int(round(0.70 * T)))
                    if hi_t > lo_t:
                        mid_mask = torch.rand(bs, device=device) < mid_t_prob
                        mid_t = torch.randint(lo_t, hi_t + 1, (bs,), device=device)
                        t_int = torch.where(mid_mask, mid_t, t_int)
            t = t_int.float() / T  # 归一化时间，供模型 PE/λ 使用
            alpha_bar_t = schedule.get_alpha_bar_int(t_int)
            E_t = apply_noise(batch["A"], alpha_bar_t, transition, batch["node_mask"])
            if training and stage_name == "fragment_guided_train":
                fg_rollout_p = float(cfg.model.get("fragment_guided_self_rollout_prob", 0.0))
                if fg_rollout_p > 0.0:
                    fg_rollout_steps = max(1, int(cfg.model.get("fragment_guided_self_rollout_steps", 1)))
                    fg_rollout_delta = max(1, int(cfg.model.get("fragment_guided_self_rollout_delta", 5)))
                    fg_rollout_max_t_cfg = int(cfg.model.get("fragment_guided_self_rollout_max_t", 0))
                    max_valid_t = T - fg_rollout_steps * fg_rollout_delta
                    if fg_rollout_max_t_cfg > 0:
                        max_valid_t = min(max_valid_t, fg_rollout_max_t_cfg)
                    min_valid_t = 30 if fg_rollout_steps > 1 else 20
                    roll_mask = (
                        (torch.rand(bs, device=device) < fg_rollout_p)
                        & (t_int >= min_valid_t)
                        & (t_int <= max_valid_t)
                    )
                    if roll_mask.any():
                        raw_m = model.module if isinstance(model, DistributedDataParallel) else model
                        sub_idx = roll_mask.nonzero(as_tuple=True)[0]
                        sub_x = batch["X"].index_select(0, sub_idx)
                        sub_a = batch["A"].index_select(0, sub_idx)
                        sub_s = batch["S"].index_select(0, sub_idx)
                        sub_pm = batch["peak_mask"].index_select(0, sub_idx)
                        sub_nm = batch["node_mask"].index_select(0, sub_idx)
                        sub_cond = {
                            k: v.index_select(0, sub_idx) if torch.is_tensor(v) else v
                            for k, v in batch.get("conditions", {}).items()
                        }
                        t_sub = t_int.index_select(0, sub_idx)
                        t_cur = t_sub + fg_rollout_steps * fg_rollout_delta
                        ab_cur = schedule.get_alpha_bar_int(t_cur)
                        use_amp_sub = amp_enabled and not precision_state["force_fp32"]
                        sub_autocast = (
                            torch.autocast(device_type="cuda", dtype=amp_dtype)
                            if use_amp_sub else nullcontext()
                        )
                        with torch.no_grad():
                            e_cur = apply_noise(sub_a, ab_cur, transition, sub_nm)
                            with sub_autocast:
                                enc_sub = raw_m.encode_condition(
                                    sub_x, sub_s, sub_pm, sub_nm, sub_cond,
                                    skip_fragment_encoder=True,
                                )
                            for _step_i in range(fg_rollout_steps):
                                t_nxt = t_cur - fg_rollout_delta
                                ab_nxt = schedule.get_alpha_bar_int(t_nxt)
                                beta_step = (1.0 - (ab_cur / ab_nxt.clamp_min(1e-8))).clamp(1e-6, 0.9999)
                                with sub_autocast:
                                    _, _, logits_cur = raw_m.backbone(
                                        sub_x, e_cur, sub_nm, t_cur.float() / T,
                                        global_cond=enc_sub["g_S"],
                                        spectrum_peaks=enc_sub["h_k"],
                                        spectrum_peak_mask=enc_sub["peak_mask"],
                                    )
                                p0_cur = F.softmax(logits_cur.float(), dim=-1)
                                q_step = transition.get_Qt(beta_step)
                                q_nxt_bar = transition.get_Qt_bar(ab_nxt)
                                q_cur_bar = transition.get_Qt_bar(ab_cur)
                                p_prev = reverse_posterior_given_clean(
                                    p0_cur, e_cur, q_step, q_nxt_bar, q_cur_bar
                                )
                                e_cur = sample_edges_from_distribution(p_prev, sub_nm)
                                t_cur = t_nxt
                                ab_cur = ab_nxt
                            e_hat_t = e_cur
                        E_t = E_t.clone()
                        E_t[sub_idx] = e_hat_t.to(dtype=E_t.dtype)
            if training and stage_name == "corrector_train":
                defect_prob = float(cfg.model.get("corrector_defect_aug_prob", 0.0))
                if defect_prob > 0.0:
                    E_t, t_int = apply_targeted_structural_defects(
                        batch["A"], E_t, t_int, batch["node_mask"], defect_prob
                    )
                    t = t_int.float() / T
                neural_repair_prob = float(cfg.model.get("corrector_neural_repair_prob", 0.0))
                if neural_repair_prob > 0.0:
                    E_t, t = apply_three_in_one_neural_repair_corruption(
                        batch["A"], E_t, t, batch["node_mask"], neural_repair_prob
                    )
                self_refine_prob = float(cfg.model.get("corrector_self_refine_prob", 0.0))
                if self_refine_prob > 0.0:
                    refine_mask = torch.rand(bs, device=device) < self_refine_prob
                    if refine_mask.any():
                        raw_m = model.module if isinstance(model, DistributedDataParallel) else model
                        sub_idx = refine_mask.nonzero(as_tuple=True)[0]
                        sub_bs = int(sub_idx.numel())
                        sub_x = batch["X"].index_select(0, sub_idx)
                        sub_a = batch["A"].index_select(0, sub_idx)
                        sub_s = batch["S"].index_select(0, sub_idx)
                        sub_pm = batch["peak_mask"].index_select(0, sub_idx)
                        sub_nm = batch["node_mask"].index_select(0, sub_idx)
                        sub_cond = {
                            k: v.index_select(0, sub_idx) if torch.is_tensor(v) else v
                            for k, v in batch.get("conditions", {}).items()
                        }
                        use_amp_sub = amp_enabled and not precision_state["force_fp32"]
                        sub_autocast = (
                            torch.autocast(device_type="cuda", dtype=amp_dtype)
                            if use_amp_sub else nullcontext()
                        )
                        with torch.no_grad():
                            t1_int = torch.ones(sub_bs, dtype=torch.long, device=device)
                            e_t1 = apply_noise(sub_a, schedule.get_alpha_bar_int(t1_int), transition, sub_nm)
                            with sub_autocast:
                                enc_sub = raw_m.encode_condition(sub_x, sub_s, sub_pm, sub_nm, sub_cond)
                                out_sub = raw_m.denoise(sub_x, e_t1, sub_nm, t1_int.float() / T, enc_sub)
                            p_base = out_sub["base_probs"].float().clamp_min(1e-12)
                            p_base = p_base / p_base.sum(dim=-1, keepdim=True)
                            n_sub = sub_x.shape[1]
                            de_sub = p_base.shape[-1]
                            u_rand = torch.rand(sub_bs, n_sub, n_sub, device=device)
                            s_cls = (u_rand.unsqueeze(-1) > p_base.cumsum(dim=-1)).sum(dim=-1).clamp_max(de_sub - 1)
                            pm_2d = (sub_nm[:, :, None] & sub_nm[:, None, :]) & ~torch.eye(n_sub, device=device, dtype=torch.bool).unsqueeze(0)
                            s_cls = torch.where(pm_2d, s_cls, torch.zeros_like(s_cls))
                            s_up = torch.triu(s_cls, diagonal=1)
                            s_sym = s_up + s_up.transpose(1, 2)
                            e_hat_0 = F.one_hot(s_sym, num_classes=de_sub).to(dtype=E_t.dtype)
                        E_t = E_t.clone()
                        t = t.clone()
                        E_t[sub_idx] = e_hat_0
                        t[sub_idx] = 0.0

            sc_prev_E = None
            sc_prev_t = None
            sc_mask = None
            if (
                bool(cfg.model.get("fragment_guided_self_cond_enabled", False))
                and stage_name in ("fragment_guided_train", "corrector_train")
            ):
                sc_prob = (
                    float(cfg.model.get("fragment_guided_self_cond_prob", 0.5))
                    if training
                    else 1.0
                )
                if sc_prob > 0.0:
                    sc_mask = (torch.rand(bs, device=device) < sc_prob) & (t_int < T)
                    if training and bs >= 2 and (t_int < T).any():
                        valid_sc = (t_int < T).nonzero(as_tuple=True)[0]
                        sc_mask[valid_sc[0]] = True
                        if valid_sc.numel() >= 2:
                            sc_mask[valid_sc[-1]] = False
                    if sc_mask.any():
                        t_prev_int = (t_int + 1).clamp_max(T)
                        sc_prev_t = t_prev_int.float() / T
                        beta_next = schedule.get_beta_int(t_prev_int)
                        Qt_next = transition.get_Qt(beta_next)
                        p_next = torch.einsum(
                            "bijd,bde->bije", E_t.float(), Qt_next.float()
                        )
                        sc_prev_E = sample_edges_from_distribution(
                            p_next, batch["node_mask"]
                        ).to(dtype=E_t.dtype)

        def forward_loss(use_amp: bool):
            autocast = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if use_amp else nullcontext()
            )
            with torch.set_grad_enabled(training):
                with autocast:
                    out = model(
                        X=batch["X"], E=E_t, S=batch["S"],
                        peak_mask=batch["peak_mask"], node_mask=batch["node_mask"],
                        t=t, conditions=batch.get("conditions"),
                        supervision=batch if training or "candidate_mappings" in batch else None,
                        self_cond_prev_E=sc_prev_E,
                        self_cond_prev_t=sc_prev_t,
                        self_cond_mask=sc_mask,
                    )
                if training and base_ref_model is not None:
                    with torch.no_grad():
                        with autocast:
                            ref_enc = base_ref_model.encode_condition(
                                batch["X"], batch["S"], batch["peak_mask"],
                                batch["node_mask"], batch.get("conditions"),
                            )
                            ref_out = base_ref_model.denoise(
                                batch["X"], E_t, batch["node_mask"], t, ref_enc
                            )
                        out["_ref_base_probs"] = ref_out["base_probs"].detach()
                return compute_losses(
                    out, batch, cfg, training=training, t_normalized=t
                )

        use_amp = amp_enabled and not precision_state["force_fp32"]
        with profile_region("model_forward_and_losses"):
            loss, losses = forward_loss(use_amp)
        if training:
            if not use_amp and amp_enabled:
                fp32_batches += 1
            with torch.set_grad_enabled(True):
                if os.environ.get("DIAG_AUTOGRAD_TOTAL") == "1":
                    # Diagnose a single combined backward without ever updating
                    # parameters. This is opt-in and leaves normal training intact.
                    with torch.autograd.detect_anomaly(check_nan=True):
                        loss.backward()
                    invalid_grad_names = [
                        name for name, parameter in model.named_parameters()
                        if parameter.grad is not None
                        and not torch.isfinite(parameter.grad).all()
                    ]
                    print(
                        "DIAG_AUTOGRAD_TOTAL_NONFINITE_GRADS="
                        f"{invalid_grad_names}",
                        flush=True,
                    )
                    raise RuntimeError(
                        "DIAG_AUTOGRAD_TOTAL completed; optimizer update intentionally skipped"
                    )
                if grad_accum_steps > 1:
                    should_step = (accum_counter + 1) >= grad_accum_steps
                    sync_ctx = (
                        model.no_sync()
                        if (distributed and isinstance(model, DistributedDataParallel) and not should_step)
                        else nullcontext()
                    )
                    with sync_ctx:
                        with profile_region("backward"):
                            (loss / float(grad_accum_steps)).backward()
                    accum_counter += 1
                    if should_step:
                        with profile_region("gradient_check_and_clip"):
                            named_grads = [
                                (name, param.grad) for name, param in model.named_parameters()
                                if param.grad is not None
                            ]
                            if not named_grads:
                                raise RuntimeError("当前训练批次没有任何可训练参数梯度")
                            flat_grad = torch.cat([
                                grad.detach().reshape(-1) for _, grad in named_grads
                            ])
                            gradients_finite = torch.isfinite(flat_grad).all()
                            grad_norm = torch.linalg.vector_norm(flat_grad.double(), ord=2)
                            checks_passed = torch.stack((
                                torch.isfinite(loss.detach()),
                                gradients_finite,
                                torch.isfinite(grad_norm),
                            )).all().item()
                            if not checks_passed:
                                optimizer.zero_grad(set_to_none=True)
                                accum_counter = 0
                                fp32_retries += 1
                            else:
                                clip_scale = (max_grad_norm / (grad_norm + 1e-6)).clamp(max=1.0)
                                for _, grad in named_grads:
                                    grad.mul_(clip_scale.to(dtype=grad.dtype))
                                if warmup_steps or lr_schedule == "cosine":
                                    lr = learning_rate_for_step(
                                        float(cfg.train.lr), global_step_start + update_count + 1,
                                        warmup_steps,
                                        total_steps=total_lr_steps,
                                        schedule=lr_schedule,
                                        min_lr_ratio=min_lr_ratio,
                                    )
                                    for group in optimizer.param_groups:
                                        group["lr"] = lr * float(group.get("lr_scale", 1.0))
                        if checks_passed:
                            with profile_region("optimizer_step"):
                                optimizer.step()
                                if ema is not None:
                                    ema.update(model)
                            update_count += 1
                            accum_counter = 0
                else:
                    for attempt in range(2 if use_amp else 1):
                        if attempt:
                            optimizer.zero_grad(set_to_none=True)
                            loss, losses = forward_loss(False)
                        with profile_region("backward"):
                            loss.backward()
                        with profile_region("gradient_check_and_clip"):
                            named_grads = [
                                (name, param.grad) for name, param in model.named_parameters()
                                if param.grad is not None
                            ]
                            if not named_grads:
                                raise RuntimeError("当前训练批次没有任何可训练参数梯度")
                            # DDP has reduced gradients by this point, so every active
                            # rank makes the same retry decision and cannot deadlock.
                            flat_grad = torch.cat([
                                grad.detach().reshape(-1) for _, grad in named_grads
                            ])
                            gradients_finite = torch.isfinite(flat_grad).all()
                            # Keep the same FP64 norm and finite checks, but combine
                            # their scalar results so CUDA synchronizes only once.
                            grad_norm = torch.linalg.vector_norm(flat_grad.double(), ord=2)
                            checks_passed = torch.stack((
                                torch.isfinite(loss.detach()),
                                gradients_finite,
                                torch.isfinite(grad_norm),
                            )).all().item()
                            if checks_passed:
                                clip_scale = (max_grad_norm / (grad_norm + 1e-6)).clamp(max=1.0)
                                for _, grad in named_grads:
                                    grad.mul_(clip_scale.to(dtype=grad.dtype))
                                if warmup_steps or lr_schedule == "cosine":
                                    lr = learning_rate_for_step(
                                        float(cfg.train.lr), global_step_start + update_count + 1,
                                        warmup_steps,
                                        total_steps=total_lr_steps,
                                        schedule=lr_schedule,
                                        min_lr_ratio=min_lr_ratio,
                                    )
                                    for group in optimizer.param_groups:
                                        group["lr"] = lr * float(group.get("lr_scale", 1.0))
                        if checks_passed:
                            with profile_region("optimizer_step"):
                                optimizer.step()
                                if ema is not None:
                                    ema.update(model)
                            update_count += 1
                            break
                        if attempt == 0 and use_amp:
                            fp32_retries += 1
                            precision_state["bf16_failure_count"] += 1
                            if rank == 0:
                                bad_names = [
                                    name for name, grad in named_grads
                                    if not torch.isfinite(grad).all().item()
                                ]
                                tqdm.write(
                                    f"batch={initial_batch + batch_count + 1}: BF16 梯度异常，"
                                    f"L_diff={losses['L_diff'].item():.4g}, "
                                    f"L_relation={losses['L_relation'].item():.4g}, "
                                    f"异常参数={bad_names[:5]}；"
                                    "保持同一加噪样本并以 FP32 重算本批；尚未更新参数"
                                )
                            if precision_state["bf16_failure_count"] >= 2:
                                precision_state["force_fp32"] = True
                                if rank == 0:
                                    tqdm.write(
                                        "本次训练已出现两次 BF16 梯度异常；后续批次改用 FP32，"
                                        "切换状态随检查点保存"
                                    )
                            continue
                        bad_names = [
                            name for name, grad in named_grads
                            if not torch.isfinite(grad).all().item()
                        ]
                        loss_details = {
                            key: value.item() for key, value in losses.items()
                            if key in ("L_diff", "L_relation", "L_total")
                        }
                        try:
                            diagnose_nonfinite_backward(model, batch, E_t, t, cfg, rank)
                        except Exception as diagnostic_error:
                            print(
                                f"[rank{rank}] 非有限梯度诊断自身失败: {diagnostic_error!r}",
                                flush=True,
                            )
                        precision = "FP32 重算后" if use_amp else "FP32 训练时"
                        raise FloatingPointError(
                            f"batch={initial_batch + batch_count + 1}, rank={rank}: "
                            f"{precision}仍有非有限损失或梯度；参数={bad_names[:30]}, "
                            f"losses={loss_details}"
                        )

        for k, v in losses.items():
            value = v * bs
            sums[k] = sums[k] + value if k in sums else value
        sample_count += bs
        batch_count += 1

    join_context = (
        model.join()
        if training and uneven_inputs and isinstance(model, DistributedDataParallel)
        else nullcontext()
    )
    val_rng_context = (
        torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])
        if not training
        else nullcontext()
    )
    progress_bar = tqdm(
        total=progress_total,
        initial=initial_batch,
        desc=description or ("Train" if training else "Validate"),
        unit="batch",
        dynamic_ncols=True,
        disable=rank != 0,
        leave=False,
    )
    iterator = iter(loader)
    batch_index = 0
    with join_context, val_rng_context:
        if not training:
            torch.manual_seed(12345 + int(rank))
        while True:
            if profile_active:
                with profile_region("dataloader_wait", synchronize_cuda=False):
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        break
            else:
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
            if max_batches is not None and batch_index >= max_batches:
                break
            if batch_index < initial_batch:
                batch_index += 1
                continue
            if (python_profiler is not None and batch_count > 0
                    and python_profile_completed < python_profile_steps):
                python_profiler.enable()
                try:
                    process_batch(batch)
                finally:
                    python_profiler.disable()
                python_profile_completed += 1
            else:
                process_batch(batch)
            progress_bar.update(1)
            # Formatting CUDA losses for tqdm calls .item(), which synchronizes
            # the device. Progress is display-only, so update it less often and
            # only on rank 0; this does not affect model math or optimizer steps.
            if rank == 0 and batch_count % 100 == 0:
                progress_bar.set_postfix(
                    samples=sample_count,
                    diffusion=f"{(sums['L_diff'] / max(sample_count, 1)).item():.3f}",
                    fragment=f"{(sums['L_relation'] / max(sample_count, 1)).item():.3f}",
                    total=f"{(sums['L_total'] / max(sample_count, 1)).item():.3f}",
                    refresh=False,
                )
            if training and step_callback is not None:
                step_callback(batch_index + 1, batch_count)
            if profile_active and batch_count >= profile_steps:
                profile_active = False
                write_profile_summary()
            batch_index += 1
        if training and grad_accum_steps > 1 and accum_counter > 0:
            named_grads = [
                (name, param.grad) for name, param in model.named_parameters()
                if param.grad is not None
            ]
            if named_grads:
                rescale = float(grad_accum_steps) / float(accum_counter)
                for _, grad in named_grads:
                    grad.mul_(rescale)
                flat_grad = torch.cat([grad.detach().reshape(-1) for _, grad in named_grads])
                grad_norm = torch.linalg.vector_norm(flat_grad.double(), ord=2)
                if torch.isfinite(flat_grad).all().item() and torch.isfinite(grad_norm).item():
                    clip_scale = (max_grad_norm / (grad_norm + 1e-6)).clamp(max=1.0)
                    for _, grad in named_grads:
                        grad.mul_(clip_scale.to(dtype=grad.dtype))
                    if warmup_steps or lr_schedule == "cosine":
                        lr = learning_rate_for_step(
                            float(cfg.train.lr), global_step_start + update_count + 1,
                            warmup_steps,
                            total_steps=total_lr_steps,
                            schedule=lr_schedule,
                            min_lr_ratio=min_lr_ratio,
                        )
                        for group in optimizer.param_groups:
                            group["lr"] = lr * float(group.get("lr_scale", 1.0))
                    optimizer.step()
                    if ema is not None:
                        ema.update(model)
                    update_count += 1
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0
    if profile_active:
        profile_active = False
        write_profile_summary()
    progress_bar.close()

    if python_profiler is not None and python_profile_summary_path:
        stats = pstats.Stats(python_profiler)
        entries = list(stats.stats.items())

        def python_profile_rows(sort_index: int) -> list[dict]:
            selected = sorted(entries, key=lambda item: item[1][sort_index], reverse=True)[:50]
            return [
                {
                    "file": key[0],
                    "line": key[1],
                    "function": key[2],
                    "calls": int(value[1]),
                    "primitive_calls": int(value[0]),
                    "self_seconds": float(value[2]),
                    "cumulative_seconds": float(value[3]),
                }
                for key, value in selected
            ]

        summary = {
            "profile_steps_requested": python_profile_steps,
            "profile_steps_completed": python_profile_completed,
            "rank": rank,
            "device": str(device),
            "top_self_cpu": python_profile_rows(2),
            "top_cumulative_cpu": python_profile_rows(3),
            "note": "cProfile reports Python-side elapsed time, including waits at synchronizing calls; it does not report CUDA kernel time.",
        }
        path = Path(python_profile_summary_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    if training and uneven_inputs and distributed:
        _sync_joined_optimizer_state(optimizer, device, batch_count)
    if distributed and training:
        # A rank can finish its last shard early while another still trains
        # inside DDP.join(). Align the precision choice before the next epoch.
        failure_count = torch.tensor(
            precision_state["bf16_failure_count"], dtype=torch.long, device=device
        )
        dist.all_reduce(failure_count, op=dist.ReduceOp.MAX)
        precision_state["bf16_failure_count"] = int(failure_count.item())
        precision_state["force_fp32"] = precision_state["bf16_failure_count"] >= 2

    keys = ["L_base", "L_diff", "L_diff_bond", "L_diff_none",
            "bond_presence_precision", "bond_presence_recall", "bond_type_accuracy",
            "true_bonds_per_molecule", "pred_bonds_per_molecule",
            "expected_bonds_per_molecule", "L_relation", "L_fragment_raw",
            "L_fragment_graph", "L_fragment_confidence", "L_fragment_membership",
            "L_fragment_descriptor", "L_fragment_local_bond", "L_fragment_local_bond_presence",
            "L_fragment_local_bond_type", "L_fragment_local_atom_type", "L_fragment_formula",
            "L_fragment_local_active",
            "L_fragment_boundary", "L_fragment_relation_component",
            "fragment_supervised_spectra_per_sample",
            "fragment_supervised_peaks_per_sample",
            "fragment_supervised_mappings_per_sample",
            "fragment_candidate_relation_pairs",
            "fragment_candidate_relation_observations",
            "L_relation_consistency_weight",
            "L_correction_focus", "correction_focus_pairs",
            "L_correction_no_harm", "correction_no_harm_pairs",
            "L_global_topology",
            "L_base_kl", "L_attn_align",
            "L_fragment_peak_presence",
            "L_fragment_mass",
            "L_projection_presence", "L_projection_type", "L_projection_ranking",
            "L_mapping",
            "projection_presence_precision", "projection_presence_recall",
            "projection_presence_brier", "projection_pair_coverage",
            "projection_annotation_coverage",
            "projection_type_accuracy",
            "fragment_valid_confidence", "fragment_local_bond_probability",
            "fragment_support_per_pair", "L_total"]
    loss_summary = torch.stack([
        sums[key] if key in sums else torch.zeros((), device=device)
        for key in keys
    ]).to(dtype=torch.float64)
    summary = torch.cat((loss_summary, torch.tensor(
        [float(sample_count)], dtype=torch.float64, device=device
    )))
    if distributed:
        dist.all_reduce(summary, op=dist.ReduceOp.SUM)
    batch_summary = torch.tensor(float(batch_count), dtype=torch.float64, device=device)
    update_summary = torch.tensor(float(update_count), dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(batch_summary, op=dist.ReduceOp.MAX)
        dist.all_reduce(update_summary, op=dist.ReduceOp.MAX)
    total_samples = float(summary[-1].item())
    denominator = max(total_samples, 1.0)
    result = {key: float(summary[index].item()) / denominator for index, key in enumerate(keys)}
    if total_samples == 0:
        raise ValueError("数据集中没有有效谱图和母体结构，无法训练或评估")
    result["n_samples"] = total_samples
    result["n_batches"] = int(batch_summary.item())
    result["n_updates"] = int(update_summary.item()) if training else int(batch_summary.item())
    result["samples_per_second"] = total_samples / max(time.perf_counter() - started, 1e-6)
    result["peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0
    result["fp32_retries"] = fp32_retries
    result["fp32_batches"] = fp32_batches
    return result


def _init_distributed(device_name: str) -> tuple[torch.device, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return get_device(device_name), 0, 1, False

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available() and device_name.startswith("cuda"):
        visible_gpus = torch.cuda.device_count()
        if local_rank >= visible_gpus:
            raise RuntimeError(
                f"torchrun LOCAL_RANK={local_rank} 超出当前可见 GPU 数 {visible_gpus}；"
                "请用 CUDA_VISIBLE_DEVICES 选择 GPU，并将 --nproc_per_node 设为可见卡数。"
            )
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend=backend)
    return device, rank, world_size, True


def _make_annotation_dataset(
    path, cfg, rank, world_size, shuffle, reference_path=None
):
    return FEGDiffAnnotationDataset(
        annotation_path=str(path),
        atom_types=list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types),
        max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        rank=rank,
        world_size=world_size,
        shuffle=shuffle,
        shuffle_buffer_size=int(cfg.dataset.get("shuffle_buffer_size", 256)),
        seed=int(cfg.general.seed),
        retain_unannotated=bool(cfg.dataset.get("retain_unannotated", True)),
        kekulize_aromatic_bonds=bool(
            cfg.dataset.get("kekulize_aromatic_bonds", False)
        ),
        reference_path=reference_path,
    )


def _resolve_train_references(
    reference_path: str | None, train_source: str
) -> Path | None:
    if reference_path:
        resolved = Path(reference_path)
    else:
        source_path = Path(train_source)
        if source_path.suffix.lower() == ".json" or source_path.name.lower().endswith(".json.gz"):
            return None
        annotation_dir = source_path.parent
        suffix = "_annotation_chem"
        if not annotation_dir.name.endswith(suffix):
            return None
        split_dir_name = annotation_dir.name[:-len(suffix)]
        resolved = (
            annotation_dir.parent / split_dir_name
            / "references" / "train_references.json.gz"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到训练 SMILES 参考表: {resolved}")
    return resolved


def _resolve_val_references(
    reference_path: str | None, val_source: str | None
) -> Path | None:
    if not val_source:
        return None
    if reference_path:
        resolved = Path(reference_path)
    else:
        source_path = Path(val_source)
        if source_path.suffix.lower() == ".json" or source_path.name.lower().endswith(".json.gz"):
            return None
        annotation_dir = source_path.parent
        suffix = "_annotation_chem"
        if not annotation_dir.name.endswith(suffix):
            return None
        split_dir_name = annotation_dir.name[:-len(suffix)]
        resolved = (
            annotation_dir.parent / split_dir_name
            / "references" / "validation_references.json.gz"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到验证 SMILES 参考表: {resolved}")
    return resolved


def _log_line(path: str | None, message: str, echo: bool = True) -> None:
    if path is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(message + "\n")
    if echo:
        print(message, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--train-data", type=str, default=None,
        help="训练 split 的原始 JSON；不需要碎片注释。",
    )
    parser.add_argument(
        "--val-data", type=str, default=None,
        help="验证 split 的原始 JSON；不需要碎片注释。",
    )
    parser.add_argument("--train-annotations", type=str, default=None)
    parser.add_argument("--val-annotations", type=str, default=None)
    parser.add_argument(
        "--skip-validation", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "是否跳过验证集；默认读取 train.skip_validation，"
            "显式提供验证数据时默认运行验证；跳过时每轮将 latest.pt 同步保存为 best.pt"
        ),
    )
    parser.add_argument("--test-annotations", type=str, default=None)
    parser.add_argument(
        "--train-references", type=str, default=None,
        help="训练 split 的 InChIKey→SMILES 表；原始 split JSON 自带母体结构时可省略",
    )
    parser.add_argument(
        "--val-references", type=str, default=None,
        help="验证 split 的 InChIKey→SMILES 表；原始 split JSON 自带母体结构时可省略",
    )
    parser.add_argument(
        "--global-spectrum-encoder-checkpoint",
        dest="global_spectrum_encoder_checkpoint", type=str, default=None,
        help="全局谱图编码器初始化检查点",
    )
    parser.add_argument("--seed", type=int, default=None, help="覆盖配置随机种子，便于重复消融")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数，便于小规模试跑")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖每张 GPU 的 batch size")
    parser.add_argument(
        "--grad-accum-steps", type=int, default=1,
        help="梯度累积步数（单卡设 2 与双卡 batch_size=48 保持全局 96 动力学完全一致）",
    )
    parser.add_argument(
        "--checkpoint-every-steps", type=int, default=None,
        help="训练中每隔多少个 batch 保存一次可续训检查点",
    )
    parser.add_argument(
        "--prior-workers", type=int, default=None,
        help="计算键类别先验时使用的 CPU 进程数，默认最多使用 8 个",
    )
    parser.add_argument(
        "--loader-workers", type=int, default=None,
        help="每张 GPU 的 CPU 数据加载进程数",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--diagnostic-batches", type=int, default=8,
        help="阶段诊断固定样本的每 rank batch 数；0 表示关闭阶段开始/结束对照",
    )
    parser.add_argument(
        "--profile-steps", type=int, default=0,
        help="可选：对训练开头的N个batch记录分段CPU/CUDA计时JSON；默认关闭",
    )
    parser.add_argument(
        "--python-profile-steps", type=int, default=0,
        help="可选：跳过首个batch后对N个训练batch生成Python函数耗时汇总JSON；默认关闭",
    )
    parser.add_argument("--outdir", type=str, default=None, help="覆盖训练产物根目录（默认 checkpoints）")
    parser.add_argument(
        "--run-dir", type=str, default=None,
        help="使用固定训练目录，供统一流水线断点续训",
    )
    parser.add_argument(
        "--ablation",
        choices=ABLATION_MODES,
        default=None,
        help="选择端到端扩散消融模式；默认读取 model.ablation",
    )
    parser.add_argument(
        "--training-stage",
        choices=(
            "legacy", "fragment_pretrain", "backbone_adapt",
            "fragment_guided_train", "corrector_train", "projection_corrector", "joint_finetune",
        ),
        default=None,
        help=(
            "碎片级联训练阶段；省略时，级联训练默认进入 fragment_pretrain，非级联训练使用 legacy。"
            "legacy 保留历史目标；fragment_pretrain 只优化碎片监督；"
            "corrector_train 保留旧式只训练修正器；projection_corrector 联合训练母体投影和修正器；"
            "joint_finetune 联合优化碎片、映射和修正器。"
        ),
    )
    parser.add_argument(
        "--joint-unfreeze-spectrum-encoder", action="store_true",
        help="仅 joint_finetune 阶段解冻谱图编码器；默认冻结",
    )
    parser.add_argument(
        "--joint-unfreeze-base-diffusion", action="store_true",
        help="仅 joint_finetune 阶段解冻 Base diffusion backbone；默认冻结",
    )
    parser.add_argument("--set", nargs="*", default=[], help="配置覆盖，如 model.backbone=mpnn")
    parser.add_argument("--resume", type=str, default=None, help="检查点路径")
    parser.add_argument(
        "--resume-reset-optimizer", action="store_true",
        help="从检查点加载模型权重，但重新初始化优化器状态",
    )
    parser.add_argument(
        "--initialize-from-base", type=str, default=None,
        help="级联实验从同一 global_only 检查点初始化并冻结基础模型",
    )
    parser.add_argument(
        "--use-base-encoder", action="store_true",
        help="级联初始化时直接使用基础检查点内的谱图编码器，不加载独立编码器权重",
    )
    parser.add_argument(
        "--allow-base-prior-mismatch", action="store_true",
        help=(
            "允许冻结基础模型在不同组成的训练集上训练碎片分支；"
            "噪声调度仍使用基础检查点自身的键类别先验"
        ),
    )
    parser.add_argument(
        "--initialize-from-checkpoint", type=str, default=None,
        help="从同模式检查点仅初始化模型权重；优化器重置，可用于兼容新增可选模块的续训",
    )
    parser.add_argument(
        "--resume-restart-epoch", action="store_true",
        help="从检查点恢复权重与优化器，但从当前轮开头重新遍历数据",
    )
    parser.add_argument(
        "--compile", action="store_true",
        help="使用 torch.compile(dynamic=True) 加速训练（保持原 model/EMA 检查点键名纯净）",
    )
    args = parser.parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.profile_steps < 0:
        parser.error("--profile-steps 不能小于 0")
    if args.python_profile_steps < 0:
        parser.error("--python-profile-steps 不能小于 0")
    if args.resume_restart_epoch and not args.resume:
        parser.error("--resume-restart-epoch 必须与 --resume 一起使用")
    if args.resume_reset_optimizer and not args.resume:
        parser.error("--resume-reset-optimizer 必须与 --resume 一起使用")
    if args.resume and args.initialize_from_base:
        parser.error("--resume 与 --initialize-from-base 不能同时使用")
    if args.resume and args.initialize_from_checkpoint:
        parser.error("--resume 与 --initialize-from-checkpoint 不能同时使用")
    if args.initialize_from_base and args.initialize_from_checkpoint:
        parser.error("--initialize-from-base 与 --initialize-from-checkpoint 不能同时使用")
    if args.allow_base_prior_mismatch and not args.initialize_from_base:
        parser.error("--allow-base-prior-mismatch 必须与 --initialize-from-base 一起使用")
    if args.use_base_encoder and not args.initialize_from_base:
        parser.error("--use-base-encoder 必须与 --initialize-from-base 一起使用")
    if args.use_base_encoder and args.global_spectrum_encoder_checkpoint:
        parser.error("--use-base-encoder 不能与 --global-spectrum-encoder-checkpoint 同时使用")
    if args.prior_workers is not None and args.prior_workers < 1:
        parser.error("--prior-workers 必须至少为 1")
    if args.loader_workers is not None and args.loader_workers < 0:
        parser.error("--loader-workers 不能小于 0")
    if any(value is not None and value < 1 for value in (
        args.max_train_batches, args.max_val_batches,
    )):
        parser.error("--max-train-batches 和 --max-val-batches 必须大于 0")
    if args.diagnostic_batches < 0:
        parser.error("--diagnostic-batches 不能小于 0")

    config_dir = os.path.dirname(args.config) or "configs"
    config_name = os.path.basename(args.config)
    cfg = load_config(config_dir, config_name, overrides=args.set)
    validation_source_provided = any((
        args.val_data,
        args.val_annotations,
        cfg.dataset.get("val_data"),
        cfg.dataset.get("val_annotations"),
    ))
    if args.skip_validation is None:
        skip_validation = (
            bool(cfg.train.get("skip_validation", False))
            and not validation_source_provided
        )
    else:
        skip_validation = bool(args.skip_validation)
    cfg.train.skip_validation = skip_validation
    if "ablation" not in cfg.model:
        cfg.model.ablation = "global_only"
    if args.ablation is not None:
        cfg.model.ablation = args.ablation
    cascade = str(cfg.model.ablation) in CASCADE_MODES
    if cascade != bool(args.initialize_from_base) and not (
        cascade and (args.resume or args.initialize_from_checkpoint)
    ):
        parser.error("级联新训练必须提供 --initialize-from-base；该参数仅用于级联模式")
    training_stage = args.training_stage or cfg.train.get("training_stage") or (
        "fragment_pretrain" if cascade else "legacy"
    )
    if ((args.joint_unfreeze_spectrum_encoder or args.joint_unfreeze_base_diffusion)
            and training_stage != "joint_finetune"):
        parser.error("Base diffusion/谱图编码器解冻选项仅适用于 joint_finetune")
    cfg.train.training_stage = training_stage
    if training_stage != "legacy":
        if str(cfg.model.ablation) != "cascade_supervised":
            parser.error("分阶段碎片训练要求 --ablation cascade_supervised")
        # Keep Base36 fixed until joint finetuning. Even there, the spectrum
        # encoder and base diffusion can be enabled independently by explicit
        # flags after stage-three results justify the extra adaptation.
        cfg.model.freeze_spectrum_encoder = not (
            training_stage == "joint_finetune"
            and args.joint_unfreeze_spectrum_encoder
        )
        cfg.model.freeze_base_diffusion = not (
            training_stage == "joint_finetune"
            and args.joint_unfreeze_base_diffusion
        )
        if training_stage == "fragment_pretrain":
            cfg.model.freeze_fragment_relation_encoder = False
            cfg.model.freeze_edge_corrector = True
            cfg.model.freeze_fragment_peak_time_gate = True
        elif training_stage == "backbone_adapt":
            cfg.model.freeze_fragment_relation_encoder = True
            cfg.model.freeze_edge_corrector = True
            cfg.model.freeze_fragment_peak_time_gate = True
            cfg.model.guidance = "none"
        elif training_stage in ("fragment_guided_train",):
            cfg.model.freeze_fragment_relation_encoder = True
            cfg.model.freeze_edge_corrector = True
            cfg.model.freeze_fragment_peak_time_gate = True
            cfg.model.guidance = "none"
        elif training_stage == "corrector_train":
            cfg.model.freeze_fragment_relation_encoder = True
            cfg.model.freeze_edge_corrector = False
            cfg.model.freeze_fragment_peak_time_gate = True
        elif training_stage == "projection_corrector":
            # Only the dynamic parent-mapping projections, peak gate, and
            # correction head learn; local fragment structure stays fixed.
            cfg.model.freeze_fragment_relation_encoder = False
            cfg.model.freeze_edge_corrector = False
            cfg.model.freeze_fragment_peak_time_gate = False
        else:  # joint_finetune
            cfg.model.freeze_fragment_relation_encoder = False
            cfg.model.freeze_edge_corrector = False
            cfg.model.freeze_fragment_peak_time_gate = False
    if args.seed is not None:
        cfg.general.seed = args.seed
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs 必须大于 0")
        cfg.train.num_epochs = args.epochs
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size 必须大于 0")
        cfg.train.batch_size = args.batch_size
    checkpoint_every_steps = int(
        args.checkpoint_every_steps
        if args.checkpoint_every_steps is not None
        else cfg.train.get("checkpoint_every_steps", 100)
    )
    if checkpoint_every_steps < 1:
        parser.error("--checkpoint-every-steps 必须大于 0")
    if args.outdir is not None:
        cfg.general.outdir = args.outdir

    # Explicit CLI inputs always take precedence over config defaults. This lets
    # annotation-based cascade workflows coexist with the raw-data Base36 base.
    if args.train_data:
        train_source, use_raw_train_data = args.train_data, True
    elif args.train_annotations:
        train_source, use_raw_train_data = args.train_annotations, False
    elif cfg.dataset.get("train_data"):
        train_source, use_raw_train_data = cfg.dataset.train_data, True
    else:
        train_source, use_raw_train_data = cfg.dataset.get("train_annotations"), False
    if skip_validation:
        val_source, use_raw_val_data = None, False
    elif args.val_data:
        val_source, use_raw_val_data = args.val_data, True
    elif args.val_annotations:
        val_source, use_raw_val_data = args.val_annotations, False
    elif cfg.dataset.get("val_data"):
        val_source, use_raw_val_data = cfg.dataset.val_data, True
    else:
        val_source, use_raw_val_data = cfg.dataset.get("val_annotations"), False
    test_annotation = args.test_annotations or cfg.dataset.get("test_annotations")
    cfg.dataset.train_data = train_source if use_raw_train_data else None
    cfg.dataset.val_data = val_source if use_raw_val_data else None
    cfg.dataset.train_annotations = None if use_raw_train_data else train_source
    cfg.dataset.val_annotations = None if use_raw_val_data else val_source
    cfg.dataset.test_annotations = test_annotation
    if not train_source or (not skip_validation and not val_source):
        raise ValueError(
            "必须提供 --train-data 或 --train-annotations；除非使用 --skip-validation，"
            "否则还必须提供 --val-data 或 --val-annotations。"
        )
    train_references = _resolve_train_references(args.train_references, train_source)
    val_references = _resolve_val_references(args.val_references, val_source)

    device, rank, world_size, distributed = _init_distributed(str(cfg.general.device))
    control_group = (
        dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=12))
        if distributed else None
    )
    set_seed(int(cfg.general.seed) + rank)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    is_main = rank == 0

    train_ds = _make_annotation_dataset(
        train_source, cfg, rank, world_size, shuffle=True,
        reference_path=train_references,
    )
    val_ds = (
        _make_annotation_dataset(
            val_source, cfg, rank, world_size, shuffle=False,
            reference_path=val_references,
        )
        if val_source else None
    )
    test_ds = (
        _make_annotation_dataset(test_annotation, cfg, rank, world_size, shuffle=False)
        if test_annotation else None
    )
    train_sampler = val_sampler = test_sampler = None
    loader_workers = int(
        args.loader_workers
        if args.loader_workers is not None
        else cfg.train.get("num_workers", 0)
    )
    if loader_workers < 0:
        raise ValueError("train.num_workers 不能小于 0")
    cfg.train.num_workers = loader_workers
    shards_per_rank = max(1, loader_workers)
    bounded_smoke_run = (
        args.max_train_batches is not None and args.max_val_batches is not None
    )
    use_rank_shards = loader_workers > 0 or (world_size > 1 and not bounded_smoke_run)

    def configure_rank_shards(dataset, path: str, description: str) -> None:
        if not use_rank_shards:
            return
        payload = [None]
        if is_main:
            try:
                shard_paths = prepare_annotation_rank_shards(
                    path,
                    world_size * shards_per_rank,
                    dataset.retain_unannotated,
                    description,
                )
                payload[0] = {
                    "paths": [str(shard_path) for shard_path in shard_paths],
                    "record_count": annotation_shard_record_count(shard_paths),
                }
            except Exception as exc:
                if not distributed:
                    raise
                payload[0] = {"error": f"{type(exc).__name__}: {exc}"}
        if distributed:
            # Rank 0 may spend hours building the first cache. Use a long-timeout
            # CPU control group so the default 10-minute NCCL timeout does not
            # terminate the other ranks while they wait for the shard manifest.
            dist.broadcast_object_list(payload, src=0, group=control_group)
        if payload[0].get("error"):
            raise RuntimeError(f"训练注释分片准备失败: {payload[0]['error']}")
        shard_paths = tuple(Path(shard_path) for shard_path in payload[0]["paths"])
        dataset.set_rank_shard_paths(
            shard_paths, shards_per_rank, payload[0]["record_count"]
        )

    configure_rank_shards(train_ds, train_source, "Preparing train data shards")
    if val_ds is not None:
        configure_rank_shards(val_ds, val_source, "Preparing validation data shards")
    if test_ds is not None:
        configure_rank_shards(test_ds, test_annotation, "Preparing test annotation shards")

    batch_size = int(cfg.train.batch_size)
    collate_fn = collate_fegdif_batch

    def make_loader(dataset, sampler, *, keep_workers: bool = False):
        loader_kwargs = {
            "batch_size": batch_size,
            "sampler": sampler,
            "shuffle": False,
            "num_workers": loader_workers,
            "collate_fn": collate_fn,
            "pin_memory": device.type == "cuda",
            "worker_init_fn": _initialize_data_loader_worker,
        }
        if loader_workers > 0:
            loader_kwargs["prefetch_factor"] = 2
            loader_kwargs["persistent_workers"] = keep_workers
        return DataLoader(dataset, **loader_kwargs)

    train_loader = make_loader(train_ds, train_sampler, keep_workers=True)
    val_loader = make_loader(val_ds, val_sampler) if val_ds is not None else None
    test_loader = make_loader(test_ds, test_sampler) if test_ds is not None else None
    diagnostic_ds = None
    diagnostic_loader = None
    if (training_stage in ("fragment_pretrain", "projection_corrector")
            and args.diagnostic_batches > 0):
        # A separate, deterministic stream prevents the diagnostic pass from
        # advancing the training loader's workers or changing optimizer RNG.
        diagnostic_ds = _make_annotation_dataset(
            train_source, cfg, rank, world_size, shuffle=True,
            reference_path=train_references,
        )
        diagnostic_ds.retain_unannotated = False
        diagnostic_loader = DataLoader(
            diagnostic_ds, batch_size=batch_size, shuffle=False,
            num_workers=0, collate_fn=collate_fn,
        )

    base_payload = (
        torch.load(args.initialize_from_base, map_location="cpu")
        if args.initialize_from_base else None
    )
    resume_payload = (
        torch.load(args.resume, map_location="cpu") if args.resume else None
    )
    warm_start_payload = (
        torch.load(args.initialize_from_checkpoint, map_location="cpu")
        if args.initialize_from_checkpoint else None
    )
    current_kekule_mode = bool(
        cfg.dataset.get("kekulize_aromatic_bonds", False)
    )
    resume_encoding_changed = bool(
        resume_payload is not None
        and bool(resume_payload.get("kekulize_aromatic_bonds", False))
        != current_kekule_mode
    )
    if resume_encoding_changed and not args.resume_reset_optimizer:
        raise ValueError(
            "键表示与续训检查点不同；请使用 --resume-reset-optimizer，"
            "以重算键类别先验并重置优化器状态。"
        )
    if is_main:
        if base_payload is not None and args.allow_base_prior_mismatch:
            e_marginals = base_payload["model"]["marginals"]
        elif resume_payload is not None and not resume_encoding_changed:
            e_marginals = resume_payload["model"]["marginals"]
        elif warm_start_payload is not None:
            warm_kekule_mode = bool(
                warm_start_payload.get("kekulize_aromatic_bonds", False)
            )
            if warm_kekule_mode != current_kekule_mode:
                raise ValueError(
                    "初始化检查点与当前训练的键表示不同；请先转换图表示并重算键类别先验"
                )
            e_marginals = warm_start_payload["model"]["marginals"]
        else:
            prior_source = train_references or train_source
            print(f"键类别先验母体结构来源: {prior_source}", flush=True)
            prior_workers = args.prior_workers or min(os.cpu_count() or 1, 8)
            e_marginals = train_ds.compute_edge_marginals(
                num_workers=prior_workers,
                reference_path=train_references,
            )
    else:
        e_marginals = torch.zeros(int(cfg.dataset.num_bond_types), dtype=torch.float32)
    if distributed:
        e_marginals = e_marginals.to(device)
        dist.broadcast(e_marginals, src=0)
        e_marginals = e_marginals.cpu()

    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), int(cfg.model.timesteps), e_marginals
    )
    encoder_checkpoint = None if args.use_base_encoder else (
        args.global_spectrum_encoder_checkpoint
        or cfg.model.get("global_spectrum_encoder_checkpoint")
    )
    if encoder_checkpoint:
        encoder_checkpoint = str(Path(encoder_checkpoint).expanduser().resolve())
        # The CLI value controls the weights loaded below. Persist the effective
        # path too, so run_config.yaml describes the encoder actually used.
        cfg.model.global_spectrum_encoder_checkpoint = encoder_checkpoint
    elif args.use_base_encoder:
        # The Base checkpoint can contain a jointly fine-tuned spectrum encoder.
        # Clear the config default so the saved run config reflects that this
        # encoder is loaded from --initialize-from-base below.
        cfg.model.global_spectrum_encoder_checkpoint = None
    model = FEGDiffModel(cfg, e_marginals, device).to(device)
    if encoder_checkpoint:
        model.load_global_spectrum_encoder_checkpoint(str(encoder_checkpoint))
    if args.initialize_from_base:
        base_state = base_payload
        if base_state.get("ablation_mode") != "global_only":
            raise ValueError("级联初始化必须来自 global_only 检查点")
        if (not args.allow_base_prior_mismatch
                and not torch.allclose(
                    base_state["model"]["marginals"].cpu(),
                    e_marginals.cpu(), atol=1e-7, rtol=0,
                )):
            raise ValueError("基础检查点的键先验与当前训练数据不一致")
        if not args.use_base_encoder:
            for name, value in model.global_spectrum_encoder.state_dict().items():
                saved = base_state["model"].get(f"global_spectrum_encoder.{name}")
                if saved is None or not torch.equal(saved.cpu(), value.cpu()):
                    raise ValueError("基础检查点使用的谱图编码器与本次指定的检查点不同")
        _load_initial_model_state(
            model,
            base_state["model"],
            ignore_prefixes=(
                "fragment_relation_encoder.", "edge_corrector.",
                "edge_corrector_relational.", "fragment_backbone_adapter.",
                "fragment_peak_time_gate.", "correction_trust_gate.",
                "global_topology_head.",
            ),
        )
        torch.nn.init.zeros_(model.edge_corrector[-1].weight)
        torch.nn.init.zeros_(model.edge_corrector[-1].bias)
    if warm_start_payload is not None:
        if warm_start_payload.get("ablation_mode") != str(model.ablation):
            raise ValueError(
                "初始化检查点的消融模式与当前模型不一致："
                f"{warm_start_payload.get('ablation_mode')} != {model.ablation}"
            )
        source_marginals = warm_start_payload["model"].get("marginals")
        if source_marginals is None or not torch.allclose(
            source_marginals.cpu(), e_marginals.cpu(), atol=1e-7, rtol=0
        ):
            raise ValueError("初始化检查点的键类别先验与当前训练不一致")
        warm_state = dict(warm_start_payload["model"])
        warm_ignore_list: list[str] = []
        if (
            training_stage == "fragment_guided_train"
            and not any(k.startswith("fragment_guided_denoiser.") for k in warm_state)
        ):
            warm_ignore_list.extend(
                [
                    "fragment_guided_denoiser.",
                    "fragment_poe_global_proj.",
                    "fragment_poe_token_proj.",
                    "fragment_port_bond_proj.",
                    "fragment_relation_gnn.",
                    "fragment_guided_sample_gate.",
                ]
            )
        if training_stage == "corrector_train":
            if (
                model.edge_corrector_relational is not None
                and (
                    "edge_corrector_relational.edge_fuse.0.weight" not in warm_state
                    or warm_state["edge_corrector_relational.edge_fuse.0.weight"].shape
                    != model.edge_corrector_relational.edge_fuse[0].weight.shape
                )
            ):
                warm_ignore_list.append("edge_corrector_relational.")
            if (
                model.correction_trust_gate is not None
                and (
                    "correction_trust_gate.0.weight" not in warm_state
                    or warm_state["correction_trust_gate.0.weight"].shape
                    != model.correction_trust_gate[0].weight.shape
                )
            ):
                warm_ignore_list.append("correction_trust_gate.")
            if (
                getattr(model, "fragment_poe_token_proj", None) is not None
                and "fragment_poe_token_proj.0.weight" in warm_state
                and warm_state["fragment_poe_token_proj.0.weight"].shape
                != model.fragment_poe_token_proj[0].weight.shape
            ):
                warm_ignore_list.append("fragment_poe_token_proj.")
        _load_initial_model_state(model, warm_state, ignore_prefixes=tuple(warm_ignore_list))
        if (
            bool(cfg.model.get("fragment_guided_denoiser_enabled", False))
            and not bool(cfg.model.get("fragment_guided_residual_mode", False))
            and not any(k.startswith("fragment_guided_denoiser.") for k in warm_state)
        ):
            n_copied = model.copy_init_fragment_guided_from_backbone()
            n_merged = int(getattr(model, "_last_copy_init_merged_lora", 0))
            if is_main:
                print(
                    f"[v18] Copy-initialized fragment_guided_denoiser from frozen Stage 1 backbone "
                    f"({n_copied} tensors, merged {n_merged} LoRA layers)"
                )
    if bool(cfg.model.get("freeze_spectrum_encoder", False)):
        if (
            model.encoder_lora_rank > 0
            and training_stage in (
                "projection_corrector", "joint_finetune",
            )
        ):
            set_lora_only_trainable(model.global_spectrum_encoder)
        else:
            model.global_spectrum_encoder.requires_grad_(False)
    if bool(cfg.model.get("freeze_fragment_relation_encoder", False)):
        model.fragment_relation_encoder.requires_grad_(False)
    if bool(cfg.model.get("freeze_edge_corrector", False)):
        model.edge_corrector.requires_grad_(False)
        if model.edge_corrector_relational is not None:
            model.edge_corrector_relational.requires_grad_(False)
        if getattr(model, "correction_trust_gate", None) is not None:
            model.correction_trust_gate.requires_grad_(False)
        if (
            model.fragment_backbone_adapter is not None
            and training_stage != "backbone_adapt"
        ):
            model.fragment_backbone_adapter.requires_grad_(False)
        if (
            getattr(model, "fragment_token_proj", None) is not None
            and training_stage != "backbone_adapt"
        ):
            model.fragment_token_proj.requires_grad_(False)
        if (
            getattr(model, "fragment_film_stat_proj", None) is not None
            and training_stage != "backbone_adapt"
        ):
            model.fragment_film_stat_proj.requires_grad_(False)
    if training_stage == "corrector_train":
        if model.fragment_backbone_adapter is not None:
            model.fragment_backbone_adapter.requires_grad_(False)
        if getattr(model, "fragment_token_proj", None) is not None:
            model.fragment_token_proj.requires_grad_(False)
        if getattr(model, "fragment_film_stat_proj", None) is not None:
            model.fragment_film_stat_proj.requires_grad_(False)
        if model.global_topology_head is not None:
            model.global_topology_head.requires_grad_(False)
        if bool(cfg.model.get("corrector_unfreeze_mapping_heads", False)):
            model.fragment_relation_encoder.local_query.requires_grad_(True)
            model.fragment_relation_encoder.parent_key.requires_grad_(True)
            if getattr(model.fragment_relation_encoder, "dustbin_head", None) is not None:
                model.fragment_relation_encoder.dustbin_head.requires_grad_(True)
            if getattr(model.fragment_relation_encoder, "structure_align_beta", None) is not None:
                model.fragment_relation_encoder.structure_align_beta.requires_grad_(True)
            if getattr(model.fragment_relation_encoder, "tree_proj_gamma", None) is not None:
                model.fragment_relation_encoder.tree_proj_gamma.requires_grad_(True)
    if (model.fragment_peak_time_gate is not None
            and bool(cfg.model.get("freeze_fragment_peak_time_gate", False))):
        model.fragment_peak_time_gate.requires_grad_(False)
    if str(cfg.model.ablation) == "global_only" and bool(cfg.model.get("freeze_unused_baseline", False)):
        model.fragment_relation_encoder.requires_grad_(False)
        model.edge_corrector.requires_grad_(False)
        if model.edge_corrector_relational is not None:
            model.edge_corrector_relational.requires_grad_(False)
        if model.fragment_backbone_adapter is not None:
            model.fragment_backbone_adapter.requires_grad_(False)
        if model.global_topology_head is not None:
            model.global_topology_head.requires_grad_(False)
    if cascade:
        if bool(cfg.model.get("freeze_base_diffusion", True)):
            if (
                model.denoiser_lora_rank > 0
                and not bool(cfg.model.get("freeze_denoiser_lora", False))
                and training_stage in (
                    "backbone_adapt", "projection_corrector", "joint_finetune",
                )
            ):
                set_lora_only_trainable(model.backbone)
            else:
                model.backbone.requires_grad_(False)
        unfreeze_top = int(cfg.model.get("backbone_adapt_unfreeze_top_layers", 0))
        if training_stage == "backbone_adapt" and unfreeze_top > 0 and hasattr(model.backbone, "layers"):
            for layer in list(model.backbone.layers)[-unfreeze_top:]:
                layer.requires_grad_(True)
            if hasattr(model.backbone, "mlp_out_E"):
                model.backbone.mlp_out_E.requires_grad_(True)
        if (
            training_stage == "backbone_adapt"
            and hasattr(model.backbone, "layers")
        ):
            if bool(cfg.model.get("backbone_adapt_unfreeze_peak_cross_attn", False)):
                for layer in model.backbone.layers:
                    if getattr(layer, "spectrum_cross_attention", None) is not None:
                        layer.spectrum_cross_attention.requires_grad_(True)
                    if getattr(layer, "spectrum_peak_attention_gate", None) is not None:
                        layer.spectrum_peak_attention_gate.requires_grad_(True)
                    if getattr(layer, "spectrum_peak_presence_bias_scale", None) is not None:
                        layer.spectrum_peak_presence_bias_scale.requires_grad_(True)
            if int(cfg.model.get("fragment_cross_attn_top_layers", 0)) > 0:
                for layer in model.backbone.layers:
                    if getattr(layer, "fragment_cross_attention", None) is not None:
                        layer.fragment_cross_attention.requires_grad_(True)
                    if getattr(layer, "fragment_norm", None) is not None:
                        layer.fragment_norm.requires_grad_(True)
                    if getattr(layer, "fragment_attention_gate", None) is not None:
                        layer.fragment_attention_gate.requires_grad_(True)
                    if getattr(layer, "fragment_edge_sum", None) is not None:
                        layer.fragment_edge_sum.requires_grad_(True)
                    if getattr(layer, "fragment_edge_prod", None) is not None:
                        layer.fragment_edge_prod.requires_grad_(True)
                    if getattr(layer, "fragment_edge_prior_proj", None) is not None:
                        layer.fragment_edge_prior_proj.requires_grad_(True)
                    if getattr(layer, "fragment_edge_out", None) is not None:
                        layer.fragment_edge_out.requires_grad_(True)
                    if getattr(layer, "fragment_edge_gate", None) is not None:
                        layer.fragment_edge_gate.requires_grad_(True)
            if bool(cfg.model.get("fragment_film_enabled", False)):
                if getattr(model.backbone, "fragment_film_proj", None) is not None:
                    model.backbone.fragment_film_proj.requires_grad_(True)
                if getattr(model.backbone, "fragment_film_gate", None) is not None:
                    model.backbone.fragment_film_gate.requires_grad_(True)
                if getattr(model, "fragment_film_stat_proj", None) is not None:
                    model.fragment_film_stat_proj.requires_grad_(True)
        if str(cfg.model.ablation) == "cascade_masked":
            model.fragment_relation_encoder.requires_grad_(False)
    if training_stage == "fragment_guided_train":
        if getattr(model, "fragment_guided_denoiser", None) is None:
            raise ValueError("fragment_guided_train 要求 model.fragment_guided_denoiser_enabled=true")
        model.requires_grad_(False)
        model.fragment_guided_denoiser.requires_grad_(True)
        if hasattr(model.fragment_guided_denoiser, "mlp_out_X"):
            for parameter in model.fragment_guided_denoiser.mlp_out_X.parameters():
                parameter.requires_grad_(False)
        model.fragment_poe_token_proj.requires_grad_(True)
        model.fragment_poe_global_proj.requires_grad_(True)
        if getattr(model, "fragment_port_bond_proj", None) is not None:
            model.fragment_port_bond_proj.requires_grad_(True)
        if getattr(model, "fragment_relation_gnn", None) is not None:
            model.fragment_relation_gnn.requires_grad_(True)
        if getattr(model, "fragment_guided_sample_gate", None) is not None:
            model.fragment_guided_sample_gate.requires_grad_(True)
        if bool(cfg.model.get("fragment_guided_unfreeze_mapping_heads", False)):
            model.fragment_relation_encoder.local_query.requires_grad_(True)
            model.fragment_relation_encoder.parent_key.requires_grad_(True)
            if getattr(model.fragment_relation_encoder, "dustbin_head", None) is not None:
                model.fragment_relation_encoder.dustbin_head.requires_grad_(True)
    else:
        if getattr(model, "fragment_guided_denoiser", None) is not None:
            model.fragment_guided_denoiser.requires_grad_(False)
        if getattr(model, "fragment_poe_token_proj", None) is not None:
            model.fragment_poe_token_proj.requires_grad_(False)
        if getattr(model, "fragment_poe_global_proj", None) is not None:
            model.fragment_poe_global_proj.requires_grad_(False)
        if getattr(model, "fragment_relation_gnn", None) is not None:
            model.fragment_relation_gnn.requires_grad_(False)
    if training_stage == "projection_corrector":
        model.fragment_relation_encoder.requires_grad_(False)
        model.fragment_relation_encoder.local_query.requires_grad_(True)
        model.fragment_relation_encoder.parent_key.requires_grad_(True)
        if getattr(model.fragment_relation_encoder, "dustbin_head", None) is not None:
            model.fragment_relation_encoder.dustbin_head.requires_grad_(True)
    if bool(cfg.model.get("correction_trust_gate_train_only", False)):
        # The stage-level projection setup normally re-enables local mapping
        # projections. A trust-only calibration run must override that rule.
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("correction_trust_gate."))
        trainable_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if (not bool(cfg.model.get("correction_trust_gate_enabled", False))
                or not trainable_names
                or any(not name.startswith("correction_trust_gate.")
                       for name in trainable_names)):
            raise ValueError(
                "correction_trust_gate_train_only 要求可信度门控开启，且仅门控参数可训练；"
                f"实际可训练参数={trainable_names[:20]}"
            )
    encoder_lr = cfg.train.get("encoder_lr")
    base_lr = float(cfg.train.lr)
    if training_stage == "fragment_guided_train" and cfg.train.get("fragment_guided_backbone_lr") is not None:
        fg_bb_lr = float(cfg.train.get("fragment_guided_backbone_lr"))
        if not 0.0 <= fg_bb_lr <= base_lr:
            raise ValueError("train.fragment_guided_backbone_lr 必须在 [0, train.lr] 内（0 表示冻结拷贝主干防过拟合）")
        fg_out_lr = float(cfg.train.get("fragment_guided_unfreeze_out_head_lr", 0.0))
        fg_s2a_lr = float(cfg.train.get("fragment_guided_unfreeze_s2a_top_lr", 0.0))
        fg_map_lr = float(cfg.train.get("fragment_guided_mapping_lr", 0.0))
        fg_top_bb_lr = float(cfg.train.get("fragment_guided_top_backbone_lr", 0.0))
        fg_lora_lr = float(cfg.train.get("fragment_guided_lora_lr", 1.5e-4))
        fg_num_layers = int(cfg.model.num_layers)
        fg_top_k = int(cfg.model.get("fragment_guided_top_layers", fg_num_layers))
        fg_top_prefixes = tuple(
            f"fragment_guided_denoiser.layers.{idx}."
            for idx in range(max(0, fg_num_layers - fg_top_k), fg_num_layers)
        )
        s2a_top_prefixes = (
            "fragment_relation_encoder.peak_adapter.",
            "fragment_relation_encoder.slot_query.",
            "fragment_relation_encoder.local_init.",
            "fragment_relation_encoder.local_message.",
            "fragment_relation_encoder.local_norm.",
        )
        fg_gate_params = []
        fg_new_params = []
        fg_lora_params = []
        fg_out_params = []
        fg_s2a_params = []
        fg_map_params = []
        fg_top_bb_params = []
        fg_bb_params = []
        for n, p in model.named_parameters():
            if fg_s2a_lr > 0.0 and n.startswith(s2a_top_prefixes):
                p.requires_grad_(True)
                fg_s2a_params.append(p)
                continue
            if fg_map_lr > 0.0 and n.startswith((
                "fragment_relation_encoder.local_query.",
                "fragment_relation_encoder.parent_key.",
                "fragment_relation_encoder.dustbin_head.",
            )):
                p.requires_grad_(True)
                fg_map_params.append(p)
                continue
            if not p.requires_grad:
                continue
            if n.startswith("fragment_guided_denoiser.") and (
                n.endswith(".lora_A") or n.endswith(".lora_B")
            ):
                if fg_lora_lr > 0.0:
                    fg_lora_params.append(p)
                else:
                    p.requires_grad_(False)
            elif (
                n.endswith(".fragment_attention_gate")
                or n.endswith(".fragment_attn_bias_gate")
                or n.endswith(".fragment_edge_gate")
                or n.endswith(".fragment_film_gate")
                or n.endswith(".fragment_tri_gate")
                or n.endswith(".fragment_part_log_tau")
                or n.endswith(".fragment_part_elem_beta")
                or n.endswith(".fragment_part_edge_gamma")
                or n.endswith(".fragment_part_rel_gamma")
                or n.endswith(".blueprint_node_gate")
                or n.endswith(".blueprint_edge_gate")
                or n.endswith(".elem_pair_direct_gate")
            ):
                fg_gate_params.append(p)
            elif (
                bool(cfg.model.get("fragment_guided_residual_mode", False))
                or n.startswith("fragment_poe_token_proj.")
                or n.startswith("fragment_poe_global_proj.")
                or n.startswith("fragment_relation_gnn.")
                or n.startswith("fragment_guided_sample_gate.")
                or ".sc_edge_proj." in n
                or ".sc_node_proj." in n
                or ".sc_global_proj." in n
                or ".sc_ring_node_proj." in n
                or ".sc_ring_global_proj." in n
                or ".blueprint_node_proj." in n
                or ".blueprint_edge_film." in n
                or ".elem_pair_direct_proj." in n
                or ".fragment_cross_attention." in n
                or ".fragment_norm." in n
                or ".fragment_edge_" in n
                or ".fragment_per_peak_" in n
                or ".fragment_co_membership_" in n
                or ".fragment_part_" in n
                or ".fragment_film_" in n
                or ".fragment_tri_" in n
            ):
                fg_new_params.append(p)
            elif n.startswith("fragment_guided_denoiser.mlp_out_E."):
                if fg_out_lr > 0.0:
                    fg_out_params.append(p)
                else:
                    p.requires_grad_(False)
            elif fg_top_bb_lr > 0.0 and n.startswith(fg_top_prefixes):
                fg_top_bb_params.append(p)
            else:
                fg_bb_params.append(p)
        optimizer_params = []
        if fg_new_params:
            optimizer_params.append({"params": fg_new_params})
        if fg_lora_params:
            optimizer_params.append({
                "params": fg_lora_params,
                "lr": fg_lora_lr,
                "lr_scale": fg_lora_lr / base_lr,
                "weight_decay": 0.01,
            })
        if fg_gate_params:
            gate_lr = base_lr * 10.0
            optimizer_params.append({
                "params": fg_gate_params,
                "lr": gate_lr,
                "lr_scale": 10.0,
                "weight_decay": 0.0,
            })
        if fg_out_params:
            optimizer_params.append({
                "params": fg_out_params,
                "lr": fg_out_lr,
                "lr_scale": fg_out_lr / base_lr,
            })
        if fg_s2a_params:
            optimizer_params.append({
                "params": fg_s2a_params,
                "lr": fg_s2a_lr,
                "lr_scale": fg_s2a_lr / base_lr,
            })
        if fg_map_params:
            optimizer_params.append({
                "params": fg_map_params,
                "lr": fg_map_lr,
                "lr_scale": fg_map_lr / base_lr,
            })
        if fg_top_bb_params:
            optimizer_params.append({
                "params": fg_top_bb_params,
                "lr": fg_top_bb_lr,
                "lr_scale": fg_top_bb_lr / base_lr,
                "weight_decay": 0.01,
            })
        if fg_bb_params:
            if fg_bb_lr == 0.0:
                for p in fg_bb_params:
                    p.requires_grad_(False)
            else:
                optimizer_params.append({
                    "params": fg_bb_params,
                    "lr": fg_bb_lr,
                    "lr_scale": fg_bb_lr / base_lr,
                })
        if rank == 0:
            print(
                f"FragmentGuided 差分学习率: new_frag+sc={base_lr:.1e} ({len(fg_new_params)}t) | "
                f"lora={fg_lora_lr:.1e} wd=0.01 ({len(fg_lora_params)}t) | "
                f"gates={base_lr * 10.0:.1e} wd=0 ({len(fg_gate_params)}t) | "
                f"out_E={fg_out_lr:.1e} ({len(fg_out_params)}t) | "
                f"s2a_top={fg_s2a_lr:.1e} ({len(fg_s2a_params)}t) | "
                f"top_bb={fg_top_bb_lr:.1e} ({len(fg_top_bb_params)}t) | "
                f"copied_backbone={'FROZEN' if fg_bb_lr == 0.0 else f'{fg_bb_lr:.1e}'} ({len(fg_bb_params)}t)",
                flush=True,
            )
    elif cascade:
        # Keep LoRA and new independent fragment bypass parameters in the
        # main adapter/module param group (full base_lr) instead of throttling them!
        frag_gate_lr = cfg.train.get("fragment_gate_lr")
        denoiser_lora_lr = cfg.train.get("denoiser_lora_lr")
        frag_gate_ids = (
            {
                id(p) for n, p in model.named_parameters()
                if p.requires_grad and (
                    n.endswith(".fragment_attention_gate")
                    or n.endswith(".fragment_edge_gate")
                    or n == "backbone.fragment_film_gate"
                )
            }
            if frag_gate_lr is not None
            else set()
        )
        den_lora_ids = (
            {
                id(p) for n, p in model.named_parameters()
                if p.requires_grad
                and n.startswith("backbone.")
                and (n.endswith(".lora_A") or n.endswith(".lora_B"))
            }
            if denoiser_lora_lr is not None
            else set()
        )
        lora_ids = {
            id(p) for n, p in model.named_parameters()
            if n.endswith(".lora_A") or n.endswith(".lora_B")
            or ".fragment_cross_attention." in n
            or ".fragment_norm." in n
            or n.endswith(".fragment_attention_gate")
            or ".fragment_edge_sum." in n
            or ".fragment_edge_prod." in n
            or ".fragment_edge_prior_proj." in n
            or ".fragment_edge_out." in n
            or n.endswith(".fragment_edge_gate")
            or n.startswith("backbone.fragment_film_proj.")
            or n == "backbone.fragment_film_gate"
            or n.startswith("fragment_film_stat_proj.")
        }
        encoder_base_ids = {
            id(p) for p in model.global_spectrum_encoder.parameters()
            if id(p) not in lora_ids
        }
        backbone_base_ids = {
            id(p) for p in model.backbone.parameters()
            if id(p) not in lora_ids
        }
        trainable = [p for p in model.parameters() if p.requires_grad]
        base_params = [
            p for p in trainable
            if id(p) not in encoder_base_ids
            and id(p) not in backbone_base_ids
            and id(p) not in frag_gate_ids
            and id(p) not in den_lora_ids
        ]
        optimizer_params = [{"params": base_params}]
        if den_lora_ids:
            optimizer_params.append({
                "params": [p for p in trainable if id(p) in den_lora_ids],
                "lr": float(denoiser_lora_lr),
            })
        if frag_gate_ids:
            gate_params = [p for p in trainable if id(p) in frag_gate_ids]
            optimizer_params.append({
                "params": gate_params,
                "lr": float(frag_gate_lr),
                "weight_decay": 0.0,
            })
        backbone_params = [
            p for p in model.backbone.parameters()
            if p.requires_grad and id(p) in backbone_base_ids
        ]
        if backbone_params:
            backbone_lr = float(cfg.train.get("base_diffusion_lr", 2e-6))
            if not 0 < backbone_lr <= base_lr:
                raise ValueError("train.base_diffusion_lr 必须在 (0, train.lr] 内")
            optimizer_params.append({
                "params": backbone_params,
                "lr": backbone_lr,
                "lr_scale": backbone_lr / base_lr,
            })
        encoder_params = [
            p for p in model.global_spectrum_encoder.parameters()
            if p.requires_grad and id(p) in encoder_base_ids
        ]
        if encoder_params:
            if encoder_lr is None:
                raise ValueError("级联阶段解冻谱图编码器时必须设置 train.encoder_lr")
            encoder_lr = float(encoder_lr)
            if not 0 < encoder_lr <= base_lr:
                raise ValueError("train.encoder_lr 必须在 (0, train.lr] 内")
            optimizer_params.append({
                "params": encoder_params,
                "lr": encoder_lr,
                "lr_scale": encoder_lr / base_lr,
            })
    elif encoder_lr is not None and not bool(cfg.model.get("freeze_spectrum_encoder", False)):
        encoder_lr = float(encoder_lr)
        if str(cfg.model.ablation) != "global_only" or not 0 < encoder_lr <= base_lr:
            raise ValueError("train.encoder_lr 仅支持 global_only 未冻结编码器，且须在 (0, train.lr] 内")
        encoder_ids = {id(p) for p in model.global_spectrum_encoder.parameters()}
        base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
        encoder_params = [p for p in model.global_spectrum_encoder.parameters() if p.requires_grad]
        optimizer_params = [
            {"params": base_params},
            {"params": encoder_params, "lr": encoder_lr, "lr_scale": encoder_lr / base_lr},
        ]
    else:
        optimizer_params = (p for p in model.parameters() if p.requires_grad)
    adamw_kwargs = {
        "lr": float(cfg.train.lr),
        "weight_decay": float(cfg.train.get("weight_decay", 1e-4)),
    }
    if device.type == "cuda":
        adamw_kwargs["foreach"] = True
    optimizer = torch.optim.AdamW(optimizer_params, **adamw_kwargs)
    start_epoch = resume_batch_in_epoch = global_step = lr_step = 0
    resume_state = {}
    if warm_start_payload is not None:
        start_epoch = int(warm_start_payload.get("epoch", 0))
        global_step = int(warm_start_payload.get("global_step", 0))
        # Reset local warmup step for cascade adaptation / corrector stages so newly
        # initialized adapters, LoRA, or edge correctors warm up smoothly.
        if training_stage in ("fragment_pretrain", "backbone_adapt", "fragment_guided_train", "corrector_train"):
            lr_step = 0
        else:
            lr_step = global_step
    if args.resume:
        resume_state = resume_payload
        if resume_encoding_changed:
            saved_ablation = resume_state.get("ablation_mode")
            if (saved_ablation is not None
                    and str(saved_ablation) != str(model.ablation)):
                raise ValueError(
                    f"检查点消融模式为 {saved_ablation!r}，当前模型模式为 {model.ablation!r}"
                )
            compatible_state = dict(resume_state["model"])
            compatible_state.pop("marginals", None)
            incompatible = model.load_state_dict(compatible_state, strict=False)
            if (incompatible.unexpected_keys
                    or set(incompatible.missing_keys) != {"marginals"}):
                raise ValueError(
                    "切换键表示后，检查点权重不兼容："
                    f"missing={incompatible.missing_keys}, "
                    f"unexpected={incompatible.unexpected_keys}"
                )
            saved_epoch = resume_state.get("epoch")
            if rank == 0:
                print(
                    "键表示已切换：加载网络权重，保留新表示的键类别先验，"
                    "优化器状态已重置。",
                    flush=True,
                )
        else:
            saved_epoch = load_checkpoint(
                model, args.resume,
                None if args.resume_reset_optimizer else optimizer,
            )
            if not args.resume_reset_optimizer:
                for group in optimizer.param_groups:
                    group["fused"] = False
                    if device.type == "cuda":
                        group["foreach"] = True
                for st in optimizer.state.values():
                    if isinstance(st, dict) and isinstance(st.get("step"), torch.Tensor):
                        st["step"] = st["step"].cpu()
        if args.resume_reset_optimizer and rank == 0:
            print("续训将使用新初始化的优化器状态。", flush=True)
        if "batch_in_epoch" in resume_state:
            start_epoch = int(resume_state.get("epoch", 0))
            resume_batch_in_epoch = int(resume_state.get("batch_in_epoch", 0))
        else:
            start_epoch = int(saved_epoch or 0)
        global_step = int(resume_state.get("global_step", 0))
        lr_step = int(resume_state.get("lr_step", global_step))
        rank_rng_states = resume_state.get("rng_state_by_rank")
        if (isinstance(rank_rng_states, list)
                and len(rank_rng_states) == world_size
                and isinstance(rank_rng_states[rank], dict)):
            restore_rng_state(rank_rng_states[rank], device)
            if rank == 0:
                print(
                    f"从 epoch 边界检查点恢复各 rank RNG 状态（world_size={world_size}）。",
                    flush=True,
                )
        elif rank == 0:
            print(
                "检查点没有完整的逐 rank RNG 状态；将按 seed 重新初始化随机流，"
                "此续跑不保证与中断前逐步一致。",
                flush=True,
            )
        if args.resume_restart_epoch and resume_batch_in_epoch:
            if rank == 0:
                print(
                    "续训从当前轮开头重新遍历数据；当前检查点之后已处理的样本会再次训练。",
                    flush=True,
                )
            resume_batch_in_epoch = 0
    precision_state = {
        "force_fp32": bool(
            resume_state.get("precision_state", {}).get(
                "force_fp32",
                warm_start_payload.get("precision_state", {}).get("force_fp32", False)
                if warm_start_payload is not None else False,
            )
        ),
        "bf16_failure_count": int(
            resume_state.get("precision_state", {}).get(
                "bf16_failure_count",
                warm_start_payload.get("precision_state", {}).get("bf16_failure_count", 0)
                if warm_start_payload is not None else 0,
            )
        ),
    }
    ddp_override = cfg.train.get("ddp_find_unused_parameters", None)
    if ddp_override is not None:
        ddp_find_unused = bool(ddp_override)
    else:
        ddp_find_unused = bool(
            cascade
            and training_stage in (
                "backbone_adapt", "fragment_guided_train", "corrector_train",
                "projection_corrector", "joint_finetune",
            )
        )
    ema_decay = float(cfg.train.get("ema_decay", 0.0))
    model_ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    train_model = (
        DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            find_unused_parameters=ddp_find_unused,
        )
        if distributed else model
    )
    if args.compile and hasattr(torch, "compile"):
        train_model = torch.compile(train_model, dynamic=True)

    base_outdir = str(cfg.general.outdir)
    if args.run_dir:
        run_dir = os.path.abspath(args.run_dir)
    elif args.resume:
        run_dir = os.path.dirname(os.path.abspath(args.resume))
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") if is_main else ""
        if distributed:
            payload = [timestamp]
            dist.broadcast_object_list(payload, src=0, group=control_group)
            timestamp = payload[0]
        run_dir = os.path.join(
            base_outdir,
            training_run_name(cfg, timestamp),
        )
    log_path = None
    if is_main:
        os.makedirs(run_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(run_dir, "run_config.yaml"))
        _log_line(
            log_path,
            f"启动端到端训练: ablation={cfg.model.ablation}, device={device}, world_size={world_size}, "
            f"batch_size_per_gpu={batch_size}, loader_workers_per_gpu={loader_workers}, "
            f"precision={'BF16' if cfg.train.get('amp', True) else 'FP32'}, "
            f"train_source={train_source}, "
            f"warm_start={args.initialize_from_checkpoint or 'none'}",
        )
        if precision_state["force_fp32"]:
            _log_line(log_path, "检查点已记录 BF16 数值异常，续训使用 FP32")
        _log_line(log_path, f"键类别先验: {e_marginals.tolist()}")
        _log_line(
            log_path,
            "注释监督上限: "
            f"peaks={cfg.dataset.max_peaks}, "
            f"candidates_per_peak={cfg.dataset.get('max_candidates_per_peak', 16)}, "
            f"source_mappings_per_candidate={cfg.dataset.get('max_mappings_per_candidate', 16)}, "
            f"loss_mappings_per_candidate={cfg.model.get('loss_max_mappings_per_candidate', 4)}",
        )
        _log_line(
            log_path,
            "局部碎片键预测分块: "
            f"{model.fragment_relation_encoder.local_bond_peak_chunk} peaks/chunk, "
            f"activation_checkpoint_first={model.fragment_relation_encoder.checkpoint_local_bond}, "
            f"activation_checkpoint_final={model.fragment_relation_encoder.activation_checkpoint_local_bond_final}, "
            f"factorized={model.fragment_relation_encoder.factorized_local_bond_decoder}",
        )

    best_val = (
        float("inf") if skip_validation
        else float(resume_state.get("best_val", float("inf")))
    )
    best_epoch = int(resume_state.get("best_epoch", start_epoch))
    best_validation_losses: dict[str, float] = (
        {} if skip_validation
        else dict(resume_state.get("best_validation_losses", {}))
    )
    num_epochs = int(cfg.train.num_epochs)

    def run_stage_diagnostic(label: str) -> None:
        if diagnostic_loader is None or diagnostic_ds is None:
            return
        saved_rng_state = capture_rng_state(device)
        diagnostic_ds.set_epoch(0)
        try:
            set_seed(int(cfg.general.seed) + rank + 871_921)
            values = run_epoch(
                train_model, diagnostic_loader, schedule, transition, None,
                device, cfg, training=False, rank=rank, distributed=distributed,
                description=f"Diagnostic {label}",
                progress_total=args.diagnostic_batches,
                max_batches=args.diagnostic_batches,
                precision_state=dict(precision_state),
            )
        finally:
            restore_rng_state(saved_rng_state, device)
        if is_main:
            diagnostics_path = Path(run_dir) / "stage_diagnostics.json"
            if diagnostics_path.is_file():
                payload = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            else:
                payload = {
                    "schema_version": 1,
                    "stage": training_stage,
                    "seed": int(cfg.general.seed),
                    "diagnostic_split": "fixed deterministic subset of annotated training records; not a held-out validation set",
                    "annotated_records_only": True,
                    "annotation_source": str(train_source),
                    "batches_per_rank": int(args.diagnostic_batches),
                    "batch_size_per_rank": int(batch_size),
                    "world_size": int(world_size),
                    "dataset_epoch": 0,
                    "initialization_checkpoint": (
                        args.initialize_from_checkpoint
                        or args.initialize_from_base
                        or args.resume
                    ),
                    "diagnostics": {},
                }
            payload["diagnostics"][label] = {
                "epoch": int(start_epoch if label == "phase_start" else num_epochs),
                "global_step": int(global_step),
                "seed_rule": "general.seed + 871921 + rank",
                "metrics": values,
            }
            temporary = diagnostics_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, diagnostics_path)
            _log_line(
                log_path,
                f"固定训练注释诊断已写入 {diagnostics_path}: "
                f"{label}, n={values['n_samples']:.0f}, "
                f"L_total={values['L_total']:.5f}",
            )
        if distributed:
            dist.barrier()

    if diagnostic_loader is not None:
        run_stage_diagnostic("phase_start")

    epoch_metrics_path = Path(run_dir) / "epoch_metrics.jsonl"
    def progress_batches(dataset):
        records = dataset._prepared_record_count or (
            dataset._manifest_total_records if dataset.retain_unannotated
            else dataset._num_records
        )
        if not records:
            return None
        if dataset._rank_shard_paths is not None:
            shard_count = len(dataset._rank_shard_paths)
            rows_per_shard = (records + shard_count - 1) // shard_count
            return ((rows_per_shard + batch_size - 1) // batch_size) * shards_per_rank
        return (records + world_size * batch_size - 1) // (world_size * batch_size)

    train_progress_total = progress_batches(train_ds)
    val_progress_total = progress_batches(val_ds) if val_ds is not None else None
    requested_warmup = max(0, int(cfg.train.get("warmup_steps", 0)))
    planned_batches = min(train_progress_total, args.max_train_batches) if (
        train_progress_total is not None and args.max_train_batches is not None
    ) else train_progress_total or args.max_train_batches
    grad_accum_steps = max(1, int(args.grad_accum_steps))
    planned_updates_per_epoch = (
        (planned_batches + grad_accum_steps - 1) // grad_accum_steps
        if planned_batches else None
    )
    remaining_epochs = max(1, num_epochs - start_epoch)
    warmup_steps = min(
        requested_warmup,
        max(1, round(planned_updates_per_epoch * remaining_epochs * 0.05)),
    ) if planned_updates_per_epoch else requested_warmup
    if args.resume and "lr_policy" not in resume_state:
        # Old checkpoints were trained at a fixed learning rate. Keep their
        # continuation behavior; fresh runs use the configured warmup.
        warmup_steps = 0
    elif args.resume:
        warmup_steps = int(resume_state["lr_policy"]["warmup_steps"])
    lr_schedule = str(cfg.train.get("lr_schedule", "constant")).lower()
    min_lr_ratio = float(cfg.train.get("min_lr_ratio", 0.05))
    total_lr_steps = int(planned_updates_per_epoch * remaining_epochs) if planned_updates_per_epoch else 0
    if warm_start_payload is not None and lr_schedule == "cosine":
        # Cosine decay on a new stage should span this stage's steps [0, total_lr_steps].
        lr_step = 0
    if is_main:
        _log_line(
            log_path,
            f"学习率: base={float(cfg.train.lr):g}, schedule={lr_schedule}, "
            f"warmup_updates={warmup_steps}, total_updates={total_lr_steps}, "
            f"ema_decay={ema_decay}, grad_accum={grad_accum_steps}, "
            f"effective_batch={world_size * batch_size * grad_accum_steps}",
        )
    base_ref_model = None
    base_kl_w_cfg = float(cfg.model.get("backbone_adapt_base_kl_weight", 0.0))
    base_ref_ckpt_cfg = cfg.model.get("backbone_adapt_base_ref_checkpoint", None)
    if training_stage == "backbone_adapt" and base_kl_w_cfg > 0.0 and base_ref_ckpt_cfg:
        ref_cfg = OmegaConf.load(Path(str(base_ref_ckpt_cfg)).parent / "run_config.yaml")
        ref_payload = torch.load(str(base_ref_ckpt_cfg), map_location="cpu", weights_only=False)
        base_ref_model = FEGDiffModel(ref_cfg, ref_payload["model"]["marginals"], device).to(device)
        base_ref_model.load_state_dict(ref_payload["model"], strict=False)
        base_ref_model.eval()
        for p_ref in base_ref_model.parameters():
            p_ref.requires_grad_(False)
        if rank == 0:
            _log_line(
                log_path,
                f"已加载冻结 Base KL 参照模型: {base_ref_ckpt_cfg} (kl_weight={base_kl_w_cfg})",
            )

    fg_spec_drop_base = float(cfg.model.get("fragment_guided_spec_drop_prob", 0.0))
    fg_spec_drop_anneal_ratio = float(cfg.model.get("fragment_guided_spec_drop_anneal_ratio", 0.0))
    for epoch in range(start_epoch, num_epochs):
        if (
            training_stage == "fragment_guided_train"
            and fg_spec_drop_base > 0.0
            and fg_spec_drop_anneal_ratio > 0.0
        ):
            stage_ep_idx = epoch - start_epoch
            stage_ep_tot = max(1, num_epochs - start_epoch)
            cur_sd = (
                fg_spec_drop_base
                if stage_ep_idx < int(round(stage_ep_tot * fg_spec_drop_anneal_ratio))
                else 0.0
            )
            cfg.model["fragment_guided_spec_drop_prob"] = cur_sd
            model.cfg["fragment_guided_spec_drop_prob"] = cur_sd
            if is_main:
                _log_line(log_path, f"[Curriculum] epoch {epoch + 1}/{num_epochs}: spec_drop_prob={cur_sd:.2f}")
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)

        def save_step_checkpoint(batch_cursor: int, batches_processed: int) -> None:
            step = global_step + batches_processed
            if rank != 0 or step < 1 or step % checkpoint_every_steps:
                return
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "batch_in_epoch": batch_cursor,
                "global_step": step,
                "lr_step": lr_step + batches_processed,
                "precision_state": dict(precision_state),
                "lr_policy": {"warmup_steps": warmup_steps},
                "ablation_mode": str(cfg.model.ablation),
                "kekulize_aromatic_bonds": current_kekule_mode,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "best_validation_losses": best_validation_losses,
                "rng_checkpoint_scope": "mid_epoch_rank0_without_all_rank_rng",
            }
            _atomic_save(payload, os.path.join(run_dir, "latest.pt"))
            step_path = os.path.join(run_dir, f"checkpoint_step_{step:08d}.pt")
            _atomic_save(payload, step_path)
            _prune_step_checkpoints(run_dir)
            _log_line(
                log_path,
                f"中途检查点已保存: step={step}, batch={batch_cursor}",
                echo=False,
            )

        train_losses = run_epoch(
            train_model, train_loader, schedule, transition, optimizer, device, cfg,
            training=True, rank=rank, distributed=distributed,
            uneven_inputs=True,
            description=f"Train {epoch + 1}/{num_epochs}",
            progress_total=train_progress_total,
            initial_batch=resume_batch_in_epoch if epoch == start_epoch else 0,
            step_callback=save_step_checkpoint,
            max_batches=args.max_train_batches,
            precision_state=precision_state,
            global_step_start=lr_step,
            warmup_steps=warmup_steps,
            total_lr_steps=total_lr_steps,
            lr_schedule=lr_schedule,
            min_lr_ratio=min_lr_ratio,
            ema=model_ema,
            profile_steps=args.profile_steps,
            profile_summary_path=(
                os.path.join(run_dir, f"train_profile_rank{rank}.json")
                if args.profile_steps > 0 else None
            ),
            base_ref_model=base_ref_model,
            python_profile_steps=args.python_profile_steps,
            python_profile_summary_path=(
                os.path.join(run_dir, f"python_profile_rank{rank}.json")
                if args.python_profile_steps > 0 else None
            ),
            grad_accum_steps=grad_accum_steps,
        )
        global_step += int(train_losses["n_updates"])
        lr_step += int(train_losses["n_updates"])
        resume_batch_in_epoch = 0
        val_losses = {}
        if val_loader is not None:
            val_ctx = model_ema.apply_to(model) if model_ema is not None else nullcontext()
            with val_ctx:
                val_losses = run_epoch(
                    model, val_loader, schedule, transition, None, device, cfg,
                    training=False, rank=rank, distributed=distributed,
                    description=f"Validation {epoch + 1}/{num_epochs}",
                    progress_total=val_progress_total,
                    max_batches=args.max_val_batches,
                    precision_state=precision_state,
                )
        local_rng_state = capture_rng_state(device)
        if distributed:
            rng_state_by_rank = [None for _ in range(world_size)]
            dist.all_gather_object(
                rng_state_by_rank, local_rng_state, group=control_group
            )
        else:
            rng_state_by_rank = [local_rng_state]
        if is_main:
            log = {f"train/{key}": value for key, value in train_losses.items()}
            log.update({f"val/{key}": value for key, value in val_losses.items()})
            log_str = "  ".join(f"{key}={value:.4f}" for key, value in log.items())
            _log_line(log_path, f"[epoch {epoch + 1}/{num_epochs}] {log_str}")
            epoch_record = {
                "stage": training_stage,
                "epoch": int(epoch + 1),
                "global_step": int(global_step),
                "train": train_losses,
                "validation": val_losses or None,
            }
            with epoch_metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")
            if training_stage in ("backbone_adapt", "fragment_guided_train"):
                val_total = (
                    val_losses.get("L_base", val_losses.get("L_total", float("inf")))
                    + 0.10 * val_losses.get("L_diff_bond", 0.0)
                )
            elif training_stage == "corrector_train":
                val_total = (
                    val_losses.get("L_diff", val_losses.get("L_total", float("inf")))
                    + 0.05 * val_losses.get("L_diff_bond", 0.0)
                    + 0.25 * val_losses.get("L_correction_no_harm", 0.0)
                )
            else:
                val_total = val_losses.get("L_total", float("inf"))
            if skip_validation or val_total < best_val:
                if not skip_validation:
                    best_val = val_total
                best_epoch = epoch + 1
                best_validation_losses = dict(val_losses) if not skip_validation else {}
                best_state = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "batch_in_epoch": 0,
                    "global_step": global_step,
                    "lr_step": lr_step,
                    "precision_state": dict(precision_state),
                    "lr_policy": {"warmup_steps": warmup_steps},
                    "ablation_mode": str(cfg.model.ablation),
                    "kekulize_aromatic_bonds": current_kekule_mode,
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "best_validation_losses": best_validation_losses,
                    "initialization_checkpoint": args.initialize_from_checkpoint,
                    "rng_state_by_rank": rng_state_by_rank,
                    "rng_checkpoint_scope": "after_epoch_validation",
                }
                _atomic_save(best_state, os.path.join(run_dir, "best.pt"))
                if model_ema is not None:
                    with model_ema.apply_to(model):
                        ema_best_state = {**best_state, "model": model.state_dict()}
                        _atomic_save(ema_best_state, os.path.join(run_dir, "ema_best.pt"))
            latest_state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "batch_in_epoch": 0,
                "global_step": global_step,
                "lr_step": lr_step,
                "precision_state": dict(precision_state),
                "lr_policy": {"warmup_steps": warmup_steps},
                "ablation_mode": str(cfg.model.ablation),
                "kekulize_aromatic_bonds": current_kekule_mode,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "best_validation_losses": best_validation_losses,
                "initialization_checkpoint": args.initialize_from_checkpoint,
                "rng_state_by_rank": rng_state_by_rank,
                "rng_checkpoint_scope": "after_epoch_validation",
            }
            _atomic_save(latest_state, os.path.join(run_dir, "latest.pt"))
            _atomic_save(latest_state, os.path.join(run_dir, "last_epoch.pt"))
            if model_ema is not None:
                with model_ema.apply_to(model):
                    ema_latest_state = {**latest_state, "model": model.state_dict()}
                    _atomic_save(ema_latest_state, os.path.join(run_dir, "ema_last.pt"))
            if (epoch + 1) % int(cfg.train.save_interval) == 0 or epoch == num_epochs - 1:
                ckpt = os.path.join(run_dir, f"checkpoint_epoch{epoch + 1}.pt")
                _atomic_save(latest_state, ckpt)
                if model_ema is not None:
                    with model_ema.apply_to(model):
                        ema_ep_state = {**latest_state, "model": model.state_dict()}
                        _atomic_save(ema_ep_state, os.path.join(run_dir, f"ema_epoch{epoch + 1}.pt"))
                _log_line(log_path, f"检查点已保存: {ckpt}")
        if distributed:
            dist.barrier()

    if diagnostic_loader is not None:
        run_stage_diagnostic("phase_end")

    if test_loader is not None:
        best_checkpoint = os.path.join(run_dir, "best.pt")
        if os.path.isfile(best_checkpoint):
            load_checkpoint(model, best_checkpoint)
        test_losses = run_epoch(
            model, test_loader, schedule, transition, None, device, cfg,
            training=False, rank=rank, distributed=distributed,
        )
        if is_main:
            _log_line(
                log_path,
                "[test] " + "  ".join(f"{key}={value:.4f}" for key, value in test_losses.items()),
            )
    else:
        test_losses = None
    if is_main:
        metrics_payload = {
            "experiment": experiment_signature(cfg),
            "task": "spectrum_conditioned_graph_diffusion",
            "ablation_mode": str(cfg.model.ablation),
            "seed": int(cfg.general.seed),
            "best_epoch": best_epoch,
            "best_validation_loss": None if skip_validation else best_val,
            "metrics": best_validation_losses,
            "test_metrics": test_losses,
            "checkpoint": "best.pt",
        }
        with open(os.path.join(run_dir, "eval_metrics.json"), "w", encoding="utf-8") as stream:
            json.dump(metrics_payload, stream, ensure_ascii=False, indent=2)
        suffix = "日志和检查点" if log_path is not None else "检查点"
        _log_line(log_path, f"训练结束，{suffix}目录: {run_dir}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
