"""FragGrounding-Verifier (Stage 4 Reranker v3): Peak-to-Subgraph Dense Grounding Verifier.

100% differentiated from FRIGID (zero forward MS/MS simulator / zero ICEBERG).
Reuses the v2 1-hop positional near-isomer & 1/2-bond BDE cleavage cache, and adds
30x denser per-peak physical supervision directly from NIST20 train_annotation.jsonl.gz:
  1. L_atom_ground (BCE): bilinear Peak-Atom grounding head supervised by the exact
     annotated fragment atom subset V_k* of each matched peak k on the true molecule.
  2. L_peak_verify (BCE + intensity-weighted ranking): per-peak verification score v_k(G)
     supervised to be 1 on annotated fragment peaks of G* and 0 on unexplainable peaks
     of hard negative isomers, plus SmoothL1 relative-intensity importance head.
  3. Joint inference score combining global pair verification + intensity-weighted
     per-peak subgraph grounding score + dual-tower cosine + BDE physics + freq.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from src.reranker.phys_xattn_verifier import (
    ATOM_DIM,
    BOND_DIM,
    FP_DIM,
    MAX_FRAGS,
    BiasedCrossAttnBlock,
    FourierMassEncoder,
    GINEBlock,
    collate_mols_v2,
    collate_specs,
    compute_gpu_cleavage_alignment,
    featurize_mol_v2,
    featurize_spectrum,
    sample_mixed_hard_negatives,
)


def extract_peak_grounding_targets(
    train_ann: Path,
    tr_pairs: list[tuple[dict, int]],
    tr_mols: list[dict],
    gt_cache_pt: Path,
    rank: int,
    is_ddp: bool,
) -> list[dict[str, Any]]:
    """Parse exact per-peak annotated fragment atom subsets from train_annotation.jsonl.gz."""
    if rank == 0 and not gt_cache_pt.exists():
        t0 = time.perf_counter()
        print("[Data v3] Extracting dense per-peak fragment atom grounding targets from train_annotation.jsonl.gz...", flush=True)
        # Map (smi, round(prec_mz, 2), n_peaks) -> list of (mz, atom_indices_set)
        # Since tr_pairs was built in exact line order of train_annotation.jsonl.gz, we stream in order!
        grounding_list: list[dict[str, Any]] = []
        tr_idx = 0
        matched_peaks_total = 0
        specs_with_ann = 0
        opener = gzip.open if str(train_ann).endswith(".gz") else open
        with opener(train_ann, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                orig = rec.get("original_record") or rec
                smi = orig.get("smiles")
                if not smi:
                    continue
                if tr_idx >= len(tr_pairs):
                    break
                spec_feat, mid = tr_pairs[tr_idx]
                # Align in case a rare invalid smiles was skipped when building tr_pairs
                # Note: multiple stereo SMILES share the same ik14/mid, so match by precursor_mz + formula!
                orig_prec = float(orig.get("precursor_mz") or 0.0) / 1000.0
                if abs(orig_prec - float(spec_feat["prec_mz"])) > 1e-4:
                    continue
                tr_idx += 1
                n_atoms = int(tr_mols[mid]["x"].shape[0])
                # Collect annotated fragment peaks: (mz, list_of_atom_indices)
                ann_by_mz: list[tuple[float, list[int]]] = []
                for pa in rec.get("peak_annotations") or []:
                    cands = pa.get("candidates") or []
                    if not cands:
                        continue
                    pmz = float(pa.get("mz") or 0.0)
                    chosen_atoms = None
                    for c in cands:
                        if c.get("candidate_role") == "precursor":
                            continue
                        idxs = c.get("atom_indices_original_smiles")
                        if not idxs:
                            occs = c.get("candidate_occurrences") or []
                            if occs and isinstance(occs[0], dict):
                                idxs = occs[0].get("atom_indices_original_smiles")
                        if idxs and isinstance(idxs, list):
                            valid_idxs = [int(a) for a in idxs if 0 <= int(a) < n_atoms]
                            if valid_idxs:
                                chosen_atoms = valid_idxs
                                break
                    if chosen_atoms:
                        ann_by_mz.append((pmz, chosen_atoms))

                # Match against selected 64 peaks in spec_feat["p_mz"]
                p_mz = spec_feat["p_mz"]
                p_mask = spec_feat["p_mask"]
                peak_entries = []  # list of (peak_slot_idx, atom_indices_list)
                for p_i in range(len(p_mz)):
                    if not p_mask[p_i]:
                        continue
                    mz_i = float(p_mz[p_i])
                    best_atoms = None
                    best_d = 0.02
                    for amz, atoms in ann_by_mz:
                        d = abs(amz - mz_i)
                        if d < best_d:
                            best_d = d
                            best_atoms = atoms
                    if best_atoms is not None:
                        peak_entries.append((p_i, best_atoms))
                if peak_entries:
                    specs_with_ann += 1
                    matched_peaks_total += len(peak_entries)
                grounding_list.append({"entries": peak_entries})

        # Pad if any mismatch at tail
        while len(grounding_list) < len(tr_pairs):
            grounding_list.append({"entries": []})
        torch.save(grounding_list, gt_cache_pt)
        print(
            f"[Data v3] Extracted dense grounding for {specs_with_ann}/{len(tr_pairs)} specs "
            f"(avg {matched_peaks_total/max(specs_with_ann,1):.1f} annotated peaks/spec, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    if is_ddp:
        dist.barrier()
    return torch.load(gt_cache_pt, map_location="cpu", weights_only=False)


class FragGroundingVerifier(nn.Module):
    def __init__(self, dim: int = 256, num_adducts: int = 64, dropout: float = 0.25):
        super().__init__()
        self.dim = dim
        self.heads = 8
        self.fourier_mz = FourierMassEncoder(32)
        self.fourier_nl = FourierMassEncoder(32)
        self.peak_in = nn.Sequential(
            nn.Linear(11 + 64 + 64, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.adduct_emb = nn.Embedding(num_adducts, dim)
        self.ion_emb = nn.Embedding(2, dim)
        self.meta_proj = nn.Linear(2, dim)
        self.spec_cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=self.heads, dim_feedforward=dim * 2, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.spec_encoder = nn.TransformerEncoder(enc_layer, num_layers=3)

        self.atom_in = nn.Linear(ATOM_DIM, dim)
        self.bond_in = nn.Linear(BOND_DIM, dim)
        self.gine_layers = nn.ModuleList([GINEBlock(dim, dropout=dropout) for _ in range(3)])
        self.fp_encoder = nn.Sequential(
            nn.Linear(FP_DIM, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

        self.spec_tower = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.mol_tower = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

        # Physics alignment injections
        self.peak_phys_proj = nn.Sequential(nn.Linear(6, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
        self.bias_proj = nn.Linear(3, self.heads)
        self.p2g_layers = nn.ModuleList([BiasedCrossAttnBlock(dim, heads=self.heads, dropout=dropout) for _ in range(2)])
        self.g2p_layers = nn.ModuleList([BiasedCrossAttnBlock(dim, heads=self.heads, dropout=dropout) for _ in range(2)])

        # Dense Head 1: Per-Peak -> Atom Subgraph Grounding (bilinear)
        self.ground_p = nn.Linear(dim, dim // 2)
        self.ground_g = nn.Linear(dim, dim // 2)
        self.ground_phys = nn.Linear(3, 1)

        # Dense Head 2: Per-Peak Verification & Intensity Importance Head
        self.peak_verify_head = nn.Sequential(
            nn.LayerNorm(dim + 6),
            nn.Linear(dim + 6, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 2),  # [verify_logit, pred_sqrt_intensity]
        )

        # Global Pair Verification Head
        self.pair_head = nn.Sequential(
            nn.LayerNorm(dim * 4 + 9),
            nn.Linear(dim * 4 + 9, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )

    def encode_spec(self, spec: dict[str, torch.Tensor], peak_drop_p: float = 0.0):
        B, K = spec["p_mz"].shape
        p_mask = spec["p_mask"]
        if self.training and peak_drop_p > 0.0:
            keep = (torch.rand_like(spec["p_mz"]) >= peak_drop_p) | (~p_mask)
            has_any = (p_mask & keep).any(dim=-1, keepdim=True)
            p_mask = torch.where(has_any, p_mask & keep, p_mask)

        x = torch.cat([spec["p_feat"], self.fourier_mz(spec["p_mz"]), self.fourier_nl(spec["p_nl"])], dim=-1)
        h_p = self.peak_in(x)
        meta = (
            self.adduct_emb(spec["adduct_id"].clamp(0, self.adduct_emb.num_embeddings - 1))
            + self.ion_emb(spec["ion_mode"].clamp(0, 1))
            + self.meta_proj(torch.stack([spec["prec_mz"], spec["ce"]], dim=-1))
        )
        cls_tok = self.spec_cls.expand(B, -1, -1) + meta.unsqueeze(1)
        seq = torch.cat([cls_tok, h_p], dim=1)
        pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=p_mask.device), ~p_mask], dim=1)
        h_seq = self.spec_encoder(seq, src_key_padding_mask=pad_mask)
        z_s = F.normalize(self.spec_tower(h_seq[:, 0]), dim=-1)
        return h_seq, pad_mask, z_s, p_mask

    def encode_mol(self, mol: dict[str, Any]):
        h_flat = self.atom_in(mol["flat_x"])
        e_flat = self.bond_in(mol["flat_e"]) if mol["flat_e"].numel() > 0 else mol["flat_e"].new_zeros((0, self.dim))
        for layer in self.gine_layers:
            h_flat = layer(h_flat, mol["flat_src"], mol["flat_dst"], e_flat)
        B = len(mol["offsets"])
        max_n = mol["max_n"]
        h_atoms = h_flat.new_zeros((B, max_n, self.dim))
        for b, off, n in mol["offsets"]:
            h_atoms[b, :n] = h_flat[off: off + n]
        h_fp = self.fp_encoder(mol["fp"])
        seq = torch.cat([h_fp.unsqueeze(1), h_atoms], dim=1)
        pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=h_atoms.device), ~mol["node_mask"]], dim=1)
        node_f = mol["node_mask"].float().unsqueeze(-1)
        atom_mean = (h_atoms * node_f).sum(dim=1) / node_f.sum(dim=1).clamp_min(1.0)
        z_m = F.normalize(self.mol_tower(torch.cat([h_fp, atom_mean], dim=-1)), dim=-1)
        return seq, pad_mask, z_m

    def cross_verify(
        self,
        h_s: torch.Tensor, s_pad: torch.Tensor, p_int: torch.Tensor, z_s: torch.Tensor,
        h_m: torch.Tensor, m_pad: torch.Tensor, z_m: torch.Tensor,
        peak_phys: torch.Tensor,  # (BK, P, 6)
        M_kv: torch.Tensor,       # (BK, P, N, 3)
        compute_atom_ground: bool = False,
    ) -> dict[str, torch.Tensor]:
        BK, Kp1, D = h_s.shape
        Np1 = h_m.shape[1]
        phys_emb = self.peak_phys_proj(peak_phys)
        p = torch.cat([h_s[:, :1], h_s[:, 1:] + phys_emb], dim=1)
        g = h_m

        raw_bias = self.bias_proj(M_kv).permute(0, 3, 1, 2)
        p2g_bias = raw_bias.new_zeros((BK, self.heads, Kp1, Np1))
        p2g_bias[:, :, 1:, 1:] = raw_bias
        g2p_bias = p2g_bias.transpose(-1, -2)

        for p2g, g2p in zip(self.p2g_layers, self.g2p_layers):
            p_new = p2g(p, g, m_pad, attn_bias=p2g_bias)
            g_new = g2p(g, p, s_pad, attn_bias=g2p_bias)
            p, g = p_new, g_new

        p_toks = p[:, 1:]  # (BK, P, D)
        g_toks = g[:, 1:]  # (BK, N, D)

        # Per-peak verification & intensity prediction
        pv_out = self.peak_verify_head(torch.cat([p_toks, peak_phys], dim=-1))  # (BK, P, 2)
        peak_verify_logit = pv_out[..., 0]  # (BK, P)
        peak_pred_int = pv_out[..., 1]      # (BK, P)

        valid_p = (~s_pad[:, 1:]).float()
        w_p = (torch.sqrt(p_int.clamp_min(0.0)) * valid_p)
        w_p = w_p / w_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
        p_pool = (p_toks * w_p.unsqueeze(-1)).sum(dim=1)

        valid_g = (~m_pad[:, 1:]).float()
        g_pool = (g_toks * valid_g.unsqueeze(-1)).sum(dim=1) / valid_g.sum(dim=1, keepdim=True).clamp_min(1.0)

        peak_verify_sum = (peak_verify_logit * w_p).sum(dim=1)  # (BK,)
        phys_w = (peak_phys * w_p.unsqueeze(-1)).sum(dim=1)
        any_hit = ((peak_phys[..., 0] > 0.5) | (peak_phys[..., 1] > 0.5)).float()
        unexp_int = ((1.0 - any_hit) * w_p).sum(dim=1, keepdim=True)
        cos_sim = (z_s * z_m).sum(dim=-1, keepdim=True)

        feat = torch.cat([
            p[:, 0], g[:, 0], p_pool, g_pool,
            phys_w, unexp_int, cos_sim, peak_verify_sum.unsqueeze(-1),
        ], dim=-1)
        global_logit = self.pair_head(feat).squeeze(-1)

        res = {
            "global_logit": global_logit,
            "peak_verify_sum": peak_verify_sum,
            "peak_verify_logit": peak_verify_logit,
            "peak_pred_int": peak_pred_int,
        }
        if compute_atom_ground:
            # Bilinear Peak-to-Atom grounding logits: (BK, P, N)
            gp = self.ground_p(p_toks)
            gg = self.ground_g(g_toks)
            scale = 1.0 / math.sqrt(gp.shape[-1])
            atom_logits = torch.einsum("bpd,bnd->bpn", gp, gg) * scale + self.ground_phys(M_kv).squeeze(-1)
            res["atom_ground_logits"] = atom_logits
        return res


@torch.no_grad()
def evaluate_on_candidate_pool_v3(
    model: FragGroundingVerifier,
    adduct_vocab: dict[str, int],
    test_input_jsonl: Path,
    gt_jsonl: Path,
    shard_dir: Path,
    device: torch.device,
    mol_cache: dict[str, dict | None],
) -> dict[str, Any]:
    model.eval()
    gt_rows = [json.loads(l) for l in open(gt_jsonl) if l.strip()]
    in_rows = [json.loads(l) for l in open(test_input_jsonl) if l.strip()]

    by_idx = {}
    for p in sorted(shard_dir.glob("*.progress.jsonl")):
        m = re.search(r"_s(\d+)\.json\.progress\.jsonl$", p.name)
        sid = int(m.group(1)) if m else 0
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l)
            gidx = sid + 16 * int(r["input_index"])
            by_idx[gidx] = r.get("ranked_candidates") or []

    hit_records = []
    for i, (gt, inp) in enumerate(zip(gt_rows, in_rows)):
        gt_ik = gt["target_inchikey"].split("-")[0]
        raw_cands = by_idx.get(i, [])
        seen = set()
        uniq = []
        hit = False
        for c in raw_cands:
            smi = c.get("smiles") if isinstance(c, dict) else c
            if not smi:
                continue
            if smi not in mol_cache:
                mol_cache[smi] = featurize_mol_v2(smi)
            mf = mol_cache[smi]
            if mf is None or mf["ik14"] in seen:
                continue
            seen.add(mf["ik14"])
            freq = int(c.get("candidate_frequency", 1)) if isinstance(c, dict) else 1
            uniq.append((mf, len(uniq), freq))
            if mf["ik14"] == gt_ik:
                hit = True
        if hit:
            hit_records.append((gt_ik, featurize_spectrum(inp, adduct_vocab), uniq[:100]))

    scored_pools = []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for gt_ik, s_feat, uniq in hit_records:
            spec_b = collate_specs([s_feat], device)
            h_s, s_pad, z_s, p_mask = model.encode_spec(spec_b, peak_drop_p=0.0)
            m_feats = [u[0] for u in uniq]
            K = len(m_feats)
            mol_b = collate_mols_v2(m_feats, device)
            h_m, m_pad, z_m = model.encode_mol(mol_b)

            hs_rep = h_s.expand(K, -1, -1)
            spad_rep = s_pad.expand(K, -1)
            pint_rep = spec_b["p_int"].expand(K, -1)
            zs_rep = z_s.expand(K, -1)
            pmz_rep = spec_b["p_mz"].expand(K, -1)
            pnl_rep = spec_b["p_nl"].expand(K, -1)
            pmask_rep = p_mask.expand(K, -1)

            peak_phys, M_kv = compute_gpu_cleavage_alignment(
                pmz_rep, pnl_rep, pmask_rep,
                mol_b["f_mass"], mol_b["f_bde"], mol_b["f_is1"], mol_b["f_mask"],
            )
            out = model.cross_verify(
                hs_rep, spad_rep, pint_rep, zs_rep,
                h_m, m_pad, z_m, peak_phys, M_kv, compute_atom_ground=False,
            )
            gl = out["global_logit"].float().cpu().numpy()
            pv = out["peak_verify_sum"].float().cpu().numpy()
            cs = (zs_rep * z_m).sum(dim=-1).float().cpu().numpy()
            wp = spec_b["p_int"][0].float() * p_mask[0].float()
            wp = wp / wp.sum().clamp_min(1e-6)
            phys_s = (peak_phys[..., 2] * wp.unsqueeze(0)).sum(dim=-1).float().cpu().numpy()
            ranks = np.array([-u[1] for u in uniq], dtype=np.float32)
            lfreq = np.array([math.log1p(u[2]) for u in uniq], dtype=np.float32)
            iks = [u[0]["ik14"] for u in uniq]
            scored_pools.append((gt_ik, iks, gl, pv, cs, phys_s, ranks, lfreq))

    def _eval(fn):
        t1 = t5 = t10 = 0
        mrr = 0.0
        for gt_ik, iks, gl, pv, cs, ph, rk, lf in scored_pools:
            sc = fn(gl, pv, cs, ph, rk, lf)
            order = np.argsort(-sc)
            pos = next((r for r, idx in enumerate(order, 1) if iks[idx] == gt_ik), None)
            if pos is not None:
                if pos <= 1: t1 += 1
                if pos <= 5: t5 += 1
                if pos <= 10: t10 += 1; mrr += 1.0 / pos
        n = len(gt_rows)
        return {"t1": t1, "t5": t5, "t10": t10, "pool": len(scored_pools), "acc1": t1 / n, "acc5": t5 / n, "acc10": t10 / n, "mrr10": mrr / n}

    def _z(x):
        return (x - x.mean()) / max(float(x.std()), 1e-6)

    return {
        "orig_freq": _eval(lambda gl, pv, cs, ph, rk, lf: rk),
        "peak_verify_only": _eval(lambda gl, pv, cs, ph, rk, lf: pv),
        "global_only": _eval(lambda gl, pv, cs, ph, rk, lf: gl),
        "joint_gl_pv_cos": _eval(lambda gl, pv, cs, ph, rk, lf: _z(gl) + 0.6 * _z(pv) + 0.4 * _z(cs)),
        "joint_full_freq": _eval(lambda gl, pv, cs, ph, rk, lf: _z(gl) + 0.6 * _z(pv) + 0.4 * _z(cs) + 0.25 * _z(ph) + 0.35 * _z(lf)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-ann", type=Path, required=True)
    parser.add_argument("--v2-cache-pt", type=Path, required=True)
    parser.add_argument("--test-input-jsonl", type=Path, required=True)
    parser.add_argument("--gt-jsonl", type=Path, required=True)
    parser.add_argument("--eval-shard-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--k-neg", type=int, default=23)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cached = torch.load(args.v2_cache_pt, map_location="cpu", weights_only=False)
    tr_mols, tr_pairs = cached["tr_mols"], cached["tr_pairs"]
    tr_iso_mids, tr_hard_db = cached["tr_iso_mids"], cached["tr_hard_db"]
    tr_real_mids = cached["tr_real_mids"]
    va_mols, va_pairs = cached["va_mols"], cached["va_pairs"]
    adduct_vocab = cached["adduct_vocab"]

    gt_cache_pt = args.out_dir / "nist20_third_v3_grounding.pt"
    tr_grounding = extract_peak_grounding_targets(args.train_ann, tr_pairs, tr_mols, gt_cache_pt, rank, is_ddp)

    tr_by_mass = sorted((tr_mols[m]["mass"], m) for m in tr_real_mids)
    va_by_mass = sorted((m["mass"], i) for i, m in enumerate(va_mols))
    va_by_form = defaultdict(list)
    for i, m in enumerate(va_mols):
        va_by_form[m["formula"]].append(i)
    va_hard_db = {i: [j for j in va_by_form[va_mols[i]["formula"]] if j != i] for i in range(len(va_mols))}

    raw_model = FragGroundingVerifier(dim=256, num_adducts=64, dropout=0.25).to(device)
    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_model
    if rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(f"[Model v3] FragGroundingVerifier params={n_params:.2f}M | DDP world_size={world_size} | k_neg={args.k_neg}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-2)
    steps_per_ep = max(1, (len(tr_pairs) // world_size) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.05)

    best_val_t1 = -1.0
    test_mol_cache: dict[str, dict | None] = {}

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        rng = random.Random(args.seed + ep * 997)
        perm_idx = list(range(len(tr_pairs)))
        rng.shuffle(perm_idx)
        my_idx = perm_idx[rank::world_size]
        tr_list = tr_nce = tr_ag = tr_pv = 0.0
        n_b = 0

        for start in range(0, len(my_idx), args.batch_size):
            b_idx = my_idx[start: start + args.batch_size]
            if len(b_idx) < 8:
                continue
            chunk = [tr_pairs[i] for i in b_idx]
            g_chunk = [tr_grounding[i] for i in b_idx]
            B = len(chunk)
            spec_b = collate_specs([c[0] for c in chunk], device)
            pos_mids = [c[1] for c in chunk]

            cand_rows, uniq_mids, mid_to_local = [], [], {}
            for pm in pos_mids:
                negs = sample_mixed_hard_negatives(pm, tr_mols, tr_iso_mids, tr_hard_db, tr_by_mass, k_neg=args.k_neg)
                row = [pm] + negs
                cand_rows.append(row)
                for m in row:
                    if m not in mid_to_local:
                        mid_to_local[m] = len(uniq_mids)
                        uniq_mids.append(m)

            mol_b = collate_mols_v2([tr_mols[m] for m in uniq_mids], device)
            pos_local = torch.tensor([mid_to_local[pm] for pm in pos_mids], dtype=torch.long, device=device)

            # Build dense positive-pair grounding target tensors: (B, P, max_n) & (B, P)
            P_dim = spec_b["p_mz"].shape[1]
            max_n = mol_b["max_n"]
            gt_atom_mask = torch.zeros((B, P_dim, max_n), dtype=torch.float32)
            gt_peak_ann = torch.zeros((B, P_dim), dtype=torch.float32)
            for bi, g_info in enumerate(g_chunk):
                for p_i, atoms in g_info["entries"]:
                    if p_i < P_dim:
                        gt_peak_ann[bi, p_i] = 1.0
                        for a in atoms:
                            if a < max_n:
                                gt_atom_mask[bi, p_i, a] = 1.0
            gt_atom_mask = gt_atom_mask.to(device)
            gt_peak_ann = gt_peak_ann.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                m_ref = model.module if is_ddp else model
                h_s, s_pad, z_s, p_mask = m_ref.encode_spec(spec_b, peak_drop_p=0.15)
                h_m, m_pad, z_m = m_ref.encode_mol(mol_b)

                scale = m_ref.logit_scale.exp().clamp(max=50.0)
                loss_nce = F.cross_entropy((z_s @ z_m.T) * scale, pos_local, label_smoothing=0.05)

                K_all = 1 + args.k_neg
                flat_m = torch.tensor([mid_to_local[m] for row in cand_rows for m in row], dtype=torch.long, device=device)
                hs_rep = h_s.unsqueeze(1).expand(B, K_all, -1, -1).reshape(B * K_all, h_s.shape[1], -1)
                spad_rep = s_pad.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                pint_rep = spec_b["p_int"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                zs_rep = z_s.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                pmz_rep = spec_b["p_mz"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                pnl_rep = spec_b["p_nl"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                pmask_rep = p_mask.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)

                peak_phys, M_kv = compute_gpu_cleavage_alignment(
                    pmz_rep, pnl_rep, pmask_rep,
                    mol_b["f_mass"][flat_m], mol_b["f_bde"][flat_m], mol_b["f_is1"][flat_m], mol_b["f_mask"][flat_m],
                )
                out = m_ref.cross_verify(
                    hs_rep, spad_rep, pint_rep, zs_rep,
                    h_m[flat_m], m_pad[flat_m], z_m[flat_m],
                    peak_phys, M_kv, compute_atom_ground=False,
                )
                # 1) Global listwise CE + Per-peak sum listwise CE
                gl_logits = out["global_logit"].view(B, K_all)
                pv_sum_logits = out["peak_verify_sum"].view(B, K_all)
                targets = torch.zeros(B, dtype=torch.long, device=device)
                loss_list = F.cross_entropy(gl_logits, targets, label_smoothing=0.05)
                loss_pv_list = F.cross_entropy(pv_sum_logits * 2.0, targets, label_smoothing=0.05)

                # 2) Dense Positive-Pair Atom Grounding + Peak Verification + Intensity Regression
                pos_out = m_ref.cross_verify(
                    h_s, s_pad, spec_b["p_int"], z_s,
                    h_m[pos_local], m_pad[pos_local], z_m[pos_local],
                    peak_phys.view(B, K_all, P_dim, 6)[:, 0],
                    M_kv.view(B, K_all, P_dim, max_n, 3)[:, 0],
                    compute_atom_ground=True,
                )
                # Atom grounding BCE strictly on annotated visible peaks & valid atoms
                ann_visible = (gt_peak_ann > 0.5) & p_mask  # (B, P)
                valid_atoms = mol_b["node_mask"][pos_local]  # (B, max_n)
                ag_mask = ann_visible.unsqueeze(-1) & valid_atoms.unsqueeze(1)  # (B, P, max_n)
                if ag_mask.any():
                    ag_bce = F.binary_cross_entropy_with_logits(
                        pos_out["atom_ground_logits"].float(), gt_atom_mask, reduction="none"
                    )
                    loss_atom_ground = (ag_bce * ag_mask.float()).sum() / ag_mask.float().sum().clamp_min(1.0)
                else:
                    loss_atom_ground = loss_list * 0.0

                # Peak verification BCE on positive (1 on annotated peaks, 0 on unannotated) + SmoothL1 intensity
                pv_bce_pos = F.binary_cross_entropy_with_logits(
                    pos_out["peak_verify_logit"].float(), gt_peak_ann, reduction="none"
                )
                loss_pv_bce = (pv_bce_pos * p_mask.float()).sum() / p_mask.float().sum().clamp_min(1.0)
                # Negative unexplainable peaks should have verify_logit -> 0
                neg_pv_logit = out["peak_verify_logit"].view(B, K_all, P_dim)[:, 1:]
                neg_phys = peak_phys.view(B, K_all, P_dim, 6)[:, 1:]
                neg_unexp = (neg_phys[..., 0] < 0.5) & (neg_phys[..., 1] < 0.5) & p_mask.unsqueeze(1)
                if neg_unexp.any():
                    neg_bce = F.binary_cross_entropy_with_logits(
                        neg_pv_logit.float(), torch.zeros_like(neg_pv_logit, dtype=torch.float32), reduction="none"
                    )
                    loss_pv_bce = loss_pv_bce + 0.5 * (neg_bce * neg_unexp.float()).sum() / neg_unexp.float().sum().clamp_min(1.0)

                int_target = torch.sqrt(spec_b["p_int"].clamp_min(0.0))
                int_err = F.smooth_l1_loss(pos_out["peak_pred_int"].float(), int_target, reduction="none")
                loss_int = (int_err * ann_visible.float()).sum() / ann_visible.float().sum().clamp_min(1.0)

                loss = (
                    loss_list
                    + 0.5 * loss_pv_list
                    + 0.5 * loss_nce
                    + 1.0 * loss_atom_ground
                    + 0.5 * loss_pv_bce
                    + 0.25 * loss_int
                )

            loss.backward()
            if is_ddp:
                for p in raw_model.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_list += float(loss_list.item())
            tr_nce += float(loss_nce.item())
            tr_ag += float(loss_atom_ground.item())
            tr_pv += float(loss_pv_list.item())
            n_b += 1

        if rank == 0:
            raw_model.eval()
            va_t1 = va_t5 = va_tot = 0
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                rng_st = random.getstate()
                random.seed(12345)
                for start in range(0, len(va_pairs), 48):
                    chunk = va_pairs[start: start + 48]
                    B = len(chunk)
                    spec_b = collate_specs([c[0] for c in chunk], device)
                    pos_mids = [c[1] for c in chunk]
                    cand_rows, uniq_mids, mid_to_local = [], [], {}
                    for pm in pos_mids:
                        negs = sample_mixed_hard_negatives(pm, va_mols, {}, va_hard_db, va_by_mass, k_neg=15)
                        row = [pm] + negs
                        cand_rows.append(row)
                        for m in row:
                            if m not in mid_to_local:
                                mid_to_local[m] = len(uniq_mids)
                                uniq_mids.append(m)
                    mol_b = collate_mols_v2([va_mols[m] for m in uniq_mids], device)
                    h_s, s_pad, z_s, p_mask = raw_model.encode_spec(spec_b, peak_drop_p=0.0)
                    h_m, m_pad, z_m = raw_model.encode_mol(mol_b)
                    K_all = 16
                    flat_m = torch.tensor([mid_to_local[m] for row in cand_rows for m in row], dtype=torch.long, device=device)
                    hs_rep = h_s.unsqueeze(1).expand(B, K_all, -1, -1).reshape(B * K_all, h_s.shape[1], -1)
                    spad_rep = s_pad.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    pint_rep = spec_b["p_int"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    zs_rep = z_s.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    pmz_rep = spec_b["p_mz"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    pnl_rep = spec_b["p_nl"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    pmask_rep = p_mask.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    peak_phys, M_kv = compute_gpu_cleavage_alignment(
                        pmz_rep, pnl_rep, pmask_rep,
                        mol_b["f_mass"][flat_m], mol_b["f_bde"][flat_m], mol_b["f_is1"][flat_m], mol_b["f_mask"][flat_m],
                    )
                    out = raw_model.cross_verify(
                        hs_rep, spad_rep, pint_rep, zs_rep,
                        h_m[flat_m], m_pad[flat_m], z_m[flat_m],
                        peak_phys, M_kv, compute_atom_ground=False,
                    )
                    sc = (out["global_logit"] + 0.6 * out["peak_verify_sum"]).view(B, K_all)
                    ranks = (sc[:, 1:] >= sc[:, :1]).sum(dim=1) + 1
                    va_t1 += int((ranks == 1).sum().item())
                    va_t5 += int((ranks <= 5).sum().item())
                    va_tot += B
                random.setstate(rng_st)

            va_acc1 = va_t1 / max(va_tot, 1)
            va_acc5 = va_t5 / max(va_tot, 1)
            print(
                f"[Ep {ep:02d}/{args.epochs}] TR list={tr_list/max(1,n_b):.4f} pv={tr_pv/max(1,n_b):.4f} "
                f"ag={tr_ag/max(1,n_b):.4f} nce={tr_nce/max(1,n_b):.4f} | "
                f"VA 16-way T1={100*va_acc1:.2f}% T5={100*va_acc5:.2f}% ({time.perf_counter()-ep_t0:.1f}s)",
                flush=True,
            )
            if va_acc1 > best_val_t1:
                best_val_t1 = va_acc1
                torch.save({"model": raw_model.state_dict(), "adduct_vocab": adduct_vocab, "epoch": ep, "va_acc1": va_acc1}, args.out_dir / "best_verifier_v3.pt")

            if ep in (3, 6, 10, 15, args.epochs):
                res = evaluate_on_candidate_pool_v3(
                    raw_model, adduct_vocab, args.test_input_jsonl, args.gt_jsonl, args.eval_shard_dir, device, test_mol_cache
                )
                print(f"  [Test885 Pool Eval v3 @ ep {ep:02d}]", flush=True)
                for k, v in res.items():
                    print(
                        f"    {k:<18}: T1={v['t1']:3d} ({100*v['acc1']:5.2f}%) | "
                        f"T5={v['t5']:3d} ({100*v['acc5']:5.2f}%) | T10={v['t10']:3d} ({100*v['acc10']:5.2f}%) | "
                        f"MRR@10={v['mrr10']:.4f}",
                        flush=True,
                    )
                with open(args.out_dir / "test885_rerank_v3_summary.json", "w") as f:
                    json.dump({"epoch": ep, "results": res}, f, indent=2)
        if is_ddp:
            dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
