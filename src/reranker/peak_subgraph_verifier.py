"""Peak-to-Subgraph Bidirectional Cross-Attention Verifier (Stage 4 Reranker).

Trains strictly on the NIST20 train split (zero external data, zero forward MS/MS
simulation) using:
  1. Multi-scale Fourier m/z & neutral-loss Peak Transformer encoder.
  2. 3-layer 2D GINE local-subgraph encoder + multi-radius fingerprint global token.
  3. Dual-tower symmetric InfoNCE (global contrastive alignment) + Bidirectional
     Peak <-> Subgraph Cross-Attention trained with Listwise Cross-Entropy on
     hard same-formula / near-mass / top-confused isomer negatives.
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
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

ATOM_VOCAB = [6, 7, 8, 16, 9, 15, 17, 35, 53, 5, 14]  # C,N,O,S,F,P,Cl,Br,I,B,Si
ATOM_DIM = len(ATOM_VOCAB) + 1 + 6 + 3 + 5 + 4 + 6 + 1  # 37
BOND_DIM = 8
FP_DIM = 1024 + 2048 + 1024 + 167  # 4263


def _parse_ce(val: Any) -> float:
    if val is None:
        return 0.35
    if isinstance(val, (int, float)):
        v = float(val)
        return min(max(v / 100.0, 0.0), 1.5)
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(val))
    if not m:
        return 0.35
    return min(max(float(m.group(1)) / 100.0, 0.0), 1.5)


def featurize_mol(smiles: str) -> dict[str, Any] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    n = mol.GetNumAtoms()
    if n == 0 or n > 128:
        return None

    ri = mol.GetRingInfo()
    atom_rings = [set(r) for r in ri.AtomRings()]
    bond_rings = [set(r) for r in ri.BondRings()]

    x = np.zeros((n, ATOM_DIM), dtype=np.float32)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        idx = ATOM_VOCAB.index(z) if z in ATOM_VOCAB else len(ATOM_VOCAB)
        x[i, idx] = 1.0
        off = len(ATOM_VOCAB) + 1
        deg = min(a.GetDegree(), 5)
        x[i, off + deg] = 1.0
        off += 6
        fc = a.GetFormalCharge()
        x[i, off + (0 if fc < 0 else (1 if fc == 0 else 2))] = 1.0
        off += 3
        nh = min(a.GetTotalNumHs(), 4)
        x[i, off + nh] = 1.0
        off += 5
        hyb = a.GetHybridization()
        h_idx = 0 if hyb == Chem.rdchem.HybridizationType.SP else (
            1 if hyb == Chem.rdchem.HybridizationType.SP2 else (
                2 if hyb == Chem.rdchem.HybridizationType.SP3 else 3
            )
        )
        x[i, off + h_idx] = 1.0
        off += 4
        x[i, off + 0] = 1.0 if a.GetIsAromatic() else 0.0
        x[i, off + 1] = 1.0 if a.IsInRing() else 0.0
        x[i, off + 2] = 1.0 if any(i in r and len(r) == 3 for r in atom_rings) else 0.0
        x[i, off + 3] = 1.0 if any(i in r and len(r) == 4 for r in atom_rings) else 0.0
        x[i, off + 4] = 1.0 if any(i in r and len(r) == 5 for r in atom_rings) else 0.0
        x[i, off + 5] = 1.0 if any(i in r and len(r) == 6 for r in atom_rings) else 0.0
        off += 6
        x[i, off] = a.GetMass() / 100.0

    src_list, dst_list, e_list = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        bf = np.zeros(BOND_DIM, dtype=np.float32)
        if bt == Chem.rdchem.BondType.SINGLE:
            bf[0] = 1.0
        elif bt == Chem.rdchem.BondType.DOUBLE:
            bf[1] = 1.0
        elif bt == Chem.rdchem.BondType.TRIPLE:
            bf[2] = 1.0
        elif bt == Chem.rdchem.BondType.AROMATIC:
            bf[3] = 1.0
        bf[4] = 1.0 if b.GetIsConjugated() else 0.0
        bf[5] = 1.0 if b.IsInRing() else 0.0
        bidx = b.GetIdx()
        bf[6] = 1.0 if any(bidx in r and len(r) == 5 for r in bond_rings) else 0.0
        bf[7] = 1.0 if any(bidx in r and len(r) == 6 for r in bond_rings) else 0.0
        src_list.extend([u, v])
        dst_list.extend([v, u])
        e_list.extend([bf, bf])

    fp1 = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 1, nBits=1024), dtype=np.float32)
    fp2 = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), dtype=np.float32)
    fp3 = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=1024), dtype=np.float32)
    maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    fp = np.concatenate([fp1, fp2, fp3, maccs], axis=0)

    return {
        "x": x,
        "edge_src": np.array(src_list, dtype=np.int64),
        "edge_dst": np.array(dst_list, dtype=np.int64),
        "edge_attr": np.stack(e_list, axis=0) if e_list else np.zeros((0, BOND_DIM), dtype=np.float32),
        "fp": fp,
        "mass": float(rdMolDescriptors.CalcExactMolWt(mol)),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "ik14": MolToInchiKey(mol)[:14],
    }


def featurize_spectrum(
    spec: dict[str, Any],
    adduct_vocab: dict[str, int],
    max_peaks: int = 64,
) -> dict[str, Any]:
    prec_mz = float(spec.get("precursor_mz") or 0.0)
    peaks = spec.get("peaks") or []
    # Keep top-K peaks by intensity
    valid = [(float(p[0]), float(p[1])) for p in peaks if len(p) >= 2 and float(p[1]) > 0]
    valid.sort(key=lambda t: t[1], reverse=True)
    valid = valid[:max_peaks]
    max_int = max((p[1] for p in valid), default=1.0)
    # Sort selected peaks by m/z for clean positional structure
    valid.sort(key=lambda t: t[0])

    k = len(valid)
    p_feat = np.zeros((max_peaks, 10), dtype=np.float32)
    p_mz = np.zeros(max_peaks, dtype=np.float32)
    p_nl = np.zeros(max_peaks, dtype=np.float32)
    p_int = np.zeros(max_peaks, dtype=np.float32)
    p_mask = np.zeros(max_peaks, dtype=np.bool_)

    for idx, (mz, inten) in enumerate(valid):
        rel = inten / max(max_int, 1e-8)
        nl = max(prec_mz - mz, 0.0) if prec_mz > 0 else 0.0
        p_mz[idx] = mz
        p_nl[idx] = nl
        p_int[idx] = rel
        p_mask[idx] = True
        p_feat[idx] = [
            mz / 1000.0,
            math.log1p(max(mz, 0.0)) / 7.0,
            rel,
            math.sqrt(max(rel, 0.0)),
            math.log1p(rel * 100.0) / 5.0,
            nl / 1000.0,
            math.log1p(nl) / 7.0,
            1.0 if abs(prec_mz - mz) < 2.0 else 0.0,
            mz / max(prec_mz, 1.0) if prec_mz > 0 else 0.0,
            float(idx) / max(k, 1),
        ]

    adduct = str(spec.get("precursor_type") or "UNK")
    adduct_id = adduct_vocab.get(adduct, 0)
    ion_mode = 1 if str(spec.get("ion_mode") or "P").upper().startswith("N") else 0
    ce = _parse_ce(spec.get("collision_energy"))
    return {
        "p_feat": p_feat,
        "p_mz": p_mz,
        "p_nl": p_nl,
        "p_int": p_int,
        "p_mask": p_mask,
        "prec_mz": prec_mz / 1000.0,
        "adduct_id": adduct_id,
        "ion_mode": ion_mode,
        "ce": ce,
    }


def collate_mols(mol_list: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    B = len(mol_list)
    max_n = max(m["x"].shape[0] for m in mol_list)
    X = torch.zeros((B, max_n, ATOM_DIM), dtype=torch.float32)
    mask = torch.zeros((B, max_n), dtype=torch.bool)
    FP = torch.stack([torch.from_numpy(m["fp"]) for m in mol_list], dim=0)

    # Batched graph indices for GINE
    flat_x, flat_src, flat_dst, flat_e = [], [], [], []
    batch_node_offsets = []
    offset = 0
    for b, m in enumerate(mol_list):
        n = m["x"].shape[0]
        X[b, :n] = torch.from_numpy(m["x"])
        mask[b, :n] = True
        flat_x.append(torch.from_numpy(m["x"]))
        if len(m["edge_src"]) > 0:
            flat_src.append(torch.from_numpy(m["edge_src"]) + offset)
            flat_dst.append(torch.from_numpy(m["edge_dst"]) + offset)
            flat_e.append(torch.from_numpy(m["edge_attr"]))
        batch_node_offsets.append((b, offset, n))
        offset += n

    return {
        "X_pad": X.to(device),
        "node_mask": mask.to(device),
        "fp": FP.to(device),
        "flat_x": torch.cat(flat_x, dim=0).to(device),
        "flat_src": torch.cat(flat_src, dim=0).to(device) if flat_src else torch.zeros(0, dtype=torch.long, device=device),
        "flat_dst": torch.cat(flat_dst, dim=0).to(device) if flat_dst else torch.zeros(0, dtype=torch.long, device=device),
        "flat_e": torch.cat(flat_e, dim=0).to(device) if flat_e else torch.zeros((0, BOND_DIM), dtype=torch.float32, device=device),
        "offsets": batch_node_offsets,
        "max_n": max_n,
    }


def collate_specs(spec_list: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "p_feat": torch.stack([torch.from_numpy(s["p_feat"]) for s in spec_list]).to(device),
        "p_mz": torch.stack([torch.from_numpy(s["p_mz"]) for s in spec_list]).to(device),
        "p_nl": torch.stack([torch.from_numpy(s["p_nl"]) for s in spec_list]).to(device),
        "p_int": torch.stack([torch.from_numpy(s["p_int"]) for s in spec_list]).to(device),
        "p_mask": torch.stack([torch.from_numpy(s["p_mask"]) for s in spec_list]).to(device),
        "prec_mz": torch.tensor([s["prec_mz"] for s in spec_list], dtype=torch.float32, device=device),
        "adduct_id": torch.tensor([s["adduct_id"] for s in spec_list], dtype=torch.long, device=device),
        "ion_mode": torch.tensor([s["ion_mode"] for s in spec_list], dtype=torch.long, device=device),
        "ce": torch.tensor([s["ce"] for s in spec_list], dtype=torch.float32, device=device),
    }


class FourierMassEncoder(nn.Module):
    """Multi-scale sinusoidal encoding resolving 0.01 Da .. 1000 Da mass differences."""
    def __init__(self, num_freqs: int = 32):
        super().__init__()
        # Frequencies spanning 1000 Da down to 0.05 Da
        freqs = torch.exp(torch.linspace(math.log(2 * math.pi / 1000.0), math.log(2 * math.pi / 0.05), num_freqs))
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class GINEBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.edge_proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm = nn.LayerNorm(dim)
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if src.numel() == 0:
            return self.norm(h + self.mlp((1.0 + self.eps) * h))
        msg = F.relu(h[src] + self.edge_proj(e))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        out = self.mlp((1.0 + self.eps) * h + agg)
        return self.norm(h + out)


class CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_key_padding_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        qn = self.q_norm(q)
        kvn = self.kv_norm(kv)
        out, w = self.attn(qn, kvn, kvn, key_padding_mask=kv_key_padding_mask, need_weights=True)
        q = q + out
        q = q + self.ffn(self.ffn_norm(q))
        return q, w


class PeakSubgraphCrossAttentionVerifier(nn.Module):
    def __init__(self, dim: int = 256, num_adducts: int = 64, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.fourier_mz = FourierMassEncoder(32)
        self.fourier_nl = FourierMassEncoder(32)
        self.peak_in = nn.Sequential(
            nn.Linear(10 + 64 + 64, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.adduct_emb = nn.Embedding(num_adducts, dim)
        self.ion_emb = nn.Embedding(2, dim)
        self.meta_proj = nn.Linear(2, dim)
        self.spec_cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 2, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.spec_encoder = nn.TransformerEncoder(enc_layer, num_layers=3)

        # Molecule 2D GINE + multi-scale FP encoder
        self.atom_in = nn.Linear(ATOM_DIM, dim)
        self.bond_in = nn.Linear(BOND_DIM, dim)
        self.gine_layers = nn.ModuleList([GINEBlock(dim) for _ in range(3)])
        self.fp_encoder = nn.Sequential(
            nn.Linear(FP_DIM, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

        # Dual-tower projection heads (for global InfoNCE)
        self.spec_tower = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.mol_tower = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

        # Bidirectional Peak <-> Subgraph Cross-Attention (2 layers)
        self.p2g_layers = nn.ModuleList([CrossAttnBlock(dim, heads=8, dropout=dropout) for _ in range(2)])
        self.g2p_layers = nn.ModuleList([CrossAttnBlock(dim, heads=8, dropout=dropout) for _ in range(2)])

        self.verify_head = nn.Sequential(
            nn.LayerNorm(dim * 4 + 1),
            nn.Linear(dim * 4 + 1, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def encode_spec(self, spec: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = spec["p_feat"].shape[0]
        f_mz = self.fourier_mz(spec["p_mz"])
        f_nl = self.fourier_nl(spec["p_nl"])
        h_peaks = self.peak_in(torch.cat([spec["p_feat"], f_mz, f_nl], dim=-1))

        meta = (
            self.adduct_emb(spec["adduct_id"].clamp(0, self.adduct_emb.num_embeddings - 1))
            + self.ion_emb(spec["ion_mode"])
            + self.meta_proj(torch.stack([spec["prec_mz"], spec["ce"]], dim=-1))
        )
        cls = self.spec_cls.expand(B, 1, -1) + meta.unsqueeze(1)
        tokens = torch.cat([cls, h_peaks], dim=1)
        pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=tokens.device), ~spec["p_mask"]], dim=1)
        h_spec = self.spec_encoder(tokens, src_key_padding_mask=pad_mask)
        z_spec = F.normalize(self.spec_tower(h_spec[:, 0]), dim=-1)
        return h_spec, pad_mask, z_spec

    def encode_mol(self, mol: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = mol["X_pad"].shape[0]
        max_n = mol["max_n"]
        h_flat = self.atom_in(mol["flat_x"])
        e_flat = self.bond_in(mol["flat_e"]) if mol["flat_e"].numel() > 0 else mol["flat_e"]
        for layer in self.gine_layers:
            h_flat = layer(h_flat, mol["flat_src"], mol["flat_dst"], e_flat)

        h_atoms = torch.zeros((B, max_n, self.dim), dtype=h_flat.dtype, device=h_flat.device)
        for b, off, n in mol["offsets"]:
            h_atoms[b, :n] = h_flat[off:off + n]

        h_fp = self.fp_encoder(mol["fp"])
        atom_mean = (h_atoms * mol["node_mask"].unsqueeze(-1)).sum(dim=1) / mol["node_mask"].sum(dim=1, keepdim=True).clamp_min(1)
        z_mol = F.normalize(self.mol_tower(torch.cat([h_fp, atom_mean], dim=-1)), dim=-1)

        mol_tokens = torch.cat([h_fp.unsqueeze(1), h_atoms], dim=1)
        mol_pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=h_atoms.device), ~mol["node_mask"]], dim=1)
        return mol_tokens, mol_pad_mask, z_mol

    def cross_score(
        self,
        h_spec: torch.Tensor,
        spec_pad_mask: torch.Tensor,
        p_int: torch.Tensor,
        z_spec: torch.Tensor,
        h_mol: torch.Tensor,
        mol_pad_mask: torch.Tensor,
        z_mol: torch.Tensor,
    ) -> torch.Tensor:
        hs, hm = h_spec, h_mol
        for p2g, g2p in zip(self.p2g_layers, self.g2p_layers):
            hs_new, _ = p2g(hs, hm, mol_pad_mask)
            hm_new, _ = g2p(hm, hs, spec_pad_mask)
            hs, hm = hs_new, hm_new

        # Intensity-weighted peak-grounded evidence + CLS
        w = p_int * (~spec_pad_mask[:, 1:]).float()
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        z_p2g = 0.5 * hs[:, 0] + 0.5 * (hs[:, 1:] * w.unsqueeze(-1)).sum(dim=1)

        m_valid = (~mol_pad_mask[:, 1:]).float()
        z_g2p = 0.5 * hm[:, 0] + 0.5 * (hm[:, 1:] * m_valid.unsqueeze(-1)).sum(dim=1) / m_valid.sum(dim=1, keepdim=True).clamp_min(1.0)

        cos_sim = (z_spec * z_mol).sum(dim=-1, keepdim=True)
        feat = torch.cat([z_p2g, z_g2p, z_p2g * z_g2p, (z_p2g - z_g2p).abs(), cos_sim], dim=-1)
        return self.verify_head(feat).squeeze(-1)


def load_nist_annotation_split(jsonl_gz_path: Path, adduct_vocab: dict[str, int] | None = None):
    build_vocab = adduct_vocab is None
    if build_vocab:
        adduct_vocab = {"UNK": 0}
    mols: list[dict[str, Any]] = []
    mol_by_smi: dict[str, int] = {}
    pairs: list[tuple[dict[str, Any], int]] = []

    opener = gzip.open if str(jsonl_gz_path).endswith(".gz") else open
    with opener(jsonl_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rec = row.get("original_record") or row
            smi = rec.get("smiles")
            peaks = rec.get("peaks") or []
            if not smi or not peaks:
                continue
            mid = mol_by_smi.get(smi)
            if mid is None:
                mf = featurize_mol(smi)
                if mf is None:
                    continue
                mid = len(mols)
                mf["smiles"] = smi
                mols.append(mf)
                mol_by_smi[smi] = mid
            add = str(rec.get("precursor_type") or "UNK")
            if build_vocab and add not in adduct_vocab and len(adduct_vocab) < 63:
                adduct_vocab[add] = len(adduct_vocab)
            sf = featurize_spectrum(rec, adduct_vocab)
            pairs.append((sf, mid))
    return mols, pairs, adduct_vocab


def build_hard_neg_index(mols: list[dict[str, Any]]):
    by_formula: dict[str, list[int]] = defaultdict(list)
    by_mass_bin: dict[int, list[int]] = defaultdict(list)
    for idx, m in enumerate(mols):
        by_formula[m["formula"]].append(idx)
        by_mass_bin[int(round(m["mass"]))].append(idx)
    return by_formula, by_mass_bin


def sample_hard_negatives(
    pos_mid: int,
    mols: list[dict[str, Any]],
    by_formula: dict[str, list[int]],
    by_mass_bin: dict[int, list[int]],
    k_neg: int = 15,
) -> list[int]:
    pos_ik = mols[pos_mid]["ik14"]
    form = mols[pos_mid]["formula"]
    mass_bin = int(round(mols[pos_mid]["mass"]))
    cands = [m for m in by_formula[form] if mols[m]["ik14"] != pos_ik]
    random.shuffle(cands)
    negs = cands[:k_neg]
    if len(negs) < k_neg:
        near = []
        for dm in (0, -1, 1, -2, 2, -3, 3, -5, 5):
            near.extend(by_mass_bin.get(mass_bin + dm, []))
        near = [m for m in set(near) if mols[m]["ik14"] != pos_ik and m not in negs]
        random.shuffle(near)
        negs.extend(near[: k_neg - len(negs)])
    while len(negs) < k_neg:
        r = random.randrange(len(mols))
        if mols[r]["ik14"] != pos_ik and r not in negs:
            negs.append(r)
    return negs[:k_neg]


@torch.no_grad()
def evaluate_on_candidate_pool(
    model: PeakSubgraphCrossAttentionVerifier,
    adduct_vocab: dict[str, int],
    test_input_jsonl: Path,
    gt_jsonl: Path,
    shard_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    test_entries = [json.loads(l) for l in test_input_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt_rows = [json.loads(l) for l in gt_jsonl.read_text().splitlines() if l.strip()]
    gt_ik14 = [MolToInchiKey(Chem.MolFromSmiles(g["target_smiles"]))[:14] for g in gt_rows]

    by_idx = {}
    for p in sorted(shard_dir.glob("*.progress.jsonl")):
        m = re.search(r"_s(\d+)\.json\.progress\.jsonl$", p.name)
        sid = int(m.group(1)) if m else 0
        for l in p.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            by_idx[sid + 16 * int(r["input_index"])] = r

    hit_records = []
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i, entry in enumerate(test_entries):
            r = by_idx.get(i, {})
            raw_cands = r.get("ranked_candidates") or []
            seen = set()
            cands = []
            for rank_orig, c in enumerate(raw_cands[:100]):
                s = c.get("smiles") if isinstance(c, dict) else c
                if not s:
                    continue
                mf = featurize_mol(s)
                if mf is None or mf["ik14"] in seen:
                    continue
                seen.add(mf["ik14"])
                cands.append((mf, rank_orig, mf["ik14"] == gt_ik14[i]))
            gt_pos = next((k for k, t in enumerate(cands) if t[2]), None)
            if gt_pos is None:
                continue

            sp = (entry.get("spectra") or [entry])[0]
            sf = featurize_spectrum(sp, adduct_vocab)
            spec_b = collate_specs([sf], device)
            h_s, s_pad, z_s = model.encode_spec(spec_b)

            mol_b = collate_mols([t[0] for t in cands], device)
            h_m, m_pad, z_m = model.encode_mol(mol_b)

            K = len(cands)
            hs_exp = h_s.expand(K, -1, -1)
            spad_exp = s_pad.expand(K, -1)
            pint_exp = spec_b["p_int"].expand(K, -1)
            zs_exp = z_s.expand(K, -1)

            cross_logits = model.cross_score(hs_exp, spad_exp, pint_exp, zs_exp, h_m, m_pad, z_m).float().cpu().tolist()
            cos_scores = (zs_exp * z_m).sum(dim=-1).float().cpu().tolist()
            orig_rank_scores = [-math.log1p(t[1]) for t in cands]
            hit_records.append((gt_pos, cross_logits, cos_scores, orig_rank_scores))

    def _score(fn):
        t1 = t5 = t10 = 0
        mrr = 0.0
        for gt_pos, cr, cs, rk in hit_records:
            sc = [fn(cr[k], cs[k], rk[k]) for k in range(len(cr))]
            order = sorted(range(len(cr)), key=lambda k: sc[k], reverse=True)
            pos = order.index(gt_pos) + 1
            if pos == 1:
                t1 += 1
            if pos <= 5:
                t5 += 1
            if pos <= 10:
                t10 += 1
                mrr += 1.0 / pos
        n = len(gt_rows)
        p = len(hit_records)
        return {
            "t1": t1, "t5": t5, "t10": t10, "pool": p,
            "acc1": t1 / n, "acc5": t5 / n, "acc10": t10 / n, "mrr10": mrr / n,
        }

    def znorm(arr):
        mu = sum(arr) / len(arr)
        sd = max((sum((x - mu) ** 2 for x in arr) / len(arr)) ** 0.5, 1e-6)
        return [(x - mu) / sd for x in arr]

    def _score_z(w_cr, w_cs, w_rk):
        t1 = t5 = t10 = 0
        mrr = 0.0
        for gt_pos, cr, cs, rk in hit_records:
            zcr, zcs, zrk = znorm(cr), znorm(cs), znorm(rk)
            sc = [w_cr * zcr[k] + w_cs * zcs[k] + w_rk * zrk[k] for k in range(len(cr))]
            order = sorted(range(len(cr)), key=lambda k: sc[k], reverse=True)
            pos = order.index(gt_pos) + 1
            if pos == 1:
                t1 += 1
            if pos <= 5:
                t5 += 1
            if pos <= 10:
                t10 += 1
                mrr += 1.0 / pos
        n = len(gt_rows)
        p = len(hit_records)
        return {
            "t1": t1, "t5": t5, "t10": t10, "pool": p,
            "acc1": t1 / n, "acc5": t5 / n, "acc10": t10 / n, "mrr10": mrr / n,
        }

    return {
        "orig_freq": _score(lambda cr, cs, rk: rk),
        "dual_tower_cos": _score(lambda cr, cs, rk: cs),
        "cross_attn_only": _score(lambda cr, cs, rk: cr),
        "cross_plus_cos": _score_z(1.0, 0.5, 0.0),
        "cross_cos_freq": _score_z(1.0, 0.5, 0.35),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-ann", type=Path, required=True)
    parser.add_argument("--val-ann", type=Path, required=True)
    parser.add_argument("--test-input-jsonl", type=Path, required=True)
    parser.add_argument("--gt-jsonl", type=Path, required=True)
    parser.add_argument("--eval-shard-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--k-neg", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-weights", type=Path, default=None)
    parser.add_argument("--start-epoch", type=int, default=1)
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
    cache_pt = args.out_dir / "nist20_third_verifier_cache.pt"

    t0 = time.perf_counter()
    if rank == 0 and not cache_pt.exists():
        print("[Data] Parsing NIST20_third_subset train & val annotations (cached for DDP)...", flush=True)
        tr_mols, tr_pairs, adduct_vocab = load_nist_annotation_split(args.train_ann)
        va_mols, va_pairs, _ = load_nist_annotation_split(args.val_ann, adduct_vocab)
        torch.save({"tr_mols": tr_mols, "tr_pairs": tr_pairs, "va_mols": va_mols, "va_pairs": va_pairs, "adduct_vocab": adduct_vocab}, cache_pt)
        print(f"[Data] Cached Train: {len(tr_pairs)} spectra / {len(tr_mols)} mols | Val: {len(va_pairs)} spectra / {len(va_mols)} mols ({time.perf_counter()-t0:.1f}s)", flush=True)
    if is_ddp:
        dist.barrier()
    cached = torch.load(cache_pt, map_location="cpu", weights_only=False)
    tr_mols, tr_pairs = cached["tr_mols"], cached["tr_pairs"]
    va_mols, va_pairs = cached["va_mols"], cached["va_pairs"]
    adduct_vocab = cached["adduct_vocab"]

    tr_by_form, tr_by_mass = build_hard_neg_index(tr_mols)
    va_by_form, va_by_mass = build_hard_neg_index(va_mols)

    raw_model = PeakSubgraphCrossAttentionVerifier(dim=256, num_adducts=64, dropout=0.1).to(device)
    best_val_t1 = -1.0
    if args.resume_weights is not None and args.resume_weights.exists():
        ckpt = torch.load(args.resume_weights, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"], strict=True)
        best_val_t1 = float(ckpt.get("va_acc1", -1.0))
        if rank == 0:
            print(f"[Resume] Loaded weights from {args.resume_weights} (saved ep={ckpt.get('epoch')}, va_acc1={best_val_t1:.4f})", flush=True)
    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_model
    if rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(f"[Model] PeakSubgraphCrossAttentionVerifier params={n_params:.2f}M | DDP world_size={world_size}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = max(1, (len(tr_pairs) // world_size) // args.batch_size)
    rem_eps = max(1, args.epochs - args.start_epoch + 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rem_eps * steps_per_ep, eta_min=args.lr * 0.05)

    for ep in range(args.start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        rng = random.Random(args.seed + ep * 997)
        perm_idx = list(range(len(tr_pairs)))
        rng.shuffle(perm_idx)
        my_idx = perm_idx[rank::world_size]
        tr_loss_infonce = 0.0
        tr_loss_list = 0.0
        n_batches = 0

        for start in range(0, len(my_idx), args.batch_size):
            batch_indices = my_idx[start: start + args.batch_size]
            if len(batch_indices) < 8:
                continue
            chunk = [tr_pairs[idx] for idx in batch_indices]
            B = len(chunk)
            spec_b = collate_specs([c[0] for c in chunk], device)
            pos_mids = [c[1] for c in chunk]

            cand_mids_per_sample = []
            uniq_mids: list[int] = []
            mid_to_local: dict[int, int] = {}
            for pm in pos_mids:
                negs = sample_hard_negatives(pm, tr_mols, tr_by_form, tr_by_mass, k_neg=args.k_neg)
                row = [pm] + negs
                cand_mids_per_sample.append(row)
                for m in row:
                    if m not in mid_to_local:
                        mid_to_local[m] = len(uniq_mids)
                        uniq_mids.append(m)

            mol_b = collate_mols([tr_mols[m] for m in uniq_mids], device)
            pos_local_idx = torch.tensor([mid_to_local[pm] for pm in pos_mids], dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                m_ref = model.module if is_ddp else model
                h_s, s_pad, z_s = m_ref.encode_spec(spec_b)
                h_m, m_pad, z_m = m_ref.encode_mol(mol_b)

                scale = m_ref.logit_scale.exp().clamp(max=50.0)
                logits_nce = (z_s @ z_m.T) * scale
                loss_nce = F.cross_entropy(logits_nce, pos_local_idx)

                K_all = 1 + args.k_neg
                flat_m_idx = torch.tensor(
                    [mid_to_local[m] for row in cand_mids_per_sample for m in row],
                    dtype=torch.long, device=device,
                )
                hs_rep = h_s.unsqueeze(1).expand(B, K_all, -1, -1).reshape(B * K_all, h_s.shape[1], -1)
                spad_rep = s_pad.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                pint_rep = spec_b["p_int"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                zs_rep = z_s.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)

                cross_logits = m_ref.cross_score(hs_rep, spad_rep, pint_rep, zs_rep, h_m[flat_m_idx], m_pad[flat_m_idx], z_m[flat_m_idx])
                cross_logits = cross_logits.view(B, K_all)
                targets = torch.zeros(B, dtype=torch.long, device=device)
                loss_list = F.cross_entropy(cross_logits, targets)

                loss = loss_list + 0.5 * loss_nce

            loss.backward()
            if is_ddp:
                for p in raw_model.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_infonce += float(loss_nce.item())
            tr_loss_list += float(loss_list.item())
            n_batches += 1

        if rank == 0:
            raw_model.eval()
            va_t1 = va_t5 = va_tot = 0
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                rng_state = random.getstate()
                random.seed(12345)
                for start in range(0, len(va_pairs), 64):
                    chunk = va_pairs[start: start + 64]
                    B = len(chunk)
                    spec_b = collate_specs([c[0] for c in chunk], device)
                    pos_mids = [c[1] for c in chunk]
                    cand_rows, uniq_mids, mid_to_local = [], [], {}
                    for pm in pos_mids:
                        negs = sample_hard_negatives(pm, va_mols, va_by_form, va_by_mass, k_neg=15)
                        row = [pm] + negs
                        cand_rows.append(row)
                        for m in row:
                            if m not in mid_to_local:
                                mid_to_local[m] = len(uniq_mids)
                                uniq_mids.append(m)
                    mol_b = collate_mols([va_mols[m] for m in uniq_mids], device)
                    h_s, s_pad, z_s = raw_model.encode_spec(spec_b)
                    h_m, m_pad, z_m = raw_model.encode_mol(mol_b)
                    K_all = 16
                    flat_m_idx = torch.tensor([mid_to_local[m] for row in cand_rows for m in row], dtype=torch.long, device=device)
                    hs_rep = h_s.unsqueeze(1).expand(B, K_all, -1, -1).reshape(B * K_all, h_s.shape[1], -1)
                    spad_rep = s_pad.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    pint_rep = spec_b["p_int"].unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    zs_rep = z_s.unsqueeze(1).expand(B, K_all, -1).reshape(B * K_all, -1)
                    cl = raw_model.cross_score(hs_rep, spad_rep, pint_rep, zs_rep, h_m[flat_m_idx], m_pad[flat_m_idx], z_m[flat_m_idx]).view(B, K_all)
                    ranks = (cl[:, 1:] >= cl[:, :1]).sum(dim=1) + 1
                    va_t1 += int((ranks == 1).sum().item())
                    va_t5 += int((ranks <= 5).sum().item())
                    va_tot += B
                random.setstate(rng_state)

            va_acc1 = va_t1 / max(va_tot, 1)
            va_acc5 = va_t5 / max(va_tot, 1)
            print(
                f"[Ep {ep:02d}/{args.epochs}] TR list={tr_loss_list/max(1,n_batches):.4f} nce={tr_loss_infonce/max(1,n_batches):.4f} | "
                f"VA 16-way HardIsomer T1={100*va_acc1:.2f}% T5={100*va_acc5:.2f}% ({time.perf_counter()-ep_t0:.1f}s)",
                flush=True,
            )
            if va_acc1 > best_val_t1:
                best_val_t1 = va_acc1
                torch.save({"model": raw_model.state_dict(), "adduct_vocab": adduct_vocab, "epoch": ep, "va_acc1": va_acc1}, args.out_dir / "best_verifier.pt")

            if ep in (5, 10, 15, 20, 25, args.epochs):
                res = evaluate_on_candidate_pool(raw_model, adduct_vocab, args.test_input_jsonl, args.gt_jsonl, args.eval_shard_dir, device)
                print(f"  [Test885 Pool Eval @ ep {ep:02d}]", flush=True)
                for k, v in res.items():
                    print(
                        f"    {k:18s}: T1={v['t1']:3d} ({100*v['acc1']:5.2f}%) | T5={v['t5']:3d} ({100*v['acc5']:5.2f}%) | "
                        f"T10={v['t10']:3d} ({100*v['acc10']:5.2f}%) | MRR@10={v['mrr10']:.4f}",
                        flush=True,
                    )
        if is_ddp:
            dist.barrier()

    if rank == 0:
        best = torch.load(args.out_dir / "best_verifier.pt", map_location=device, weights_only=False)
        raw_model.load_state_dict(best["model"])
        res = evaluate_on_candidate_pool(raw_model, best["adduct_vocab"], args.test_input_jsonl, args.gt_jsonl, args.eval_shard_dir, device)
        print(f"\n=== FINAL BEST VAL CKPT (ep={best['epoch']}, VA 16-way T1={100*best['va_acc1']:.2f}%) ON test885 ===", flush=True)
        for k, v in res.items():
            print(
                f"  {k:18s}: T1={v['t1']:3d} ({100*v['acc1']:5.2f}%) | T5={v['t5']:3d} ({100*v['acc5']:5.2f}%) | "
                f"T10={v['t10']:3d} ({100*v['acc10']:5.2f}%) | MRR@10={v['mrr10']:.4f}",
                flush=True,
            )
        (args.out_dir / "test885_rerank_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
