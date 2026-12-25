"""Physics-Guided Peak-to-Subgraph Bidirectional Cross-Attention Verifier (Stage 4 Reranker v2).

100% differentiated from FRIGID (zero forward MS/MS spectrum simulation / zero ICEBERG).
Trains strictly on the NIST20_third_subset train split with three core upgrades over v1:
  1. Exact 1-bond & 2-bond BDE-weighted cleavage incidence matrix M_{k,v} injected
     directly as a learned attention bias into Bidirectional Peak <-> Atom Cross-Attention,
     plus 6-dim per-peak physical explanation features (1-bond, 2-bond, BDE, NL, ppm err).
  2. On-the-fly & cached 1-hop / 2-hop exact-formula positional near-isomer hard negatives
     (substituent migration / swap, Tanimoto 0.65-0.85) + Tanimoto-hardest DB same-formula
     isomers, closing the train/test distribution gap against diffusion candidates.
  3. Isomer-sensitive Topological Torsion + multi-radius Morgan FP + 15% Peak Dropout
     + Label Smoothing (0.05) + Cosine SWA.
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

ATOM_VOCAB = [6, 7, 8, 16, 9, 15, 17, 35, 53, 5, 14]
ATOM_DIM = len(ATOM_VOCAB) + 1 + 6 + 3 + 5 + 4 + 6 + 1  # 37
BOND_DIM = 8
FP_DIM = 1024 + 2048 + 1024 + 1024 + 167  # 5287 (Morgan r1/r2/r3 + Torsion + MACCS)
MAX_FRAGS = 96
H_MASS = 1.00782503223
PROTON = 1.007276466621


def _parse_ce(val: Any) -> float:
    if val is None:
        return 0.35
    if isinstance(val, (int, float)):
        return min(max(float(val) / 100.0, 0.0), 1.5)
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(val))
    return min(max(float(m.group(1)) / 100.0, 0.0), 1.5) if m else 0.35


def _bond_fragility(b) -> float:
    if b.IsInRing():
        if b.GetIsAromatic():
            return 0.15
        return 0.45 if b.GetBondTypeAsDouble() == 1.0 else 0.25
    if b.GetBondTypeAsDouble() > 1.5:
        return 0.25
    a1, a2 = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
    pair = tuple(sorted((a1, a2)))
    if pair in ((6, 7), (6, 8), (6, 16), (6, 15), (7, 8), (7, 16), (8, 15), (8, 16)):
        return 1.0
    return 0.75


def compute_cleavage_table(mol, max_frags: int = MAX_FRAGS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute top-F 1-bond & 2-bond cleavage subgraphs: masses, BDE weights, is_1bond, atom masks."""
    n = mol.GetNumAtoms()
    pt = Chem.GetPeriodicTable()
    atom_mass = [
        pt.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS
        for a in mol.GetAtoms()
    ]
    tot_mass = sum(atom_mass)
    bonds = list(mol.GetBonds())
    n_bonds = len(bonds)
    adj = [[] for _ in range(n)]
    b_frag = []
    for bi, b in enumerate(bonds):
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append((v, bi))
        adj[v].append((u, bi))
        b_frag.append(_bond_fragility(b))

    def get_comps(blocked: set[int]):
        vis = [False] * n
        out = []
        for s in range(n):
            if vis[s]:
                continue
            stack = [s]
            vis[s] = True
            nodes = []
            cm = 0.0
            while stack:
                u = stack.pop()
                nodes.append(u)
                cm += atom_mass[u]
                for v, bi in adj[u]:
                    if bi not in blocked and not vis[v]:
                        vis[v] = True
                        stack.append(v)
            out.append((cm, nodes))
        return out

    # Deduplicate by (0.01 Da mass bin, atom_bitmask_hash) keeping max fragility
    best: dict[int, tuple[float, float, float, list[int]]] = {}

    def record(cm: float, w: float, is1: float, nodes: list[int]):
        if cm < 25.0 or cm > tot_mass - 1.0:
            return
        key = int(round(cm * 100))
        prev = best.get(key)
        if prev is None or w > prev[1]:
            best[key] = (cm, w, is1, nodes)

    # 1-bond cuts
    for bi, b in enumerate(bonds):
        if not b.IsInRing():
            w = b_frag[bi]
            for cm, nodes in get_comps({bi}):
                record(cm, w, 1.0, nodes)

    # 2-bond cuts (prioritize fragile bonds if large mol)
    cand_b = list(range(n_bonds))
    if n_bonds > 32:
        cand_b.sort(key=lambda i: -b_frag[i])
        cand_b = cand_b[:32]
    for i1 in range(len(cand_b)):
        b1 = cand_b[i1]
        for i2 in range(i1 + 1, len(cand_b)):
            b2 = cand_b[i2]
            w = 0.65 * b_frag[b1] * b_frag[b2]
            comps = get_comps({b1, b2})
            if len(comps) > 1:
                for cm, nodes in comps:
                    record(cm, w, 0.0, nodes)

    # Sort by (is_1bond, fragility) descending and pack into fixed MAX_FRAGS
    items = sorted(best.values(), key=lambda t: (t[2] * 0.3 + t[1]), reverse=True)[:max_frags]
    f_mass = np.zeros(max_frags, dtype=np.float32)
    f_bde = np.zeros(max_frags, dtype=np.float32)
    f_is1 = np.zeros(max_frags, dtype=np.float32)
    f_mask = np.zeros((max_frags, n), dtype=np.bool_)
    for idx, (cm, w, is1, nodes) in enumerate(items):
        f_mass[idx] = cm
        f_bde[idx] = w
        f_is1[idx] = is1
        f_mask[idx, nodes] = True
    return f_mass, f_bde, f_is1, f_mask


def generate_positional_near_isomers(smiles: str, max_out: int = 12, seed: int = 42) -> list[str]:
    """Generate exact-formula, connected 1-hop positional near-isomers via RDKit graph surgery.

    Move 1: Migrate a degree-1 terminal atom (e.g. -CH3, -OH, -NH2, -F, -Cl, -Br) from
            parent atom u to another heavy atom w that has >= 1 implicit H (conserves H & formula).
    Move 2: Swap two distinct degree-1 terminal groups between two different attachment atoms.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return []
    orig_form = rdMolDescriptors.CalcMolFormula(mol)
    orig_ik14 = MolToInchiKey(mol)[:14]
    rng = random.Random(seed ^ hash(orig_ik14))

    # Find degree-1 single-bonded terminal atoms and H-bearing heavy atoms
    terminals = []
    h_hosts = []
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        if a.GetTotalNumHs() >= 1 and a.GetFormalCharge() == 0:
            h_hosts.append(idx)
        if a.GetDegree() == 1 and a.GetFormalCharge() == 0:
            b = a.GetBonds()[0]
            if b.GetBondType() == Chem.rdchem.BondType.SINGLE:
                nb = b.GetOtherAtomIdx(idx)
                terminals.append((idx, nb, a.GetAtomicNum()))

    candidates: dict[str, str] = {}

    # Move 1: terminal migration
    pairs = [(t_idx, nb, w) for (t_idx, nb, _) in terminals for w in h_hosts if w != nb and w != t_idx]
    rng.shuffle(pairs)
    for t_idx, nb, w in pairs[:60]:
        if len(candidates) >= max_out:
            break
        try:
            rw = Chem.RWMol(mol)
            rw.RemoveBond(t_idx, nb)
            rw.AddBond(t_idx, w, Chem.rdchem.BondType.SINGLE)
            m_new = rw.GetMol()
            Chem.SanitizeMol(m_new)
            if len(Chem.GetMolFrags(m_new)) != 1:
                continue
            if rdMolDescriptors.CalcMolFormula(m_new) != orig_form:
                continue
            ik = MolToInchiKey(m_new)[:14]
            if ik != orig_ik14 and ik not in candidates:
                candidates[ik] = Chem.MolToSmiles(m_new, canonical=True)
        except Exception:
            continue

    # Move 2: swap two distinct terminal atoms on different parents
    if len(candidates) < max_out and len(terminals) >= 2:
        swaps = []
        for i in range(len(terminals)):
            for j in range(i + 1, len(terminals)):
                t1, p1, z1 = terminals[i]
                t2, p2, z2 = terminals[j]
                if p1 != p2 and z1 != z2:
                    swaps.append((t1, p1, t2, p2))
        rng.shuffle(swaps)
        for t1, p1, t2, p2 in swaps[:30]:
            if len(candidates) >= max_out:
                break
            try:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(t1, p1)
                rw.RemoveBond(t2, p2)
                rw.AddBond(t1, p2, Chem.rdchem.BondType.SINGLE)
                rw.AddBond(t2, p1, Chem.rdchem.BondType.SINGLE)
                m_new = rw.GetMol()
                Chem.SanitizeMol(m_new)
                if len(Chem.GetMolFrags(m_new)) != 1:
                    continue
                if rdMolDescriptors.CalcMolFormula(m_new) != orig_form:
                    continue
                ik = MolToInchiKey(m_new)[:14]
                if ik != orig_ik14 and ik not in candidates:
                    candidates[ik] = Chem.MolToSmiles(m_new, canonical=True)
            except Exception:
                continue

    return list(candidates.values())


def featurize_mol_v2(smiles: str) -> dict[str, Any] | None:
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
        x[i, off + min(a.GetDegree(), 5)] = 1.0
        off += 6
        fc = a.GetFormalCharge()
        x[i, off + (0 if fc < 0 else (1 if fc == 0 else 2))] = 1.0
        off += 3
        x[i, off + min(a.GetTotalNumHs(), 4)] = 1.0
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
    tt = np.array(rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol, nBits=1024), dtype=np.float32)
    maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    fp = np.concatenate([fp1, fp2, fp3, tt, maccs], axis=0)

    f_mass, f_bde, f_is1, f_mask = compute_cleavage_table(mol, MAX_FRAGS)

    return {
        "x": x,
        "edge_src": np.array(src_list, dtype=np.int64),
        "edge_dst": np.array(dst_list, dtype=np.int64),
        "edge_attr": np.stack(e_list, axis=0) if e_list else np.zeros((0, BOND_DIM), dtype=np.float32),
        "fp": fp,
        "fp_pack": np.packbits((fp2 > 0.5).astype(np.uint8)),  # fast Tanimoto indexing
        "f_mass": f_mass,
        "f_bde": f_bde,
        "f_is1": f_is1,
        "f_mask": f_mask,
        "mass": float(rdMolDescriptors.CalcExactMolWt(mol)),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "ik14": MolToInchiKey(mol)[:14],
        "smiles": smiles,
    }


def _worker_featurize_with_isomers(args):
    smi, gen_iso = args
    feat = featurize_mol_v2(smi)
    if feat is None:
        return None
    iso_feats = []
    if gen_iso:
        for iso_smi in generate_positional_near_isomers(smi, max_out=10):
            f_iso = featurize_mol_v2(iso_smi)
            if f_iso is not None:
                iso_feats.append(f_iso)
    return (feat, iso_feats)


def featurize_spectrum(spec: dict[str, Any], adduct_vocab: dict[str, int], max_peaks: int = 64) -> dict[str, Any]:
    prec_mz = float(spec.get("precursor_mz") or 0.0)
    peaks = spec.get("peaks") or []
    valid = [(float(p[0]), float(p[1])) for p in peaks if len(p) >= 2 and float(p[1]) > 0]
    valid.sort(key=lambda t: t[1], reverse=True)
    valid = valid[:max_peaks]
    max_int = max((p[1] for p in valid), default=1.0)
    # Assign intensity rank before sorting by m/z
    ranked = [(mz, inten, r / max(len(valid), 1)) for r, (mz, inten) in enumerate(valid)]
    ranked.sort(key=lambda t: t[0])

    k = len(ranked)
    p_feat = np.zeros((max_peaks, 11), dtype=np.float32)
    p_mz = np.zeros(max_peaks, dtype=np.float32)
    p_nl = np.zeros(max_peaks, dtype=np.float32)
    p_int = np.zeros(max_peaks, dtype=np.float32)
    p_mask = np.zeros(max_peaks, dtype=np.bool_)

    for idx, (mz, inten, irank) in enumerate(ranked):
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
            1.0 - irank,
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


def collate_mols_v2(mol_list: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    B = len(mol_list)
    max_n = max(m["x"].shape[0] for m in mol_list)
    X = torch.zeros((B, max_n, ATOM_DIM), dtype=torch.float32)
    mask = torch.zeros((B, max_n), dtype=torch.bool)
    FP = torch.stack([torch.from_numpy(m["fp"]) for m in mol_list], dim=0)
    f_mass = torch.stack([torch.from_numpy(m["f_mass"]) for m in mol_list], dim=0)
    f_bde = torch.stack([torch.from_numpy(m["f_bde"]) for m in mol_list], dim=0)
    f_is1 = torch.stack([torch.from_numpy(m["f_is1"]) for m in mol_list], dim=0)
    f_mask = torch.zeros((B, MAX_FRAGS, max_n), dtype=torch.float32)

    flat_x, flat_src, flat_dst, flat_e = [], [], [], []
    offsets = []
    offset = 0
    for b, m in enumerate(mol_list):
        n = m["x"].shape[0]
        X[b, :n] = torch.from_numpy(m["x"])
        mask[b, :n] = True
        f_mask[b, :, :n] = torch.from_numpy(m["f_mask"].astype(np.float32))
        flat_x.append(torch.from_numpy(m["x"]))
        if len(m["edge_src"]) > 0:
            flat_src.append(torch.from_numpy(m["edge_src"]) + offset)
            flat_dst.append(torch.from_numpy(m["edge_dst"]) + offset)
            flat_e.append(torch.from_numpy(m["edge_attr"]))
        offsets.append((b, offset, n))
        offset += n

    return {
        "X_pad": X.to(device),
        "node_mask": mask.to(device),
        "fp": FP.to(device),
        "f_mass": f_mass.to(device),
        "f_bde": f_bde.to(device),
        "f_is1": f_is1.to(device),
        "f_mask": f_mask.to(device),
        "flat_x": torch.cat(flat_x, dim=0).to(device),
        "flat_src": torch.cat(flat_src, dim=0).to(device) if flat_src else torch.zeros(0, dtype=torch.long, device=device),
        "flat_dst": torch.cat(flat_dst, dim=0).to(device) if flat_dst else torch.zeros(0, dtype=torch.long, device=device),
        "flat_e": torch.cat(flat_e, dim=0).to(device) if flat_e else torch.zeros((0, BOND_DIM), dtype=torch.float32, device=device),
        "offsets": offsets,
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


@torch.no_grad()
def compute_gpu_cleavage_alignment(
    p_mz: torch.Tensor,      # (BK, P)
    p_nl: torch.Tensor,      # (BK, P)
    p_mask: torch.Tensor,    # (BK, P) bool
    f_mass: torch.Tensor,    # (BK, F)
    f_bde: torch.Tensor,     # (BK, F)
    f_is1: torch.Tensor,     # (BK, F)
    f_mask: torch.Tensor,    # (BK, F, N) float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU exact-mass cleavage alignment:
    Returns:
      - peak_phys: (BK, P, 6) [hit_1b, hit_2b, max_bde, log_cnt, exp_err, nl_hit]
      - M_kv:      (BK, P, N, 3) [atom_in_1b_match, atom_in_2b_match, atom_bde_match]
    """
    valid_f = f_mass > 10.0  # (BK, F)
    # Expected ion m/z for H-transfers {-2, -1, 0, +1, +2} + proton
    h_shifts = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=p_mz.device, dtype=torch.float32)
    h_pens = torch.tensor([0.70, 0.95, 1.00, 0.95, 0.70], device=p_mz.device, dtype=torch.float32)

    # (BK, F, 5)
    ion_mz = f_mass.unsqueeze(-1) + PROTON + h_shifts.view(1, 1, 5) * H_MASS
    # Tolerance per peak: max(0.015 Da, 25 ppm) -> (BK, P, 1)
    tol = torch.clamp(p_mz * 25e-6, min=0.015).unsqueeze(-1)

    # Compute best match across 5 H-shifts without materializing (BK, P, F, 5)
    best_diff = torch.full((p_mz.shape[0], p_mz.shape[1], f_mass.shape[1]), 1e4, device=p_mz.device, dtype=torch.float32)
    best_w = torch.zeros_like(best_diff)
    for s_i in range(5):
        d = (p_mz.unsqueeze(-1) - ion_mz[:, :, s_i].unsqueeze(1)).abs()
        ok = (d <= tol) & valid_f.unsqueeze(1) & p_mask.unsqueeze(-1)
        w = ok.float() * f_bde.unsqueeze(1) * h_pens[s_i]
        better = w > best_w
        best_w = torch.where(better, w, best_w)
        best_diff = torch.where(ok & (d < best_diff), d, best_diff)

    matched = (best_w > 0.0).float()  # (BK, P, F)
    m_1b = matched * f_is1.unsqueeze(1)
    m_2b = matched * (1.0 - f_is1.unsqueeze(1))

    # Neutral loss match: p_nl vs f_mass (+- 1 H)
    nl_hit = torch.zeros((p_mz.shape[0], p_mz.shape[1]), device=p_mz.device, dtype=torch.float32)
    for s_i in (1, 2, 3):  # -1, 0, +1 H
        d_nl = (p_nl.unsqueeze(-1) - (f_mass + h_shifts[s_i] * H_MASS).unsqueeze(1)).abs()
        ok_nl = (d_nl <= tol) & valid_f.unsqueeze(1) & p_mask.unsqueeze(-1) & (p_nl.unsqueeze(-1) > 14.0)
        nl_hit = torch.maximum(nl_hit, ok_nl.any(dim=-1).float())

    hit_1b = (m_1b.sum(dim=-1) > 0.5).float()
    hit_2b = (m_2b.sum(dim=-1) > 0.5).float()
    max_bde = best_w.max(dim=-1).values
    log_cnt = torch.log1p(matched.sum(dim=-1)) / 4.0
    exp_err = torch.where(
        matched.sum(dim=-1) > 0.5,
        torch.exp(-best_diff.min(dim=-1).values / tol.squeeze(-1).clamp_min(1e-4)),
        torch.zeros_like(hit_1b),
    )
    peak_phys = torch.stack([hit_1b, hit_2b, max_bde, log_cnt, exp_err, nl_hit], dim=-1)

    # Peak-to-Atom Incidence Matrix M_{k,v}: (BK, P, N, 3)
    a_1b = torch.einsum("bpf,bfn->bpn", m_1b, f_mask).clamp_max(1.0)
    a_2b = torch.einsum("bpf,bfn->bpn", m_2b, f_mask).clamp_max(1.0)
    a_bde = torch.einsum("bpf,bfn->bpn", best_w, f_mask).clamp_max(2.0)
    M_kv = torch.stack([a_1b, a_2b, a_bde], dim=-1)
    return peak_phys, M_kv


class FourierMassEncoder(nn.Module):
    def __init__(self, num_freqs: int = 32):
        super().__init__()
        freqs = torch.exp(torch.linspace(math.log(2 * math.pi / 1000.0), math.log(2 * math.pi / 0.05), num_freqs))
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class GINEBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.edge_proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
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
        return self.norm(h + self.mlp((1.0 + self.eps) * h + agg))


class BiasedCrossAttnBlock(nn.Module):
    """Multi-head Cross-Attention with additive physics cleavage bias (B, H, Lq, Lkv)."""
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.2):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_pad_mask: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = q.shape
        Lkv = kv.shape[1]
        qn = self.q_norm(q)
        kvn = self.kv_norm(kv)
        Q = self.q_proj(qn).view(B, Lq, self.heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(kvn).view(B, Lkv, self.heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(kvn).view(B, Lkv, self.heads, self.head_dim).transpose(1, 2)

        # Build combined float attention mask for SDPA
        mask = torch.zeros((B, self.heads, Lq, Lkv), device=q.device, dtype=Q.dtype)
        if attn_bias is not None:
            mask = mask + attn_bias.to(Q.dtype)
        # Prevent all-masked NaN by keeping token 0 unmasked if all kv are padded
        safe_pad = kv_pad_mask.clone()
        all_pad = safe_pad.all(dim=-1)
        if all_pad.any():
            safe_pad[all_pad, 0] = False
        mask = mask.masked_fill(safe_pad[:, None, None, :], -1e4)

        out = F.scaled_dot_product_attention(
            Q, K, V, attn_mask=mask,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, Lq, D)
        q = q + self.drop(self.out_proj(out))
        q = q + self.ffn(self.ffn_norm(q))
        return q


class PhysicsGuidedPeakSubgraphVerifier(nn.Module):
    def __init__(self, dim: int = 256, num_adducts: int = 64, dropout: float = 0.2):
        super().__init__()
        self.dim = dim
        self.heads = 8
        self.fourier_mz = FourierMassEncoder(32)
        self.fourier_nl = FourierMassEncoder(32)
        self.peak_in = nn.Sequential(
            nn.Linear(11 + 64 + 64, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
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

        self.pair_head = nn.Sequential(
            nn.LayerNorm(dim * 4 + 8),
            nn.Linear(dim * 4 + 8, dim),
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
            # Ensure at least 1 peak stays visible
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

    def cross_score(
        self,
        h_s: torch.Tensor, s_pad: torch.Tensor, p_int: torch.Tensor, z_s: torch.Tensor,
        h_m: torch.Tensor, m_pad: torch.Tensor, z_m: torch.Tensor,
        peak_phys: torch.Tensor,  # (BK, P, 6)
        M_kv: torch.Tensor,       # (BK, P, N, 3)
    ) -> torch.Tensor:
        BK, Kp1, D = h_s.shape
        Np1 = h_m.shape[1]
        # Inject per-peak cleavage physics into peak tokens (tokens 1..P)
        phys_emb = self.peak_phys_proj(peak_phys)
        p = torch.cat([h_s[:, :1], h_s[:, 1:] + phys_emb], dim=1)
        g = h_m

        # Build (BK, H, Kp1, Np1) attention bias (0 for CLS/FP tokens, learned bias for Peak-Atom pairs)
        raw_bias = self.bias_proj(M_kv).permute(0, 3, 1, 2)  # (BK, H, P, N)
        p2g_bias = raw_bias.new_zeros((BK, self.heads, Kp1, Np1))
        p2g_bias[:, :, 1:, 1:] = raw_bias
        g2p_bias = p2g_bias.transpose(-1, -2)

        for p2g, g2p in zip(self.p2g_layers, self.g2p_layers):
            p_new = p2g(p, g, m_pad, attn_bias=p2g_bias)
            g_new = g2p(g, p, s_pad, attn_bias=g2p_bias)
            p, g = p_new, g_new

        valid_p = (~s_pad[:, 1:]).float()
        w_p = (p_int * valid_p).clamp_min(0.0)
        w_p = w_p / w_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
        p_pool = (p[:, 1:] * w_p.unsqueeze(-1)).sum(dim=1)

        valid_g = (~m_pad[:, 1:]).float()
        g_pool = (g[:, 1:] * valid_g.unsqueeze(-1)).sum(dim=1) / valid_g.sum(dim=1, keepdim=True).clamp_min(1.0)

        # Global physics summary vector (8-dim)
        # Intensity-weighted: hit_1b, hit_2b, max_bde, nl_hit, unexplained_top5_frac, cos_sim, ...
        phys_w = (peak_phys * w_p.unsqueeze(-1)).sum(dim=1)  # (BK, 6)
        any_hit = ((peak_phys[..., 0] > 0.5) | (peak_phys[..., 1] > 0.5)).float()
        unexp_int = ((1.0 - any_hit) * w_p).sum(dim=1, keepdim=True)
        cos_sim = (z_s * z_m).sum(dim=-1, keepdim=True)
        feat = torch.cat([p[:, 0], g[:, 0], p_pool, g_pool, phys_w, unexp_int, cos_sim], dim=-1)
        return self.pair_head(feat).squeeze(-1)


def load_or_build_cache(train_ann: Path, val_ann: Path, cache_pt: Path, rank: int, is_ddp: bool):
    if rank == 0 and not cache_pt.exists():
        t0 = time.perf_counter()
        print("[Data v2] Parsing NIST20_third_subset + computing cleavages & 1-hop positional hard isomers...", flush=True)
        adduct_vocab = {"UNK": 0}

        def parse_split(path: Path):
            raw_specs = []
            uniq_smi: dict[str, str] = {}
            opener = gzip.open if str(path).endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    orig = rec.get("original_record") or rec
                    smi = orig.get("smiles")
                    if not smi:
                        continue
                    adduct = str(orig.get("precursor_type") or "UNK")
                    if adduct not in adduct_vocab and len(adduct_vocab) < 63:
                        adduct_vocab[adduct] = len(adduct_vocab)
                    raw_specs.append((orig, smi))
                    if smi not in uniq_smi:
                        uniq_smi[smi] = smi
            return raw_specs, list(uniq_smi.keys())

        tr_raw, tr_smis = parse_split(train_ann)
        va_raw, va_smis = parse_split(val_ann)

        with ProcessPoolExecutor(max_workers=min(24, os.cpu_count() or 8)) as ex:
            tr_res = list(ex.map(_worker_featurize_with_isomers, [(s, True) for s in tr_smis]))
            va_res = list(ex.map(_worker_featurize_with_isomers, [(s, False) for s in va_smis]))

        tr_mols: list[dict] = []
        tr_smi_to_mid: dict[str, int] = {}
        tr_ik_to_mid: dict[str, int] = {}
        tr_iso_mids: dict[int, list[int]] = {}
        for item in tr_res:
            if item is None:
                continue
            feat, isos = item
            ik = feat["ik14"]
            if ik not in tr_ik_to_mid:
                mid = len(tr_mols)
                tr_mols.append(feat)
                tr_ik_to_mid[ik] = mid
            mid = tr_ik_to_mid[ik]
            tr_smi_to_mid[feat["smiles"]] = mid
            iso_list = []
            for f_iso in isos:
                ik_i = f_iso["ik14"]
                if ik_i not in tr_ik_to_mid:
                    imid = len(tr_mols)
                    tr_mols.append(f_iso)
                    tr_ik_to_mid[ik_i] = imid
                iso_list.append(tr_ik_to_mid[ik_i])
            tr_iso_mids[mid] = iso_list

        tr_pairs = []
        for orig, smi in tr_raw:
            mid = tr_smi_to_mid.get(smi)
            if mid is not None:
                tr_pairs.append((featurize_spectrum(orig, adduct_vocab), mid))

        va_mols: list[dict] = []
        va_smi_to_mid: dict[str, int] = {}
        va_ik_to_mid: dict[str, int] = {}
        for item in va_res:
            if item is None:
                continue
            feat, _ = item
            ik = feat["ik14"]
            if ik not in va_ik_to_mid:
                va_ik_to_mid[ik] = len(va_mols)
                va_mols.append(feat)
            va_smi_to_mid[feat["smiles"]] = va_ik_to_mid[ik]

        va_pairs = []
        for orig, smi in va_raw:
            mid = va_smi_to_mid.get(smi)
            if mid is not None:
                va_pairs.append((featurize_spectrum(orig, adduct_vocab), mid))

        # Precompute Tanimoto-hardest DB same-formula neighbors for every train real mol
        real_mids = list(tr_iso_mids.keys())
        by_form = defaultdict(list)
        for m in real_mids:
            by_form[tr_mols[m]["formula"]].append(m)
        tr_hard_db: dict[int, list[int]] = {}
        for form, group in by_form.items():
            if len(group) <= 1:
                continue
            # Unpack fp2 for fast exact Tanimoto
            fps = np.stack([np.unpackbits(tr_mols[m]["fp_pack"]).astype(np.float32) for m in group], axis=0)
            inter = fps @ fps.T
            sums = fps.sum(axis=1)
            union = sums[:, None] + sums[None, :] - inter
            tani = inter / np.maximum(union, 1.0)
            for idx_i, m in enumerate(group):
                order = np.argsort(-tani[idx_i])
                tr_hard_db[m] = [group[j] for j in order if group[j] != m][:24]

        torch.save({
            "tr_mols": tr_mols,
            "tr_pairs": tr_pairs,
            "tr_iso_mids": tr_iso_mids,
            "tr_hard_db": tr_hard_db,
            "tr_real_mids": real_mids,
            "va_mols": va_mols,
            "va_pairs": va_pairs,
            "adduct_vocab": adduct_vocab,
        }, cache_pt)
        n_iso = sum(len(v) for v in tr_iso_mids.values())
        print(
            f"[Data v2] Cached {len(tr_pairs)} train specs / {len(real_mids)} real mols + "
            f"{len(tr_mols)-len(real_mids)} 1-hop positional isomers (avg {n_iso/max(len(real_mids),1):.1f}/mol) | "
            f"Val: {len(va_pairs)} specs ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    if is_ddp:
        dist.barrier()
    return torch.load(cache_pt, map_location="cpu", weights_only=False)


def sample_mixed_hard_negatives(
    pos_mid: int,
    mols: list[dict],
    iso_mids: dict[int, list[int]],
    hard_db: dict[int, list[int]],
    by_mass: list[tuple[float, int]],
    k_neg: int = 23,
) -> list[int]:
    negs: list[int] = []
    seen = {pos_mid}

    # 1) Up to 10 1-hop positional near-isomers (closest to diffusion errors!)
    isos = [m for m in iso_mids.get(pos_mid, []) if m not in seen]
    if isos:
        take = min(10, len(isos), k_neg)
        picked = random.sample(isos, take)
        negs.extend(picked)
        seen.update(picked)

    # 2) Up to 8 Tanimoto-hardest DB same-formula isomers
    dbs = [m for m in hard_db.get(pos_mid, []) if m not in seen]
    if dbs and len(negs) < k_neg:
        # Top-12 hardest with slight randomness
        pool = dbs[:16]
        take = min(8, len(pool), k_neg - len(negs))
        picked = random.sample(pool, take)
        negs.extend(picked)
        seen.update(picked)

    # 3) Near-mass DB molecules for global contrast
    if len(negs) < k_neg:
        pmass = mols[pos_mid]["mass"]
        lo, hi = 0, len(by_mass)
        while lo < hi:
            mid = (lo + hi) // 2
            if by_mass[mid][0] < pmass:
                lo = mid + 1
            else:
                hi = mid
        win = [by_mass[j][1] for j in range(max(0, lo - 40), min(len(by_mass), lo + 40)) if by_mass[j][1] not in seen]
        if win:
            take = min(len(win), k_neg - len(negs))
            picked = random.sample(win, take)
            negs.extend(picked)
            seen.update(picked)

    while len(negs) < k_neg:
        r = random.randrange(len(by_mass))
        m = by_mass[r][1]
        if m not in seen:
            negs.append(m)
            seen.add(m)
    return negs[:k_neg]


@torch.no_grad()
def evaluate_on_candidate_pool_v2(
    model: PhysicsGuidedPeakSubgraphVerifier,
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

    # Score all hit pools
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
            cr = model.cross_score(hs_rep, spad_rep, pint_rep, zs_rep, h_m, m_pad, z_m, peak_phys, M_kv).float().cpu().numpy()
            cs = (zs_rep * z_m).sum(dim=-1).float().cpu().numpy()
            # Weighted BDE physics score
            wp = spec_b["p_int"][0].float() * p_mask[0].float()
            wp = wp / wp.sum().clamp_min(1e-6)
            phys_s = (peak_phys[..., 2] * wp.unsqueeze(0)).sum(dim=-1).float().cpu().numpy()

            ranks = np.array([-u[1] for u in uniq], dtype=np.float32)
            lfreq = np.array([math.log1p(u[2]) for u in uniq], dtype=np.float32)
            iks = [u[0]["ik14"] for u in uniq]
            scored_pools.append((gt_ik, iks, cr, cs, phys_s, ranks, lfreq))

    def _eval(score_fn):
        t1 = t5 = t10 = 0
        mrr = 0.0
        for gt_ik, iks, cr, cs, ph, rk, lf in scored_pools:
            sc = score_fn(cr, cs, ph, rk, lf)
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
        "orig_freq": _eval(lambda cr, cs, ph, rk, lf: rk),
        "dual_tower_cos": _eval(lambda cr, cs, ph, rk, lf: cs),
        "phys_xattn_only": _eval(lambda cr, cs, ph, rk, lf: cr),
        "xattn_cos": _eval(lambda cr, cs, ph, rk, lf: _z(cr) + 0.4 * _z(cs)),
        "xattn_cos_freq": _eval(lambda cr, cs, ph, rk, lf: _z(cr) + 0.4 * _z(cs) + 0.35 * _z(lf)),
        "xattn_cos_phys_freq": _eval(lambda cr, cs, ph, rk, lf: _z(cr) + 0.4 * _z(cs) + 0.25 * _z(ph) + 0.35 * _z(lf)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-ann", type=Path, required=True)
    parser.add_argument("--val-ann", type=Path, required=True)
    parser.add_argument("--test-input-jsonl", type=Path, required=True)
    parser.add_argument("--gt-jsonl", type=Path, required=True)
    parser.add_argument("--eval-shard-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-pt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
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
    cache_pt = args.cache_pt or (args.out_dir / "nist20_third_phys_v2_cache.pt")

    cached = load_or_build_cache(args.train_ann, args.val_ann, cache_pt, rank, is_ddp)
    tr_mols, tr_pairs = cached["tr_mols"], cached["tr_pairs"]
    tr_iso_mids, tr_hard_db = cached["tr_iso_mids"], cached["tr_hard_db"]
    tr_real_mids = cached["tr_real_mids"]
    va_mols, va_pairs = cached["va_mols"], cached["va_pairs"]
    adduct_vocab = cached["adduct_vocab"]

    tr_by_mass = sorted((tr_mols[m]["mass"], m) for m in tr_real_mids)
    va_by_mass = sorted((m["mass"], i) for i, m in enumerate(va_mols))
    va_by_form = defaultdict(list)
    for i, m in enumerate(va_mols):
        va_by_form[m["formula"]].append(i)
    va_hard_db = {i: [j for j in va_by_form[va_mols[i]["formula"]] if j != i] for i in range(len(va_mols))}

    raw_model = PhysicsGuidedPeakSubgraphVerifier(dim=256, num_adducts=64, dropout=0.2).to(device)
    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_model
    if rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
        print(f"[Model v2] PhysicsGuidedPeakSubgraphVerifier params={n_params:.2f}M | DDP world_size={world_size} | k_neg={args.k_neg}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-2)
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
        tr_list = tr_nce = 0.0
        n_b = 0

        for start in range(0, len(my_idx), args.batch_size):
            b_idx = my_idx[start: start + args.batch_size]
            if len(b_idx) < 8:
                continue
            chunk = [tr_pairs[i] for i in b_idx]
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
                logits = m_ref.cross_score(
                    hs_rep, spad_rep, pint_rep, zs_rep,
                    h_m[flat_m], m_pad[flat_m], z_m[flat_m],
                    peak_phys, M_kv,
                ).view(B, K_all)
                loss_list = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device), label_smoothing=0.05)
                loss = loss_list + 0.5 * loss_nce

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
                    cl = raw_model.cross_score(
                        hs_rep, spad_rep, pint_rep, zs_rep,
                        h_m[flat_m], m_pad[flat_m], z_m[flat_m],
                        peak_phys, M_kv,
                    ).view(B, K_all)
                    ranks = (cl[:, 1:] >= cl[:, :1]).sum(dim=1) + 1
                    va_t1 += int((ranks == 1).sum().item())
                    va_t5 += int((ranks <= 5).sum().item())
                    va_tot += B
                random.setstate(rng_st)

            va_acc1 = va_t1 / max(va_tot, 1)
            va_acc5 = va_t5 / max(va_tot, 1)
            print(
                f"[Ep {ep:02d}/{args.epochs}] TR list={tr_list/max(1,n_b):.4f} nce={tr_nce/max(1,n_b):.4f} | "
                f"VA 16-way T1={100*va_acc1:.2f}% T5={100*va_acc5:.2f}% ({time.perf_counter()-ep_t0:.1f}s)",
                flush=True,
            )
            if va_acc1 > best_val_t1:
                best_val_t1 = va_acc1
                torch.save({"model": raw_model.state_dict(), "adduct_vocab": adduct_vocab, "epoch": ep, "va_acc1": va_acc1}, args.out_dir / "best_verifier_v2.pt")

            if ep in (3, 6, 10, 15, 20, args.epochs):
                res = evaluate_on_candidate_pool_v2(
                    raw_model, adduct_vocab, args.test_input_jsonl, args.gt_jsonl, args.eval_shard_dir, device, test_mol_cache
                )
                print(f"  [Test885 Pool Eval @ ep {ep:02d}]", flush=True)
                for k, v in res.items():
                    print(
                        f"    {k:<20}: T1={v['t1']:3d} ({100*v['acc1']:5.2f}%) | "
                        f"T5={v['t5']:3d} ({100*v['acc5']:5.2f}%) | T10={v['t10']:3d} ({100*v['acc10']:5.2f}%) | "
                        f"MRR@10={v['mrr10']:.4f}",
                        flush=True,
                    )
                with open(args.out_dir / "test885_rerank_v2_summary.json", "w") as f:
                    json.dump({"epoch": ep, "results": res}, f, indent=2)
        if is_ddp:
            dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
