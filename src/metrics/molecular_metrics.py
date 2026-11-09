"""分子生成指标与统一排序 Top-10 评价。

Accuracy、指纹相似度与 MCES 分别按命中、最大相似度和最小边距离统计。
无效排名计失败，MCES 超时计未知，FGSim 与时间口径在 README 明确定义。
"""
from __future__ import annotations

from typing import Optional

from rdkit import Chem
from tqdm.auto import tqdm

from src.metrics.abstract_metrics import AbstractMetric
from src.analysis.rdkit_functions import formula_counts_match, molecule_formula


def _canonical_valid_smiles(smiles: Optional[str]) -> Optional[str]:
    if not smiles:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def compute_validity(smiles_list: list[Optional[str]]) -> float:
    """返回化学合法 SMILES 的比例。"""
    valid = 0
    for s in smiles_list:
        if s and Chem.MolFromSmiles(s) is not None:
            valid += 1
    return valid / len(smiles_list) if smiles_list else 0.0


def compute_uniqueness(smiles_list: list[Optional[str]]) -> float:
    """返回唯一（去重后）合法 SMILES 的比例。"""
    valid = [canonical for s in smiles_list
             if (canonical := _canonical_valid_smiles(s)) is not None]
    if not valid:
        return 0.0
    return len(set(valid)) / len(valid)


def compute_novelty(
    smiles_list: list[Optional[str]], train_smiles: set[str]
) -> float:
    """返回不在训练集中的合法 SMILES 比例。"""
    valid = [canonical for s in smiles_list
             if (canonical := _canonical_valid_smiles(s)) is not None]
    if not valid:
        return 0.0
    canonical_train = {
        canonical for s in train_smiles
        if (canonical := _canonical_valid_smiles(s)) is not None
    }
    novel = sum(1 for s in valid if s not in canonical_train)
    return novel / len(valid)


def compute_exact_match(
    smiles_list: list[Optional[str]], ref_smiles: list[Optional[str]]
) -> float:
    """返回与参考分子完全一致的比例（可按规范 SMILES 归一）。"""
    if len(smiles_list) != len(ref_smiles):
        raise ValueError("生成结构与参考结构数量必须一致")
    if not smiles_list:
        return 0.0
    hits = 0
    for s, ref in zip(smiles_list, ref_smiles):
        if s is None or ref is None:
            continue
        m1, m2 = Chem.MolFromSmiles(s), Chem.MolFromSmiles(ref)
        if m1 is not None and m2 is not None:
            if Chem.MolToSmiles(m1, canonical=True) == Chem.MolToSmiles(m2, canonical=True):
                hits += 1
    return hits / len(smiles_list)


def raw_generation_metrics(candidate_groups, references, formulas) -> dict[str, float | int | None]:
    """Evaluate all sampled candidates before the formula filter.

    Candidate dictionaries are ordered by the model's ranking score. Invalid
    structures contribute zero similarity and cannot satisfy connectivity.
    References are used here only after sampling has finished.
    """
    if not (len(candidate_groups) == len(references) == len(formulas)):
        raise ValueError("原始候选组、参考结构和目标分子式数量必须一致")
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    top1, top5, connected, connected_formula = [], [], [], []
    for group, reference, formula in zip(candidate_groups, references, formulas):
        truth = Chem.MolFromSmiles(reference) if reference else None
        truth_fingerprint = morgan.GetFingerprint(truth) if truth is not None else None
        similarities, connectivity, formula_ok = [], [], []
        for candidate in group:
            smiles = candidate.get("raw_smiles")
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            is_connected = mol is not None and len(Chem.GetMolFrags(mol)) == 1
            connectivity.append(int(is_connected))
            formula_ok.append(int(is_connected and formula_counts_match(
                formula, molecule_formula(mol))))
            similarities.append(DataStructs.TanimotoSimilarity(
                truth_fingerprint, morgan.GetFingerprint(mol))
                if truth_fingerprint is not None and mol is not None else 0.0)
        if not group:
            raise ValueError("每条谱图至少需要一个原始候选")
        connected.append(sum(connectivity) / len(group))
        connected_formula.append(int(any(formula_ok[:5])))
        if truth is not None:
            top1.append(similarities[0])
            top5.append(max(similarities[:5]))
    return {
        "raw_morgan_top1": sum(top1) / len(top1) if top1 else None,
        "raw_morgan_top5": sum(top5) / len(top5) if top5 else None,
        "raw_connected_validity": sum(connected) / len(connected) if connected else 0.0,
        "raw_connected_formula_at5": (
            sum(connected_formula) / len(connected_formula) if connected_formula else 0.0),
        "raw_reference_count": len(top5),
    }


class MolecularMetrics(AbstractMetric):
    """汇总合法性/唯一性/新颖性指标。"""

    def __init__(self, train_smiles: Optional[set[str]] = None):
        super().__init__("molecular")
        self.train_smiles = train_smiles or set()

    def __call__(self, smiles_list: list[Optional[str]]) -> dict[str, float]:
        return {
            "validity": compute_validity(smiles_list),
            "uniqueness": compute_uniqueness(smiles_list),
            "novelty": compute_novelty(smiles_list, self.train_smiles),
        }


def ranked_metrics(candidate_groups, references, formulas, inference_seconds=None, show_progress=True):
    """Fixed ranked Top-10 protocol. Invalid ranks are retained as failures.

    MCES distance = |E_ref| + |E_pred| - 2 |E_MCES|. Invalid molecules receive
    distance 1000. A timed-out exact search is unknown, never an exact distance.
    FGSim is count-Tanimoto over RDKit's sorted fr_* functional-group counts.
    """
    import numpy as np
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator, rdRascalMCES, Fragments
    if not (len(candidate_groups) == len(references) == len(formulas)):
        raise ValueError("候选组、参考结构和目标分子式数量必须一致")
    fg = [getattr(Fragments, name) for name in sorted(dir(Fragments)) if name.startswith('fr_')]
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    options = rdRascalMCES.RascalOptions()
    options.similarityThreshold = 0.0
    options.timeout = 10
    options.returnEmptyMCES = True
    options.maxBondMatchPairs = 1000000000
    options.ignoreAtomAromaticity = False
    buckets = {f'{name}@{k}': [] for name in ('Accuracy','MCES','Tanimoto','Morgan Tanimoto') for k in (1,5,10)}
    rr, functional, formula_ok = [], [], []
    timeouts = 0
    metric_rows = zip(candidate_groups, references, formulas)
    for group, ref, formula in tqdm(
        metric_rows,
        total=min(len(candidate_groups), len(references), len(formulas)),
        desc="Molecular metrics",
        unit="spectrum",
        dynamic_ncols=True,
        disable=not show_progress,
    ):
        truth = Chem.MolFromSmiles(ref) if ref else None
        mols = [Chem.MolFromSmiles(s) if s else None for s in group[:10]]
        mols += [None] * (10 - len(mols))
        formula_ok.append(sum(
            m is not None and formula_counts_match(formula, molecule_formula(m))
            for m in mols
        ) / 10)
        if truth is None:
            continue
        canonical = Chem.MolToSmiles(truth)
        exact, rdk, morg, distances, fgs = [], [], [], [], []
        rf = np.array([fn(truth) for fn in fg], dtype=float)
        for mol in mols:
            exact.append(int(mol is not None and Chem.MolToSmiles(mol) == canonical))
            if mol is None:
                rdk.append(0.); morg.append(0.); distances.append(1000.); fgs.append(0.)
                continue
            rdk.append(DataStructs.TanimotoSimilarity(Chem.RDKFingerprint(mol), Chem.RDKFingerprint(truth)))
            morg.append(DataStructs.TanimotoSimilarity(morgan.GetFingerprint(mol), morgan.GetFingerprint(truth)))
            mf = np.array([fn(mol) for fn in fg], dtype=float)
            denom = (mf*mf).sum() + (rf*rf).sum() - (mf*rf).sum()
            fgs.append(float((mf*rf).sum()/denom) if denom else 1.)
            if Chem.MolToSmiles(mol) == canonical:
                distances.append(0.)
            else:
                matches = rdRascalMCES.FindMCES(truth,mol,options)
                if any(result.timedOut for result in matches):
                    timeouts += 1; distances.append(None)
                else:
                    shared = max((len(result.bondMatches()) for result in matches), default=0)
                    distances.append(float(truth.GetNumBonds()+mol.GetNumBonds()-2*shared))
        for k in (1,5,10):
            buckets[f'Accuracy@{k}'].append(float(any(exact[:k])))
            buckets[f'Tanimoto@{k}'].append(max(rdk[:k]))
            buckets[f'Morgan Tanimoto@{k}'].append(max(morg[:k]))
            # Unknown searches can only be ignored when an exact zero is known.
            value = 0. if 0. in distances[:k] else None if None in distances[:k] else min(distances[:k])
            buckets[f'MCES@{k}'].append(value)
        rr.append(next((1/(i+1) for i, hit in enumerate(exact) if hit),0.))
        functional.append(max(fgs))
    result = {name: (None if not vals or None in vals else float(np.mean(vals))) for name,vals in buckets.items()}
    result.update({'FGSim':float(np.mean(functional)) if functional else None,
        'MRR@10':float(np.mean(rr)) if rr else None,
        'Formula Consistency':float(np.mean(formula_ok)) if formula_ok else None,
        'Inference Time': inference_seconds, 'MCES timeouts':timeouts,
        'reference_count':len(rr), 'spectrum_count':len(candidate_groups)})
    return result
