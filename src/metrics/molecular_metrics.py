"""分子生成指标与统一排序 Top-10 评价。

Accuracy、指纹相似度与 MCES 分别按命中、最大相似度和最小边距离统计。
无效排名计失败，MCES 超时计未知，FGSim 与时间口径在 README 明确定义。
"""
from __future__ import annotations

import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from abc import ABC, abstractmethod
from typing import Any, Optional

from rdkit import Chem
from tqdm.auto import tqdm

from src.analysis.rdkit_functions import formula_counts_match, molecule_formula


class AbstractMetric(ABC):
    """评估指标抽象基类。"""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        raise NotImplementedError


def molecule_inchikey(molecule, *, connectivity_only: bool = True) -> Optional[str]:
    """Return the uppercase InChIKey (default: 14-char 2D connectivity block).

    2D molecular graph diffusion does not predict 3D stereochemistry; matching
    the 14-character connectivity layer (first block before '-') aligns with
    MassSpecGym, DiffMS, and FRIGID MS/MS structure elucidation benchmarks.
    Pass ``connectivity_only=False`` to obtain the full 27-char Standard InChIKey.
    """
    if molecule is None:
        return None
    try:
        key = Chem.MolToInchiKey(molecule)
    except Exception:
        return None
    key = key.strip().upper() if key else ""
    if not key:
        return None
    if connectivity_only:
        return key.split("-", 1)[0]
    return key


def smiles_inchikey(
    smiles: Optional[str], *, connectivity_only: bool = True
) -> Optional[str]:
    """Parse a SMILES and return its uppercase InChIKey (default: 14-char 2D block)."""
    if not smiles:
        return None
    return molecule_inchikey(
        Chem.MolFromSmiles(smiles), connectivity_only=connectivity_only
    )


def compute_validity(smiles_list: list[Optional[str]]) -> float:
    """返回化学合法 SMILES 的比例。"""
    valid = 0
    for s in smiles_list:
        if s and Chem.MolFromSmiles(s) is not None:
            valid += 1
    return valid / len(smiles_list) if smiles_list else 0.0


def compute_uniqueness(smiles_list: list[Optional[str]]) -> float:
    """返回按 InChIKey 去重后的有效结构比例。"""
    keys = [key for s in smiles_list if (key := smiles_inchikey(s)) is not None]
    if not keys:
        return 0.0
    return len(set(keys)) / len(keys)


def _candidate_stats_chunk(smiles_chunk):
    valid = 0
    keys = []
    for smiles in smiles_chunk:
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is None:
            continue
        valid += 1
        key = molecule_inchikey(molecule)
        if key is not None:
            keys.append(key)
    return valid, keys


def compute_validity_and_uniqueness(smiles_list, workers=1):
    """Compute candidate validity and global uniqueness, optionally using CPU workers."""
    if not smiles_list:
        return 0.0, 0.0
    workers = max(1, int(workers))
    chunk_size = max(1, math.ceil(len(smiles_list) / (workers * 4)))
    chunks = [smiles_list[i:i + chunk_size] for i in range(0, len(smiles_list), chunk_size)]
    if workers == 1:
        stats = map(_candidate_stats_chunk, chunks)
        results = list(stats)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as executor:
            results = list(executor.map(_candidate_stats_chunk, chunks, chunksize=1))
    valid_count = sum(valid for valid, _ in results)
    keys = [key for _, chunk_keys in results for key in chunk_keys]
    return valid_count / len(smiles_list), len(set(keys)) / len(keys) if keys else 0.0


def compute_novelty(
    smiles_list: list[Optional[str]], train_smiles: set[str]
) -> float:
    """返回按 InChIKey 判断、不在训练集中的有效结构比例。"""
    keys = [key for s in smiles_list if (key := smiles_inchikey(s)) is not None]
    if not keys:
        return 0.0
    train_keys = {key for s in train_smiles if (key := smiles_inchikey(s)) is not None}
    novel = sum(1 for key in keys if key not in train_keys)
    return novel / len(keys)


def compute_exact_match(
    smiles_list: list[Optional[str]], ref_smiles: list[Optional[str]]
) -> float:
    """返回与参考结构 InChIKey 完全一致的比例。"""
    if len(smiles_list) != len(ref_smiles):
        raise ValueError("生成结构与参考结构数量必须一致")
    if not smiles_list:
        return 0.0
    hits = 0
    for s, ref in zip(smiles_list, ref_smiles):
        if s is None or ref is None:
            continue
        candidate_key, reference_key = smiles_inchikey(s), smiles_inchikey(ref)
        if candidate_key is not None and candidate_key == reference_key:
            hits += 1
    return hits / len(smiles_list)


def _group_exact_hits(task):
    candidate_smiles, reference = task
    if not reference:
        return 0, 0, 0, False
    reference_key = smiles_inchikey(reference)
    hits = [
        int(reference_key is not None and smiles_inchikey(smiles) == reference_key)
        for smiles in candidate_smiles
    ]
    return int(bool(hits) and bool(hits[0])), int(any(hits)), sum(hits), True


def compute_group_exact_match_metrics(candidate_groups, references, workers=1,
                                      candidate_budget=None):
    """Compute per-spectrum Top-K and candidate-pool exact hits using CPU workers."""
    if len(candidate_groups) != len(references):
        raise ValueError("候选组与参考结构数量必须一致")
    tasks = [(group, reference) for group, reference in zip(candidate_groups, references)]
    workers = max(1, int(workers))
    if workers == 1:
        results = list(map(_group_exact_hits, tasks))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as executor:
            results = list(executor.map(_group_exact_hits, tasks, chunksize=1))
    reference_count = sum(int(has_reference) for _, _, _, has_reference in results)
    if not reference_count:
        return None, None, None
    top1_hits = sum(top1 for top1, _, _, _ in results)
    topk_hits = sum(topk for _, topk, _, _ in results)
    candidate_hits = sum(count for _, _, count, _ in results)
    denominator = (
        reference_count * int(candidate_budget) if candidate_budget is not None
        else sum(len(group) for group, reference in zip(candidate_groups, references) if reference)
    )
    return (
        top1_hits / reference_count,
        topk_hits / reference_count,
        candidate_hits / denominator if denominator else 0.0,
    )


def _raw_generation_metrics_chunk(task):
    groups, references, formulas = task
    return raw_generation_metrics(groups, references, formulas, workers=1)


def raw_generation_metrics(candidate_groups, references, formulas, workers=1) -> dict[str, float | int | None]:
    """Evaluate all sampled candidates before the formula filter.

    Candidate dictionaries are ordered by the model's ranking score. Invalid
    structures contribute zero similarity and cannot satisfy connectivity.
    References are used here only after sampling has finished.
    """
    if not (len(candidate_groups) == len(references) == len(formulas)):
        raise ValueError("原始候选组、参考结构和目标分子式数量必须一致")
    workers = max(1, int(workers))
    if workers > 1 and candidate_groups:
        rows = list(zip(candidate_groups, references, formulas))
        chunks = _chunks(rows, workers * 4)
        tasks = [
            ([row[0] for row in chunk], [row[1] for row in chunk],
             [row[2] for row in chunk])
            for chunk in chunks
        ]
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as executor:
            results = list(executor.map(_raw_generation_metrics_chunk, tasks, chunksize=1))
        reference_count = sum(int(result["raw_reference_count"]) for result in results)
        spectrum_count = len(candidate_groups)
        merged = {}
        for name in ("raw_morgan_top1", "raw_morgan_top5"):
            merged[name] = (
                sum(float(result[name]) * int(result["raw_reference_count"]) for result in results
                    if result[name] is not None) / reference_count
                if reference_count else None
            )
        for name in ("raw_connected_validity", "raw_connected_formula_at5"):
            merged[name] = sum(
                float(result[name]) * len(chunk)
                for result, chunk in zip(results, chunks)
            ) / spectrum_count
        merged["raw_reference_count"] = reference_count
        return merged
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


def _ranked_metrics_chunk(task):
    groups, references, formulas, compute_mces = task
    return ranked_metrics(
        groups, references, formulas, show_progress=False,
        compute_mces=compute_mces, workers=1,
    )


def _chunks(items, count):
    chunk_size = max(1, math.ceil(len(items) / count))
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def _merge_metric_chunks(results, inference_seconds):
    reference_count = sum(int(result["reference_count"]) for result in results)
    spectrum_count = sum(int(result["spectrum_count"]) for result in results)
    merged = {}
    reference_weighted = (
        [f"{name}@{k}" for name in ("Accuracy", "MCES", "Tanimoto", "Morgan Tanimoto")
         for k in (1, 5, 10)]
        + ["FGSim", "MRR@10"]
    )
    for name in reference_weighted:
        values = [
            (result[name], int(result["reference_count"]))
            for result in results if int(result["reference_count"]) > 0
        ]
        merged[name] = (
            None if not values or any(value is None for value, _ in values)
            else sum(float(value) * weight for value, weight in values) / reference_count
        )
    formula_values = [
        (result["Formula Consistency"], int(result["spectrum_count"]))
        for result in results if int(result["spectrum_count"]) > 0
    ]
    merged["Formula Consistency"] = (
        None if not formula_values or any(value is None for value, _ in formula_values)
        else sum(float(value) * weight for value, weight in formula_values) / spectrum_count
    )
    merged.update({
        "Inference Time": inference_seconds,
        "MCES timeouts": sum(int(result["MCES timeouts"]) for result in results),
        "MCES evaluation": results[0]["MCES evaluation"] if results else "computed",
        "reference_count": reference_count,
        "spectrum_count": spectrum_count,
    })
    return merged


def ranked_metrics(candidate_groups, references, formulas, inference_seconds=None,
                   show_progress=True, compute_mces=True, workers=1):
    """Fixed ranked Top-10 protocol. Invalid ranks are retained as failures.

    MCES distance = |E_ref| + |E_pred| - 2 |E_MCES|. Invalid molecules receive
    distance 1000. A timed-out exact search is unknown, never an exact distance.
    FGSim is count-Tanimoto over RDKit's sorted fr_* functional-group counts.
    """
    import numpy as np
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator, Fragments
    if compute_mces:
        from rdkit.Chem import rdRascalMCES
    if not (len(candidate_groups) == len(references) == len(formulas)):
        raise ValueError("候选组、参考结构和目标分子式数量必须一致")
    workers = max(1, int(workers))
    if workers > 1 and candidate_groups:
        rows = list(zip(candidate_groups, references, formulas))
        chunks = _chunks(rows, workers * 4)
        tasks = [
            ([row[0] for row in chunk], [row[1] for row in chunk],
             [row[2] for row in chunk], compute_mces)
            for chunk in chunks
        ]
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as executor:
            iterator = executor.map(_ranked_metrics_chunk, tasks, chunksize=1)
            results = list(tqdm(
                iterator, total=len(tasks), desc=f"Molecular metrics ({workers} CPU workers)",
                unit="chunk", dynamic_ncols=True, disable=not show_progress,
            ))
        return _merge_metric_chunks(results, inference_seconds)
    fg = [getattr(Fragments, name) for name in sorted(dir(Fragments)) if name.startswith('fr_')]
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    options = None
    if compute_mces:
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
        # Match the shared baseline evaluator: duplicate structures occupy their
        # original rank but are treated as empty candidates.
        seen_keys = set()
        for index, molecule in enumerate(mols):
            key = molecule_inchikey(molecule)
            if key is None or key in seen_keys:
                mols[index] = None
            else:
                seen_keys.add(key)
        mols += [None] * (10 - len(mols))
        formula_ok.append(sum(
            m is not None and formula_counts_match(formula, molecule_formula(m))
            for m in mols
        ) / 10)
        if truth is None:
            continue
        reference_key = molecule_inchikey(truth)
        exact, rdk, morg, distances, fgs = [], [], [], [], []
        rf = np.array([fn(truth) for fn in fg], dtype=float)
        for mol in mols:
            candidate_key = molecule_inchikey(mol)
            is_exact = candidate_key is not None and candidate_key == reference_key
            exact.append(int(is_exact))
            if mol is None:
                rdk.append(0.); morg.append(0.); distances.append(1000.); fgs.append(0.)
                continue
            rdk.append(DataStructs.TanimotoSimilarity(Chem.RDKFingerprint(mol), Chem.RDKFingerprint(truth)))
            morg.append(DataStructs.TanimotoSimilarity(morgan.GetFingerprint(mol), morgan.GetFingerprint(truth)))
            mf = np.array([fn(mol) for fn in fg], dtype=float)
            denom = (mf*mf).sum() + (rf*rf).sum() - (mf*rf).sum()
            fgs.append(float((mf*rf).sum()/denom) if denom else 1.)
            if is_exact:
                distances.append(0.)
            elif not compute_mces:
                distances.append(None)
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
        'MCES evaluation': 'computed' if compute_mces else 'skipped by request',
        'reference_count':len(rr), 'spectrum_count':len(candidate_groups)})
    return result
