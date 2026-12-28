#!/usr/bin/env python3
"""Unified paper-grade 7-metric evaluator for NIST20_third_subset (N=885).

Metrics (100% consistent across our model & all baselines, no Inference Time):
  1. Accuracy @1/@5/@10            (2D InChIKey-14, single-component, dedup in place)
  2. MCES @1/@5/@10                (myopic_mces threshold=15, always_stronger_bound=True)
  3. Tanimoto @1/@5/@10            (RDKit topological fingerprint, max in top-k)
  4. Morgan Tanimoto @1/@5/@10     (Morgan r=2, 2048-bit, max in top-k)
  5. FGSim                         (Top-1 binary RDKit fr_* functional group Tanimoto)
  6. MRR@10                        (Reciprocal rank of first 2D InChIKey-14 hit in top-10)
  7. Formula Consistency @1/@10    (Top-1 match / any match in top-10)

Lossless MCES speedups:
  - Multi-process parallelism (--workers, default 32)
  - TMPDIR=/dev/shm for PuLP CBC temp files (eliminates disk I/O)
  - Exact lossless early-stop: once rank<=1 hits MCES=0, skip ranks 2..10;
    once rank<=5 hits MCES=0, skip ranks 6..10; once any rank<=10 hits 0, stop.
  - Persistent cross-model SQLite cache of (target_mces_smiles, cand_mces_smiles) -> mces
  - Tighter per-pair CBC timeLimit (default 15s)
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Route PuLP/CBC temporary .lp/.sol files to RAM disk (/dev/shm) when available
if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
    os.environ.setdefault("TMPDIR", "/dev/shm")
    os.environ.setdefault("TEMP", "/dev/shm")
    os.environ.setdefault("TMP", "/dev/shm")

_WORKER_STATE: dict[str, Any] = {}


def _as_valid_single_component_mol(smiles: str | None, Chem):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return mol
    except Exception:
        return None


def _make_fg_fp(mol, fg_descriptors, ExplicitBitVect):
    fp = ExplicitBitVect(len(fg_descriptors))
    for idx, fn in enumerate(fg_descriptors):
        if fn(mol) > 0:
            fp.SetBit(idx)
    return fp


def _canonical_2d_smiles(mol, Chem) -> str:
    m2 = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m2)
    return Chem.MolToSmiles(m2, canonical=True)


def _init_worker(with_mces: bool, mces_time_limit: int, mces_threshold: int, cache_map: dict[tuple[str, str], float]):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from rdkit.DataStructs import ExplicitBitVect

    RDLogger.DisableLog("rdApp.*")
    fg_descriptors = [fn for name, fn in sorted(Descriptors.descList) if name.startswith("fr_")]

    mces_fn, solver = None, None
    if with_mces:
        import pulp
        from myopic_mces import MCES

        solvers = pulp.listSolvers(onlyAvailable=True)
        if not solvers:
            raise RuntimeError("No available PuLP solver found for myopic_mces")
        mces_fn = MCES
        solver = solvers[0]

    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "Chem": Chem,
        "AllChem": AllChem,
        "DataStructs": DataStructs,
        "rdMolDescriptors": rdMolDescriptors,
        "ExplicitBitVect": ExplicitBitVect,
        "fg_descriptors": fg_descriptors,
        "MCES": mces_fn,
        "solver": solver,
        "mces_time_limit": mces_time_limit,
        "mces_threshold": mces_threshold,
        "cache": cache_map,
    })


def _eval_one_sample(task: tuple[dict[str, Any], dict[str, Any] | None]) -> tuple[dict[str, Any], list[tuple[str, str, float]]]:
    gt_row, pr_row = task
    st = _WORKER_STATE
    Chem = st["Chem"]
    AllChem = st["AllChem"]
    DataStructs = st["DataStructs"]
    rdMolDescriptors = st["rdMolDescriptors"]
    ExplicitBitVect = st["ExplicitBitVect"]
    fg_descriptors = st["fg_descriptors"]
    MCES = st["MCES"]
    solver = st["solver"]
    mces_time_limit = st["mces_time_limit"]
    mces_threshold = st["mces_threshold"]
    cache = st["cache"]

    target_mol = _as_valid_single_component_mol(gt_row.get("target_smiles"), Chem)
    if target_mol is None:
        raise ValueError(f"Invalid target_smiles for sample_id={gt_row.get('sample_id')}")
    target_ik14 = (
        str(gt_row.get("target_inchikey") or "").strip().upper().split("-", 1)[0]
        or Chem.MolToInchiKey(target_mol).upper().split("-", 1)[0]
    )
    target_formula = str(gt_row.get("target_formula") or rdMolDescriptors.CalcMolFormula(target_mol))
    target_mces_smi = _canonical_2d_smiles(target_mol, Chem)
    target_bonds = target_mol.GetNumBonds()

    target_rdk_fp = Chem.RDKFingerprint(target_mol)
    target_morgan_fp = AllChem.GetMorganFingerprintAsBitVect(target_mol, 2, nBits=2048)
    target_fg_fp = _make_fg_fp(target_mol, fg_descriptors, ExplicitBitVect)

    raw_cands = []
    if pr_row is not None:
        raw_cands = pr_row.get("candidates")
        if raw_cands is None:
            raw_cands = pr_row.get("predictions") or []

    parsed: list[dict[str, Any] | None] = []
    seen_ik14: set[str] = set()
    for raw in raw_cands[:100]:
        smi = raw if isinstance(raw, str) else (raw.get("smiles") if isinstance(raw, dict) else None)
        mol = _as_valid_single_component_mol(smi, Chem)
        if mol is None:
            parsed.append(None)
            continue
        try:
            ik14 = Chem.MolToInchiKey(mol).upper().split("-", 1)[0]
        except Exception:
            parsed.append(None)
            continue
        if not ik14 or ik14 in seen_ik14:
            parsed.append(None)
            continue
        seen_ik14.add(ik14)
        parsed.append({
            "mol": mol,
            "ik14": ik14,
            "formula_match": rdMolDescriptors.CalcMolFormula(mol) == target_formula,
        })

    # Compute fingerprints & FGSim for top-10 valid unique candidates
    top10 = parsed[:10]
    new_cache_entries: list[tuple[str, str, float]] = []
    mces_vals: list[float | None] = [None] * len(top10)
    tani_vals: list[float] = [0.0] * len(top10)
    morg_vals: list[float] = [0.0] * len(top10)
    fg_top1 = 0.0

    # Check exact-match positions in top-10 first for lossless MCES early-stop
    first_exact_idx = next(
        (i for i, item in enumerate(top10) if item is not None and item["ik14"] == target_ik14),
        None,
    )

    for idx, item in enumerate(top10):
        if item is None:
            continue
        mol = item["mol"]
        tani_vals[idx] = float(DataStructs.TanimotoSimilarity(target_rdk_fp, Chem.RDKFingerprint(mol)))
        morg_vals[idx] = float(
            DataStructs.TanimotoSimilarity(target_morgan_fp, AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
        )
        if idx == 0:
            fg_top1 = float(DataStructs.TanimotoSimilarity(target_fg_fp, _make_fg_fp(mol, fg_descriptors, ExplicitBitVect)))

        if MCES is not None:
            # Lossless early-stop: once an exact match occurred at an earlier rank,
            # MCES@k for all k >= first_exact_idx+1 is guaranteed 0.0, so later ranks
            # cannot affect MCES@1, MCES@5, or MCES@10.
            if first_exact_idx is not None and idx > first_exact_idx:
                mces_vals[idx] = None
                continue
            cand_mces_smi = _canonical_2d_smiles(mol, Chem)
            if cand_mces_smi == target_mces_smi or item["ik14"] == target_ik14:
                mces_vals[idx] = 0.0
            else:
                key = (target_mces_smi, cand_mces_smi)
                if key in cache:
                    mces_vals[idx] = cache[key]
                else:
                    try:
                        val = float(
                            MCES(
                                target_mces_smi,
                                cand_mces_smi,
                                solver=solver,
                                threshold=mces_threshold,
                                always_stronger_bound=True,
                                solver_options={"msg": 0, "timeLimit": mces_time_limit},
                            )[1]
                        )
                    except Exception:
                        val = float(target_bonds + mol.GetNumBonds())
                    cache[key] = val
                    mces_vals[idx] = val
                    new_cache_entries.append((target_mces_smi, cand_mces_smi, val))

    # Aggregate sample metrics
    sample_res: dict[str, Any] = {}
    for k in (1, 5, 10):
        slice_items = top10[:k]
        sample_res[f"acc@{k}"] = float(any(it is not None and it["ik14"] == target_ik14 for it in slice_items))
        sample_res[f"tani@{k}"] = max(tani_vals[:k], default=0.0)
        sample_res[f"morg@{k}"] = max(morg_vals[:k], default=0.0)
        if MCES is not None:
            valid_mces = [mces_vals[i] for i in range(min(k, len(top10))) if mces_vals[i] is not None]
            if first_exact_idx is not None and first_exact_idx < k:
                sample_res[f"mces@{k}"] = 0.0
            else:
                sample_res[f"mces@{k}"] = min(valid_mces) if valid_mces else float(2 * target_bonds)

    sample_res["pool100_acc"] = float(any(it is not None and it["ik14"] == target_ik14 for it in parsed))
    sample_res["fgsim"] = fg_top1
    sample_res["mrr@10"] = (1.0 / (first_exact_idx + 1)) if first_exact_idx is not None else 0.0
    sample_res["fm@1"] = float(bool(top10 and top10[0] is not None and top10[0]["formula_match"]))
    sample_res["fm@10"] = float(any(it is not None and it["formula_match"] for it in top10))
    return sample_res, new_cache_entries


def _load_mces_cache(cache_path: Path | None) -> dict[tuple[str, str], float]:
    if cache_path is None or not cache_path.exists():
        return {}
    conn = sqlite3.connect(str(cache_path))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS mces_cache (t TEXT, c TEXT, v REAL, PRIMARY KEY (t, c))")
        rows = conn.execute("SELECT t, c, v FROM mces_cache").fetchall()
        return {(r[0], r[1]): float(r[2]) for r in rows}
    finally:
        conn.close()


def _save_mces_cache(cache_path: Path | None, entries: list[tuple[str, str, float]]) -> None:
    if cache_path is None or not entries:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(cache_path))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS mces_cache (t TEXT, c TEXT, v REAL, PRIMARY KEY (t, c))")
        conn.executemany("INSERT OR REPLACE INTO mces_cache (t, c, v) VALUES (?, ?, ?)", entries)
        conn.commit()
    finally:
        conn.close()


def evaluate(
    pred_path: Path,
    gt_path: Path,
    out_path: Path | None = None,
    name: str = "",
    with_mces: bool = False,
    workers: int = 32,
    mces_time_limit: int = 15,
    mces_threshold: int = 15,
    mces_cache_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gt_rows = [json.loads(line) for line in gt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pred_rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pred_by_id = {str(r["sample_id"]): r for r in pred_rows}

    tasks = [(row, pred_by_id.get(str(row["sample_id"]))) for row in gt_rows]
    cache_map = _load_mces_cache(mces_cache_path) if with_mces else {}

    all_new_cache: list[tuple[str, str, float]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=_init_worker,
            initargs=(with_mces, mces_time_limit, mces_threshold, cache_map),
        ) as ex:
            results = list(ex.map(_eval_one_sample, tasks, chunksize=4))
    else:
        _init_worker(with_mces, mces_time_limit, mces_threshold, cache_map)
        results = [_eval_one_sample(t) for t in tasks]

    sample_metrics = [r[0] for r in results]
    for _, entries in results:
        all_new_cache.extend(entries)
    if with_mces and all_new_cache:
        _save_mces_cache(mces_cache_path, all_new_cache)

    n = len(gt_rows)
    mean = lambda key: sum(float(m[key]) for m in sample_metrics) / n
    hits = lambda key: int(round(sum(float(m[key]) for m in sample_metrics)))

    summary: dict[str, Any] = {
        "model": name or pred_path.stem,
        "dataset": "NIST20_third_subset",
        "standard": "Unified 7-metric (2D InChIKey-14, single-component, myopic_mces th=15)",
        "n_total": n,
        "n_predicted": len(pred_by_id),
        "top1_hits": hits("acc@1"),
        "top5_hits": hits("acc@5"),
        "top10_hits": hits("acc@10"),
        "pool100_hits": hits("pool100_acc"),
        "accuracy_at_1": mean("acc@1"),
        "accuracy_at_5": mean("acc@5"),
        "accuracy_at_10": mean("acc@10"),
        "pool100_acc": mean("pool100_acc"),
        "mces_at_1": mean("mces@1") if with_mces else None,
        "mces_at_5": mean("mces@5") if with_mces else None,
        "mces_at_10": mean("mces@10") if with_mces else None,
        "tanimoto_at_1": mean("tani@1"),
        "tanimoto_at_5": mean("tani@5"),
        "tanimoto_at_10": mean("tani@10"),
        "morgan_tanimoto_at_1": mean("morg@1"),
        "morgan_tanimoto_at_5": mean("morg@5"),
        "morgan_tanimoto_at_10": mean("morg@10"),
        "fgsim": mean("fgsim"),
        "mrr_at_10": mean("mrr@10"),
        "formula_consistency_at_1": mean("fm@1"),
        "formula_consistency_at_10": mean("fm@10"),
        "eval_wall_seconds": round(time.perf_counter() - t0, 2),
        "mces_cache_new_pairs": len(all_new_cache),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Unified 7-metric evaluator for NIST20_third_subset (N=885)")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--name", type=str, default="")
    parser.add_argument("--with-mces", action="store_true", help="Compute myopic_mces (requires frigid/diffms env)")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--mces-time-limit", type=int, default=15)
    parser.add_argument("--mces-threshold", type=int, default=15)
    parser.add_argument("--mces-cache", type=Path, default=None)
    args = parser.parse_args()
    evaluate(
        args.predictions,
        args.ground_truth,
        args.output,
        name=args.name,
        with_mces=args.with_mces,
        workers=args.workers,
        mces_time_limit=args.mces_time_limit,
        mces_threshold=args.mces_threshold,
        mces_cache_path=args.mces_cache,
    )


if __name__ == "__main__":
    main()
