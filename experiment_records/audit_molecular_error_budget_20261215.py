#!/usr/bin/env python3
"""Measure whole-molecule near misses for a paired 100-spectrum screen.

The maximum common substructure is a stereochemistry-blind diagnostic of how
much exact-bond structure candidate and reference share. It is not an exact
graph edit distance and is not used for ranking or model selection.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdFMCS


_TIMEOUT_SECONDS = 1


def _inchi_key(smiles: str | None, isomeric: bool = True) -> str | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if not isomeric:
        smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
        mol = Chem.MolFromSmiles(smiles)
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def _mcs_job_impl(job: tuple[int, int, str | None, str | None]) -> dict:
    input_index, candidate_index, candidate_smiles, reference_smiles = job
    if not candidate_smiles:
        return {"input_index": input_index, "candidate_index": candidate_index,
                "parse_ok": False, "candidate_status": "missing_ranked_smiles"}
    candidate = Chem.MolFromSmiles(candidate_smiles)
    if candidate is None:
        return {"input_index": input_index, "candidate_index": candidate_index,
                "parse_ok": False, "candidate_status": "invalid_nonempty_smiles"}
    if not reference_smiles:
        return {"input_index": input_index, "candidate_index": candidate_index,
                "parse_ok": False, "candidate_status": "missing_reference_smiles"}
    reference = Chem.MolFromSmiles(reference_smiles)
    if reference is None:
        return {"input_index": input_index, "candidate_index": candidate_index,
                "parse_ok": False, "candidate_status": "invalid_reference_smiles"}

    params = rdFMCS.MCSParameters()
    params.Timeout = _TIMEOUT_SECONDS
    params.AtomCompareParameters.MatchChiralTag = False
    params.BondCompareParameters.RingMatchesRingOnly = False
    params.BondCompareParameters.CompleteRingsOnly = False
    params.BondCompareParameters.MatchFusedRings = False
    params.BondCompareParameters.MatchStereo = False
    params.AtomTyper = rdFMCS.AtomCompare.CompareElements
    params.BondTyper = rdFMCS.BondCompare.CompareOrder
    result = rdFMCS.FindMCS([candidate, reference], params)
    common_atoms = int(result.numAtoms)
    common_bonds = int(result.numBonds)
    candidate_atoms, reference_atoms = candidate.GetNumHeavyAtoms(), reference.GetNumHeavyAtoms()
    candidate_bonds, reference_bonds = candidate.GetNumBonds(), reference.GetNumBonds()
    ref_atom_recall = common_atoms / max(1, reference_atoms)
    cand_atom_precision = common_atoms / max(1, candidate_atoms)
    ref_bond_recall = common_bonds / max(1, reference_bonds)
    cand_bond_precision = common_bonds / max(1, candidate_bonds)
    bond_f1 = (2 * ref_bond_recall * cand_bond_precision
               / max(1e-12, ref_bond_recall + cand_bond_precision))
    return {
        "input_index": input_index,
        "candidate_index": candidate_index,
        "parse_ok": True,
        "mcs_timed_out": bool(result.canceled),
        "candidate_heavy_atoms": candidate_atoms,
        "reference_heavy_atoms": reference_atoms,
        "candidate_bonds": candidate_bonds,
        "reference_bonds": reference_bonds,
        "mcs_atoms": common_atoms,
        "mcs_bonds": common_bonds,
        "reference_atom_recall": ref_atom_recall,
        "candidate_atom_precision": cand_atom_precision,
        "reference_bond_recall": ref_bond_recall,
        "candidate_bond_precision": cand_bond_precision,
        "bond_f1": bond_f1,
        "mcs_induced_bond_edit_count": (
            candidate_bonds + reference_bonds - 2 * common_bonds
        ),
        "exact_isomeric": _inchi_key(candidate_smiles) == _inchi_key(reference_smiles),
        "exact_connectivity_ignoring_stereo": (
            _inchi_key(candidate_smiles, False) == _inchi_key(reference_smiles, False)
        ),
    }


def _mcs_job(job: tuple[int, int, str | None, str | None]) -> dict:
    try:
        return _mcs_job_impl(job)
    except Exception as exc:
        # Return serializable diagnostics instead of letting a Boost.Python
        # exception break multiprocessing result transport.
        return {
            "input_index": job[0],
            "candidate_index": job[1],
            "parse_ok": False,
            "worker_error": f"{type(exc).__name__}: {exc}",
        }


def _summarize_arm(payload: dict, workers: int) -> dict:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in payload["results"]:
        grouped[int(row["input_index"])].append(row)
    if set(grouped) != set(range(100)) or any(len(rows) != 20 for rows in grouped.values()):
        raise ValueError("Expected complete generation output for 100 inputs x 20 candidates")

    jobs = []
    for input_index, rows in grouped.items():
        rows.sort(key=lambda row: int(row["candidate_index"]))
        reference = rows[0].get("reference")
        for row in rows:
            jobs.append((input_index, int(row["candidate_index"]), row.get("smiles"), reference))

    with mp.Pool(processes=workers) as pool:
        scores = list(pool.imap_unordered(_mcs_job, jobs, chunksize=8))
    by_input: dict[int, list[dict]] = defaultdict(list)
    for score in scores:
        by_input[int(score["input_index"])].append(score)

    per_input = {}
    for input_index in range(100):
        rows = sorted(by_input[input_index], key=lambda row: row["candidate_index"])
        if len(rows) != 20:
            raise ValueError(f"Input {input_index}: expected 20 MCS results")
        best = max(rows, key=lambda row: (
            row.get("bond_f1", -1), row.get("reference_bond_recall", -1),
            row.get("reference_atom_recall", -1), -row["candidate_index"],
        ))
        top1 = rows[0]
        top5_best = max(rows[:5], key=lambda row: (
            row.get("bond_f1", -1), row.get("reference_bond_recall", -1),
            row.get("reference_atom_recall", -1), -row["candidate_index"],
        ))
        top10_best = max(rows[:10], key=lambda row: (
            row.get("bond_f1", -1), row.get("reference_bond_recall", -1),
            row.get("reference_atom_recall", -1), -row["candidate_index"],
        ))
        per_input[str(input_index)] = {
            "top1": top1,
            "best_top5": top5_best,
            "best_top10": top10_best,
            "best_top20": best,
        }

    def collect(key: str) -> list[dict]:
        return [row[key] for row in per_input.values()]

    best20 = collect("best_top20")
    best10 = collect("best_top10")
    best5 = collect("best_top5")
    top1 = collect("top1")
    def mean(rows: list[dict], field: str) -> float:
        vals = [float(row[field]) for row in rows if row.get("parse_ok") and field in row]
        return sum(vals) / max(1, len(vals))
    return {
        "spectra": 100,
        "candidate_count": 2000,
        "mcs_timeouts": sum(bool(row.get("mcs_timed_out")) for row in scores),
        "unusable_ranked_entries": sum(not bool(row.get("parse_ok")) for row in scores),
        "missing_ranked_smiles": sum(row.get("candidate_status") == "missing_ranked_smiles"
                                      for row in scores),
        "invalid_nonempty_candidate_smiles": sum(
            row.get("candidate_status") == "invalid_nonempty_smiles" for row in scores
        ),
        "reference_parse_failures": sum(
            row.get("candidate_status") in ("missing_reference_smiles", "invalid_reference_smiles")
            for row in scores
        ),
        "worker_errors": sum("worker_error" in row for row in scores),
        "worker_error_examples": [row["worker_error"] for row in scores
                                  if "worker_error" in row][:5],
        "top1_exact_connectivity_hits": sum(bool(r.get("exact_connectivity_ignoring_stereo")) for r in top1),
        "top20_exact_connectivity_spectra": sum(
            any(bool(r.get("exact_connectivity_ignoring_stereo")) for r in by_input[i])
            for i in range(100)
        ),
        "top1_mean_reference_bond_recall": mean(top1, "reference_bond_recall"),
        "best_top5_mean_reference_bond_recall": mean(best5, "reference_bond_recall"),
        "best_top10_mean_reference_bond_recall": mean(best10, "reference_bond_recall"),
        "best_top20_mean_reference_bond_recall": mean(best20, "reference_bond_recall"),
        "top1_mean_bond_f1": mean(top1, "bond_f1"),
        "best_top5_mean_bond_f1": mean(best5, "bond_f1"),
        "best_top10_mean_bond_f1": mean(best10, "bond_f1"),
        "best_top20_mean_bond_f1": mean(best20, "bond_f1"),
        "best_top20_median_mcs_induced_bond_edit_count": sorted(
            int(r["mcs_induced_bond_edit_count"]) for r in best20 if r.get("parse_ok")
        )[len(best20) // 2],
        "per_input": per_input,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["base36", "control", "treatment"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    arms = {}
    protocols = {}
    for arm in args.arms:
        payload = json.loads((args.generation_dir / f"{arm}.json").read_text(encoding="utf-8"))
        protocols[arm] = payload["sampling_protocol"]
        arms[arm] = _summarize_arm(payload, args.workers)
    if len({json.dumps(value, sort_keys=True) for value in protocols.values()}) != 1:
        raise ValueError("Generation protocols are not identical across arms")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "metric_caveat": (
            "MCS edit counts are approximate and ignore stereochemistry. MCS results "
            "that timed out are incomplete. These diagnostics are not candidate rankings."
        ),
        "protocol": protocols,
        "arms": arms,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({arm: {key: value for key, value in summary.items()
                            if key != "per_input"}
                      for arm, summary in arms.items()}, indent=2))


if __name__ == "__main__":
    main()
