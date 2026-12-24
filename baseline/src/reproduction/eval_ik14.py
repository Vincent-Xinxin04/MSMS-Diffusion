#!/usr/bin/env python3
"""Unified 2D InChIKey-14 evaluator for NIST20_third_subset (N=885) baseline predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")


def _smiles_to_info(smi: str | None):
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        ik14 = MolToInchiKey(mol)[:14]
    except Exception:
        return None
    formula = rdMolDescriptors.CalcMolFormula(mol)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    return ik14, formula, fp


def evaluate(pred_path: Path, gt_path: Path, out_path: Path | None = None, name: str = "") -> dict:
    gt_rows = [json.loads(line) for line in gt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gt_by_id = {}
    for row in gt_rows:
        sid = str(row["sample_id"])
        info = _smiles_to_info(row.get("target_smiles"))
        ik14 = row.get("target_inchikey", "")[:14] or (info[0] if info else "")
        formula = row.get("target_formula") or (info[1] if info else "")
        fp = info[2] if info else None
        gt_by_id[sid] = {"ik14": ik14, "formula": formula, "fp": fp}

    pred_rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pred_by_id = {str(r["sample_id"]): r for r in pred_rows}

    n_total = len(gt_rows)
    hits = {1: 0, 5: 0, 10: 0, 100: 0}
    mrr10_sum = 0.0
    fm1_sum = 0
    fm10_sum = 0
    tani1_sum = 0.0
    tani5_sum = 0.0
    tani10_sum = 0.0
    times = []

    for row in gt_rows:
        sid = str(row["sample_id"])
        gt = gt_by_id[sid]
        pr = pred_by_id.get(sid)
        if not pr:
            continue
        if "inference_seconds" in pr and pr["inference_seconds"] is not None:
            times.append(float(pr["inference_seconds"]))
        cands = pr.get("predictions") or pr.get("candidates") or []
        infos = [_smiles_to_info(s) for s in cands[:100]]
        ik14s = [x[0] if x else "" for x in infos]

        # Exact 2D InChIKey-14 match
        first_rank = None
        for r_idx, ik in enumerate(ik14s, 1):
            if ik and ik == gt["ik14"]:
                first_rank = r_idx
                break
        if first_rank is not None:
            for k in hits:
                if first_rank <= k:
                    hits[k] += 1
            if first_rank <= 10:
                mrr10_sum += 1.0 / first_rank

        # Formula consistency @1 / @10
        if infos and infos[0] and infos[0][1] == gt["formula"]:
            fm1_sum += 1
        if any(x and x[1] == gt["formula"] for x in infos[:10]):
            fm10_sum += 1

        # Best Morgan Tanimoto @1 / @5 / @10
        if gt["fp"] is not None:
            sims = [DataStructs.TanimotoSimilarity(gt["fp"], x[2]) if x else 0.0 for x in infos[:10]]
            if sims:
                tani1_sum += sims[0]
                tani5_sum += max(sims[:5])
                tani10_sum += max(sims[:10])

    result = {
        "model": name or pred_path.stem,
        "dataset": "NIST20_third_subset",
        "standard": "InChIKey-14",
        "n_total": n_total,
        "n_predicted": len(pred_by_id),
        "top1_hits": hits[1],
        "top5_hits": hits[5],
        "top10_hits": hits[10],
        "pool100_hits": hits[100],
        "top1_acc": hits[1] / n_total,
        "top5_acc": hits[5] / n_total,
        "top10_acc": hits[10] / n_total,
        "pool100_acc": hits[100] / n_total,
        "mrr_at_10": mrr10_sum / n_total,
        "formula_consistency_at_1": fm1_sum / n_total,
        "formula_consistency_at_10": fm10_sum / n_total,
        "morgan_tanimoto_at_1": tani1_sum / n_total,
        "morgan_tanimoto_at_5": tani5_sum / n_total,
        "morgan_tanimoto_at_10": tani10_sum / n_total,
        "mean_inference_seconds": (sum(times) / len(times)) if times else None,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description="Unified InChIKey-14 evaluator for NIST20_third_subset")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--name", type=str, default="")
    args = parser.parse_args()
    evaluate(args.predictions, args.ground_truth, args.output, args.name)


if __name__ == "__main__":
    main()
