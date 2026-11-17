"""Paired exact-hit comparison of two saved validation sampling runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdkit import Chem, RDLogger


def load(path: Path) -> dict[int, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                index = int(row["input_index"])
                if index in rows:
                    raise ValueError(f"duplicate input_index={index}: {path}")
                rows[index] = row
    return rows


def hits(row: dict) -> dict[int, bool]:
    truth = Chem.MolFromSmiles(row["reference"]) if row.get("reference") else None
    if truth is None:
        raise ValueError(f"missing reference: {row['input_index']}")
    truth_key = Chem.MolToInchiKey(truth)
    found = []
    for item in row["ranked_candidates"][:10]:
        smiles = item.get("smiles")
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        found.append(bool(mol is not None and len(Chem.GetMolFrags(mol)) == 1
                          and Chem.MolToInchiKey(mol) == truth_key))
    return {k: any(found[:k]) for k in (1, 5, 10)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.error")
    base, full = load(args.base), load(args.full)
    if not base or base.keys() != full.keys():
        raise ValueError("两次运行的谱图索引不一致")
    results = {str(k): {"base_hits": 0, "full_hits": 0, "gained": [], "lost": []}
               for k in (1, 5, 10)}
    for index in sorted(base):
        if base[index].get("reference") != full[index].get("reference") or \
                base[index].get("formula") != full[index].get("formula"):
            raise ValueError(f"谱图 {index} 的参考结构或分子式不一致")
        left, right = hits(base[index]), hits(full[index])
        for k in (1, 5, 10):
            item = results[str(k)]
            item["base_hits"] += left[k]
            item["full_hits"] += right[k]
            if right[k] and not left[k]:
                item["gained"].append(index)
            if left[k] and not right[k]:
                item["lost"].append(index)
    report = {"spectra": len(base), "base": str(args.base), "full": str(args.full),
              "exact_inchikey": results}
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
