"""Compare current ranking with a connected-only filter on saved candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from src.metrics.molecular_metrics import molecule_inchikey


def evaluate(path: Path) -> dict:
    RDLogger.DisableLog("rdApp.error")
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    totals = {name: {"top1_exact": 0, "top5_exact": 0, "morgan5": 0.0,
                     "connected_formula5": 0, "empty": 0, "candidate_count": 0}
              for name in ("current", "connected_only")}
    spectra = 0
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            index = int(row["input_index"])
            if index in seen:
                raise ValueError(f"duplicate input_index={index}: {path}")
            seen.add(index)
            truth = Chem.MolFromSmiles(row["reference"]) if row.get("reference") else None
            if truth is None:
                raise ValueError(f"missing/invalid reference at input_index={index}")
            truth_key = molecule_inchikey(truth)
            truth_fp = morgan.GetFingerprint(truth)
            ranked = row["ranked_candidates"]
            current = []
            for candidate in ranked:
                smiles = candidate.get("smiles")
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                if mol is not None:
                    current.append(mol)
            connected = [mol for mol in current if len(Chem.GetMolFrags(mol)) == 1]
            for name, group in (("current", current), ("connected_only", connected)):
                stats = totals[name]
                stats["empty"] += not group
                stats["candidate_count"] += len(group)
                stats["top1_exact"] += bool(
                    group and molecule_inchikey(group[0]) == truth_key
                )
                stats["top5_exact"] += any(
                    molecule_inchikey(mol) == truth_key for mol in group[:5]
                )
                stats["morgan5"] += max((DataStructs.TanimotoSimilarity(
                    truth_fp, morgan.GetFingerprint(mol)) for mol in group[:5]), default=0.0)
                stats["connected_formula5"] += any(
                    len(Chem.GetMolFrags(mol)) == 1 for mol in group[:5])
            spectra += 1
    if not spectra:
        raise ValueError(f"empty file: {path}")
    return {"source": str(path), "spectra": spectra,
            "strategies": {name: {
                "Accuracy@1": stats["top1_exact"] / spectra,
                "Accuracy@5": stats["top5_exact"] / spectra,
                "Morgan Tanimoto@5": stats["morgan5"] / spectra,
                "Connected and Formula-Matched@5": stats["connected_formula5"] / spectra,
                "empty_spectrum_rate": stats["empty"] / spectra,
                "mean_candidates_per_spectrum": stats["candidate_count"] / spectra,
            } for name, stats in totals.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("progress", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"models": [evaluate(path) for path in args.progress]}
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
