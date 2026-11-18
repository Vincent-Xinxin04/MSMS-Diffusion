"""Summarize connectivity, formula and size failures in saved validation samples."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs

from src.analysis.rdkit_functions import parse_formula_counts
from src.metrics.molecular_metrics import molecule_inchikey


def size_bin(n: int) -> str:
    return "<20" if n < 20 else "20-39" if n < 40 else "40+"


def hydrogen_delta(target: str, generated: str | None) -> str:
    a, b = parse_formula_counts(target), parse_formula_counts(generated or "")
    if a is None or b is None:
        return "unparsed"
    a["H"] = a.get("H", 0) + a.pop("D", 0)
    b["H"] = b.get("H", 0) + b.pop("D", 0)
    if any(a.get(e, 0) != b.get(e, 0) for e in a.keys() | b.keys() if e != "H"):
        return "heavy_atom_mismatch"
    delta = b.get("H", 0) - a.get("H", 0)
    return str(delta) if abs(delta) <= 6 and delta % 2 == 0 else "other_H"


def summarize(path: Path) -> dict:
    RDLogger.DisableLog("rdApp.error")
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    buckets = defaultdict(lambda: {"spectra": 0, "candidates": Counter(), "similarity_sum": Counter(),
                                   "exact": Counter(), "per_spectrum_accepted": Counter()})
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            index = int(row["input_index"])
            if index in seen:
                raise ValueError(f"{path}:{line_number}: duplicate input_index={index}")
            seen.add(index)
            reference = Chem.MolFromSmiles(row["reference"]) if row.get("reference") else None
            ref_key = molecule_inchikey(reference)
            ref_fp = fingerprint.GetFingerprint(reference) if reference else None
            target = row["formula"]
            counts = parse_formula_counts(target)
            if counts is None:
                raise ValueError(f"{path}:{line_number}: invalid formula {target}")
            group = buckets[size_bin(sum(v for e, v in counts.items() if e not in ("H", "D")))]
            group["spectra"] += 1
            accepted = 0
            for candidate in row["sampled_candidates"]:
                raw = candidate.get("raw_smiles")
                mol = Chem.MolFromSmiles(raw) if raw else None
                if mol is None:
                    key = "invalid"
                else:
                    connected = len(Chem.GetMolFrags(mol)) == 1
                    delta = hydrogen_delta(target, candidate.get("generated_formula"))
                    key = ("connected" if connected else "disconnected") + "/H" + delta
                group["candidates"][key] += 1
                if mol is not None and ref_fp is not None:
                    group["similarity_sum"][key] += DataStructs.TanimotoSimilarity(
                        ref_fp, fingerprint.GetFingerprint(mol))
                    group["exact"][key] += molecule_inchikey(mol) == ref_key
                accepted += bool(candidate.get("accepted_smiles"))
            group["per_spectrum_accepted"][str(accepted)] += 1
    if not seen:
        raise ValueError(f"empty progress file: {path}")
    result = {"source": str(path), "spectra": len(seen), "size_bins": {}}
    for name, group in sorted(buckets.items()):
        total = sum(group["candidates"].values())
        result["size_bins"][name] = {
            "spectra": group["spectra"], "candidates": total,
            "accepted_candidates_per_spectrum": dict(sorted(group["per_spectrum_accepted"].items())),
            "categories": {key: {"count": count, "fraction": count / total,
                                 "mean_morgan": group["similarity_sum"][key] / count,
                                 "exact_count": group["exact"][key]}
                           for key, count in group["candidates"].most_common()},
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("progress", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = [summarize(path) for path in args.progress]
    payload = {"models": report}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
