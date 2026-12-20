"""Build grouped ranker examples from saved candidate progress, without resampling."""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

from rdkit import Chem

from src.metrics.molecular_metrics import smiles_inchikey


FEATURE_NAMES = [
    "log_frequency", "raw_fit_score", "relative_raw_fit_score",
    "standardized_fit_score", "fragment_support_mean", "fragment_support_coverage",
    "fragment_bond_type_logp", "final_step_attempts_used",
    "num_bonds", "num_aromatic_bonds", "num_rings", "num_hetero_atoms",
    "num_rotatable_bonds", "original_rank_fraction",
]
PORTABLE_FEATURE_NAMES = [name for name in FEATURE_NAMES
                          if name not in ("raw_fit_score", "relative_raw_fit_score")]


def candidate_features(candidate: dict, frequency: int, highest_fit: float,
                       original_rank: int, budget: int) -> list[float]:
    mol = Chem.MolFromSmiles(candidate["smiles"])
    if mol is None:
        raise ValueError("accepted candidate cannot be parsed")
    bonds = list(mol.GetBonds())
    raw_fit = float(candidate.get("raw_fit_score", 0.0))
    return [
        math.log1p(frequency), raw_fit, raw_fit - highest_fit,
        float(candidate["ranking_score"]),
        float(candidate.get("fragment_support_mean") or 0),
        float(candidate.get("fragment_support_coverage") or 0),
        float(candidate.get("fragment_bond_type_logp") or 0),
        float(candidate.get("final_step_attempts_used") or 1),
        len(bonds), sum(bond.GetIsAromatic() for bond in bonds),
        mol.GetRingInfo().NumRings(),
        sum(atom.GetAtomicNum() not in (1, 6) for atom in mol.GetAtoms()),
        sum(bond.GetBondType() == Chem.BondType.SINGLE and not bond.IsInRing()
            and bond.GetBeginAtom().GetDegree() > 1 and bond.GetEndAtom().GetDegree() > 1
            for bond in bonds),
        original_rank / max(budget - 1, 1),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-spectra", type=int, required=True)
    parser.add_argument("--candidate-budget", type=int, default=100)
    parser.add_argument("--no-labels", action="store_true",
                        help="Export inference features without reading reference identity")
    parser.add_argument("--portable", action="store_true",
                        help="Exclude raw fit scores absent from archived Base36 candidates")
    args = parser.parse_args()
    started = time.perf_counter()
    records = [json.loads(line) for line in args.progress.open(encoding="utf-8")]
    records.sort(key=lambda row: row["input_index"])
    if len(records) != args.expected_spectra or [row["input_index"] for row in records] != list(range(len(records))):
        raise ValueError("missing or duplicated spectrum indices")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pool_hits = top1_hits = top5_hits = top10_hits = 0
    examples = 0
    with args.output.open("w", encoding="utf-8") as out:
        for record in records:
            sampled = record["sampled_candidates"]
            ranked = record["ranked_candidates"]
            if len(sampled) != args.candidate_budget or len(ranked) != args.candidate_budget:
                raise ValueError("candidate budget differs from requested protocol")
            reference_key = None if args.no_labels else smiles_inchikey(record["reference"])
            if not args.no_labels and reference_key is None:
                raise ValueError("reference has no full InChIKey")
            frequencies = Counter()
            for candidate in sampled:
                smiles = candidate.get("accepted_smiles")
                if smiles:
                    key = smiles_inchikey(smiles)
                    if key:
                        frequencies[key] += 1
            accepted = [candidate for candidate in ranked if candidate.get("smiles")]
            raw_scores = ([float(candidate["raw_fit_score"]) for candidate in accepted]
                          if not args.portable else [0.0])
            if not all(math.isfinite(value) for value in raw_scores):
                raise ValueError("nonfinite raw fit score")
            highest_fit = max(raw_scores, default=0.0)
            hits = []
            for rank, candidate in enumerate(accepted):
                key = smiles_inchikey(candidate["smiles"])
                if key is None:
                    continue
                hit = int(key == reference_key) if reference_key is not None else None
                if hit is not None:
                    hits.append((rank, hit))
                features = candidate_features(candidate, frequencies[key], highest_fit,
                                              rank, args.candidate_budget)
                if args.portable:
                    features = [value for name, value in zip(FEATURE_NAMES, features)
                                if name in PORTABLE_FEATURE_NAMES]
                expected_names = PORTABLE_FEATURE_NAMES if args.portable else FEATURE_NAMES
                if len(features) != len(expected_names) or not all(math.isfinite(v) for v in features):
                    raise ValueError("invalid feature vector")
                row = {
                    "input_index": record["input_index"], "original_rank": rank,
                    "inchikey": key, "smiles": candidate["smiles"],
                    "features": features,
                }
                if hit is not None:
                    row.update(reference_key=reference_key, label=hit)
                out.write(json.dumps(row) + "\n")
                examples += 1
            if not args.no_labels:
                pool_hits += int(any(hit for _, hit in hits))
                top1_hits += int(any(hit and rank < 1 for rank, hit in hits))
                top5_hits += int(any(hit and rank < 5 for rank, hit in hits))
                top10_hits += int(any(hit and rank < 10 for rank, hit in hits))
    summary = {
        "source_progress": str(args.progress), "spectra": len(records),
        "candidate_budget": args.candidate_budget, "valid_unique_examples": examples,
        "feature_names": PORTABLE_FEATURE_NAMES if args.portable else FEATURE_NAMES,
        "hits_top1_top5_top10_pool": None if args.no_labels else [top1_hits, top5_hits, top10_hits, pool_hits],
        "reference_identity": "excluded" if args.no_labels else "full InChIKey, post-generation only",
        "feature_extraction_seconds": time.perf_counter() - started,
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
