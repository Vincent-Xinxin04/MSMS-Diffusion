#!/usr/bin/env python3
"""Paired exact-candidate comparison of normal vs zeroed fragment evidence."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from rdkit import Chem


def inchi_key(smiles: str | None) -> str | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def summarize_arm(path: Path, expected_inputs: int, candidates_per_input: int):
    payload = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in payload["results"]:
        grouped[int(row["input_index"])].append(row)
    if set(grouped) != set(range(expected_inputs)):
        raise ValueError(f"{path}: input coverage mismatch")

    per_input = {}
    for index, candidates in grouped.items():
        candidates.sort(key=lambda row: int(row["candidate_index"]))
        if len(candidates) != candidates_per_input:
            raise ValueError(f"{path}: input {index} has {len(candidates)} candidates")
        ref = inchi_key(candidates[0].get("reference"))
        hits = [rank for rank, row in enumerate(candidates, 1)
                if ref and inchi_key(row.get("smiles")) == ref]
        first = min(hits) if hits else None
        per_input[index] = {
            "first_exact_rank": first,
            "top1": bool(first is not None and first <= 1),
            "top5": bool(first is not None and first <= 5),
            "top10": bool(first is not None and first <= 10),
            "pool": first is not None,
        }
    reported = payload.get("metrics", {})
    metrics = {k: v for k, v in reported.items()
               if k.startswith(("Accuracy@", "candidate_pool_oracle_", "top1_exact_match",
                                "topk_exact_match", "Formula Consistency"))}
    return per_input, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--zero", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=int, default=64)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--normal-label", default="normal")
    parser.add_argument("--zero-label", default="zero")
    args = parser.parse_args()

    normal, normal_metrics = summarize_arm(args.normal, args.inputs, args.candidates)
    zero, zero_metrics = summarize_arm(args.zero, args.inputs, args.candidates)
    paired = {}
    for metric in ("top1", "top5", "top10", "pool"):
        gained = [i for i in range(args.inputs) if normal[i][metric] and not zero[i][metric]]
        lost = [i for i in range(args.inputs) if zero[i][metric] and not normal[i][metric]]
        paired[metric] = {
            f"{args.normal_label}_hits": sum(normal[i][metric] for i in range(args.inputs)),
            f"{args.zero_label}_hits": sum(zero[i][metric] for i in range(args.inputs)),
            f"gained_indices_{args.normal_label}_vs_{args.zero_label}": gained,
            f"lost_indices_{args.zero_label}_vs_{args.normal_label}": lost,
            "paired_net_gain": len(gained) - len(lost),
        }

    result = {
        "protocol": {
            "split": "NIST20 third-subset validation",
            "inputs": args.inputs,
            "candidates_per_input": args.candidates,
            "seed": 43,
            "common_random_numbers": True,
            "arms": f"same checkpoint and random stream, {args.normal_label} vs {args.zero_label}",
            "mces": "skipped",
        },
        f"{args.normal_label}_reported_metrics": normal_metrics,
        f"{args.zero_label}_reported_metrics": zero_metrics,
        "paired_exact_hits": paired,
        f"{args.normal_label}_per_input": {str(i): normal[i] for i in sorted(normal)},
        f"{args.zero_label}_per_input": {str(i): zero[i] for i in sorted(zero)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "paired_exact_hits": paired,
                      f"{args.normal_label}_reported_metrics": normal_metrics,
                      f"{args.zero_label}_reported_metrics": zero_metrics},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
