#!/usr/bin/env python3
"""Rebuild paired metrics from the completed Stage2-projection screen outputs."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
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


def bootstrap_ci(values: list[float], seed: int, reps: int = 20000) -> list[float]:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = np.empty(reps, dtype=float)
    for start in range(0, reps, 500):
        size = min(500, reps - start)
        estimates[start:start + size] = x[
            rng.integers(0, len(x), size=(size, len(x)))
        ].mean(axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def generation_arm(path: Path) -> tuple[dict, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["results"]
    if len(rows) != 2000:
        raise ValueError(f"{path}: expected 2000 candidates, found {len(rows)}")
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[int(row["input_index"])].append(row)
    if set(grouped) != set(range(100)) or any(len(v) != 20 for v in grouped.values()):
        raise ValueError(f"{path}: incomplete 100 x 20 input coverage")

    per_input = {}
    for index, candidates in grouped.items():
        candidates.sort(key=lambda row: int(row["candidate_index"]))
        ref = inchi_key(candidates[0].get("reference"))
        ranks = [int(row["candidate_index"]) + 1 for row in candidates
                 if ref and inchi_key(row.get("smiles")) == ref]
        rank = min(ranks) if ranks else None
        per_input[index] = {
            "first_exact_rank": rank,
            "top1": bool(rank is not None and rank <= 1),
            "top5": bool(rank is not None and rank <= 5),
            "top10": bool(rank is not None and rank <= 10),
            "pool": rank is not None,
        }
    metrics = payload["metrics"]
    summary = {
        "hits": {metric: sum(row[metric] for row in per_input.values())
                 for metric in ("top1", "top5", "top10", "pool")},
        "reported_metrics": metrics,
        "per_input": {str(i): row for i, row in sorted(per_input.items())},
    }
    return summary, per_input


def add_paired(reference: dict[int, dict], candidate: dict[int, dict]) -> dict:
    result = {}
    for metric in ("top1", "top5", "top10", "pool"):
        gained = [i for i in range(100) if candidate[i][metric] and not reference[i][metric]]
        lost = [i for i in range(100) if reference[i][metric] and not candidate[i][metric]]
        result[metric] = {
            "gained_indices": gained,
            "lost_indices": lost,
            "net_gain": len(gained) - len(lost),
        }
    return result


def correction_pair(control_path: Path, treatment_path: Path) -> dict:
    control = json.loads(control_path.read_text(encoding="utf-8"))
    treatment = json.loads(treatment_path.read_text(encoding="utf-8"))
    summary = {}
    for step in (300, 100, 20):
        c = {int(row["input_index"]): row for row in control["per_spectrum"]
             if int(row["timestep"]) == step}
        t = {int(row["input_index"]): row for row in treatment["per_spectrum"]
             if int(row["timestep"]) == step}
        if set(c) != set(range(100)) or set(t) != set(range(100)):
            raise ValueError(f"correction audit t={step}: incomplete coverage")
        net_delta = [(t[i]["fixed"] - t[i]["harmed"])
                     - (c[i]["fixed"] - c[i]["harmed"]) for i in range(100)]
        nll_delta = [t[i]["guided_nll_mean"] - c[i]["guided_nll_mean"]
                     for i in range(100)]
        summary[str(step)] = {
            "control_fixed": sum(row["fixed"] for row in c.values()),
            "control_harmed": sum(row["harmed"] for row in c.values()),
            "treatment_fixed": sum(row["fixed"] for row in t.values()),
            "treatment_harmed": sum(row["harmed"] for row in t.values()),
            "paired_net_delta_mean": float(np.mean(net_delta)),
            "paired_net_delta_95ci": bootstrap_ci(net_delta, 42000 + step),
            "paired_guided_nll_delta_mean": float(np.mean(nll_delta)),
            "paired_guided_nll_delta_95ci": bootstrap_ci(nll_delta, 43000 + step),
        }
    return summary


def evidence_summary(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    selected = {}
    for name in ("local_bonds_given_true_atom_set", "projected_global",
                 "projected_annotation_covered", "projected_uncovered"):
        row = metrics[name]
        selected[name] = {
            "presence": row.get("presence"),
            "bond_type_accuracy_on_true_bonds": row.get("bond_type_accuracy_on_true_bonds"),
            "pairs": row.get("pairs"), "true_bonds": row.get("true_bonds"),
            "tp": row.get("tp"), "fp": row.get("fp"), "fn": row.get("fn"),
        }
    return {
        "samples": payload.get("samples"),
        "mapping_collision_mass_mean": payload.get("mapping_collision_mass_mean"),
        "mapping_unmatched_fraction_mean": payload.get("mapping_unmatched_fraction_mean"),
        "mapping_localization": metrics["mapping_localization"],
        "predicted_membership_on_true_mapping": metrics["predicted_membership_on_true_mapping"],
        "selected_metrics": selected,
    }


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "checkpoints/decoders/fragments/stage2proj/03stage3"
    )
    gen_dir = root / "generation"
    protocols = {}
    arms = {}
    per_input = {}
    for arm in ("base36", "control", "treatment"):
        payload = json.loads((gen_dir / f"{arm}.json").read_text(encoding="utf-8"))
        protocols[arm] = payload["sampling_protocol"]
        arms[arm], per_input[arm] = generation_arm(gen_dir / f"{arm}.json")
    if len({json.dumps(p, sort_keys=True) for p in protocols.values()}) != 1:
        raise ValueError("generation protocols differ between arms")

    arms["control"]["paired_vs_base36"] = add_paired(per_input["base36"], per_input["control"])
    arms["treatment"]["paired_vs_base36"] = add_paired(per_input["base36"], per_input["treatment"])
    arms["treatment"]["paired_vs_stage3_control"] = add_paired(
        per_input["control"], per_input["treatment"]
    )
    audit = correction_pair(root / "control_correction_100.json",
                            root / "treatment_correction_100.json")

    repo_root = root.parents[4]
    rank_dir = repo_root / "checkpoints/decoders/fragment_reliability/04_diagnostics"
    ranking_screen = {}
    for arm, stem in (("control", "03_stage3_control_13ep"),
                      ("ranking_weight_0.1", "03_stage3_projection_rank_13ep")):
        evidence_path = rank_dir / f"{stem}_validation_t100_n100.json"
        if evidence_path.exists():
            ranking_screen[arm] = evidence_summary(evidence_path)
    rank_control_corr = rank_dir / "03_stage3_control_13ep_correction_t100samples.json"
    rank_treatment_corr = rank_dir / "03_stage3_projection_rank_13ep_correction_t100samples.json"
    if rank_control_corr.exists() and rank_treatment_corr.exists():
        ranking_screen["correction_audit_treatment_minus_control"] = correction_pair(
            rank_control_corr, rank_treatment_corr
        )

    result = {
        "protocol": protocols["base36"],
        "arms": arms,
        "correction_audit_treatment_minus_control": audit,
        "projection_ranking_screen_from_separate_stage2_source": ranking_screen,
        "input_68": {arm: arms[arm]["per_input"]["68"]
                     for arm in ("base36", "control", "treatment")},
    }
    output = root / "paired_summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    compact = {
        arm: {
            "hits": arms[arm]["hits"],
            "paired_vs_base36": arms[arm].get("paired_vs_base36"),
            "paired_vs_stage3_control": arms[arm].get("paired_vs_stage3_control"),
        }
        for arm in ("base36", "control", "treatment")
    }
    print(json.dumps({"summary_path": str(output), "generation": compact,
                      "correction_audit": audit}, indent=2))


if __name__ == "__main__":
    main()
