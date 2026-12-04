"""Paired validation/test metrics and molecular figures for experiment_nist20."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.metrics.molecular_metrics import smiles_inchikey


def _records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return sorted(rows, key=lambda row: int(row["input_index"]))


def _similarity(reference: str | None, candidate: str | None, generator) -> float:
    if not reference or not candidate:
        return 0.0
    from rdkit import Chem, DataStructs
    truth = Chem.MolFromSmiles(reference)
    generated = Chem.MolFromSmiles(candidate)
    if truth is None or generated is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(
        generator.GetFingerprint(truth), generator.GetFingerprint(generated)
    ))


def _per_molecule(rows: list[dict]) -> tuple[list[dict], Counter]:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    failures: Counter = Counter()
    result = []
    for row in rows:
        candidates = sorted(row["sampled_candidates"],
                            key=lambda item: float(item.get("ranking_score") or 0), reverse=True)
        reference = row.get("reference")
        reference_key = smiles_inchikey(reference)
        ranked_candidates = row.get("ranked_candidates", [])
        candidate_keys = [
            key for key in (
                smiles_inchikey(item.get("smiles")) for item in ranked_candidates
            ) if key is not None
        ]
        raw_candidate_keys = [
            key for key in (
                smiles_inchikey(item.get("raw_smiles"))
                for item in row.get("sampled_candidates", [])
            ) if key is not None
        ]
        similarities = [_similarity(reference, item.get("raw_smiles"), generator) for item in candidates]
        if not candidates:
            raise ValueError(f"谱图 {row['input_index']} 没有候选")
        connected_formula = []
        valid_molecules = []
        for item in candidates:
            smiles = item.get("raw_smiles")
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            valid_molecules.append(mol is not None)
            connected_formula.append(bool(mol is not None and
                                          len(Chem.GetMolFrags(mol)) == 1 and
                                          item.get("formula_match")))
            if not smiles:
                diagnostic = item.get("decode_diagnostic") or {}
                failures[f"{diagnostic.get('stage', 'unknown')}:{diagnostic.get('error_type', 'unknown')}"] += 1
            elif mol is None:
                failures["invalid_raw_smiles"] += 1
            elif len(Chem.GetMolFrags(mol)) > 1:
                failures["disconnected"] += 1
            elif not item.get("formula_match"):
                failures["formula_mismatch"] += 1
        result.append({
            "input_index": int(row["input_index"]),
            "formula": row["formula"],
            "reference": reference,
            "exact_inchikey_pool_hit": (
                reference_key in set(candidate_keys) if reference_key is not None else None
            ),
            "raw_exact_inchikey_generation_hit": (
                reference_key in set(raw_candidate_keys)
                if reference_key is not None else None
            ),
            "raw_valid_candidate_count": len(raw_candidate_keys),
            "raw_unique_candidate_count": len(set(raw_candidate_keys)),
            "ranked_valid_candidate_count": len(candidate_keys),
            "ranked_unique_candidate_count": len(set(candidate_keys)),
            "raw_morgan_top1": similarities[0] if reference else None,
            "raw_morgan_top5": max(similarities[:5]) if reference else None,
            "connected_formula_at5": int(any(connected_formula[:5])),
            "raw_validity": sum(valid_molecules) / len(candidates),
            "model_top1": row["ranked_candidates"][0].get("smiles") if row["ranked_candidates"] else None,
            "raw_candidates": [item.get("raw_smiles") for item in candidates[:5]],
            "raw_candidate_graphs": [item.get("graph") for item in candidates[:5]],
            "best_raw_smiles_for_display": candidates[max(range(min(5, len(candidates))),
                key=lambda position: similarities[position])].get("raw_smiles"),
        })
    return result, failures


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _paired_interval(differences: list[float], seed: int = 42) -> dict:
    if not differences:
        return {"mean": None, "ci95": None, "n": 0}
    rng = random.Random(seed)
    count = len(differences)
    draws = sorted(sum(differences[rng.randrange(count)] for _ in range(count)) / count
                   for _ in range(2000))
    return {"mean": _mean(differences), "ci95": [draws[49], draws[1949]], "n": count}


def _plot_summary(output: Path, report_rows: list[dict], paired: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{row['ablation']}\nseed {row['seed']}" for row in report_rows]
    values = [row["raw_morgan_top5"] or 0 for row in report_rows]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.3), 5))
    ax.bar(range(len(labels)), values, color="#377eb8")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Raw Morgan Tanimoto@5 (invalid = 0)")
    ax.set_title("Fixed NIST20 subset: identical sampled molecules")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"morgan_top5.{suffix}", dpi=180)
    plt.close(fig)
    for item in paired:
        if not item.get("points"):
            continue
        fig, ax = plt.subplots(figsize=(5, 5))
        points = item["points"]
        ax.scatter([point[0] for point in points], [point[1] for point in points], s=12, alpha=0.45)
        ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="global_only Morgan@5",
               ylabel=f"{item['ablation']} Morgan@5", title=f"Seed {item['seed']}; one point per spectrum")
        fig.tight_layout()
        stem = f"paired_seed{item['seed']}_{item['ablation']}"
        for suffix in ("png", "svg"):
            fig.savefig(output / f"{stem}.{suffix}", dpi=180)
        plt.close(fig)


def _case_gallery(output: Path, paired: list[dict], datasets: dict) -> None:
    """Show predefined winners and failures; display selection uses references only after inference."""
    if not any(item.get("ablation") == "cascade_supervised" for item in paired):
        return
    from rdkit import Chem
    from rdkit.Chem import Draw
    for item in paired:
        if item["ablation"] != "cascade_supervised":
            continue
        treatment = item["ablation"]
        key = (item["seed"], treatment)
        base = datasets.get((item["seed"], "global_only"))
        treated = datasets.get(key)
        if not base or not treated:
            continue
        by_index_base = {row["input_index"]: row for row in base}
        by_index_treated = {row["input_index"]: row for row in treated}
        shared = sorted(set(by_index_base) & set(by_index_treated))
        scored = sorted(shared, key=lambda index: (
            (by_index_treated[index]["raw_morgan_top5"] or 0) -
            (by_index_base[index]["raw_morgan_top5"] or 0), index))
        indices = scored[:3] + scored[-3:]
        mols, captions = [], []
        for index in indices:
            truth = by_index_base[index]
            improved = by_index_treated[index]
            for label, smiles in (
                ("Reference", truth["reference"]),
                ("Global ranked Top1", truth["model_top1"]),
                (f"{treatment} ranked Top1", improved["model_top1"]),
                ("Global best raw (display)", truth["best_raw_smiles_for_display"]),
                (f"{treatment} best raw (display)", improved["best_raw_smiles_for_display"]),
            ):
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                mols.append(mol if mol is not None else Chem.MolFromSmiles("*"))
                captions.append(f"#{index} {label}\nG={truth['raw_morgan_top5'] or 0:.3f} F={improved['raw_morgan_top5'] or 0:.3f}")
        if mols:
            image = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(300, 260),
                                         legends=captions, useSVG=True)
            (output / f"molecules_seed{item['seed']}_{treatment}.svg").write_text(str(image), encoding="utf-8")


def _invalid_graph_gallery(output: Path, progress: Path, seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    examples = []
    for row in _records(progress):
        for candidate in row["sampled_candidates"]:
            graph = candidate.get("graph")
            if graph and not candidate.get("raw_smiles"):
                examples.append((int(row["input_index"]), graph, candidate.get("decode_diagnostic") or {}))
                break
        if len(examples) == 6:
            break
    if not examples:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (index, graph, diagnostic) in zip(axes.flat, examples):
        network = nx.Graph()
        network.add_nodes_from(range(len(graph["atoms"])))
        for i, j, bond in graph["bonds"]:
            network.add_edge(i, j, bond=bond)
        positions = nx.spring_layout(network, seed=42)
        labels = {i: f"{atom}{i}" for i, atom in enumerate(graph["atoms"])}
        nx.draw_networkx_nodes(network, positions, ax=ax, node_size=430, node_color="#f0f0f0", edgecolors="#333333")
        nx.draw_networkx_labels(network, positions, labels=labels, ax=ax, font_size=8)
        colors = {1: "#555555", 2: "#377eb8", 3: "#e41a1c", 4: "#984ea3"}
        for bond, color in colors.items():
            edges = [(i, j) for i, j, data in network.edges(data=True) if data["bond"] == bond]
            nx.draw_networkx_edges(network, positions, edgelist=edges, edge_color=color,
                                   width=1.5 + 0.5 * bond, ax=ax)
        ax.set_title(f"Spectrum {index}: {diagnostic.get('error_type') or 'decode failure'}", fontsize=10)
        ax.axis("off")
    for ax in list(axes.flat)[len(examples):]:
        ax.axis("off")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"invalid_raw_graphs_seed{seed}.{suffix}", dpi=180)
    plt.close(fig)


def report(
    run_dir: Path,
    split: str,
    seeds: list[int],
    ablations: list[str],
    stage_paths: dict[str, Path] | None = None,
) -> dict:
    run_dir = Path(run_dir)
    output = run_dir / "reports" / split
    output.mkdir(parents=True, exist_ok=True)
    datasets = {}
    summaries = []
    failures = {}
    for seed in seeds:
        for ablation in ablations:
            stage = (stage_paths or {}).get(
                ablation, run_dir / f"seed{seed}" / ablation
            )
            sample_path = stage / f"{split}_samples.json"
            progress_path = stage / f"{split}_samples.json.progress.jsonl"
            if not sample_path.is_file() or not progress_path.is_file():
                print(f"缺少已完成采样，暂不汇总: {sample_path}", flush=True)
                continue
            payload = json.loads(sample_path.read_text(encoding="utf-8"))
            molecules, failure_counts = _per_molecule(_records(progress_path))
            datasets[(seed, ablation)] = molecules
            failures[f"seed{seed}/{ablation}"] = dict(failure_counts)
            pool_rows = [row for row in molecules
                         if row["exact_inchikey_pool_hit"] is not None]
            pool_hits = sum(row["exact_inchikey_pool_hit"] for row in pool_rows)
            raw_pool_rows = [row for row in molecules
                             if row["raw_exact_inchikey_generation_hit"] is not None]
            raw_pool_hits = sum(
                row["raw_exact_inchikey_generation_hit"] for row in raw_pool_rows
            )
            candidate_budget = payload.get("metrics", {}).get("samples_per_input")
            summaries.append({"seed": seed, "ablation": ablation, "spectra": len(molecules),
                "raw_morgan_top5": _mean([row["raw_morgan_top5"] for row in molecules if row["raw_morgan_top5"] is not None]),
                "connected_formula_at5": _mean([row["connected_formula_at5"] for row in molecules]),
                "raw_validity": _mean([row["raw_validity"] for row in molecules]),
                "candidate_pool": {
                    "candidate_budget_per_spectrum": candidate_budget,
                    "raw_generation_exact_inchikey_hits": raw_pool_hits,
                    "spectra_with_reference_for_raw_generation": len(raw_pool_rows),
                    "spectra_without_reference_for_raw_generation": (
                        len(molecules) - len(raw_pool_rows)
                    ),
                    "raw_generation_exact_inchikey_coverage_fraction": (
                        raw_pool_hits / len(molecules) if molecules else None
                    ),
                    "exact_inchikey_hits": pool_hits,
                    "spectra_with_reference": len(pool_rows),
                    "spectra_without_reference": len(molecules) - len(pool_rows),
                    "exact_inchikey_coverage_fraction": (
                        pool_hits / len(molecules) if molecules else None
                    ),
                    "exact_inchikey_coverage_at_100": (
                        pool_hits / len(molecules)
                        if molecules and candidate_budget == 100 else None
                    ),
                    "coverage_denominator_all_evaluated_spectra": len(molecules),
                    "mean_valid_candidates": _mean([
                        row["ranked_valid_candidate_count"] for row in molecules
                    ]),
                    "mean_unique_candidates": _mean([
                        row["ranked_unique_candidate_count"] for row in molecules
                    ]),
                    "mean_raw_valid_candidates": _mean([
                        row["raw_valid_candidate_count"] for row in molecules
                    ]),
                    "mean_raw_unique_candidates": _mean([
                        row["raw_unique_candidate_count"] for row in molecules
                    ]),
                },
                # Preserve every metric emitted by the authoritative evaluator;
                # aliases alone can silently omit newly added metrics.
                "all_evaluation_metrics": payload.get("metrics", {})})
            with (output / f"seed{seed}_{ablation}_per_molecule.jsonl").open("w", encoding="utf-8") as stream:
                for row in molecules:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    paired = []
    direct = []
    for seed in seeds:
        baseline = datasets.get((seed, "global_only"))
        if not baseline:
            continue
        by_baseline = {row["input_index"]: row for row in baseline}
        for ablation in ablations:
            if ablation == "global_only" or (seed, ablation) not in datasets:
                continue
            comparison = {row["input_index"]: row for row in datasets[(seed, ablation)]}
            if set(by_baseline) != set(comparison):
                raise ValueError(f"配对谱图集合不一致: seed{seed}/{ablation}")
            points = [(by_baseline[index]["raw_morgan_top5"], comparison[index]["raw_morgan_top5"])
                      for index in sorted(by_baseline)
                      if by_baseline[index]["raw_morgan_top5"] is not None
                      and comparison[index]["raw_morgan_top5"] is not None]
            differences = [right - left for left, right in points]
            validity_differences = [comparison[index]["raw_validity"] - by_baseline[index]["raw_validity"]
                                    for index in sorted(by_baseline)]
            formula_differences = [comparison[index]["connected_formula_at5"] -
                                   by_baseline[index]["connected_formula_at5"]
                                   for index in sorted(by_baseline)]
            paired.append({"seed": seed, "ablation": ablation,
                "raw_morgan_top5_delta": _paired_interval(differences, seed),
                "raw_validity_delta": _paired_interval(validity_differences, seed),
                "connected_formula_at5_delta": _paired_interval(formula_differences, seed),
                "points": points})
        for left_name, right_name in (("global_only_extended", "cascade_masked"),
                                      ("global_only_extended", "cascade_unsupervised"),
                                      ("global_only_extended", "cascade_supervised"),
                                      ("cascade_masked", "cascade_unsupervised"),
                                      ("cascade_unsupervised", "cascade_supervised"),
                                      ("cascade_masked", "cascade_supervised")):
            left_rows = datasets.get((seed, left_name))
            right_rows = datasets.get((seed, right_name))
            if not left_rows or not right_rows:
                continue
            by_left = {row["input_index"]: row for row in left_rows}
            by_right = {row["input_index"]: row for row in right_rows}
            if set(by_left) != set(by_right):
                raise ValueError(f"配对谱图集合不一致: seed{seed}/{left_name}/{right_name}")
            differences = [
                (by_right[index]["raw_morgan_top5"] or 0) -
                (by_left[index]["raw_morgan_top5"] or 0)
                for index in sorted(by_left)
            ]
            validity_differences = [by_right[index]["raw_validity"] - by_left[index]["raw_validity"]
                                    for index in sorted(by_left)]
            formula_differences = [by_right[index]["connected_formula_at5"] -
                                   by_left[index]["connected_formula_at5"]
                                   for index in sorted(by_left)]
            direct.append({"seed": seed, "comparison": f"{right_name} - {left_name}",
                           "raw_morgan_top5_delta": _paired_interval(differences, seed),
                           "raw_validity_delta": _paired_interval(validity_differences, seed),
                           "connected_formula_at5_delta": _paired_interval(formula_differences, seed)})
    summary = {"split": split, "protocol": "paired_same_subset_raw_candidate_metrics",
               "models": summaries, "paired_vs_global_only": [
                   {key: value for key, value in item.items() if key != "points"} for item in paired],
               "paired_cascade": direct,
               "failure_counts": failures}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    visualization_warnings = []
    if summaries:
        for name, render in (
            ("summary plots", lambda: _plot_summary(output, summaries, paired)),
            ("molecule gallery", lambda: _case_gallery(output, paired, datasets)),
        ):
            try:
                render()
            except Exception as exc:
                warning = f"{name} skipped: {type(exc).__name__}: {exc}"
                visualization_warnings.append(warning)
                print(warning, flush=True)
        for seed in seeds:
            progress = run_dir / f"seed{seed}" / "cascade_supervised" / f"{split}_samples.json.progress.jsonl"
            if progress.is_file():
                try:
                    _invalid_graph_gallery(output, progress, seed)
                except Exception as exc:
                    warning = f"invalid-graph gallery seed {seed} skipped: {type(exc).__name__}: {exc}"
                    visualization_warnings.append(warning)
                    print(warning, flush=True)
    if visualization_warnings:
        summary["visualization_warnings"] = visualization_warnings
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"实验汇总与图像: {output}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--stage-path", action="append", default=[], metavar="NAME=PATH",
        help="Read an ablation's samples from an existing stage directory outside run_dir.",
    )
    parser.add_argument("--ablations", nargs="+", default=[
        "global_only", "global_only_extended", "cascade_masked", "cascade_unsupervised", "cascade_supervised",
    ])
    args = parser.parse_args()
    stage_paths = {}
    for value in args.stage_path:
        if "=" not in value:
            parser.error("--stage-path must have the form NAME=PATH")
        name, path = value.split("=", 1)
        if not name or not path or name in stage_paths:
            parser.error("--stage-path names and paths must be nonempty and names unique")
        stage_paths[name] = Path(path)
    report(args.run_dir, args.split, args.seeds, args.ablations, stage_paths)


if __name__ == "__main__":
    main()
