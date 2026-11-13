"""Run the frozen-checkpoint selective-guidance mechanism and generation audit."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.experiment_subset_nist20 import ROOT
from src.sample import _file_signature


def _figures(directory: Path, edge_report: dict, generation_report: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = edge_report["timesteps"]
    modes = edge_report["modes"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for mode in modes:
        for ax, key, ylabel in zip(axes,
                                   ("bond_ap", "nonbond_probability_change", "expected_excess_valence"),
                                   ("Bond AP", "Nonbond probability change", "Expected excess valence")):
            ax.plot(steps, [edge_report["metrics"][str(step)][mode][key] for step in steps],
                    marker="o", label=mode)
            ax.set(xlabel="Forward noise step", ylabel=ylabel)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(directory / "edge_mechanism.png", dpi=180)
    fig.savefig(directory / "edge_mechanism.svg")
    plt.close(fig)

    metrics = ("raw_morgan_top5", "raw_validity", "connected_formula_at5")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, label in zip(axes, metrics,
                              ("Raw Morgan@5", "Raw validity", "Connected formula@5")):
        ax.bar(list(generation_report["modes"]),
               [values[key] for values in generation_report["modes"].values()])
        ax.set(ylabel=label, ylim=(0, 1))
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(directory / "generation_metrics.png", dpi=180)
    fig.savefig(directory / "generation_metrics.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--edge-molecules", type=int, default=256)
    parser.add_argument("--generation-spectra", type=int, default=876)
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third_cascade_fullencoder_v2")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third" / "data")
    args = parser.parse_args()
    if args.edge_molecules < 1 or args.generation_spectra < 1:
        parser.error("诊断样本数必须大于零")
    common = ["--gpu", str(args.gpu), "--seed", str(args.seed),
              "--run-dir", str(args.run_dir), "--data-dir", str(args.data_dir)]
    edges = (args.run_dir / "diagnostics" /
             f"selective_guidance_edges_seed{args.seed}_n{args.edge_molecules}.json")
    checkpoint = args.run_dir / f"seed{args.seed}" / "cascade_supervised" / "latest.pt"
    annotation = args.data_dir / "validation_annotation.jsonl.gz"
    if not edges.is_file():
        command = [sys.executable, "-m", "src.diagnose_fragment_evidence_edges",
                   *common, "--max-molecules", str(args.edge_molecules),
                   "--draws", "3", "--selective"]
        print("$ " + " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    else:
        print(f"复用逐键诊断: {edges}", flush=True)
        prior_edges = json.loads(edges.read_text(encoding="utf-8"))
        signatures = {"checkpoint": _file_signature(str(checkpoint)),
                      "annotation": _file_signature(str(annotation))}
        if (prior_edges.get("inputs") != signatures or
                prior_edges.get("molecules") != args.edge_molecules or
                prior_edges.get("draws") != 3 or
                prior_edges.get("modes") != ["normal", "support", "support_valence"]):
            raise ValueError(f"已有逐键报告与当前检查点或参数不一致: {edges}")

    generation = (args.run_dir / "diagnostics" /
                  f"selective_guidance_seed{args.seed}_n{args.generation_spectra}" /
                  "comparison.json")
    if not generation.is_file():
        command = [sys.executable, "-m", "src.compare_selective_guidance",
                   *common, "--max-samples", str(args.generation_spectra)]
        print("$ " + " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    else:
        print(f"复用生成对照: {generation}", flush=True)

    edge_report = json.loads(edges.read_text(encoding="utf-8"))
    generation_report = json.loads(generation.read_text(encoding="utf-8"))
    if (generation_report.get("checkpoint_signature") != _file_signature(str(checkpoint)) or
            generation_report.get("spectra") != args.generation_spectra):
        raise ValueError(f"已有生成报告与当前检查点或参数不一致: {generation}")
    destination = args.run_dir / "diagnostics" / f"selective_guidance_audit_seed{args.seed}.json"
    summary = {
        "protocol": "fixed_checkpoint_same_noise_edges_and_paired_free_generation",
        "edge_report": str(edges.resolve()),
        "generation_report": str(generation.resolve()),
        "checkpoint": generation_report["checkpoint"],
        "edge_molecules": edge_report["molecules"],
        "generation_spectra": generation_report["spectra"],
        "generation_modes": generation_report["modes"],
        "paired_generation": generation_report["paired_vs_normal"],
        "edge_metrics": edge_report["metrics"],
        "paired_edges": edge_report["paired"],
        "failure_counts": generation_report["failure_counts"],
        "interpretation_rule": "Do not claim an improvement from a point estimate: inspect paired 95% intervals for Morgan@5, chemical validity, connected formula@5, AP, nonbond probability change, and excess valence.",
    }
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    _figures(destination.parent, edge_report, generation_report)
    print(f"完整诊断报告: {destination}", flush=True)
    for mode, values in generation_report["modes"].items():
        print(f"{mode}: Morgan@5={values['raw_morgan_top5']:.4f}, "
              f"validity={values['raw_validity']:.4f}, "
              f"connected_formula@5={values['connected_formula_at5']:.4f}", flush=True)


if __name__ == "__main__":
    main()
