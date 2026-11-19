"""Paired spectrum-condition interventions with formula and sampler held fixed."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch
from rdkit import Chem

from src.analysis.rdkit_functions import formula_to_X
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.experiment_nist20 import check_gpus
from src.experiment_report_nist20 import _paired_interval, _per_molecule, _records
from src.experiment_subset_nist20 import ROOT
from src.experiment_bond_diagnostics import _model
from src.sample import _file_signature, collate_inference, load_inference_samples
from src.train import pair_mask
from src.utils import load_config, set_seed


def prepare_matched_inputs(samples_path: Path, output_dir: Path,
                           max_peaks: int, atom_types: list[str], limit: int | None) -> tuple[Path, Path, int, dict]:
    samples = load_inference_samples(str(samples_path), max_peaks, None, atom_types)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[str(sample["formula"])].append(index)

    donor_for: dict[int, int] = {}
    for indices in groups.values():
        signatures = {index: tuple(tuple(map(float, peak)) for peak in samples[index]["S"])
                      for index in indices}
        if len(set(signatures.values())) < 2:
            continue
        for index in indices:
            other = next((candidate for candidate in indices
                          if signatures[candidate] != signatures[index]), None)
            if other is not None:
                donor_for[index] = other

    selected = sorted(donor_for)
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("没有找到包含不同谱图、且存在同分子式 donor 的输入")

    output_dir.mkdir(parents=True, exist_ok=True)
    inputs_path = output_dir / "matched_formula_inputs.jsonl.gz"
    donor_path = output_dir / "same_formula_donors.json"
    donors = {}
    same_parent_donors = different_parent_donors = 0
    with gzip.open(inputs_path, "wt", encoding="utf-8", newline="\n") as stream:
        for local_index, source_index in enumerate(selected):
            sample = samples[source_index]
            donor = samples[donor_for[source_index]]
            if str(sample.get("inchikey") or "") == str(donor.get("inchikey") or ""):
                same_parent_donors += 1
            else:
                different_parent_donors += 1
            payload = {
                "id": sample.get("id", source_index),
                "formula": str(sample["formula"]),
                "inchikey": sample.get("inchikey"),
                "S": sample["S"],
            }
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
            donors[str(local_index)] = {
                "formula": str(donor["formula"]), "S": donor["S"],
                "source_index": donor_for[source_index],
            }
    donor_path.write_text(json.dumps({"donors": donors}, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    formulas = defaultdict(int)
    for index in selected:
        formulas[str(samples[index]["formula"])] += 1
    return inputs_path, donor_path, len(selected), {
        "source_sample_count": len(samples),
        "eligible_sample_count": len(donor_for),
        "selected_sample_count": len(selected),
        "selected_formula_count": len(formulas),
        "max_same_formula_group": max(formulas.values()),
        "same_parent_donor_count": same_parent_donors,
        "different_parent_same_formula_donor_count": different_parent_donors,
    }


def reference_adjacency(formula: str, smiles: str, atom_types: list[str],
                        num_bond_types: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Build one fixed reference graph in formula_to_X's element-grouped atom order."""
    X = formula_to_X(formula, atom_types)
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    if X is None or molecule is None or molecule.GetNumAtoms() != X.shape[0]:
        return None
    slots: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(X):
        slots[atom_types[int(row.argmax())]].append(index)
    used: dict[str, int] = defaultdict(int)
    atom_to_slot = {}
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        offset = used[symbol]
        if offset >= len(slots[symbol]):
            return None
        atom_to_slot[atom.GetIdx()] = slots[symbol][offset]
        used[symbol] += 1
    if any(used[symbol] != len(symbol_slots) for symbol, symbol_slots in slots.items()):
        return None

    n = X.shape[0]
    A = torch.zeros(1, n, n, num_bond_types, dtype=torch.float32, device=device)
    A[..., 0] = 1
    bond_class = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
        Chem.BondType.AROMATIC: 1,
    }
    for bond in molecule.GetBonds():
        label = bond_class.get(bond.GetBondType(), 1)
        if label >= num_bond_types:
            return None
        left, right = atom_to_slot[bond.GetBeginAtomIdx()], atom_to_slot[bond.GetEndAtomIdx()]
        A[0, left, right] = 0
        A[0, right, left] = 0
        A[0, left, right, label] = 1
        A[0, right, left, label] = 1
    return X.unsqueeze(0).to(device), A


def same_noise_condition_sensitivity(samples_path: Path, donor_path: Path,
                                     references_path: Path, checkpoint: Path,
                                     config_path: Path, seed: int, gpu: int,
                                     timesteps: list[int] | None = None) -> dict:
    """Compare denoiser probabilities on identical forward-noised reference graphs."""
    from src.sample import load_reference_smiles

    device = torch.device(f"cuda:{gpu}")
    model, cfg, marginals = _model(checkpoint, device)
    total_steps = int(cfg.model.timesteps)
    timesteps = timesteps or sorted({total_steps, max(1, total_steps // 2), max(1, total_steps // 10)}, reverse=True)
    if any(step < 1 or step > total_steps for step in timesteps):
        raise ValueError(f"diagnostic timestep must be in 1..{total_steps}")
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule), total_steps, marginals)
    inputs = load_inference_samples(str(samples_path), int(cfg.dataset.max_peaks), None,
                                    list(cfg.dataset.atom_types))
    donor_map = json.loads(donor_path.read_text(encoding="utf-8"))["donors"]
    references = load_reference_smiles(str(references_path))
    observations = {step: {"zero": [], "same_formula_other": []} for step in timesteps}
    skipped = 0
    model.eval()
    with torch.inference_mode():
        for index, sample in enumerate(inputs):
            inchikey = str(sample.get("inchikey") or "").strip().upper()
            smiles = references.get(inchikey)
            target = reference_adjacency(str(sample["formula"]), smiles,
                                         list(cfg.dataset.atom_types),
                                         int(cfg.dataset.num_bond_types), device)
            donor = donor_map.get(str(index))
            if target is None or donor is None:
                skipped += 1
                continue
            X, clean = target
            node_mask = torch.ones(1, X.shape[1], dtype=torch.bool, device=device)
            pair = pair_mask(node_mask)
            controls = {
                "normal": sample["S"],
                "zero": [],
                "same_formula_other": donor["S"],
            }
            encoded = {}
            for mode, peaks in controls.items():
                condition_sample = {**sample, "S": peaks}
                batch, _, _ = collate_inference([condition_sample], list(cfg.dataset.atom_types), device)
                encoded[mode] = model.encode_condition(
                    batch["X"], batch["S"], batch["peak_mask"], batch["node_mask"], batch["conditions"]
                )
            for step in timesteps:
                set_seed((seed + index * 1_000_003 + step * 1009) % (2**32))
                t_int = torch.tensor([step], dtype=torch.long, device=device)
                noisy = apply_noise(clean, schedule.get_alpha_bar_int(t_int), transition, node_mask)
                time = torch.full((1,), step / total_steps, dtype=torch.float32, device=device)
                probs = {
                    mode: model.denoise(X, noisy, node_mask, time, cache)["guided_probs"].float()
                    for mode, cache in encoded.items()
                }
                normal = probs["normal"][pair].clamp_min(1e-8)
                target = clean[pair].argmax(-1)
                target_is_bond = target != 0
                normal_class = normal.argmax(-1)
                normal_is_bond = normal_class != 0
                normal_tp = (normal_is_bond & target_is_bond).sum()
                normal_nll = -normal.gather(1, target[:, None]).log().mean()
                normal_precision = normal_tp / normal_is_bond.sum().clamp_min(1)
                normal_recall = normal_tp / target_is_bond.sum().clamp_min(1)
                normal_type_accuracy = (
                    ((normal_class == target) & target_is_bond).sum()
                    / target_is_bond.sum().clamp_min(1)
                )
                for mode in ("zero", "same_formula_other"):
                    changed = probs[mode][pair].clamp_min(1e-8)
                    midpoint = (normal + changed) * 0.5
                    js = 0.5 * ((normal * (normal.log() - midpoint.log())).sum(-1)
                                + (changed * (changed.log() - midpoint.log())).sum(-1))
                    predicted_class = changed.argmax(-1)
                    predicted_is_bond = predicted_class != 0
                    true_positive = (predicted_is_bond & target_is_bond).sum()
                    observations[step][mode].append({
                        "mean_abs_probability_change": float((normal - changed).abs().mean()),
                        "mean_abs_bond_probability_change": float(
                            ((normal[:, 1:].sum(-1) - changed[:, 1:].sum(-1)).abs()).mean()
                        ),
                        "jensen_shannon": float(js.mean()),
                        # The clean reference graph is the denoising target, not a
                        # condition. These scores test whether the real spectrum
                        # guides the same noisy state toward its correct bonds.
                        "edge_nll": float(-changed.gather(1, target[:, None]).log().mean()),
                        "bond_precision": float(
                            true_positive / predicted_is_bond.sum().clamp_min(1)
                        ),
                        "bond_recall": float(
                            true_positive / target_is_bond.sum().clamp_min(1)
                        ),
                        "bond_type_accuracy": float(
                            ((predicted_class == target) & target_is_bond).sum()
                            / target_is_bond.sum().clamp_min(1)
                        ),
                        "edge_nll_delta_vs_normal": float(
                            -changed.gather(1, target[:, None]).log().mean() - normal_nll
                        ),
                        "bond_precision_delta_vs_normal": float(
                            true_positive / predicted_is_bond.sum().clamp_min(1) - normal_precision
                        ),
                        "bond_recall_delta_vs_normal": float(
                            true_positive / target_is_bond.sum().clamp_min(1) - normal_recall
                        ),
                        "bond_type_accuracy_delta_vs_normal": float(
                            ((predicted_class == target) & target_is_bond).sum()
                            / target_is_bond.sum().clamp_min(1) - normal_type_accuracy
                        ),
                    })

    result = {"protocol": "same_formula_same_reference_graph_same_forward_noise",
              "checkpoint": _file_signature(str(checkpoint)), "molecules": len(inputs) - skipped,
              "skipped_missing_reference_or_mapping": skipped, "timesteps": timesteps, "paired": {},
              "note": "Reference graphs are used only to construct the common forward-noised state; aromatic reference bonds map to the model's single-bond class for this sensitivity diagnostic."}
    for step in timesteps:
        result["paired"][str(step)] = {}
        for mode in ("zero", "same_formula_other"):
            result["paired"][str(step)][mode] = {
                metric: _paired_interval([row[metric] for row in observations[step][mode]], seed)
                for metric in ("mean_abs_probability_change", "mean_abs_bond_probability_change",
                               "jensen_shannon", "edge_nll", "bond_precision", "bond_recall",
                               "bond_type_accuracy", "edge_nll_delta_vs_normal",
                               "bond_precision_delta_vs_normal", "bond_recall_delta_vs_normal",
                               "bond_type_accuracy_delta_vs_normal")
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-molecules", type=int, default=128)
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third_cascade_base24_supervised12_gpu12")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third" / "data")
    parser.add_argument("--samples", type=Path, default=None)
    parser.add_argument("--reference-file", type=Path, default=None)
    parser.add_argument("--samples-per-input", type=int, default=5)
    parser.add_argument("--final-step-attempts", type=int, default=32)
    args = parser.parse_args()
    if args.max_molecules < 1 or args.samples_per_input < 1 or args.final_step_attempts < 1:
        parser.error("样本数、候选数和末步尝试数必须为正")
    check_gpus([args.gpu])

    stage = args.run_dir / f"seed{args.seed}" / "cascade_supervised"
    checkpoint, config_path = stage / "latest.pt", stage / "run_config.yaml"
    samples_path = args.samples or args.data_dir / "validation_inputs.jsonl.gz"
    references_path = args.reference_file or args.data_dir / "validation_references.json.gz"
    for path in (checkpoint, config_path, samples_path, references_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = load_config(str(stage), "run_config.yaml")
    output_dir = args.run_dir / "diagnostics" / f"spectrum_condition_seed{args.seed}_n{args.max_molecules}"
    matched_inputs, donor_path, sample_count, selection = prepare_matched_inputs(
        samples_path, output_dir, int(cfg.dataset.max_peaks),
        list(cfg.dataset.atom_types), args.max_molecules,
    )

    probability_report = same_noise_condition_sensitivity(
        matched_inputs, donor_path, references_path, checkpoint, config_path,
        args.seed, args.gpu,
    )
    (output_dir / "same_noise_probabilities.json").write_text(
        json.dumps(probability_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    mode_rows = {}
    mode_metrics = {}
    for mode in ("normal", "zero", "same_formula_other"):
        output = output_dir / f"{mode}.json"
        command = [sys.executable, "-m", "src.sample",
                   "--config", str(config_path), "--checkpoint", str(checkpoint),
                   "--samples", str(matched_inputs), "--reference-file", str(references_path),
                   "--output", str(output), "--device", "cuda", "--seed", str(args.seed),
                   "--samples-per-input", str(args.samples_per_input),
                   "--final-step-attempts", str(args.final_step_attempts),
                   "--spectrum-condition-control", mode]
        if mode == "same_formula_other":
            command += ["--spectrum-donor-file", str(donor_path)]
        if output.is_file():
            print(f"复用已完成输出: {output}", flush=True)
        else:
            progress = Path(str(output) + ".progress.jsonl")
            if progress.is_file():
                command.append("--resume")
            print("$ " + " ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, env=environment, check=True)

        progress = Path(str(output) + ".progress.jsonl")
        if not output.is_file() or not progress.is_file():
            raise FileNotFoundError(f"缺少已完成采样结果: {output}")
        payload = json.loads(output.read_text(encoding="utf-8"))
        molecules, failures = _per_molecule(_records(progress))
        by_index = {row["input_index"]: row for row in molecules}
        progress_rows = _records(progress)
        exact1, exact5 = {}, {}
        from src.metrics.molecular_metrics import compute_exact_match
        for row in progress_rows:
            reference = row.get("reference")
            ranked = row.get("ranked_candidates", [])
            exact1[row["input_index"]] = int(bool(reference and ranked and
                compute_exact_match([ranked[0].get("smiles")], [reference]) == 1.0))
            exact5[row["input_index"]] = int(bool(reference and any(
                compute_exact_match([candidate.get("smiles")], [reference]) == 1.0
                for candidate in ranked[:5])))
        if len(by_index) != sample_count:
            raise ValueError(f"{mode}: 期望 {sample_count} 条谱图，得到 {len(by_index)} 条")
        mode_rows[mode] = by_index
        mode_metrics[mode] = {
            "accuracy@1": payload["metrics"].get("Accuracy@1"),
            "accuracy@5": payload["metrics"].get("Accuracy@5"),
            "raw_morgan_top5": sum(r["raw_morgan_top5"] or 0 for r in molecules) / len(molecules),
            "raw_validity": sum(r["raw_validity"] for r in molecules) / len(molecules),
            "connected_formula_at5": sum(r["connected_formula_at5"] for r in molecules) / len(molecules),
            "exact1_by_input": exact1,
            "exact5_by_input": exact5,
            "failure_counts": dict(failures),
        }

    metrics = ("raw_morgan_top5", "raw_validity", "connected_formula_at5")
    paired = {}
    indices = sorted(mode_rows["normal"])
    for mode in ("zero", "same_formula_other"):
        paired[mode] = {}
        for metric in metrics:
            paired[mode][metric] = _paired_interval([
                mode_rows[mode][index][metric] - mode_rows["normal"][index][metric]
                for index in indices
            ], args.seed)
        paired[mode]["accuracy@1"] = _paired_interval([
            mode_metrics[mode]["exact1_by_input"][index]
            - mode_metrics["normal"]["exact1_by_input"][index]
            for index in indices
        ], args.seed)
        paired[mode]["accuracy@5"] = _paired_interval([
            mode_metrics[mode]["exact5_by_input"][index]
            - mode_metrics["normal"]["exact5_by_input"][index]
            for index in indices
        ], args.seed)

    result = {
        "protocol": "fixed_formula_same_checkpoint_paired_spectrum_condition_intervention",
        "checkpoint": _file_signature(str(checkpoint)),
        "source_samples": _file_signature(str(samples_path)),
        "reference_file": _file_signature(str(references_path)),
        "seed": args.seed,
        "samples_per_input": args.samples_per_input,
        "final_step_attempts": args.final_step_attempts,
        "selection": selection,
        "modes": {mode: {key: value for key, value in values.items()
                          if not key.endswith("_by_input") and key != "failure_counts"}
                  for mode, values in mode_metrics.items()},
        "paired_vs_normal": paired,
        "same_noise_probabilities": probability_report,
        "failure_counts": {mode: values["failure_counts"] for mode, values in mode_metrics.items()},
        "artifacts": {"matched_inputs": str(matched_inputs), "donor_map": str(donor_path)},
    }
    report_path = output_dir / "comparison.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"谱图条件干预对照: {report_path}", flush=True)
    print(json.dumps(result["modes"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(result["paired_vs_normal"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
