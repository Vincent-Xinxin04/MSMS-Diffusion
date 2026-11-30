#!/usr/bin/env python3
"""Fine-tune official DiffMS and FRIGID checkpoints on the fixed NIST20 third split.

This runner intentionally has no validation loop or logger. It uses only the
fixed train inputs and references; test evaluation is a separate, one-shot step.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
ROOT = CODE_ROOT.parent
DATA = ROOT / "data" / "Processed data" / "NIST20_third_subset"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def formula_atom_counts(value: str | None):
    if not isinstance(value, str) or not value:
        return None
    matches = list(re.finditer(r"([A-Z][a-z]?)([0-9]*)", value))
    core = "".join(match.group(0) for match in matches)
    suffix = value[len(core):]
    if not matches or (suffix and not re.fullmatch(r"(?:[+-]\d+|\d+[+-]|[+-])", suffix)):
        return None
    counts = {}
    for match in matches:
        symbol, amount = match.groups()
        if symbol == "D":
            symbol = "H"  # reference InChIKeys/SMILES omit deuterium isotopes
        counts[symbol] = counts.get(symbol, 0) + int(amount or 1)
    return counts


def formulas_equivalent(left: str | None, right: str | None) -> bool:
    left_counts = formula_atom_counts(left)
    return left_counts is not None and left_counts == formula_atom_counts(right)


def fixed_pairs():
    inputs = DATA / "raw_data" / "train_inputs.jsonl.gz"
    refs_path = DATA / "annotation_data" / "train_references.json.gz"
    with gzip.open(refs_path, "rt", encoding="utf-8") as stream:
        refs = json.load(stream)["structures"]
    rows, excluded = [], {}
    for source in read_jsonl_gz(inputs):
        sample_id = str(source.get("id", ""))
        inchikey = source.get("inchikey")
        ref = refs.get(inchikey)
        if not sample_id or not ref or not ref.get("smiles"):
            excluded["missing_reference"] = excluded.get("missing_reference", 0) + 1
            continue
        row = {
            "sample_id": sample_id,
            "formula": source.get("formula"),
            "precursor_type": source.get("precursor_type"),
            "precursor_mz": source.get("precursor_mz"),
            "collision_energy": source.get("collision_energy"),
            "instrument_type": source.get("instrument_type"),
            "ion_mode": source.get("ion_mode"),
            "peaks": source.get("peaks"),
            "inchikey": inchikey,
            "smiles": ref["smiles"],
        }
        if not formulas_equivalent(row["formula"], ref.get("formula")):
            excluded["formula_mismatch"] = excluded.get("formula_mismatch", 0) + 1
            continue
        rows.append(row)
    return inputs, refs_path, rows, excluded


def prepare_test_bundle(output_dir: Path):
    inputs = DATA / "raw_data" / "test_inputs.jsonl.gz"
    refs_path = DATA / "annotation_data" / "test_references.json.gz"
    with gzip.open(refs_path, "rt", encoding="utf-8") as stream:
        refs = json.load(stream)["structures"]
    model_input, truth = [], []
    excluded = {}
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    for source in read_jsonl_gz(inputs):
        sample_id = str(source.get("id", ""))
        ref = refs.get(source.get("inchikey"))
        if not sample_id or not ref or not ref.get("smiles"):
            excluded["missing_reference"] = excluded.get("missing_reference", 0) + 1
            continue
        mol = Chem.MolFromSmiles(ref["smiles"])
        if (mol is None or Chem.MolToInchiKey(mol) != source.get("inchikey")
                or not formulas_equivalent(CalcMolFormula(mol), source.get("formula"))
                or not formulas_equivalent(ref.get("formula"), source.get("formula"))):
            excluded["reference_mismatch"] = excluded.get("reference_mismatch", 0) + 1
            continue
        model_input.append({
            "sample_id": sample_id, "formula": source.get("formula"),
            "precursor_type": source.get("precursor_type"),
            "precursor_mz": source.get("precursor_mz"),
            "collision_energy": source.get("collision_energy"),
            "instrument_type": source.get("instrument_type"),
            "ion_mode": source.get("ion_mode"), "peaks": source.get("peaks"),
        })
        truth.append({"sample_id": sample_id, "target_inchikey": source["inchikey"],
                      "target_smiles": ref["smiles"], "target_formula": ref["formula"]})
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_model_input.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in model_input),
        encoding="utf-8",
    )
    (output_dir / "test_ground_truth.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in truth),
        encoding="utf-8",
    )
    manifest = {
        "schema": "nist20_third_test_bundle_v1", "split": "NIST20_third_subset/test",
        "records": len(model_input), "excluded": excluded,
        "source_inputs_sha256": sha256(inputs), "source_references_sha256": sha256(refs_path),
        "model_input_sha256": sha256(output_dir / "test_model_input.jsonl"),
        "ground_truth_sha256": sha256(output_dir / "test_ground_truth.jsonl"),
    }
    (output_dir / "test_bundle_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def prepare_train_bundle(output_dir: Path):
    inputs, refs_path, rows, excluded = fixed_pairs()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / "train_model_input.jsonl"
    with input_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps({k: v for k, v in row.items() if k != "smiles"},
                                    ensure_ascii=False) + "\n")
    manifest = {
        "schema": "nist20_third_train_bundle_v1", "split": "NIST20_third_subset/train",
        "records": len(rows), "excluded": excluded,
        "source_inputs_sha256": sha256(inputs), "source_references_sha256": sha256(refs_path),
        "model_input_sha256": sha256(input_path),
        "sample_ids_sha256": hashlib.sha256(
            "\n".join(row["sample_id"] for row in rows).encode()
        ).hexdigest(),
    }
    (output_dir / "train_bundle_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_run_manifest(folder: Path, model: str, rows: list[dict], excluded: dict,
                       input_path: Path, refs_path: Path, config: dict):
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "nist20_third_baseline_finetune_v1",
        "model": model,
        "seed": int(config.get("seed", 42)),
        "split": "NIST20_third_subset/train",
        "validation_used": False,
        "test_used_for_training_or_selection": False,
        "train_spectra": len(rows),
        "excluded": excluded,
        "input_sha256": sha256(input_path),
        "references_sha256": sha256(refs_path),
        "config": config,
        "sample_ids_sha256": hashlib.sha256(
            "\n".join(row["sample_id"] for row in rows).encode()
        ).hexdigest(),
    }
    (folder / "run_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def seed_everything(seed: int, torch):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_train_datamodule(pl, loader):
    class TrainDataModule(pl.LightningDataModule):
        def train_dataloader(self):
            return loader
    return TrainDataModule()


def train_diffms(args):
    repo = CODE_ROOT / "baselines" / "DiffMS"
    sys.path.insert(0, str(CODE_ROOT / "src"))
    sys.path[:0] = [str(repo), str(repo / "src")]
    import numpy as np
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from src.mist.data import featurizers
    from src.mist.data.data import Spectra, Mol
    from src.mist.data.datasets import get_paired_loader_graph
    from src.mist.utils.chem_utils import ION_LST, VALID_ELEMENTS, ion_remap
    from src.mist.utils.spectra_utils import assign_subforms, process_spec_file
    from src.mist.data.featurizers import PeakFormula
    from src.mist.data.datasets import SpectraMolDataset
    from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete

    from reproduction import diffms

    seed_everything(args.seed, torch)
    diffms.prepare_assets()
    official = diffms.checkpoint_from_directory(args.official_dir)
    model, _, cfg = diffms.load_release_model(
        official, repo, torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.train_metrics = TrainMolecularMetricsDiscrete(model.dataset_info)
    cfg.train.n_epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.eval_batch_size = args.batch_size
    cfg.train.lr = args.lr
    cfg.train.weight_decay = 1e-12
    cfg.train.optimizer = "adamw"
    cfg.train.scheduler = "one_cycle"
    cfg.train.pct_start = 0.3
    cfg.train.seed = args.seed
    cfg.general.gpus = 1

    class InputPeakFormula(PeakFormula):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.annotations_by_name = {}

        def _get_peak_dict(self, spec):
            tree = self.annotations_by_name[spec.get_spec_name()]
            table = tree["output_tbl"]
            return {
                "frags": [] if table is None else table["formula"],
                "intens": [] if table is None else table["ms2_inten"],
                "ions": [] if table is None else table["ions"],
                "root_form": tree["cand_form"], "root_ion": tree["cand_ion"],
            }

    input_path, refs_path, rows, excluded = fixed_pairs()
    valid_rows = []
    for row in rows:
        ion = ion_remap.get(row.get("precursor_type"), row.get("precursor_type"))
        if ion not in ION_LST or not row.get("formula") or not row.get("peaks"):
            excluded["unsupported_spectrum"] = excluded.get("unsupported_spectrum", 0) + 1
            continue
        if re.search(r"D\d*", row["formula"]):
            excluded["unsupported_deuterium_isotope"] = excluded.get("unsupported_deuterium_isotope", 0) + 1
            continue
        mol = Mol.MolFromSmiles(row["smiles"], inchikey=row["inchikey"])
        if mol is None or not formulas_equivalent(mol.mol_formula, row["formula"]):
            excluded["invalid_or_mismatched_structure"] = excluded.get("invalid_or_mismatched_structure", 0) + 1
            continue
        if any(a.GetSymbol() not in ["C", "O", "P", "N", "S", "Cl", "F", "H"]
                              for a in mol.get_rdkit_mol().GetAtoms()):
            excluded["unsupported_structure"] = excluded.get("unsupported_structure", 0) + 1
            continue
        valid_rows.append((row, mol, ion))

    peak_featurizer = InputPeakFormula(
        subform_folder=str(repo / "data" / "msg"),
        cls_type=str(cfg.dataset.cls_type), inten_transform=str(cfg.dataset.inten_transform),
        max_peaks=int(cfg.dataset.max_peaks), cache_featurizers=False,
    )
    paired = featurizers.PairedFeaturizer(
        spec_featurizer=peak_featurizer,
        mol_featurizer=featurizers.FingerprintFeaturizer(fp_names=["morgan4096"], **cfg.dataset),
        graph_featurizer=featurizers.GraphFeaturizer(**cfg.dataset),
    )
    spectra_mols, used_rows = [], []
    for row, mol, ion in valid_rows:
        peaks = np.asarray(row["peaks"], dtype=float)
        if peaks.ndim != 2 or peaks.shape[1] != 2 or not len(peaks):
            excluded["malformed_peaks"] = excluded.get("malformed_peaks", 0) + 1
            continue
        if row.get("precursor_mz"):
            peaks = peaks[peaks[:, 0] <= float(row["precursor_mz"]) + 1.0]
        processed = process_spec_file({"parentmass": row.get("precursor_mz", 0)},
                                      [("collision", peaks)])
        if processed is None or not len(processed):
            excluded["empty_processed_spectrum"] = excluded.get("empty_processed_spectrum", 0) + 1
            continue
        peak_featurizer.annotations_by_name[row["sample_id"]] = assign_subforms(
            row["formula"], processed, ion, mass_diff_thresh=15
        )
        spectrum = Spectra(spectra_name=row["sample_id"], spectra_formula=row["formula"],
                           instrument=str(row.get("instrument_type") or ""))
        spectra_mols.append((spectrum, mol))
        used_rows.append(row)

    if not spectra_mols:
        raise RuntimeError("DiffMS: no train examples survived native feature construction")
    dataset = SpectraMolDataset(spectra_mol_list=spectra_mols, featurizer=paired,
                                **cfg.dataset)
    dataset.set_train_mode(True)
    loader = get_paired_loader_graph(dataset, shuffle=True, batch_size=args.batch_size,
                                     num_workers=0, pin_memory=True)

    out = args.output.resolve()
    config = {
        "initial_checkpoint": str(official), "initial_checkpoint_sha256": sha256(official),
        "epochs": args.epochs, "batch_size_per_gpu": args.batch_size, "devices": 1, "seed": args.seed,
        "optimizer": "AdamW", "lr": args.lr, "weight_decay": 1e-12,
        "scheduler": "OneCycleLR", "pct_start": 0.3,
        "encoder_strategy": "fully_trainable (native default)",
        "validation": False, "dataset": "NIST20_third_subset/train",
        "input_feature_source": "observed peaks + precursor formula subformula enumeration; no ground-truth fragment labels",
        "usable_train_spectra": len(spectra_mols), "seed": args.seed,
    }
    write_run_manifest(out, "DiffMS", used_rows, excluded,
                       input_path, refs_path, config)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    callback = ModelCheckpoint(
        dirpath=out / "checkpoints", filename="epoch{epoch:03d}", save_top_k=-1,
        every_n_epochs=15, save_last=True,
    )
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_epochs=args.epochs, callbacks=[callback], logger=False, enable_progress_bar=True,
        enable_model_summary=False, default_root_dir=str(out), log_every_n_steps=100,
        deterministic=False,
    )
    trainer.fit(model, datamodule=make_train_datamodule(pl, loader))
    final = out / "checkpoints" / "final.ckpt"
    shutil.copy2(out / "checkpoints" / "last.ckpt", final)
    (out / "status.json").write_text(json.dumps({"status": "completed", "epochs": args.epochs,
                                                   "checkpoint": str(final),
                                                   "checkpoint_sha256": sha256(final)}, indent=2) + "\n")


def train_frigid(args):
    repo = CODE_ROOT / "baselines" / "FRIGID"
    sys.path[:0] = [str(CODE_ROOT / "src"), str(repo / "src")]
    import numpy as np
    import torch
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import Dataset, DataLoader
    from omegaconf import open_dict
    from dlm.model import DLM
    from dlm.utils.utils_data import get_tokenizer
    from dlm.utils.utils_chem import smiles_to_safe
    from reproduction.frigid import export_mist_fingerprints, prepare_assets
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    seed_everything(args.seed, torch)
    prepare_assets(full=False, mist_only=False)
    input_path, refs_path, rows, excluded = fixed_pairs()
    out = args.output.resolve()
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    model_input = data_dir / "train_model_input.jsonl"
    # Require the reference structure, its recorded key and formula to agree
    # before using it as a decoder target.
    checked_rows = []
    for row in rows:
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None or not formulas_equivalent(CalcMolFormula(mol), row["formula"]):
            excluded["invalid_or_mismatched_structure"] = excluded.get("invalid_or_mismatched_structure", 0) + 1
            continue
        if Chem.MolToInchiKey(mol) != row["inchikey"]:
            excluded["inchikey_mismatch"] = excluded.get("inchikey_mismatch", 0) + 1
            continue
        checked_rows.append(row)
    rows = checked_rows
    refs = {row["sample_id"]: row for row in rows}
    with model_input.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps({k: v for k, v in row.items() if k != "smiles"},
                                    ensure_ascii=False) + "\n")
    mist_checkpoint_dir = args.official_dir.resolve()
    fingerprint_path = data_dir / "mist_train_fingerprints.mmap"
    meta_path = fingerprint_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    if not (fingerprint_path.is_file() and meta and meta.get("sample_ids") == list(refs)):
        export_mist_fingerprints(model_input, fingerprint_path, mist_checkpoint_dir)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    matrix = np.memmap(fingerprint_path, dtype=np.float16, mode="r", shape=(len(rows), 4096))
    statuses = meta["statuses"]
    # The exporter records successful MIST predictions as the explicit string
    # "ok". Treating success as None silently excluded every usable spectrum.
    eligible = [i for i, status in enumerate(statuses) if status == "ok"]
    if not eligible:
        raise RuntimeError("FRIGID: MIST did not produce any usable training fingerprints")

    checkpoint = (args.dlm_checkpoint or
                  mist_checkpoint_dir / "frigid_pretrained_checkpoints" / "DLM.ckpt").resolve()
    model = DLM.load_from_checkpoint(str(checkpoint), map_location="cpu", weights_only=False)
    config = model.config
    batch_size, epochs, lr = args.batch_size, args.epochs, args.lr
    steps_per_epoch = math.ceil(len(eligible) / batch_size)
    total_steps = steps_per_epoch * epochs
    with open_dict(config.optim):
        config.optim.lr = lr
        config.optim.weight_decay = 0.0
    if config.model.get("lr_scheduler") is not None:
        with open_dict(config.model.lr_scheduler):
            config.model.lr_scheduler.T_max = total_steps
            config.model.lr_scheduler.eta_min = lr * 0.1
            config.model.lr_scheduler.warmup_steps = max(1, int(total_steps * 0.05))
    tokenizer = get_tokenizer(config.data.get("hf_cache_dir", None))
    class PairedDataset(Dataset):
        def __len__(self): return len(eligible)
        def __getitem__(self, j):
            i = eligible[j]
            row = rows[i]
            safe = smiles_to_safe(row["smiles"])
            if not safe:
                raise ValueError(f"SAFE conversion failed for sample {row['sample_id']}")
            return {"safe": safe, "formula": row["formula"],
                    "fingerprint": torch.from_numpy(np.asarray(matrix[i], dtype=np.float32).copy())}

    def collate(examples):
        batch = tokenizer([x["safe"] for x in examples], return_tensors="pt", padding=True,
                          truncation=True, max_length=int(config.model.max_position_embeddings))
        batch.pop("token_type_ids", None)
        batch["formula"] = [x["formula"] for x in examples]
        batch["fingerprint"] = torch.stack([x["fingerprint"] for x in examples]).float()
        batch["fingerprint_mask"] = torch.ones(len(examples), dtype=torch.float32)
        return batch

    loader = DataLoader(PairedDataset(), batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, collate_fn=collate)
    run_config = {
        "initial_checkpoint": str(checkpoint), "initial_checkpoint_sha256": sha256(checkpoint),
        "encoder_checkpoint": str(mist_checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"),
        "encoder_checkpoint_sha256": sha256(mist_checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"),
        "epochs": epochs, "batch_size_per_gpu": batch_size, "devices": 1, "seed": args.seed,
        "optimizer": "AdamW", "lr": lr, "weight_decay": 0.0,
        "scheduler": "cosine with 5% linear warmup", "total_steps": total_steps,
        "mist_encoder": "frozen; official MIST probabilities precomputed from spectra",
        "fingerprint_conditioning": "spectrum-derived MIST predictions, never target Morgan fingerprints",
        "validation": False, "dataset": "NIST20_third_subset/train",
        "usable_train_spectra": len(eligible), "mist_failed_spectra": len(rows) - len(eligible),
        "mist_status_counts": dict(sorted(Counter(str(status) for status in statuses).items())),
        "seed": args.seed,
    }
    write_run_manifest(out, "FRIGID", [rows[i] for i in eligible], excluded,
                       input_path, refs_path, run_config)
    (out / "config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    class TrainDataModule(L.LightningDataModule):
        def train_dataloader(self): return loader

    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        max_epochs=epochs, logger=False, enable_progress_bar=True, enable_model_summary=False,
        deterministic=False, default_root_dir=str(out), log_every_n_steps=50,
        callbacks=[ModelCheckpoint(dirpath=out / "checkpoints", filename="epoch{epoch:02d}",
                                   save_top_k=-1, every_n_epochs=2, save_last=True,
                                   enable_version_counter=False)],
    )
    trainer.fit(model, datamodule=TrainDataModule())
    final = out / "checkpoints" / "final.ckpt"
    shutil.copy2(out / "checkpoints" / "last.ckpt", final)
    (out / "status.json").write_text(json.dumps({"status": "completed", "epochs": epochs,
                                                   "checkpoint": str(final),
                                                   "checkpoint_sha256": sha256(final)}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="model", required=True)
    prep_train = sub.add_parser("prepare-train")
    prep_train.add_argument("--output-dir", type=Path, required=True)
    prep_test = sub.add_parser("prepare-test")
    prep_test.add_argument("--output-dir", type=Path, required=True)
    for name in ("diffms", "frigid"):
        p = sub.add_parser(name)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--official-dir", type=Path, required=True)
        p.add_argument("--seed", type=int, default=42)
        if name == "frigid":
            p.add_argument("--dlm-checkpoint", type=Path)
            p.add_argument("--epochs", type=int, default=10)
            p.add_argument("--batch-size", type=int, default=64)
            p.add_argument("--lr", type=float, default=1e-5)
        else:
            p.add_argument("--epochs", type=int, default=75)
            p.add_argument("--batch-size", type=int, default=96)
            p.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if args.model == "prepare-train":
        prepare_train_bundle(args.output_dir.resolve())
        return
    if args.model == "prepare-test":
        prepare_test_bundle(args.output_dir.resolve())
        return
    {"diffms": train_diffms, "frigid": train_frigid}[args.model](args)


if __name__ == "__main__":
    main()
