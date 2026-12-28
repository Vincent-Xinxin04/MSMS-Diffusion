#!/usr/bin/env python3
"""Select deterministic molecule and spectrum inputs for fragment annotation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from data_processing.subset_nist20 import (
    SPLIT_DIR,
    file_state,
    iter_groups,
    read_references,
    remove_cross_split_connectivity,
    select_molecules,
    select_spectra,
    spectrum_key,
    stratum,
    valid_spectrum,
    write_grouped,
)


SPLITS = ("train", "validation", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(output: Path, fraction: float, seed: int, train_spectra: int) -> dict:
    inputs = {split: SPLIT_DIR / f"{split}.json" for split in SPLITS}
    references = {
        split: SPLIT_DIR / "references" / f"{split}_references.json.gz"
        for split in SPLITS
    }
    for path in (*inputs.values(), *references.values()):
        if not path.is_file():
            raise FileNotFoundError(path)

    signature = {
        "fraction": fraction,
        "seed": seed,
        "train_spectra_per_molecule": train_spectra,
        "inputs": {str(path): file_state(path) for path in inputs.values()},
        "references": {str(path): file_state(path) for path in references.values()},
    }
    manifest_path = output / "selection_manifest.json"
    if output.exists():
        if not manifest_path.is_file():
            raise FileExistsError(f"Incomplete selection staging directory: {output}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("signature") != signature:
            raise ValueError(f"Selection staging signature differs: {output}")
        for split in ("train", "validation"):
            path = output / f"{split}.json"
            if not path.is_file() or sha256(path) != previous["output_sha256"][split]:
                raise ValueError(f"Selected annotation input failed checksum: {path}")
        print(f"Reusing verified selected annotation inputs: {output}", flush=True)
        return previous

    source_references = {split: read_references(path) for split, path in references.items()}
    groups_by_split: dict[str, list[tuple[str, str]]] = {}
    for split, path in inputs.items():
        groups = []
        for key, molecule in iter_groups(path):
            usable = [row for row in molecule.get("spectra", []) if valid_spectrum(row)]
            if usable and key in source_references[split]:
                groups.append((key, stratum(molecule, usable)))
        groups_by_split[split] = groups

    cleaned_groups, excluded_overlap = remove_cross_split_connectivity(groups_by_split)
    selected_keys = {
        split: select_molecules(groups, fraction, seed)
        for split, groups in cleaned_groups.items()
    }
    actual_molecules = {split: len(keys) for split, keys in selected_keys.items()}
    expected_by_fraction = {
        0.333333: {"train": 7265, "validation": 876, "test": 885},
        1.0: {"train": 21796, "validation": 2629, "test": 2655},
    }
    expected_molecules = expected_by_fraction.get(fraction)
    if expected_molecules is not None and actual_molecules != expected_molecules:
        raise ValueError(
            f"Selected molecule counts differ from archived protocol: {actual_molecules}"
        )

    output.mkdir(parents=True)
    counts: dict[str, dict] = {}
    selected_spectrum_ids: dict[str, dict[str, list[str]]] = {}
    for split, source in inputs.items():
        limit = train_spectra if split == "train" else 1
        output_path = output / f"{split}.json"
        temporary = output / f".{split}.json.tmp"
        spectrum_ids: dict[str, list[str]] = {}
        molecule_count = spectrum_count = 0

        def chosen_rows():
            nonlocal molecule_count, spectrum_count
            for key, molecule in iter_groups(source):
                if key not in selected_keys[split]:
                    continue
                usable = [row for row in molecule.get("spectra", []) if valid_spectrum(row)]
                chosen = select_spectra(key, usable, limit, seed)
                ids = [spectrum_key(row) for row in chosen]
                if len(set(ids)) != len(ids):
                    raise ValueError(f"Duplicate selected spectrum: {split}/{key}")
                spectrum_ids[key] = ids
                spectrum_count += len(ids)
                molecule_count += 1
                yield key, {**molecule, "spectra": chosen}

        written = write_grouped(temporary, chosen_rows())
        if written != len(selected_keys[split]) or molecule_count != written:
            raise ValueError(f"Selected molecule count mismatch in {split}: {written}")
        os.replace(temporary, output_path)
        counts[split] = {
            "source_eligible_molecules": len(groups_by_split[split]),
            "excluded_cross_split_connectivity": len(excluded_overlap[split]),
            "eligible_molecules": len(cleaned_groups[split]),
            "selected_molecules": molecule_count,
            "selected_spectra": spectrum_count,
        }
        selected_spectrum_ids[split] = spectrum_ids

    expected_eval_spectra = {0.333333: (876, 885), 1.0: (2629, 2655)}.get(fraction)
    if expected_eval_spectra and (
        counts["validation"]["selected_spectra"], counts["test"]["selected_spectra"]
    ) != expected_eval_spectra:
        raise ValueError(f"Validation/test spectrum counts differ from archive: {counts}")

    manifest = {
        "protocol": "fixed_molecule_stratified_subset_v3_annotation_inputs",
        "signature": signature,
        "counts": counts,
        "selected_inchikeys": {split: sorted(keys) for split, keys in selected_keys.items()},
        "selected_spectrum_ids": selected_spectrum_ids,
        "excluded_cross_split_inchikeys": excluded_overlap,
        "annotation_policy": "train and validation only; test references are used only for deterministic split selection",
        "output_sha256": {
            split: sha256(output / f"{split}.json")
            for split in ("train", "validation")
        },
    }
    temporary_manifest = manifest_path.with_suffix(".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary_manifest, manifest_path)
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.333333)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-spectra-per-molecule", type=int, default=4)
    args = parser.parse_args()
    build(args.output_dir, args.fraction, args.seed, args.train_spectra_per_molecule)


if __name__ == "__main__":
    main()
