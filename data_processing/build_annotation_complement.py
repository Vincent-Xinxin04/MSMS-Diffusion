#!/usr/bin/env python3
"""Write full-selection train/validation inputs excluding a fixed smaller subset."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from data_processing.subset_nist20 import (
    file_state,
    iter_groups,
    spectrum_key,
    write_grouped,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(full_dir: Path, exclude_dir: Path, output_dir: Path) -> dict:
    full_dir = full_dir.expanduser().resolve()
    exclude_dir = exclude_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    input_files = {
        split: {"full": full_dir / f"{split}.json", "exclude": exclude_dir / f"{split}.json"}
        for split in ("train", "validation")
    }
    for files in input_files.values():
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(path)
    signature = {
        split: {name: file_state(path) for name, path in files.items()}
        for split, files in input_files.items()
    }
    manifest_path = output_dir / "complement_manifest.json"
    if output_dir.exists():
        if not manifest_path.is_file():
            raise FileExistsError(f"Incomplete complement staging directory: {output_dir}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("protocol") != "full_annotation_spectrum_complement_v2":
            raise ValueError(f"Complement output uses an obsolete protocol: {output_dir}")
        if previous.get("signature") != signature:
            raise ValueError(f"Complement source signature differs: {output_dir}")
        for split in input_files:
            path = output_dir / f"{split}.json"
            if not path.is_file() or sha256(path) != previous["output_sha256"][split]:
                raise ValueError(f"Complement input failed checksum: {path}")
        print(f"Reusing verified annotation complement: {output_dir}", flush=True)
        return previous

    output_dir.mkdir(parents=True)
    counts: dict[str, dict[str, int]] = {}
    for split, files in input_files.items():
        excluded_ids: dict[str, set[str]] = {}
        for key, molecule in iter_groups(files["exclude"]):
            if key in excluded_ids:
                raise ValueError(f"Duplicate molecule key in reused input: {split}/{key}")
            ids = [spectrum_key(row) for row in (molecule.get("spectra") or [])]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate spectrum ID in reused input: {split}/{key}")
            excluded_ids[key] = set(ids)

        output_path = output_dir / f"{split}.json"
        temporary_path = output_path.with_name(f".{output_path.name}.tmp")
        full_molecules = full_spectra = reused_molecules = reused_spectra = 0
        complement_molecules = complement_spectra = 0
        full_keys: set[str] = set()

        def remaining_groups():
            nonlocal full_molecules, full_spectra, reused_molecules, reused_spectra
            nonlocal complement_molecules, complement_spectra
            for key, molecule in iter_groups(files["full"]):
                if key in full_keys:
                    raise ValueError(f"Duplicate molecule key in full input: {split}/{key}")
                full_keys.add(key)
                full_molecules += 1
                spectra = molecule.get("spectra") or []
                full_ids = [spectrum_key(row) for row in spectra]
                if len(full_ids) != len(set(full_ids)):
                    raise ValueError(f"Duplicate spectrum ID in full input: {split}/{key}")
                full_spectra += len(full_ids)

                reused = excluded_ids.pop(key, set())
                missing = reused.difference(full_ids)
                if missing:
                    example = sorted(missing)[0]
                    raise ValueError(
                        f"Reused spectrum is absent from full input: {split}/{key}/{example}"
                    )
                reused_spectra += len(reused)
                reused_molecules += int(bool(reused))
                remaining = [row for row, spectrum_id in zip(spectra, full_ids)
                             if spectrum_id not in reused]
                if remaining:
                    complement_molecules += 1
                    complement_spectra += len(remaining)
                    yield key, {**molecule, "spectra": remaining}

        written = write_grouped(temporary_path, remaining_groups())
        if excluded_ids:
            examples = ", ".join(sorted(excluded_ids)[:3])
            raise ValueError(
                f"Reused molecule keys are absent from full {split} input: {examples}"
            )
        if written != complement_molecules:
            raise ValueError(
                f"Complement molecule count mismatch for {split}: "
                f"{written}/{complement_molecules}"
            )
        if reused_spectra + complement_spectra != full_spectra:
            raise ValueError(
                f"Spectrum partition mismatch for {split}: reused={reused_spectra}, "
                f"complement={complement_spectra}, full={full_spectra}"
            )

        os.replace(temporary_path, output_path)
        counts[split] = {
            "full_molecules": full_molecules,
            "full_spectra": full_spectra,
            "reused_molecules": reused_molecules,
            "reused_spectra": reused_spectra,
            "complement_molecules": complement_molecules,
            "complement_spectra": complement_spectra,
        }

    manifest = {
        "protocol": "full_annotation_spectrum_complement_v2",
        "signature": signature,
        "counts": counts,
        "output_sha256": {split: sha256(output_dir / f"{split}.json") for split in input_files},
    }
    temporary_manifest = manifest_path.with_suffix(".tmp")
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-input-dir", type=Path, required=True)
    parser.add_argument("--exclude-input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.full_input_dir, args.exclude_input_dir, args.output_dir)


if __name__ == "__main__":
    main()
