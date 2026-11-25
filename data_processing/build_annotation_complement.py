#!/usr/bin/env python3
"""Write full-selection train/validation inputs excluding a fixed smaller subset."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from src.experiment_subset_nist20 import file_state, iter_groups, write_grouped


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
        excluded_keys = {key for key, _ in iter_groups(files["exclude"])}
        output_path = output_dir / f"{split}.json"
        temporary_path = output_path.with_name(f".{output_path.name}.tmp")
        molecule_count = spectrum_count = 0

        def remaining_groups():
            nonlocal molecule_count, spectrum_count
            for key, molecule in iter_groups(files["full"]):
                if key in excluded_keys:
                    continue
                spectra = molecule.get("spectra") or []
                molecule_count += 1
                spectrum_count += len(spectra)
                yield key, molecule

        written = write_grouped(temporary_path, remaining_groups())
        if written != molecule_count:
            raise ValueError(f"Complement molecule count mismatch for {split}: {written}/{molecule_count}")
        os.replace(temporary_path, output_path)
        counts[split] = {
            "excluded_molecules": len(excluded_keys),
            "complement_molecules": molecule_count,
            "complement_spectra": spectrum_count,
        }

    manifest = {
        "protocol": "full_annotation_input_minus_fixed_third_subset_v1",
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
