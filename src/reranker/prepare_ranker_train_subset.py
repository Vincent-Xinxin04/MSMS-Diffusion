"""Choose one spectrum per train molecule across the entire one-third split."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--molecules", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    inputs = args.source_dir / "train_inputs.jsonl.gz"
    references = args.source_dir / "train_references.json.gz"
    if not inputs.is_file() or not references.is_file():
        parser.error("missing one-third train inputs or reference table")
    by_key = defaultdict(list)
    with gzip.open(inputs, "rt", encoding="utf-8") as source:
        for index, line in enumerate(source):
            row = json.loads(line)
            by_key[str(row["inchikey"]).upper()].append((index, row))
    if args.molecules < 1 or args.molecules > len(by_key):
        parser.error("requested molecule count exceeds available train molecules")
    rng = random.Random(args.seed)
    keys = rng.sample(sorted(by_key), args.molecules)
    chosen = sorted((rng.choice(by_key[key]) for key in keys), key=lambda pair: pair[0])
    with gzip.open(references, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    structures = payload.get("structures", payload)
    if any(str(row["inchikey"]).upper() not in structures for _, row in chosen):
        raise ValueError("selected train spectrum lacks reference structure")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_inputs = args.output_dir / "train_inputs.jsonl.gz"
    output_refs = args.output_dir / "train_references.json.gz"
    manifest_path = args.output_dir / "manifest.json"
    if any(path.exists() for path in (output_inputs, output_refs, manifest_path)):
        raise FileExistsError("subset output exists; use a new directory")
    with gzip.open(output_inputs, "wt", encoding="utf-8") as stream:
        for _, row in chosen:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    selected_keys = {str(row["inchikey"]).upper() for _, row in chosen}
    with gzip.open(output_refs, "wt", encoding="utf-8") as stream:
        json.dump({"structures": {key: structures[key] for key in sorted(selected_keys)}},
                  stream, ensure_ascii=False)
    manifest = {
        "source_inputs": str(inputs), "source_inputs_sha256": sha256(inputs),
        "source_references": str(references), "source_references_sha256": sha256(references),
        "selection": "seeded sample of distinct full InChIKeys, one random spectrum per molecule; selected records restored to source order",
        "seed": args.seed, "selected_spectra": len(chosen),
        "unique_molecules": len(selected_keys),
        "source_indices": [index for index, _ in chosen],
        "output_inputs_sha256": sha256(output_inputs),
        "output_references_sha256": sha256(output_refs),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("seed", "selected_spectra", "unique_molecules", "output_inputs_sha256")}))


if __name__ == "__main__":
    main()
