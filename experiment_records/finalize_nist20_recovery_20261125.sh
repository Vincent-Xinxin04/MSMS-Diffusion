#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
python_bin=${MSMS_PYTHON_BIN:?Set MSMS_PYTHON_BIN to the restored environment's python}
log_dir=logs/recovery_20261125
processed_dir='data/Processed data'
third_annotation="$processed_dir/NIST20_json_split_seed42_annotation_chem"
complement_annotation="$processed_dir/NIST20_json_split_seed42_annotation_chem_complement"
third_dataset="$processed_dir/NIST20_third_subset"
full_dataset="$processed_dir/NIST20_full_dataset"

mkdir -p "$log_dir"
exec > >(tee -a "$log_dir/finalize.log") 2>&1

while true; do
  active=0
  for name in annotation complement-annotation; do
    pid=$(cat "$log_dir/$name.pid")
    state=$(ps -p "$pid" -o stat= 2>/dev/null || true)
    if [[ -n "$state" && "$state" != Z* ]]; then
      active=1
    fi
  done
  if [[ "$active" == 0 ]]; then
    break
  fi
  sleep 60
done

for root in "$third_annotation" "$complement_annotation"; do
  test -s "$root/train_annotation.json.gz"
  test -s "$root/validation_annotation.json.gz"
done

"$python_bin" -m src.experiment_nist20 \
  --phase prepare --data-dir "$third_dataset" --fraction 0.333333 \
  --subset-seed 42 --train-spectra-per-molecule 4

"$python_bin" -m src.experiment_nist20 \
  --phase prepare --data-dir "$full_dataset" --fraction 1.0 \
  --subset-seed 42 --train-spectra-per-molecule 4 \
  --annotation-dir "$third_annotation" \
  --supplemental-annotation-dir "$complement_annotation"

"$python_bin" - "$third_dataset/manifest.json" "$full_dataset/manifest.json" <<'PY'
import json
import sys

expected = (
    {
        "train": (7265, 28842, 28842),
        "validation": (876, 876, 876),
        "test": (885, 885, None),
    },
    {
        "train": (21796, 86516, 86516),
        "validation": (2629, 2629, 2629),
        "test": (2655, 2655, None),
    },
)
for path, required in zip(sys.argv[1:], expected):
    with open(path, encoding="utf-8") as stream:
        counts = json.load(stream)["counts"]
    for split, (molecules, spectra, annotations) in required.items():
        actual = counts[split]
        if actual["selected_molecules"] != molecules or actual["selected_spectra"] != spectra:
            raise SystemExit(f"{path}: {split} selection count mismatch: {actual}")
        if annotations is not None and actual["annotation_spectra"] != annotations:
            raise SystemExit(f"{path}: {split} annotation count mismatch: {actual}")
    print(path, json.dumps(counts, ensure_ascii=False))
PY

find "$third_dataset" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "$log_dir/third-subset-files.sha256"
find "$full_dataset" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "$log_dir/full-dataset-files.sha256"
echo 'NIST20 third subset and full dataset packaged and count-checked.'
