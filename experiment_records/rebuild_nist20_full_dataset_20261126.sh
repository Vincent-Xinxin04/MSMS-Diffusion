#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${MSMS_PYTHON_BIN:-/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python}
processed_dir='data/Processed data'
split_dir="$processed_dir/NIST20_json_split_seed42"
third_input_dir="$processed_dir/.NIST20_third_subset_annotation_inputs_seed42"
third_annotation_dir="$processed_dir/.NIST20_third_subset_annotation_merge_seed42"
full_input_dir="$processed_dir/.NIST20_full_annotation_inputs_seed42_rebuild_20261126"
complement_input_dir="$processed_dir/.NIST20_full_annotation_complement_seed42_rebuild_20261126"
complement_annotation_dir="$processed_dir/.NIST20_full_annotation_complement_chem_seed42_rebuild_20261126"
full_dataset_dir="$processed_dir/NIST20_full_dataset"
log_dir='logs/data_rebuild_20261126'

cd "$repo"
mkdir -p "$log_dir"
exec > >(tee -a "$log_dir/full_dataset_rebuild.log") 2>&1

test -s "$split_dir/references/manifest.json.gz"
test -s "$third_input_dir/selection_manifest.json"
test -s "$third_annotation_dir/train_annotation.json.gz"
test -s "$third_annotation_dir/validation_annotation.json.gz"

PYTHONPATH="$repo" "$python_bin" -m data_processing.select_subset_annotation_inputs \
  --output-dir "$full_input_dir" --fraction 1.0 --seed 42 \
  --train-spectra-per-molecule 4
PYTHONPATH="$repo" "$python_bin" -m data_processing.build_annotation_complement \
  --full-input-dir "$full_input_dir" --exclude-input-dir "$third_input_dir" \
  --output-dir "$complement_input_dir"

"$python_bin" - "$complement_input_dir/complement_manifest.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    counts = json.load(stream)["counts"]
expected = {
    "train": {"full_spectra": 86516, "reused_spectra": 28842, "complement_spectra": 57674},
    "validation": {"full_spectra": 2629, "reused_spectra": 876, "complement_spectra": 1753},
}
for split, fields in expected.items():
    for key, value in fields.items():
        if counts[split].get(key) != value:
            raise SystemExit(f"{split}.{key}: expected {value}, got {counts[split].get(key)}")
print(json.dumps(counts, ensure_ascii=False, indent=2))
PY

annotation_status=0
if PYTHONPATH="$repo" "$python_bin" data_processing/annotate_icicle_msms.py \
  --input-format splits \
  --train-json "$complement_input_dir/train.json" \
  --validation-json "$complement_input_dir/validation.json" \
  --sdf 'data/Raw data/NIST20 Data/hr_msms_nist.SDF' \
  --output "$complement_annotation_dir" \
  --stage all --workers 4 --timeout 300 \
  --max-tree-depth 3 --max-broken-bonds 6 --max-peaks 0 \
  --mass-tolerance-ppm 10 --rounding-aware \
  --max-rounding-tolerance-da 0.05 --max-occurrences 200 \
  --hydrogen-transfer-hypotheses --mclafferty-rearrangement; then
  annotation_status=0
else
  annotation_status=$?
  if [[ "$annotation_status" -ne 2 ]]; then
    exit "$annotation_status"
  fi
  echo "Annotation returned per-record failures; continue only after split coverage checks."
fi

"$python_bin" - "$complement_annotation_dir" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = {"train": 57674, "validation": 1753}
for split, target in expected.items():
    path = root / f"{split}_annotation.json.gz.manifest.json"
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    statuses = manifest["counts"]["spectra"]
    actual = sum(statuses.values())
    if actual != target:
        raise SystemExit(f"{split} annotation coverage: expected {target}, got {actual} ({statuses})")
    print(f"{split} annotation status counts: {statuses}; rows={actual}")
PY

"$python_bin" -m src.experiment_nist20 \
  --phase prepare --data-dir "$full_dataset_dir" --fraction 1.0 \
  --subset-seed 42 --train-spectra-per-molecule 4 \
  --annotation-dir "$third_annotation_dir" \
  --supplemental-annotation-dir "$complement_annotation_dir"

"$python_bin" - "$full_dataset_dir/manifest.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    counts = json.load(stream)["counts"]
expected = {
    "train": {"selected_molecules": 21796, "selected_spectra": 86516, "annotation_spectra": 86516},
    "validation": {"selected_molecules": 2629, "selected_spectra": 2629, "annotation_spectra": 2629},
    "test": {"selected_molecules": 2655, "selected_spectra": 2655},
}
for split, fields in expected.items():
    for key, value in fields.items():
        if counts[split].get(key) != value:
            raise SystemExit(f"{split}.{key}: expected {value}, got {counts[split].get(key)}")
    if split != "test":
        statuses = counts[split].get("annotation_status_counts", {})
        if sum(statuses.values()) != counts[split]["annotation_spectra"]:
            raise SystemExit(f"{split} annotation status counts do not cover all rows: {statuses}")
print(json.dumps(counts, ensure_ascii=False, indent=2))
PY

find "$full_dataset_dir" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "$log_dir/full-dataset-files.sha256"
echo "Full NIST20 fixed dataset was prepared and count-checked."
