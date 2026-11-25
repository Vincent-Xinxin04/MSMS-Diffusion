#!/usr/bin/env bash
set -euo pipefail

repo=/hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin/python
processed_dir='data/Processed data'
split_dir="$processed_dir/NIST20_json_split_seed42"
third_input_dir="$processed_dir/.NIST20_third_subset_annotation_inputs_seed42"
third_annotation_dir="$processed_dir/NIST20_json_split_seed42_annotation_chem"
third_subset_dir="$processed_dir/NIST20_third_subset"
full_input_dir="$processed_dir/.NIST20_full_annotation_inputs_seed42"
complement_input_dir="$processed_dir/.NIST20_full_annotation_complement_seed42"
complement_annotation_dir="$processed_dir/NIST20_json_split_seed42_annotation_chem_complement"
full_dataset_dir="$processed_dir/NIST20_full_dataset"
log_dir=logs/rebuild_nist20_full_dataset_20261125

cd "$repo"
mkdir -p "$log_dir"
exec > >(tee -a "$log_dir/rebuild.log") 2>&1

test -s "$split_dir/references/manifest.json.gz"
test -s "$third_subset_dir/manifest.json"
test -s "$third_annotation_dir/train_annotation.json.gz"
test -s "$third_annotation_dir/validation_annotation.json.gz"

PYTHONPATH="$repo" "$python_bin" -m data_processing.select_subset_annotation_inputs \
  --output-dir "$full_input_dir" --fraction 1.0 --seed 42 \
  --train-spectra-per-molecule 4
PYTHONPATH="$repo" "$python_bin" -m data_processing.build_annotation_complement \
  --full-input-dir "$full_input_dir" --exclude-input-dir "$third_input_dir" \
  --output-dir "$complement_input_dir"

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
  echo "Annotation completed with per-record failures; continue only if full dataset count checks pass."
fi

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
print(json.dumps(counts, ensure_ascii=False, indent=2))
PY

find "$full_dataset_dir" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "$log_dir/full-dataset-files.sha256"
for temporary_dir in "$full_input_dir" "$complement_input_dir" "$third_input_dir"; do
  case "$temporary_dir" in
    "$processed_dir"/.NIST20_*) ;;
    *) echo "Refusing to remove unexpected path: $temporary_dir" >&2; exit 5 ;;
  esac
  rm -rf -- "$temporary_dir"
done
echo "Rebuilt the full train/validation annotation dataset while reusing verified third-subset labels."
