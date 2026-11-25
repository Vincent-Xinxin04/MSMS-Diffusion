#!/usr/bin/env bash
set -euo pipefail

repo=/hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
source_root='/hpc2hdd/home/qxiao183/SHY/MSMS2SMILES/Experiments/MS2Mol-baselines/data'
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin/python
raw_dir='data/Raw data/NIST20 Data'
processed_dir='data/Processed data'
split_dir="$processed_dir/NIST20_json_split_seed42"
split_stage="$processed_dir/.NIST20_json_split_seed42_rebuild_v2"
annotation_dir="$processed_dir/NIST20_json_split_seed42_annotation_chem"
annotation_input_dir="$processed_dir/.NIST20_third_subset_annotation_inputs_seed42"
subset_dir="$processed_dir/NIST20_third_subset"
log_dir=logs/rebuild_nist20_third_subset_20261125

cd "$repo"
mkdir -p "$log_dir"
exec > >(tee -a "$log_dir/rebuild.log") 2>&1

source_msp="$source_root/Raw data/NIST20 Data/hr_msms_nist.MSP"
source_sdf="$source_root/Raw data/NIST20 Data/hr_msms_nist.SDF"
source_split="$source_root/Processed data/NIST20_json_split_seed42"
for path in "$source_msp" "$source_sdf" \
  "$source_split/train.json" "$source_split/validation.json" \
  "$source_split/test.json" "$source_split/invalid.json"; do
  test -s "$path"
done

mkdir -p "$raw_dir" "$processed_dir"
: > "$log_dir/source-and-copied-raw.sha256"
for name in hr_msms_nist.MSP hr_msms_nist.SDF; do
  source_file="$source_root/Raw data/NIST20 Data/$name"
  destination="$raw_dir/$name"
  temporary="$destination.partial"
  source_hash=$(sha256sum "$source_file" | awk '{print $1}')
  if [[ -e "$destination" ]]; then
    copied_hash=$(sha256sum "$destination" | awk '{print $1}')
    [[ "$source_hash" == "$copied_hash" ]]
  elif [[ -e "$temporary" ]]; then
    copied_hash=$(sha256sum "$temporary" | awk '{print $1}')
    [[ "$source_hash" == "$copied_hash" ]]
    mv -- "$temporary" "$destination"
  else
    cp -p "$source_file" "$temporary"
    copied_hash=$(sha256sum "$temporary" | awk '{print $1}')
    [[ "$source_hash" == "$copied_hash" ]]
    mv -- "$temporary" "$destination"
  fi
  printf '%s  %s\n' "$copied_hash" "$destination" >> "$log_dir/source-and-copied-raw.sha256"
done

split_to_check="$split_stage"
if [[ -e "$split_dir" ]]; then
  split_to_check="$split_dir"
else
  "$python_bin" data_processing/split_nist20.py \
    --msp "$raw_dir/hr_msms_nist.MSP" --output-dir "$split_stage"
fi

for name in train.json validation.json test.json invalid.json; do
  source_hash=$(sha256sum "$source_split/$name" | awk '{print $1}')
  rebuilt_hash=$(sha256sum "$split_to_check/$name" | awk '{print $1}')
  printf '%s source=%s rebuilt=%s\n' "$name" "$source_hash" "$rebuilt_hash" \
    | tee -a "$log_dir/split-hash-comparison.txt"
  if [[ "$source_hash" != "$rebuilt_hash" ]]; then
    echo "Split mismatch; preserving staging outputs and stopping before labels/subset." >&2
    exit 4
  fi
done
if [[ ! -e "$split_dir" ]]; then
  mv -- "$split_stage" "$split_dir"
fi

if [[ ! -s "$split_dir/references/manifest.json.gz" ]]; then
  PYTHONPATH="$repo" "$python_bin" data_processing/build_split_references.py \
    --split-dir "$split_dir" --sdf "$raw_dir/hr_msms_nist.SDF" \
    --output-dir "$split_dir/references"
fi
for split in train validation test; do
  test -s "$split_dir/references/${split}_references.json.gz"
done

"$python_bin" - "$split_dir/references/manifest.json.gz" <<'PY'
import gzip
import json
import sys

with gzip.open(sys.argv[1], "rt", encoding="utf-8") as stream:
    manifest = json.load(stream)
expected = {
    "train": (22089, 21796, 293),
    "validation": (2761, 2727, 34),
    "test": (2762, 2735, 27),
}
actual = {
    split: (
        item.get("source_molecule_count"),
        item.get("recovered_structure_count"),
        item.get("missing_structure_count"),
    )
    for split, item in manifest["splits"].items()
}
if actual != expected:
    raise SystemExit(f"Reference recovery differs from the archived source counts: {actual}")
print(f"Reference recovery matches the historical NIST20 counts: {actual}")
PY

PYTHONPATH="$repo" "$python_bin" -m data_processing.select_subset_annotation_inputs \
  --output-dir "$annotation_input_dir" --fraction 0.333333 \
  --seed 42 --train-spectra-per-molecule 4
find "$annotation_input_dir" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "$log_dir/selected-annotation-inputs.sha256"

annotation_status=0
if PYTHONPATH="$repo" "$python_bin" data_processing/annotate_icicle_msms.py \
  --input-format splits \
  --train-json "$annotation_input_dir/train.json" \
  --validation-json "$annotation_input_dir/validation.json" \
  --sdf "$raw_dir/hr_msms_nist.SDF" \
  --output "$annotation_dir" \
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
  echo "Annotation completed with per-record failures; continue only if subset count checks pass."
fi

"$python_bin" -m src.experiment_nist20 \
  --phase prepare --data-dir "$subset_dir" --fraction 0.333333 \
  --subset-seed 42 --train-spectra-per-molecule 4

"$python_bin" - "$subset_dir/manifest.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    manifest = json.load(stream)
counts = manifest["counts"]
expected = {"train": 7265, "validation": 876, "test": 885}
actual = {split: counts[split]["selected_molecules"] for split in expected}
if actual != expected:
    raise SystemExit(f"Unexpected selected molecule counts: expected={expected}, actual={actual}")
for split in ("train", "validation"):
    if counts[split]["annotation_spectra"] != counts[split]["selected_spectra"]:
        raise SystemExit(f"Annotation/spectrum count mismatch in {split}: {counts[split]}")
if counts["validation"]["selected_spectra"] != 876 or counts["test"]["selected_spectra"] != 885:
    raise SystemExit("Validation/test spectrum counts do not match the archived protocol.")
print(json.dumps(counts, ensure_ascii=False, indent=2))
PY

find "$subset_dir" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "$log_dir/third-subset-files.sha256"
echo "Rebuilt split, references, train/validation annotations, and fixed one-third subset."
