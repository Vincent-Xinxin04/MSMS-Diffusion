#!/usr/bin/env bash
set -euo pipefail

if [[ "${CONDA_DEFAULT_ENV:-}" != "dexinliu_MSDiffusion" || -z "${CONDA_PREFIX:-}" ]]; then
  echo "Activate the dexinliu_MSDiffusion Conda environment first." >&2
  exit 2
fi
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

run_root="${1:?usage: launch_fragment_ranker_refresh.sh RUN_ROOT STAGE CHECKPOINT VALIDATION_OUTPUT GPU_ID...}"
stage="${2:?missing model stage directory}"
checkpoint="${3:?missing model checkpoint}"
validation_output="${4:?missing fixed validation candidate output}"
shift 4
gpus=("$@")
if [[ ${#gpus[@]} -lt 1 ]]; then
  echo "Pass at least one available physical GPU id." >&2
  exit 2
fi
cpu_count="$(getconf _NPROCESSORS_ONLN)"
metric_workers=$((cpu_count / ${#gpus[@]}))
if [[ "$metric_workers" -lt 1 ]]; then metric_workers=1; fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
python_bin="$CONDA_PREFIX/bin/python"
data_dir="data/Processed data/NIST20_third_subset"
source_flat="$run_root/train_source_flat"
train_data="$run_root/train_data_seed42"
train_output="$run_root/train_generation_seed42"
ranker_root="$run_root/ranker"

test -s "$stage/run_config.yaml"
test -s "$checkpoint"
test -s "$validation_output"
test -s "${validation_output}.progress.jsonl"
test -s "$data_dir/raw_data/train_inputs.jsonl.gz"
test -s "$data_dir/annotation_data/train_references.json.gz"

mkdir -p "$source_flat"
for pair in \
  "$data_dir/raw_data/train_inputs.jsonl.gz:$source_flat/train_inputs.jsonl.gz" \
  "$data_dir/annotation_data/train_references.json.gz:$source_flat/train_references.json.gz"; do
  source_path="${pair%%:*}"
  target_path="${pair#*:}"
  if [[ -e "$target_path" ]]; then
    [[ "$(readlink -f "$target_path")" == "$(readlink -f "$source_path")" ]]
  else
    ln -s "$(readlink -f "$source_path")" "$target_path"
  fi
done

if [[ ! -s "$train_data/manifest.json" ]]; then
  if [[ -e "$train_data" ]]; then
    echo "Incomplete train subset exists; use a fresh RUN_ROOT: $train_data" >&2
    exit 2
  fi
  "$python_bin" -m src.prepare_ranker_train_subset \
    --source-dir "$source_flat" --output-dir "$train_data" --molecules 1000 --seed 42
fi
test -s "$train_data/train_inputs.jsonl.gz"
test -s "$train_data/train_references.json.gz"

"$python_bin" -m src.run_top10_nist20 \
  --stage "$stage" --checkpoint "$checkpoint" \
  --data-dir "$train_data" --output-dir "$train_output" \
  --gpus "${gpus[@]}" --split train --seed 42 \
  --samples-per-input 100 --final-step-attempts 32 \
  --max-samples 1000 --metric-workers "$metric_workers" --skip-mces

mkdir -p "$ranker_root"
"$python_bin" -m src.export_candidate_rank_features \
  --progress "$train_output/train_top100.json.progress.jsonl" \
  --output "$ranker_root/train_examples.jsonl" \
  --expected-spectra 1000 --candidate-budget 100 --portable
"$python_bin" -m src.export_candidate_rank_features \
  --progress "${validation_output}.progress.jsonl" \
  --output "$ranker_root/validation_examples.jsonl" \
  --expected-spectra 876 --candidate-budget 100 --portable
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$python_bin" -m src.fit_candidate_ranker \
    --train "$ranker_root/train_examples.jsonl" \
    --validation "$ranker_root/validation_examples.jsonl" \
    --output-dir "$ranker_root/model"
"$python_bin" -m src.apply_candidate_ranker \
  --source-output "$validation_output" \
  --features "$ranker_root/validation_examples.jsonl" \
  --ranker-dir "$ranker_root/model" \
  --output "$run_root/validation_ranked.json"
"$python_bin" -m src.evaluate_ranked_output \
  --output "$run_root/validation_ranked.json" --workers "$cpu_count"
"$python_bin" -m src.paired_candidate_audit \
  --control "$validation_output" \
  --treatment "$run_root/validation_ranked.json" \
  --output "$run_root/validation_paired_audit.json"
