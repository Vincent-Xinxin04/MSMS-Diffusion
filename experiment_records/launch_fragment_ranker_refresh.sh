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
cpu_count="$(nproc)"
if [[ -r /sys/fs/cgroup/cpu.max ]]; then
  read -r cpu_quota cpu_period < /sys/fs/cgroup/cpu.max
  if [[ "$cpu_quota" != "max" && "$cpu_quota" =~ ^[0-9]+$ && "$cpu_period" =~ ^[0-9]+$ && "$cpu_period" -gt 0 ]]; then
    quota_cores=$((cpu_quota / cpu_period))
    if [[ "$quota_cores" -gt 0 ]]; then
      cpu_count="$quota_cores"
    fi
    if [[ -r /sys/fs/cgroup/cpuset.cpus.effective ]]; then
      cpuset_cores="$(awk -F, '{for (i=1;i<=NF;i++) {split($i,r,"-"); n += (r[2] ? r[2]-r[1]+1 : 1)}} END {print n+0}' /sys/fs/cgroup/cpuset.cpus.effective)"
      if [[ "$cpuset_cores" -gt 0 && "$cpuset_cores" -lt "$cpu_count" ]]; then
        cpu_count="$cpuset_cores"
      fi
    fi
  fi
fi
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
mkdir -p "$run_root"

started_at="$(date -Is)"
git_commit="$(git rev-parse HEAD)"
checkpoint_sha256="$(sha256sum "$checkpoint" | awk '{print $1}')"
config_sha256="$(sha256sum "$stage/run_config.yaml" | awk '{print $1}')"
validation_sha256="$(sha256sum "$validation_output" | awk '{print $1}')"
validation_progress_sha256="$(sha256sum "${validation_output}.progress.jsonl" | awk '{print $1}')"
train_inputs_sha256="$(sha256sum "$data_dir/raw_data/train_inputs.jsonl.gz" | awk '{print $1}')"
train_references_sha256="$(sha256sum "$data_dir/annotation_data/train_references.json.gz" | awk '{print $1}')"
gpu_json="$(IFS=,; echo "${gpus[*]}")"
status_path="$run_root/run_manifest.json"
attempt_id="$(date +%Y%m%dT%H%M%S)_$$"
attempt_path="$run_root/attempt_${attempt_id}.json"
write_manifest() {
  local status="$1" exit_code="$2" updated_at="$3"
  for target_path in "$status_path" "$attempt_path"; do
    local temporary="${target_path}.tmp"
    printf '{"attempt_id":"%s","status":"%s","exit_code":%s,"started_at":"%s","updated_at":"%s","git_commit":"%s","stage":"%s","checkpoint":"%s","checkpoint_sha256":"%s","config_sha256":"%s","validation_output":"%s","validation_output_sha256":"%s","validation_progress_sha256":"%s","train_inputs_sha256":"%s","train_references_sha256":"%s","gpu_ids":[%s],"cpu_quota_cores":%s,"cpu_metric_workers_per_gpu":%s,"protocol":{"train_distinct_molecules":1000,"train_seed":42,"candidate_budget":100,"final_step_attempts":32,"validation_spectra":876,"validation_seed":43,"ranker":"HistGradientBoosting with 5-fold GroupKFold by full reference InChIKey","alpha_selection":"train OOF only","validation_use":"single held-out evaluation","test_used_for_fitting_or_selection":false,"validation_mces":"computed by unified evaluator"}}\n' \
      "$attempt_id" "$status" "$exit_code" "$started_at" "$updated_at" "$git_commit" "$stage" "$checkpoint" \
      "$checkpoint_sha256" "$config_sha256" "$validation_output" "$validation_sha256" \
      "$validation_progress_sha256" "$train_inputs_sha256" "$train_references_sha256" \
      "$gpu_json" "$cpu_count" "$metric_workers" > "$temporary"
    mv "$temporary" "$target_path"
  done
}
on_exit() {
  local exit_code=$?
  trap - EXIT
  if [[ "$exit_code" -eq 0 ]]; then
    write_manifest complete 0 "$(date -Is)"
  else
    write_manifest failed "$exit_code" "$(date -Is)"
  fi
  exit "$exit_code"
}
trap on_exit EXIT

test -s "$stage/run_config.yaml"
test -s "$checkpoint"
test -s "$validation_output"
test -s "${validation_output}.progress.jsonl"
test -s "$data_dir/raw_data/train_inputs.jsonl.gz"
test -s "$data_dir/annotation_data/train_references.json.gz"
write_manifest running null "$started_at"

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
