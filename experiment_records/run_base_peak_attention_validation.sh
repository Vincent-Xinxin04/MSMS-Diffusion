#!/usr/bin/env bash
set -euo pipefail

REPO=/hpc2hdd/home/qxiao183/LDX/MSMS-Diffusion
DATA="$REPO/checkpoints/experiment_nist20_third/data"
RUN_ROOT="$REPO/checkpoints/base_peak_attention_seed42_24to36"

cd "$REPO"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion

for gpu in 3 4 5 6; do
  read -r memory utilization < <(nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
  if (( memory > 1024 || utilization > 5 )); then
    echo "GPU $gpu is not idle (memory=${memory}MiB, utilization=${utilization}%)." >&2
    exit 1
  fi
done

run_pair() {
  local checkpoint_name="$1" label="$2"
  local control_dir="$RUN_ROOT/control/validation_$label"
  local attention_dir="$RUN_ROOT/peak_attention/validation_$label"
  mkdir -p "$control_dir" "$attention_dir"

  python -m src.run_top10_nist20 \
    --stage "$RUN_ROOT/control" \
    --checkpoint "$RUN_ROOT/control/$checkpoint_name" \
    --data-dir "$DATA" \
    --output-dir "$control_dir" \
    --gpus 3 4 --split validation --seed 42 --final-step-attempts 1 \
    > "$control_dir/run.log" 2>&1 &
  local control_pid=$!

  python -m src.run_top10_nist20 \
    --stage "$RUN_ROOT/peak_attention" \
    --checkpoint "$RUN_ROOT/peak_attention/$checkpoint_name" \
    --data-dir "$DATA" \
    --output-dir "$attention_dir" \
    --gpus 5 6 --split validation --seed 42 --final-step-attempts 1 \
    > "$attention_dir/run.log" 2>&1 &
  local attention_pid=$!

  local pair_status=0
  wait "$control_pid" || pair_status=$?
  wait "$attention_pid" || pair_status=$?
  if (( pair_status != 0 )); then
    echo "Validation pair $label failed; inspect both run.log files." >&2
    return "$pair_status"
  fi
}

run_pair best.pt best
run_pair checkpoint_epoch36.pt epoch36
echo "Best-checkpoint and epoch-36 validation comparisons completed."
