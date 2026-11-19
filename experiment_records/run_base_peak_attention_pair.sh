#!/usr/bin/env bash
set -euo pipefail

REPO=/hpc2hdd/home/qxiao183/LDX/MSMS-Diffusion
SOURCE_CHECKPOINT="$REPO/checkpoints/experiment_nist20_third_cascade_base24_supervised12_gpu12/seed42/global_only/latest.pt"
TRAIN_REFERENCES="$REPO/checkpoints/experiment_nist20_third/data/train_references.json.gz"
RUN_ROOT="$REPO/checkpoints/base_peak_attention_seed42_24to36"
CODE_COMMIT=be64abd
EXPECTED_CHECKPOINT_SHA256=63ee0d3a6742d4469836221d0aa1a205202db889c109be25df8610e65de584a8

cd "$REPO"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion

if [[ "$(git rev-parse --short=7 HEAD)" != "$CODE_COMMIT" ]]; then
  echo "Expected code commit $CODE_COMMIT; found $(git rev-parse --short=7 HEAD)" >&2
  exit 1
fi
if [[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" != "$EXPECTED_CHECKPOINT_SHA256" ]]; then
  echo "Base24 source checkpoint hash differs from the registered checkpoint" >&2
  exit 1
fi
if [[ ! -f "$TRAIN_REFERENCES" ]]; then
  echo "Training reference file not found: $TRAIN_REFERENCES" >&2
  exit 1
fi
for gpu in 3 4 5 6; do
  read -r memory utilization < <(nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
  if (( memory > 1024 || utilization > 5 )); then
    echo "GPU $gpu is not idle (memory=${memory}MiB, utilization=${utilization}%)." >&2
    exit 1
  fi
done
if [[ -e "$RUN_ROOT" ]]; then
  echo "Output directory already exists: $RUN_ROOT; refusing to overwrite or duplicate it." >&2
  exit 1
fi

CFG="$REPO/checkpoints/experiment_nist20_third_cascade_base24_supervised12_gpu12/seed42/global_only/run_config.yaml"
mkdir -p "$RUN_ROOT/control" "$RUN_ROOT/peak_attention"

run_arm() {
  local name="$1" gpus="$2" enabled="$3"
  local run_dir="$RUN_ROOT/$name"
  echo "Starting $name on GPUs $gpus; output=$run_dir"
  CUDA_VISIBLE_DEVICES="$gpus" python -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node=2 -m src.train \
    --config "$CFG" \
    --train-references "$TRAIN_REFERENCES" \
    --ablation global_only \
    --seed 42 \
    --epochs 36 \
    --checkpoint-every-steps 100 \
    --initialize-from-checkpoint "$SOURCE_CHECKPOINT" \
    --run-dir "$run_dir" \
    --set "model.spectrum_peak_cross_attention=$enabled" \
    2>&1 | tee "$run_dir/launcher.log"
}

run_arm control 3,4 false &
control_pid=$!
run_arm peak_attention 5,6 true &
attention_pid=$!

training_status=0
wait "$control_pid" || training_status=$?
wait "$attention_pid" || training_status=$?
if (( training_status != 0 )); then
  echo "At least one training arm failed; inspect each arm's launcher.log." >&2
  exit "$training_status"
fi

echo "Both training arms completed."
