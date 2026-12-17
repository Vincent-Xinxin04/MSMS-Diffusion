#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
RUN_DIR="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/fixed100_base36_vs_stage3_20261217"
INPUTS="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
REFERENCES="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"
BASE_CONFIG="$ROOT/checkpoints/decoders/base36/run_config.yaml"
BASE_CHECKPOINT="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
FRAGMENT_CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
FRAGMENT_CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
GPU_ID="${STAGEA_GPU_ID:-0}"
SEED=43
MIN_FREE_MIB="${STAGEA_MIN_FREE_MIB:-30000}"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$INPUTS" "$REFERENCES" "$BASE_CONFIG" "$BASE_CHECKPOINT" \
            "$FRAGMENT_CONFIG" "$FRAGMENT_CHECKPOINT"; do
  [[ -s "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
[[ ! -e "$RUN_DIR" ]] || { echo "Refusing to overwrite $RUN_DIR" >&2; exit 3; }
mkdir -p "$RUN_DIR"

free_mib() {
  nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits \
    | tr -d '[:space:]'
}

check_gpu_headroom() {
  local free
  free="$(free_mib)"
  if [[ "$free" -lt "$MIN_FREE_MIB" ]]; then
    echo "GPU $GPU_ID has only ${free} MiB free, below ${MIN_FREE_MIB} MiB safety floor" >&2
    return 1
  fi
  echo "GPU $GPU_ID free memory ${free} MiB"
}

cat > "$RUN_DIR/manifest.txt" <<EOF
code_commit=$(git rev-parse HEAD)
code_status=$(git status --porcelain | wc -l)
base_config=$BASE_CONFIG
base_config_sha256=$(sha256sum "$BASE_CONFIG" | awk '{print $1}')
base_checkpoint=$BASE_CHECKPOINT
base_checkpoint_sha256=$(sha256sum "$BASE_CHECKPOINT" | awk '{print $1}')
fragment_config=$FRAGMENT_CONFIG
fragment_config_sha256=$(sha256sum "$FRAGMENT_CONFIG" | awk '{print $1}')
fragment_checkpoint=$FRAGMENT_CHECKPOINT
fragment_checkpoint_sha256=$(sha256sum "$FRAGMENT_CHECKPOINT" | awk '{print $1}')
inputs=$INPUTS
inputs_sha256=$(sha256sum "$INPUTS" | awk '{print $1}')
references=$REFERENCES
references_sha256=$(sha256sum "$REFERENCES" | awk '{print $1}')
seed=$SEED
spectra=876
samples_per_input=100
final_step_attempts=32
connected_filter=true
bond_presence_logit_bias=0
common_random_numbers=true
skip_mces=true
gpu_id=$GPU_ID
minimum_free_memory_mib=$MIN_FREE_MIB
arms_run_sequentially=true
EOF

run_arm() {
  local arm="$1" config="$2" checkpoint="$3" output="$RUN_DIR/$1/samples.json"
  check_gpu_headroom
  mkdir -p "$RUN_DIR/$arm"
  printf 'started=%s\n' "$(date -Is)" > "$RUN_DIR/$arm/state.txt"
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m src.sample \
    --config "$config" \
    --checkpoint "$checkpoint" \
    --samples "$INPUTS" \
    --reference-file "$REFERENCES" \
    --output "$output" \
    --device cuda \
    --samples-per-input 100 \
    --final-step-attempts 32 \
    --require-connected \
    --bond-presence-logit-bias 0.0 \
    --common-random-numbers \
    --inference-mode \
    --skip-mces \
    --metric-workers 2 \
    --seed "$SEED" \
    --no-progress
  printf 'completed=%s\n' "$(date -Is)" >> "$RUN_DIR/$arm/state.txt"
}

check_gpu_headroom
run_arm base36 "$BASE_CONFIG" "$BASE_CHECKPOINT"
run_arm stage3 "$FRAGMENT_CONFIG" "$FRAGMENT_CHECKPOINT"
printf 'completed=%s\n' "$(date -Is)" > "$RUN_DIR/finished.txt"
