#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
RUN_DIR="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/fixed100_base36_vs_stage3_64_20261217"
INPUTS="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
REFERENCES="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"
BASE_CONFIG="$ROOT/checkpoints/decoders/base36/run_config.yaml"
BASE_CHECKPOINT="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
STAGE3_REFERENCE="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/evidence_ablation_100cand_20261215/normal/samples.json"
STAGE3_PROGRESS="$STAGE3_REFERENCE.progress.jsonl"
STAGE3_STATE="$STAGE3_REFERENCE.state.json"
STAGE3_CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
GPU_ID="${STAGEA_GPU_ID:-0}"
SEED=43
MIN_FREE_MIB="${STAGEA_MIN_FREE_MIB:-30000}"
EXPECTED_STAGE3_SHA256=ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$INPUTS" "$REFERENCES" "$BASE_CONFIG" "$BASE_CHECKPOINT" \
            "$STAGE3_REFERENCE" "$STAGE3_PROGRESS" "$STAGE3_STATE" "$STAGE3_CHECKPOINT"; do
  [[ -s "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
[[ ! -e "$RUN_DIR" ]] || { echo "Refusing to overwrite $RUN_DIR" >&2; exit 3; }
[[ "$(sha256sum "$STAGE3_CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_STAGE3_SHA256" ]] || {
  echo "Stage-3 checkpoint hash mismatch" >&2; exit 4;
}
[[ "$(wc -l < "$STAGE3_PROGRESS")" -eq 64 ]] || {
  echo "Expected exactly 64 Stage-3 progress rows" >&2; exit 5;
}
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
stage3_reused_output=$STAGE3_REFERENCE
stage3_reused_output_sha256=$(sha256sum "$STAGE3_REFERENCE" | awk '{print $1}')
stage3_reused_progress=$STAGE3_PROGRESS
stage3_reused_progress_sha256=$(sha256sum "$STAGE3_PROGRESS" | awk '{print $1}')
stage3_reused_state=$STAGE3_STATE
stage3_checkpoint=$STAGE3_CHECKPOINT
stage3_checkpoint_sha256=$(sha256sum "$STAGE3_CHECKPOINT" | awk '{print $1}')
inputs=$INPUTS
inputs_sha256=$(sha256sum "$INPUTS" | awk '{print $1}')
references=$REFERENCES
references_sha256=$(sha256sum "$REFERENCES" | awk '{print $1}')
seed=$SEED
spectra=64
samples_per_input=100
final_step_attempts=32
connected_filter=true
bond_presence_logit_bias=0
common_random_numbers=true
inference_mode=true
skip_mces=true
gpu_id=$GPU_ID
minimum_free_memory_mib=$MIN_FREE_MIB
stage3_arm_reused=true
stage3_seed=43
stage3_common_random_numbers=true
EOF

check_gpu_headroom
mkdir -p "$RUN_DIR/base36"
printf 'started=%s\n' "$(date -Is)" > "$RUN_DIR/base36/state.txt"
CUDA_VISIBLE_DEVICES="$GPU_ID" python -m src.sample \
  --config "$BASE_CONFIG" \
  --checkpoint "$BASE_CHECKPOINT" \
  --samples "$INPUTS" \
  --reference-file "$REFERENCES" \
  --output "$RUN_DIR/base36/samples.json" \
  --device cuda \
  --samples-per-input 100 \
  --max-samples 64 \
  --final-step-attempts 32 \
  --require-connected \
  --bond-presence-logit-bias 0.0 \
  --common-random-numbers \
  --inference-mode \
  --skip-mces \
  --metric-workers 2 \
  --seed "$SEED" \
  --no-progress
printf 'completed=%s\n' "$(date -Is)" >> "$RUN_DIR/base36/state.txt"
printf 'completed=%s\n' "$(date -Is)" > "$RUN_DIR/finished.txt"
