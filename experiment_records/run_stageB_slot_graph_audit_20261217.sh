#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
RUN_DIR="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/stageB_slot_audit_20261217"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
SPLIT="${STAGEB_SPLIT:-train}"
ANNOTATIONS="${STAGEB_ANNOTATIONS:-$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz}"
GPU_ID="${STAGEB_GPU_ID:-0}"
RANDOM_SAMPLES="${STAGEB_RANDOM_SAMPLES:-0}"
if [[ -n "${STAGEB_MAX_SAMPLES+x}" ]]; then
  MAX_SAMPLES="$STAGEB_MAX_SAMPLES"
elif [[ "$RANDOM_SAMPLES" -gt 0 ]]; then
  MAX_SAMPLES=0
else
  MAX_SAMPLES=64
fi
SAMPLE_SEED="${STAGEB_SAMPLE_SEED:-43}"
RUN_TAG="${STAGEB_RUN_TAG:-train64}"
MIN_FREE_MIB="${STAGEB_MIN_FREE_MIB:-30000}"
EXPECTED_CHECKPOINT_SHA256=ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3
OUTPUT="$RUN_DIR/slot_graph_${RUN_TAG}.json"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$CONFIG" "$CHECKPOINT" "$ANNOTATIONS"; do
  [[ -s "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
[[ ! -e "$OUTPUT" ]] || { echo "Refusing to overwrite $OUTPUT" >&2; exit 3; }
[[ "$(sha256sum "$CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_CHECKPOINT_SHA256" ]] || {
  echo "Stage-3 checkpoint hash mismatch" >&2; exit 4;
}

free_mib="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ "$free_mib" -lt "$MIN_FREE_MIB" ]]; then
  echo "GPU $GPU_ID has only ${free_mib} MiB free, below ${MIN_FREE_MIB} MiB safety floor" >&2
  exit 5
fi
mkdir -p "$RUN_DIR"
cat > "$OUTPUT.manifest.txt" <<EOF
code_commit=$(git rev-parse HEAD)
checkpoint=$CHECKPOINT
checkpoint_sha256=$EXPECTED_CHECKPOINT_SHA256
config=$CONFIG
annotations=$ANNOTATIONS
annotations_sha256=$(sha256sum "$ANNOTATIONS" | awk '{print $1}')
split=$SPLIT
max_samples=$MAX_SAMPLES
random_samples=$RANDOM_SAMPLES
sample_seed=$SAMPLE_SEED
timestep=100
seed=43
active_threshold=0.5
gpu_id=$GPU_ID
minimum_free_memory_mib=$MIN_FREE_MIB
EOF
echo "GPU $GPU_ID free memory ${free_mib} MiB"
python -m src.audit_fragment_slot_graph \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --annotations "$ANNOTATIONS" \
  --output "$OUTPUT" \
  --split-label "$SPLIT" \
  --max-samples "$MAX_SAMPLES" \
  --random-samples "$RANDOM_SAMPLES" \
  --sample-seed "$SAMPLE_SEED" \
  --timestep 100 \
  --seed 43 \
  --active-threshold 0.5 \
  --device cuda:0
echo "completed=$(date -Is)" >> "$OUTPUT.manifest.txt"
