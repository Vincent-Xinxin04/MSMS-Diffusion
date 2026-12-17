#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
TRAIN_ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VALIDATION_ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
RUN_TAG="${STAGED_MAPPING_RUN_TAG:-threshold_sweep}"
OUTPUT_ROOT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/stageD_joint_mapping_${RUN_TAG}_20261217"
GPU_ID="${STAGED_GPU_ID:-0}"
MIN_FREE_MIB="${STAGED_MIN_FREE_MIB:-30000}"
MAX_SAMPLES="${STAGED_MAPPING_SAMPLES:-128}"
EXPECTED_CHECKPOINT_SHA256=ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$CONFIG" "$CHECKPOINT" "$TRAIN_ANNOTATIONS" "$VALIDATION_ANNOTATIONS"; do
  [[ -s "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
[[ ! -e "$OUTPUT_ROOT" ]] || { echo "Refusing to overwrite $OUTPUT_ROOT" >&2; exit 3; }
[[ "$(sha256sum "$CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_CHECKPOINT_SHA256" ]] || {
  echo "Stage-3 checkpoint hash mismatch" >&2; exit 4;
}
free_mib="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ "$free_mib" -lt "$MIN_FREE_MIB" ]]; then
  echo "GPU $GPU_ID has only ${free_mib} MiB free, below ${MIN_FREE_MIB} MiB" >&2
  exit 5
fi

mkdir -p "$OUTPUT_ROOT"
echo "code_commit=$(git rev-parse HEAD)"
echo "checkpoint_sha256=$EXPECTED_CHECKPOINT_SHA256"
echo "gpu_free_mib=$free_mib"
echo "max_samples_per_split=$MAX_SAMPLES"
for split in train validation; do
  if [[ "$split" == train ]]; then annotations="$TRAIN_ANNOTATIONS"; else annotations="$VALIDATION_ANNOTATIONS"; fi
  python -m src.audit_fragment_joint_mapping \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --annotations "$annotations" \
    --output "$OUTPUT_ROOT/${split}_${MAX_SAMPLES}.json" \
    --max-samples "$MAX_SAMPLES" \
    --timestep 100 \
    --seed 42 \
    --active-threshold 0.5 \
    --unmatched-scores -1 0 1 \
    --device "cuda:$GPU_ID"
done
echo "completed=$(date -Is)"
