#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
TRAIN_ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
PAIR_LIMIT="${STAGEC_PEAK_PAIR_LIMIT:-16}"
RUN_DIR="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/stageC_candidate_relation_smoke_b16_pairs${PAIR_LIMIT}_e15_20261217"
GPU_ID="${STAGEC_GPU_ID:-0}"
MIN_FREE_MIB="${STAGEC_MIN_FREE_MIB:-30000}"
EXPECTED_CHECKPOINT_SHA256=ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$CONFIG" "$CHECKPOINT" "$TRAIN_ANNOTATIONS"; do
  [[ -s "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
[[ ! -e "$RUN_DIR" ]] || { echo "Refusing to overwrite $RUN_DIR" >&2; exit 3; }
[[ "$(sha256sum "$CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_CHECKPOINT_SHA256" ]] || {
  echo "Stage-3 checkpoint hash mismatch" >&2; exit 4;
}
free_mib="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ "$free_mib" -lt "$MIN_FREE_MIB" ]]; then
  echo "GPU $GPU_ID has only ${free_mib} MiB free, below ${MIN_FREE_MIB} MiB" >&2
  exit 5
fi

echo "code_commit=$(git rev-parse HEAD)"
echo "checkpoint_sha256=$EXPECTED_CHECKPOINT_SHA256"
echo "gpu_free_mib=$free_mib"
python -m src.train \
  --config "$CONFIG" \
  --initialize-from-checkpoint "$CHECKPOINT" \
  --train-annotations "$TRAIN_ANNOTATIONS" \
  --ablation cascade_supervised \
  --training-stage fragment_pretrain \
  --run-dir "$RUN_DIR" \
  --epochs 15 \
  --batch-size 16 \
  --loader-workers 0 \
  --max-train-batches 1 \
  --diagnostic-batches 0 \
  --skip-validation \
  --set model.fragment_candidate_slot_matching_enabled=true \
        model.fragment_local_active_loss_weight=0.5 \
        model.fragment_candidate_conditioned_relation_loss_enabled=true \
        model.fragment_candidate_relation_peak_pair_limit="$PAIR_LIMIT"
echo "completed=$(date -Is)"
