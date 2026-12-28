#!/usr/bin/env bash
# Canonical lossless 8-shard 2x GPU official test885 evaluation script
# Protocol: 500 steps x 100 draws, 100% pure-neural 0-repair, 2D InChIKey-14.
# Usage: bash scripts/eval_test885.sh <CFG> <CKPT> <OUT_DIR> [EXTRA_SAMPLE_ARGS]
set -euo pipefail

CFG="${1:?Usage: $0 <CFG> <CKPT> <OUT_DIR> [EXTRA_ARGS]}"
CKPT="${2:?Usage: $0 <CFG> <CKPT> <OUT_DIR> [EXTRA_ARGS]}"
OUT_DIR="${3:?Usage: $0 <CFG> <CKPT> <OUT_DIR> [EXTRA_ARGS]}"
EXTRA_ARGS="${4:-}"

PY="${PYTHON_BIN:-python}"
TEST_RAW="${TEST_RAW:-data/Processed data/NIST20_third_subset/raw_data/test.json}"
TEST_REF="${TEST_REF:-data/Processed data/NIST20_third_subset/annotation_data/test_references.json.gz}"

mkdir -p "$OUT_DIR"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4

PIDS=()
for i in 0 1 2 3 4 5 6 7; do
  GPU_ID=$(( i < 4 ? 0 : 1 ))
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" -m src.sample \
    --config "$CFG" --checkpoint "$CKPT" \
    --samples "$TEST_RAW" --reference-file "$TEST_REF" \
    --samples-per-input 100 --final-step-attempts 32 \
    --inference-mode --bf16 --rank-by-frequency \
    --no-formula-guided-edge-repair --no-kekulize-guided-repair --require-connected \
    --neural-self-refine-steps 0 \
    --shard-index "$i" --num-shards 8 \
    --output "$OUT_DIR/s${i}.json" --seed 42 --skip-mces \
    $EXTRA_ARGS \
    > "$OUT_DIR/s${i}.log" 2>&1 &
  PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
  wait "$pid"
done
echo "=== ALL 8 SHARDS COMPLETE: $OUT_DIR ==="
