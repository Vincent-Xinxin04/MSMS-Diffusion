#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
TEST_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/test_inputs.jsonl.gz"
TEST_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/test_references.json.gz"
GT="$ROOT/checkpoints/archive/baseline_comparison/data/test_ground_truth.jsonl"

BASE36_RAW_PRED="$ROOT/checkpoints/baselines/Base36/NIST20-third/predictions/test_top100.jsonl"
BASE36_REP_PRED="$ROOT/experiment_records/remote_base36_v1_repair_test885_4proc_2gpu/base36_v1_repair_test885_top100.jsonl"

M2_CFG="$ROOT/checkpoints/decoders/fragments/v4_adapt_10ep/run_config.yaml"
M2_CKPT="$ROOT/checkpoints/decoders/fragments/v4_adapt_10ep/best.pt"
M3_CFG="$ROOT/checkpoints/decoders/fragments/v4_corr_8ep/run_config.yaml"
M3_CKPT="$ROOT/checkpoints/decoders/fragments/v4_corr_8ep/last_epoch.pt"

OUT_ROOT="$ROOT/experiment_records/remote_v4_test885_ablation"
M3_DIR="$OUT_ROOT/row3_v4_m3_repair"
M2_DIR="$OUT_ROOT/row2_v4_m2_repair"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

for path in "$TEST_IN" "$TEST_REF" "$GT" "$M2_CFG" "$M2_CKPT" "$M3_CFG" "$M3_CKPT"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
mkdir -p "$M3_DIR" "$M2_DIR"

echo "START_V4_TEST885_ABLATION_2GPU $(date -Is) commit=$(git rev-parse --short HEAD)"

run_4shard_2gpu() {
  local LABEL="$1"
  local CFG="$2"
  local CKPT="$3"
  local OUT_DIR="$4"
  local PRED_NAME="$5"

  echo "=== [${LABEL}] 4-SHARD 2-GPU TEST885 START $(date -Is) ==="
  local PIDS=()
  for SHARD in 0 1 2 3; do
    local GPU=$((SHARD % 2))
    CUDA_VISIBLE_DEVICES="$GPU" python -m src.sample \
      --config "$CFG" \
      --checkpoint "$CKPT" \
      --samples "$TEST_IN" \
      --reference-file "$TEST_REF" \
      --output "$OUT_DIR/shard_${SHARD}.json" \
      --shard-index "$SHARD" \
      --num-shards 4 \
      --device cuda \
      --samples-per-input 100 \
      --final-step-attempts 32 \
      --require-connected \
      --bond-presence-logit-bias 0.0 \
      --common-random-numbers \
      --inference-mode \
      --skip-mces \
      --metric-workers 2 \
      --seed 43 \
      --bf16 \
      --rank-by-frequency \
      --kekulize-guided-repair \
      --formula-guided-edge-repair \
      --no-progress > "/tmp/${LABEL}_shard_${SHARD}.log" 2>&1 &
    PIDS+=("$!")
  done

  local FAIL=0
  for SHARD in 0 1 2 3; do
    if wait "${PIDS[$SHARD]}"; then
      echo "[${LABEL}] SHARD ${SHARD} DONE $(date -Is)"
    else
      echo "[${LABEL}] SHARD ${SHARD} FAILED $(date -Is)" >&2
      FAIL=1
    fi
  done
  if [[ "$FAIL" -ne 0 ]]; then
    echo "[${LABEL}] Sampling failed!" >&2
    exit 1
  fi

  python - "$OUT_DIR" "$GT" "$OUT_DIR/$PRED_NAME" <<'PYEOF'
import json, sys
from collections import defaultdict
from pathlib import Path

out_dir = Path(sys.argv[1])
gt_path = Path(sys.argv[2])
pred_path = Path(sys.argv[3])

gt_rows = [json.loads(line) for line in gt_path.open(encoding='utf-8') if line.strip()]
by_index = defaultdict(list)
total_inference_seconds = 0.0
total_spectra = 0
init_v_sum = init_fm_sum = v_sum = fm_sum = 0.0

for shard in range(4):
    data = json.loads((out_dir / f'shard_{shard}.json').read_text(encoding='utf-8'))
    metrics = data.get('metrics', {})
    count = int(metrics.get('spectrum_count', 0))
    total_spectra += count
    total_inference_seconds += float(metrics.get('Inference Time', 0.0)) * count
    init_v_sum += float(metrics.get('initial_validity', 0.0)) * count
    init_fm_sum += float(metrics.get('initial_formula_match', 0.0)) * count
    v_sum += float(metrics.get('validity', 0.0)) * count
    fm_sum += float(metrics.get('formula_match', 0.0)) * count
    for row in data.get('results', []):
        global_index = int(row['input_index']) * 4 + shard
        by_index[global_index].append(row)

avg_seconds = total_inference_seconds / max(total_spectra, 1)
with pred_path.open('w', encoding='utf-8', newline='\n') as output:
    for index, gt in enumerate(gt_rows):
        rows = sorted(by_index.get(index, []), key=lambda row: int(row.get('candidate_index', 0)))
        candidates = [{'smiles': row.get('smiles') or ''} for row in rows]
        output.write(json.dumps({
            'sample_id': gt['sample_id'],
            'candidates': candidates,
            'inference_seconds': avg_seconds,
        }, ensure_ascii=False) + '\n')

n = max(total_spectra, 1)
print(
    f'Merged {len(gt_rows)} spectra -> {pred_path} '
    f'(mean {avg_seconds:.2f}s/spec, initV={100*init_v_sum/n:.2f}%, initFM={100*init_fm_sum/n:.2f}%, '
    f'V={100*v_sum/n:.2f}%, FM={100*fm_sum/n:.2f}%)'
)
PYEOF
}

# Run Row 3 (Full v4 M3) FIRST, then Row 2 (v4 M2)
run_4shard_2gpu "v4_m3" "$M3_CFG" "$M3_CKPT" "$M3_DIR" "v4_m3_test885_top100.jsonl"
run_4shard_2gpu "v4_m2" "$M2_CFG" "$M2_CKPT" "$M2_DIR" "v4_m2_test885_top100.jsonl"

echo "=== UNIFIED IK14 EVALUATION $(date -Is) ==="
PRED_ARGS=(
  --predictions "v4_Module2=$M2_DIR/v4_m2_test885_top100.jsonl"
  --predictions "v4_Module3=$M3_DIR/v4_m3_test885_top100.jsonl"
)
[[ -f "$BASE36_RAW_PRED" ]] && PRED_ARGS=(--predictions "Base36_v1_raw=$BASE36_RAW_PRED" "${PRED_ARGS[@]}")
[[ -f "$BASE36_REP_PRED" ]] && PRED_ARGS=(--predictions "Base36_v1_repair=$BASE36_REP_PRED" "${PRED_ARGS[@]}")

python baseline/src/reproduction/evaluate_predictions.py \
  --ground-truth "$GT" \
  --output-dir "$OUT_ROOT/unified_ik14_eval" \
  --skip-mces \
  --workers 8 \
  "${PRED_ARGS[@]}"

cat "$OUT_ROOT/unified_ik14_eval/summary.md"
echo "ALL_V4_TEST885_ABLATION_DONE $(date -Is)"
