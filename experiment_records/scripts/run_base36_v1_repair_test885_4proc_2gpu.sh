#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
TEST_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/test_inputs.jsonl.gz"
TEST_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/test_references.json.gz"
GT="$ROOT/checkpoints/archive/baseline_comparison/data/test_ground_truth.jsonl"
CFG="$ROOT/checkpoints/decoders/base36/run_config.yaml"
CKPT="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
RAW_PRED="$ROOT/checkpoints/baselines/Base36/NIST20-third/predictions/test_top100.jsonl"
OUT_DIR="$ROOT/experiment_records/remote_base36_v1_repair_test885_4proc_2gpu"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

for path in "$TEST_IN" "$TEST_REF" "$GT" "$CFG" "$CKPT" "$RAW_PRED"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
[[ ! -e "$OUT_DIR" ]] || { echo "Output already exists, refusing to overwrite: $OUT_DIR" >&2; exit 2; }
mkdir -p "$OUT_DIR"

echo "START_BASE36_V1_REPAIR_TEST885_2GPU $(date -Is) commit=$(git rev-parse --short HEAD)"
sha256sum "$CKPT"

PIDS=()
for SHARD in 0 1 2 3; do
  GPU=$((SHARD % 2))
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
    --no-progress > "$OUT_DIR/shard_${SHARD}.log" 2>&1 &
  PIDS+=("$!")
done

FAIL=0
for SHARD in 0 1 2 3; do
  GPU=$((SHARD % 2))
  if wait "${PIDS[$SHARD]}"; then
    echo "SHARD ${SHARD} DONE $(date -Is)"
  else
    echo "SHARD ${SHARD} FAILED $(date -Is)" >&2
    FAIL=1
  fi
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "Sampling failed. Shard outputs and logs were retained in $OUT_DIR" >&2
  exit 1
fi

python - <<'PYEOF'
import json
from collections import defaultdict
from pathlib import Path

root = Path('.')
out_dir = root / 'experiment_records/remote_base36_v1_repair_test885_4proc_2gpu'
gt_path = root / 'checkpoints/archive/baseline_comparison/data/test_ground_truth.jsonl'
gt_rows = [json.loads(line) for line in gt_path.open(encoding='utf-8') if line.strip()]
by_index = defaultdict(list)
total_inference_seconds = 0.0
total_spectra = 0

for shard in range(4):
    data = json.loads((out_dir / f'shard_{shard}.json').read_text(encoding='utf-8'))
    metrics = data.get('metrics', {})
    count = int(metrics.get('spectrum_count', 0))
    total_spectra += count
    total_inference_seconds += float(metrics.get('Inference Time', 0.0)) * count
    for row in data.get('results', []):
        global_index = int(row['input_index']) * 4 + shard
        by_index[global_index].append(row)

avg_seconds = total_inference_seconds / max(total_spectra, 1)
pred_path = out_dir / 'base36_v1_repair_test885_top100.jsonl'
with pred_path.open('w', encoding='utf-8', newline='\n') as output:
    for index, gt in enumerate(gt_rows):
        rows = sorted(by_index.get(index, []), key=lambda row: int(row.get('candidate_index', 0)))
        candidates = [{'smiles': row.get('smiles') or ''} for row in rows]
        output.write(json.dumps({
            'sample_id': gt['sample_id'],
            'candidates': candidates,
            'inference_seconds': avg_seconds,
        }, ensure_ascii=False) + '\n')
print(f'Wrote {len(gt_rows)} predictions to {pred_path} (mean inference {avg_seconds:.2f} s/spectrum)')
PYEOF

python baseline/src/reproduction/evaluate_predictions.py \
  --ground-truth "$GT" \
  --output-dir "$OUT_DIR/unified_ik14_eval" \
  --skip-mces \
  --workers 8 \
  --predictions "Base36_v1_raw=$RAW_PRED" \
  --predictions "Base36_v1_repair=$OUT_DIR/base36_v1_repair_test885_top100.jsonl"

cat "$OUT_DIR/unified_ik14_eval/summary.md"
echo "ALL_BASE36_V1_REPAIR_TEST885_2GPU_DONE $(date -Is)"


