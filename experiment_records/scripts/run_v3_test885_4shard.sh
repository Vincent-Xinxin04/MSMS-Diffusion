#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
TEST_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/test_inputs.jsonl.gz"
TEST_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/test_references.json.gz"
CFG="$ROOT/checkpoints/decoders/fragments/v3_corr_6ep/run_config.yaml"
CKPT="$ROOT/checkpoints/decoders/fragments/v3_corr_6ep/best.pt"
OUT_DIR="$ROOT/experiment_records/remote_v3_test885"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/shard_*.json* "$OUT_DIR"/v3_test885_top100.jsonl

echo "START_V3_TEST885_4SHARD $(date -Is) commit=$(git rev-parse --short HEAD)"

PIDS=()
for SHARD in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=0 python -m src.sample \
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
    --no-progress > "/tmp/v3_test885_shard_${SHARD}.log" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for idx in 0 1 2 3; do
  if ! wait "${PIDS[$idx]}"; then
    echo "SHARD ${idx} FAILED!" >&2
    FAIL=1
  else
    echo "SHARD ${idx} DONE $(date -Is)"
  fi
done
if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi

echo "=== MERGING 4 SHARDS & RUNNING UNIFIED IK14 EVALUATION $(date -Is) ==="
python - << 'PYEOF'
import gzip, json
from collections import defaultdict
from pathlib import Path

root = Path(".")
out_dir = root / "experiment_records/remote_v3_test885"
gt_path = root / "checkpoints/archive/baseline_comparison/data/test_ground_truth.jsonl"

gt_rows = [json.loads(line) for line in gt_path.open("r", encoding="utf-8") if line.strip()]
print(f"Loaded {len(gt_rows)} ground truth rows.")

by_index = defaultdict(list)
total_inf_sec = 0.0
total_specs = 0
for shard in range(4):
    p = out_dir / f"shard_{shard}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    m = d.get("metrics", {})
    n_s = int(m.get("spectrum_count", 0))
    total_specs += n_s
    total_inf_sec += float(m.get("Inference Time", 0.0)) * n_s
    for row in d.get("results", []):
        global_idx = int(row["input_index"]) * 4 + shard
        by_index[global_idx].append(row)

avg_sec = total_inf_sec / max(total_specs, 1)
pred_path = out_dir / "v3_test885_top100.jsonl"
with pred_path.open("w", encoding="utf-8", newline="\n") as out_f:
    for idx, gt in enumerate(gt_rows):
        rows = by_index.get(idx, [])
        rows.sort(key=lambda r: int(r.get("candidate_index", 0)))
        cands = [{"smiles": r.get("smiles") or ""} for r in rows]
        out_f.write(json.dumps({
            "sample_id": gt["sample_id"],
            "candidates": cands,
            "inference_seconds": avg_sec,
        }, ensure_ascii=False) + "\n")
print(f"Wrote {len(gt_rows)} merged predictions to {pred_path} (avg_sec={avg_sec:.2f}s/spec)")
PYEOF

python baseline/src/reproduction/evaluate_predictions.py \
  --ground-truth checkpoints/archive/baseline_comparison/data/test_ground_truth.jsonl \
  --output-dir "$OUT_DIR/unified_ik14_eval" \
  --skip-mces \
  --workers 8 \
  --predictions "Base36=checkpoints/baselines/Base36/NIST20-third/predictions/test_top100.jsonl" \
  --predictions "DiffMS=checkpoints/baselines/DiffMS/NIST20-third/predictions/test_top100.jsonl" \
  --predictions "FRIGID=checkpoints/baselines/FRIGID/NIST20-third/predictions/test_top100.jsonl" \
  --predictions "Ours_v3_Stage3B=$OUT_DIR/v3_test885_top100.jsonl"

cat "$OUT_DIR/unified_ik14_eval/summary.md"
echo "ALL_V3_TEST885_4SHARD_DONE $(date -Is)"
