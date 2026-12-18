#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
S3_DIR="$ROOT/checkpoints/decoders/fragments/s3_proj_corr_12ep"
S3_CKPT="$S3_DIR/best.pt"
[[ -s "$S3_CKPT" ]] || S3_CKPT="$S3_DIR/last_epoch.pt"
TEST_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/test_inputs.jsonl.gz"
TEST_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/test_references.json.gz"
OUT_DIR="$ROOT/experiment_records/remote_test885"
NUM_SHARDS=4

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/shard_*.json "$OUT_DIR"/shard_*.jsonl "$OUT_DIR"/merged_885_summary.json

echo "START_TEST885 $(date -Is) ckpt=$S3_CKPT shards=$NUM_SHARDS"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv

pids=()
for shard in $(seq 0 $((NUM_SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES=0 python -m src.sample \
    --config "$S3_DIR/run_config.yaml" \
    --checkpoint "$S3_CKPT" \
    --samples "$TEST_IN" \
    --reference-file "$TEST_REF" \
    --output "$OUT_DIR/shard_${shard}.json" \
    --device cuda \
    --shard-index "$shard" \
    --num-shards "$NUM_SHARDS" \
    --samples-per-input 100 \
    --final-step-attempts 32 \
    --require-connected \
    --bond-presence-logit-bias 0.0 \
    --common-random-numbers \
    --inference-mode \
    --bf16 \
    --skip-mces \
    --metric-workers 8 \
    --seed 43 \
    --no-progress > "/tmp/msms_test885_shard${shard}.log" 2>&1 &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

echo "ALL_SHARDS_DONE $(date -Is)"
python - << 'EOF'
import json
from pathlib import Path

out_dir = Path("/hpc2hdd/home/fye374/LDX/MSMS-Diffusion/experiment_records/remote_test885")
shards = [json.load(open(out_dir / f"shard_{i}.json")) for i in range(4)]
total_spectra = sum(s["metrics"]["spectrum_count"] for s in shards)
def wavg(key):
    return sum(s["metrics"][key] * s["metrics"]["spectrum_count"] for s in shards) / total_spectra

top1_hits = round(wavg("Accuracy@1") * total_spectra)
top5_hits = round(wavg("Accuracy@5") * total_spectra)
top10_hits = round(wavg("Accuracy@10") * total_spectra)
pool_hits = sum(int(s["metrics"]["candidate_pool_oracle_hits"]) for s in shards)

summary = {
    "spectrum_count": total_spectra,
    "Top1_hits": top1_hits,
    "Top5_hits": top5_hits,
    "Top10_hits": top10_hits,
    "Pool100_hits": pool_hits,
    "Accuracy@1": wavg("Accuracy@1"),
    "Accuracy@5": wavg("Accuracy@5"),
    "Accuracy@10": wavg("Accuracy@10"),
    "Pool100_rate": pool_hits / total_spectra,
    "MRR@10": wavg("MRR@10"),
    "Tanimoto@1": wavg("Tanimoto@1"),
    "Tanimoto@5": wavg("Tanimoto@5"),
    "Tanimoto@10": wavg("Tanimoto@10"),
    "Morgan Tanimoto@1": wavg("Morgan Tanimoto@1"),
    "Morgan Tanimoto@5": wavg("Morgan Tanimoto@5"),
    "Morgan Tanimoto@10": wavg("Morgan Tanimoto@10"),
    "FGSim": wavg("FGSim"),
    "validity": wavg("validity"),
    "formula_match": wavg("formula_match"),
    "Formula Consistency": wavg("Formula Consistency"),
}
json.dump(summary, open(out_dir / "merged_885_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
EOF
echo "DONE_TEST885 $(date -Is)"
