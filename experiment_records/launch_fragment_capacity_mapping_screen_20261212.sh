#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
RUN_ROOT="$PROJECT_ROOT/checkpoints/decoders/base36_fragment_capacity_mapping_screen_20261212"
OUTPUT_DIR="$RUN_ROOT/validation_seed43_first64"
STAGE="$PROJECT_ROOT/checkpoints/decoders/base36_fragment_peak_async_20261210/seed42/joint_from_start"
CHECKPOINT="$STAGE/last_epoch.pt"
BASELINE="$STAGE/validation_seed43_20261212/validation_top100.json"
CONFIG="$PROJECT_ROOT/experiment_records/config_snapshots/base36_fragment_capacity_mapping_screen_20261212.yaml"
DATA_DIR="$PROJECT_ROOT/data/Processed data/NIST20_third_subset"
STATUS_FILE="$RUN_ROOT/launch_status.json"

mkdir -p "$RUN_ROOT"
exec >> "$RUN_ROOT/console.txt" 2>&1
write_status() {
  local status=$1 pid=$2 exit_code=$3
  local tmp="$STATUS_FILE.tmp"
  printf '{"status":"%s","pid":%s,"exit_code":%s,"updated_at":"%s"}\n' \
    "$status" "$pid" "$exit_code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$tmp"
  mv "$tmp" "$STATUS_FILE"
}
if [[ -e "$OUTPUT_DIR/validation_top100.json" ]]; then
  echo "Refusing to overwrite existing treatment output: $OUTPUT_DIR" >&2
  write_status refused_existing_output "null" 90
  exit 90
fi
for required in "$CHECKPOINT" "$BASELINE"   "$BASELINE.progress.jsonl" "$CONFIG"   "$DATA_DIR/raw_data/validation_inputs.jsonl.gz"   "$DATA_DIR/annotation_data/validation_references.json.gz"; do
  [[ -f "$required" ]] || { echo "Missing required input: $required" >&2; write_status failed "null" 91; exit 91; }
done

cd "$PROJECT_ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
write_status running "$$" -1
set +e
CUDA_VISIBLE_DEVICES=0,1 python -u -m src.run_top10_nist20 \
  --stage "$STAGE" \
  --config "$CONFIG" \
  --checkpoint "$CHECKPOINT" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --gpus 0 1 --split validation --seed 43 \
  --samples-per-input 100 --final-step-attempts 32 \
  --max-samples 64 --metric-workers 8 --skip-mces \
  > "$RUN_ROOT/evaluation_console.txt" 2>&1
RC=$?
set -e
if [[ $RC -ne 0 ]]; then
  write_status failed "$$" "$RC"
  exit "$RC"
fi
write_status completed "$$" 0
