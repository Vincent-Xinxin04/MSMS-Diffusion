#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
EXP="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/candidate_budget_200cand_20261215"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
INPUTS="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
REFERENCES="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for path in "$CONFIG" "$CHECKPOINT" "$INPUTS" "$REFERENCES"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$EXP" ]] || { echo "Refusing to overwrite $EXP" >&2; exit 3; }
mkdir -p "$EXP"
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
(( ${#GPUS[@]} >= 2 )) || { echo "Expected at least two GPUs" >&2; exit 4; }

cat > "$EXP/manifest.txt" <<EOF
code_commit=$(git rev-parse HEAD)
checkpoint_sha256=$(sha256sum "$CHECKPOINT" | awk '{print $1}')
spectra=64
candidates_per_spectrum=200
final_step_attempts=32
seeds=${43},${44}
gpu_seed43=${GPUS[0]}
gpu_seed44=${GPUS[1]}
EOF

run_seed() {
  local seed="$1" gpu="$2"
  CUDA_VISIBLE_DEVICES="$gpu" python -m src.sample \
    --config "$CONFIG" --checkpoint "$CHECKPOINT" \
    --samples "$INPUTS" --reference-file "$REFERENCES" \
    --output "$EXP/seed${seed}/samples.json" --device cuda \
    --samples-per-input 200 --final-step-attempts 32 --max-samples 64 \
    --seed "$seed" --common-random-numbers --skip-mces --no-progress \
    >"$EXP/seed${seed}.console.txt" 2>&1
  printf 'completed=%s\n' "$(date -Is)" > "$EXP/seed${seed}.finished.txt"
}

mkdir -p "$EXP/seed43" "$EXP/seed44"
run_seed 43 "${GPUS[0]}" & pid43=$!
run_seed 44 "${GPUS[1]}" & pid44=$!
status=0
wait "$pid43" || status=1
wait "$pid44" || status=1
if (( status != 0 )); then
  echo "candidate budget screen failed" > "$EXP/FAILURE.txt"
  exit 1
fi
printf 'completed=%s\n' "$(date -Is)" > "$EXP/finished.txt"
