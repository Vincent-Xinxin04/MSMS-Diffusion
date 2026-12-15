#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
EXP="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/joint_mapping_ablation_100cand_20261215"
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
if [[ -e "$EXP" ]]; then
  echo "Refusing to overwrite existing experiment directory: $EXP" >&2
  exit 3
fi
mkdir -p "$EXP"
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
if [[ "${#GPUS[@]}" -lt 2 ]]; then
  echo "Expected at least two GPUs, found ${#GPUS[@]}" >&2
  exit 4
fi

cat > "$EXP/manifest.txt" <<EOF
code_commit=$(git rev-parse HEAD)
checkpoint=$CHECKPOINT
checkpoint_sha256=$(sha256sum "$CHECKPOINT" | awk '{print $1}')
config=$CONFIG
inputs=$INPUTS
references=$REFERENCES
seed=43
spectra=64
candidates_per_spectrum=100
final_step_attempts=32
paired_random_numbers=true
gpu_baseline=${GPUS[0]}
gpu_joint_mapping=${GPUS[1]}
EOF

run_arm() {
  local arm="$1" gpu="$2"
  local extra=()
  if [[ "$arm" == "joint_mapping" ]]; then
    extra=(--set model.joint_fragment_mapping_enabled=true)
  fi
  CUDA_VISIBLE_DEVICES="$gpu" python -m src.sample \
    --config "$CONFIG" --checkpoint "$CHECKPOINT" \
    --samples "$INPUTS" --reference-file "$REFERENCES" \
    --output "$EXP/$arm/samples.json" --device cuda \
    --samples-per-input 100 --final-step-attempts 32 --max-samples 64 \
    --seed 43 --common-random-numbers --skip-mces --no-progress \
    "${extra[@]}" \
    >"$EXP/$arm.console.txt" 2>&1
  printf 'completed=%s\n' "$(date -Is)" > "$EXP/$arm.finished.txt"
}

mkdir -p "$EXP/baseline" "$EXP/joint_mapping"
run_arm baseline "${GPUS[0]}" & pid_baseline=$!
run_arm joint_mapping "${GPUS[1]}" & pid_joint=$!
status=0
wait "$pid_baseline" || status=1
wait "$pid_joint" || status=1
if (( status != 0 )); then
  echo "paired sampling failed" > "$EXP/FAILURE.txt"
  exit 1
fi

PYTHONNOUSERSITE=1 python experiment_records/analyze_fragment_evidence_ablation_20261215.py \
  --normal "$EXP/baseline/samples.json" \
  --zero "$EXP/joint_mapping/samples.json" \
  --output "$EXP/paired_summary.json" --inputs 64 --candidates 100 \
  --normal-label baseline --zero-label joint_mapping \
  > "$EXP/analysis_console.txt" 2>&1
printf 'completed=%s\n' "$(date -Is)" > "$EXP/finished.txt"
