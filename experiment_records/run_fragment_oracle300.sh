#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
DECODERS="$ROOT/checkpoints/decoders"
BASE_CFG="$DECODERS/base36/run_config.yaml"
BASE_CKPT="$DECODERS/base36/checkpoint_epoch36.pt"
ORACLE_CFG="$DECODERS/fragment_reliability/03_stage3_projection_rank_13ep/run_config.yaml"
ORACLE_CKPT="$DECODERS/fragment_reliability/03_stage3_projection_rank_13ep/latest.pt"
DATA="$ROOT/data/Processed data/NIST20_third_subset"
INPUTS="$DATA/raw_data/validation_inputs.jsonl.gz"
REFS="$DATA/annotation_data/validation_references.json.gz"
ANN="$DATA/annotation_data/validation_annotation.jsonl.gz"
OUT="$DECODERS/fragments/oracle300"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion

for path in "$BASE_CFG" "$BASE_CKPT" "$ORACLE_CFG" "$ORACLE_CKPT" "$INPUTS" "$REFS" "$ANN"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT/base36.json" && ! -e "$OUT/oracle.json" ]] || {
  echo "Refusing to overwrite existing oracle300 results: $OUT" >&2; exit 3;
}
mkdir -p "$OUT"
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -eq 2 ]] || {
  echo "Expected the two currently available GPUs, found ${#GPU_IDS[@]}" >&2; exit 4;
}

python - "$BASE_CKPT" "$ORACLE_CKPT" "$OUT/manifest.txt" "${GPU_IDS[*]}" <<'PY'
import hashlib, json, sys, torch
base_path, oracle_path, manifest_path, gpu_ids = sys.argv[1:]
def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model"]
base, oracle = load(base_path), load(oracle_path)
checks = {}
for prefix in ("backbone.", "global_spectrum_encoder."):
    keys = {key for key in base if key.startswith(prefix)}
    other = {key for key in oracle if key.startswith(prefix)}
    if keys != other or any(not torch.equal(base[key], oracle[key]) for key in keys):
        raise SystemExit(f"Base36 component mismatch: {prefix}")
    checks[prefix] = len(keys)
if not torch.equal(base["marginals"], oracle["marginals"]):
    raise SystemExit("Base36/Stage3 edge marginals differ")
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
with open(manifest_path, "w", encoding="utf-8") as stream:
    stream.write("status=starting\n")
    stream.write(f"gpus={gpu_ids}\nseed=42\nspectra=300\ncandidates_per_spectrum=100\n")
    stream.write("final_step_attempts=32\nrequire_connected=true\nformula_repair=false\n")
    stream.write("bond_presence_logit_bias=0\ncommon_random_numbers=true\nMCES=skipped\n")
    stream.write(f"base36_sha256={sha(base_path)}\noracle_stage3_sha256={sha(oracle_path)}\n")
    stream.write(f"identical_base_components={json.dumps(checks, sort_keys=True)}\n")
PY

run_arm() {
  local arm="$1" gpu="$2" config="$3" checkpoint="$4"
  local -a oracle_args=()
  if [[ "$arm" == oracle ]]; then
    oracle_args=(--fragment-oracle-annotations "$ANN")
  fi
  (
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      python -m src.sample \
        --config "$config" --checkpoint "$checkpoint" \
        --samples "$INPUTS" --reference-file "$REFS" \
        --output "$OUT/$arm.json" --device cuda:0 --max-samples 300 \
        --samples-per-input 100 --final-step-attempts 32 --seed 42 \
        --require-connected --bond-presence-logit-bias 0 \
        --common-random-numbers --inference-mode --skip-mces --metric-workers 8 \
        --no-progress "${oracle_args[@]}"
    status=$?
    printf 'exit=%s\nfinished=%s\n' "$status" "$(date -Is)" > "$OUT/$arm.status.txt"
    exit "$status"
  ) </dev/null >/dev/null 2>&1 &
  printf '%s_pid=%s\n' "$arm" "$!" >> "$OUT/manifest.txt"
}

printf 'started=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
run_arm base36 "${GPU_IDS[0]}" "$BASE_CFG" "$BASE_CKPT"
run_arm oracle "${GPU_IDS[1]}" "$ORACLE_CFG" "$ORACLE_CKPT"
printf 'status=running\n' >> "$OUT/manifest.txt"
