#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
CFG="$ROOT/checkpoints/decoders/fragment_reliability/03_stage3_projection_rank_13ep/run_config.yaml"
CKPT="$ROOT/checkpoints/decoders/fragment_reliability/03_stage3_projection_rank_13ep/latest.pt"
ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
OUT="$ROOT/checkpoints/decoders/fragments/oracle300/edge_audit"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion

for path in "$CFG" "$CKPT" "$ANN"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ -e "$ROOT/checkpoints/decoders/fragments/oracle300/oracle.json" ]] || {
  echo "The paired 300-spectrum oracle sampling must finish first" >&2; exit 3;
}
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 4; }

mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -eq 2 ]] || {
  echo "Expected two available GPUs, found ${#GPU_IDS[@]}" >&2; exit 5;
}
mkdir -p "$OUT"
printf 'status=running\ngpus=%s\ncheckpoint=%s\nsamples=300\ntimesteps=300,100,20\nseed=42\n' \
  "${GPU_IDS[*]}" "$CKPT" > "$OUT/manifest.txt"

run_shard() {
  local shard="$1" gpu="$2"
  (
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      python -m src.audit_fragment_correction \
        --config "$CFG" --checkpoint "$CKPT" --annotations "$ANN" \
        --output "$OUT/shard${shard}.json" --shard-index "$shard" --num-shards 2 \
        --max-samples 300 --timesteps 300 100 20 --oracle-evidence
    status=$?
    printf 'exit=%s\nfinished=%s\n' "$status" "$(date -Is)" > "$OUT/shard${shard}.status.txt"
    exit "$status"
  ) </dev/null >/dev/null 2>&1 &
  printf 'shard%s_pid=%s\n' "$shard" "$!" >> "$OUT/manifest.txt"
}

run_shard 0 "${GPU_IDS[0]}"
pid0=$!
run_shard 1 "${GPU_IDS[1]}"
pid1=$!
status0=0
status1=0
wait "$pid0" || status0=$?
wait "$pid1" || status1=$?
if [[ "$status0" -ne 0 || "$status1" -ne 0 ]]; then
  printf 'status=failed\nshard0_exit=%s\nshard1_exit=%s\n' \
    "$status0" "$status1" >> "$OUT/manifest.txt"
  exit 6
fi

python - "$OUT" "$CKPT" <<'PY'
import json, pathlib, sys
from collections import defaultdict
out = pathlib.Path(sys.argv[1])
parts = [json.loads((out / f"shard{i}.json").read_text()) for i in range(2)]
steps = defaultdict(lambda: defaultdict(float))
spectra = []
for part in parts:
    spectra.extend(part["per_spectrum"])
    for timestep, row in part["timesteps"].items():
        for key, value in row.items():
            steps[timestep][key] += value
summary = {
    "protocol": parts[0]["protocol"],
    "checkpoint": sys.argv[2],
    "samples": len(spectra),
    "timesteps": {step: dict(values) for step, values in steps.items()},
    "per_spectrum": sorted(spectra, key=lambda row: (row["input_index"], row["timestep"])),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
with (out / "manifest.txt").open("a") as stream:
    stream.write("status=complete\n")
    stream.write(f"samples_completed={len(spectra)}\n")
PY

printf 'finished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
