#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
RUN="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
CFG="$RUN/run_config.yaml"
CKPT="$RUN/latest.pt"
BASE_CKPT="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
OUT="$ROOT/checkpoints/decoders/fragments/oracle300/full_stage3_audit"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion

for path in "$CFG" "$CKPT" "$BASE_CKPT" "$ANN"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -eq 2 ]] || {
  echo "Expected two available GPUs, found ${#GPU_IDS[@]}" >&2; exit 4;
}
mkdir -p "$OUT"
printf 'status=running\ngpus=%s\ncheckpoint=%s\nsamples=300\ntimesteps=300,100,20\nseed=42\n' \
  "${GPU_IDS[*]}" "$CKPT" > "$OUT/manifest.txt"
sha256sum "$CKPT" >> "$OUT/manifest.txt"
python - "$BASE_CKPT" "$CKPT" "$OUT/manifest.txt" <<'PY'
import json, sys, torch
base_path, stage3_path, manifest_path = sys.argv[1:]
base = torch.load(base_path, map_location="cpu", weights_only=False)
stage3 = torch.load(stage3_path, map_location="cpu", weights_only=False)
base_state, stage3_state = base["model"], stage3["model"]
checks = {}
for prefix in ("backbone.", "global_spectrum_encoder."):
    left = {key for key in base_state if key.startswith(prefix)}
    right = {key for key in stage3_state if key.startswith(prefix)}
    if left != right or any(not torch.equal(base_state[key], stage3_state[key]) for key in left):
        raise SystemExit(f"Base36 tensor mismatch for {prefix}")
    checks[prefix] = len(left)
if not torch.equal(base_state["marginals"], stage3_state["marginals"]):
    raise SystemExit("Base36/Stage3 edge marginals differ")
if int(stage3.get("epoch", -1)) != 24:
    raise SystemExit(f"Expected fully trained cumulative epoch 24, got {stage3.get('epoch')}")
with open(manifest_path, "a") as stream:
    stream.write(f"stage3_epoch={stage3['epoch']}\n")
    stream.write(f"stage3_global_step={stage3.get('global_step')}\n")
    stream.write(f"identical_base_components={json.dumps(checks, sort_keys=True)}\n")
PY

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
  exit 5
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
