#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
BASE="$ROOT/checkpoints/decoders/base36"
STAGE3="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
DATA="$ROOT/data/Processed data/NIST20_third_subset"
INPUTS="$DATA/raw_data/validation_inputs.jsonl.gz"
REFS="$DATA/annotation_data/validation_references.json.gz"
ANN="$DATA/annotation_data/validation_annotation.jsonl.gz"
OUT="$ROOT/checkpoints/decoders/fragments/oracle300/full_stage3_gen100"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion

for path in "$BASE/run_config.yaml" "$BASE/checkpoint_epoch36.pt" \
            "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" "$INPUTS" "$REFS" "$ANN"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -eq 2 ]] || {
  echo "Expected two available GPUs, found ${#GPU_IDS[@]}" >&2; exit 4;
}
mkdir -p "$OUT"
printf 'status=running\ngpus=%s\nspectra=100\ncandidates_per_spectrum=20\nfinal_step_attempts=32\nseed=42\ncommon_random_numbers=true\n' \
  "${GPU_IDS[*]}" > "$OUT/manifest.txt"
python - "$BASE/checkpoint_epoch36.pt" "$STAGE3/latest.pt" "$OUT/manifest.txt" <<'PY'
import json, sys, torch
base_path, stage3_path, manifest_path = sys.argv[1:]
base = torch.load(base_path, map_location="cpu", weights_only=False)
stage3 = torch.load(stage3_path, map_location="cpu", weights_only=False)
checks = {}
for prefix in ("backbone.", "global_spectrum_encoder."):
    left = {key for key in base["model"] if key.startswith(prefix)}
    right = {key for key in stage3["model"] if key.startswith(prefix)}
    if left != right or any(not torch.equal(base["model"][key], stage3["model"][key]) for key in left):
        raise SystemExit(f"Base36 tensor mismatch for {prefix}")
    checks[prefix] = len(left)
if not torch.equal(base["model"]["marginals"], stage3["model"]["marginals"]):
    raise SystemExit("Base36/Stage3 edge marginals differ")
if int(stage3.get("epoch", -1)) != 24:
    raise SystemExit(f"Expected fully trained cumulative epoch 24, got {stage3.get('epoch')}")
with open(manifest_path, "a") as stream:
    stream.write(f"stage3_epoch={stage3['epoch']}\n")
    stream.write(f"stage3_global_step={stage3.get('global_step')}\n")
    stream.write(f"identical_base_components={json.dumps(checks, sort_keys=True)}\n")
PY
sha256sum "$BASE/checkpoint_epoch36.pt" "$STAGE3/latest.pt" "$INPUTS" "$REFS" "$ANN" \
  >> "$OUT/manifest.txt"

run_arm() {
  local arm="$1" gpu="$2" config="$3" checkpoint="$4"
  local -a oracle_args=()
  if [[ "$arm" == oracle_full_stage3 ]]; then
    oracle_args=(--fragment-oracle-annotations "$ANN")
  fi
  (
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      python -m src.sample \
        --config "$config" --checkpoint "$checkpoint" \
        --samples "$INPUTS" --reference-file "$REFS" \
        --output "$OUT/$arm.json" --device cuda:0 --max-samples 100 \
        --samples-per-input 20 --final-step-attempts 32 --seed 42 \
        --require-connected --bond-presence-logit-bias 0 \
        --common-random-numbers --inference-mode --skip-mces --metric-workers 4 \
        --no-progress "${oracle_args[@]}"
    status=$?
    printf 'exit=%s\nfinished=%s\n' "$status" "$(date -Is)" > "$OUT/$arm.status.txt"
    exit "$status"
  ) </dev/null >/dev/null 2>&1 &
  printf '%s_pid=%s\n' "$arm" "$!" >> "$OUT/manifest.txt"
}

run_arm base36 "${GPU_IDS[0]}" "$BASE/run_config.yaml" "$BASE/checkpoint_epoch36.pt"
pid0=$!
run_arm oracle_full_stage3 "${GPU_IDS[1]}" "$STAGE3/run_config.yaml" "$STAGE3/latest.pt"
pid1=$!
status0=0
status1=0
wait "$pid0" || status0=$?
wait "$pid1" || status1=$?
if [[ "$status0" -ne 0 || "$status1" -ne 0 ]]; then
  printf 'status=failed\nbase36_exit=%s\noracle_exit=%s\n' \
    "$status0" "$status1" >> "$OUT/manifest.txt"
  exit 5
fi

python - "$OUT" <<'PY'
import json, pathlib, sys
from collections import defaultdict
from rdkit import Chem
out = pathlib.Path(sys.argv[1])
arms = {name: json.loads((out / f"{name}.json").read_text())
        for name in ("base36", "oracle_full_stage3")}
def inchikey(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None
per_arm = {}
for name, result in arms.items():
    groups = defaultdict(list)
    references = {}
    for row in result["results"]:
        groups[int(row["input_index"])].append(row)
        references[int(row["input_index"])] = row.get("reference")
    per = {}
    for index, rows in groups.items():
        rows.sort(key=lambda row: int(row["candidate_index"]))
        ref = inchikey(references[index])
        per[index] = {
            k: bool(ref and any(inchikey(row.get("smiles")) == ref for row in rows[:k]))
            for k in (1, 5, 10)
        }
    per_arm[name] = per
common = sorted(set(per_arm["base36"]) & set(per_arm["oracle_full_stage3"]))
paired = {}
for k in (1, 5, 10):
    base_only = [i for i in common if per_arm["base36"][i][k] and not per_arm["oracle_full_stage3"][i][k]]
    oracle_only = [i for i in common if not per_arm["base36"][i][k] and per_arm["oracle_full_stage3"][i][k]]
    paired[str(k)] = {
        "base36_hits": sum(per_arm["base36"][i][k] for i in common),
        "oracle_hits": sum(per_arm["oracle_full_stage3"][i][k] for i in common),
        "both": sum(per_arm["base36"][i][k] and per_arm["oracle_full_stage3"][i][k] for i in common),
        "base36_only_indices": base_only,
        "oracle_only_indices": oracle_only,
    }
summary = {
    "protocol": "Paired validation screen; exact InChIKey; no MCES; oracle labels intentionally injected only in oracle arm.",
    "spectra": len(common),
    "candidates_per_spectrum": 20,
    "metrics": {name: result["metrics"] for name, result in arms.items()},
    "paired_exact_hits": paired,
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
with (out / "manifest.txt").open("a") as stream:
    stream.write(f"status=complete\nspectra_completed={len(common)}\n")
PY

sha256sum "$OUT/base36.json" "$OUT/oracle_full_stage3.json" "$OUT/summary.json" \
  >> "$OUT/manifest.txt"
printf 'finished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
