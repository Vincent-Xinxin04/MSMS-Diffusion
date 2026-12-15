#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
SOURCE="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/joint_mapping_ablation_100cand_20261215"
OUTPUT="$SOURCE/fragment_traces_20261216"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
INPUTS="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
SEED=43
CANDIDATE_BUDGET=100
GPU_ID="${TRACE_GPU_ID:-0}"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

for path in "$CONFIG" "$CHECKPOINT" "$INPUTS" "$ANNOTATIONS"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUTPUT" ]] || { echo "Refusing to overwrite $OUTPUT" >&2; exit 3; }
mkdir -p "$OUTPUT"

cat > "$OUTPUT/manifest.txt" <<EOF
code_commit=$(git rev-parse HEAD)
checkpoint=$CHECKPOINT
checkpoint_sha256=$(sha256sum "$CHECKPOINT" | awk '{print $1}')
config=$CONFIG
config_sha256=$(sha256sum "$CONFIG" | awk '{print $1}')
inputs=$INPUTS
inputs_sha256=$(sha256sum "$INPUTS" | awk '{print $1}')
annotations=$ANNOTATIONS
annotations_sha256=$(sha256sum "$ANNOTATIONS" | awk '{print $1}')
seed=$SEED
candidate_budget=$CANDIDATE_BUDGET
trace_gpu_id=$GPU_ID
selected_input_indices=5,19,22,32,36,46,31,20,34,37,63
selection=6 baseline exact-pool hits, 1 connectivity-only near miss, 4 high-Morgan-similarity misses
EOF

python - "$SOURCE" "$OUTPUT" "$CONFIG" "$CHECKPOINT" "$INPUTS" "$ANNOTATIONS" "$SEED" "$CANDIDATE_BUDGET" "$GPU_ID" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

source, output, config, checkpoint, inputs, annotations, seed, budget, gpu = sys.argv[1:]
source, output = Path(source), Path(output)
selected = {
    5: 93, 19: 22, 22: 14, 32: 5, 36: 10, 46: 3,
    31: 67, 20: 52, 34: 50, 37: 26, 63: 73,
}
for arm, joint in (("baseline", False), ("joint_mapping", True)):
    progress = [json.loads(line) for line in open(
        source / arm / "samples.json.progress.jsonl", encoding="utf-8"
    ) if line.strip()]
    if len(progress) != 64:
        raise SystemExit(f"{arm}: expected 64 completed progress rows, got {len(progress)}")
    indices, candidates, expected = [], [], []
    for index, candidate_index in selected.items():
        raw = next(row for row in progress[index]["sampled_candidates"]
                   if int(row["candidate_index"]) == candidate_index)
        if int(raw["final_step_attempts_used"]) != 1 or not raw.get("accepted_smiles"):
            raise SystemExit(
                f"{arm}: selected candidate ({index}, {candidate_index}) is not a "
                "single-attempt accepted structure"
            )
        indices.append(str(index))
        candidates.append(str(candidate_index))
        expected.append(raw["accepted_smiles"])
    command = [
        sys.executable, "-m", "src.trace_fragment_evidence",
        "--config", config, "--checkpoint", checkpoint,
        "--samples", inputs, "--annotations", annotations,
        "--indices", *indices, "--candidate-indices", *candidates,
        "--expected-smiles", *expected,
        "--candidate-budget", str(budget), "--final-step-attempts", "32",
        "--require-connected", "--bond-presence-logit-bias", "0", "--device", "cuda",
        "--seed", str(seed), "--output", str(output / f"{arm}.json"),
    ]
    if joint:
        command.append("--joint-fragment-mapping")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run(command, check=True, env=environment)
PY

printf 'completed=%s\n' "$(date -Is)" > "$OUTPUT/finished.txt"
