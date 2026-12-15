#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
SOURCE="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/joint_mapping_ablation_100cand_20261215"
OUTPUT="$SOURCE/changed_structures_trace_20261216"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
INPUTS="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
SEED=43
CANDIDATE_BUDGET=100
GPU_BASELINE=0
GPU_JOINT=1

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
gpu_baseline=$GPU_BASELINE
gpu_joint_mapping=$GPU_JOINT
selected_input_candidate_pairs=0:10,33:29,42:44,60:16
selection=all four raw candidate-index structures changed between paired arms
EOF

python - "$SOURCE" "$OUTPUT" "$CONFIG" "$CHECKPOINT" "$INPUTS" "$ANNOTATIONS" "$SEED" "$CANDIDATE_BUDGET" "$GPU_BASELINE" "$GPU_JOINT" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

source, output, config, checkpoint, inputs, annotations, seed, budget, gpu0, gpu1 = sys.argv[1:]
source, output = Path(source), Path(output)
selected = {0: 10, 33: 29, 42: 44, 60: 16}
processes = []
for arm, joint, gpu in (("baseline", False, gpu0), ("joint_mapping", True, gpu1)):
    progress = [json.loads(line) for line in open(
        source / arm / "samples.json.progress.jsonl", encoding="utf-8"
    ) if line.strip()]
    if len(progress) != 64:
        raise SystemExit(f"{arm}: expected 64 completed progress rows, got {len(progress)}")
    indices, candidates, expected = [], [], []
    for index, candidate_index in selected.items():
        raw = next(row for row in progress[index]["sampled_candidates"]
                   if int(row["candidate_index"]) == candidate_index)
        if not raw.get("raw_smiles") and not raw.get("initial_failure"):
            raise SystemExit(f"{arm}: candidate ({index}, {candidate_index}) lacks a recorded structure or failure")
        indices.append(str(index))
        candidates.append(str(candidate_index))
        expected.append(raw.get("raw_smiles") or "")
    command = [
        sys.executable, "-m", "src.trace_fragment_evidence",
        "--config", config, "--checkpoint", checkpoint,
        "--samples", inputs, "--annotations", annotations,
        "--indices", *indices, "--candidate-indices", *candidates,
        "--expected-smiles", *expected,
        "--candidate-budget", str(budget), "--final-step-attempts", "32",
        "--require-connected", "--bond-presence-logit-bias", "0",
        "--device", "cuda", "--seed", str(seed),
        "--output", str(output / f"{arm}.json"),
    ]
    if joint:
        command.append("--joint-fragment-mapping")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log = open(output / f"{arm}.console.txt", "w", encoding="utf-8")
    processes.append((arm, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment), log))

failed = []
for arm, process, log in processes:
    status = process.wait()
    log.close()
    if status:
        failed.append((arm, status))
if failed:
    raise SystemExit(f"trace arms failed: {failed}")
PY

printf 'completed=%s\n' "$(date -Is)" > "$OUTPUT/finished.txt"
