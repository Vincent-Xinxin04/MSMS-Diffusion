#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
source_run=checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised
classifier=checkpoints/runs/bond_error_on_policy_aligned_training_20261125/classifier.joblib
out=checkpoints/runs/bond_error_on_policy_aligned_training_20261125/gate_calibration200_agreement
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
export OMP_NUM_THREADS=1
mkdir -p "$out"
pids=()
for shard in 0 1 2 3; do
  gpu=$((shard % 2))
  CUDA_VISIBLE_DEVICES="$gpu" "$python_bin/python" -m src.audit_bond_error_on_policy \
    --config "$source_run/run_config.yaml" --checkpoint "$source_run/checkpoint_epoch13.pt" \
    --classifier "$classifier" \
    --annotations "data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz" \
    --output "$out/shard${shard}.json" --shard-index "$shard" --num-shards 4 \
    --min-sample-index 800 --max-samples 1000 --batch-size 4 --target-step 300 \
    --score-threshold 0.5 --remaining-cutoff -100 --per-spectrum-limit 5 --align-reference > "$out/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" != 0 ]]; then echo "on-policy audit failed" >&2; exit 1; fi
"$python_bin/python" - "$out" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for shard in range(4):
    rows.extend(json.loads((out / f'shard{shard}.json').read_text())['rows'])
rows.sort(key=lambda row: row['spectrum_index'])
summary = {key: sum(row[key] for row in rows) for key in ('base_missed', 'accepted', 'correct')}
summary['false_bonds'] = summary['accepted'] - summary['correct']
summary['samples'] = len(rows)
(out / 'summary.json').write_text(json.dumps({'protocol': 'one generated chain per first 80 one-third validation spectra, frozen source model, t500 to t300, selected rule frozen before audit', 'summary': summary, 'rows': rows}, indent=2) + '\n')
print(summary)
PY
