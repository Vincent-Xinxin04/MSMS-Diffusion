#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
root=checkpoints/runs/fragment_support_calibration_20261125
source_run=checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
export OMP_NUM_THREADS=1
test -s "$source_run/checkpoint_epoch13.pt"

for split in train validation; do
  if [[ "$split" == train ]]; then limit=1000; else limit=200; fi
  out="$root/$split"
  mkdir -p "$out"
  pids=()
  for shard in 0 1 2 3; do
    gpu=$((shard % 2))
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin/python" -m src.audit_fragment_correction \
      --config "$source_run/run_config.yaml" --checkpoint "$source_run/checkpoint_epoch13.pt" \
      --annotations "data/Processed data/NIST20_third_subset/annotation_data/${split}_annotation.jsonl.gz" \
      --output "$out/shard${shard}.json" --shard-index "$shard" --num-shards 4 \
      --max-samples "$limit" --timesteps 300 100 20 > "$out/shard${shard}.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if [[ "$status" != 0 ]]; then echo "$split support audit failed" >&2; exit 1; fi
  "$python_bin/python" - "$out" "$split" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
split = sys.argv[2]
totals = defaultdict(lambda: defaultdict(float))
for shard in range(4):
    payload = json.loads((out / f'shard{shard}.json').read_text())
    for step, values in payload['timesteps'].items():
        for key, value in values.items():
            totals[step][key] += value
summary = {'split': split, 'protocol': 'one-third NIST20, first 1000 train or 200 validation spectra; teacher-forced q(E_t|E_0), source fragment checkpoint, four physical GPUs', 'support_bin_edges': [0, 1e-6, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 5, 10, 'inf'], 'timesteps': {step: dict(values) for step, values in totals.items()}}
(out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(split, {step: int(values['samples']) for step, values in totals.items()})
PY
done
