#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
root=checkpoints/runs/base36_correction_error_focus_20261125
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
export OMP_NUM_THREADS=1
pids=()
for arm in control treatment; do
  run_dir="$root/$arm"
  test -s "$run_dir/checkpoint_epoch14.pt"
  mkdir -p "$run_dir/correction_audit200"
  if [[ "$arm" == control ]]; then gpu_base=0; else gpu_base=0; fi
  for shard in 0 1; do
    gpu=$((gpu_base + shard))
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin/python" -m src.audit_fragment_correction \
      --config "$run_dir/run_config.yaml" --checkpoint "$run_dir/checkpoint_epoch14.pt" \
      --annotations "data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz" \
      --output "$run_dir/correction_audit200/shard${shard}.json" \
      --shard-index "$shard" --num-shards 2 --max-samples 200 \
      --timesteps 300 100 20 > "$run_dir/correction_audit200/shard${shard}.log" 2>&1 &
    pids+=("$!")
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" != 0 ]]; then
  echo "correction audit failed; inspect per-arm shard logs" >&2
  exit 1
fi

"$python_bin/python" - <<'PY'
import json
from collections import defaultdict
from pathlib import Path

root = Path('checkpoints/runs/base36_correction_error_focus_20261125')
for arm in ('control', 'treatment'):
    directory = root / arm / 'correction_audit200'
    totals = defaultdict(lambda: defaultdict(float))
    for shard in range(2):
        payload = json.loads((directory / f'shard{shard}.json').read_text())
        for step, values in payload['timesteps'].items():
            for key, value in values.items():
                totals[step][key] += value
    summary = {}
    for step, row in totals.items():
        pairs = max(row['pairs'], 1)
        summary[step] = {
            **row,
            'support_auc_mean_by_spectrum': row['support_auc_sum'] / max(row['support_auc_count'], 1),
            'base_nll_mean': row['base_nll_sum'] / pairs,
            'guided_nll_mean': row['guided_nll_sum'] / pairs,
            'total_variation_mean': row['tv_sum'] / pairs,
        }
    (directory / 'summary.json').write_text(json.dumps({'protocol': 'same first 200 one-third validation spectra, q(E_t|E_0), four physical GPUs split two per arm', 'timesteps': summary}, indent=2) + '\n')
    print(arm, json.dumps({step: {key: row[key] for key in ('samples', 'changed', 'fixed', 'harmed', 'guided_wrong', 'guided_nll_mean', 'total_variation_mean')} for step, row in summary.items()}))
PY
