#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
run_dir=checkpoints/runs/base36_fragment_correction_diagnostic_20261125
source_dir=checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
mkdir -p "$run_dir"
export OMP_NUM_THREADS=1
pids=()
for shard in 0 1 2 3; do
  gpu=$((shard % 2))
  CUDA_VISIBLE_DEVICES="$gpu" "$python_bin/python" -m src.audit_fragment_correction \
    --config "$source_dir/run_config.yaml" \
    --checkpoint "$source_dir/checkpoint_epoch13.pt" \
    --annotations "data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz" \
    --output "$run_dir/shard${shard}.json" --shard-index "$shard" --num-shards 4 \
    --max-samples 200 --timesteps 300 100 20 \
    > "$run_dir/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [[ "$status" != 0 ]]; then
  echo "fragment correction audit failed; inspect shard logs" >&2
  exit 1
fi

"$python_bin/python" - <<'PY'
import json
from collections import defaultdict
from pathlib import Path

directory = Path('checkpoints/runs/base36_fragment_correction_diagnostic_20261125')
totals = defaultdict(lambda: defaultdict(float))
for shard in range(4):
    payload = json.loads((directory / f'shard{shard}.json').read_text())
    for step, metrics in payload['timesteps'].items():
        for key, value in metrics.items():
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
        'base_false_negative_supported_fraction': row['supported_false_negative'] / max(row['base_false_negative'], 1),
    }
(directory / 'summary.json').write_text(json.dumps({'protocol': '200 validation spectra, teacher-forced noisy graphs, four GPU shards; no test labels used', 'timesteps': summary}, indent=2) + '\n')
print(json.dumps({step: {key: row[key] for key in ('samples', 'changed', 'fixed', 'harmed', 'support_auc_mean_by_spectrum', 'total_variation_mean')} for step, row in summary.items()}))
PY
