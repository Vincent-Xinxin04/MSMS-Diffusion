#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/fye374/LDX/MSMS-Diffusion

python_bin=/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python
checkpoint=checkpoints/decoder/base36_fragment_projected_pairs_matched_20261204/training/seed42/cascade_supervised/last_epoch.pt
config=checkpoints/decoder/base36_fragment_projected_pairs_matched_20261204/training/seed42/cascade_supervised/run_config.yaml
annotations='data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz'
run_dir=${RUN_DIR:-checkpoints/decoder/base36_fragment_projected_pairs_matched_20261204/validation/correction_audit_seed43}

test -s "$checkpoint"
test -s "$config"
test -s "$annotations"
test ! -e "$run_dir/run_manifest.json"
mkdir -p "$run_dir"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

"$python_bin" - "$run_dir" "$checkpoint" "$config" "$annotations" <<'PY'
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

run_dir, checkpoint, config, annotations = map(Path, sys.argv[1:])
def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
manifest = {
    'experiment': 'base36_fragment_correction_teacher_forced_seed43',
    'status': 'running',
    'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'checkpoint': str(checkpoint),
    'checkpoint_sha256': sha(checkpoint),
    'config': str(config),
    'config_sha256': sha(config),
    'annotations': str(annotations),
    'annotations_sha256': sha(annotations),
    'split': 'validation',
    'max_samples': 876,
    'shards': 2,
    'physical_gpus': [0, 1],
    'timesteps': [300, 100, 20],
    'python_executable': sys.executable,
    'python_version': sys.version,
    'python_user_site_disabled': True,
    'python_packages': {
        name: importlib.metadata.version(name)
        for name in ('numpy', 'scipy', 'sympy', 'mpmath', 'torch')
    },
    'protocol': 'Teacher-forced noisy parent graphs. Validation structures construct E_t and are used for post-forward scoring only; mappings are not passed as model supervision. No sampling, training, or test labels.',
    'outputs': ['shard0.json', 'shard1.json', 'summary.json'],
    'launcher': 'experiment_records/launch_fragment_correction_audit_seed43.sh',
}
(run_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY

CUDA_VISIBLE_DEVICES=0 "$python_bin" -m src.audit_fragment_correction \
  --config "$config" --checkpoint "$checkpoint" --annotations "$annotations" \
  --output "$run_dir/shard0.json" --shard-index 0 --num-shards 2 \
  --max-samples 876 --timesteps 300 100 20 >/dev/null 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES=1 "$python_bin" -m src.audit_fragment_correction \
  --config "$config" --checkpoint "$checkpoint" --annotations "$annotations" \
  --output "$run_dir/shard1.json" --shard-index 1 --num-shards 2 \
  --max-samples 876 --timesteps 300 100 20 >/dev/null 2>&1 &
pid1=$!

status0=0
status1=0
wait "$pid0" || status0=$?
wait "$pid1" || status1=$?
if [[ "$status0" != 0 || "$status1" != 0 ]]; then
  "$python_bin" - "$run_dir/run_manifest.json" "$status0" "$status1" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text())
d.update(status='failed', shard_exit_codes=[int(sys.argv[2]), int(sys.argv[3])])
p.write_text(json.dumps(d, indent=2) + '\n')
PY
  exit 1
fi

"$python_bin" - "$run_dir" <<'PY'
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

run_dir = Path(sys.argv[1])
shards = [json.loads((run_dir / f'shard{i}.json').read_text()) for i in range(2)]
timesteps = [str(step) for step in (300, 100, 20)]
rows = [row for shard in shards for row in shard.get('per_spectrum', [])]
expected = {(index, int(step)) for index in range(876) for step in timesteps}
observed = {(int(row['input_index']), int(row['timestep'])) for row in rows}
if len(rows) != len(expected) or observed != expected:
    raise ValueError(f'incomplete/duplicated per-spectrum audit: {len(rows)} rows')

def bootstrap_mean_ci(values, seed):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(10000, len(values)))
    means = values[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]

summary = {'protocol': shards[0]['protocol'], 'checkpoint': shards[0]['checkpoint'],
           'samples': 876, 'shards': 2, 'timesteps': {}}
for step in timesteps:
    group = sorted((r for r in rows if int(r['timestep']) == int(step)),
                   key=lambda r: int(r['input_index']))
    pairs = sum(int(r['pairs']) for r in group)
    total = {key: sum(float(r[key]) for r in group) for key in (
        'pairs', 'true_bonds', 'base_wrong', 'guided_wrong', 'changed', 'fixed',
        'harmed', 'base_false_negative', 'supported_false_negative',
        'changed_on_supported_pair', 'changed_on_unsupported_pair')}
    base_nll_sum = sum(float(r['base_nll_mean']) * int(r['pairs']) for r in group)
    guided_nll_sum = sum(float(r['guided_nll_mean']) * int(r['pairs']) for r in group)
    tv_sum = sum(float(r['tv_mean']) * int(r['pairs']) for r in group)
    auc_values = [float(r['support_auc']) for r in group if r['support_auc'] is not None]
    fixed_minus_harmed = [int(r['fixed']) - int(r['harmed']) for r in group]
    per_spectrum_nll_gain = [float(r['base_nll_mean']) - float(r['guided_nll_mean']) for r in group]
    summary['timesteps'][step] = {
        **total,
        'base_wrong_rate': total['base_wrong'] / max(pairs, 1),
        'guided_wrong_rate': total['guided_wrong'] / max(pairs, 1),
        'fix_minus_harm_total': total['fixed'] - total['harmed'],
        'mean_fix_minus_harm_per_spectrum': sum(fixed_minus_harmed) / len(group),
        'fix_minus_harm_per_spectrum_bootstrap_95_ci': bootstrap_mean_ci(fixed_minus_harmed, 4200 + int(step)),
        'base_nll_mean_per_pair': base_nll_sum / max(pairs, 1),
        'guided_nll_mean_per_pair': guided_nll_sum / max(pairs, 1),
        'base_minus_guided_nll_mean_per_pair': (base_nll_sum - guided_nll_sum) / max(pairs, 1),
        'base_minus_guided_nll_mean_per_spectrum': sum(per_spectrum_nll_gain) / len(group),
        'base_minus_guided_nll_per_spectrum_bootstrap_95_ci': bootstrap_mean_ci(per_spectrum_nll_gain, 5200 + int(step)),
        'total_variation_mean_per_pair': tv_sum / max(pairs, 1),
        'support_auc_mean_by_spectrum': sum(auc_values) / len(auc_values) if auc_values else None,
        'support_auc_mean_bootstrap_95_ci': bootstrap_mean_ci(auc_values, 6200 + int(step)),
        'support_auc_spectra': len(auc_values),
    }
summary_path = run_dir / 'summary.json'
fd, temp_name = tempfile.mkstemp(dir=run_dir, prefix='summary.', suffix='.tmp')
with os.fdopen(fd, 'w') as stream:
    json.dump(summary, stream, indent=2)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())
os.replace(temp_name, summary_path)

manifest_path = run_dir / 'run_manifest.json'
manifest = json.loads(manifest_path.read_text())
digest = hashlib.sha256(summary_path.read_bytes()).hexdigest()
manifest.update(status='complete', summary='summary.json', summary_sha256=digest)
manifest['per_spectrum_rows'] = len(rows)
fd, temp_name = tempfile.mkstemp(dir=run_dir, prefix='run_manifest.', suffix='.tmp')
with os.fdopen(fd, 'w') as stream:
    json.dump(manifest, stream, indent=2)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())
os.replace(temp_name, manifest_path)
print(json.dumps({step: {key: summary['timesteps'][step][key] for key in (
    'samples', 'fixed', 'harmed', 'fix_minus_harm_total',
    'base_minus_guided_nll_mean_per_pair', 'support_auc_mean_by_spectrum',
    'fix_minus_harm_per_spectrum_bootstrap_95_ci')}
    for step in timesteps}, indent=2))
PY
