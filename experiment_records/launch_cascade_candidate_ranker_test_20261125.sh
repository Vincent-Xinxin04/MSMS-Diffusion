#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin/python
stage=checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised
checkpoint="$stage/checkpoint_epoch13.pt"
root=checkpoints/runs/cascade_candidate_ranker_test_20261125
validation_root=checkpoints/runs/cascade_fragment_ranker_20261125
export OMP_NUM_THREADS=1

test -s "$checkpoint"
test -s "$validation_root/ranker/model/ranker.joblib"
mkdir -p "$root"
sha256sum "$checkpoint" "$validation_root/ranker/model/ranker.joblib" > "$root/input_checksums.sha256"

"$python_bin" -m src.run_top10_nist20 \
  --stage "$stage" --checkpoint "$checkpoint" \
  --data-dir 'data/Processed data/NIST20_third_subset' --output-dir "$root/generation" \
  --gpus 0 1 2 3 --split test --seed 42 \
  --samples-per-input 100 --final-step-attempts 32 --max-samples 885 --skip-mces

"$python_bin" -m src.export_candidate_rank_features \
  --progress "$root/generation/test_top100.json.progress.jsonl" \
  --output "$root/test_examples.jsonl" --expected-spectra 885 \
  --candidate-budget 100 --portable --no-labels

"$python_bin" -m src.apply_candidate_ranker \
  --source-output "$root/generation/test_top100.json" \
  --features "$root/test_examples.jsonl" \
  --ranker-dir "$validation_root/ranker/model" \
  --output "$root/test_top100_ranker.json"
