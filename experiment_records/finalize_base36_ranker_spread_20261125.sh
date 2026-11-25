#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
validation_pid="${1:?expected validation queue PID}"
root=checkpoints/runs/base36_ranker_data_20261125
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
while kill -0 "$validation_pid" 2>/dev/null; do sleep 30; done
train="$root/train_spread1000_100cand32/train_top100.json"
validation="$root/validation876_100cand32/validation_top100.json"
test -s "$train"
test -s "$validation"
mkdir -p "$root/ranker"
"$python_bin/python" -m src.export_candidate_rank_features \
  --progress "$train.progress.jsonl" --output "$root/ranker/train_examples.jsonl" \
  --expected-spectra 1000 --candidate-budget 100 --portable
"$python_bin/python" -m src.export_candidate_rank_features \
  --progress "$validation.progress.jsonl" --output "$root/ranker/validation_examples.jsonl" \
  --expected-spectra 876 --candidate-budget 100 --portable
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$python_bin/python" -m src.fit_candidate_ranker \
  --train "$root/ranker/train_examples.jsonl" \
  --validation "$root/ranker/validation_examples.jsonl" \
  --output-dir "$root/ranker/model"
