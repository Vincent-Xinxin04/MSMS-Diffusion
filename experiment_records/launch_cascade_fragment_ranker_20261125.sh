#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin/python
stage=checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised
checkpoint="$stage/checkpoint_epoch13.pt"
source_data=checkpoints/runs/base36_ranker_data_20261125/spread_train_data
validation_data='data/Processed data/NIST20_third_subset'
root=checkpoints/runs/cascade_fragment_ranker_20261125
export OMP_NUM_THREADS=1
# Current GPU policy is 0-3. The original run's actual GPU list remains recorded
# in cascade_fragment_ranker_20261125.json for historical provenance.

test -s "$checkpoint"
test -s "$source_data/train_inputs.jsonl.gz"
test -s "$source_data/train_references.json.gz"
mkdir -p "$root"
sha256sum "$checkpoint" "$source_data/train_inputs.jsonl.gz" > "$root/input_checksums.sha256"

"$python_bin" -m src.run_top10_nist20 \
  --stage "$stage" --checkpoint "$checkpoint" \
  --data-dir "$source_data" --output-dir "$root/train_spread1000_100cand32" \
  --gpus 0 1 2 3 --split train --seed 42 \
  --samples-per-input 100 --final-step-attempts 32 --max-samples 1000 --skip-mces
train="$root/train_spread1000_100cand32/train_top100.json"
test -s "$train"

"$python_bin" -m src.run_top10_nist20 \
  --stage "$stage" --checkpoint "$checkpoint" \
  --data-dir "$validation_data" --output-dir "$root/validation876_100cand32" \
  --gpus 0 1 2 3 --split validation --seed 42 \
  --samples-per-input 100 --final-step-attempts 32 --max-samples 876 --skip-mces
validation="$root/validation876_100cand32/validation_top100.json"
test -s "$validation"

mkdir -p "$root/ranker"
"$python_bin" -m src.export_candidate_rank_features \
  --progress "$train.progress.jsonl" --output "$root/ranker/train_examples.jsonl" \
  --expected-spectra 1000 --candidate-budget 100 --portable
"$python_bin" -m src.export_candidate_rank_features \
  --progress "$validation.progress.jsonl" --output "$root/ranker/validation_examples.jsonl" \
  --expected-spectra 876 --candidate-budget 100 --portable
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$python_bin" -m src.fit_candidate_ranker \
  --train "$root/ranker/train_examples.jsonl" \
  --validation "$root/ranker/validation_examples.jsonl" \
  --output-dir "$root/ranker/model"
