#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
train_pid="${1:?expected running train launcher PID}"
train_output=checkpoints/runs/base36_ranker_data_20261125/train_spread1000_100cand32/train_top100.json
while kill -0 "$train_pid" 2>/dev/null; do sleep 30; done
if [[ ! -s "$train_output" ]]; then
  echo "Train candidate generation did not finish; validation will not start" >&2
  exit 1
fi
exec bash experiment_records/launch_base36_ranker_data_20261125.sh validation
