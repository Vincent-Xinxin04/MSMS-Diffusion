#!/usr/bin/env bash
set -euo pipefail

# script adapted from MIST repo: https://github.com/samgoldman97/mist/blob/main_v2/data_processing/canopus_train/00_download_canopus_data.sh
# This script downloads preprocessed data from the MassSpecGym project
# Original MassSpecGym code/data: https://github.com/pluskal-lab/MassSpecGym

export_link="https://zenodo.org/records/15008938/files/msg_preprocessed.tar.gz"

# mkdir data/
# cd data/

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MBGEN_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="${MBGEN_DATA_DIR:-$MBGEN_ROOT/data}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

msg_complete=true
for path in msg/labels.tsv msg/split.tsv msg/atom_types.txt msg/spec_files msg/subformulae/default_subformulae; do
    if [[ ! -e "$path" ]]; then
        msg_complete=false
        break
    fi
done
if [[ "$msg_complete" == true ]]; then
    echo "MassSpecGym 数据已存在，跳过下载和解压。"
    exit 0
fi

if [[ ! -s msg_preprocessed.tar.gz ]] \
    || ! tar -tzf msg_preprocessed.tar.gz >/dev/null 2>&1; then
    wget -O msg_preprocessed.tar.gz "$export_link"
fi

tar -xzf msg_preprocessed.tar.gz

for path in msg/labels.tsv msg/split.tsv msg/atom_types.txt msg/spec_files msg/subformulae/default_subformulae; do
    [[ -e "$path" ]] || {
        echo "MassSpecGym 解压后缺少 $path。" >&2
        exit 1
    }
done

rm -f msg_preprocessed.tar.gz
