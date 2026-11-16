#!/usr/bin/env bash
set -euo pipefail

# script adapted from MIST repo: https://github.com/samgoldman97/mist/blob/main_v2/data_processing/canopus_train/00_download_canopus_data.sh

# Original data link
#SVM_URL="https://bio.informatik.uni-jena.de/wp/wp-content/uploads/2020/08/svm_training_data.zip"

export_link="https://zenodo.org/record/8316682/files/canopus_train_export_v2.tar"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MBGEN_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="${MBGEN_DATA_DIR:-$MBGEN_ROOT/data}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

if [[ -d canopus && -f canopus/labels.tsv ]]; then
    echo "CANOPUS data already exists at $DATA_DIR/canopus; leaving it unchanged"
    exit 0
elif [[ -e canopus ]]; then
    echo "Existing CANOPUS directory is incomplete: $DATA_DIR/canopus" >&2
    exit 1
fi

wget -O canopus_train_export.tar "$export_link"

tar -xf canopus_train_export.tar
mv canopus_train_export canopus
rm -f canopus_train_export.tar

[[ -s canopus/labels.tsv ]] || {
    echo "CANOPUS 解压后缺少 labels.tsv：$DATA_DIR/canopus" >&2
    exit 1
}
