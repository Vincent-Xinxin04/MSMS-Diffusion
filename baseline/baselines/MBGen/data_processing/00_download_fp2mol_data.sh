#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MBGEN_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="${MBGEN_DATA_DIR:-$MBGEN_ROOT/data}"
RAW_DIR="$DATA_DIR/fp2mol/raw"
mkdir -p "$RAW_DIR"
cd "$RAW_DIR"

zip_is_valid() {
    python - "$1" <<'PY'
import sys
import zipfile

raise SystemExit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)
PY
}

extract_zip() {
    python - "$1" "$2" <<'PY'
from pathlib import Path
import sys
import zipfile

archive = Path(sys.argv[1])
destination = Path(sys.argv[2]).resolve()
destination.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(archive) as source:
    for member in source.infolist():
        target = (destination / member.filename).resolve()
        if target != destination and destination not in target.parents:
            raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
    source.extractall(destination)
PY
}

valid_hmdb_sdf() {
    [[ -s structures.sdf ]] && grep -q '^> <SMILES>' structures.sdf
}

materialize_hmdb_sdf() {
    local sdf_path
    extract_zip structures.zip "$RAW_DIR"
    sdf_path="$(find . -type f -iname structures.sdf -print -quit)"
    if [[ -n "$sdf_path" && "$sdf_path" != "./structures.sdf" ]]; then
        cp "$sdf_path" structures.sdf
    fi
}

if ! valid_hmdb_sdf; then
    if [[ -s structures.zip ]] && zip_is_valid structures.zip; then
        materialize_hmdb_sdf || true
    fi
fi

if ! valid_hmdb_sdf; then
    rm -f structures.zip
    echo "下载 HMDB 官方 SDF 压缩包……" >&2
    if wget -O structures.zip https://hmdb.ca/system/downloads/current/structures.zip \
        && zip_is_valid structures.zip; then
        materialize_hmdb_sdf || true
    else
        rm -f structures.zip
    fi
fi

if ! valid_hmdb_sdf; then
    echo "HMDB 官方地址不可用或压缩包不含 structures.sdf，改用带校验值的 HMDB SDF 镜像。" >&2
    wget -O structures.sdf \
        'https://zenodo.org/records/15650014/files/structures.sdf?download=1'
    echo 'e36a2d72c6f863c8047a6067ef2117ef  structures.sdf' | md5sum -c -
fi

if ! valid_hmdb_sdf; then
    echo "HMDB structures.sdf 缺失或没有 SMILES 字段：$RAW_DIR/structures.sdf" >&2
    exit 1
fi

dsstox_complete=true
for index in {1..13}; do
    if [[ ! -s "DSSToxDump${index}.xlsx" ]]; then
        dsstox_complete=false
        break
    fi
done
if [[ "$dsstox_complete" != true ]]; then
    if [[ ! -s blob ]] || ! zip_is_valid blob; then
        wget -O blob \
            https://clowder.edap-cluster.com/api/files/6616d8d7e4b063812d70fc95/blob
    fi
    extract_zip blob "$RAW_DIR"
    for index in {1..13}; do
        [[ -s "DSSToxDump${index}.xlsx" ]] || {
            echo "DSSTox 数据缺少 DSSToxDump${index}.xlsx，检查 blob 压缩包。" >&2
            exit 1
        }
    done
else
    echo "DSSTox 文件已存在，跳过下载。" >&2
fi

if [[ ! -s coconut_csv-03-2025.csv ]]; then
    if [[ ! -s coconut_csv-03-2025.zip ]] \
        || ! zip_is_valid coconut_csv-03-2025.zip; then
        wget -O coconut_csv-03-2025.zip \
            https://coconut.s3.uni-jena.de/prod/downloads/2025-03/coconut_csv-03-2025.zip
    fi
    extract_zip coconut_csv-03-2025.zip "$RAW_DIR"
fi
[[ -s coconut_csv-03-2025.csv ]] || {
    echo "COCONUT 数据解压后缺少 coconut_csv-03-2025.csv。" >&2
    exit 1
}

if [[ ! -s moses.csv ]]; then
    wget -O moses.csv \
        https://media.githubusercontent.com/media/molecularsets/moses/master/data/dataset_v1.csv
fi
