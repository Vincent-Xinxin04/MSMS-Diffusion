SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MBGEN_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="${MBGEN_DATA_DIR:-$MBGEN_ROOT/data}"

for dataset in hmdb dss coconut moses canopus msg combined; do
    mkdir -p "$DATA_DIR/fp2mol/$dataset/preprocessed" \
             "$DATA_DIR/fp2mol/$dataset/processed" \
             "$DATA_DIR/fp2mol/$dataset/stats"
done

python "$SCRIPT_DIR/build_fp2mol_datasets.py"
