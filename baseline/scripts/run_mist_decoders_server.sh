#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL_NAME="${1:-all}"
case "$MODEL_NAME" in
  all|"MIST+Neuraldecipher"|"MIST+MolForge"|"MIST+MSNovelist") ;;
  *)
    echo "未知模型：$MODEL_NAME。可选值：all、MIST+Neuraldecipher、MIST+MolForge、MIST+MSNovelist。" >&2
    exit 2
    ;;
esac

GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
if [[ ! "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "GPU_IDS 请用逗号分隔 GPU 索引，例如 0 或 0,1,2,3。" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "此启动脚本用于 Linux 训练服务器。" >&2
  exit 2
fi

if [[ -z "${CONDA_EXE:-}" ]] && ! command -v conda >/dev/null 2>&1; then
  for candidate in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/conda/bin/conda; do
    if [[ -x "$candidate" ]]; then
      export PATH="$(dirname "$candidate"):$PATH"
      export CONDA_EXE="$candidate"
      break
    fi
  done
fi
if [[ -n "${CONDA_EXE:-}" ]]; then
  export PATH="$(dirname "$CONDA_EXE"):$PATH"
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "未找到 Conda。请先加载或安装 Conda，再重新运行。" >&2
  exit 2
fi

BOOTSTRAP_PYTHON="${PYTHON:-$(command -v python3 || command -v python || true)}"
if [[ -z "$BOOTSTRAP_PYTHON" ]]; then
  echo "准备 Conda 环境需要 Python 3.10 或更新版本。" >&2
  exit 2
fi

SDF="$ROOT/data/Raw data/NIST20 Data/hr_msms_nist.SDF"
MSP="$ROOT/data/Raw data/NIST20 Data/hr_msms_nist.MSP"
if [[ ! -s "$SDF" ]]; then
  echo "找不到 NIST20 SDF：$SDF" >&2
  exit 2
fi
SPLITS="$ROOT/data/Processed data/NIST20_json_split_seed42"
PREPARED="$ROOT/data/Processed data/NIST20_reproduction"
NEEDS_RAW_MSP=0
for file in "$SPLITS/train.json" "$SPLITS/validation.json" "$SPLITS/test.json" \
            "$PREPARED/model_input.jsonl" "$PREPARED/ground_truth.jsonl"; do
  if [[ ! -s "$file" ]]; then
    NEEDS_RAW_MSP=1
  fi
done
if [[ "$NEEDS_RAW_MSP" == 1 && ! -s "$MSP" ]]; then
  echo "NIST20 划分或统一输入不完整，且缺少 MSP：$MSP" >&2
  exit 2
fi

LOG_DIR="$ROOT/data/Results/NIST20_baselines/logs"
mkdir -p "$LOG_DIR"
RUN_LOG="$LOG_DIR/mist_decoders_server_$(date +%Y%m%d_%H%M%S).log"
export MS2MOL_FULL_LOG=1
exec > >(tee -a "$RUN_LOG" | awk '
  /Traceback \(most recent call last\):/ {
    traceback = 1
    print
    fflush()
    next
  }
  traceback {
    print
    fflush()
    if ($0 ~ /^[[:alpha:]_][[:alnum:]_.]*(Error|Exception|Interrupt|Exit|Failure|Fault):/) traceback = 0
    next
  }
  /epoch [0-9]+\/[0-9]+:|训练进度：|训练准备进度：|开始推理：|推理进度：|评测进度：|NIST20 SDF 扫描：|CDDD 编码进度：/ {
    print
    fflush()
    next
  }
  /(^|[[:space:]])(ERROR|Error|FATAL|RuntimeError|ValueError|TypeError|AssertionError|ImportError|ModuleNotFoundError|FileNotFoundError|KeyError|IndexError|CalledProcessError|CUDA error|out of memory|NCCL.*error)(:|[[:space:]])|returned non-zero|Killed|错误：|失败：/ {
    print
    fflush()
  }
') 2>&1
echo "项目目录：$ROOT"
echo "运行日志：$RUN_LOG"
echo "运行模型：$MODEL_NAME"
echo "使用 GPU 索引：$GPU_IDS"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
fi
echo "正在准备 FRIGID/MIST 与 CDDD 环境；首次运行会安装依赖并下载预训练资源。"

PREFIX_FILE="$(mktemp "${TMPDIR:-/tmp}/mist-frigid-prefix.XXXXXX")"
CDDD_PREFIX_FILE="$(mktemp "${TMPDIR:-/tmp}/mist-cddd-prefix.XXXXXX")"
trap 'rm -f "$PREFIX_FILE" "$CDDD_PREFIX_FILE"' EXIT
"$BOOTSTRAP_PYTHON" "$ROOT/src/reproduction/prepare_mist_server_runtime.py" \
  --prefix-file "$PREFIX_FILE" \
  --cddd-prefix-file "$CDDD_PREFIX_FILE"
if [[ ! -s "$PREFIX_FILE" ]]; then
  echo "运行环境准备结束，但未得到 Conda 环境路径。" >&2
  exit 2
fi
if [[ ! -s "$CDDD_PREFIX_FILE" ]]; then
  echo "运行环境准备结束，但未得到 CDDD 环境路径。" >&2
  exit 2
fi
FRIGID_PREFIX="$(cat "$PREFIX_FILE")"
CDDD_PREFIX="$(cat "$CDDD_PREFIX_FILE")"
if [[ ! -x "$FRIGID_PREFIX/bin/python" ]]; then
  echo "FRIGID Python 环境路径无效：$FRIGID_PREFIX" >&2
  exit 2
fi
if [[ ! -x "$CDDD_PREFIX/bin/python" ]]; then
  echo "CDDD Python 环境路径无效：$CDDD_PREFIX" >&2
  exit 2
fi

export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.2}"
export CDDD_CONDA_PREFIX="$CDDD_PREFIX"
echo "FRIGID 环境：$FRIGID_PREFIX"
echo "CDDD 环境：$CDDD_PREFIX"
echo "开始使用 NIST20 train 训练所选 MIST decoder。"
echo "训练 batch 分布到所选 GPU；指纹导出和候选解码使用列表中的第一张 GPU。"
MODEL_ARGS=()
if [[ "$MODEL_NAME" == "all" ]]; then
  MODEL_ARGS+=(
    --model "MIST+Neuraldecipher"
    --model "MIST+MolForge"
    --model "MIST+MSNovelist"
  )
else
  MODEL_ARGS+=(--model "$MODEL_NAME")
fi
conda run --prefix "$FRIGID_PREFIX" --no-capture-output python -X utf8 \
  "$ROOT/src/reproduction/run_reproduction.py" \
  "${MODEL_ARGS[@]}" \
  --all --seeds 42

echo "所选 MIST decoder 已完成。结果目录：$ROOT/data/Results/NIST20_baselines"
