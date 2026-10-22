#!/bin/bash
# =============================================================================
# FEG-Diff 服务器环境一键初始化与验证脚本 (Linux / GPU Server Setup)
# =============================================================================

set -e

echo "=== [1/3] 检查 Python 与 CUDA 环境 ==="
python3 -V || { echo "未找到 python3，请先安装 Python 3.9 ~ 3.11"; exit 1; }
nvidia-smi || echo "警告: 未检测到 nvidia-smi，若在无 GPU 节点请忽略"

echo "=== [2/3] 安装依赖包 ==="
python3 -m pip install --upgrade pip

# 安装 requirements.txt
python3 -m pip install -r requirements.txt

echo "=== [3/3] 验证关键库与 GPU 支持 ==="
python3 -c "
import torch
import rdkit
import numpy as np
import pandas as pd
import omegaconf

print('-----------------------------------------')
print('PyTorch 版本:', torch.__version__)
print('CUDA 可用性:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('当前 GPU:', torch.cuda.get_device_name(0))
    print('GPU 数量:', torch.cuda.device_count())
print('RDKit 版本:', rdkit.__version__)
print('NumPy 版本:', np.__version__)
print('-----------------------------------------')
print('恭喜！环境配置成功，可以开始训练。')
"
