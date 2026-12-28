# FEG-Diff: Fragment-Evidence-Guided Discrete Graph Diffusion for MS/MS Structure Elucidation

基于串联质谱（MS/MS）与分子式的**碎片证据引导离散图扩散模型**，采用严格三阶段解耦架构：

- **Stage 1（全局谱图扩散基准，已锁定）**：4-class Kekulized 离散图扩散 + 纯 GPU `ExtraFeatures` + `GlobalSpectrumEncoder`，在 `NIST20_third_subset` 全量 `test885`（500 步 × 100 抽，纯神经 `0-repair`）上达到 `Pool-100 = 159/885 (17.97%)`、`Top-1 = 3.50%`、`MRR@10 = 0.0608`。
- **Stage 2（局部碎片证据引导扩散）**：
  - **Stage 2A（已锁定 `v13`）**：冻结 Stage 1，训练局部碎片-关系图编码器（`FragmentRelationEncoder`），输出碎片拓扑先验与谱峰存在性/物理中性丢失关系。
  - **Stage 2B（当前迭代 `v20`）**：完全冻结 Stage 1（`L2 drift = 0.000000`）与 Stage 2A，训练纯单路 6 层拷贝初始化 `FragmentGuidedDenoiser`（碎片-原子跨注意力对齐 + `weight_decay=0.0001` + Stage 1 信任域 KL 锚点）。
- **Stage 3（显式碎片投影与局部边修正）**：在锁定 Stage 2 分布上训练母体空间投影 `M` 与关系边修正器（`RelationalEdgeCorrector`），单遍 500 步输出最终结构。

---

## 目录结构

```text
.
├── README.md
├── pyproject.toml                           # 唯一项目配置与依赖清单（pip install -e .）
├── configs/
│   ├── config.yaml                          # 根配置入口
│   ├── defaults/                            # 各模块默认配置（dataset / general / model / sampling / train）
│   └── stages/                              # 核心分阶段训练配置
│       ├── stage0_global_encoder.yaml       # Stage 0 全局谱图编码器预训练
│       ├── stage1_global.yaml               # Stage 1 锁定基准配置
│       ├── stage2a_fragment_encoder.yaml    # Stage 2A 锁定碎片编码器配置
│       └── stage2b_fragment_guided.yaml     # Stage 2B 纯单路碎片引导去噪配置
├── src/
│   ├── train.py                             # 统一多阶段训练入口（DDP / EMA / AMP）
│   ├── sample.py                            # 统一推理与纯神经 0-repair 评测入口（支持分片并行）
│   ├── pretrain_encoder.py                  # Stage 0 全局谱图编码器预训练入口
│   ├── utils.py                             # 配置加载、随机种子与工具函数
│   ├── models/                              # diffusion_model / fragment_relation_encoder / global_spectrum_encoder / graph_transformer / layers
│   ├── diffusion/                           # diffusion_utils / noise_schedule
│   ├── datasets/                            # fegdif_dataset / spectra_dataset / condition_vocab
│   ├── analysis/                            # rdkit_functions
│   ├── metrics/                             # molecular_metrics
│   ├── audit/                               # fragment_correction / fragment_slot_graph / oracle_fragment
│   └── reranker/                            # phys_xattn_verifier / frag_grounding_verifier
├── data_processing/                         # NIST20 划分、子集准备、参考集与 ICICLE 碎片标注
├── scripts/
│   └── eval_test885.sh                      # 双卡 8 分片无损加速 test885 评测脚本
├── experiment_records/
│   └── ablation_summary.md                  # 全版本消融数据与失败归因总账
├── test/                                    # 9 个规范化模块单元测试
└── baseline/                                # 外部基线模型源码（baselines/）与统一复现评测代码（src/）
```

---

## 快速使用

### 1. Stage 2B 训练（双卡 DDP，无损加速 `bs=48`）

```bash
PYTHONNOUSERSITE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node=2 --master_port=29620 -m src.train \
  --config configs/stages/stage2b_fragment_guided.yaml \
  --initialize-from-checkpoint checkpoints/stage2/s2a/ema_best.pt \
  --outdir checkpoints/stage2/s2b_v20 \
  --batch-size 48
```

### 2. 纯神经 `0-repair` 统一协议推理（双卡 8 分片无损加速）

```bash
bash scripts/eval_test885.sh \
  configs/stages/stage2b_fragment_guided.yaml \
  checkpoints/stage2/s2b_v20/ema_best.pt \
  outputs/test885/row2_v20 \
  --fg-alpha 1.0
```

### 3. 运行单元测试

```bash
pytest test/
```

---

## 实验记录

完整消融指标、分桶统计与失败归因见 [experiment_records/ablation_summary.md](experiment_records/ablation_summary.md)。
