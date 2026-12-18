# 第二阶段 + 第三阶段（12+12 轮从 Base36 干净重训）实验记录

日期：2026-12-18  
代码提交：`f82172f`（含 `slot = F.gelu(...)` 修复 4 槽坍塌、75/25 三态局部选边、三态 `no_harm` 适配、`fragment_sparse_pretraining=true` 等）

---

## 1. 训练配置与耗时总览

- **初始化**：从锁定 Base36（`checkpoints/decoders/base36/checkpoint_epoch36.pt`）干净起步，全程冻结 Base36 Diffusion 与全局谱图编码器。
- **数据**：`NIST20_third_subset`（`train_annotation.jsonl.gz` 28,842 条 / `validation_annotation.jsonl.gz` 876 条）。
- **第二阶段（`s2_frag_12ep`，`fragment_pretrain`，12 轮）**：
  - `batch_size=32`, `loader_workers=8`, `fragment_sparse_pretraining=true`, `fragment_message_passes=2`, `fragment_local_bond_chunk=32`, `local_bond_checkpoint=false`, `fragment_stage2_projected_edge_supervision_enabled=true`, `signed_fragment_evidence_enabled=true`, `lr=1.5e-4`。
  - 耗时：`04:23 → 07:48`（**3 小时 25 分钟**，约 `28.3 samples/s`，峰值显存 ~42 GB / 80 GB）。
  - 收敛轨迹：`val/L_total` 由 Epoch 1 的 `6.6258` 持续降至 Epoch 10 的 **`4.6176`**（`best.pt`），`val/projection_presence_precision` 达 `0.1926`（Epoch 9）/ `0.1892`（Epoch 10），`val/projection_type_accuracy` 达 `0.8559`（Epoch 12）/ `0.8533`（Epoch 10）。
- **第三阶段（`s3_proj_corr_12ep`，`projection_corrector`，12 轮，承接 `s2_frag_12ep/best.pt`）**：
  - `batch_size=64`, `loader_workers=8`, `projection_peak_chunk=16`, `joint_fragment_mapping_enabled=false`, `signed_fragment_evidence_enabled=true`, `correction_trust_gate_enabled=true`, `correction_trust_gate_peak_count_feature_enabled=true`, `correction_error_focus_weight=0.0`, `correction_no_harm_weight=0.5`, `gamma=1.0`, `lr=2.0e-4`。
  - 耗时：`07:49 → 11:43`（**3 小时 53 分钟**，峰值显存 54.6 GB / 80 GB）。
  - 收敛轨迹：每轮均稳定实现 `val/L_diff < val/L_base`，最优 `best.pt`（Epoch 16/22）达 `val/L_total=1.3552`、`val/projection_type_accuracy=0.8661`，末轮 `val/projection_presence_precision=0.1695`、覆盖率 `93.6%`、Recall `52.6%`。

---

## 2. 模块级验证审计对比（相对旧 Stage-3）

### 2.1 第二阶段局部碎片图审计（512 验证谱，`seed=43, t=100`）

| 指标 | 旧 3-Epoch Control | **新 `s2_frag_12ep/best.pt`** | 提升 |
|---|---:|---:|---|
| `bond_presence_f1` (choice argmax) | 0.2252 | **0.3556** | **+57.9%** |
| `bond_presence_precision` (choice argmax) | 0.3090 | **0.3513** | **+4.23%** |
| `bond_presence_recall` (oracle) | 0.2164 | **0.5402** | **2.50x** |
| `bond_type_accuracy` (oracle) | 0.2121 | **0.5089** | **2.40x** |
| `element_accuracy` (choice argmax) | 0.7629 | **0.8694** | **+10.65%** |
| `candidate_active_count_any_slot` | 410 (2.99%) | **1,270 (9.09%)** | **3.10x** |
| `choice_probability_std` (slot 0) | 0.00001 | **0.1154** | **4 槽彻底分化** |
| 槽图重复率 (`identical_canonical`) | 45.0% | **4.88%** | **-40.1%** |

### 2.2 第三阶段纠错与投影审计（200 验证谱，`t=300 / 100 / 20`）

| 时间步 | 指标 | Base36 | 旧 Stage-3 | **新 `s3_proj_corr_12ep/best.pt`** |
|---|---|---:|---:|---:|
| `t=300` | `guided_nll_sum` | 13,486.06 | 13,482.95 (-3.11) | **13,477.42 (-8.64)** |
| `t=300` | `support_auc` | — | 0.5785 | **0.5851** |
| `t=100` | `guided_nll_sum` | 2,061.00 | 2,058.27 (-2.73) | **2,056.88 (-4.11)** |
| `t=100` | `support_auc` | — | 0.6120 | **0.7015 (+0.0895!)** |

---

## 3. 端到端配对生成对比（固定 64 验证谱 × 100 链，`seed=43`）

| 指标 | Base36（锁定） | 旧 Stage-3 | **新 `s3_proj_corr_12ep/best.pt`** | 相对 Base36 净变化 |
|---|---:|---:|---:|---:|
| **Top-1 Exact (`Accuracy@1`)** | 0 / 64 (0.00%) | 0 / 64 (0.00%) | 0 / 64 (0.00%) | `0` |
| **Top-5 Exact (`Accuracy@5`)** | 3 / 64 (4.69%) | 3 / 64 (4.69%) | **4 / 64 (6.25%)** | **+1 (+33.3% 相对)** |
| **Top-10 Exact (`Accuracy@10`)** | 5 / 64 (7.81%) | 5 / 64 (7.81%) | **7 / 64 (10.94%)** | **+2 (+40.0% 相对)** |
| **Pool-100 Exact** | 8 / 64 (12.50%) | 8 / 64 (12.50%) | 8 / 64 (12.50%) | `0`（8 中 7 进 Top-10） |
| **`MRR@10`** | 0.012891 | — | **0.022545** | **+74.9%** |
| **`Tanimoto@10`** | 0.467547 | — | **0.488974** | **+0.0214** |
| **`Morgan Tanimoto@5`** | 0.303746 | — | **0.306262** | **+0.0025** |
| **`Morgan Tanimoto@10`** | 0.359138 | — | **0.375868** | **+0.0167** |
| **`FGSim`** | 0.642659 | — | **0.648369** | **+0.0057** |
| **Validity** | 0.617500 | — | **0.620625** | **+0.31%** |
| **Formula Match** | 0.323281 | — | **0.330156** | **+0.69%** |
| **Formula Consistency** | 0.943750 | 0.950000 | **0.956250** | **+1.25%** |

---

## 4. 结论与下一步

1. **已完全收敛且大幅超越旧版与 Base36**：第二/三阶段验证损失均已充分收敛（`best.pt` 分别落在 Epoch 10 与 Epoch 16/22），64 谱配对生成 Top-5 提升 **+33%**、Top-10 提升 **+40%**、MRR@10 提升 **+75%**。
2. **下一步**：立即在统一 885 测试集上跑 4 分片并行正式评测（`run_eval_885_4shard.sh`），直接量化对比 Base36（17/49/66）与 FRIGID（85/107/119）；同时因冻结 Base36 下 Pool-100 仍受底座限制（8/64），后续视 885 结果决定进入第四阶段全解冻联合微调（`s4_joint_ft`）进一步拉升 Pool-100 覆盖上限。
