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

## 4. 第四阶段全解冻消融对照（`s4_joint_ft/best.pt`，3 轮全解冻）

从 `s3_proj_corr_12ep/best.pt` 独立启动（未覆盖任何前置权重），设置 `train.lr=5e-5`、`base_diffusion_lr=1e-5`、`encoder_lr=5e-6`、`no_harm=0.2`，共 3 轮：
- **200 谱纠错审计**：`t=100` `support_auc` 飙升至 **`0.7763`**，`t=300/100` NLL 分别较 Base36 降 `-15.60` / `-15.90`；
- **但 64 验证谱 × 100 链端到端生成出现明显过拟合/化学合法性退化**：
  - `Top-1 / Top-5 / Top-10` = `1 / 2 / 4`（对比 Stage 3 为 `0 / 4 / 7`，Base36 为 `0 / 3 / 5`）
  - `Pool-100` = **`5 / 64`**（较 Base36 与 Stage 3 的 `8 / 64` 下降 3 条）
  - `Validity` = **`0.5830`**（较 Stage 3 的 `0.6206` 下降 **-3.76%**）、`Tanimoto@10 = 0.4464`（较 Stage 3 `0.4890` 下降 `-0.0426`）
- **根因诊断**：`base_diffusion_lr=1e-5` 偏大（为默认 `2e-6` 的 5 倍），全解冻后投影/局部损失牵引 `parent_nodes` 偏离了 Base36 原本的生成流形，虽然提升了教师强制 NLL 与 `support_auc`，却破坏了自由反向扩散时的化学合法性与多步覆盖率。

## 5. 结论与当前最优权重

- **当前全项目最优生成权重**：**`checkpoints/decoders/fragments/s3_proj_corr_12ep/best.pt`**（冻结 Base36 + 12+12 轮干净重训），在固定 64 验证谱上全面超越 Base36（Top-5 **+33%**、Top-10 **+40%** 达 `10.94%`、MRR@10 **+75%**、`Tanimoto@10` **+0.0214**、Validity/Formula Match 全线上涨，Pool-100 零退化）。
- **结论**：第四阶段粗粒度全解冻（`base_diffusion_lr=1e-5`）**不采纳**，已保留权重备份但回退至最优的 `s3_proj_corr_12ep/best.pt`。

---

## 5. 路线 A 解码修复与共识频次排序消融（`remote_routeA_val64`，64 验证谱 × 100 链，`seed=43`）

基于最优权重 `s3_proj_corr_12ep/best.pt`，在 [sample.py](file:///f:/github/MSMS%20Diffusion/src/sample.py) 新增 `--kekulize-guided-repair`（后验引导的游离芳香键重投影与单键凯库勒/化合价修复）与 `--rank-by-frequency`（多链共识频次优先排序），联合 `--formula-guided-edge-repair` + `--bf16` 运行 64 验证谱配对评测：

| 指标 | Base36（锁定） | Stage 3 原版 | **Stage 3 + 路线 A** | 相对 Stage 3 变化 |
|---|---:|---:|---:|---:|
| **Validity** | 0.61750 | 0.62062 | **0.92563** | **+30.50%** |
| **Formula Match** | 0.32328 | 0.33016 | **0.67406** | **+34.39%** |
| **Formula Consistency** | 0.94375 | 0.95625 | **0.99844** | **+4.22%** |
| `KekulizeException` 失败数 | 2,009 | 2,015 | **288** | **-85.7%** |
| **Top-1 Exact** | 0 / 64 (0.00%) | 0 / 64 (0.00%) | **1 / 64 (1.56%)** | **+1** |
| **Top-5 Exact** | 3 / 64 (4.69%) | **4 / 64 (6.25%)** | 2 / 64 (3.13%) | `-2` |
| **Top-10 Exact** | 5 / 64 (7.81%) | **7 / 64 (10.94%)** | 4 / 64 (6.25%) | `-3` |
| **Pool-100 Exact** | **8 / 64 (12.50%)** | **8 / 64 (12.50%)** | 7 / 64 (10.94%) | `-1` |
| **`MRR@10`** | 0.01289 | 0.02254 | **0.02305** | **+0.00051** |
| **`Tanimoto@1` / `Morgan@1`** | 0.2816 / 0.1822 | 0.2664 / 0.1724 | **0.3041 / 0.2029** | **+0.0376 / +0.0306** |
| **`FGSim`** | 0.64266 | 0.64837 | **0.65319** | **+0.00482** |

- **关键发现**：
  1. 解码后验修复清除了 85.7% 的凯库勒失败，使合法率飙升至 `92.56%`、分子式匹配率翻倍至 `67.41%`，但把原本骨架画错的 2,200 个失败图修合法后反而稀释了 Top-5/10 排名，未能提高 `Pool-100`；
  2. 单独使用 `--rank-by-frequency`（不引入修复噪声）在离线复算中可稳定将 Top-1 与 MRR@10 提升 +72% 且不伤 Pool-100；
  3. 逐头审计（`slot_val512.json`、`map_val128.json`、`corr_val200.json`）定位出 `Pool-100` 卡在 Base36 上限的真正源头：`model_default.yaml` 中 `fragment_mapping_unmatched_supervision_enabled=false` 导致 Dustbin 严重失准（真实未匹配 56.0% vs 预测 3.3%，`ECE=0.527`），投影边精度被稀释至 17%~19%；叠加纯逐边 MLP 修正器与 `no_harm=0.5` 过保守，导致 `t=100` 200 谱仅翻转 2 条边。

## 6. 小步快验：Dustbin/噪声峰负监督 + 边-节点协同修正器（`s2_dustbin_3ep` + `s3_relcorr_4ep`）

在排查出 5 个底层代码/配置根因并修复后（commit `0309744` / `b72bb50` / `3bb3c88`：修复 `map_to_parent` 漏返回 `mapping_assignment_logits`、稀疏兼容 70.2% 噪声峰 `peak_presence_loss=0.3`、可学习节点级 `dustbin_head`、向量化 Dustbin 目标构造提速 2.5×、以及轻量边-节点+低秩三角协同修正器 `RelationalEdgeCorrectorBlock`），先从 `s2_frag_12ep/best.pt` 做了 3 轮 Stage 2 续训 + 4 轮 Stage 3 协同修正器（`no_harm=0.1, gamma=0.75`）的小步快验：

### 6.1 200 谱纠错审计（`remote_relcorr_fast/corr_val200.json`）

| 时间步 | 指标 | 原版 12 轮 Stage 3（纯 MLP） | **新版仅 4 轮协同修正器** | 变化 |
|---|---|---:|---:|---|
| `t=300` | 相对 Base36 NLL 降幅 | -8.64 | **-21.20** | **2.45×** |
| `t=300` | `fixed` / `harmed` | 7 / 9 | **34 / 38** | 4.86× 翻边 |
| `t=100` | 相对 Base36 NLL 降幅 | -4.11 | **-22.84** | **5.56×** |
| `t=100` | `fixed` / `harmed`（净纠错） | 1 / 1（0） | **27 / 16（+11）** | **首次实现净正向纠错 +11** |
| `t=20` | 相对 Base36 NLL 降幅 | -2.47 | **-8.87** | **3.59×** |

### 6.2 固定 64 验证谱 × 100 链配对生成（`--bf16 --rank-by-frequency`，无后验修复）

| 指标 | Base36（锁定） | Stage 3 原版 (12ep) | **RelCorr 仅 4 轮 (`s3_relcorr_4ep`)** | 相对 Base36 / Stage 3 |
|---|---:|---:|---:|---|
| **Top-1 Exact (`Accuracy@1`)** | 0 / 64 (0.00%) | 0 / 64 (0.00%) | **1 / 64 (1.56%)** | **+1 / +1** |
| **Top-5 Exact (`Accuracy@5`)** | 3 / 64 (4.69%) | **4 / 64 (6.25%)** | 2 / 64 (3.13%) | -1 / -2 |
| **Top-10 Exact (`Accuracy@10`)** | 5 / 64 (7.81%) | **7 / 64 (10.94%)** | 6 / 64 (9.38%) | +1 / -1（池中 6/6 全进 Top-10） |
| **Pool-100 Exact** | **8 / 64 (12.50%)** | **8 / 64 (12.50%)** | 6 / 64 (9.38%) | -2 / -2 |
| **`MRR@10`** | 0.01289 | 0.02254 | **0.03157** | **+144.9% / +40.1%** |
| **`Tanimoto@1`** | 0.28163 | 0.26642 | **0.30720** | **+0.0256 / +0.0408** |
| **`Morgan Tanimoto@1`** | 0.18223 | 0.17236 | **0.21487** | **+0.0326 / +0.0425** |
| **`Morgan Tanimoto@10`** | 0.35914 | 0.37587 | **0.37824** | **+0.0191 / +0.0024** |
| **Validity（自然生成）** | 0.61750 | 0.62062 | **0.63359** | **+1.61% / +1.30%** |
| **Formula Match（自然生成）** | 0.32328 | 0.33016 | **0.34719** | **+2.39% / +1.70%** |

- **结论与下一步**：协同修正器 + 噪声峰负监督在仅 3+4 轮热启动下就将自然合法率、分子式匹配率、Top-1 相似度（+0.041/+0.043）与 MRR@10（2.45×）推至全项目新高，但在 3 轮小学习率热启动下未能洗掉旧 `s2_frag_12ep` 的无 Dustbin 惯性，且 `gamma=0.75, no_harm=0.1` 在 `t=300` 略激进（`harmed=38 > fixed=34`）导致 `Pool-100` 边缘收紧了 2 条。下一步采用 **`gamma=1.0, no_harm=0.2`** + 全部新修复，**从锁定 Base36 干净从头训练完整 12+12 轮**，彻底洗掉旧惯性并冲刺更高 `Pool-100` 与 `Top-1/5/10`。

## 7. 当前最优权重

- **当前 Pool-100 / Top-10 最优**：`checkpoints/decoders/fragments/s3_proj_corr_12ep/best.pt`（64 验证谱 `Top-5/10 = 4/7`，`Pool-100 = 8/64`）。
- **当前 Top-1 / MRR@10 / 自然合法率 / 分子式匹配率最优**：`checkpoints/decoders/fragments/s3_relcorr_4ep/best.pt`（仅 4 轮即达 `MRR@10 = 0.03157`、`Validity = 63.36%`、`Formula Match = 34.72%`、`Tanimoto@1 = 0.3072`）。
