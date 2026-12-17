# 来源组合信号的独立验证与修正收益审计

日期：2026-12-17  
模型：旧 Stage-3 `control/last_epoch.pt`，SHA256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`。

## 目的与协议

此前 train/validation 各128谱分层中，`effective_independent_peak_count≥3` 且 `mapping_confidence∈[0.5,0.75)` 的投影正边 precision 较高。为检查其是否只是小样本波动，使用同一旧 checkpoint、timestep100，对 train[0:512]、validation[0:512]做扩展审计，并新增固定 offset 接口，对不重叠 validation[512:876]复核。注释没有输入模型，仅在前向后评估。

随后对 validation[512:876]、同一随机噪声与 t=100 做旧修正器 teacher-forced audit，记录 source stratum 内 Base/guided argmax 改变、纠错、误改和 NLL。没有训练、生成候选分子或更改默认模型路径。

## 投影正边来源 precision

| Split / 固定记录范围 | 来源组边数 | 涉及谱数 | pooled precision | 每谱等权 precision | exact bond-class precision | 全部预测正边覆盖 | 全局投影 precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train[0:512] | 580 | 182 | 23.97% | 25.73% | 16.90% | 1.53% | 14.43% |
| Validation[0:512] | 633 | 188 | 23.85% | 24.33% | 17.38% | 1.66% | 14.58% |
| Validation[512:876] | 301 | 101 | 22.26% | 23.85% | 16.28% | 1.17% | 14.52% |

组合信号在不重叠验证记录中保持了约22%–24%的 pooled precision，高于全局约14.4%–14.6%。验证 holdout 覆盖很少，仅301条投影正边，占该块25,801条预测正边的1.17%。仍有约四分之三的组合组预测为假边，不能做硬约束。映射置信度≥0.75的有效来源太少，未形成可评估区间。

## 当前修正器的条件收益

Validation[512:876]，t=100：

| 区域 | 边数 | 真键数 | Base错误 | 固定 | 误改 | argmax改变 | Base NLL | Guided NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部投影正边 | 25,801 | 3,746 | 408 | 3 | 1 | 4 | 0.053018 | 0.052948 |
| 高映射置信度且多独立峰组 | 301 | 67 | 10 | 0 | 0 | 0 | 0.087008 | 0.086635 |
| 其他投影正边 | 25,500 | 3,679 | 398 | 3 | 1 | 4 | 0.052617 | 0.052550 |

当前旧修正器没有在高来源组产生任何离散纠错。NLL小幅改善不能替代正确结构或分子 exact 指标。整体只改变4条投影支持边，支持之外还有变化，因此总计6次 argmax变化，其中4对2错；本表的投影正边范围只统计其中4条。

## 决策

- `effective_independent_peak_count≥3` 与 `mapping_confidence∈[0.5,0.75)` 可作为 Stage E 有界残差训练中的**软 gate 候选输入**，先与显式 observed-pair mask、Base-correct no-harm 目标共同评估。
- 不把该条件写成推理硬过滤，不直接上调其证据权重，也不把它作为默认设置。其覆盖率低且边precision仍不足。
- D 阶段尚未验收。此审计使用旧 Stage-3 checkpoint，不证明新 B/C/D checkpoint 上依然成立。Stage E 尚未训练，未测完整分子生成 Top-k/pool exact。

脚本与测试：`audit_fragment_evidence_quality.py` 新增 `--skip-samples` 固定偏移；`audit_fragment_correction.py` 新增按来源组合汇总 base/guided纠错与NLL。服务器定向测试4项通过，bash语法和 Python 编译通过。审计前/后GPU free均约81,154 MiB，无OOM。原始JSON：

- `remote_stageD_joint_source_strata_validation_20261217/{train_512,validation_512}.json`
- `remote_stageD_joint_source_strata_holdout_20261217/validation_records_512_875.json`
- `remote_stageE_source_conditioned_audit_20261217/validation_records_512_875_t100.json`
