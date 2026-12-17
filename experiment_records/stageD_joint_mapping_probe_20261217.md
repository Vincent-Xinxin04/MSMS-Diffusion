# Stage D 完整映射诊断探针

日期：2026-12-17  
代码提交：`8af7988a5051d3a838e0156a81c21326b237335b`  
初始化检查点：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
样本：train 与 validation 各按文件顺序前 128 条；每条在 timestep 100 做一次 annotation-blind 前向。注释只在前向完成后用于评价。

原始输出：[`train_128.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_joint_mapping_probe_20261217/train_128.json>)、[`validation_128.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_joint_mapping_probe_20261217/validation_128.json>)。运行脚本为 `experiment_records/run_stageD_joint_mapping_probe_20261217.sh`。

## 为什么加这个探针

此前 mapping localization 先用注释真 atom set 对局部节点做 Hungarian 对齐，不能回答模型在没有目标 atom set 时能否把一个完整碎片映射到母体。新探针直接从每槽 `local_active` 和 parent mapping scores 形成预测 atom set，再与每个候选结构的全部注释映射方案比较。它同时报告模型当前选中槽，以及把任一槽当作上限的结果。

比较两种仅用于诊断的集合解码方式。`independent_top1` 对每个 active local atom 独立选最高 mapping weight，允许 parent atom 重复。`injective_map_with_unmatched` 用 score/temperature 做一对一最大分数 assignment，并给每行一个 unmatched 选项。第二种 assignment 没有复现 partial-Sinkhorn 的迭代列价格，也没有训练，所以结果不是当前生产推理值，更不代表引入该 assignment 后的准确率变化。

## 结果

| Split | 解码方式与槽范围 | 候选组数 | Atom-set precision | Recall | F1 | Exact set |
|---|---|---:|---:|---:|---:|---:|
| Train | Independent top-1，selected slot | 4,149 | 65.84% | 70.71% | 66.61% | 0.048% |
| Train | Independent top-1，any-slot | 4,149 | 66.43% | 71.85% | 67.48% | 0.072% |
| Train | Injective + unmatched，selected slot | 4,149 | 64.81% | 89.47% | 73.44% | 0.145% |
| Train | Injective + unmatched，any-slot | 4,149 | 65.12% | 90.09% | 73.88% | 0.145% |
| Validation | Independent top-1，selected slot | 3,334 | 66.13% | 75.69% | 69.31% | 0.060% |
| Validation | Independent top-1，any-slot | 3,334 | 66.74% | 76.78% | 70.14% | 0.060% |
| Validation | Injective + unmatched，selected slot | 3,334 | 64.93% | 94.94% | 75.71% | 0.030% |
| Validation | Injective + unmatched，any-slot | 3,334 | 65.12% | 95.20% | 75.93% | 0.030% |

Independent selected-slot assignment 的重复 parent atom 比例为 train 30.8%、validation 32.8%。injective probe 在 train/validation 的 unmatched local row 比例为 9.7%/13.2%。selected-slot active row mapping entropy 的归一化均值为 0.439/0.445。

## 结论与限制

1. 一对一全局匹配在这个离线探针中提高 atom-set F1，主要来自 recall 上升；precision 略降，完整 atom-set exact 仍低于 0.15%。这说明消除重复 parent assignment 本身不足以保证整组映射正确。
2. any-slot 与 selected-slot 的差距小。这个子集上，单独把 choice 变尖锐看起来不是映射失败的主要来源，但 128 条不能作为全量结论。
3. injective probe 的 unmatched score 固定等于旧配置的 `mapping_unmatched_bias`（0.0），不是从 train 校准出来的阈值。不能据此把硬 MAP 接入推理；需要在 train 上锁定 unmatched/assignment 规则，再对 validation 做一次确认。
4. 指标按候选结构组计数，每个候选的多个注释映射方案中取最匹配者，允许对称/多种 parent occurrence。它评价的是母体 atom set，不检查被映射子图的键是否正确，也不等同分子 exact。
5. 所以本轮没有改模型权重、Base diffusion、谱图编码器、修正器或生产 mapping assignment。当前结论支持继续完善候选分组的不确定性、unmatched 校准和来源级 support，再考虑训练或推理改法。

## Train-only unmatched score 网格与 validation 确认

按预登记的 `-1, 0, 1` 三个 unmatched score 重复同一批 train/validation 各128谱。这里只用于诊断完整集合 MAP 的拒配阈值，不训练模型。按 train 的 candidate-level exact rate，score 0 略高（0.145%），F1 为73.44%；score -1 的 F1 略高（73.57%），exact为0.121%；score 1 的 F1为73.25%，exact为0.096%。这些差距都很小。

将 train 选出的 score 0 固定后，validation selected-slot F1 为75.71%，exact为0.030%。score -1/1 的 validation exact 也均为0.030%，F1在75.63%至75.71%之间。阈值改变 unmatched 比例（train 9.24%/9.66%/10.40%，validation 12.75%/13.19%/13.88%），但没有带来 validation 整组 exact 的可见变化。

本次阈值网格在两 split 上都计算了预登记的三个值。模型或 production 规则没有按 validation 调整；train 选出的 score 0 仅作为一次 validation 确认。结论是固定 dustbin bias 不是当前整组映射 exact 的主要瓶颈，停止继续扫描这个阈值。原始网格输出在 `experiment_records/remote_stageD_mapping_threshold_sweep_20261217/`。
