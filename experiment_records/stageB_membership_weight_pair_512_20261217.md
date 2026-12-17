# Stage B membership loss 权重配对实验

日期：2026-12-17
代码提交：`2f71ba79b642200fbaff838ab2b64b0a1d8c2187`

## 设计

为检验4-batch梯度审计提出的假设，固定相同 Stage-3 checkpoint、seed42、batch16、512 train batches（8,192样本/臂），候选—槽匹配两组均开启，active loss weight=0.5。唯一变化是 `fragment_membership_loss_weight=1.0` 与 `0.5`。C关系、unmatched CE 和 matched-only assignment CE 均关闭。Base diffusion 和谱图编码器冻结。使用同一固定 validation 128谱做槽图审计，并另用固定顺序 validation 前128谱做整组映射审计。无参数更新发生在验证阶段。

## Validation 局部图指标

| 指标 | membership=1.0 | membership=0.5 | treatment−control |
|---|---:|---:|---:|
| 任意槽活性原子数命中率 | 3.82% | 5.89% | +2.07 pp |
| 活性 F1（oracle） | 0.69316 | 0.69197 | -0.00119 |
| 元素准确率（oracle） | 0.75148 | 0.74738 | -0.00409 |
| 键存在 precision | 0.31860 | 0.32328 | +0.00468 |
| 键存在 recall | 0.20561 | 0.20017 | -0.00545 |
| 键存在 F1 | 0.23168 | 0.22855 | -0.00313 |
| 条件键型准确率 | 0.19948 | 0.19438 | -0.00510 |
| 活性集合完整命中 | 0 / 2,905 | 0 / 2,905 | 持平 |
| 注释 canonical 图类型精确命中 | 0 / 1,097 | 0 / 1,097 | 持平 |

活性数命中率提高没有转化为活性集合 F1 或 exact 改善，可能反映预测活性节点数更接近标签规模，但节点身份/映射仍不够准确。

## 整组映射审计

Validation 顺序前128谱，共3,334候选组。原生 partial-Sinkhorn global MAP：

| 指标 | membership=1.0 | membership=0.5 |
|---|---:|---:|
| selected-slot atom-set precision | 0.65009 | 0.64955 |
| selected-slot atom-set recall | 0.87053 | 0.85360 |
| selected-slot atom-set F1 | 0.73379 | 0.72648 |
| exact assignment | 2 / 3,334 | 2 / 3,334 |
| 独立映射重复率 | 26.60% | 25.85% |
| injective score-0 unmatched fraction | 5.29% | 4.50% |

Treatment 的 unmatched 比例略低，但 mapping recall/F1 也较低，exact 没有增加。这再次说明更低的弃配比例不等于更好映射。

## Train 与资源

两臂训练样本数均8,192、512 batches，峰值分配显存约14.59 GiB，无FP32重试/OOM。原始训练日志中 control `L_total=8.4954`、treatment `7.2330`；目标权重不同，不能直接比较总损失。40个变化张量均属于碎片编码器，非碎片参数变化为0。

## 结论

membership 权重0.5没有形成实质突破：槽图 exact 未增加，active F1和键指标略降，整组 mapping F1从0.73379降至0.72648。它虽然提高了活性原子数规模命中、降低了unmatched率，但不足以抵消身份映射和局部图质量下降。因此不采纳，默认权重恢复1.0。梯度余弦的4-batch探索性发现不能单独指导调权。

当前结果说明，瓶颈不是简单的槽匹配开关或 membership 权重。后续要么进一步定位候选图局部边/原子与 parent mapping 的训练标签耦合，要么在不改变四模块主流程的前提下测试受预算约束的证据重排序/推理期扩展。任何推理期增算力结果必须与候选数、时间、模型访问和验证/测试规则一起披露。暂不扩大生成实验。

## 复现文件

- 训练脚本：`run_stageB_membership_weight_pair_512_20261217.sh`
- 槽图原始 JSON：`remote_stageB_membership_weight_pair_512_20261217/validation_control_random128_seed43.json`、`validation_treatment_random128_seed43.json`
- 映射原始 JSON：`remote_stageB_membership_weight_pair_512_20261217/mapping_control_validation128.json`、`mapping_treatment_validation128.json`
- 服务器 checkpoint/log：`checkpoints/decoders/fragments/stage2proj/03stage3/stageB_membership_weight{1_control,05_treatment}_b16_steps512_e15_20261217/`
