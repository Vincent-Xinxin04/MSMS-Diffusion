# Stage B 局部损失共享梯度诊断

日期：2026-12-17  
checkpoint：512-batch 候选—槽 treatment，SHA-256 `883f2b251911d9ed1245f1b1b7b85b94da5ca86c97959472a22626aa59e0b26f`

## 方法

在固定 train reservoir（seed43）抽取的4个batch、每批16谱上，使用 timestep100 和固定噪声种子。模型从已训练的512-batch treatment 初始化，启用候选—槽匹配。只对以下共享局部图编码参数计算每个独立损失项的梯度：`slot_query`、`slot_seed`、`local_position`、`local_init`、`local_message`、`local_norm`，共272,896个参数元素。分别计算 component loss 对共享参数的梯度及余弦相似度。没有 optimizer step，模型参数未更新。

诊断开关 `fragment_component_gradients_for_diagnostics` 默认关闭。开启后仅保留单次诊断所需的分项计算图，正常训练仍沿用原先 detach 行为。

## 结果

| 损失对 | 4批平均梯度余弦 | 单批范围 |
|---|---:|---:|
| local active vs parent membership | -0.607 | -0.880 至 +0.115 |
| local active vs bond presence | +0.123 | -0.093 至 +0.272 |
| local active vs conditional bond type | +0.396 | -0.050 至 +0.624 |
| bond presence vs conditional bond type | +0.104 | +0.011 至 +0.176 |
| bond type vs parent membership | -0.471 | -0.526 至 -0.329 |

active 与 membership 在3/4批呈明显负向梯度关系；active 与 bond presence 的梯度关系整体较弱。各批损失值和梯度范数见原始JSON。Atom-type component 梯度为0，因为当前 atom-type loss 权重为0，这与旧默认设置一致。

## 解释边界

梯度余弦只在选定共享参数子集上计算，样本为4个 train batch，不能证明这些损失冲突导致 validation 表现受限，也不能直接推出应该降低 membership 权重。梯度符号会随 batch 变化；active-m membership 第3批甚至为正。因此本结果用于提出可证伪的训练实验，不作为机制定论。

## 下一项验证

使用相同 Stage-3 初始化、seed42、batch16、512批和候选—槽匹配，比较 `fragment_membership_loss_weight=1.0` 与 `0.5`。在同一固定 validation 128谱上检查 active F1、元素准确率、键存在 P/R/F1、键型准确率和完整图类型命中；另报 membership/mapping 质量，避免只优化局部活性却损害映射。如果 treatment 未使 validation 指标改善或产生新的完整图命中，保留默认权重1.0。

## 复现文件

- 代码：`src/audit_fragment_loss_gradients.py`
- 原始输出：`remote_stageB_loss_gradient_audit_20261217/train_treatment512_seed43.json`
- 新开关默认关闭，只影响审计期分项梯度保留。
