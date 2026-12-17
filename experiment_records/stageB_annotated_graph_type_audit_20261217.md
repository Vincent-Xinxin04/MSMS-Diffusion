# Stage B 注释图类型与槽位重复审计

日期：2026-12-17  
审计代码：`9fafbde`  旧 Stage-3 checkpoint SHA-256：`ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`

## 问题与协议

此前槽位审计报告了预测四槽之间约43%–45%的 canonical 图重复，但未对照每峰标签中经原子编号置换不变后有多少种不同的注释局部图。本轮在旧 Stage-3 checkpoint 上补充该对照。Train 和 validation 分别使用 seed=43 固定随机抽取512谱；扩散 timestep=100，noise seed=43，模型前向不读取注释，注释只用于预测后的评分。没有训练或生成分子。

标签图由每个保留候选 occurrence 的母体原子集合及母体图诱导子图构造，再用 RDKit canonical SMILES 去除原子编号差异。同峰不同 occurrence 若化学图同构只计作一种图类型。预测槽图用相同 canonicalization。审计限定在当前保留候选和32局部节点容量内。

## 结果

| 指标 | Train | Validation |
|---|---:|---:|
| 固定谱数 | 512 | 512 |
| 有候选标注峰 | 4,163 | 4,083 |
| 保留候选 occurrence | 13,533 | 13,702 |
| 注释中的 distinct graph types | 6,437 | 5,696 |
| 任意预测槽命中的 distinct annotated graph types | 0 | 0 |
| 注释图类型召回 | 0 / 6,437 | 0 / 5,696 |
| 预测 distinct slot graph types | 1,899 | 1,741 |
| 预测图类型被注释支持 | 0 | 0 |
| 可比较槽对中的重复图对 | 1,742 / 4,072 = 42.78% | 1,746 / 3,882 = 44.98% |
| 重复槽对得到注释图支持 | 0 | 0 |

每峰注释图类型数分布见原始 JSON。许多峰有超过一种有效局部图类型，故四槽重复不能简单解释为标注只提供了单一结构；但这也不意味着所有四槽必须不同，因为部分峰的候选图类型数少于四。

## 结论与边界

1. 在这个旧 checkpoint 上，局部图预测与保留的注释图类型没有 canonical exact 命中。重复槽不是当前主要问题的充分解释，局部图本身的活性、元素和键预测均需训练后验证。
2. 代码核对确认，候选—槽匹配路径先将同一候选的多个 occurrence mapping 聚合为候选级图损失，再对不同候选和四槽做注入式匹配。因此“每个 occurrence 被分配到独立槽”的推测不成立。
3. 结果只适用于旧 Stage-3 checkpoint。它没有使用新 B 阶段候选—槽训练得到的 checkpoint，不证明新损失无效，也不证明训练后的碎片分支能提高生成准确率。
4. exact canonical 命中依赖当前 parent-induced graph 与局部预测图的编码方式。虽然前一轮完整图审计同样为零，仍应以同一审计器比较配对训练前后，并同时报告活性集合 F1、元素准确率、键存在 P/R/F1，防止单一 exact 指标掩盖部分改善。

## 决策

不改 Base diffusion、谱图编码器或主流程，也不因槽重复直接增加槽数。下一项为固定 Stage-3 初始化、seed、batch 和训练步数的 B 阶段配对训练，仅切换候选—槽注入式匹配；使用固定 train/validation 子集比较注释图类型 recall、图完整性及拆分构件指标。只有局部图质量在 validation 上改善，才继续 D/E 联合处理；本结果不触发 876 谱分子生成。

服务器原始结果：`remote_stageB_slot_graph_type_audit_20261217/train_random512_graph_types_v1.json`、`validation_random512_graph_types_v1.json`。服务器输出位于 `checkpoints/decoders/fragments/stage2proj/03stage3/stageB_slot_audit_20261217/`。
