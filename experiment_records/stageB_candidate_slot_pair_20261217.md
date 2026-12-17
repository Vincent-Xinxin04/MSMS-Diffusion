# Stage B 候选—槽注入式匹配配对实验

日期：2026-12-17  
代码提交：`a83ea9a4b89a7f9bfb39eb3a4858bcf5962d115b`  
初始化：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`

## 协议

Control 与 treatment 从同一 checkpoint 初始化，seed=42、batch=16、128 train batches（2,048 谱样本/臂）、相同数据顺序和优化器设置。两组均启用 `fragment_local_active_loss_weight=0.5`，关系 C、unmatched CE、matched-only assignment CE 关闭。唯一变化为 `fragment_candidate_slot_matching_enabled=false/true`。Base diffusion 和谱图编码器冻结。两组均完成到 epoch 15 / global step 6084。

效果审计使用相同的 validation 随机子集128谱（sample seed 43）、timestep=100、noise seed=43。审计时注释只用于预测后评估。指标是短程筛查，非正式生成评测。

## Validation 结果

| 指标 | Control | 候选—槽匹配 | 变化 |
|---|---:|---:|---:|
| 候选原子数可被任意槽命中 | 4.78% | 5.13% | +0.34 pp |
| 活性原子集合完整命中 | 15 / 2,905 (0.52%) | 0 / 2,905 | -0.52 pp |
| 活性集合 F1（oracle 槽/映射，候选宏平均） | 0.6739 | 0.6691 | -0.0048 |
| 元素准确率（oracle） | 0.7737 | 0.7708 | -0.0029 |
| 键存在 precision（oracle） | 0.3085 | 0.3008 | -0.0077 |
| 键存在 recall（oracle） | 0.1971 | 0.2119 | +0.0149 |
| 键存在 F1（oracle） | 0.2185 | 0.2287 | +0.0102 |
| 已预测成键条件下键型准确率（oracle） | 0.1922 | 0.2063 | +0.0141 |
| 注释 distinct graph types 被任意槽精确命中 | 0 / 1,097 | 0 / 1,097 | 无变化 |
| 预测 distinct graph 被注释支持 | 0 / 633 | 0 / 660 | 无变化 |
| canonical 重复槽对比例 | 56.32% | 54.71% | -1.61 pp |

Oracle 行指标按每个注释候选单独挑最优槽和 mapping，是乐观诊断值，不代表推理选择。图类型统计按 parent-induced subgraph 的 canonical SMILES 去除原子编号差异。

## 训练和资源

Control 的 train `L_total=3.6381`，treatment 为 `8.4167`；两者目标函数不同，不能比较总损失大小。Treatment `L_mapping=1.8258`，control 为1.8340。两臂均训练2,048样本，峰值分配显存约12.09 GiB，FP32 retry=0、OOM=0。训练 throughput 分别约22.35和19.69样本/秒，可能受共享资源波动影响。

Control checkpoint SHA-256 为 `2d2c3e7f3e3b7fcf97c82c25e3db6136ffbc82847d4b54fca4324e79c3ac2796`，treatment 为 `e91132d9b70b01fe58c2bede1bfda2e13b27192c7d793b5722020d7ab0701286`。与初始化 checkpoint 逐张量比较，两臂各40个张量有变化且全部属于 `fragment_relation_encoder`；Base diffusion、谱图编码器及其他参数均未变化。

## 判断

候选—槽匹配在这次128-batch短程对照中增加了键存在召回和条件键型准确率，但降低了活性 exact、活性 F1、元素准确率与 precision，注释图类型 exact 仍为0。净结果不足以采纳为已验证改进，也不足以判定方法在充分训练后必然无效。当前不把此 treatment checkpoint 送入 Stage D/E，不做分子生成扩容。下一步应先检查局部键存在输出的概率校准、active 与 bond loss 的梯度/损失权重以及候选级训练覆盖，再预登记一个针对性对照；保持 Base 和谱图编码器冻结。

## 复现文件

- 训练脚本：`run_stageB_candidate_slot_pair_20261217.sh`
- validation 原始输出：`remote_stageB_candidate_slot_pair_20261217/validation_control_random128_seed43.json`、`validation_treatment_random128_seed43.json`
- 服务器 checkpoint 与日志：`checkpoints/decoders/fragments/stage2proj/03stage3/stageB_candidate_slot_{control,treatment}_b16_steps128_e15_20261217/`
