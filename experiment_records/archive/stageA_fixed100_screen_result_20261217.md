# 阶段 A 固定 100 候选筛查结果

日期：2026-12-17

## 目的与范围

检查 Base36 与已有 Stage-3 碎片分支在同一批 validation 谱图上的候选池与排序表现，并在扩大运行规模前测量实际推理时间。本次只运行 64 条谱图，每谱 100 个候选。复用已完成的 Stage-3 64 谱结果，只补跑 Base36。未运行 876 谱全量实验，也未使用 test 数据。

## 固定协议

- Base36 checkpoint：`checkpoints/decoders/base36/checkpoint_epoch36.pt`
- Stage-3 checkpoint：`checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt`
- 输入与参考：NIST20 third-subset validation，前 64 条输入，Base36 与 Stage-3 顺序一致
- seed 43，common random numbers，100 个候选/谱，终点最多 32 次尝试
- connected filter 开启，bond-presence logit bias 为 0，跳过 MCES
- Base36 使用 `torch.inference_mode`
- Base36 运行时间为 2026-12-17 12:32:28 至 13:19:35，墙钟时间约 47 分钟

## 结果

| 指标 | Base36 | 现有 Stage-3 | 配对变化 |
|---|---:|---:|---:|
| Exact candidate-pool hit | 8/64（12.5%） | 8/64（12.5%） | 净变化 0，命中谱图集合相同 |
| Top-1 exact | 0/64 | 0/64 | 净变化 0 |
| Top-5 exact | 3/64（4.69%） | 3/64（4.69%） | 净变化 0 |
| Top-10 exact | 5/64（7.81%） | 5/64（7.81%） | 净变化 0 |

Top-k 内个别命中发生排序互换。Top-5 中 Base36 新增 input 36、失去 input 59。Top-10 中 Base36 新增 input 32、失去 input 59。候选池命中谱图相同，因此这一轮没有显示碎片分支带来新的 exact 分子覆盖，也没有显示 Base36 的整体覆盖提高。

Base36 的 sample-level validity 为 0.6175，formula match 为 0.3233，逐谱 Formula Consistency 为 0.94375。已有 Stage-3 汇总的 Formula Consistency 为 0.95。该差异不改变本轮 exact hit 的结论。

Base36 报告的 `Inference Time` 为 43.75 秒/谱，墙钟时间约 47 分钟。64 谱的速度结果受服务器上共享 GPU 约 98–100% 利用率影响。2026-12-12 的 `no_grad` 与 `inference_mode` 对照中位数加速约 2.16%，候选与其他指标完全相同。此次前 16 谱又与此前 `no_grad` smoke 的 1600 个候选逐项一致，包括 SMILES、raw SMILES、分子式和 ranking score。现有证据支持结果一致，但没有大幅推理加速。

## 决策

**当前不扩展到 876 谱，也不补跑剩余 validation 谱。** 64 谱筛查没有显示 exact pool 或 Top-k 的净收益，而扩大规模的运行成本高。后续优先按分阶段计划改进碎片证据的选择、映射和修正方式。等新的 treatment 有明确假设和小样本机制诊断收益后，再考虑扩大到更大的 validation 子集。该决定只针对当前 Base36 与旧 Stage-3 的固定 100 候选比较，不代表后续方法无需正式 validation。

若按本次约 43.75 秒/谱粗略线性外推，单个 876 谱、每谱 100 候选的 Base36 arm 约需 10.7 小时。GPU 共享负载可能使时间更长。此估算未包含其他模型臂与指标计算。

## 文件与完整性

服务器运行目录：

`checkpoints/decoders/fragments/stage2proj/03stage3/fixed100_base36_vs_stage3_64_20261217/`

本地保留的候选输出与运行清单位于 `experiment_records/remote_stageA_trace_20261217/`。Base36 候选输出 SHA256 为 `156151a18ae40438153fa84b9e17c6f65eb26c0d2d2d93b5958c8700ec2d6e17`，Stage-3 复用输出 SHA256 为 `da39e380559fb8e9d1fa1f09085fba4f25716086726e8221c10331dfbd651882`。运行协议与 checkpoint、输入文件校验信息见 `base36_64_manifest.txt`。代码提交为 `36ff343`，文档决策更新提交为 `6c456cb`。

复现配对指标时，对逐谱候选 SMILES 使用 RDKit canonical isomeric SMILES 比较，并按保存的 ranking score 计算 Top-k。候选池命中也与 Stage-3 已保存的 64 谱汇总相符。
