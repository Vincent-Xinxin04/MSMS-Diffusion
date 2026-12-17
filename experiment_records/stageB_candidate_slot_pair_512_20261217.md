# Stage B 候选—槽匹配 512-batch 配对复核

日期：2026-12-17  
训练脚本提交：`c7d18ac54d8819ebd306e9975aa4980bb988102c`  
初始化 Stage-3 checkpoint SHA-256：`ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`

## 配对协议

Control 与 treatment 从同一 Stage-3 checkpoint 初始化，seed=42、batch=16，各512训练批次、8,192谱样本、到epoch15/global step6468。两组均启用 `fragment_local_active_loss_weight=0.5`；关系损失、unmatched CE 和 matched-only assignment CE关闭。唯一开关为 `fragment_candidate_slot_matching_enabled=false/true`。Base diffusion 与谱图编码器冻结。两组各40个变化张量均属于 `fragment_relation_encoder`，非碎片参数变化为0。

使用与前一轮128-batch对照相同的固定 validation 随机子集128谱（seed43）、timestep100、noise seed43。每个候选均按同一审计协议评分。此处为局部图质量筛查，不是分子生成实验。

## Validation 结果

| 指标 | Control | 候选—槽匹配 treatment | treatment−control |
|---|---:|---:|---:|
| 候选原子数可被任意槽命中 | 5.13% | 3.72% | -1.41 pp |
| 活性原子集合完整命中 | 0 / 2,905 | 0 / 2,905 | 持平 |
| 活性集合 F1（oracle 槽/映射宏平均） | 0.6975 | 0.6927 | -0.0048 |
| 元素准确率（oracle） | 0.7509 | 0.7512 | +0.0003 |
| 键存在 precision（oracle） | 0.3169 | 0.3165 | -0.0005 |
| 键存在 recall（oracle） | 0.2122 | 0.2067 | -0.0055 |
| 键存在 F1（oracle） | 0.2362 | 0.2325 | -0.0037 |
| 已预测成键条件下键型准确率（oracle） | 0.2057 | 0.2007 | -0.0050 |
| 注释 distinct graph types 被任意槽精确命中 | 0 / 1,097 | 0 / 1,097 | 持平 |
| 预测 distinct graph 得到注释支持 | 0 / 452 | 0 / 447 | 持平 |
| canonical 重复槽对比例 | 42.84% | 47.57% | +4.73 pp |

Oracle 指标按每个注释候选独立选取最佳槽和 mapping，只用于诊断上限。control 与 treatment 的训练总损失定义不同，不能用总损失数值比较。

## 与128-batch筛查的关系

训练从128批增加至512批后，control 的活性 F1 从0.6739升至0.6975，键存在 F1 从0.2185升至0.2362；treatment 的活性 F1 从0.6691升至0.6927，键存在 F1 从0.2287升至0.2325。两臂都随更多训练而改善，候选—槽匹配 treatment 没有超过同训练步数 control，图类型 exact 仍为0。

## 训练资源

Control checkpoint SHA-256 为 `75aeda7ef2cfaa91ea5af1f09f8ad291547cdf0ddaa394a18539915e627c211b9`；treatment 为 `883f2b251911d9ed1245f1b1b7b85b94da5ca86c97959472a22626aa59e0b226f`。训练样本各8,192，峰值分配显存约14.59 GiB，FP32 retry=0、OOM=0。吞吐约20.72和18.52样本/秒，易受共享GPU负载影响。

## 结论

1. 512批复核没有支持把候选—槽匹配作为默认改进。它的 validation 局部图指标略低于相同训练步数 control，完整局部图命中为0。
2. 两组都比各自128批结果进步，说明训练步数影响明显；但当前512批仍是固定子集筛查，不能外推为充分训练结论。
3. 暂不继续堆训练步数、扩大槽数或启动生成评测。下一步应检查损失分项在同一训练 batch 上的贡献与概率校准，尤其是 active、键存在和键型三者，先定位为何各头只部分改善，再提出单因素损失修改。

## 复现文件

- 训练脚本：`run_stageB_candidate_slot_pair_512_20261217.sh`
- Validation 原始输出：`remote_stageB_candidate_slot_pair_512_20261217/validation_control_random128_seed43.json`、`validation_treatment_random128_seed43.json`
- 服务器 checkpoint/log：`checkpoints/decoders/fragments/stage2proj/03stage3/stageB_candidate_slot_{control,treatment}_b16_steps512_e15_20261217/`
