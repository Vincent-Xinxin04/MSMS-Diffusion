# 显式 unmatched 监督的映射质量对照

日期：2026-12-17  
代码版本：`55b647b`  
固定协议：旧 Stage-3 起点；train 与 validation 各取固定顺序前128谱；timestep=100、seed=42；每划分 4,149 / 3,334 个可评分峰—候选组；selected slot 按 `choice × confidence` 选择。比较旧 Stage-3 checkpoint、此前 B/C 单步 smoke checkpoint，以及启用 unmatched CE 的 B/C/D 单步 smoke checkpoint。

## 同一离线 unmatched score=0 下的 selected-slot 结果

| 划分 | Checkpoint | Atom-set precision | Recall | F1 | Exact set | 独立 top-1 重复 parent 比例 | 注入 unmatched 比例 |
|---|---|---:|---:|---:|---:|---:|---:|
| Train 128 | 旧 Stage-3 | 0.64809 | 0.89467 | 0.73435 | 6/4,149 (0.145%) | 30.80% | 9.66% |
| Train 128 | B/C 单步对照 | 0.65068 | 0.87130 | 0.72872 | 5/4,149 (0.121%) | 29.73% | 7.32% |
| Train 128 | B/C/D unmatched 单步 | 0.64775 | 0.90541 | 0.73752 | 6/4,149 (0.145%) | 31.31% | 10.96% |
| Validation 128 | 旧 Stage-3 | 0.64934 | 0.94939 | 0.75705 | 1/3,334 (0.030%) | 32.88% | 13.19% |
| Validation 128 | B/C 单步对照 | 0.65269 | 0.93374 | 0.75554 | 1/3,334 (0.030%) | 31.83% | 10.44% |
| Validation 128 | B/C/D unmatched 单步 | 0.64667 | 0.95291 | 0.75574 | 2/3,334 (0.060%) | 33.41% | 14.65% |

相对同一 B/C 单步对照，unmatched 监督在 train 的 F1 增加0.88个百分点、exact多1组，recall增加3.41个百分点而 precision下降0.29个百分点；validation F1只增加0.02个百分点、exact多1组，recall增加1.92个百分点而 precision下降0.60个百分点。train 与 validation 的 unmatched 比例分别提高3.64和4.21个百分点；独立 top-1 重复率也略升。相对旧 Stage-3，train F1略增、validation F1略降。

## 解释与限制

1. 方向符合预期：loss 让部分局部节点更愿意弃配，召回小幅增加，同时 precision 略降。
2. 这只是一次 optimizer update，B/C treatment 也同时开启；虽使用相同初始化和单批训练设定，但不足以识别长训收益或分子级效果。新增 exact 只有1个候选组，无法作为稳定收益证据。
3. 本审计的 score=0 是离线整组 assignment 对原始 mapping scores 使用的固定 unmatched 分数。它没有直接评估模型 partial-Sinkhorn 的逐行 dustbin 概率校准，因此不能据此认定 dustbin CE 学准了概率。
4. 本轮不晋级该方法到正式训练，不开展64/876谱生成。下一步给审计器补充基于训练 assignment logits / 推理 dustbin probability 的可靠性统计和候选级映射标签对齐，再在预登记 train 指标、validation 复核后决定是否进入 B/C/D/E 联合 treatment。

## 原生 partial-Sinkhorn dustbin 校准与整组映射

扩展后的审计器直接记录 partial-Sinkhorn dustbin probability，并用与训练标签相同的 score + log(activity) Hungarian 对齐构造 selected-slot matched/null 标签。train 128 的选中候选映射行中，null 标签比例为51.85%，B/C 对照的 dustbin 概率均值仅1.20%，B/C/D 单步 treatment 为1.87%。validation null 标签比例56.22%，dustbin 均值从1.89%增至2.75%。在固定偏置0下，candidate-balanced dustbin Brier 从 B/C 对照的0.4821/0.4725 降为 B/C/D 的0.4725/0.4617，仍然很差。说明新增监督方向合理，但一步训练远未校准。

按 train candidate-balanced Brier 选择偏置时，预登记网格 `0/2/4/6/8/10/12` 的 train balanced Brier 依次为0.4725/0.4317/0.3528/0.2513/0.1617/0.1095/0.1175，选择10。validation bias=10 的 balanced Brier 为0.1129，校准误差明显降低。然而将偏置10用于原生 injective partial-Sinkhorn MAP 后，selected-slot atom-set 质量恶化：

| 划分 | Checkpoint / 偏置 | precision | recall | F1 | exact set |
|---|---|---:|---:|---:|---:|
| Train 128 | B/C，bias 0 | 0.65013 | 0.87069 | 0.72816 | 5/4,149 (0.121%) |
| Train 128 | B/C/D unmatched，bias 0 | 0.64775 | 0.90518 | 0.73743 | 6/4,149 (0.145%) |
| Train 128 | B/C/D unmatched，bias 10 | 0.66128 | 0.60425 | 0.61526 | 1/4,149 (0.024%) |
| Validation 128 | B/C，bias 0 | 0.65187 | 0.93210 | 0.75441 | 1/3,334 (0.030%) |
| Validation 128 | B/C/D unmatched，bias 0 | 0.64577 | 0.95128 | 0.75460 | 3/3,334 (0.090%) |
| Validation 128 | B/C/D unmatched，bias 10 | 0.65650 | 0.64314 | 0.63667 | 0/3,334 (0%) |

这里的原生整组 MAP 从相同 partial-Sinkhorn 最终行 logits 重放列容量 dual，再用 Hungarian 在 parent atom 和 private unmatched 之间做一对一分配。bias 10 验证了概率校准目标与候选映射 exact 目标会冲突，不能只按 Brier 校准 dustbin 再作为硬弃配依据。当前不把 bias10设为默认。bias0 下 B/C/D 对比 B/C 的 train F1增加0.93个百分点、validation增加0.02个百分点，exact分别多1组和2组；precision略降、recall提高。这个同一 one-update 处理对照只有弱方向信号，不能作为正式增益结论。

新增 `partial_sinkhorn_argmax` 的逐行阈值决策作为诊断，F1低于 injective global MAP；不将该逐行阈值决策用作生产映射。审计器复现 dual 的单元测试通过。新增校准报告、native global map 结果及对应原始 JSON 均在本目录和 `remote_stageD_unmatched_audit_20261217/`。GPU 审计结束后回到81,154 MiB free、1 MiB used、0% utilization，没有 OOM。

## 当前决定与下一项改进

显式 unmatched CE 可保留为 Stage D 的训练候选，但需用足够训练步数和严格 B/C 同配置、同 seed 对照验证。不能用 bias10获得的校准改善宣称 mapping 改善。下一步优先做有完整训练曲线的匹配 treatment，联合观察 candidate-balanced dustbin Brier、selected-slot native global-map precision/recall/F1/exact、unmatched 数、重复 assignment 和来源冲突。只有 validation 的 exact/F1 有稳定收益，才把映射后验交给 Stage E。bias应固定为0参加这轮训练对照，避免以 validation 选择参数。

服务器原始输出为 `remote_stageD_unmatched_audit_20261217/{base,bc,bcd}_{train,validation}_128.json`。运行前 GPU 可用显存81,154 MiB，完成后1 MiB已用、0%利用率；未发生 OOM。因审计脚本复用 GPU 前向，耗时受共享负载影响，本报告不把墙钟耗时作为算法比较指标。


## 32步配对训练结果

训练从同一个 Stage-3 checkpoint 开始，seed=42、batch=16、32 train batches、epoch15，B/C flags一致，只切换 unmatched CE。两臂都处理512样本并到 global_step 5988。control `L_mapping=1.8609`，treatment `L_mapping=2.4017`。固定同一 train/validation 128谱、timestep=100、bias=0、injective native global MAP 结果如下。

| 划分 | 方案 | Precision | Recall | F1 | Exact | 独立 assignment 重复率 | unmatched fraction | dustbin candidate-balanced Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | control | 0.6543 | 0.8217 | 0.7126 | 3/4,149 | 27.49% | 4.21% | 0.4842 |
| Train | unmatched CE | 0.6551 | 0.7701 | 0.6858 | 5/4,149 | 37.09% | 26.73% | 0.2245 |
| Validation | control | 0.6548 | 0.8877 | 0.7426 | 2/3,334 | 28.57% | 5.69% | 0.4775 |
| Validation | unmatched CE | 0.6564 | 0.7991 | 0.7033 | 3/3,334 | 40.81% | 30.65% | 0.2043 |

结论：unmatched CE 改善了 dustbin 概率校准，却让全局 MAP 更频繁弃配。validation recall下降8.86个百分点，F1下降3.93个百分点；precision只增加0.16个百分点。exact 数量虽由2增至3，分母为3,334，不能抵消总体下降。现有 unmatched CE 不进入 Stage E，配置默认仍关闭。下一步审查标签构造、有效候选/映射权重与 null 行定义，考虑软目标或候选级归一化，再做独立配对验证。

四份远端 JSON 已同步到 `remote_stageD_unmatched_audit_20261217/`。两个审计命令曾分别因未设 `PYTHONPATH` 和将验证文件名误写为 `val_annotation.jsonl.gz` 失败，均未覆盖结果；修正后四份审计完整通过。
