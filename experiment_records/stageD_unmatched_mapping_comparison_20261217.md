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

服务器原始输出为 `remote_stageD_unmatched_audit_20261217/{base,bc,bcd}_{train,validation}_128.json`。运行前 GPU 可用显存81,154 MiB，完成后1 MiB已用、0%利用率；未发生 OOM。因审计脚本复用 GPU 前向，耗时受共享负载影响，本报告不把墙钟耗时作为算法比较指标。
