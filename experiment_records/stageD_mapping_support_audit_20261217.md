# Stage D 映射与 support 基线审计

日期：2026-12-17  
审计代码提交：`c7d9f1bf6ff212c29d07f7e43bdced0f2e963717`  
checkpoint：Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
输入：train 与 validation 各按文件顺序取前 512 条注释。每条样本做一次固定 timestep=100 的只读前向，注释没有传入模型。

原始 JSON：[`train_512.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_mapping_support_audit_20261217/train_512.json>)、[`validation_512.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_mapping_support_audit_20261217/validation_512.json>)。服务器输出目录为 `checkpoints/decoders/fragments/stage2proj/03stage3/stageD_mapping_support_audit_20261217/`。

## 主要结果

| 指标 | Train 512 | Validation 512 |
|---|---:|---:|
| 可评分注释映射数 | 15,630 | 16,172 |
| 映射定位 local atom Top-1 | 41.60% | 41.60% |
| 映射定位 local atom Top-4 | 83.56% | 85.46% |
| 平均目标 parent atom 排名 | 2.76 | 2.62 |
| 平均映射未匹配比例 | 29.28% | 29.28% |
| 投影 global bond-presence precision / recall | 14.43% / 49.55% | 14.58% / 49.91% |
| 注释覆盖区 bond-presence precision / recall | 16.86% / 53.51% | 17.25% / 54.89% |
| 注释未覆盖区 bond-presence precision / recall | 8.17% / 35.55% | 8.73% / 35.83% |
| 注释覆盖区 true-bond 上 bond-type accuracy | 46.69% | 48.50% |

confidence quintile 中，validation 的映射置信分箱 bond precision 从低到高约为 11.9%、12.8%、14.4%、15.2%、18.6%；局部 bond-presence confidence 分箱约为 7.9%、9.9%、13.0%、17.8%、24.3%；已有启发式 composite 分箱约为 8.2%、10.7%、14.4%、16.4%、23.2%。排序趋势存在，但高分箱仍有大量假阳性，不能直接当作校准概率或 hard gate。

现有 learned trust scale 在 validation 全部有效边的均值约 1.00485，p50 约 1.00499，p99 约 1.00524；有 support 的边也近乎相同。这一检查点的 trust 输出几乎不随边变化，尚未形成有选择性的来源 gate。

## 解释边界

1. `mapping_localization` 先选择当前峰的最高 `choice × confidence` 槽，再利用注释映射的真实 parent atom 集合做 Hungarian 对齐；Top-1/4 衡量这些目标 parent atom 在该局部行映射分数中的排名。它**不是**无注释条件下的完整映射 exact-match，也没有分解 any-slot 与 selected-slot 的整图命中率。
2. `mapping_collision_mass_mean` 接近零，是现有 capacity projection 后的 excess mass。它不能证明模型预测了正确的一对一 assignment。29.28% 的 unmatched fraction 更能说明当前有相当部分 active mass 未到达 parent graph。
3. 投影存在指标把 `1-exp(-edge_support) >= 0.5` 作为正边判定。注释未覆盖区指真分子原子对不在任何保留注释映射的覆盖集合内。模型仍在这些位置形成不少 support，且 precision 较低，说明累计 support 不能等同可信度。
4. train/validation 结果接近，支持问题不是单一 split 的异常。该固定 timestep 审计仍不能代表完整采样轨迹中的修正收益。

## 阶段 D 决定

已有 capacity-constrained 与 Sinkhorn 映射方向的 64 谱生成筛查没有 exact 增益，因此不把“更硬的一对一约束”直接当作下一步答案。阶段 D 下一步先补齐**映射层面的直接诊断**，至少分别统计 any-slot 与 selected-slot 的完整 parent-atom set P/R/F1、整组 exact、重复 parent assignment、unmatched、映射熵，并按候选结构与映射来源分层。随后在 train 上比较候选条件映射损失、显式 unmatched 监督和整组方案边缘化，保留高质量多个整组假设的概率分布；validation 只作一次预登记检查。

本次 1,024 条审计约耗时 35 分钟，主要为逐谱图前向及候选映射统计；GPU 未 OOM。为避免后续审计拖慢生成实验，新的映射算法筛查先用固定 128 条 train/validation 子集验证接口与方向，确认有信号后再扩大。**没有运行 876 条分子生成**；这次是映射诊断，不能作为推理速度基准。

## 后续定义更正（2026-12-17）

本报告中的“平均映射未匹配比例 29.28%”采用旧实现的 `1 - selected top-k mapping mass`。该量包含明确 dustbin、容量投影移除和 top-k 剪枝，不能解释为显式 unmatched 比例。后续已增加单独质量分解，并在 train/validation 各128谱上复核。新审计 explicit unmatched 为13.14%/15.91%，total unassigned 为26.93%/29.06%。由于样本数不同，这些值用于澄清指标定义，不是旧512谱结果的精确重算。完整定义、support结果和限制见 [`stageD_tristate_support_reaudit_20261217.md`](</F:/github/MSMS Diffusion/experiment_records/stageD_tristate_support_reaudit_20261217.md>)。
