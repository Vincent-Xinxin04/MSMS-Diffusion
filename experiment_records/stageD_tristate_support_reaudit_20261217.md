# Stage D 三态 support 与映射质量分解复核

日期：2026-12-17  
代码提交：`543d84a`  
checkpoint：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
协议：train 与 validation 各按文件顺序前128谱，固定 seed=42、timestep=100，只读前向。注释只用于前向后的评估，没有输入模型。没有训练或采样生成。

原始服务器输出保存在 `experiment_records/remote_stageD_tri_state_reaudit_20261217/`，本地副本为 [`train_128.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_tri_state_reaudit_20261217/train_128.json>) 和 [`validation_128.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_tri_state_reaudit_20261217/validation_128.json>)。

## 指标定义修订

旧 `mapping_unmatched_fraction` 实际按 `1 - selected_mapping_mass` 计算。因此它把显式 dustbin、容量竞争移除和 top-k 截断混在一起。旧512谱审计中约29.28%的值不能解释为显式 unmapped atom 比例。

本次分别统计：

- `mapping_dustbin_probability`：partial-Sinkhorn 分配到 unmatched 目的地的质量。
- `mapping_capacity_removed_probability`：容量约束投影从全候选映射质量中移除的质量。
- `mapping_topk_pruned_probability`：容量投影后存在、但未保留在 mapping top-k 候选中的质量。
- `mapping_unmatched_fraction`：dustbin 加容量移除，作为显式 unmatched 的操作性指标。
- `mapping_unassigned_fraction`：所选 top-k 之外的全部质量。逐局部原子满足 `unassigned = dustbin + capacity_removed + topk_pruned`，数值误差范围内成立。

该定义是当前映射输出的质量核算，并不等价于注释意义上的原子映射错误率。映射概率没有校准成真实匹配概率。

## 主要结果

| 指标 | Train 128 | Validation 128 |
|---|---:|---:|
| 可评分注释映射数 | 4,787 | 3,760 |
| explicit unmatched fraction | 13.14% | 15.91% |
| total unassigned fraction | 26.93% | 29.06% |
| global projected bond precision / recall | 14.27% / 46.93% | 15.28% / 53.32% |
| 注释覆盖区 bond precision | 16.23% | 18.09% |
| 注释未覆盖区 bond precision | 9.23% | 9.13% |
| 全部有效原子对的 coverage mass P50 / P90 | 0.394 / 6.055 | 0.447 / 6.881 |
| 全部有效原子对的 raw no-bond mass 均值 | 1.172 | 1.270 |
| learned trust scale 均值 | 1.0049 | 1.0049 |

正键 precision 的阈值与之前审计一致。覆盖区和未覆盖区统计沿用评估脚本根据保留注释映射定义的划分。`edge_negative_support` 是局部 no-bond 概率经映射质量加权后的原始诊断量；unsigned 模式下它没有加入 correction 的 `edge_evidence`，因此这次没有改变默认修正行为。

## 解释与阶段决定

1. 旧约29.3%的量接近此次总 unassigned，而非 explicit unmatched。由于本次样本数为128、旧审计为512，不能将此次均值当作旧512谱精确重算结果。旧报告和阶段计划已追加定义更正。
2. `edge_coverage_support` 能区分被候选映射覆盖的位置和未覆盖位置，但它是累计投影质量，P90/P99较高且可能超过1，不是概率或校准置信度。
3. raw no-bond support 现可审计，但默认 correction 未启用负证据。若之后要用于修正，需要先训练和验证证据可靠性，不能直接把当前质量当成负标签强度。
4. 来源可靠性仍不足以进入 Stage E：候选 margin 几乎固定在0.0158附近，cross-peak consistency 的 P50约0.984，learned trust scale几乎为常数。新接口解决了质量定义和可追溯性问题，没有证明上游证据已可靠。
5. 这次是 Stage D 的接口和旧模型质量复核，不是完整 assignment，也没有完成整组映射后验、冲突分解或新 B/C/D 联合训练。Stage D 保持未验收。没有运行64或876谱生成。

代码验证：服务器 conda 环境的语法编译、support 质量分解测试、实际 projection trace 对齐测试、joint mapping guidance 有限值测试、审计脚本测试均通过。完整 structured-diffusion 测试共43项，4项失败、1项错误。失败/错误为 `test_cascade_starts_at_base_and_keeps_base_frozen`、`test_evidence_fusion_preserves_zero_initialized_base`、`test_precursor_supervision_gate_only_removes_precursor_labels`、`test_projected_edge_mass_uses_reversed_parent_endpoints`、`test_local_bond_loss_cannot_escape_by_predicting_no_bond`，与改动前基线记录的同5项一致；这些既有问题尚未解决。本次新加的质量分解测试通过，不能据此声称全套测试通过。
