# Stage D 有效支持峰数诊断

日期：2026-12-17  
代码提交：`35bce02`（服务器执行时）  
模型：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
协议：推理只读审计，不把注释传入模型；timestep 100、seed 42、train 与 validation 各取顺序前 16 条。

原始 JSON 保存在服务器仓库的 `experiment_records/remote_stageD_effective_peak_support_20261217/{train_16,validation_16}.json`。这不是训练、生成或 accuracy 对比实验。

## 指标定义

对每个母体原子对，先将同一谱图内的峰槽映射质量相加，再把单个峰的质量截断到 `[0, 1]`，最后跨峰累加。指标 `edge_independent_peak_count` 因而是分数型有效来源峰数。同一峰的多个槽不被当成多条独立峰来源，弱映射只贡献部分质量。它仍然只是来源数量代理，不是正确率或校准概率。

## 分布与精度分箱

| Split | 有效母体边对数 | 旧饱和 coverage mean / P50 / P90 / P99 | 有效峰数 mean / P50 / P90 / P99 |
|---|---:|---|---|
| Train | 4,608 | 0.828 / 0.993 / 1.000 / 1.000 | 0.882 / 0.203 / 2.258 / 9.895 |
| Validation | 3,157 | 0.894 / 1.000 / 1.000 / 1.000 | 3.330 / 0.984 / 10.030 / 23.178 |

在“预测为正键”的边中，按有效峰数分为五个等频组，报告真键 precision：

| Split | 从低到高有效峰数的平均值 | 对应真键 precision |
|---|---|---|
| Train | 1.782, 2.355, 3.163, 4.502, 10.252 | 0.147, 0.132, 0.117, 0.117, 0.148 |
| Validation | 2.051, 3.245, 5.208, 8.613, 17.179 | 0.154, 0.107, 0.125, 0.144, 0.181 |

validation 最高组 precision 较高，但 train 呈非单调变化，两个 split 的小样本结果也不足以区分信号与波动。旧 coverage 在两组中几乎饱和，新增指标保留了分布动态范围；现有数据不证明有效峰数越大，边就越可信。不得据此直接启用 gate 特征或把峰数作为硬约束。

## 测试基线

服务器运行 `PYTHONPATH=. python test/test_structured_diffusion.py`。当前版本运行 40 项，其中 4 项失败、1 项错误。将完整测试在改动前提交 `6e42000` 的独立 worktree 重跑，原有 39 项中出现完全相同的 4 项失败、1 项错误：`test_cascade_starts_at_base_and_keeps_base_frozen`、`test_evidence_fusion_preserves_zero_initialized_base`、`test_precursor_supervision_gate_only_removes_precursor_labels`、`test_projected_edge_mass_uses_reversed_parent_endpoints` 以及 `test_local_bond_loss_cannot_escape_by_predicting_no_bond`。这些基线问题未由本次改动引入，仍需单独修复。新增有效峰数去重测试和旧 trust-gate checkpoint 扩列等价测试在当前版本单独通过，语法检查通过。

## 阶段决策

本次完成 Stage D 的一个来源质量诊断点，不进入 Stage E 联合训练。保持 `correction_trust_gate_peak_count_feature_enabled: false`。下一步应在训练集上分析有效峰数与错误/正确边、映射熵、候选冲突的联合关系，按谱图分组统计并在 validation 复核；只有来源质量在独立谱图上表现出稳定区分力后，才考虑将该特征接入现有 gate。Base diffusion、谱图编码器、残差修正主流程和推理采样设置均未改变。
