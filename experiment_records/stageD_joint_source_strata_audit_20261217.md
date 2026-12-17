# Stage D 来源质量联合分层审计

日期：2026-12-17  
审计代码：`dd540c4`  
模型：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
协议：推理只读、不将注释传入模型；timestep 100、seed 42；train 与 validation 顺序前128谱，固定相同分箱。

原始输出位于服务器仓库 `experiment_records/remote_stageD_joint_source_strata_20261217/{train_128,validation_128}.json`。本次是模型前向与投影质量审计，不训练、不采样生成，也不比较 molecule accuracy。

## 分箱方法

仅在旧模型投影为正键的母体边上，按固定分箱交叉统计真实键 precision。横轴有效来源峰数分为 `<0.1`、`0.1–<1`、`1–<3`、`≥3`。第二维分别使用映射置信度、候选槽 top-1/top-2 概率间隔、跨峰一致性，概率阈值为 `<0.25`、`0.25–<0.5`、`0.5–<0.75`、`≥0.75`。每个单元同时报告边汇总 precision 与每谱图等权 precision，降低原子数较多谱图的支配效应。

## 主要结果

| 分层 | Train pooled / 每谱等权 precision | Validation pooled / 每谱等权 precision |
|---|---|---|
| 有效峰数 `1–<3`、映射置信度 `<0.25` | 0.112 / 0.157（n=1,939） | 0.131 / 0.159（n=1,818） |
| 有效峰数 `1–<3`、映射置信度 `0.25–<0.5` | 0.165 / 0.180（n=1,222） | 0.162 / 0.157（n=1,129） |
| 有效峰数 `≥3`、映射置信度 `<0.25` | 0.134 / 0.166（n=2,291） | 0.151 / 0.206（n=2,548） |
| 有效峰数 `≥3`、映射置信度 `0.25–<0.5` | 0.152 / 0.158（n=3,876） | 0.157 / 0.215（n=3,696） |

有效峰数增加并未带来稳定、跨划分一致的提升。映射置信度在 `1–<3` 峰组的 pooled precision 有小幅提升，但按谱图等权结果方向在 validation 略有反转。在 `≥3` 峰组中，train 的等权 precision 从低置信度到中等置信度略降，validation 则略升。因此当前不应将有效峰数或单独 mapping confidence 解释为可靠性概率。

旧模型的 `candidate_margin` 几乎塌缩：all-valid-pair 的 train P50/P90/P99 约为 `0.0158/0.0158/0.0158`，validation 也约为 `0.0158/0.0158/0.0158`。在预测正键区域，候选间隔的所有计数基本落在 `<0.25`，无法用它区分候选冲突程度。`cross_peak_consistency` 同样高度饱和，P50 train/validation 约为 `0.984/0.983`，P90 均超过 `0.999`，其多数预测正键都在 `≥0.75` 桶。

以上是旧 Stage-3 checkpoint 的诊断，不代表 Stage B/C 新训练后的槽选择质量。它说明不能仅在旧模型 gate 上增加输入字段来期待收益。需要先按计划联合训练 B/C/D 使候选槽选择、关系和映射后验有区分能力，然后再用相同固定分箱检查新 checkpoint 的来源校准。

## 阶段决策

- `correction_trust_gate_peak_count_feature_enabled` 保持默认关闭。
- 不做 gate-only 重训，不改 Base diffusion、谱图编码器、残差修正逻辑或采样器。
- Stage D 的来源质量诊断子项完成。本次结果不替代完整映射 assignment、三态 support 来源 trace 等 Stage D 实现交付。
- 下一步回到计划的 B/C/D 联合训练入口前，核对现有实验配置的槽匹配、候选条件关系及 mapping 开关是否按计划启用，并确认 checkpoint 兼容与损失路由。随后再做16谱形状/梯度/显存 smoke，不提前进入64或876条生成。
