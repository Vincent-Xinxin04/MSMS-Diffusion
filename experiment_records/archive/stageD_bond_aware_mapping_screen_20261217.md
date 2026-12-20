# Stage D 局部键相容的整组映射筛查

日期：2026-12-17  
审计代码提交：`28763d7`、`4e619fa`  
模型：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
train：固定顺序前128谱、seed=42、timestep=100，共4,149个可评分峰—候选组。模型前向不接收注释，候选只在输出后评分。

原始数据为 [coarse 权重 train JSON](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_bond_aware_audit_20261217/train_128_beam16.json>)、[较小权重 train JSON](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_bond_aware_audit_20261217/train_128_beam16_lowweights.json>)、[同 beam 的零权重 train 控制](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_bond_aware_audit_20261217/train_128_beam16_control0.json>) 和 [4谱 validation smoke](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_bond_aware_audit_20261217/validation_bond_aware_smoke4_optimized.json>)。服务器副本位于 `experiment_records/remote_stageD_bond_aware_audit_20261217/`。

## 诊断方法

离线 beam 对 active local atom 顺序逐行分配 parent atom 或 private unmatched。总分由映射头 unary 分数和局部键预测/Base diffusion clean-graph 键分布的 pairwise log-overlap 组成。局部原子对的兼容项按可能 partner 数归一化。每行候选限制为 unary top-8，beam width=16，保留 top-4 整组方案。方案权重只在 beam 返回的4个假设内 softmax 归一化，不是完整 posterior。该算法只用于离线筛查，没有进入推理或修正器。

在看结果前固定 coarse 权重网格 `0.25/0.5/1.0`。coarse 网格都低于 exact unary Murty top-4 后，再在 train 上补测更小权重 `0.025/0.05/0.1`。为分离 beam 截断和 pairwise 项的影响，还测了相同 beam/candidate 限制下的权重0控制。

## Train 128 结果

| 方法 | Atom-set precision | Recall | F1 | Exact |
|---|---:|---:|---:|---:|
| 完整 unary Murty top-4 条件期望 | 0.64818 | 0.89489 | 0.73448 | 6/4,149 = 0.1446% |
| beam16/top-8，权重0 | 0.65028 | 0.87116 | 0.72744 | 1/4,149 = 0.0241% |
| 相容权重0.025 | 0.65024 | 0.87106 | 0.72736 | 1/4,149 = 0.0241% |
| 相容权重0.05 | 0.65029 | 0.87110 | 0.72742 | 1/4,149 = 0.0241% |
| 相容权重0.1 | 0.65031 | 0.87112 | 0.72745 | 1/4,149 = 0.0241% |
| 相容权重0.25 | 0.65030 | 0.87107 | 0.72742 | 1/4,149 = 0.0241% |
| 相容权重0.5 | 0.65033 | 0.87122 | 0.72748 | 1/4,149 = 0.0241% |
| 相容权重1.0 | 0.65045 | 0.87142 | 0.72768 | 1/4,149 = 0.0241% |

同 beam 的权重0基线比完整 unary Murty top-4 低约0.70 F1百分点，exact 从6例降至1例。主要差异来自 top-8 候选和 beam16 的近似搜索截断，因此不能把 beam 结果直接与 Murty 结果的全部差距归因于局部键相容项。

在同 beam 控制内，pairwise 权重从0到1仅让 F1 从0.72744升至0.72768，exact没有增加。更小权重没有带来可见改善。该旧 Stage-3 checkpoint 上，这个 pairwise 项没有足够证据支持进入 validation 或生产映射。

## Validation smoke 与资源

在 train 网格之前做过一次4谱 exploratory smoke。权重0.5 的 selected-slot top-4 F1 为0.79637，4谱 unary 条件 top-4 为0.79470，两者 exact 均为0。该结果不作为算法选择依据，也没有进行正式 validation 网格。

128谱 coarse 网格和 small-weight 网格各耗时约180秒，beam0控制耗时68秒。运行时 GPU 显存约2.2 GiB，期间未 OOM。主要成本在 CPU beam。所有审计均只做固定 timestep 前向，不训练、不生成分子。

## 决定

1. 不将当前 beam 或局部键 pairwise compatibility 接入生产映射/修正器。它没有在同 beam train 对照上带来可测量的 exact 改善，approximate beam 本身也损失 unary Murty 的映射质量。
2. 不跑正式 validation 权重网格。train 筛查没有达到预登记的继续条件，validation smoke 仅4谱且 exact 为0。
3. 当前 D 阶段仍需解决训练得到的整组映射和来源冲突。若后续在 B/C/D 联合模型上重测，应先改善或精确化 assignment 搜索，再报告 any-slot/selected-slot、完整 atom-set exact、来源覆盖及冲突；不能只报加权 F1。

服务器 conda 环境的 SciPy 曾被 `~/.local` 下 NumPy 2.2.6 覆盖，需在诊断命令中设置 `PYTHONNOUSERSITE=1`，使用 conda 内 NumPy 1.23.0 / SciPy 1.9.3。8项映射审计单测在隔离用户 site-packages 后通过。
