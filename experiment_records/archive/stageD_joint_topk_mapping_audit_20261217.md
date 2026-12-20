# Stage D 整组 top-K 映射审计

日期：2026-12-17  
实现提交：`33c517f`，结果字段修订：`7f9f562`  
模型：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
数据：train/validation 各按文件顺序前128谱，seed=42、timestep=100。模型前向不接收注释，候选映射只用于事后评分。

原始 JSON：[`train_128_topk4.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_joint_topk_audit_20261217/train_128_topk4.json>)、[`validation_128_topk4.json`](</F:/github/MSMS Diffusion/experiment_records/remote_stageD_joint_topk_audit_20261217/validation_128_topk4.json>)。服务器保存位置为 `experiment_records/remote_stageD_joint_topk_audit_20261217/`。

## 方法

在每个峰/槽内，对 active local atoms 与所有 parent atoms 的 query/key 分数，加一个每行独立的 unmatched 目的地，使用 Murty k-best 算法取分数最高的4个**完整一对一映射**。每个映射的分数是所选行列分数之和。将这4个方案的 softmax 权重归一化后，计算候选 atom-set precision/recall/F1/exact 的加权期望。

这是 top-4 集合内的条件权重。所有未返回方案的概率质量未知，因此它不是完整 assignment posterior，也没有校准成真实映射概率。打分只用 unary query/key 和 unmatched score，没有纳入局部键与母体图结构相容性；结果仅用于决定后续算法方向，不接入生成模型。

## 结果

| 指标 | Train 128 | Validation 128 |
|---|---:|---:|
| 可评分峰—候选组 | 4,149 | 3,334 |
| selected-slot MAP atom-set F1 | 0.73435 | 0.75705 |
| selected-slot top-4 加权 atom-set F1 | 0.73448 | 0.75711 |
| selected-slot MAP exact | 0.1446% | 0.0300% |
| selected-slot top-4 加权 exact | 0.1446% | 0.0300% |
| top-4 内第一方案平均权重 | 0.2734 | 0.2742 |
| top-4 内有效假设数 | 3.9730 | 3.9733 |
| 每候选组平均不同 parent atom set 数 | 1.600 | 1.423 |
| any-slot top-4 加权 atom-set F1 | 0.73854 | 0.75929 |

独立 top-1 映射的重复 parent assignment 比例为30.80%/32.83%。injective MAP 将 selected-slot F1 提升至0.7344/0.7571，主要来自 recall 增长；selected-slot exact 仍分别只有6/4,149和1/3,334个候选组。top-4 的期望 atom-set 指标与 MAP 几乎相同，且大部分 top-4 映射落在约1.4至1.6种不同的 parent atom set 上，说明目前多个原子匹配排列常对应相同或相近的集合解释。any-slot oracle 与 selected-slot 的差距也很小。

## 结论与 Stage D 决策

1. 单靠现有 query/key unary 分数枚举多个整组 assignment，没有实质提高候选 atom-set 质量或 exact。不能把“保留多个方案”本身当成有效算法改进。
2. top-4 权重接近均匀只说明当前打分在返回的4个解之间缺少区分，不能解读为合理的不确定性校准。
3. 下一步应按阶段计划，把局部碎片键与母体当前 clean-graph 键概率的相容项加入整组 assignment 能量，再测候选级排名/atom-set exact 和投影来源冲突。需要同时保留未覆盖质量。若相容项仍不能区分真伪映射，就不将该映射用于 correction。
4. 这次完成的是离线审计工具和旧模型筛查，未更改生产映射或 correction 逻辑。Stage D 仍未验收，Stage E 联合训练和64/876谱生成仍未启动。GPU 本次只用于128谱诊断前向。

## 验证

top-K helper 对2×2小矩阵与穷举 assignment 分数顺序逐项一致，覆盖一对一冲突、private dustbin、多行 unmatched 与归一化权重的7项测试通过。服务器 conda 环境的 `pytest` 不可用，测试函数通过 Python 直接载入后逐项执行。
