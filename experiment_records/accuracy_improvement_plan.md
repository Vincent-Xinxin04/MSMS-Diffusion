# Base24 准确率提升实验计划

日期：2026-11-21  
状态：计划中；本文件不启动训练或采样。

## 目标与当前基准

当前 Base24 使用 NIST20 三分之一训练子集，`global_only`、non-Kekulé 图表示、Base valence projection 开启；训练 24 epochs，冻结预训练谱图编码器。测试推理固定为每谱图 100 个候选、末步最多尝试 32 次。

在 885 条测试谱图上，Base24 的 Accuracy@1/5/10 为 **1.47% / 3.62% / 5.08%**（13/32/45 条）。MIST+Neuraldecipher 的 Accuracy@1 为 3.28%；MIST+MSNovelist 的 Accuracy@5/10 为 5.65%/5.99%。Base24 的 MCES@10、Tanimoto@10、Morgan Tanimoto@10 和 FGSIM 较高，但 exact-match accuracy 仍需提升。

现有测试候选池的历史诊断记录显示有 59/885 条谱图在 100 个候选中包含正确结构，原排序在 Top-10 命中 45 条。这个数字只说明生成池仍有有限排序空间，不代表可达到的实测效果；不再为重排序增加代码，上一版训练集分子指纹重排序已低于原始 Base24。

## 优先实验：使用全量训练集训练 Base24

**假设：** 当前模型只使用 7,265/21,796 个可用训练分子；扩展到全量训练结构和谱图，最可能提升未见分子的泛化与正确候选覆盖。

**设置：**

- 数据：全量 train annotation；不把 validation/test 放进训练。
- 从头训练 Base24 `global_only`，使用全量预训练 encoder 并保持冻结。
- 保持 non-Kekulé、`base_valence_projection=true`、weight `0.1`、iterations `3`。
- 保持 seed `42`、batch size `16/GPU`、BF16、AdamW、LR `1e-3`、weight decay `1e-4`、warmup `1000`。
- 保持 24 epochs。三分之一数据扩到全量后，预计每轮及总训练步数约为当前的 3 倍；实际数据量以服务器 manifest 为准。
- 推理保持 100 个候选和 32 次末步尝试。只在配置和 checkpoint 固定后对同一 885 条测试集评测一次，不做 validation-set 生成采样。

**评估目标：** 首要看 Accuracy@1/5/10 是否超过对应基线；同时要求 MCES@10 不升高、Tanimoto/Morgan/FGSIM 不明显下降。保留每轮训练损失和键召回作训练诊断，不根据测试分数反复调参。

**资源：** 需要约当前三分之一 Base24 训练的 3 倍 GPU 训练步数；开始前检查空闲 GPU、磁盘和全量注释文件，训练从独立 run 目录启动，保留当前 Base24 权重与记录。

## 第二优先级：启用已有的监督级联碎片方法

若全量 Base24 仍未超过 accuracy 基线，再基于全量 Base24 训练 `cascade_supervised`，利用现有峰级碎片注释训练碎片证据与键修正器。`global_only` 把碎片图置零，当前 Base24 因而没有使用这部分结构监督；级联监督是比再次微调单个权重更直接的信号来源。保持同一数据切分、测试集和 100/32 推理协议。该方向是待验证假设，不预先承诺一定提升。

## 暂不重复的方向

- **候选重排序：** 已完成实验的 Accuracy@1/5/10 为 1.02%/3.39%/4.41%，相似度指标也低于原始 Base24；相关实现已移除。
- **逐峰交叉注意力：** 历史验证筛查低于匹配 Base24 控制，不直接重复开启同一配置。
- **增加正键权重/高噪声权重：** 历史筛查没有提升 Top-10 accuracy，并降低了相似度指标。
- **训练期价态投影：** 128 条验证筛查的准确率没有变化，Top-10 相似度略降；当前 Base24 已开启该设置，不再单独重复该项。
- **推理预算：** 保持用户指定的 100 候选、32 次末步尝试，避免把方法预算变化混入模型改进。

## 后续研究方向

若数据扩展和监督级联都未达到目标，再研究**训练集生成困难负例**：从训练谱图对应的 Base 生成候选，针对模型常见的同分子式近似结构错误训练结构判别/去噪目标。先只在训练数据构造，不用测试参考；这与上一版仅从训练分子库随机采同分子式负例的重排序不同。谱图—分子候选对比对齐也是近期 MS/MS retrieval 工作的研究方向，但不保证能迁移到本项目的生成候选分布。

## 结果解释边界

NIST20 测试集此前已经用于多轮模型比较，因此后续结果属于项目内部迭代，不应当作未触碰测试集的独立泛化估计。若要发表或作严格外部结论，应另准备从未用于选择的外部数据集。用户当前要求不做 validation 生成采样；本计划遵守这一点，但训练入口本身仍会按当前实现计算 validation loss。若也要求训练过程中完全不读取 validation，需要先获批修改训练入口以关闭该数据流。

## 参考

- Bushuiev et al., [MassSpecGym: A benchmark for the discovery and identification of molecules](https://arxiv.org/abs/2410.23326)：分别定义 MS/MS de novo 生成与候选分子检索任务，支持在实验中分开看候选覆盖与候选排序。
- Krzakala et al., [MSAlign: Aligning Molecule and Mass Spectra Foundation Models for Metabolite Identification](https://arxiv.org/abs/2605.19752)：研究候选检索的谱图—分子表示对齐和候选式对比目标；仅作为方向参考，不代表该方法已在本项目数据上验证。
