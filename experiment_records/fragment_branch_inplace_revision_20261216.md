# 保持四步框架的碎片分支集中修改方案

日期：2026-12-16。保留现有顺序和接口主线：①峰间关系，②每峰四槽局部图，③局部原子到母体原子映射，④碎片证据修正 Base diffusion。Base36 与谱图编码器冻结，训练注释子结构按项目假设视为正确标签。目标是在一次集中实现中修复监督与证据传递，不重建碎裂树、不改生成范式、不增加候选预算。

## 文献依据与适用范围

- SIRIUS 碎裂树在同峰多个候选之间选择相容解释，并允许峰不被解释：<https://bio.informatik.uni-jena.de/wp-content/uploads/2020/12/SIRIUS4_book_chapter_preprint-2.pdf>。本项目只借鉴候选条件化关系和缺省选项，不引入树搜索。
- ICEBERG 保留逐步裂解的父子关系：<https://arxiv.org/abs/2304.13136>。本项目把它用于峰对候选关系的监督语义，不假设一张 MS² 谱给出唯一真实裂解路径。
- FRIGID 利用谱图不一致定位需修改的结构区域：<https://proceedings.mlr.press/v306/bohde26a.html>。本项目只借鉴局部修正原则，保留现有图扩散及逐步修正器接口，不引入重新掩码生成。
- DiffMS 使用公式约束的离散图扩散：<https://proceedings.mlr.press/v267/bohde25a.html>。本项目现有 Base36 保持冻结。

## 四个现有模块内的改动

### ① 峰间关系：改监督，不改关系头主形态

现有五通道 `shared / left_contains_right / right_contains_left / two directional neutral_loss` 保留。训练标签由候选碎片对的原子集合及离子/质量解释计算，候选对损失先算后边缘化；不先把互斥候选的标签均值化为一个峰对目标。对确认的 A→B 碎裂关系施加 `contains ⇒ shared` 一致性；质量差符合中性丢失仅表示可能转化，不硬推出共享。中性丢失头的正例要区分结构包含且质量守恒的直接候选对与仅质量差相同的未定峰对。推理仍输出每峰对五通道关系特征，供局部图模块使用。

### ② 四槽局部图：改槽监督与局部一致性，不改四槽预测形式

保留元素、活性、局部键、choice、confidence 等头及四个 slot。训练用 permutation-invariant matching，把正确候选子结构作为集合监督；分别统计 `oracle any-slot complete graph hit` 与 `choice-selected hit`。增加同槽内部一致性：未启用原子不能带键；元素计数/公式与活性原子一致；局部键满足允许价态。对同一峰的不同 slot 加轻量多样性损失，仅在确有不同候选图时启用，防止四槽塌缩。无候选峰不当确定负例；其槽置信度由有标签峰的校准和后续端到端效果约束，不根据“未注释”直接压零。

### ③ 映射与 support：改完整性及语义，不改映射模块位置

保留当前 query/key 相似度与投影接口。训练时对一个 slot 的活性原子使用带容量和 unmatched 的整组 assignment，并对对称等价映射边缘化；禁止同一局部图的多个活性原子映到同一母体原子。映射分数增加局部键与当前母体 clean-graph 概率的邻域一致性，避免只按元素/节点向量对齐。推理保留少数完整映射方案或一个 MAP 方案，投影时整套方案一起使用，不把每个原子的独立 top-k 权重做全组合散射。

输出维持 `edge_evidence/edge_support` 兼容字段，新增 `positive_support / explicit_no_bond_support / observed_pair_mask / mapping_confidence / independent_peak_count / hypothesis_disagreement`。明确无键只来自同一个完整局部图和映射中被覆盖的原子对；未覆盖是未知。一个峰的多个 slot/映射方案权重总量为 1，不得算作多个独立峰。

### ④ 修正器：改输入和干预范围，不改 Base diffusion

仍使用 `_correct_edge_distribution` 的 Base logit + residual 框架。修正器读取 Base 键分布、正/无键/未知证据、完整映射置信度、独立峰数、假设分歧、局部图质量及时间。增加显式 `observed_pair_mask`，只有被可靠完整方案覆盖的边可产生碎片残差；对未覆盖边残差为零。对有冲突的证据学可微 gate，而不是把累计 support 当绝对可信度。训练目标为 corrected bond NLL，并附加 Base 已正确边的 no-harm 项；记录纠错数和误改数。现有 valence projection、扩散日程和采样排序保持不变。

## 一次集中实施的工作包

1. **数据与语义检查**：用 train 注释核对峰候选、候选对关系、对称映射和完整局部图标签；输出覆盖率与冲突率。此项是实现前的数据契约检查，不作为一个单独 GPU 方案筛选。
2. **编码改动**：在现有 `fragment_relation_encoder.py`、`diffusion_model.py` 和数据集内加入上述监督/映射/support/修正器字段。保留旧配置开关，能加载 Base36；新碎片 checkpoint 独立保存。
3. **训练**：先用现有碎片权重初始化；冻结 Base36/谱图编码器，联合训练关系、四槽、映射与修正器。损失权重和步数预登记一组，不做网格。含正常加噪状态和 train split 上固定比例的模型生成状态，降低 teacher-forcing 偏差。
4. **验证**：16 谱仅检查形状、梯度、显存及可重放；完整 validation 用相同输入、seed、每谱 100 候选、终点尝试、过滤和排序比较 Base36、现有 Stage-3 和新碎片分支。主要看 pool exact 的新增/丢失以及 Top-1/5/10；局部损失、映射、edge precision 只解释结果。
5. **归因**：若新方案有分子收益，再关闭“候选对条件监督”“整组映射”“明确无键支持”“修正 mask”各一次，确认来源。若无收益，先按逐候选 trace 找断点，不盲扫权重。

## 成功条件与边界

成功要求在固定 100 链下 exact pool coverage 净增加，Top-5/10 不出现明确退化，并在第二 seed 上复核。仅 edge F1、有效率或公式一致性增加不算成功。此方案保持用户原定四模块框架；修改的是监督目标、映射的联合性、support 的含义及修正器的输入和作用区域。
