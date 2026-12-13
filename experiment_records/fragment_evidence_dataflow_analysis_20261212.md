# 碎片证据数据流审计（2026-12-12）

**状态：代码审计 + 4 个 validation 样本机制追踪已完成。** 未启动训练、MCES 或完整评测；未使用测试数据。追踪从已有 seed-43 validation 的两个 Top1 获益样本（152、319）和两个退步样本（123、800）选取，只用于排查数据流，不用于选模型。完整 seed-44 validation 已按要求停止于 676/876，部分分片保留且未计算汇总指标。

## 数据怎样流动

```mermaid
flowchart LR
  A[观测 MS/MS 峰 m/z 与强度] --> B[ICICLE/MAGMa 拓扑 + 精确质量假设]
  B --> C[候选碎片、事件、离子态与原子映射]
  C --> D[按峰保留最多16候选/候选最多16映射]
  D --> E[全谱编码 h_k 与 g_S]
  E --> F[峰间关系 + 每峰4个局部碎片图槽]
  F --> G[扩散每一步：局部原子软映射到母体]
  G --> H[局部键投影成母体键类型证据与支持量]
  H --> I[边修正器与 Base36 键分布融合]
  I --> J[反向扩散生成分子图]
```

| 阶段 | 当前实现 | 证据强度及潜在损耗 |
|---|---|---|
| 峰预处理 | 注释器可处理全部有效峰；模型输入最多64峰，保留约3/4强度最高峰、其余按 m/z 覆盖取样；强度按谱图最大值归一化。 | 弱峰可能只进入注释、却不进入模型输入；注释证据与模型实际看到的峰集合需用原始 `peak_index` 对齐。 |
| 峰到碎片假设 | 在参考母体拓扑上枚举最多3层、最多6个断键的连通子结构，并按峰质量匹配离子/加合物假设；还包括局部 H 转移和满足 motif 的 McLafferty 假设。10 ppm 等容差内可以出现多个候选。 | 注释器明确说明候选是假设，不是经实验验证的产物离子结构或裂解路径。排序按质量误差、事件层级等规则，不是概率。理论“覆盖”不能当注释准确率。 |
| 原子映射与候选裁剪 | 对候选碎片查找母体中的原子出现位置；对称等价位置可能产生多个映射，搜索也有上限/截断标记。训练 loader 每峰至多保留16候选、每候选16映射；边损失最多均匀抽4个映射。 | 排序靠后的真候选可能在截断时被丢弃；对称映射不是独立化学证据。候选/映射数量也改变损失贡献方式。 |
| 全谱与峰间关系 | 全局谱编码器把逐峰 m/z、强度、分子式 token 编成 `h_k`，并在峰注意力里使用 m/z 差异偏置。另一个头学习峰对的共享/包含关系及两个方向的中性丢失关系。 | 关系头虽被训练为“峰关系”，但并没有从每个峰候选对中学到一个经验证的明确母子裂解树。训练关系 target 对可用候选映射组合取均值；组合过多时最多取64个。候选证据等级/质量不进入该均值，易受歧义组合稀释或冲突影响。中性丢失使用有限的固定分子式差集合，并要求前体状态可用。 |
| 每峰局部图 | 每峰预测4个局部片段槽：局部原子类别/活性、局部键、公式、边界和置信度。训练对候选/映射/槽使用边缘化 `logsumexp`，不是硬指定唯一候选；候选先验考虑质量误差、完整性、拓扑兼容和映射数。 | 这是对歧义的部分处理，但先验是启发式，不是正确率校准；当前 composite 权重未纳入注释 `evidence_tier`。前体候选未排除。置信度目标从模型后验和启发式先验导出，因此不能解读为真实注释概率。 |
| 局部原子到母体映射 | 每次扩散去噪都重算局部原子到当前母体节点的相似度，叠加元素兼容，再取 top-4 soft assignment。当前 checkpoint 训练配置为 `mapping_assignment=independent`，不同局部原子可以落到相同母体原子。代码另有 Sinkhorn 选项，但它只交替做 parent/local 维度归一化，未用 `local_active` 调整竞争；归一化后仍截 top-4 并逐行 softmax，因此不保证严格一对一。后来 64 张 validation screen 单独对比 independent 与 Sinkhorn；Sinkhorn 未改善 Top-k，细节见 `experiment_records/fragment_sinkhorn_mapping_screen_20261212.md`。 | 映射不是候选注释给定的固定映射，而是随当前生成图变化的软对齐。元素兼容只能排除部分错配；当前独立模式缺少一对一约束会把局部图折叠到母体节点，产生虚假的母体键对。Sinkhorn 只在推理时切换，checkpoint 的修正器仍按 independent 投影分布训练；screen 显示 support 与 correction 量下降但概率/命中几乎不变，尚不能把原因归结为 Sinkhorn 本身无效或分布不匹配。 |
| 局部键向母体投影 | 局部边概率乘两端映射权重、两端活性、槽选择/置信度及逐峰时间权重后散射到母体原子对。累积类型值除以 `edge_support`，得到条件边类型分布；支持量另存。 | 一个映射错位即可把局部键投到错误母体原子对。多个峰/槽只做加权池化，没有显式的“这些峰属于同一路径且顺序一致”的路径约束。归一化后的边类型分布本身会隐藏低支持量，后续必须同时看 support。 |
| 融合进扩散 | Base36 的价态投影分布作为起点；边修正器读取 Base36 边分布、片段边类型、`log1p(support)`、母体节点与节点证据、跨边界量、扩散时间，输出对称残差。默认 `lambda0=1, gamma=2`，logit 融合为 `base_reference_log_probs + lambda0*(1-t)^gamma*delta`。当前配置关闭 `correction_trust_gate`；`selective_fragment_guidance` 缺省为 `none`，support 是输入特征而非硬门，所以无支持边也允许网络输出残差。 | 峰时间门只重分配证据权重，不是由外部标注监督的可靠性判别器。软门控不能修复上游错误结构/映射。越接近反向扩散末端，修正强度越接近 1；错误证据可能持续改动母体边分布。 |

## 当前配置中值得优先关注的断点

1. **假设的置信度被下游当作结构监督。** 质量匹配只是同量异构/离子态/事件假设之一。边缘化能容纳候选不确定性，但候选先验没有使用 `candidate_evidence_tier`；前体角色也未排除。弱假设可能与强直接子图假设获得近似地位。
2. **峰间关系监督未按候选可靠性加权。** 局部图损失有候选质量先验；关系标签却在候选/映射组合上做均值。一个候选产生很多对称映射或多个互斥事件时，会稀释或混合关系标签。模型随后把这种平均关系表示传入每峰局部图预测。
3. **局部图到母体的映射是证据转移的高风险接口。** 独立 top-4 映射允许多个局部原子重叠到同一母体槽。对照候选的原子出现映射用于训练的 Hungarian 槽位配对，但当前 `fragment_mapping_loss_weight=0`，因此对应 mapping CE 被 detach、未直接优化；推理映射依赖扩散中的母体隐藏状态，并由投影/去噪损失间接训练。因而训练时被解释的片段可以在推理时被重新安放。
4. **投影监督存在“只监督已经投影到的边”的盲区。** 当前 `projected_edge_presence_loss_scope=projected_pairs`，support 为零的真实母体键不进入投影 presence loss。该设置避免把未观测跨片段原子对误标为负例，但也不能训练投影召回那些完全没有被提出的真实键；另一方面，四个已有 trace 样本中软映射已让所有有效母体对都有 support，说明这个自选掩码在这些样本上几乎退化为全边监督。
5. **缺少对无匹配峰的显式拒绝监督。** `fragment_peak_presence_loss_weight=0.0`；没有候选的峰不教模型降低“有片段解释”的置信度。注意无注释不等于确定无结构解释，所以若补负例监督，需要单独定义可信的负例条件。
6. **显式修正尚未显示可靠的净收益。** 已有 teacher-forced 全验证诊断中，trust gate 相对未门控只有小幅净纠错，按谱图配对的95%区间包含0，support AUROC 不变（`base36_fragment_trust_gate_teacher_forced_audit_20261209.json`）。已有锁定测试记录也显示某 fragment 方案 pool exact coverage 低于 Base36（78 vs 85），但这不能单独证明上述哪个断点造成下降。

## 数据审计与逐步追踪的实测发现

在 876 张 validation 谱图的注释中，共有 30,157 个观测峰行；9,645 个峰（32.0%）存在至少一个生成的候选假设，20,512 个没有候选。6,277 个峰有多个候选，其中 6,276 个候选集合含不同碎片图身份。57,480 条候选记录全部标记为未验证结构。状态计数为：9,162 条质量和拓扑均匹配、19,540 条在当前枚举预算内未匹配、483 条仅匹配前体、972 条属于不支持的前体同位素变体。候选假设不等于真实产物离子。

候选裁剪也会损失监督：聚合统计中，loader 上限前有 46,504 个有效候选映射记录，最多保留 16 个候选后为 34,135 个；候选上限截去 12,369 个记录。映射上限前 51,321 个映射，截断后保留 38,505 个。训练时候选会打乱，因此这是全量裁剪审计，不代表每个 epoch 固定丢弃同一批候选。

此前关系计数遗漏了关系损失的 `local_nodes <= 32` 过滤，因此 60,230 等数字高估了实际监督量，现以直接调用项目 dataset/loss 规则的 CPU 审计替代。876 张谱图保留 7,173 个候选峰，其中 204 个峰没有满足节点数限制的映射，最终 6,969 个峰参与关系监督，形成 57,672 个有监督峰对。候选/映射笛卡尔积共有 1,713,722 个组合，经每峰对最多 64 个组合的确定性上限后，实际采样 1,064,861 个观察。平均每峰对 29.71 个可能组合、18.46 个采样观察。审计 JSON：`checkpoints/decoders/base36_fragment_relation_consistency_20261212/relation_candidate_tier_weight_sensitivity_20261212.json`（SHA256 `995923cf222f31156cc304ccba21d370cde7a1e25b64e96623b8937b36633475`）。

标签分歧主要集中在方向性包含关系，而不是 neutral-loss 通道。按修正后的 57,672 个峰对，`right_contains_left` 有 21,634 个（37.51%）峰对的候选/映射组合同时给出正、负标签；等权目标中 17,455 个（30.27%）落在 0.1–0.9。反向包含关系混合标签约 0.4%，两个 neutral-loss 方向的混合标签分别为 2 和 64 个。完整五通道统计见上述 JSON。这些软目标反映多个候选/映射假设互相不一致，不等同于确认真实裂解关系。

再做了纯 CPU、无训练的反事实敏感性检查：把局部图损失使用的 composite 候选先验（10 ppm 高斯质量项、完整性系数、拓扑兼容项、映射数惩罚）用于关系组合，并在每个候选最多 4 个映射间分配权重。相对等权目标，五个通道的平均绝对目标变化依次为 0.005234、0.000262、0.007997、0.000017、0.000341；`right_contains_left` 软目标由 17,455 变为 17,312。再乘未校准的 tier 因子 `0.5^priority` 与 `0.25^priority` 时，该软目标数分别为 17,156 和 16,909。质量先验只温和改变目标分布；tier 因子让一部分目标更确定，但这些权重未经概率校准，不能解释为注释正确率。另一个独立 tier 子集审计的等权软目标数与此脚本相差 8；两份输出的分母和混合标签数一致，差异正在核对阈值/汇总实现，因此不据此比较软目标的细小差值。tier 子集 JSON：`checkpoints/decoders/base36_fragment_relation_consistency_20261212/relation_tier_filter_validation_20261212.json`（SHA256 `19d95aae3791c5433759301bce69883b98274daa03a53d2a2c6b607d3a675955d`）。

角色与 evidence-tier 子集复核显示，排除前体候选后仍有 57,628 个峰对（保留 99.9%），`right_contains_left` 混合标签 21,617 个（37.51%）；仅保留 direct-subgraph fragment 候选时有 51,902 个峰对（保留 90.0%），混合标签 19,510 个（37.59%）；保留 direct + local-transfer fragment 时有 57,628 个峰对，混合标签 21,617 个（37.51%）。排除前体/低 tier 假设减少少量覆盖，却几乎不改变混合比例；direct-subgraph 候选内部的歧义依然普遍。该子集脚本的等权软目标数与完整敏感性脚本相差 8，详见上文说明。

实现上的关键断点已明确：局部图损失会用质量误差、完整性、拓扑和映射数构造启发式候选先验；**跨峰关系损失另行构造组合，却不使用这个候选先验或 evidence tier，而是把保留的候选/映射组合等权平均**。这让同一峰对内互相矛盾的候选标签直接变成关系软目标。只删除前体或低事件 tier 并不能有效降低冲突；direct-subgraph 假设之间仍有约 37.6% 峰对出现正负标签混合。最有数据支撑的问题是候选/映射歧义没有被建模为校准的概率或可靠度，而不是冲突主要来自少数低 tier 事件。

四个重放样本均与既有保存的 Top1 结构精确复现，且有六个扩散时刻的快照。与 validation 参考 InChIKey 对照后，获益例 152/319 的输出结构正确，退步例 123/800 的输出结构错误。它们用于跟踪机制，不产生新 Top-k 指标。t=250 时标注峰数/输入峰数分别为 152: 2/23、319: 13/24、123: 4/7、800: 5/9；每例的可能母体原子对在该时刻都至少有一个投影支持来源，故这四例中“没有支持”过滤不是瓶颈。映射仍高度分散：映射熵为 0.936–0.979，局部原子 argmax 映射碰撞数/活跃局部原子数为 137/433、269/731、170/460、248/564。独立 top-4 软分配确实让不同局部原子竞争/重叠到母体原子。

可靠性权重没有按注释可信度校准。以 t=1 快照为例，峰时间门对未匹配峰的平均权重在样本 152/319/123/800 分别是 0.320/0.305/0.760/1.103；对质量与拓扑匹配峰则为 0.186/0.229/0.565/0.870。它只读峰状态特征、模型置信度和时间，不读取 evidence tier，因此弱/未匹配峰并未被系统性降权。前体仅匹配峰在样本 123 的主要来源上仍参与投影；当前配置也未排除前体候选。

现有 `fragment_support_coverage` 对四个候选都为 1.0，说明“每条生成边都能找到某种支持”并不能区分支持证据强弱。最强投影来源在获益例 152/319 中主要是未匹配峰；退步例 123 中主要是前体仅匹配峰，800 中主要是未匹配峰。t=250 已开始修正 logits，t=1 的调度最强，t=500 修正强度为零。按价态投影后的 Base36 概率与 guided logits 的精确 log-sum-exp 计算，四个样本各自最大 log-odds 改变量中的例子分别为：152 的 [3,5] −10.095、319 的 [0,9] −8.676、123 的 [8,9] −7.590、800 的 [8,11] −5.884。

对两个输出结构与参考完全一致的获益例，追踪文件保存的 12 条 logit-shift 边的最终采样类别全为无键；碎片修正对这 24 条边都小幅提高了该最终类别的 log 概率（样本 152 平均 +0.0015，319 平均 +0.0002）。这些边的当前类别和最终类别本来都已是无键，说明很大的 presence log-odds 数值不一定对应大的概率或采样改变。注意这 12 条边的原始排序使用了旧的概率下限摘要，不能保证是精确改变量最大的边。对结构错误的 123/800 样本，生成节点顺序与参考分子没有确立原子对应；由于不运行 MCES，不能把生成边索引直接对成真实边，也就不能统计纠错/新增错误。四例仍不足以估计总体净收益。

**当前定位：** 碎片假设生成、候选裁剪、关系/局部图的可靠性传递，以及局部到母体的非一对一软映射，均有可观测的不确定性入口；最终修正器又会把这些证据转成较大的 logit 改变量。四例不足以统计全体 validation 中各错误来源占比，也不足以判定单例改变量对结构正确性的因果影响。原追踪文件中的概率聚合 log-odds 摘要因概率下限发生饱和，不作为精确数值；以上四个值由存储的原始 logits 直接复算。修正后的追踪脚本已改用 log-sum-exp，尚未重跑 GPU。

### 已保存反向扩散追踪的只读复核

没有重新推理；只读取 `checkpoints/decoders/base36_fragment_peak_async_validation_stability_20261212/evidence_trace_seed43_retry1/trace_gpu0.json`（SHA256 `8ac684f7d6baf26ef6e513ea21968408b1540395942a7b28cc7f21dc57a30fb1`）和 `trace_gpu1.json`（SHA256 `f5c6d2a2428588d25c87f998fe566c26589ff8eb006a3e9c5fc5b6fac1f8cb6e`）。文件标记未用参考标签或注释候选生成预测、未计算 Top-k/MCES，只用 InChIKey 在生成后核对样本身份。

- 四例在反向扩散 step=250（归一化时间 0.5）时，所有有效母体原子对均已有正 support：152 为 36/36，800 为 120/120，123 为 91/91，319 为 66/66；最小 support 仍为 0.048–0.143。step=1（归一化时间 0.002）时也均全覆盖。800 在 step=500（归一化时间 1）时为 111/120，但此时 `(1-t)^2=0`，logit 修正关闭。说明 top-4 软映射与局部键概率把 support 铺到了几乎整个候选图，二值“有无 support”在这些例子里没有筛选作用；support 是模型生成贡献的总量，不是已校准的碎片可信度。
- 平均绝对有效 bond log-odds shift 从 step=250 到 step=1 分别为：152，1.523→5.964；800，0.627→2.237；123，0.801→3.241；319，0.711→3.735。它随末端调度变强。结合 `selective_fragment_guidance=none` 的默认行为，主要问题不是修正器只对少数有证据边工作，而是“很宽的软 support + 无可信度硬门 + 末端强残差”使碎片分支能影响几乎全部边。此处是机制观察，四例无法证明这些改动导致了某个分子的 Top1 错误。
- t=250 的局部原子 argmax 映射碰撞比例仍为 31.6%–44.0%（152 137/433、800 248/564、123 170/460、319 269/731），归一化映射熵为 0.936–0.979。当前 `independent` 路径下这直接验证了多对一分配；后续 Sinkhorn 64 张 screen 已完成，但未带来 Top-k 改善，且 Sinkhorn 仍不保证严格一对一。
- 四例共 63 个峰行，其中 39 个状态为 `unmatched_within_search_budget`、没有候选假设。即使没有候选，这 39 个峰每个仍至少有一个局部槽的置信度 ≥0.8（最大槽置信度均值 0.931）；25/39 的最大槽期望 active 原子数超过母体重原子数。分样本分别为 152：15/21，800：2/4，123：2/3，319：6/11。模型局部图是软 latent，不是离散化学结构；超母体计数不能直接当作一条已生成的错误结构，但表明这些局部槽没有受前体重原子容量约束。配置 `fragment_peak_presence_loss_weight=0`，且无候选峰不会进入候选图/置信度监督项，故没有直接的“拒绝此峰/不生成局部证据”标签；端到端扩散损失仍可能间接训练这些输出。`unmatched_within_search_budget` 也不是确定的负例，不能据此断言真实碎片不存在。

这把问题进一步定位到证据“覆盖/可靠度”的转化接口：annotation 候选在推理映射中不再被显式匹配；局部 softmax 贡献生成近乎稠密 support；support 没有校准成信任度；逐边门关闭；最后残差在低噪声时接近全强度。下一步应先做只读的候选映射/支持质量校准诊断，或在 validation 设计一个单变量支持可靠性门控筛选；不要同时改 Sinkhorn、peak gate 和 residual schedule，也不看 test 选方案。

## 已有结果能说明什么

- 记录 `base36_fragment_peak_async_20261210.json` 的旧实验里，片段分支和 Base36 的候选池并集包含互补正确结构，但没有把互补覆盖稳定转成更好的候选排序。那次训练没有 validation 选 checkpoint；不可据此把峰时间门单独归因为改善或退步。
- 2026-12-04 的匹配测试记录中，projected-pairs 方案 exact pool 命中为 78/885，Base36 为 85/885；这是该锁定方案的已有测试结果，不作新方案选择依据，也不与其他口径混比。
- 2026-12-09 的 teacher-forced 诊断说明单纯学一个修正信任门不足以稳健解决证据可靠性。它只检查母体键边预测，不等于完整分子采样/候选 exact-match 指标。
- seed44 validation 已由用户要求停止，676/876 的分片保留，但没有最终指标；不将其作为完整验证结论。

## 关系可靠性 pilot 与监督字段追踪（2026-12-12）

已完成两卡、两轮追加训练和首 64 张 seed-43 validation 小筛选；MCES 未运行，test 未使用。逐谱图结果和完整项目指标保存在 `checkpoints/decoders/base36_fragment_relation_consistency_20261212/validation_seed43_first64/`，paired metric 文件为 `paired_comparison_metrics.json`。对照对象是相同 seed、相同输入与采样参数下的旧碎片 checkpoint，不是固定 Base36。Top1/5/10 两者均为 1/64、3/64、6/64；逐谱图纠错 0、新增错误 0、净变化 0。pilot 的 validity 0.6131、uniqueness 0.8894、formula match 0.3297、Tanimoto@1/5/10 为 0.3044/0.4006/0.4618，MCES 跳过；完整指标及失败计数见上述 JSON。平均关系可靠度权重约 0.939，说明 variance-only 权重整体只轻微减弱监督。筛选没有达到扩大训练的改善门槛，本方向停止，不跑 full validation 或 test。

代码追踪又确认一个更早的数据丢失点：注释候选含 `candidate_evidence_tier` 和 `evidence_tier_priority`；dataset `_mapping_groups` 保留原候选对象，但 `_to_sample` 构造 `fragment_candidates` 元数据时只传 formula、ion formula、role、precursor flag、mass error、completeness 和 topology compatibility，未传 evidence tier。局部图 `_candidate_quality` 因而只能使用质量误差、完整性、拓扑兼容和映射数；关系监督则从候选/映射列表另行构造 observation，完全没有调用 `_candidate_quality`，所有组合等权进入 target 和方差。也就是说 tier 排序只可能影响上游候选保留次序，不会以可靠度直接进入局部图先验或关系标签。

候选质量与 tier 的全量 CPU 敏感性审计已完成：质量权重只带来温和目标移动；未校准的 tier 权重虽减少部分软目标，tier-only 过滤仍几乎不降低约 37.6% 的混合标签比例。此前计划中的“联合质量+tier 权重分布审计”现已完成；尚未验证其作为局部图训练监督是否改善 validation。因此不启动扩大训练；关系一致性加权 pilot 和 mapping assignment 两个推理 screen 均未改善 Top-k，不能作为有效收益。避免重做这些方向。

## 结论与后续判别顺序

目前最明确的风险链是：**多个 direct-subgraph/对称映射假设被等权平均成关系软标签，模型再把关系表示送入局部图，推理时通过无一对一约束的软映射投到母体边，修正器继续把它变成 logits 改动**。关系标签分歧和映射碰撞已有量化证据；哪些具体修正造成最终结构错误仍未全量对齐统计，因此这是定位到的数据流风险，不是完整因果归因。

全 validation 关系 target 冲突/方差、候选质量加权敏感性、角色/tier 子集敏感性检查已完成，均为 CPU-only。低 tier/前体过滤和现有候选先验都不能消除主冲突。按候选/映射组合内部一致性降权的 pilot 已完成，但 64 张配对 Top-k 没有变化，已停止该方向。候选质量与 evidence tier 的联合分布审计已完成，尚未据此启动新的训练。逐边纠错/新增错误统计仍须先解决推理节点与参考原子的对应，错误分子不能用槽索引硬对齐。

候选质量/tier 的 CPU 分布审计已完成，但未校准 tier 权重不能作为正确率概率。关系一致性加权和 independent-vs-Sinkhorn inference screen 均未改善 Top-k；后续不得重复。若继续新方法，先在 validation 单独评估 tier-aware 局部图监督先验（关系损失保持原样），把 evidence tier 以软权重传入候选质量先验，而不是把 tier 当概率或硬标签；先确认配置、数据范围与历史实验不重叠，再决定是否开跑。任何 test 只留给最终锁定方案，不用于选择。

## 代码位置

- 注释候选和事件假设：`data_processing/annotate_icicle_msms.py`（`build_msms_mass_index`、`fragment_occurrences`、`prepare_peaks`）
- 峰选择：`src/datasets/spectra_dataset.py`（`select_peaks`）
- 候选与原子映射筛选：`src/datasets/fegdif_dataset.py`（`_mapping_groups`）
- 关系、局部图、候选边缘化损失、投影：`src/models/fragment_relation_encoder.py`（`_relation_graph`、`map_to_parent`、`fragment_relation_loss`）
- 条件编码和扩散边融合：`src/models/global_spectrum_encoder.py`、`src/models/diffusion_model.py`（`encode_condition`、`denoise`、`_correct_edge_distribution`）
- 当前实验配置：`experiment_records/config_snapshots/base36_fragment_peak_async_20261210.yaml`

## 从碎片映射到最终候选排序的代码核验（只读，2026-12-12）

本轮只读核对 `map_to_parent`、`_correct_edge_distribution` 和 `src/sample.py` 的采样排序逻辑，没有启动训练或推理。链路如下：

1. `FragmentRelationEncoder.map_to_parent` 用局部原子和母体节点的兼容分数产生 top-k soft mapping；按局部边概率、活动度、slot/peak 权重及映射权重累积到母体 `edge_evidence` 与 `edge_support`。对称化后返回模型。`capacity_constrained` 筛选只改变这里的映射权重，筛选未显示配对 Top-k 收益，故已停止该方法。
2. `FEGDiffModel._correct_edge_distribution` 把 `edge_evidence`、`log1p(edge_support)`、母体节点及映射后的节点证据、跨边界特征和扩散时间拼给 `edge_corrector`，产生逐边/逐键型残差 `delta`。logit 融合为 `base_reference_log_probs + lambda0 * (1-t)^gamma * delta`，随后做边掩码、对称归一化；价态投影配置启用时还会再投影。当前配置 `lambda0=1, gamma=2`，trust gate 关闭，`selective_fragment_guidance` 默认为 `none`，所以 support 不为零与否不会硬屏蔽残差；它作为连续特征输入修正器。
3. `src/sample.py` 从最终 `guided_probs` 采边并解码图。每个图的 `raw_fit_score` 是已采边类别在最终概率下的平均 log probability；`ranking_score` 是该批候选 `raw_fit_score` 的标准化值。排序键先排有效 SMILES、再排有 raw SMILES 的候选，最后才比较 `ranking_score`。
4. `fragment_support_mean`、`fragment_support_coverage` 和 `fragment_bond_type_logp` 是图采样完成后由已选边和投影证据计算并保存的诊断字段；它们没有进入当前候选排序键。因此碎片证据影响 Top-k 的现有入口是“修正边 logits → 改变采样图 / 图拟合分数”，而不是“生成候选后按碎片分数直接重排”。

由此定位到两个不同问题，不能混为一谈：上游 evidence/support 的置信度和映射质量决定 residual 输入是否可靠；下游排序则只看模型生成图的最终 log probability，保存的碎片诊断特征并未直接用于排序。capacity mapping 和 Sinkhorn 两次 64 张 screen 都没有带来 exact Top-k 增益；Sinkhorn 还显示 support/correction 数值变化没有转成概率/排名变化。细节与文件哈希见独立 Sinkhorn 实验记录。任何新方法仍需固定 validation 候选生成设置，记录残差前后概率及候选排序变化；候选重排须另做 validation 验证，test 不作选择。


### Capacity mapping 64 张筛选的候选交集离线核对

在已保存的 control/treatment 预测上用 CPU 按 InChIKey 对齐，不重新生成候选、不运行 MCES；参考结构只在生成后用于识别命中候选排名。每谱图 Top100 中两臂平均共有 23.47 个唯一有效结构（中位数 22，共 1,502 个）；共享候选的排序仅 5/64 张发生变化，rank 位移中位数为 0，没有共享候选移动超过 5 位。六个共享 exact-hit 的 control/treatment 排名为 1/1、8/8、5/4、9/9、8/8、3/3，Top1/5/10 命中仍相同。与此同时，共享结构的 `fragment_support_mean` 平均下降 0.178（中位数下降 0.158），证明容量投影确实改变了 evidence 数值；只是这变化基本没转化为共享结构的拟合分数排序变化。候选交集只有约 23.5%，因此不能把这个结果外推为所有生成候选的 ranking invariance。完整数字记在服务器 `checkpoints/decoders/base36_fragment_capacity_mapping_screen_20261212/paired_comparison_metrics.json`；更新后 SHA256 为 `b28aed8833e617e1d1d2dd1ea76913b0bbbbff8ce605fb52c8db25e3fd0b2e80`。

### 与既有 evidence-space fusion 实验去重

查重发现 `experiment_records/projected_edge_fusion_screen_plan.json` 已记录 `correction_fusion=evidence` 方案为 `complete_rejected`：小规模训练后 treatment 的 validation diffusion NLL/Brier 略有改善，但 `t=0.5` 平均概率变化仅 0.0013、边类别 argmax 改变率为 0；100 张生成筛选的 Top1/5/10 为 0/0/0，因此停止。该记录来源于旧 checkpoint，且 control/treatment 同时改变 `projected_edge_ranking_loss_weight`（0 vs 0.5），并非严格单变量证据，也不是当前锁定碎片 checkpoint 的结果。按“不重复已有实验”原则，不再照搬 evidence fusion 筛选；若未来要检验，必须先提出能与旧试验区分的新机制，并隔离 fusion 变量。当前没有足够证据支持直接开启新的融合筛选或 reranker。

## 后续 Sinkhorn screen 更新（2026-12-12）

在同一 fragment checkpoint 上完成 independent control 与 Sinkhorn inference treatment 的 64 张 validation 配对 screen：两臂均为 1/64、3/64、5/64 Top1/5/10；Sinkhorn 没有纠错或新增 Top-5/Top-10 命中，且 evaluator inference-time 字段更慢。两臂 Top-1 候选有 15/64 张改变，只有一张已有 Top-5 命中从 rank 5 到 rank 4，未改变命中 cutoff。

当前 checkpoint 的 `run_config.yaml` 显示训练映射为 independent、`fragment_mapping_loss_weight=0`、projected presence/type loss 各为 0.5 且仅在 `projected_pairs` 上监督，trust gate 关闭。故本次 Sinkhorn 是推理时 assignment 分布切换，而不是在 Sinkhorn 下训练并验证的模型；trace 看到 coverage 和 edge-correction 幅度下降，但 class-probability change 与 argmax flips 几乎相同。这个结果支持“输出映射改变但已训练修正器没有明显转换成概率/排序变化”的观察，不能单独证明 Sinkhorn 训练无效，也不能证明分布不匹配是原因。完整指标、逐谱图结果和哈希见 `experiment_records/fragment_sinkhorn_mapping_screen_20261212.md`。

**未启动下一轮训练。** 当前历史证据里，关系一致性加权与映射推理 screen 都没有 Top-k 改善，tier-aware candidate prior 尚未作为局部图训练目标实测。若继续，候选的新单变量方向是只在局部图 supervision 的 candidate prior 中传入软 evidence-tier 权重，关系损失保持原样；该方向须先检查现有产物确认没有同配置实验，再按小规模 train/validation 方案预登记后执行。没有验证收益前不扩大训练、不运行 test 或 MCES。
