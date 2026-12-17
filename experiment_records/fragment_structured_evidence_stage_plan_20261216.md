# 碎片证据结构化改造：分阶段执行目标

本文件是当前执行计划。保持既有四步主流程：①峰间关系，②每峰四槽局部碎片，③局部到母体映射，④碎片证据修正 Base diffusion。**主流程不变不等于内部算法、训练策略或数据结构不变**：关系可改成候选条件化学习，四槽可改匹配和联合损失，映射可改整组分配，修正器可改输入、结构和训练目标。允许为这些改动调整模块间接口，但每一步仍承担原来的功能。设计依据与候选方法见 `fragment_branch_inplace_revision_20261216.md`。

日期：2026-12-16。研究前提：训练注释器枚举的母体子结构视为正确标签；同一峰允许多个正确解释。Base36 diffusion 与谱图编码器固定。目标是在每谱 100 条生成链内，提高完整分子 exact candidate-pool coverage，并使 Top-1/5/10 不退步。所有方案只用 train 训练、validation 选择；test 不用于调参。

## 当前进度与采纳决策（2026-12-17）

| 阶段 | 当前状态 | 决定 |
|---|---|---|
| A 生成基线 | 已完成64谱×100链固定筛查，Base36 与旧 Stage-3 pool exact 都是8/64，Top-1/5/10无净变化 | 不扩至876谱；需等完整联合 treatment 后再做配对小样本生成 |
| B 四槽局部图 | 候选—槽匹配512-batch配对和 membership 权重配对已完成，均未改善完整图/映射指标；每臂仅一个新增训练epoch。下一项固定同一初始化比较三epoch、每epoch约三分之一训练记录呈现的收敛配对 | 先判断新增监督是否只是尚未收敛；若匹配 treatment 仍不胜 control，则继续保留默认关闭，不进入 C/D/E 联训 |
| C 峰间关系 | 候选条件化关系损失通过训练 smoke；峰对上限16的训练 smoke 比64约快2.4倍 | 关系模块可留作实验组件；16只代表训练开销更低，准确率未验证，不升为正式默认 |
| D 映射与support | 多轮映射、来源和校准审计已完成；unmatched CE 32步使验证F1 0.7426降至0.7033；matched-only assignment 128步使验证F1 0.73549降至0.73395。来源分层在独立 validation 364 谱复现了小范围高 precision 组合 | 两种新增映射loss保持关闭。高来源组可作为E的软证据输入候选，但覆盖约1.17%、边precision约22.3%，D未验收 |
| E 修正器 | 尚未开始来源特异联合训练。旧修正器在独立验证后半段高来源组301条边中没有argmax更改；整体支持边4次更改，3对1错 | 保留原Base残差修正和采样逻辑；高来源分层仅作为软输入候选，需新修正器验证纠错/误改和NLL后再决定 |

**目前可采纳**：冻结Base diffusion和谱图编码器；保持四模块大流程；保留候选—槽一对一、候选条件关系、unknown遮蔽等实现作为实验路径。**目前不采纳为已验证的精度改进**：atom-type CE 0.25、unmatched CE、大 dustbin bias、matched-only assignment CE、基于峰数或confidence的硬gate、硬全谱搜索/重掩码。可在E的有界残差实验中测试 `effective_independent_peak_count≥3` 且 `mapping_confidence∈[0.5,0.75)` 的组合特征，但只作为软 gate 输入；其独立验证投影正边 precision 为22.3%，覆盖1.17%，且旧修正器没有在该组产生argmax纠错。尚无新一轮碎片分支分子生成的Top-k或pool-exact提升数据。

**B阶段新增核验（2026-12-17）**：旧Stage-3 checkpoint在train/validation随机各512谱上，预测canonical槽图对注释诱导子图类型均为0命中；每峰注释通常包含多个不同图类型，因此旧槽重复不能归因于“标签只有一个结构”。候选—槽路径代码将同一候选的多个occurrence mapping先边缘化/平均，再对候选与四槽作注入式匹配，“每个occurrence独占一个槽”的先前猜测不成立。随后固定Stage-3初始化、seed42、batch16、128批次，control/treatment仅切换候选—槽匹配，validation固定128谱复核。Treatment的键存在F1与条件键型准确率小幅提高，但active F1、元素准确率下降，active exact由15/2,905变为0/2,905，canonical图类型仍0命中。故该短程实验不支持直接采纳，也不足以否定充分训练后的潜力。详细结果见 `stageB_annotated_graph_type_audit_20261217.md` 和 `stageB_candidate_slot_pair_20261217.md`，原始审计在 `remote_stageB_slot_graph_type_audit_20261217/`、`remote_stageB_candidate_slot_pair_20261217/`。下一步检查active与bond损失之间的梯度/校准和候选覆盖，再预登记单因素实验；不进入D/E或分子生成。

**512-batch 配对复核（2026-12-17）**：同一初始化、seed42、batch16，control与候选—槽 treatment 各训练512批（8,192样本），唯一开关仍为候选—槽匹配；validation使用与128-batch配对相同的固定128谱。Control/treatment oracle active F1为0.69747/0.69270、元素准确率0.75090/0.75123、键存在F1 0.23620/0.23251、条件键型准确率0.20571/0.20073；两组注释图类型命中仍为0/1,097。相对各自128批，两组都有改善，说明训练量影响结果，但 treatment 未超过 control。峰值显存14.59GiB，无FP32 retry/OOM；参数变化限于碎片编码器。故候选—槽匹配保持实验开关，不提升为默认。当前不再单纯增加训练步数，下一步应以同一batch记录各损失头概率校准和梯度贡献，定位局部活性与键预测的具体瓶颈。结果见 `stageB_candidate_slot_pair_512_20261217.md`，原始JSON位于 `remote_stageB_candidate_slot_pair_512_20261217/`。

**局部损失梯度诊断（2026-12-17）**：在512-batch candidate-slot treatment checkpoint上，对固定train reservoir的4个batch×16谱计算独立损失对共享局部编码参数的梯度。active vs parent-membership cosine 四批平均为-0.607，3/4批为负（-0.80至-0.88）；active vs bond-presence平均+0.123，active vs conditional bond-type平均+0.396。只覆盖272,896个共享参数元素、64谱，未更新参数，故只能作为提出实验的线索。已增加默认关闭的分项梯度审计开关。下一项严格配对检验 membership loss 权重1.0与0.5，候选—槽开关两组均启用，固定512批和同一validation 128谱，并同时报告映射质量。若无改善则恢复默认1.0，不按梯度余弦直接定权。细节和原始数据见 `stageB_loss_gradient_audit_20261217.md`、`remote_stageB_loss_gradient_audit_20261217/train_treatment512_seed43.json`。

## 总目标与实验协议

保留“峰间关系→四槽局部图→局部到母体映射→扩散修正器”的功能顺序和冻结的 Base36/谱图编码器。下面的算法与损失是首选实施方案，不是不可变的接口规格；若 A 阶段证据指向更合适的同模块算法，可在编码前修改并记录理由。吸收联合设计稿中的两项原则：**同一条生成链所用的多峰局部图应彼此相容；修正应定位在证据确实覆盖的位置。** 相容性由现有关系模块和四槽 choice 共同负责，不新增独立的全谱解释搜索模块。B 至 E 是可分别实现和检查的工作包，但最终形成**一个联合训练 treatment**；不要求每个中间工作包单独提升 exact 才继续。

统一对照：冻结 Base36 和谱图编码器；固定输入顺序、每谱 100 条链、seed、扩散日程、终点最多 32 次尝试、过滤、去重和排序。最终比较 Base36、旧 Stage-3、联合修改后的碎片分支。主要指标为逐谱 exact pool hit 和 Top-1/5/10；另报新增、丢失、净变化及配对置信区间。局部图、关系、映射、边 precision/recall、validity 和 formula match 用于排错。只用 train 训练、validation 选方案；16 条仅作运行检查。

## 阶段 A：建立可归因的基准（不训练）

**目标**：明确 Base36、现有 Stage-3 的完整分子差异，以及证据在哪一步失效。

1. 核对检查点、配置、输入及注释 ID、代码提交和随机流；读取已有 trace。首轮固定 64 条 validation 谱、每谱 100 候选，复用已完成且协议匹配的 Stage-3 arm，只补跑 Base36 arm。该 64 谱结果是阶段筛查，报告分母和不确定性，不外推成全量结论。
2. 对逐谱新增/丢失 exact、高相似 miss，按原始 `candidate_index` 对齐，记录峰、slot、局部图、choice、mapping、投影边和修正前后概率；不可按最终排名行对齐。
3. 输出错误归因表：候选局部图缺失、槽选择、跨峰解释冲突、映射、投影、修正器、采样/解码或无法判定。另检查旧证据是否把同一峰互斥槽、冲突峰对或高熵映射混合到同一母体边。对非 exact 图先做同构/图匹配，不直接按原子下标比较。

**交付**：配对指标 JSON、逐谱迁移表、可复现 trace 清单及错误归因表。只有 64 谱筛查显示值得继续时，才决定是否补齐其余 validation 谱。A 与 B/C/D 的数据契约设计可并行准备；A 的结果决定联合训练时重点监测哪类错误，不阻塞实现。本轮 64 谱筛查中 Base36 与旧 Stage-3 的 exact pool 均为 8/64，Top-1/5/10 净变化均为 0，当前不补跑剩余 validation 谱。结果记录见 `stageA_fixed100_screen_result_20261217.md`。

## 阶段 B：四槽局部图的完整性与选择（模块②）

**目标**：保留每峰四槽、元素/活性/局部键/choice/confidence 各预测头；让一个槽形成完整一致的局部图，并分清“槽能否预测”与“choice 能否选中”。

**已完成的基线审计**：用 `src/audit_fragment_slot_graph.py` 对随机 train 和 validation 各 512 谱做固定 checkpoint 审计。候选图完整命中均为 0；按候选映射和训练匹配方式计算的活性原子集合完全命中为 1.04% 和 1.36%；槽对重复比例为 42.8% 和 45.0%。choice 熵为 1.3845（四槽上限 1.3863），槽概率几乎固定。oracle 最优槽/映射下，活性 F1 约 0.66、元素准确率约 0.78、键存在 F1 约 0.23、键型准确率约 0.20。审计方法、分母和限制见 `stageB_slot_graph_audit_20261217.md`。由于 train/validation 趋势一致，不做完整 train 扫描，也不跑 876 谱生成。

**choice 指标解释修订**：choice 熵接近最大值单独不能证明学习失败。若一个峰有多个等权有效候选，多个槽都承载候选是合理结果。真正要检查的是槽是否学成相同图、每个候选是否能分配到独立槽，以及候选映射后验和 choice 是否校准。本阶段不会强制 choice 变尖锐。

**执行算法与顺序**

1. 先修正候选到槽的训练分配。对每峰不同候选图与四槽做置换不变的一对一匹配，同一候选的多个原子映射在候选内部边缘化。候选超过四个时以可复现的训练随机流均匀抽选四个，跨训练步更新抽样，避免总是训练列表前四项。验证时按候选质量稳定选取最多四个。未匹配槽、无候选峰和未覆盖原子对保持 unknown，不构造负例。每个候选的多个原子映射在候选内等权边缘化；候选质量继续监督 confidence，并用于验证阶段超过四个候选时的确定性裁剪。由于本阶段把所有候选作为有效标签同时拟合，不把候选质量再当作“只需解释其中一个候选”的混合先验。
2. 一对一槽分配后，用同一候选映射监督活性、元素、键和公式头，避免各预测头独立挑选不同槽。新增 `local_active` 直接监督。仅对映射明确覆盖的局部位置构造正负标签，其他位置遮蔽。汇报活性 P/R/F1，按候选映射的元素准确率和完整命中。
3. 拆开局部键“是否成键”和“成键时键型”。候选覆盖原子对内，无键是明确负例，有键是正例；范围外遮蔽。采用谱图内正负平衡和成键条件下的键型损失，控制类别不平衡。检查正负梯度、键存在 P/R/F1 及键型准确率。首轮不大幅改变元素损失权重，公式及允许价态先作软一致性损失和审计，不用于硬过滤。
4. 用候选—槽匹配的后验监督 `choice` 和 confidence，槽编号保持可置换。只对有候选的匹配质量计算选择目标，不能将未匹配槽作为化学负标签。训练前后记录 choice 熵、概率方差、候选图重复率、候选到槽后验及 choice-selected 完整图命中；不以 choice 熵下降作为单独晋级条件。
5. 约束同一槽的局部图内部自洽：非活性节点不得形成有效键；元素计数与候选公式相容；局部键满足允许价态。多候选峰由一对一分配提供槽间多样性，不再另加可能与化学候选冲突的强 diversity loss。
6. 依次执行 CPU 标签与边界测试、单 batch 前后向与梯度检查、旧 checkpoint 加载、zero-evidence 回退、16 谱运行和显存检查。通过后才启动 GPU 训练。训练只使用 train，validation 仅按预先记录指标选择。首轮训练成功后先做至多 64 谱、每谱 100 链的配对筛查，再依据速度和收益决定是否扩展。

**交付**：候选—槽匹配损失、活动/元素/边的掩码标签、置换不变性与梯度测试、逐链 slot 来源记录和小样本运行报告。完成条件是标签、梯度、槽选择和重放正确；分子级收益在联合 treatment 后评估。

**代码状态**：已加入可配置开关 `model.fragment_candidate_slot_matching_enabled` 和 `model.fragment_local_active_loss_weight`。开关关闭时沿用旧边缘化；开启时用 injective assignment 的 log-marginal loss，候选映射在候选内边缘化，候选多于槽数时训练随机采样、验证稳定裁剪。局部活性由 Hungarian 对齐产生的映射节点直接监督，正负项在每个候选/槽内平衡。训练日志新增 `L_fragment_local_active`。本地和服务器 conda 环境的 8 项定向测试通过。真实 GPU smoke 已完成 2 谱与 16 谱各一批的前后向和 optimizer 更新。16 谱 batch 耗时约 4.90 秒，峰值分配显存 6.18 GiB；完整检查点键不变，40 个变化张量都在碎片编码器，Base diffusion 和谱图编码器保持不变。细节见 `stageB_slot_matching_smoke_20261217.md`。该值不是推理速度。阶段 B 算法验证通过，按 B/C/D/E 联合训练要求，暂不单独长训 B，下一步实现阶段 C 的候选条件化关系。

## 阶段 C：候选条件化峰关系（模块①）

**目标**：让“共享/包含/中性丢失”附着于一对候选碎片解释，而非候选笛卡尔积的平均标签。

1. 复用现有五通道 `relation_head` 和每峰 `slot_embedding`，不新增关系网络参数。对一对峰的四槽嵌入按槽对构造关系特征，再调用同一个关系头得到 slot-pair logits。共享通道在交换峰后对称；包含和中性丢失保留方向。这些 logits 在训练时只对选中的监督峰对按需计算，避免为全谱所有槽对建立稠密预测张量。
2. 由阶段 B injective assignment 后验给每个候选槽位权重。对候选结构映射对计算 Jaccard 共享度、两个方向的集合包含；中性丢失按离子公式元素差和同一 precursor/ion mode 判断，公式缺失时两个中性丢失通道遮蔽。质量差相近本身不构成正标签。
3. 对一个峰对，先分别按候选 ID 汇总映射。候选结构映射在组内等权边缘化，候选—槽后验与另一峰的候选—槽后验相乘，得到槽对责任度。逐个候选结构对计算五通道 masked BCE，再按候选结构对平均。这样不同有效解释可以在不同槽对上表达，避免让同一峰级关系向量拟合互相矛盾的候选标签。多个映射解释不作为硬负例。
4. 每谱最多抽取 64 个有注释的峰对，每个候选对首轮随机抽取一个映射组合；训练使用固定全局 seed 控制的随机流，validation 确定性抽样。无候选或未匹配槽保持 unknown。确认阶段 B 槽匹配开启时才允许此关系损失，避免缺少候选—槽后验。
5. 当前只训练候选条件化关系分数并保留原峰级关系表示用于消息传递。后续 B/E 接入候选对相容性时，复用同一 slot-pair logits；不新增全谱搜索，不将未经验证的关系分数变成硬过滤。
6. 验证候选/槽顺序置换、峰对交换后的方向标签、共享通道对称性、unknown channel 梯度遮蔽和单 batch 前后向。随后比较旧峰级平均关系与候选条件化 relation loss、候选对校准和槽间冲突，不以 relation loss 单独宣称分子 exact 提升。

**交付**：候选对标签及冲突审计、关系损失实现和可复现样例。此阶段不引入碎裂树搜索或新峰编码器。

**代码状态**：本地已实现候选条件化关系损失原型，复用旧 `relation_head`，在候选槽对上计算方向关系，并以阶段 B 后验边缘化；默认关闭，配置项为 `model.fragment_candidate_conditioned_relation_loss_enabled`。训练输出包含候选关系对和映射观察计数。测试覆盖候选/槽顺序置换、峰对交换后的方向标签、共享通道对称性、unknown 中性丢失通道梯度遮蔽和真实双峰 fragment loss 前后向，11 项定向测试通过。关系头按峰对批量化后，服务器 16 谱真实 batch smoke 在峰对上限 64 时覆盖 2,384 个观察、耗时 19.32 秒；同一配置、上限 16 时覆盖 874 个观察、耗时 8.02 秒，吞吐约提高 2.4 倍，峰值分配显存均约 6.18 GiB。共享 GPU 当时利用率为 100%，计时可能受其他作业影响。该实验只验证单 batch 训练开销，不能说明推理速度或分子准确率不变。正式训练的峰对上限尚未决定，不能仅据此把 16 设为默认。脚本支持 `STAGEC_PEAK_PAIR_LIMIT`，冒烟默认 16。记录见 `stageC_candidate_relation_smoke_20261217.md`。目前不运行 876 条生成，待 B/C/D/E 联合 treatment 完成后先做小规模配对验证，再按速度和效果决定是否扩大。

## 阶段 D：完整映射与三态 support（模块③）

**目标**：一套局部图对应一套相容母体映射；support 能区分真实支持、明确排除和未知。

1. 在 train 标签上测当前映射定位、完整映射 exact、碰撞、未匹配、熵和投影边 precision/coverage；区分同峰重复假设与独立峰来源。建立来源级 reliability 曲线。先报告 any-slot 与 selected-slot，避免把注释集合约束下的局部行排序误称为完整映射准确率。
2. 保留当前 query/key 映射头；对每个选中槽的活性原子求带元素兼容、局部键/母体邻域相容、容量和 unmatched 的完整 assignment。不同峰可映射到同一母体原子；同一局部图内部保持一对一。对称等价映射在训练中边缘化。训练与推理使用同一定义，不原样重复 bare Sinkhorn 或贪心 joint mapping。
3. 每个母体原子对保留三态：完整已映射局部图明确有键、明确无键、未覆盖；另保留独立峰数、假设分歧和匹配置信度。投影记录 `(peak,slot,mapping)` 来源及对应的跨峰相容分数；同峰多个槽或同一槽的等价映射不能重复累计为独立支持。不可把无 support 当负证据。

**交付**：完整 assignment、投影来源及校准报告。兼容旧 `edge_evidence/edge_support` 字段，新增明确有键、明确无键、未覆盖、独立峰数、映射置信度和假设冲突字段；这些直接作为阶段 E 的输入。

**基线审计状态**：已对旧 Stage-3 `control/last_epoch.pt` 在 train/validation 各 512 谱完成只读审计。映射定位 Top-1 均约 41.6%，Top-4 为 83.6%/85.5%。旧报告约29.3%的 `mapping_unmatched_fraction` 实际使用 `1 - selected top-k mapping mass`，混合了 dustbin、容量竞争移除与 top-k 截断，不能当作显式 unmatched 比例；后续128谱复核已按质量来源拆分，详见下文及 `stageD_tristate_support_reaudit_20261217.md`。投影 bond-presence precision/recall 分别约 14.4%/49.6% 和 14.6%/49.9%；在注释覆盖区 precision 约 16.9%/17.2%，未覆盖区约 8.2%/8.7%。confidence 分箱有排序趋势但最高分箱 precision 约 18.6%至24.3%，当前 learned trust scale 几乎是常数。现有 `mapping_localization` 使用注释真 atom set 对局部行做 Hungarian 对齐，不能解释为无注释完整映射 exact；capacity projection 后的 collision mass 接近零也不是正确 assignment 的证据。本审计约耗时35分钟，详情和边界见 `stageD_mapping_support_audit_20261217.md` 及 `remote_stageD_mapping_support_audit_20261217/` 原始 JSON。此前 capacity 与 Sinkhorn 的64谱筛查均无 exact 增益，不直接重复硬约束方向。此处没有运行876条生成。

**完整映射探针结果**：已新增 `src/audit_fragment_joint_mapping.py`，train/validation 各128谱。selected-slot independent top-1 的 parent atom-set F1 为66.6%/69.3%，exact仅0.048%/0.060%；离线 injective assignment + unmatched 将 F1 提至73.4%/75.7%，主要靠 recall 升至89.5%/94.9%，但 exact仍仅0.145%/0.030%。Independent selected mapping 有约30.8%/32.8%的重复 parent assignment。any-slot 与 selected-slot差距小。离线 assignment 使用固定 unmatched score 0，未训练也未复现 partial-Sinkhorn 迭代，不接入推理。预登记的 unmatched score `-1,0,1` 网格中，train 选出的0在 validation 与其它值的 atom-set exact 持平，停止阈值扫描。随后新增 Murty top-4 整组 assignment 审计：selected-slot top-4 加权 atom-set F1 为73.45%/75.71%，与单 MAP 基本一致；exact 仍为0.145%/0.030%，top-4 内平均有效假设数约3.97，但平均只有1.60/1.42种 parent atom set。它只用 unary query/key 分数，未进入生成模型。结果见 `stageD_joint_mapping_probe_20261217.md`、`stageD_joint_topk_mapping_audit_20261217.md`、`remote_stageD_joint_mapping_probe_20261217/`、`remote_stageD_joint_topk_audit_20261217/` 和 `remote_stageD_mapping_threshold_sweep_20261217/`。结论是多方案枚举本身未增加映射质量；下一步需将局部键与母体 clean-graph 键概率相容性纳入整组打分，并验证来源级冲突，不把 atom-set F1 等同分子 exact，也不直接启用硬 MAP。

**来源峰数接口与筛查结果**：projection reliability 新增 `edge_independent_peak_count`，先在每个峰内合并所有槽/候选映射到同一母体边的质量，再将单峰贡献截断到 `[0,1]` 后跨峰相加。因此它是分数型“有效独立支持峰数”，弱/弥散映射只贡献部分质量，同峰多槽不会重复计成多条独立来源。旧 `edge_supporting_peak_count` 保持原语义。现有 trust gate 可选增加归一化 log 有效峰数输入，配置 `correction_trust_gate_peak_count_feature_enabled` 默认关闭，因此默认推理、残差 MLP、12维 gate 和旧 checkpoint 均不变。开启时从旧12维 gate checkpoint 初始化，会复制原输入权重并将新列置零，初始化时 gate 输出与旧 gate 相同。改动的定向服务器测试通过。旧 structured-diffusion 全测试在当前代码与改动前 `6e42000` 基线上均有相同的4项失败、1项错误，详情见 `stageD_effective_peak_support_audit_20261217.md`。

train/validation 各16谱的只读筛查显示，旧饱和 coverage 的 P50/P90 均约为1，而有效峰数保留动态范围。预测正边按有效峰数分五组后的真键 precision，train 为0.147/0.132/0.117/0.117/0.148，validation 为0.154/0.107/0.125/0.144/0.181。train 非单调，样本量有限，尚不能证明峰数越多边越可信。因此 gate 特征继续关闭，不进入 Stage E 联合训练；下一步在 train 上联合分析峰数、映射熵、候选冲突和边正确性，再用 validation 独立复核。详细统计和限制见 `stageD_effective_peak_support_audit_20261217.md`，原始结果在服务器 `experiment_records/remote_stageD_effective_peak_support_20261217/`。不做 gate-only 重训。

**128谱固定分箱联合复核**：在同一旧 Stage-3 checkpoint 上，train/validation 各128谱，按固定阈值交叉分析有效峰数×映射置信度、有效峰数×候选间隔、有效峰数×跨峰一致性，并同时报告 pooled-edge 与 per-spectrum 等权 precision。有效峰数本身没有呈现稳定跨划分收益；候选间隔几乎塌缩在0.0158附近，跨峰一致性 P50 约0.983–0.984且多数正边均处于最高桶，二者当前几乎不能区分冲突。mapping confidence 的部分分箱只表现小幅、且 pooled 与谱图等权结果不完全一致的相关。故不把这些量当可信概率，gate 输入继续关闭。详细表格见 `stageD_joint_source_strata_audit_20261217.md`，原始结果在服务器 `experiment_records/remote_stageD_joint_source_strata_20261217/`。该诊断仅针对旧 Stage-3 权重，不代替 Stage B/C 新训练后的复核。

来源质量诊断子项完成，但 Stage D 尚未整体交付，不能据此视为进入 Stage E。已核对旧 Stage-3 配置的 B/C 开关默认关闭，随后以显式 overrides 跑通16样本、单 optimizer update 的 B/C 组合训练 smoke：候选槽匹配与候选条件关系均进入 loss，观察874个候选关系对，峰值显存6.18 GiB；Base diffusion 与谱图编码器冻结。该 smoke 不含 D 的新 assignment，也冻结 correction head，不能代表 B/C/D/E 正式联合训练。记录见 `stageBCD_joint_route_smoke_20261217.md`。一次 `--epochs=1` 的 warm-start 空跑因 checkpoint epoch=14 而没有训练步，已保留独立目录并在记录中披露，后续有效 smoke 以 `--epochs=15` 执行一轮。下一步仍按 Stage D 交付实现/核验完整 assignment、明确有键/明确无键/未知 support 与来源 trace，不启动64/876谱生成。

**来源 trace 对齐**：发现可选 greedy `joint_fragment_mapping` 投影使用 argmax assignment 和 joint slot weight，但 trace 曾按原始 top-k mapping 重建来源。代码现在输出并让 trace 读取实际 `edge_mapping_indices/weights` 与 `edge_projection_slot_weight`，并单独报告实际投影的 assignment collision；原 top-k mapping 仍保留作 entropy 诊断。服务器两项定向测试通过。该修复只保证 trace 和现有投影一致，不使 greedy joint path 成为有效完整 assignment；完整一对一映射、unmatched 和来源分歧仍未交付。详情见 `stageD_projection_trace_alignment_20261217.md`。不改默认采样或模型参数，不训练、不生成。

**三态 support 与映射质量分解复核**：已在服务器拉取本地提交 `543d84a`，新增 `edge_coverage_support` 和始终可审计的原始 `edge_negative_support`，默认 unsigned corrector 的 `edge_evidence/edge_total_support` 语义保持不变。映射质量分别输出 dustbin、容量移除、top-k 剪枝及总未分配质量；定义满足 `unassigned = dustbin + capacity_removed + topk_pruned`，而 `explicit unmatched = dustbin + capacity_removed`。train/validation 固定顺序各128谱、旧 Stage-3 checkpoint、timestep=100 的只读复核得到 explicit unmatched 13.14%/15.91%，总 unassigned 26.93%/29.06%；旧512谱报告中的29.28%只能视为旧定义的总缺失质量，不能称显式 unmatched。global 投影正边 precision/recall 为14.27%/46.93%及15.28%/53.32%；注释覆盖区 precision 为16.23%/18.09%，未覆盖区为9.23%/9.13%。候选间隔仍塌缩在0.0158附近，跨峰一致性 P50约0.984，trust scale仍接近常数约1.005，因此不能据此打开 gate 或进入 Stage E。原始输出见 `remote_stageD_tri_state_reaudit_20261217/`，解释见 `stageD_tristate_support_reaudit_20261217.md`。编译和4项服务器定向测试通过；没有训练或分子生成。Stage D 仍未整体验收，整组 assignment 目前只有使用 unary 分数的离线 k-best 诊断，下一步仍需加入局部键—母体 clean-graph 相容性及来源分歧核查，不能将本次接口分解审计或 top-K 输出当作阶段完成。

**top-K 整组映射诊断**：本地新增 Murty k-best 审计器，服务器直接执行7项单测均通过，并完成 train/validation 各128谱的旧 checkpoint 诊断。top-4 内方案平均有效数约3.97、第一方案权重约0.274，但它们是 top-4 内条件归一化权重。top-4 加权 atom-set F1 与 unary MAP 几乎相同（0.73448/0.75711 对 0.73435/0.75705），exact 同为0.1446%/0.0300%；平均不同 parent atom set 仅1.60/1.42。说明仅多保留 unary 排名前列的整组映射没有带来可测量的候选映射质量提升。实现和结果见 `stageD_joint_topk_mapping_audit_20261217.md` 与 `remote_stageD_joint_topk_audit_20261217/`。这个审计不改生产投影。后续应把局部键与 Base clean-graph 键概率相容性纳入候选整组映射能量，并按 train 选取方法、validation 复核，同时审查不同峰来源的冲突；在此之前不进入 E。

**局部键相容项筛查**：离线 beam 在每行限制 top-8 parent 候选、beam width=16，组合 mapping unary 分数与局部键预测/Base clean-graph bond distribution 的 pairwise log-overlap。train 128（4,149候选组）先测相容权重0.25/0.5/1.0，再测0.025/0.05/0.1，并加入相同 beam 的weight=0控制。受限 beam 控制本身F1为0.72744、exact 1/4,149，低于完整 unary Murty top-4 的F1 0.73448、exact 6/4,149；相容权重范围内F1仅0.72736–0.72768，exact均为1/4,149。故当前旧 Stage-3 权重下没有证据支持 pairwise bond 项进入 validation 或生产路径。曾有4谱 validation smoke 显示轻微F1变化，但exact为0，不纳入选择。报告和原始JSON见 `stageD_bond_aware_mapping_screen_20261217.md`、`remote_stageD_bond_aware_audit_20261217/`。Stage D 仍未验收，mapping 整组算法需在减少搜索截断、能处理来源冲突的条件下继续评估。没有正式 validation 网格、训练或分子生成。

**显式 unmatched 映射监督 smoke（2026-12-17）**：发现 partial-Sinkhorn assignment 有 dustbin，但原 mapping CE 只监督 Hungarian 匹配到 parent atom 的局部行，没有直接训练映射头将未匹配局部行送入 dustbin。新增默认关闭开关 `fragment_mapping_unmatched_supervision_enabled`。对有效候选，Hungarian 匹配行使用 parent atom 类，其他局部行监督为 dustbin；matched/null 两组分别平均后等权合并。复用既有 logits，不新增模型参数；assignment logits 只由训练 `project_edges=False` 路径返回。旧 checkpoint 与默认训练语义不变。服务器16谱、一个 optimizer update 的 B/C/D-loss smoke 完成：`L_mapping=4.2766`，`L_fragment_raw=11.2189`，耗时6.60秒，峰值显存6.18 GiB，FP32 retry/OOM均为0；40个变化张量全部在碎片编码器，Base diffusion 与谱图编码器未变化。定向测试本地及服务器均9/9通过，服务器 conda 环境没有 pytest，使用 importlib 逐个直接执行测试函数；服务器 py_compile 通过。该结果只证明监督路径和梯度可运行，不证明 mapping 或分子准确率提升。尚未对 unmatched 预测做 calibration、候选级 assignment exact 或 validation 复核，Stage D 仍未验收。细节见 `stageD_unmatched_mapping_supervision_smoke_20261217.md`。

**unmatched 映射质量与 dustbin 校准复核（2026-12-17）**：同一128谱 train/validation fixed subset，比对 B/C one-update control 与 B/C/D unmatched-CE treatment。原生 partial-Sinkhorn final logits 重放 dual 并用 Hungarian 做 injective global map，bias=0 下 F1 为 train 0.72816→0.73743，validation 0.75441→0.75460；exact 为 train 5/4,149→6/4,149，validation 1/3,334→3/3,334。方向偏向更高 recall，但样本极少、只有一次 optimizer update，未证明稳定收益。真实 dustbin 校准显示训练标签 null 比例51.85%/56.22%，而bias0下 B/C/D dustbin均值仅1.87%/2.75%，Brier仍约0.49/0.52。train选出的 bias=10 可把 candidate-balanced Brier从0.4725降至0.1095，validation为0.1129；但原生整组MAP F1降至 train 0.61526、validation 0.63667，exact变为1/4,149和0/3,334。结论是dustbin概率校准和映射集合质量并不等价，禁止直接以大bias作硬弃配。bias=0的显式 unmatched loss需经过足够步数的严格配对 B/C control 和候选级指标验证；本轮不进入E、不跑64/876谱生成。审计器新增校准及原生global MAP统计，定向测试本地/服务器12项通过。详见 `stageD_unmatched_mapping_comparison_20261217.md` 和 `remote_stageD_unmatched_audit_20261217/`。


**32步配对验证（2026-12-17）**：在完全相同的 Stage-3 初始化、seed=42、batch=16、32批次和 B/C 配置下，只切换 `fragment_mapping_unmatched_supervision_enabled`。两臂均到 epoch15/global_step5988，训练512样本；control 的 `L_mapping=1.8609`，treatment为2.4017。用固定 train/validation 各128谱、timestep100、bias0、score0评估原生 partial-Sinkhorn global MAP。

| 划分 | 方案 | Precision | Recall | F1 | Exact | 候选组 | 重复率 | unmatched比例 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | control | 0.6543 | 0.8217 | 0.7126 | 3/4,149 | 4,149 | 27.49% | 4.21% |
| Train | unmatched CE | 0.6551 | 0.7701 | 0.6858 | 5/4,149 | 4,149 | 37.09% | 26.73% |
| Validation | control | 0.6548 | 0.8877 | 0.7426 | 2/3,334 | 3,334 | 28.57% | 5.69% |
| Validation | unmatched CE | 0.6564 | 0.7991 | 0.7033 | 3/3,334 | 3,334 | 40.81% | 30.65% |

该配对结果显示 unmatched CE 明显提高了 dustbin 概率校准（candidate-balanced Brier train 0.4842→0.2245，validation 0.4775→0.2043），但对 MAP 的影响是大量增加弃配、降低召回与 F1。验证 F1下降3.93个百分点，precision仅增加0.16个百分点，不能据少量 exact 组数宣称改善。因此**当前实现默认关闭，不进入 Stage E**。应保留概率校准诊断，下一步检查 unmatched 标签生成和行/候选权重是否与 assignment 目标一致，尤其排查注释只覆盖局部节点、同峰候选变体、多映射对称性造成的伪 null，再做更有针对性的 loss 形式和重新配对实验。代码与完整原始数值见 `stageD_unmatched_mapping_comparison_20261217.md`、`remote_stageD_unmatched_audit_20261217/bcd32_*_128.json`。GPU全程未OOM。

## 阶段 E：依据证据来源的修正器与联合验证（模块④）

**目标**：保留 `_correct_edge_distribution` 的 Base logit 加残差框架；只改变修正器输入、证据 gate 和可修正区域，再联合训练 B/C/D/E。

1. 输入 Base 当前键分布、已选局部图、完整映射、峰关系、正键/明确无键/未知、独立峰数及假设分歧；输出逐边残差及来源可信度 gate。gate 先判断完整来源是否可信，再控制其覆盖边的残差；跨峰候选冲突、高映射熵或局部图不一致时降低介入。仅有完整映射覆盖的边可被该碎片修正；未覆盖边的碎片残差为零。保持现有 valence projection 和采样器，不另加 FRIGID 式重新掩码生成。
2. Base36 和谱图编码器保持冻结。从已有碎片 checkpoint 初始化 B/C/D/E，联合训练一次。训练样本包含正常加噪状态及预先固定比例的 train split 模型生成状态；用 train 真值监督 corrected distribution，另计 Base 正确边的 no-harm 损失。损失权重、训练步数和一个 seed 预先固定。
3. 16 谱只检查形状、梯度、显存与逐链重放，并测一次推理耗时。若速度可接受，再在固定的 64 谱 validation 子集上与 Base36、现有 Stage-3 按相同 100 链协议配对；先看 pool exact，再看 Top-k、有效率、修正区域、净纠错/误改。64 谱同时用于确认质量和实际总耗时。只有 64 谱结果显示有稳定收益且耗时可接受，才扩展到 876 谱完整 validation，并以第二 seed 复核。若 16 谱或 64 谱的速度已不可接受，停止扩大样本数，先优化推理路径或保留较小验证规模。

**交付**：独立 checkpoint、模型结构说明、完整配对结果与逐边来源 trace。**晋级**：pool exact 可重复净增，Top-5/10 不退步；仅边 NLL 或有效率改善不算完成目标。成功后再分别关闭候选条件化关系/choice 相容、完整映射、明确无键和修正 mask 做归因消融。

## 执行顺序与当前起点

立即并行准备 A 的只读配对归因与 B/C/D 的 train 数据契约；依赖关系为 B/C 输出局部图及关系，D 投影其完整映射，E 读取投影并联合训练。每个工作包需通过接口、标签和重放检查；不为每包单独训练完整模型或等待 Top-k 提升。统一记录代码/数据/checkpoint 哈希、seed、样本顺序、候选预算、日志和退出状态。若联合 treatment 未达分子级闸门，使用逐链来源 trace 找失效接口，不自动增加槽数、候选数、修正强度或训练轮次。

## 两个可选想法的明确判断

### 全谱搜索器

这是**有价值的后备方案，不是当前首选主干**。SIRIUS 证明了从每峰互斥解释中选相容集合有用，但它主要优化碎裂树与分子式注释；本项目要从谱图生成完整分子，且当前四槽局部图和映射尚不够精确。若此时做硬全谱 MAP 搜索，局部高分错误可能变成整条链的强约束；搜索成本还会与峰数、槽数、映射方案数一起增长。现阶段先在模块①/②内采用**稀疏候选对相容分数 + 链级四槽选择**，借鉴全局一致性而不求唯一全谱最优树。

何时升级：若训练标签审计显示多个峰之间的相容关系能显著排除错误组合，而训练后的四槽预测有足够的完整图召回，但推理仍频繁选出相互冲突的组合，再将软关系协调改成有限宽度 beam 或因子图推断。升级仍发生在①/②之间，每谱仍只有 100 条生成链；beam 宽度与保留解释数按训练集预登记，validation 不扫描。若大多数错误来自局部图本身不在四槽内，搜索器无法凭空造出正确结构。

### 重新掩码生成

**不纳入当前路线。** FRIGID 的重新掩码依赖它的扩散语言模型和前向碎裂模型。本项目采用离散图扩散与逐步 logit 残差；局部重启会改变修正逻辑、采样轨迹和计算量，需要额外训练。当前只借鉴“证据定位具体错误区域”的原则，让现有修正器对有依据的原子对调整概率，不增加重新掩码模块。

## 具体数据契约和算法选择

以下是第一版可编码规格。字段可改名，但语义和来源不得在投影前丢失。

| 环节 | 输入 | 输出与约束 | 最低检查 |
|---|---|---|---|
| ①关系 | 有效峰对、各峰候选局部图/映射标签、m/z、离子解释 | 五通道关系分数；四槽候选对相容分数 `compat[k,l,s,r]`；`observed_relation_mask`。候选对损失在具体候选图上计算后边缘化 | 对称共享；方向包含正确；确认的包含式 loss 蕴含共享；质量差匹配不自动给正包含 |
| ②四槽 | 峰编码、①的关系表示、候选集合 | `local_atom_active/element/bond`、`choice`、`confidence`；每条生成链的 `selected_slot[k]` | 活性/元素/键自洽；同一峰每链仅一槽贡献；slot 选择可重放 |
| ③映射 | 选中槽完整局部图、当前母体节点及 clean-graph 键概率 | 完整 `assignment[k,s,u]`、unmatched、映射概率、正键/明确无键/未覆盖三态、来源索引 | 同一局部图内无碰撞；对称映射等价；同峰候选不重复计数；投影仅覆盖真实参与的原子对 |
| ④修正 | Base 键分布、③的三态证据与来源质量、①的冲突度、时间 | `delta_edge`、`trust_gate`、`corrected_prob`；无覆盖边的碎片残差为零 | 残差对称；无证据时严格回退 Base；可报告每个改动边的来源与净纠错 |

### 阶段 A 的定量审计表

在 train 计算：候选峰比例、每峰不同图数、局部图节点数分布、因 16 候选/16 映射/32 局部节点限制丢失的标签比例；每关系通道的候选对正负冲突率；完整图的 any-slot 与 selected-slot 命中；映射整组正确率/碰撞率；投影正键 precision/recall、明确无键 precision 和未覆盖率。validation 仅报告同样统计，不用于调整候选裁剪规则。每项同时按谱图、峰、候选三种分母报告，避免多候选峰支配均值。

### ①关系损失的第一版

对峰 `k,l` 的候选 `a,b`，先由训练注释计算 `y_klab` 五通道标签和关系是否可判定的 mask。模型关系头保留共享参数，但增加从槽表示生成的候选对分数 `c_klab`。损失为候选对上的 masked BCE；通过候选先验或可学习后验做 `logsumexp` 边缘化。候选权重必须在 train 上定义，不能把候选列表顺序当概率。若候选 `a,b` 在结构上不相容，`c_klab` 受对比损失降低；若仅关系未定，不当负例。对确认的包含式中性丢失增加一致性项，权重预登记。训练日志单独输出每通道损失和冲突比例。

### ②槽选择与训练目标的第一版

先把四槽与该峰候选图做置换不变的匹配。完整图损失由活性、元素、局部键、公式/原子数和局部价态组成；未启用原子对其键损失遮蔽。多个标签候选可匹配不同槽，但不强制四槽全用满。`choice` 由匹配后的候选集合监督，避免固定 slot ID 标签。推理先用单峰 `choice` 提议，再依据①的稀疏相容分数调整选择；把 `selected_slot` 固定于整条反向链。相容调整只处理实际存在的候选峰对，不让一个未定关系强制改变槽。记录单峰 choice、调整后 choice、最终选槽与跨峰冲突数，便于判断相容层是否真的工作。

### ③完整映射与 support 的第一版

在每个选中局部图内部形成 `active_local_atoms × (parent_atoms + unmatched)` 匹配矩阵。元素不兼容设不可选；分数含原 query/key 项及局部键对当前母体 clean-graph 分布的相容项。求一组容量为 1 的最大权 assignment；训练中对称等价匹配边缘化。若需要多方案，保留少数整组方案并让其权重和为 1，不能把每个局部原子的 top-4 结果独立相乘。已映射的两个活性原子之间：局部图预测有键则提供键型证据，预测无键则提供明确无键证据；其余母体对为未覆盖。对同一峰多个方案先在峰内归一化，再跨独立峰累计。记录每条母体边的独立来源峰数、最高质量来源、分歧和映射熵。

### ④修正器目标的第一版

**保持现有单个边残差 MLP 与融合公式。** 代码中的修正器目前读取 Base 键分布、归一化投影键型、母体节点表示、节点证据、累计 support、边界与时间，输出每个键类别的残差。可选 trust gate 已存在，但默认可关闭；没有它时主要靠累计 support 控制残差。已有 trace 显示 support 可铺满几乎全部母体边，所以单靠累计值缺乏选择力。修改重点是它接收什么证据、怎样信任证据、怎样训练其纠错行为，不增加第二个生成器或全图修复网络。

1. **改同一个 MLP 的输入。** 保留投影的键型分布，同时加入未归一化的正键质量、明确无键质量、覆盖概率、独立支持峰数、同峰候选分歧、跨峰一致性、完整映射置信度、局部图置信度，以及 Base 对该边的熵。归一化键型即使总支持极低也可显得很确定；增加这些量后，网络才能区分强证据、弱证据和冲突证据。所有质量字段由映射投影模块计算，并保留峰、槽、映射来源。
2. **仍输出一组键类别残差。** 对每条边，单独报告“有键相对无键”的残差方向，以及各键型之间的残差方向。明确无键只适用于完整映射覆盖的局部原子对；未覆盖不等于无键。训练和评估分别报告键存在 NLL、已成键条件下的键型 NLL，避免一种指标掩盖另一种失误。
3. **在现有 trust gate 位置学习介入程度。** gate 输入改为来源质量、候选冲突、映射不确定性、Base 熵及时间，输出 0 到 1 的缩放量；0 表示沿用 Base。gate 与残差 MLP 在最终 corrected 键分布的损失上联合训练，不把 support 数量直接当可信概率。训练期保持低覆盖边的连续梯度通路，避免硬 mask 让原本应投影却未投影的真键永远得不到信号；推理时对未覆盖边的碎片残差保持零。
4. **直接训练纠错与少误改。** 主损失是 corrected 分布对 train 真值键的 NLL。no-harm 项只作用于 Base 原本正确且高置信的边，惩罚修正后真值 NLL 超过 Base 的部分；同时统计错误边修正率，防止 gate 学成处处为零。高置信定义、损失权重与训练步数只在 train 上固定。训练状态包含标准加噪图和预缓存的 train split 模型生成状态，并分开报告两者的纠错及误改。
5. **保留原采样逻辑。** Base 价态投影、残差随时间的调度、每步去噪、终点尝试、过滤、去重和排序均保持现有设置。首轮不混入新的 ranked-valence、显式正向修复或时间窗口。trace 保存每条改动边的 Base/修正概率、gate、正键/明确无键/未知、最强峰槽映射来源及冲突数。

若此改动没有增加固定 100 链的 exact pool 命中，先看来源 trace：上游证据错、gate 信错、残差方向错，还是采样未响应概率变化。不能仅凭 edge NLL 改善宣布修正器有效。

## 实施与验证的检查清单

1. **数据契约与 CPU 样例**：固定若干有多候选、对称映射和中性丢失的 train 样本，保存原子集合及候选对真值。检查关系方向、负例语义和峰索引对齐。
2. **模块接口**：先保证①→②→③→④前向形状、mask、梯度及旧 checkpoint 加载；在 `fragment_evidence_control=zero` 时新分支必须回退到相同 Base 行为。训练前保存一次来源 trace，保证每条改动边能回溯到峰/槽/映射。
3. **联合训练**：冻结 Base36 与谱图编码器；从碎片 checkpoint 初始化可兼容权重，新头单独初始化。固定一个 seed、loss 权重、训练步数、on-policy 比例和输出目录。16 谱仅用于流程检查；训练完成后先按计划测16谱推理速度，再在速度可接受时跑64谱配对 validation。若映射算法筛查仍在阶段 D，先用128谱 train/validation 固定子集验证诊断方向，不提前进入876谱生成。
4. **配对评价**：相同输入顺序和随机流，按原始 `candidate_index` 比较 Base36、旧 Stage-3、新分支；报告 exact pool 和 Top-1/5/10 的共同命中、新增、丢失与净变化，以及 100 原始链的 validity/formula match 和去重后有效候选数。
5. **诊断与决策**：若 pool 增而 Top-k 降，先查旧排序对新增候选的位置；若 pool 不增，检查 any-slot 上限、实际选槽、完整映射、三态投影和 gate 介入率，定位首个失效接口。只有联合方案有收益才做模块消融；若误改集中于高置信 Base 边，优先检查 no-harm 与 gate 的训练定义。

## 成功与停止标准

主成功标准为 validation exact pool 净增，并且 Top-5/10 的配对变化不呈明确负向；第二 seed 复核后再决定是否用于最终测试。若只有局部图 F1、投影 precision、validity 或公式一致性改善，不宣称分子准确率突破。若正确局部图在四槽中的召回很低，优先修②；若召回高但选槽冲突多，优先修①/②的相容选择；若选槽正确而投影错，优先修③；若证据到达正确位置却误改 Base，优先修④。全谱搜索器仅在跨峰选择明确成为主瓶颈时另行评估；重新掩码生成不属于当前路线。


**unmatched 监督失败后的标签语义修正（待配对验证）**：32步实验中 dustbin Brier 改善、但验证 MAP F1下降3.93个百分点，unmatched fraction 从5.69%升至30.65%。回查 `_batched_candidate_local_losses` 后发现，针对某个候选的未匹配局部行会被直接设为 dustbin；然而这些行可能只是该候选碎片之外的未启用槽位，`local_active` 已有独立监督它们是否属于局部图。因此“本候选未映射”不能一律等同于“活性局部原子无母体对应”。已新增默认关闭的 `fragment_mapping_matched_assignment_supervision_enabled`，只在候选 Hungarian 对齐到的局部行上，以完整 parent+dustbin assignment logits监督母体原子类别，其余行在映射 loss 忽略、继续由 local-active loss 负责。新增定向梯度测试后，匹配槽位测试文件13项通过。配对脚本 `run_stageD_matched_assignment_pair_20261217.sh` 预设同一Stage-3初始化、B/C、seed42、batch16、128批次；等待服务器拉取后运行。此处只是针对现有结果提出并实现的可检验修正，未预称其提升；须先看128步配对及固定128/128 train/validation的映射审计，再决定 Stage D 是否验收。


**matched-only assignment 128步配对结果（2026-12-17）**：control 与 treatment 同 Stage-3 初始化、seed42、batch16、B/C设置，各128批、2,048样本。Treatment 仅对按当前 score Hungarian 对齐到已注释母体原子的局部行，以 full partial-Sinkhorn assignment logits训练 parent label；未匹配行在 mapping CE 中忽略。固定 train/validation各128谱、timestep100、bias0的 native global MAP：train F1 0.70634→0.70567，validation 0.73549→0.73395；validation precision 0.65848→0.65986、recall 0.85862→0.85147，exact 1/3,334→3/3,334。重复率 validation 26.94%→27.47%，显式unmatched fraction 4.94%→4.99%，dustbin Brier 0.48215→0.47891。虽 mapping loss 1.8268→1.7469，候选级 F1/召回仍未提升；小幅exact变化不足以通过Stage D质量门槛。因此 unmatched CE与matched-only assignment CE均保持默认关闭，均不把当前映射送入Stage E。训练共2048样本/臂，峰值显存12.09 GiB，无FP32 retry/OOM。结果见 `stageD_matched_assignment_20261217.md` 和 `remote_stageD_unmatched_audit_20261217/matched128_*_128.json`。下一步回到Stage D目标，提升局部结构与母体映射的一致性及来源可追溯性，再用同一验证协议检查；不启动分子生成评测。


**来源组合的独立验证及当前修正收益审计（2026-12-17）**：在旧Stage-3 checkpoint、固定t=100下，审计 train[0:512]、validation[0:512]，再用不重叠 validation[512:876]确认组合 `effective_independent_peak_count≥3` 且 `mapping_confidence∈[0.5,0.75)`。三组投影为正的母体边 precision 分别为23.97%、23.85%、22.26%，每谱等权 precision 为25.73%、24.33%、23.85%；样本边数为580、633、301，独立 holdout 中301条边覆盖101条谱。该组占各划分所有预测正边约1.17%–1.66%，其余预测正边precision约14%–16%；该信号可作E阶段软特征候选，但假阳性仍约四分之三，不能做硬边约束。

进一步在不重叠 validation[512:876]、同一噪声种子、t=100上检查旧corrector：全364谱共25,801条投影正边，Base判错408条，guided只纠正3条、误改1条、改变4条；高来源组301条中Base判错10条，旧corrector没有argmax更改，NLL均值仅从0.087008降至0.086635。说明来源组合有一定边级真值排序能力，但旧修正器没有把它转为离散纠错。本次仅为teacher-forced diagnostic，不是生成准确率，不证明新B/C/D checkpoint上成立，也不训练新gate。代码新增固定偏移审计与来源分层纠错统计，服务器定向测试4项通过，GPU审计未OOM。报告见 `stageD_selective_source_support_holdout_20261217.md` 和 `remote_stageD_joint_source_strata_validation_20261217/`、`remote_stageD_joint_source_strata_holdout_20261217/`、`remote_stageE_source_conditioned_audit_20261217/`。

**2026-12-17 本轮阶段结论与决策**：关系/槽位/映射候选的多轮诊断仍未达到进入 Stage E 联合训练的质量门槛。候选—槽匹配开关在512批同初始化对照中，活性F1为0.6975→0.6927、键存在F1为0.2362→0.2325，注释图类型精确命中两臂均为0/1,097；membership权重1.0降到0.5后，任意槽活性原子数命中率由3.82%升至5.89%，但活性F1 0.69316→0.69197、整组映射F1 0.73379→0.72648，映射 exact 均为2/3,334，图类型 exact 仍为0/1,097。4批共享梯度审计提示 active 与 membership 梯度可能冲突，但只是探索性信号，权重配对未证实降低 membership 有益。此前 unmatched CE 使 validation 映射F1 0.7426→0.7033；matched-only assignment CE 为0.73549→0.73395；局部键相容 beam 在同 beam 控制内没有改善 exact；映射整组 exact 仍约0.03%–0.145%。因此候选—槽匹配、membership降权、两种新增映射CE、当前键相容beam都不采纳为默认，Stage E 暂缓。优先转向可审计的标签—损失对齐与上游候选图可表达性、四槽身份/局部键联合预测，以及映射在候选假设间的概率校准。不得把单项 atom-set F1 或少数 exact 例数写成分子识别突破。

**与项目内 FRIGID 结果的指标对齐（优先使用项目记录）**：当前本项目保存的 FRIGID 是从官方 DLM/MIST 权重初始化后，在 NIST20 third-subset 项目数据上 fine-tune 10 epochs、seed42、未使用 validation 选 checkpoint 的探索性结果，不是官方权重零样本结果。统一评价记录使用相同885条测试谱图和 common full-InChIKey scorer，FRIGID Top-1/5/10 为 **85/107/119（9.60%/12.09%/13.45%）**，支持386条、unsupported 499条；FRIGID 的 `metrics.json` 还记录 MCES@1/5/10 为 28.179/27.588/27.421，Tanimoto@10 0.3063、Morgan Tanimoto@10 0.2730。对照锁定 Base36 的17/49/66，FRIGID 多68/58/53个命中；对照当前阶段的旧碎片 router 测试结果14/45/59，多71/62/60个命中。此前完整测试中最好的级联结果为25/52/67，仍比该 FRIGID 项目运行少60/55/52个命中。以上对比有相同885分母和 common scorer，但训练数据、训练规模、候选生成实现/支持率不同，且 FRIGID 项目模型没有 validation checkpoint 选择，因此这是项目内探索性基准差距，不能解释为受控算法消融或官方 FRIGID 论文复现。记录位置为 `unified_baseline_status_20261212.md`、`unified_main_comparison_mces_20261125.json`，FRIGID 原始指标在服务器 `checkpoints/baselines/FRIGID/NIST20-third/metrics/mces/metrics.json`。

当前阶段的 Base36 与旧 Stage-3 固定64谱、每谱100链筛查各为 pool exact 8/64（12.5%），该指标与上面的885谱 Top-1/5/10不是同一评测，不能直接横比。当前可比的主要事实是：项目内 FRIGID 的排序结果显著领先 Base36 及以往碎片分支；我们仍需先在相同885谱 common scorer 上复现/更新候选，再评估碎片分支是否能改变该差距。官方 FRIGID 仓库修订后的 MassSpecGym 结果属于另一个数据集和 benchmark，可作为外部背景，不能替代项目内 NIST20 third-subset 指标。其修订说明和数值见 [FRIGID 官方仓库](https://github.com/coleygroup/FRIGID)。

**下一步决策**：不改变四模块大流程，也不立刻跳到全谱搜索/重新掩码或完整 E 联训。先执行 `fragment_evidence_bottleneck_review_20261217.md` 预登记的 B 阶段三epoch收敛配对，使用相同Stage-3初始化、控制变量和validation样本，回答当前512-batch结果是否主要受单epoch训练限制。两臂均开启每epoch约三分之一训练记录呈现，末epoch做512谱局部图审计和128谱完整映射审计。若局部图与映射质量在两臂均持续改善，再按原顺序正式验证C关系损失、重审D映射；只有D证据质量过关后才训练E。若收敛配对仍无改善，暂停扩大训练量，依据新审计改②的局部图目标/候选映射边缘化，再做配对。当前不跑876/885条分子生成、不用test调参。推理期候选扩展或重排序仍是后续透明预算选项，不作为当前主干修改。
