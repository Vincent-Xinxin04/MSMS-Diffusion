# Base36、碎片分支与候选排序实验总账（截至 2026-12-09）

本文汇总当前优化线的可复现实验、训练/推理策略、结果、产物位置和决策。旧实验的逐项参数仍以对应 manifest 和配置快照为准；这里不替代它们，也不把不同协议的数字拼成同一结论。NIST20 third-subset test 有多次历史使用，以下 test 数字仅作项目内部比较。

## 评测口径与目标

- 主评测集：NIST20 third-subset test，885 张谱图；命中数按完整 885 张作分母。
- Base36 常规推理：每谱图 100 个候选、末步最多 32 次尝试、连通性筛选开启、分子式修复关闭、键存在偏置 0、seed 42。结果按 Top1/Top5/Top10 命中数报告。
- 新的候选融合可能产生最多 200 个候选；必须把候选预算同时写在结果里，不能与 100 候选行直接视为相同预算。
- 统一基线表中的 FRIGID-FT 为 85/107/119（885 张），当前 Base36 为 17/49/66。两者均按全体谱图计数；FRIGID-FT 有 499 张不支持谱图，已计作未命中。它是项目微调结果，不是未经微调的官方 FRIGID。比较时须保留支持率及方法训练来源说明。
- 目标是超过 FRIGID-FT 的统一评测指标，不只是超过历史 Base36；当前证据尚未达到该目标。

## 结果总表

| 实验 | 训练/推理策略 | Test Top1/5/10 | 候选预算 | 结论/状态 |
|---|---|---:|---:|---|
| 历史最佳 Base36 | Base24 epoch24 → 门控逐峰注意力且冻结编码器至 epoch32 → epoch33–36 联合微调；seed42；连通性筛选 | 21/52/67 | 100 | 权重已删除，只保留历史记录；当前无法从 SHA 恢复权重 |
| 当前重建 Base36 | 从头按记录链训练至 epoch36；固定归档及哈希 | 17/49/66 | 100 | 当前不可变对照；较历史最佳少 4/3/1 |
| 历史普通碎片级联 | 冻结 Base36 主干训练碎片监督级联；完整策略见 `README.md` 与历史 manifest | 25/52/67 | 100 | 历史结果，权重未找到；仅 Top1 高于历史 Base36，Top5/10 持平 |
| 历史 support 级联 | 历史碎片模型 + support 推理约束 | 22/55/70 | 100 | 权重未找到；历史 Top5/10 较高，不能当作当前模型结果 |
| 历史 projected-pairs v4 | 冻结 Base36 的 projected-pairs 碎片监督；历史训练配置见 `base36_projected_pairs_v4_seed42_manifest.json` | 24/52/67 | 100 | 权重未找到；历史结果，不能与当前 projected-pairs checkpoint 混称 |
| 当前 projected-pairs 碎片分支（无门控） | 12 epochs；seed42；A800 ×2；每卡 microbatch32、有效 batch64；BF16；冻结 Base36 backbone、谱图编码器；从 Base36 新建 AdamW；LR 2e-5、warmup271、WD1e-4、clip1；452 batches/epoch、5424 updates；关闭训练验证，预定 epoch12 | 14/42/56 | 100 | 训练完成；低于当前 Base36；candidate-pool exact hits 78，Base36 为85 |
| 同一分支 time gate center=.2,width=.1 | 不再训练；对同一碎片模型的推理时间门控；seed43 验证筛选后在 seed42 test 固定全量评测 | 15/49/59 | 100 | 比无门控碎片分支 +1/+7/+3，但低于 Base36 的 17/49/66 |
| 同一分支 time gate center=.2,width=.2 | 同上，仅门控宽度不同 | 15/44/57 | 100 | 比无门控碎片分支 +1/+2/+1；Top5/10 弱于 width=.1；低于 Base36 |
| Base36 + epoch32 candidates 的 RRF-k60 | 确定性 Reciprocal Rank Fusion；去重按完整 Standard InChIKey；并列按 key；最多 200 候选 | 20/49/67 | 200 | 比 Base36 的 100 候选多候选预算；不代表单模型生成质量提升 |
| Base36 + gate .1 的 RRF-k60 | Base36 与 gate .1 各 100 条，RRF 去重融合 | 15/46/61 | 200 | 低于 Base36+epoch32 RRF，也低于 Base36 单模型 |
| Base36 + gate .2 的 RRF-k60 | Base36 与 gate .2 各 100 条，RRF 去重融合 | 15/45/63 | 200 | 同上；融合没有兑现候选池并集收益 |
| Base36 + gate .1 oracle pool union | 只计算两模型候选池并集，不涉及排序器 | 最高 89 个真值 | 200 原始并集 | 两边共有79、Base36独有6、gate独有4；是 oracle 上界，不是可实现排序结果 |
| Base36 + gate .2 oracle pool union | 同上 | 最高 91 个真值 | 200 原始并集 | 两边共有77、Base36独有8、gate独有6；并集较宽但 RRF 仍未学会排序 |
| 历史 HGB fragment ranker screen | 历史候选池 + HGB 排序；按旧记录执行 | 验证 12/43/60（输入 16/40/59） | 依历史记录 | Top1 回退，未晋级；详见 `cascade_fragment_ranker_20261125.json` |

## 关键实验的可复现记录

### 当前 projected-pairs 训练

完整参数、启动命令、代码提交、运行环境、warmup 推导、初始化差异诊断、进度和 checkpoint SHA 位于 `base36_fragment_projected_pairs_matched_20261204.json`。实验基于只读 Base36 归档：`checkpoints/archive/base36_17_49_66_immutable_20261130/`，主权重 SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。

碎片训练的 loss 权重：cascade .1、fragment formula .25、local bond .5、boundary .5、relation .2、confidence .2、projected edge presence/type 各 .5（presence scope=`projected_pairs`）；mapping、ranking、peak presence 权重为0，hypothesis top-k=0。数据是 NIST20 third-subset train annotation。此分支与旧 annotation-pairs control 的唯一有意监督范围差异为 `projected_edge_presence_loss_scope`；但旧实验和新实验的初始化/先验登记需以各自 manifest 为准，不能把 checkpoint 互换。

### 静态 time-gate 筛选

完整 876 张 validation 和 885 张 test 输出、配对 Base36 审计及候选并集统计位于服务器：`checkpoints/decoder/base36_fragment_projected_pairs_matched_20261204/validation/`。推理基础参数为100候选、末步最多32次尝试、连通性约束、无分子式修复、键偏置0。筛选仅改变 Gaussian time gate，center=.2，width=.1 或 .2；此过程无训练。配对统计说明 gate .1 Top1 gains6/losses8、Top5 gains9/losses9、Top10 gains5/losses12；gate .2 Top1 gains6/losses8、Top5 gains8/losses13、Top10 gains4/losses13。MCES 数值为空（null），因 exact search 超时，不能解释成0或完整结果。

### RRF 融合

确定性实现及评测记录位于服务器 `checkpoints/decoder/base36_fragment_rrf_k60_20261209/test_seed42/run_manifest.json`。当前代码提交 `8ca31472e1c826ba8f1d58614f82762b21c8df8a`。RRF-k60 输出最多200候选；两个融合文件 SHA-256 分别为 gate .1 `c8298e2427a377dd24d008227619a4f7a974c60559a16eff7dd5ab8665c67ba25`、gate .2 `d1ff88250748191509684663ead3ec1d06af50018b81b5044c01cb8e25950391`。完整指标保存在该 manifest；MCES@1/5/10 为 null，分别有282、278个超时。没有创建 `.log`。

## 已有基线与相似度指标

统一比较总账位于 `experiment_records/experiment_history.md` 的“当前 Base36 默认基线与评测登记”段和 `README.md`。885 张上的命中数：Base36 17/49/66；MIST+Neuraldecipher 29/42/49；MIST+MSNovelist 25/50/53；MIST+MolForge 6/23/27；DiffMS-FT 7/21/28；FRIGID-FT 85/107/119。历史最佳 Base36 是21/52/67。

当前 gate + RRF 的完整辅助指标也已写入 RRF run manifest。gate .1 RRF200：validity .6369、formula match .3367、Formula Consistency .9462、Tanimoto@10 .4532、Morgan@10 .3174、FGSim .6430、MRR@10 .0320。gate .2 RRF200：validity .6373、formula match .3370、Formula Consistency .9513、Tanimoto@10 .4559、Morgan@10 .3185、FGSim .6463、MRR@10 .0314。它们的 Top-k exact accuracy 仍低于 Base36；相似度略高不能代替命中率提升。MCES 因超时不纳入结论。

## 结论：目前瓶颈在哪里

1. 重复的全量评测确实消耗时间。静态 gate 扫描和 RRF 都没有改变模型参数；现在已经回答了“简单时间门控或朴素合并能否解决问题”，短期内不再做同类全量扫描。
2. 碎片模型的 Top100 真值池为78，低于 Base36 的85；所以当前碎片分支首先没有提升候选召回。它不能仅靠更复杂的排序器弥补缺失候选。
3. 两个 gate 与 Base36 的 oracle 并集为89/91，但 RRF 仅15/46/61、15/45/63，显示排序没有有效识别互补真候选。候选并集上界高于单池，但还不是实际模型结果。
4. 更关键的是，当前 Base36+gate 的 oracle 并集最多只覆盖89/91张真值谱图，低于 FRIGID-FT 的 Top5/Top10 命中107/119。**所以只在现有候选池上训练 reranker，理论上就无法超过 FRIGID 的 Top5/Top10。**必须先让生成模块增加真值候选覆盖，再谈重排序。
5. 目标 FRIGID-FT 为85/107/119，远高于当前 Base36、历史 Base36 和已测碎片分支。只追求相似度、重复扫描参数或把200候选与100候选混比，都不能证明超过 FRIGID。
6. 实验 A 的逐边证据可信度门控已完成。训练只用了约33分钟，但全量采样与指标汇总约6小时49分钟；最终 Top1/5/10 与 Top100 真值覆盖均低于归档 Base36，因此不晋级。后续应把算力用于能改善候选召回的训练假设，避免重复全量扫参。

## 实验 A 执行前设计与晋级标准

### 实验 A 执行前方案（已完成）

**假设：** 碎片监督并非在所有扩散时间步、边支持度和映射置信度下都可靠。静态时间门控只学习一个固定时间窗，不能判断单条候选边的证据质量。训练逐边可信度门控并让它参与扩散采样，有机会减少错误证据造成的候选损失，同时把真证据转化成新的真值候选；这是当前最直接能突破89/91候选并集上界的方向。

**实现和训练设计：**

1. 从当前 `projected_pairs_matched` checkpoint 初始化；不覆盖 Base36、当前碎片 checkpoint 或历史记录。
2. 新增可选、零初始化输出的 per-edge trust gate。输入只使用训练时已有量：扩散时间步、edge support/presence、跨碎片边标记、edge evidence 的熵/最大置信度、基础键分布与证据冲突量、映射不确定度聚合。最终将门控系数乘到现有 correction delta；关闭 gate 时模型行为须与当前 checkpoint 完全一致。
3. 冻结 Base36 backbone、谱图编码器、碎片编码器和已有 edge corrector，只训练新 gate；训练目标沿用当前扩散边分类/NLL，不引入测试标签或额外外部数据。AdamW、seed42、BF16、双卡、沿用当前有效 batch 与 loader 配置；训练前核对可训练参数列表及 checkpoint 兼容性。
4. 为减少等待，固定短程 4 epochs，不在训练中跑全量验证/采样；保存 epoch 2、4 权重、配置、代码 SHA、初始化 SHA、训练数据哈希、loss 曲线及耗时。若 loss/梯度非有限或 gate 恒为零/饱和则立即停止并记录失败，不继续烧卡。
5. 训练结束只做一次锁定的 885 张 test 评测，与 Base36、当前无门控碎片分支使用相同100候选/32末步尝试/connected-only 设置；同时报告 Top-k、候选池真值数、Formula Consistency、MRR、Tanimoto/Morgan/FGSim，并将 MCES 明确标为跳过或超时。只把该结果当内部比较。

**资源与时间控制：** 双 GPU 只用于训练；评测用 CPU 并行按16核配额调度，8 worker；不再同时启动多个全量评测，不创建 `.log`。训练 4 epochs 预计约4–5小时（按此前12 epochs约13小时线性估算，实际受I/O和卡利用率影响）；唯一完整测试约数小时，训练中不重复采样。

### 晋级/停止标准

- 首要指标是全量885张中 candidate-pool exact recall（候选中出现真值的谱图数）：至少达到120/885，才有可能通过后续排序超过 FRIGID 的 Top10 命中119；目前 union 的89/91远远不够。仅达到 Base36 的85不算足够。
- 若门控训练后候选池仍低于119，则不启动 reranker 训练；先诊断碎片证据覆盖、映射失败和纠错引入的真值丢失，并改进生成/纠错训练目标。
- 与 Base36 比较，Top1/5/10 同时不退化且至少有实质提升（至少一个 cutoff 净增≥3个命中）才保留为候选；是否达到 FRIGID 另按相同全885分母单独比较。
- 没有超过 Base36 时保留记录但不做第二轮同类全量测试；先按失败诊断调整下一次训练假设。
- 只有当单模型候选池有可观增益后，再训练候选 reranker。训练排序器必须用 train 候选和训练真值分组，按 molecule/InChIKey 分组划分，不能用 test 标签调参；一次锁定评测，避免重复烧时间。

## 复现入口与完整历史索引

- 总览与当前默认权重：`README.md`。
- 全项目叙述式实验历史：`experiment_records/experiment_history.md`。
- 训练链及 Base36 复现参数：`base36_rebuild_batch512_20261129.md`、`base24_attention_freeze8_unfreeze4_seed42_manifest.json`、`base24_non_kekule_projection_seed42_test100_manifest.json`。
- 当前 projected-pairs 实验及计划：`base36_fragment_projected_pairs_matched_20261204.json`、`base36_fragment_projected_pairs_matched_plan_20261204.json`。
- 静态 time-gate、成对对照和选择记录：`fragment_correction_time_gate_validation_20261204.json`、`time_gate_validation200_paired_20261204.json`。
- 候选并集审计：`base36_fragment_union_validation_20261206.json`。
- RRF 当前结果和哈希：HPC `checkpoints/decoder/base36_fragment_rrf_k60_20261209/test_seed42/run_manifest.json`。
- 历史候选排序失败/未晋级：`cascade_fragment_ranker_20261125.json`、`cascade_fragment_ranker_ablation_20261125.json`、`candidate_ranking_offline_audit.md`、`base36_candidate_ranker_plan_20261125.json`。
- 其他结构/碎片诊断按主题查 `experiment_records/README.md` 的索引及上述 JSON manifests；每个历史实验的准确命令、代码 revision、配置和产物以其 manifest 为准。

### 实验 A 执行结果：逐边碎片证据可信度门控

实验 A 从 projected-pairs cascade epoch12 初始化，只训练2,817个 gate 参数；Base36 主干、谱图编码器、碎片关系编码器和已有 edge corrector 冻结。seed42、双 A800、BF16、每卡 batch32、有效 batch64、fresh AdamW、LR 1e-4、warmup90，跳过训练验证，增加4轮到epoch16，共1804次更新，约33分钟，exit code 0。最终 best.pt 与 checkpoint_epoch16.pt 相同，SHA-256 为 `db76ead7e9f3277bebab3cb51baae72e4b39014ea6a1bd686db36a025562d540`。

全量测试为第三分之一 NIST20 的885张谱图，每张100候选、末步32次、connected过滤、seed42、双卡分片、每分片8个指标worker。重复编码路径曾因显存不足OOM；全量结果改用缓存条件路径。三份直接对照输出（Base36 global_only、source cascade、trust-gate）均记录 `cached_single_condition_expanded`，seed42、100候选、32末步尝试、885条参考，可用于同路径比较。旧的归档state未记录编码模式，而较早命令记录列有legacy flag；严格对照以这些带模式元数据的保存输出为准。

| 计数指标（分母885） | Base36 global_only | source cascade，无gate | trust-gate |
|---|---:|---:|---:|
| Top1 / Top5 / Top10 | 17 / 49 / 66 | 14 / 42 / 56 | 14 / 43 / 54 |
| Top100候选池含真值 | 85 | 78 | 79 |

与直接父 cascade 的逐谱图配对：Top1相同14张；Top5共同42张，gate另增1张；Top10共同53张，父模型独有3张、gate独有1张；Top100共同76张，父模型独有2张、gate独有3张，oracle并集81/885。gate相对父模型 Top1不变、Top5 +1、Top10 -2、候选池 +1，属于很小的混合变化，不足以晋级。

与Base36比较，Top1/5/10为14/43/54，候选池79/885。配对Top100共有74张，Base36独有11张、gate独有5张，并集90/885。说明碎片候选有少量互补召回，但候选并集仍低于FRIGID的Top10命中119/885，尚不适合启动reranker。

| 辅助指标 | source cascade | trust-gate |
|---|---:|---:|
| Validity | 0.6426 | 0.6429 |
| Uniqueness | 0.8909 | 0.8906 |
| Formula match | 0.3431 | 0.3437 |
| Formula Consistency | 0.9292 | 0.9285 |
| Tanimoto@10 | 0.4507 | 0.4486 |
| Morgan Tanimoto@10 | 0.3157 | 0.3120 |
| FGSim | 0.6504 | 0.6494 |
| MRR@10 | 0.0283 | 0.0281 |
| Inference Time，秒/谱图 | 57.55 | 51.67 |
| MCES@1/5/10 | null | null |
| MCES timeouts | 272 | 265 |

MCES输出为null。相较Base36，gate仍低于3/6/12个Top-k命中；Base36候选池85，gate为79。模型不晋级默认配置，权重作为小幅混合结果保留，gate保持关闭。当前Base36与gate的候选并集上界90/885低于FRIGID Top10 119/885，因此不启动reranker。全部指标、配对统计、权重和输出哈希见实验manifest。

## 下一步计划

### 验证集教师强制纠错审计（2026-12-09）

在完整876张 validation 上，以相同噪声随机种子比较 projected-pairs cascade epoch12 与 trust-gate epoch16；真值只在前向之后用于计算边修正诊断。t=300/100/20 时，父 cascade 分别 fixed/harmed 为58/57、24/16、1/3（净值 +1/+8/−2）；trust-gate 为67/60、21/14、1/2（净值 +7/+7/−1）。门控相对父模型合计只增加6条净修正边；按谱图配对 bootstrap 的总体95%区间为−0.00228至+0.01598条/谱图，包含0。base/guided edge NLL 变化很小，support AUROC相同。该审计解释了门控只改变少量边决策，没有证据支持继续调门控；trust-gate保持关闭。

结果 JSON、逐谱图明细和哈希见 [`base36_fragment_trust_gate_teacher_forced_audit_20261209.json`](base36_fragment_trust_gate_teacher_forced_audit_20261209.json)。服务器输出保留在 `checkpoints/decoder/base36_fragment_trust_gate_20261209/validation_teacher_forced/`；未生成 `.log`。

### 当前训练：碎片监督预热后再启用母体边纠错

现有级联从第一个更新开始同时训练碎片关系编码器和 edge corrector；后者以零残差开始，但碎片候选注释存在多解释、未验证及未标注峰。下一项只改变训练日程，测试一种最小的两阶段课程：

1. 从不可变 Base36（SHA-256 `25150b8a…f5e41f9`）初始化；使用三分之一 train annotations、seed42、2张 A800、每卡 batch32、有效 batch64、BF16、AdamW LR `2e-5`，共12轮/5424更新。Base36 backbone、谱图编码器全程冻结；继续用已跑过的 `projected_pairs` 监督范围及同一组碎片损失权重。
2. 第1–4轮冻结 edge corrector，只训练碎片关系编码器，让局部碎片/投影监督先拟合；保存阶段检查点、配置和哈希。零初始化的 correction residual 保持为零。
3. 从第4轮完整模型与逐rank RNG状态续跑到第12轮，因新增可训练 edge-corrector 参数而重置 AdamW状态；训练碎片关系编码器与 edge corrector，Base36 backbone/谱图编码器仍冻结。总更新数仍为5424，不延长 Base36 到第36轮之后。
4. 训练不加载validation，也不使用test。先在876 validation 做固定 t=300/100/20 的教师强制门；通过后只做预先固定的200谱图 generation screen。只有 candidate-pool recall 增长且Top-k无实质回退，才运行一次完整validation全指标评测并选择预定epoch。
5. 配置锁定后才做一次885 test全指标评测。目标先超过历史Base36/级联；最终至少达到30/51/54以超过各Top-k最强MIST，且至少86/108/120以超过FRIGID-FT全885分母结果。当前池覆盖远低于后者，因此不训练reranker。

实验计划、来源checkpoint、完整loss权重、每阶段命令和门槛见 [`base36_fragment_correction_curriculum_20261209.json`](base36_fragment_correction_curriculum_20261209.json)；持久化编排脚本为 [`launch_base36_fragment_correction_curriculum_20261209.sh`](launch_base36_fragment_correction_curriculum_20261209.sh)。输出采用一个实验目录，内部只有 `fragment_warmup/`、`joint_correction/` 两阶段子目录和结构化 `launch_status.json`；不创建服务器 logs，不覆盖或删除旧权重。

**记录边界：** 本文件截至 2026-12-09。trust-gate代码实现为 `d9d8d4f05ffc1e7887bbd0534b4c2f50c373bb74`；trust-gate训练、全量测试和全量validation教师强制审计已完成。其参数和模型评测见 [`base36_fragment_trust_gate_20261209.json`](base36_fragment_trust_gate_20261209.json)，逐边验证诊断见 [`base36_fragment_trust_gate_teacher_forced_audit_20261209.json`](base36_fragment_trust_gate_teacher_forced_audit_20261209.json)。两阶段课程训练已在服务器持久化启动，当前处于fragment_warmup，解析后配置和双卡利用率已核实；实时启动状态见该实验目录的 `launch_status.json`。服务器未生成 `.log` 文件。


### 运行进度快照（2026-12-09 03:57 UTC）

两阶段课程训练仍在 `fragment_warmup`，进程存活并与 SSH 会话脱离。已完成 300/1,808 warmup updates（全程 300/5,424，5.53%）。step 200→300 用时 1,580.43 秒（约 3.80 updates/min）；按这个区间线性估算，剩余 5,124 updates 约需 22.5 小时，未包括阶段切换和之后评测，且 joint 阶段速度可能不同。该估算仅作排期参考。

step300 checkpoint SHA-256：`f568db3d5e995caeb4e31bf5c0f840f8634650b123b6abad76082c26d27078ea`。元数据核验：epoch 0 / batch 300 / global step 300，`cascade_supervised`，warmup 90 步，AdamW 当前 LR `2e-5`、weight decay `1e-4`，优化器 state step 均为300，BF16失败计数0。两 rank 各约99%单核CPU；GPU0/1利用率采样为21%/61%，显存36,221/36,195 MiB。尚无精度结果，训练代码保持不变。


### 短时硬件采样与瓶颈边界（2026-12-09 04:05 UTC）

训练仍在 step300，rank进程各约99.5%/99.6% CPU。`nvidia-smi dmon -s u -d 2 -c 10` 的短采样显示两卡SM利用率在约24%–100%间波动，而非持续满载或持续空闲。服务器PATH上没有 `py-spy`/`perf`，本次未附加采样型profiler。因此当前能确认rank CPU饱和、GPU阶段性忙闲；逐mapping/slot的SciPy Hungarian assignment是基于源码的候选热点，尚未被采样器确认。没有修改在跑进程。


### SciPy assignment并行微基准（2026-12-09）

服务器环境SciPy 1.9.3上比较32×24 float64成本矩阵的串行与线程池Hungarian assignment。4,000个矩阵：串行0.058秒，逐调用线程池2/4/8线程分别0.134/0.220/0.131秒，匹配完全一致。20,000个矩阵以分块方式提交：串行0.291秒，2/4/8 worker分别0.310/0.302/0.302秒，匹配完全一致。该微基准没有提速，线程池方案不采纳；矩阵为近似尺寸的合成输入，并不能替代整批训练profile。下一步应在代表性batch拆分计时assignment/Python与张量构造、CUDA同步、模型前后向和数据等待。训练进程未被修改。


### 课程训练 step400 进度（2026-12-09 04:24 UTC）

训练仍在 `fragment_warmup`。step 300→400 用时1,554.54秒；step 200→400 共3,135.09秒，合并速度约3.83 updates/min。当前完成400/1,808 warmup updates（22.1%），全程400/5,424（7.37%）。按step200→400速度外推剩余5,024步约21.9小时，不含phase切换和评测，joint阶段速度未知。

step400检查点SHA-256：`83bbe36fbf1ac4026a43c8a1abddcb098d7b9a0f7177b1f52bb0138f2680cc22`；latest.pt与其哈希一致。元数据为epoch0/batch400/global_step400，`cascade_supervised`，warmup90，LR `2e-5`、weight decay `1e-4`，optimizer state步数400，BF16失败计数0。进程仍存活、与SSH脱离；采样GPU利用率70%/100%，显存36,221/36,195 MiB，rank CPU约99.5%/99.6%。无模型评测结果。


### CPU配额与训练线程核查（2026-12-09 04:26 UTC）

容器 `cpu.max=1600000 100000`，有效CPU配额为16核。对rank 4172434的线程快照中，Python主线程是唯一明显活跃线程，CUDA/NCCL和其他Python线程当时接近空闲；此前DataLoader workers也主要处于等待状态。说明当前训练没有广泛利用容器CPU，但不能据此单独断定某一函数是瓶颈。SciPy assignment的线程池微基准不提速；仍需把主训练前向、碎片监督、反向/优化器及同步分段计时。


### 训练与推理调用路径核对（2026-12-09）

源码检查：训练的一个optimizer update执行一次 `encode_condition`、一个随机t的 `denoise`，再执行碎片监督损失，不会运行完整500步反向链。推理 `sample_molecules` 则先对谱图/局部碎片编码一次，再循环调用500次 `denoise`；级联模式下每步都会根据当前parent节点重新执行 `map_to_parent` 和edge correction，局部碎片编码结果由 `encoded` 缓存。故少步采样/稀疏mapping纠错主要加速推理，并不能直接解释或解决当前每个训练update约16秒的问题。后续应分别优化训练的单步前向/损失/反向，以及推理链的重复parent映射；稀疏证据时序需作为单独accuracy-risk实验。


### 训练分段profiling准备（2026-12-09）

新增默认关闭的 `--profile-steps N`，使用PyTorch CPU/CUDA profiler记录 `dataloader_wait`、batch传输、加噪/置换、模型前向与loss、反向和optimizer step，并分别写入每个rank的Chrome trace JSON。省略flag时不启动profiler。已添加可复用脚本 `experiment_records/profile_base36_fragment_train_step_20261209.sh`：从step400检查点恢复到独立 `profiling/step400_probe/`，epoch从头采3个batch，保留原优化器和训练超参；只用于诊断，不把probe权重作为实验结果，正式检查点不写入或覆盖。probe需与正式训练共用两卡，trace中的墙钟耗时受GPU竞争影响，只用来识别操作构成；后续吞吐确认应在主任务结束或空闲卡时测。脚本 stdout/stderr 丢弃，不生成`.log`。


### step400训练profiling首轮（2026-12-09 04:43–04:47 UTC）

从step400检查点在隔离目录 `profiling/step400_probe/` 恢复，单独执行3个batch；探针检查点global_step=403，原step400检查点未改动。`eval_metrics.json`明确没有validation/test（validation loss为null、metrics为空）。PyTorch Chrome trace过大：rank0 3,278,125,945字节、rank1 3,744,410,329字节；为避免占用数GB磁盘，已删除这两个trace文件，保留独立run_config、状态和probe检查点。该probe与正式训练共享两卡，且trace导出占时，不能用其总耗时推断训练速度。首轮未得到可用的热点排名；已将profiler改为低体积、分段同步计时JSON，再用于后续诊断。


### Profiler改为紧凑计时并准备单batch复测

Chrome trace过大后，训练代码改为可选分段同步计时：DataLoader等待、batch传输、加噪/置换、model forward/loss、backward、gradient检查/clip、optimizer step；每rank只保存小型JSON汇总。probe会显式同步CUDA，故它只用于分摊耗时，不作为吞吐率数据。脚本现在可指定采样步数；计划从step500检查点单独跑1 batch确认热点，仍与正式训练共用两卡。默认训练不启用此计时。


### 历史碎片结果与当前低分的差异审计（2026-12-09）

先区分“历史结果是否可直接复现”与“当前碎片支路是否真的优于当前 Base36”：

| 对照 | 历史记录明确的信息 | 与当前复现的已知差别/缺失 | 可支持的结论 |
|---|---|---|---|
| 普通 cascade 25/52/67 | 885 test、旧输出100候选/32次末步尝试；统一评分只重算已保存候选。README及比较记录说明候选在投影反向端点修复前生成。 | `unified_fragment_comparison_20261124.json` 的 `code_commit=bb8094d` 是评分代码提交，不是生成训练提交；来源Base36权重哈希、碎片训练run config/data哈希和当时推理condition编码模式均未保存。 | 25/52/67是有效历史候选的复评分，不是当前固定Base36和当前修复代码下的受控复现结果。 |
| Projected-pairs V4 24/52/67 | seed42、12 epochs、8卡×每卡batch8、BF16；投影presence/type各0.5、scope=`projected_pairs`；100候选/32末步尝试。manifest记录训练checkpoint SHA `b12b67...f717d2`。 | V4记录的训练提交为`85eaee3`（2026-11-24 00:00 +08）；反向端点修复`39bc774`（同日19:23 +08）在该提交之后。V4 manifest没有Base36父checkpoint SHA、训练数据哈希、完整run_config（只存一个现已不可用的路径和SHA）或推理编码模式。 | 与当前修复代码、当前Base36父模型之间不是完整的同条件对照；V4结果不能单独证明当前实现训练错误，也不能据此把旧bug恢复为默认。 |
| 当前 projected-pairs 14/42/56 | 当前不可变Base36父权重SHA `25150b8a...f5e41f9`；12 epochs、2×A800、每卡batch32（有效batch64）、5424步、BF16、LR2e-5、warmup271；相同cached_single_condition_expanded评测协议。 | 训练在修复后的projection实现上；和历史V4相比卡数/每卡batch不同（有效batch相同），父Base36的已测结果是17/49/66而非历史21/52/67；旧父权重及run config无法核实。 | 这是目前可以严格配对的结果：Top-k低于当前Base36，候选池78低于85。配对池有73张共同命中、Base36独有12张、碎片分支独有5张，oracle并集90张。问题包括真值召回下降，不只是排序下降。 |

**已确认的主要解释和实现风险：**

1. `39bc774`修复了碎片投影反向端点的累积索引。旧实现把assignment轴转置当作父图反向端点；修复明确改为交换`src_i`/`dst_i`父原子索引。普通cascade和V4的候选是在修复前生成，所以它们的高分可能依赖旧投影行为；目前没有相同权重下的旧/新推理配对实验，不能断言影响幅度或方向。
2. 历史V4声称以旧Base36的21/52/67作对照，而当前只读父模型是17/49/66；V4没有父checkpoint哈希。父模型差异、修复前后的projection、8卡vs2卡产生的不同数据分片/RNG轨迹、旧数据注释及采样路径缺失同时存在，故当前不能把分数落差归因于单一参数。相同seed不意味着不同world size/数据分片得到相同训练样本顺序和随机轨迹。
3. 当前`projected_pairs` presence监督的掩码为`edge_support.detach()>1e-6`；低于阈值的pair（包括尚未产生投影证据的真键）不进入presence监督。type损失也只在已有支持的真实键上计算。这种自举掩码可能提升有效率/分子式匹配，却不给缺失投影边直接正监督，和当前“validity/formula较高、exact pool recall更低”的现象一致。需用训练/验证的projection覆盖率和按时间步校正收益验证，不能只从最终准确率推断。
4. 当前curriculum是新的未验收方案：前4轮训练碎片relation encoder、冻结edge_corrector；后8轮解冻corrector。它不同于旧12轮整体训练。warmup期间fragment损失仍能训练局部表示，但冻结的zero-initialized corrector不能把`L_corr`梯度传回碎片表示；故warmup收益需看局部监督及随后联合阶段，不能假定优于V4。
5. 当前碎片支路的目标仍需分开看：trust-gate是14/43/54，静态time-gate最多15/49/59，teacher-forced审计显示整体净纠错有限且配对区间包含零。简单叠门控目前没有解决候选召回问题。候选池80/78/79以及Base36+碎片union约89–91均不足FRIGID-FT Top10的119；任何reranker都不能越过候选池上限。

**减成本而不盲目减卡/改指标的执行顺序：**

1. 不干扰当前双卡课程训练；完成后先检查训练稳定性、各loss、projection-pair/annotation-pair覆盖率、BF16失败数及阶段checkpoint哈希。
2. 严格按curriculum manifest先跑876张validation的teacher-forced t=300/100/20诊断，再跑锁定200张的配对生成筛选；候选池不增加或Top-k明显下降就停止，不烧完整885张test，也不开始reranker。
3. 后续变体先做几十步的双卡管线/梯度screen，再用同一Base36父SHA、数据哈希、固定评测输入作短程训练及200张validation screen；只让有正向信号的变体进入完整训练。所有最终test保持锁定，避免每个变体都跑全量test。
4. 旧/新projection影响应先通过同一checkpoint、同一seed和validation小屏做配对推理消融；历史父权重缺失，无法重建V4本身。任何旧算法兼容分支都必须隔离、默认关闭并在validation证实收益，不能覆盖修复实现。
5. 速度方面，本轮已知每步约15–16秒，step200–400约3.83 updates/min；当前2卡全程5424步约需一天。CPU rank忙而loader worker多为等待，简单增加worker或线程池Hungarian没有收益。当前active run启用了`fragment_local_bond_checkpoint=true`（activation checkpoint会在反向重算局部bond decoder）；旧通用配置默认false。由于当前单卡显存约34.6/80GB，训练完成后优先用隔离单batch比较checkpoint on/off的loss/gradient数值和耗时，再决定后续是否关闭以提速；当前运行不改。推理500步内每步都根据变化的parent节点重新映射/修正，稀疏更新可降推理耗时但改变模型行为，单独用validation screen评估，不能作为无精度风险的优化承诺。

**checkpoint清理记录：** 用户要求删除低于当前Base36的已完成projected-pairs模型。服务器只删除`checkpoints/decoder/base36_fragment_projected_pairs_matched_20261204/training/seed42/cascade_supervised/best.pt`（71,362,030 bytes，删除前SHA `48c2dd6fa6c20317c9b37333a555c2ef377c7f67ba08abb3bf512aa44098368c`）。已确认该文件不被活动进程使用；只读Base36和trust-gate权重仍在，配置、训练manifest、候选输出、报告和哈希记录保留。删除操作登记于`base36_fragment_projected_pairs_matched_20261204.json`。

**课程训练实时状态（2026-12-09 05:01 UTC核查）：** launcher/torchrun/ranks仍存活并与SSH会话脱离；step500 checkpoint SHA `a14116072ef8efee742408da7e547cb755478785ce0df2cf145a5ff15b998469`，500/5424总步（9.22%）、500/1808 warmup步（27.65%）。两个rank各约99.5% CPU，两张A800显存约36.2GB、GPU采样负载波动；下一step600 checkpoint尚未落盘。step400→500区间和三步profiler probe重叠，不用于ETA。紧凑profiler上次退出码1且stderr未保存，已修改launcher记录错误摘要；为避免争用GPU，未重跑。正式模型尚无新分数。
