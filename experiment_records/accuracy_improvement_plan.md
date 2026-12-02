# Base36 与碎片分支准确率提升计划

## 当前权重与配置基线（2026-12-01）

- 当前默认 Base36 是完整重建的 epoch36 权重，885 张 test 的 Top1/5/10 命中为 **17/49/66**；历史最佳 **21/52/67** 只保留结果记录，权重已删除。当前权重和结果只读归档于 `checkpoints/archive/base36_17_49_66_immutable_20261130/`，主权重 SHA-256 为 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。
- `configs/train/train_default.yaml` 与 `configs/model/model_default.yaml` 已更新为当前模型的 epoch36 联合微调/推理状态；完整多阶段重建仍由 `src/reproduce_base36.py` 执行，各阶段通过显式 overrides 使用历史学习率、冻结状态和轮次。
- Base36 阶段权重的全验证集对照和 100候选/32次末步尝试诊断已完成，记录见本文件下文。数据张量、边先验及推理条件编码路径的已知问题均已核查；当前差距不能归因于这些已排除项。旧 annotation-pairs 训练计划引用已删除的历史 Base36 checkpoint，已标记为过期，不能照旧启动。
- 同一885谱图上的 MIST、DiffMS-FT、FRIGID-FT 与当前 Base36 统一比较已保存于服务器 `checkpoints/baseline_comparison_nist20_third_seed42/metrics_mces_parallel/final_combined/`；指标 JSON SHA-256 `5a09f29493f0b90ca623525213691755087b37acb8e9345aeedfba8fc58396e3`，CSV SHA-256 `0ff405fba0a7809f712f16c393b8112d7fd2b72fc2529c0a44a12dd5948700bb`。
- 2026-12-01 已启动当前 Base36 碎片监督实验：从只读归档的 17/49/66 Base36 初始化，双卡、seed42、每卡 batch32、12轮，冻结 Base36 主干与谱图编码器，只新增 annotation-pairs 投影存在性/键类型监督。2026-12-02 已从 step550 恢复并用 `--skip-validation` 续跑；截至 15:35 CST，`latest.pt` 到 global_step 904（epoch index 2 边界）；step900 固定步 checkpoint SHA-256 为 `346679c16c784c870526b9a927ca224e24c9aaab8942f011fa7d70deaeb0a3d2`。step850→900耗时839.847秒，按该区间线性估计约剩21.11小时（仅估算）。总进度与恢复信息见 `base36_17_49_66_annotation_pairs_20261201.json`。历史 step550 checkpoint 显示初次启动阶段曾执行 validation；恢复之后按用户要求跳过 validation，固定使用预先指定的 epoch12 最终 checkpoint，不以 `best.pt` 或 test 选 epoch。后续测试结果作为已反复使用的 NIST20 test 上的内部探索证据。

日期：2026-11-21  
状态：迭代中；暂不做全量训练。当前最佳训练时机是门控逐峰注意力配合编码器冻结至第32轮、再联合微调至第36轮；加连通性筛选得21/52/67。该 checkpoint 上叠加末步键存在偏置0.1后为22/52/66，只多1个Top1、Top5持平、Top10少1个，指标变化混合，暂不纳入默认。正在从该 checkpoint 以去噪器/编码器学习率1e-5/1e-6续训至第40轮，不加载验证集；随后按相同100候选/32次末步尝试/连通性筛选完整评测。

## 最新状态（2026-11-29）

- 当前重建 Base36 为 **17/49/66**，历史最佳为 **21/52/67**，差4/3/1个命中；因此“权重链已完成到epoch36”不等于“Base36已恢复或优化充分”。本次重建和差距记录见 `base36_rebuild_batch512_20261129.md`。
- 从当前 Base36 启动的冻结主干 `cascade_supervised` 试验因阶段顺序复核而暂停：双卡、seed42、每卡batch16、计划12轮；只完成step200（epoch index 0），没有验证结果或可比较指标。服务器记录为 `checkpoints/decoder/base36_fragment_joint_20261129/launcher_status.json`；末检查点 SHA-256 `7f256b3da830c2957e223e299bef102e9936c725cfa707adb0259403cbd1d95b`，配置 SHA-256 `1e072d824ae454ba364c488487fc840c4db720e28622e9d1628cada26340eb68`。该 checkpoint 仅作为可恢复的未完成尝试保留，不能作为实验结果；来源 Base36 SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9` 未变化。
- 后续应先审计 Base36 本身的差距及不超过36轮的改进空间，再决定是否恢复碎片分支；不得把固定基线误当成已充分优化的模型。此暂停尝试未生成 `logs/`。

## 最新进展（2026-11-23）

### Base36 `projected_pairs` 结果与下一项监督修正（2026-11-24）

- 冻结 Base36 的 `projected_pairs` 级联已完成 12 轮训练和 885 条测试谱图评测（100 候选、32 次末步尝试、连通性筛选、无 support 硬门控、seed 42）。Top-1/5/10 为 **24/52/67**：相对 Base36 的 21/52/67，Top-1 净增 3 且没有丢失原 Top-1 命中，Top-5/10 不变；仍未超过旧无门控级联的 25/52/67，也未达到旧 support 级联的 22/55/70。精确 MCES 在候选完整落盘后跳过，其他指标完整。记录和哈希见 `base36_projected_pairs_v4_seed42_manifest.json`。
- 同一 v4 checkpoint 另以 `selective_fragment_guidance=support` 完整评测，仍为 **24/52/67**，与无门控完全相同；Validity、Tanimoto/Morgan、Formula Consistency 等只有可忽略变化。因此该 checkpoint 上继续调整 support 硬门控没有明显价值。
- `projected_pairs` 的存在性监督范围由模型当前预测的 support 决定，会排除模型尚未支持、但注释实际覆盖的原子对，存在自我强化和负样本缺失。下一分支新增 `projected_edge_presence_loss_scope=annotation_pairs`：只监督候选映射内部、由训练注释明确定义键类别的母体原子对；跨碎片和未映射原子对保持未标注。推理侧不使用映射或覆盖率掩码，Base36 主干和编码器继续冻结，因此不增加测试标签泄漏，只修正训练期监督范围。

### Base36 投影辅助监督实验结果

- 从 Base36 冻结主模型启动的 `projected_edge_presence_loss_weight=0.5`、`projected_edge_type_loss_weight=0.5` 级联训练已完成。测试集为885条谱图，每谱图100个候选、末步最多32次尝试，seed42。无 support 硬门控时为 **23/51/66**；同一 checkpoint 开启 `selective_fragment_guidance=support` 后为 **22/51/66**。Base36 对照为 **21/52/67**；此前最好级联为 **25/52/67**，旧版 support 级联为 **22/55/70**。旧、新两版均用 epoch12/step5424、相同测试集与采样预算，推理模式也都是 `support`；旧版投影辅助损失权重为默认0，新版两项权重均为0.5。因此本次 Top5/Top10 各少4条，差异来自训练分支而不是 support 推理模式。
- support 评测汇总文件为服务器 `checkpoints/runs/base36_fragment_projection_aux_presence_type_bs8_workers4_seed42/seed42/cascade_supervised/test_eval_8gpu_support/test_top100.json`。汇总时跳过了精确 MCES 以避免长时间重复计算；Top-k accuracy、有效率、唯一率、分子式一致性与相似度指标已计算。support 结果：Accuracy@1/5/10 为 0.02486/0.05763/0.07458，Validity 0.6325，Uniqueness 0.8925，Formula Consistency 0.9217，Tanimoto@10 0.4567，Morgan Tanimoto@10 0.3188。
- 当前更值得验证的原因是投影存在损失的标签范围：它把整个母体图的所有未支持原子对都当成负例，但碎片峰只覆盖部分母体局部结构，未被碎片覆盖的真实键并不等于负证据。这可能压低投影召回。该解释仍是基于目标函数的假设；本轮结果不能单独证明因果。
- 下一步训练期实验针对监督范围：`projected_edge_presence_loss_scope=projected_pairs` 只对 `edge_support > 1e-6` 覆盖的原子对计算存在损失，未覆盖原子对按未标注处理；键型损失保持受支持真键监督。通用配置与训练日志已加入此选项及投影覆盖比例。运行时从只读 Base36 初始化，保留此前的数据、seed、轮数、学习率与批量大小，仅改变存在损失范围；推理用无 support 硬门控，避免混入另一个变量，不使用生成后规则或候选重排。

## 历史进展（2026-11-22）

### 2026-11-22：碎片证据级联测试结果与候选命中迁移

- 冻结 Base36 主模型后训练的 `cascade_supervised` 分支，在885条测试谱图、每谱图100个候选、末步最多32次尝试、连通性过滤下取得 Top-1/5/10 **25/52/67**；Base36 对照为 **21/52/67**。因此 Top-1 增加4条，Top-5/10 覆盖未增加。此分支没有替换或修改 Base36 最佳权重。
- 按统一评测器的完整 InChIKey 口径逐样本复核：Top-1 是级联分支新增4条、Base36独有0条；Top-5 两侧各有4条独有命中；Top-10 两侧各有5条独有命中；Top-100 为级联新增6条、Base36独有5条（净增1条）。这说明当前收益集中在少数 Top-1 排名变化，没有证据表明 Top-5/10 候选覆盖整体扩大。
- 级联分支的 Tanimoto@10、Morgan Tanimoto@10 和 MRR 略高，FGSim 略低，推理时间更长；Validity、Formula Match 略低。MCES 有求解失败，不能用作结构距离结论。结果属于已多次迭代使用过的 NIST20 测试集内部证据。
- 候选级变化不支持继续手调当前碎片证据分数做重排；既有 OOF 实验也未增加精确命中。下一步集中改进碎片证据到母体边分布的投影与修正，不改元数据条件，不覆盖 Base36 权重。

### 碎片证据级联为何只带来有限提升，以及下一步

- 这次级联并非完全没有提升：Base36 的 Top1/5/10 为 21/52/67，`cascade_supervised` 为 25/52/67。按 InChIKey 逐样本对照，Top1 新增4条且没有丢失；Top5 有4条级联独有、4条 Base36 独有，Top10 分别为5条和5条。Top100 oracle 从85条到86条，只净增1条。当前更符合“证据改变了少数候选的排序，但没明显增加正确结构覆盖”，不能称为 Top-k 全面提升。
- 后续支持约束推理结果为 22/55/70（Top1/5/10），有效率 0.6351、Tanimoto@10 0.4575、Morgan Tanimoto@10 0.3216、FGSim 0.6441、MRR@10 0.0407；对 Base36 为 +1/+3/+3 命中，对无 support 级联为 -3/+3/+3。该测试跳过精确 MCES，推理约 34.34 秒/谱图。结论是 support 限制改善了 Top5/10 但牺牲无 support 级联相对的 Top1，且较 Base36 有效率仍略低，需继续评估带价态修正的 support_valence 推理配置。
- `support_valence` 全量测试结果同为 22/55/70，Validity 0.6352、Tanimoto@10 0.4575、Morgan Tanimoto@10 0.3215、FGSim 0.6436、MRR@10 0.0407，推理约34.45秒/谱图；相对 `support` 没有 Top-k 提升，其他变化极小且方向混合。因此价态引导不作为效果提升结论，保留为采样期约束对照。
- 训练日志里的 bond-presence precision/recall 与 bond-type accuracy 是最终扩散键分布的指标，不是局部碎片证据器的 precision/recall。当前记录了平均 fragment confidence、平均局部成键概率和 support，但没有局部键类型/召回、局部原子映射命中率或 parent-edge 投影准确率。因此现有日志不能判定瓶颈在局部证据预测、映射到母体，还是最终 edge corrector。
- 目标存在层级差异：监督损失学习局部碎片图、母体映射、边界、分子式和峰间关系；投影后的母体边证据目前主要通过最终 diffusion edge NLL 间接约束。多个局部候选的模糊映射和平均 support 可能把峰级证据扩散到错误母体原子对，这是待验证假设，不是已证实原因。当前日志没有投影边级别的 precision/recall 或键类型准确率。
- 下一轮模型能力实验已在通用训练代码实现为可选的投影辅助监督，默认权重为0，不影响旧实验。单独分支从最佳 Base36 初始化、冻结 Base backbone 和谱图编码器，只新增训练项：`projected_edge_presence_loss_weight=0.5`、`projected_edge_type_loss_weight=0.5`；前者用平衡正负边损失监督投影支持度，后者监督有 support 的真实母体键类型。保持 `cascade_supervised` 原有三分之一训练数据、seed42、12轮、每卡 batch 8、学习率和8卡配置不变，并跳过验证集。训练日志记录投影 precision/recall、Brier 分数、受支持真键的类型准确率。完成后用885条测试谱图、100候选、32次末步尝试评测；推理只使用模型扩散 logits，不做生成后修分子。输出目录拟用 `checkpoints/runs/base36_fragment_projection_aux_presence_type_bs8_workers4_seed42/seed42/cascade_supervised`。Base36 checkpoint 保持只读。NIST20 test 已被反复用于迭代，结果只作内部比较。
- 成功标准：完整测试集上的 Top1/5/10 至少超过现有级联 25/52/67，重点要求 Top1 超过 29/885 的 NeuralDecipher，同时 Top5/10 不退步；Validity、Tanimoto、Morgan 等主要指标不应出现明显回退。NIST20 test 已用于选择，结果仅作内部证据。当前服务器 SSH 在密码认证前后均出现连接重置；服务器可用后先核对这条新分支的训练配置及当前空闲 GPU，再启动并在同一固定协议下评测。
- checkpoint 选择需要核实：旧的 Base24 full-method 记录明确写着测试用了 epoch12 `latest.pt`，而 `best.pt` 是 epoch10；这提示短级联训练可能有 checkpoint 选择风险，但尚不能据此推断最近 Base36 级联也使用了错误轮次。恢复服务器后应先查看该分支的 epoch 级日志、`best.pt` 选择规则和实际测试 checkpoint。

- **第32轮解冻时机（当前最佳）**：先冻结编码器训练门控逐峰注意力至第32轮，再联合微调4轮到第36轮；相同100候选/32次末步尝试并开启连通性约束，结果为21/52/67。相比第33轮解冻的14/51/64，三项分别增加7/1/3个命中；相比第30轮解冻的20/44/55，分别增加1/8/12个命中。有效率0.6381、唯一率0.8920、Tanimoto@10 0.4561、Morgan@10 0.3188，分子式一致性0.9209（比第33轮方案略低）。详见 `base24_attention_freeze8_unfreeze4_seed42_manifest.json`。
- **最佳 checkpoint + 末步键存在偏置0.1**：同一 checkpoint、相同885条测试谱图和采样预算，结果22/52/66；相较偏置0的21/52/67，Top1+1、Top5不变、Top10-1。Validity、Tanimoto@10和Morgan@10略低，分子式一致性与唯一率略高，变化很小且不一致；不设为默认。详见 `base24_epoch36_connected_bias01_unfreeze32_seed42_manifest.json`。
- **第36轮低学习率延续至第40轮（运行中）**：从当前第32轮解冻分支的 epoch36 权重续训4轮，学习率 `1e-5`/`1e-6`，重置优化器状态，不读取验证集。目标是验证当前最优分阶段策略是否还需更长联合微调。
- 第30轮解冻并微调至第36轮：20/44/55，Top1 较第33轮解冻提高，但 Top5/10 下降；现已被第32轮时机方案全面超过。详见 `base24_attention_freeze6_unfreeze6_seed42_manifest.json`。

- 从 best epoch36 以去噪器学习率 `1e-5`、编码器学习率 `1e-6` 不读取验证集续训到 epoch42。Top-5 比 epoch36 多 2 个命中，但 Top-10 少 3 个，故 epoch36 仍为首选；完整结果见 `base24_best36_low_lr_continuation_seed42_manifest.json`。
- 用 epoch36 固定权重评测现有 `--require-connected` 推理约束，仍为 885 条谱图、100 候选、32 次末步尝试。Accuracy@1/5/10 为 14/51/64，较原采样的 13/45/62 提升；Formula Consistency 从 0.9567 降至 0.9261。与 MIST+MSNovelist 相比，Top-5/10 高 1/11 个命中，Top-1 仍低 11 个命中；还没有全面超过 baseline。详见 `base24_best36_require_connected_seed42_manifest.json`。
- 在连通性约束上叠加已有的 `--formula-guided-edge-repair`，完整生成 88,500 个候选。Accuracy@1/5/10 仍是 14/51/64；Tanimoto@10、Morgan@10 和 Formula Consistency 上升，uniqueness 从 0.8912 降至 0.8738。分子式引导修复暂不作为默认设置，因为它没有提升准确率。详见 `base24_best36_connected_formula_repair_seed42_manifest.json`。
- 单独评测末步连通性筛选加 `bond_presence_logit_bias=0.1`，相较仅连通筛选的 14/51/64 得到 14/53/65：Top-1 持平、Top-5/10 分别增加2/1，相似度、有效率和FGSim略有下降。结果及完整协议已记录在 `base24_best36_connected_bias01_seed42_manifest.json`；偏置仍为实验选项，暂不设为通用默认。
- **从扩散第1轮开始启用零门控逐峰交叉注意力，并联合微调谱图编码器：已完成，不纳入通用默认。** 三分之一训练集训练36轮且不读取验证集；在同一测试集和100候选/32次末步尝试/连通性约束下，epoch24/30/36 分别为11/30/39、9/40/57、11/34/49。对比当时较好的连通性模型14/51/64，Top-1/5/10 少3/17/15；后续第32轮解冻方案达到21/52/67。相较 MIST+MSNovelist 的25/50/53，该早期联合分支仍少14/16/4。结果不支持“从第1轮加入就会更好”这一假设；精确指标、哈希与限制见 `base24_from_epoch1_gated_peak_attention_encoder_unfreeze_seed42_manifest.json`。
- 本项目多次查看了 NIST20 test，因此以上只能作为项目内部选择证据。MCES 因耗时未计算。

## 已完成实验的 checkpoint 来源关系

表格中的训练行不是一条连续链：

| 分支 | 来源与训练 | 评测结果（Top-1/5/10 命中） |
| --- | --- | ---: |
| A1 | Base24 epoch24 → 冻结编码器，训练门控逐峰注意力至 epoch33 | 16/38/49 |
| A2 | A1 的 epoch33 → 解冻编码器继续训练；最佳 epoch36，latest epoch39 | best36 为 13/45/62；epoch39 为 12/40/53 |
| B | 从 Base24 epoch24 独立 warm-start，启用门控逐峰注意力并解冻编码器训练至 epoch33；与 A1 独立 | 13/43/54 |
| A2 续训 | A2 的 best epoch36 → 低学习率续训至 epoch42 | 13/47/59 |

当前最佳 epoch36 checkpoint 同时包含门控逐峰注意力和编码器微调，来自分阶段 Base24 分支，**不是**表中独立的 B 分支。此前旧 checkpoint 的推理后处理结果仍有参考价值：原始采样13/45/62；仅加连通性筛选14/51/64；再加分子式引导修复仍为14/51/64；旧 checkpoint 连通性筛选加 `bond_presence_logit_bias=0.1` 得到14/53/65。第32轮解冻的新 checkpoint 在相同连通性协议下为21/52/67，叠加偏置0.1后为22/52/66；偏置的效果依 checkpoint 而不同，且在新 checkpoint 上不是一致提升。

## 历史分支：从第1轮联合启用注意力和编码器微调

该独立分支从扩散模型第1轮启用 `model.spectrum_peak_cross_attention=true`，并设 `model.freeze_spectrum_encoder=false`；使用同一个 `checkpoints/encoders/nist20_fullencoder_v4/best_encoder_weights.pt` 预训练编码器初始化（SHA-256 `f66b8a426654d66415b111b2be5e0bd1cb5b87c455220c6cc890d1b894566e3a`），编码器学习率 `2e-6`，扩散去噪器沿用 Base24 初始配置。保持 `global_only`、non-Kekulé、Base valence projection、NIST20 三分之一 train 子集、seed42、8卡、全局 batch32、BF16，不加新的辅助损失、分子式修复或键概率偏置。该早期联合方案历史结果低于后续分阶段时机方案。

训练36轮且不加载验证集；每6轮保存 checkpoint，训练使用 step checkpoint 100。用 epoch24、30、36 三个预定节点按同一 NIST20 test 设置评测：100候选、32次末步尝试、启用连通性约束，不启用 `bond_presence_logit_bias`。三组指标用于项目内部选轮数，不能视为独立 holdout。该实验最初用于检验“从第1轮加入”的假设；后续阶段时机比较已显示第32轮解冻的分阶段方案更优，达到21/52/67。最终目标仍是超过 MIST+MSNovelist 的25/50/53，而不仅是超过 Base24。

## 目标与当前基准

当前 Base24 使用 NIST20 三分之一训练子集，`global_only`、non-Kekulé 图表示、Base valence projection 开启；训练 24 epochs，冻结预训练谱图编码器。测试推理固定为每谱图 100 个候选、末步最多尝试 32 次。

在 885 条测试谱图上，Base24 的 Accuracy@1/5/10 为 **1.47% / 3.62% / 5.08%**（13/32/45 条）。MIST+Neuraldecipher 的 Accuracy@1 为 3.28%；MIST+MSNovelist 的 Accuracy@5/10 为 5.65%/5.99%。Base24 的 MCES@10、Tanimoto@10、Morgan Tanimoto@10 和 FGSIM 较高，但 exact-match accuracy 仍需提升。

现有测试候选池的历史诊断记录显示有 59/885 条谱图在 100 个候选中包含正确结构，原排序在 Top-10 命中 45 条。这个数字只说明生成池仍有有限空间，不代表可达到的实测效果；上一版训练集分子指纹重排序低于原始 Base24，相关代码已移除。本计划暂不扩到全量训练集。

## 代码链路审查

1. **输入与谱图编码。** 推理峰列表最多 64 个峰；编码器把 m/z、强度、峰间质量差和分子式一起编码，得到全局向量 `g_S` 和逐峰向量 `h_k`。预训练的谱图编码器参数在 Base24 扩散训练中被冻结。
2. **条件进入扩散模型。** `global_only` 将 `g_S` 通过 FiLM 注入图去噪层；原子类别/数量由分子式固定。编码器产生的逐峰表示 `h_k` 当前没有直接进入图去噪器。`h_k` 也可供后续碎片证据器使用；本计划先不开发/训练碎片证据器或级联修正器，但可以单独评估把逐峰谱图条件接入 Base 去噪器。仪器、碰撞能、离子模式和加合物目前只作为编码器预训练的辅助预测标签，不是生成时的条件输入。
3. **扩散训练。** 当前使用 500 步离散 cosine 噪声调度，每个训练批次均匀抽一个时间步，以类别边交叉熵训练干净键类别；未直接优化完整分子 InChIKey 或候选排名。边噪声在类别边缘分布上转移，模型学习由当前噪声图和全局条件恢复边。
4. **化学约束。** 元素组成、原子对称性和对角线无键由构图/采样实现保证；valence projection 是作用于期望键分布的软约束，不保证每个离散样本都满足价态。采样默认不要求连通；RDKit 解码与分子式检查会拒绝部分无效图，32 次末步尝试主要用于重新抽取未通过化学/分子式检查的图，并不判断谱图匹配或真实结构。

## Base 优先实验任务

### 1. 先用已存在的最佳 checkpoint

Base24 已完整训练到 epoch 24、21,648 optimizer steps；这不等于 epoch 24 是最适合泛化的权重。训练日志显示 `best.pt` 由最低 validation loss 选出，位于 **epoch 15**，`best_val=0.17979`；epoch 24 的 `val/L_total=0.1902`，而训练损失继续降到 0.1754。当前 100/32 测试清单记录用的是 **epoch 24 `latest.pt`**，不是已保存的 epoch 15 `best.pt`。

下一次先固定 epoch 15 `best.pt`，按完全相同的测试输入、seed 42、100 候选和 32 次尝试评测一次。这不需要训练，也不需要重新生成 validation；checkpoint 已由已有训练损失准则确定。它能回答“训练策略是否用对 checkpoint”，再决定是否需要改模型。

### 2. 系统检查 Base 扩散训练策略

目前 Base 的去噪目标是随机时间步上的边类别交叉熵。它优化局部键类别恢复，不直接保证全分子拓扑、连通性或 exact-match。建议先做训练诊断，不先盲目增加 epoch：按低/中/高噪声时间步分桶统计验证去噪损失、键类别召回与合法结构率，确认模型是否在特定噪声区间学习不足；只记录 validation loss/诊断，不生成验证候选。训练日志与 checkpoint 应保留同一个选模准则。

之后按一次只改一个核心因素的顺序比较：

1. **时间步采样分布。** 对比当前均匀抽取 timestep 与偏向中高噪声的采样分布；重要性权重或归一化要保证目标损失含义清楚，避免重复过去简单提高高噪声权重的失败实验。
2. **边去噪目标。** 检查边类别不平衡和不同键类型的错误；优先尝试有依据的类别平衡/损失校准，而非再次任意调高正键权重。评估是否可加轻量图级辅助目标（如价态/连通性预测），但辅助损失不能替代采样时的硬约束。
3. **优化与选模。** 首先使用已保存 epoch15 `best.pt`；后续训练比较时固定数据、步数和推理预算，必要时从最佳模型继续训练，并采用较小去噪器学习率及明确的早停/选模准则。不要预设更长训练一定有效。

每项训练改动都需在开始前明确代码文件、参数、单因素假设和成功标准；目前只列实验任务，不启动训练。

### 3. 检查现有约束是否漏掉结构先验

连通性约束已在 epoch36 checkpoint 上完成 885 条谱图的评测，并因 Accuracy@1/5/10 从 13/45/62 提升至 14/51/64 而纳入通用推理默认。仍可用 `--no-require-connected` 显式恢复无筛选采样；评估时同时查看 Accuracy@k、相似度、有效率和唯一率。

valence projection 已开启且历史 128 谱图筛查没有提高 exact accuracy；不再仅仅调大 projection 或键正样本权重。当前 Top-1 分子式一致率约 71.6%，Top-10 约 96.7%，但 Top-10 exact accuracy 只有 5.08%；因此元素/分子式和一般合法性不是主要充分条件，键拓扑仍需谱图提供更强区分信号。

### 4. 逐峰交叉注意力：作为 Base 条件利用实验

逐峰交叉注意力值得继续研究，因为目前 Base 只通过池化后的 `g_S` 提供谱图条件，可能丢失峰级差异。不过已有的简单 `spectrum_peak_cross_attention=true` 筛查明显差于匹配控制，因此不能原样重复开启。

Base 逐峰实验采用逐层可学习 `tanh` 门控残差：门控初值为 0，使从 `global_only` 检查点初始化时与原 Base 输出严格一致，同时第一步就能学习门值；交叉注意力投影保留正常初始化，避免门值和注意力分支同时零初始化造成梯度阻断。保留原有 `g_S` FiLM 路径。`h_k` 在这里仅作为逐峰谱图条件；不加入碎片证据标签、不训练碎片证据器、不做级联键修正。训练前审查张量形状、mask、峰顺序与 padding，避免注意力读取 padding 或峰排列伪特征。

首个 Base 改进训练从 epoch15 `best.pt` warm start，保持编码器冻结、三分之一 train split、seed42、8 张可用 GPU，主干学习率 `2e-4`，训练到 epoch24（9 个续训 epoch）；其余数据和采样设置不变。用相同验证损失选权重，不做 validation 候选采样。只有训练日志与 checkpoint 正常后，再以 100 候选/32 次末步尝试对测试集评估一次。

### 5. 让谱图编码器适配结构生成任务

若 epoch 15 checkpoint 仍未达到目标，候选的下一次训练策略是从该 checkpoint 初始化，解冻全局谱图编码器并用较小 encoder 学习率联合微调：保留当前图去噪器 LR，`freeze_spectrum_encoder=false`，配置 `train.encoder_lr` 远低于主模型 LR。该机制已在训练入口支持。按固定 epoch 完成单次训练；不增加全量数据、不在测试集上调学习率。

逐峰表示直接交叉注意力曾以当前简单开关做过验证筛查，结果明显差于匹配 Base24，因此不建议只把 `spectrum_peak_cross_attention` 翻为 true。若后续要重新利用逐峰表示，应改成有门控、零初始化残差的谱峰到原子/边交叉注意力，使模型从原 Base 行为平滑开始学习，而不是无门控地改变每层特征。

### 6. 将实验元数据用于 Base 扩散条件（下一候选，待批准）

数据审计确认元数据可用于训练和推理：三分之一数据的 train 输入 28,842 条、test 输入 885 条；`precursor_type`、`precursor_mz`、`collision_energy`、`instrument_type`、`ion_mode` 五个原始字段均为 100% 非空。现有解析器对碰撞能量、仪器和离子模式均可编码；前体 m/z 全覆盖、前体电荷/多聚体可解析 28,624/28,842 条 train 与 873/885 条 test；已知加合物词表覆盖约 84.2%/83.2%。谱图编码器预训练含有预测部分元数据的辅助头，但扩散训练的 `conditions` 只传分子式，`GlobalSpectrumEncoder.forward` 只接收峰和分子式，元数据目前没有直接条件化去噪器。

建议做一次增量训练：把碰撞能量六维解析值、前体质量/电荷/多聚体五维值、仪器类别、离子模式和已知加合物类别编码成低维条件；用零初始化门控残差加到 `g_S`，令新条件分支在初始化时严格保留旧 checkpoint 行为。通过现有 warm-start 从当前最佳的第32轮解冻 epoch36 连通性 checkpoint 起步，冻结原谱图编码器；固定训练6轮，去噪器学习率 `1e-5`、新条件适配器学习率 `1e-3`，其余沿用 seed42、三分之一 train split、8卡、全局 batch32、BF16，不跑验证集采样。末尾按885条test、100候选/32次末步尝试、连通性约束评估一次。只有相较21/52/67有准确率改善且主要次级指标没有明显回退，才将条件分支设为通用默认；本项目测试集已用于选择，结果仍属内部迭代证据。

若实施，预期改动文件：`src/datasets/condition_vocab.py`（共享元数据张量编码）、`src/datasets/fegdif_dataset.py`（将现有监督元数据放入模型条件）、`src/sample.py`（推理时从输入记录构造同一条件）、`src/models/diffusion_model.py`（配置开关和零门控条件残差）、`src/train.py`（warm-start 允许新增条件模块并设置其学习率）、`src/utils.py`（实验签名记录新增输入字段）、`configs/model/model_default.yaml`（通用开关）、`configs/train/train_default.yaml`（通用条件适配器学习率）。不新增一次性脚本或独立实验配置；训练时通过通用配置参数传入本实验设置。代码修改在获得批准前不实施。

## 暂不重复的方向

## 2026-11-29 Base36 阶段检查（仅验证集推理）

在用户指出 Base36 尚未充分优化后，暂停了此前误启动的碎片联合训练（仅运行到 step 200，未完成首轮、未验证、未产生可报告模型指标）。为先确认 Base36 本身的训练阶段贡献，使用同一三分之一验证集前 200 条谱图，对现有 Base24 epoch24、冻结注意力阶段 epoch30、epoch32、联合微调 epoch36 checkpoint 依次进行推理筛查。每条谱图生成10个候选，末步尝试8次，seed42，连通性筛选开启，MCES跳过。所有阶段完成，checkpoint 未修改；原始输出在服务器 `checkpoints/decoder/base36_rebuild_batch512/evaluation/base36_stage_screen_200x10_a8/`。

| Checkpoint | Accuracy@1 | Accuracy@5 | Accuracy@10 | Validity | Formula match | Tanimoto@10 | Morgan Tanimoto@10 | FGSim | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 epoch24 | 0.0% | 1.0% | 1.0% | 44.2% | 16.05% | 0.1949 | 0.1307 | 0.2883 | 0.00417 |
| Freeze epoch30 | 0.5% | 2.0% | 2.5% | 60.8% | 26.055% | 0.2728 | 0.1836 | 0.4025 | 0.00975 |
| Freeze epoch32 | 0.0% | 1.5% | 1.5% | 56.45% | 26.355% | 0.2439 | 0.1754 | 0.3651 | 0.00517 |
| Joint epoch36 | 0.0% | 1.0% | 1.0% | 60.0% | 27.05% | 0.2751 | 0.1826 | 0.4140 | 0.00375 |

Each checkpoint produced 2,000 candidates over the same 200 spectra. MCES@1/5/10 were not computed. These 200 validation spectra with 10 candidates are a screening diagnostic, not comparable to the full 885-spectrum test result 17/49/66 or historical 21/52/67. Stage30 leads this small screen on exact accuracy, while stage36 has higher validity/formula match and similar structural similarity; results are too noisy to select a checkpoint or justify additional training. The next gate was to evaluate all four checkpoints over the full 876-spectrum validation set; that comparison is complete and reported below. No fragment experiment should start before the Base36 audit is resolved.

### Full validation stage comparison (876 spectra; 10 candidates; 8 final attempts)

Ran the same seed42 protocol across all four saved checkpoints on all 876 validation spectra, with connected filtering enabled. MCES was skipped; the sampler computed all other current metrics. Results and per-stage JSON hashes are preserved on the server in `checkpoints/decoder/base36_rebuild_batch512/evaluation/base36_stage_screen_fullval_876x10_a8/`.

| Checkpoint | Accuracy@1 | Accuracy@5 | Accuracy@10 | Validity | Uniqueness | Formula match | Tanimoto@10 | Morgan Tanimoto@10 | FGSim | MRR@10 | Formula consistency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 epoch24 | 0.34% (3/876) | 1.14% (10/876) | 1.14% (10/876) | 44.90% | 98.96% | 15.91% | 0.2047 | 0.1345 | 0.2980 | 0.00666 | 12.69% |
| Freeze epoch30 | 0.34% (3/876) | 1.94% (17/876) | 2.05% (18/876) | 60.09% | 97.91% | 25.15% | 0.2705 | 0.1803 | 0.3913 | 0.00925 | 19.60% |
| Freeze epoch32 | 0.57% (5/876) | 2.05% (18/876) | 2.17% (19/876) | 57.35% | 97.71% | 25.72% | 0.2664 | 0.1802 | 0.3788 | 0.01126 | 20.62% |
| Joint epoch36 | 0.68% (6/876) | 1.94% (17/876) | 2.28% (20/876) | 59.90% | 97.62% | 27.11% | 0.2894 | 0.1899 | 0.4183 | 0.01250 | 21.63% |

All four stages sampled 8,760 candidates. For epoch36, 20 of 876 spectra had an exact structure among the 10 returned candidates; 6 were ranked first, 17 within five, and all 20 within ten. Thus both candidate coverage and ranking leave headroom; on this small candidate budget the pool itself is the larger ceiling for Top1. Paired exact-hit sets between epoch32 and epoch36 overlap on only 9 spectra (10 lost, 11 gained), so the 1–2 hit stage differences are not a stable per-spectrum improvement. The full-validation screen supports retaining epoch36 as the current Base36 checkpoint (best Top1/Top10 and best similarity metrics), while confirming that the rerun is not an exact restoration of historical test metrics.

These validation results use 10 candidates and 8 final attempts, so they must not be compared numerically with the 885-spectrum test evaluation at 100 candidates/32 final attempts (current 17/49/66; historical 21/52/67). A diagnostic on the first 200 validation spectra with 100 candidates and 32 final attempts is complete for both cached and legacy condition encoding; its results and candidate-level audit are reported below. No weights were changed, and the fragment run remains paused.

### Historical sampler-path discrepancy

The historical 21/52/67 manifest is tied to code commit `9669710` dated 2026-11-21. The later commit `1f81e03` (2026-11-22) changed `src/sample.py` to encode a spectrum condition once and expand its tensors across candidate draws; before that commit, inference repeated the input batch first and encoded the condition at the candidate batch size. The generated condition is conceptually identical, but different tensor batch shapes can change floating-point kernels and seeded categorical outcomes. The historical run manifest does not record the inference commit, so this remains a plausible but unverified source of score variation. A `--legacy-condition-batch-encoding` switch was added to both the sampler and its NIST20 evaluation wrapper to make the old path auditable.

The cached-condition and legacy-condition paths were compared on the same first 200 validation spectra with the epoch36 checkpoint, seed42, 100 candidates, 32 final attempts, and connected filtering. Each generated 20,000 candidates. Both summaries report Accuracy@1/5/10 = **0/9/12**; validity 0.6210, uniqueness 0.91763, formula match 0.3229, Formula Consistency 0.9410, Tanimoto@1/5/10 0.29631/0.40420/0.44261, Morgan Tanimoto@1/5/10 0.18359/0.27627/0.31061, FGSim 0.63944, and MRR@10 0.01946. MCES was skipped. The cached output SHA-256 is `6ca1fdd07f8d7a58e18f3bb6d74831ec4e28af0146f5e401e532a51d430be5c3`; the legacy output SHA-256 is `8ccebb6542c8ea069c541dada298643c907fc529c2b06f85bf975db708ddf066`. The paired candidate audit is complete: 198/200 spectra have identical 100-candidate lists and order; the other two differ at one candidate position each. There were no hit migrations at Top1/5/10/100. Audit SHA-256 is `c7845a5a1beb68f8a80f3a60c44f9dd34588a7fa8d292e0de79633a73a97b5e3`; the candidate-identity report SHA-256 is `a8e4796c89e0bc2ac75b4301d07cab7d88035479d4c6bbc47aefa273ec63908f`. This shows the sampler path caused only two isolated candidate substitutions in this first-200 validation comparison, without changing reported accuracy or other computed metrics. It is insufficient to explain the historical test difference.

The full-validation current epoch36 run at 100 candidates/32 final attempts is complete at `checkpoints/decoder/base36_rebuild_batch512/validation_diagnostic_new/validation_top100.json`: 876 spectra, 87,600 candidates, Accuracy@1/5/10 = 4/33/54, and MCES skipped. SHA-256: `c50f41e907c85ec69931de41893803b06949dd2923f527fddc79b692e97f719c`. The four-stage full-validation screen at 10 candidates/8 final attempts is also complete and is summarized above. Neither result uses the test split for model selection.

A subsequent attempt to run Base24 epoch24 on the full validation set at 100 candidates/32 final attempts was stopped after 23/438 spectra in each shard, once the completed four-stage full-validation screen was found. It is not a model result and must not be combined with the completed evaluation. Its parameters and cancellation reason are recorded in `checkpoints/decoder/base36_rebuild_batch512/validation_stage_comparison/base24/status.json`; partial files remain separate from the baseline.

- **候选重排序：** 已完成实验的 Accuracy@1/5/10 为 1.02%/3.39%/4.41%，相似度指标也低于原始 Base24；相关实现已移除。
- **逐峰交叉注意力：** 历史简单开关筛查低于匹配 Base24 控制；只考虑有门控零初始化残差的重新设计，不复跑原配置。
- **增加正键权重/高噪声权重：** 历史筛查没有提升 Top-10 accuracy，并降低了相似度指标。
- **训练期价态投影：** 128 条验证筛查的准确率没有变化，Top-10 相似度略降；当前 Base24 已开启该设置，不再单独重复该项。
- **推理预算：** 保持用户指定的 100 候选、32 次末步尝试，避免把方法预算变化混入模型改进。

- **全量训练：** 暂不安排；优先厘清 checkpoint、条件利用和约束利用是否到位。

- **碎片证据器/级联修正：** 本轮明确不纳入，先把 Base 去噪器、条件利用和训练策略做到最好；`h_k` 后续可另用于碎片证据器研究。

## 后续研究方向

若数据扩展和监督级联都未达到目标，再研究**训练集生成困难负例**：从训练谱图对应的 Base 生成候选，针对模型常见的同分子式近似结构错误训练结构判别/去噪目标。先只在训练数据构造，不用测试参考；这与上一版仅从训练分子库随机采同分子式负例的重排序不同。谱图—分子候选对比对齐也是近期 MS/MS retrieval 工作的研究方向，但不保证能迁移到本项目的生成候选分布。

## 结果解释边界

NIST20 测试集此前已经用于多轮模型比较，因此后续结果属于项目内部迭代，不应当作未触碰测试集的独立泛化估计。若要发表或作严格外部结论，应另准备从未用于选择的外部数据集。用户当前要求不做 validation 生成采样；本计划遵守这一点，但训练入口本身仍会按当前实现计算 validation loss。若也要求训练过程中完全不读取 validation，需要先获批修改训练入口以关闭该数据流。

## 参考

- Bushuiev et al., [MassSpecGym: A benchmark for the discovery and identification of molecules](https://arxiv.org/abs/2410.23326)：分别定义 MS/MS de novo 生成与候选分子检索任务，支持在实验中分开看候选覆盖与候选排序。
- Krzakala et al., [MSAlign: Aligning Molecule and Mass Spectra Foundation Models for Metabolite Identification](https://arxiv.org/abs/2605.19752)：研究候选检索的谱图—分子表示对齐和候选式对比目标；仅作为方向参考，不代表该方法已在本项目数据上验证。
- Vignac et al., [DiGress: Discrete Denoising diffusion for graph generation](https://arxiv.org/abs/2209.14734)：离散图扩散结合类别边缘转移和图级辅助特征，可作为评估图约束/训练目标设计的基础参考。
- Ho and Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)：通过条件丢弃联合训练条件/无条件预测并在采样中引导；若用于本项目，应只丢弃谱图条件、保留分子式原子约束，并单独校准强度。

## Base36 基线封存与下一步方案（2026-11-30）

### 已完成的保护操作

- 服务器当前工作区为 `main`，提交 `33a0bc56717c2a3473faedc7fc2a07c847cf1267`；核查时没有训练或评测进程，GPU 0、1 均空闲。
- 将 `checkpoints/decoder/base36_rebuild_batch512/` 整体复制到 `checkpoints/archive/base36_17_49_66_immutable_20261130/`。递归比较源与副本的路径、类型、大小和 SHA-256：292 个条目、261 个普通文件，缺失0、额外0、不匹配0。归档副本已去除写权限。
- 归档 `ARCHIVE_MANIFEST.json` 记录：epoch36 `joint36/best.pt` SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`；正式测试结果 `evaluation/test_top100.json` SHA-256 `b1502716631271beb8641cd194e47c88f47c6da12afdab91e76751e3070fbd3c`；该评测为885谱图、每谱图100候选、32次末步尝试，Top1/5/10命中17/49/66。
- 原始实验目录保持不变。任何后续 Base36 候选必须使用新的实验目录；不得覆盖上述原目录或只读归档。

服务器只读复核（2026-11-30）确认当前链条的阶段权重仍可用于验证集诊断：Base24 `base24/latest.pt` SHA-256 `e5696e84e31d929fe1deb727e1366d0eca1fe035482ad284f580d7801139cc1c`；冻结注意力阶段 `attention_to33/checkpoint_epoch30.pt` SHA-256 `e978f803bc9cbbd3cf4f4548d6b5ce7af2c4feb493c1b91af6a305055a6f4353`；冻结至32轮 `frozen32/latest.pt` SHA-256 `3a6987c86a5592de200758d7f852e6b19acf41819ba07557b1f84922a3415134`；联合微调 `joint36/latest.pt` SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。最后一个 SHA 与只读归档中的 `joint36/best.pt` 相同，归档基线未被改写。

已有全量 validation 结果中，当前 `joint36/latest.pt` 对应100候选/32次末步尝试、连通筛选的结果为 Top1/5/10 **4/33/54**（876条）。另一个旧诊断目录记录 **8/39/53**，但其 checkpoint 路径指向已不存在的 `checkpoints/decoder/base36/joint36/latest.pt`，且当前找不到该权重的 SHA；因此不能把旧分数当成当前模型的重复结果或据此推断采样随机波动。当前模型还没有在同一正式推理设置下对 epoch32 和 epoch36 做完配对验证，这仍是核准后优先执行的诊断。

阶段训练目录中的 `frozen32/eval_metrics.json` 和 `joint36/eval_metrics.json` 均为 `metrics: {}`、`best_validation_loss: null`，因为对应阶段清单关闭了训练期 validation；它们不能代替候选生成评测。Base24 与 attention 阶段虽保存了扩散验证损失，但这也不是 Top-k 结构恢复指标，不能用来在 epoch32/36 间选最终 Base36。

另一个训练参数细节：`warmup_steps=1000` 是写入每个阶段配置/检查点的设定值，但阶段续训通过 `--initialize-from-checkpoint` 继承 `global_step`，同时重置 AdamW。当前 checkpoint 的 `(epoch, global_step)` 分别为 Base24 `(24,21648)`、attention epoch30 `(30,27060)`、frozen32 `(32,28864)`、joint36 `(36,32472)`，每步数与每 epoch 902 batches 相符。训练器按 `global_step + batch_count + 1` 计算 warmup，因此 Base24 从 step0 起有1000步线性 warmup；24→30、30→32、32→36 阶段开始时 global_step 已远大于1000，配置虽然仍请求1000步，但实际首步已使用阶段完整学习率。历史提交 `9669710` 中同一 warm-start/global-step/warmup 逻辑未变，最佳分支清单也记录每个 `initialize-from-checkpoint` 边界重置 optimizer state；这比笼统写“每阶段 warmup 1000 步”更准确。若要重现最佳方案，不能在阶段边界把 global_step 归零，否则会引入额外的 LR warmup 差异。

上述推断与已保存 optimizer state 一致：Base24 的最终 LR 为 `1e-3`，attention epoch30 与 frozen32 为 `2e-4`，joint36 两组分别为 decoder `2e-5`、encoder `2e-6`（`lr_scale=0.1`）。因此实现阶段衔接时应同时核对 optimizer 是否重置、`global_step` 是否继承及参数组 LR；仅看配置中的 `warmup_steps` 不足以确认实际 LR 曲线。

离线复核已归档 epoch36 validation 的逐谱图进度文件（876条，每条100个候选），使用正式评分相同的 InChIKey exact-match 规则，没有重新加载模型或生成候选。真实分子进入候选池的有 **74/876**；其中 Top1命中4，rank2–5命中29，rank6–10命中21，rank11–20命中13，rank21–50命中6，rank51–100命中1。逐候选原始 SMILES 与通过分子式/连通筛选的 SMILES 都命中74条，说明这批 exact-match 候选没有被末步筛选丢弃。由此当前候选池的 Top-k 排序上限是 Top1/5/10均74条；相对当前排序，Top10最多还有20条、Top1最多还有70条的重排空间。该结论只描述当前 validation 候选池，不代表重排器一定能达到上限；生成召回仍是硬上限，后续 reranker 应先用这些覆盖率指标判断训练价值。

核准后用两条 `src.sample` 进程同时比较 `frozen32/latest.pt` 和 `joint36/latest.pt`，分别固定在物理 GPU0/GPU1；每个进程处理完整876条 validation，避免 `run_top10_nist20.py` 的分片子任务先各自计算 MCES、合并后又在总结果上重复计算 MCES。命令分别使用对应阶段的 `run_config.yaml`、明确指定 `data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz` 和 `annotation_data/validation_references.json.gz`、seed42、100候选、末步32次尝试、`--require-connected`、`--bond-presence-logit-bias 0.0`、`--save-graphs` 及 `--legacy-condition-batch-encoding`；legacy 开关匹配历史最佳提交 `9669710` 的“候选 batch 扩展后编码条件”路径，并会在本次结果中明确留标。不传 `--formula-guided-edge-repair` 和 `--skip-mces`，完整计算 MCES。输出分别写入 `checkpoints/decoder/base36_rebuild_batch512/evaluation/validation_stage_compare_20261130/epoch32/validation_top100.json` 和 `epoch36/validation_top100.json`，不覆盖现有文件。用 `nohup setsid` 启动并将 stdout/stderr 重定向到 `/dev/null`，不生成服务器日志；每条谱图完成后会写入 `*.progress.jsonl`，用于掉线后监控/续跑，最终 JSON 与 SHA 清单保留。既有 `Inference Time` 是每谱图平均采样秒数；当前 epoch36 参考值约24.61秒/谱图，故单个全 validation 的采样阶段约6小时，MCES 另计且受每对最多10秒 timeout 影响。

源码检查确认采样种子不依赖分片数：`src/sample.py` 先按 shard 抽取原始输入索引，再用 `local_index * num_shards + shard_index` 恢复该全局输入索引，并据此为每条谱图设定 seed。故 epoch32/36 即使保持同样的两卡分片，且历史评测曾用不同分片数，同一原始谱图的采样随机流仍由原始索引和 seed42决定；分片数不应本身改变候选随机序列。

### 待核准的 Base36 优化流程

1. 先用统一评测函数和固定推理参数在876条 validation 上比较已有阶段权重，报告所有可计算指标；已有10候选/8次末步尝试筛查只用于阶段诊断，不能与100候选/32次末步尝试正式结果直接比较。
2. 阶段父权重按实际训练清单选择：完整 Base24 使用 `base24/latest.pt`（或核验同权重的 `checkpoint_epoch24.pt`），不是 `base24/best.pt`；注意力阶段来源为 `attention_to33/checkpoint_epoch30.pt`；冻结至32轮后再联合微调至总第36轮。逐个核验阶段 SHA、配置、优化器重置和初始化来源。
3. 若验证集显示当前 epoch36 仍有改进空间，才从适当的历史阶段 checkpoint 建立新的 Base36 分支；每次只改一个变量，固定三分之一数据、seed42、双卡、相同有效 batch 和推理协议；训练轮数封顶于总第36轮，不做36轮后延长。若候选未在 validation 上稳定优于17/49/66模型，保留原模型为当前 Base36。
4. validation 选定后，对测试集只做一次最终确认，报告 Top1/5/10命中数、评测函数其余指标、耗时、候选覆盖率及 MCES 是否实际完成。不得把跳过或超时的 MCES 记作0。
5. 选定的 Base36、配置、阶段命令、完整训练清单、数据哈希、逐阶段权重哈希和完整评测结果归档后，才进入碎片监督/显式修正研究。碎片方法采用独立分支，从只读 Base36 初始化；证据异步/课程学习作为单独变量与固定证据策略配对比较。之后再根据候选池中真值已生成但排名靠后的比例决定是否训练 reranker。

此流程当前是草案，尚未启动阶段评测或新训练。由于历史最佳父模型的编码器 SHA 未记录、旧 checkpoint 不保存各 rank RNG 状态，目标是尽量逼近历史21/52/67，而非承诺字节级恢复。本文早期日期章节是当时的历史状态记录；如其中“运行中”描述与本节不同，以带日期的最新状态为准。

### 从现有代码和旧实验得到的执行约束

- 当前 Base36 的17/49/66已由完整885谱图回放逐项复现；raw train 与注释容器的 `X/A/S/formula` 逐谱图一致，键类别先验逐值一致；cached 与旧式条件编码的配对采样在200条验证集上没有 Top1/5/10 命中迁移。因此新一轮不应再把这三项当作首要排查对象。
- 训练实现的已知可控差异是 continuation 阶段的 GPU 划分：历史记录为8卡×4，本次可用2卡时为2卡×16，虽同为全局 batch32，rank 数、样本分片和随机流不同。当前 `src/train.py` 是每个 batch 立即反传和更新，没有梯度累积参数；训练数据经 worker 级 rank shards 输入，DDP 以 `join()` 支持 rank 输入数不等。因而不能只增加 `grad_accumulation=4`：还必须保证各 rank 在相同的优化更新边界同步、正确处理尾部不完整窗口，并按每个有效窗口的样本数缩放损失、裁剪梯度和推进 warmup/global_step。核准后若实现 `2卡×4、累积4次`，需先完成该逻辑的代码审查及有界 DDP smoke run；若无法通过，就用当前 `2卡×16、累积1次`，把微批和 rank 数差异记为未对齐，不宣称严格一致。即使累积方案通过，也只能对齐微批大小与有效 batch，不能恢复8卡 rank 流或历史缺失的 RNG 状态。
- Base36全验证的10候选/8次尝试筛查里，epoch36在Top1/Top10领先，epoch32在Top5多1；正式规模的Base36当前验证为4/33/54。审批后的阶段筛选应比较 epoch32 与 epoch36 的100候选/32次尝试全验证结果；若两者排序改变，再扩展到epoch24/30。测试集不参与选择。
- 已有候选排序实验不应原样重跑：其100候选生成池 train 端按不同 InChIKey分组做5折OOF，validation从11/41/54提升到19/46/60，但锁定测试从 Base36 的21/52/67变为19/57/69（Top1少2）。该实验的 fragment support、coverage、bond-type 三个特征在global_only候选上全部为0；它验证了结构/频次型ranker有用的可能性，但没有验证碎片特征。以后的ranker必须使用当前选定Base36产生的训练/验证候选，先做按InChIKey分组的OOF和独立validation，且保持候选池不变；只有validation Top1有稳定提升、Top5/10没有实质回退时才进入一次测试确认。
- 已有 `correction_error_focus_weight=0.2` 方案应标记为拒绝，不再复跑：200条教师强制验证中t300修正改变578条边，修正226个错误却新增324个错误；t100为110修正/336新增错误；t20为5修正/49新增错误。单纯增加support范围内的修正力度不足以保证纠错方向正确。
- 碎片标注不是经实验验证的真实产物离子标签：完整训练集仅约32.05%的峰带候选解释，带候选峰中约64.53%存在多候选，标注器不提供后验概率。后续碎片分支从Base36与编码器只读初始化，优先保留候选/映射边缘化和来源假设身份；区分source-subgraph键与经过氢迁移/化学修饰的product-ion键，未注释峰按未知而非负例处理。先比较原有监督和一种明确的软可靠度/证据可信门控，再单独加入随扩散时间变化的证据权重；使用同一验证样本的教师强制错误修正/伤害计数作为进入全量生成的前置门槛。
- 推荐总执行顺序：当前基线封存（已完成）→Base36验证诊断与一次受控≤36轮候选（待核准）→锁定 Base36→碎片监督与异步/课程式证据的成对实验→候选池固定的学习排序器→统一协议下和五个 baseline 比较。每个新增分支只变一个核心变量；实验无验证收益则停止该分支并保留记录，不删除或覆盖已选Base36。
- 2026-12-01 后续取得的 885 条 test 统一评测已包含 DiffMS/FRIGID 输出；它们是从官方初始化权重继续训练的项目微调版，不是官方零样本结果。其旧训练没有使用 validation 选 checkpoint；后续必须与官方权重零样本结果分开报告，并用 validation 重新训练/选模后再定最终比较版本。
- 该统一报告的严格原始分母目标应超过各 baseline 的逐项最高命中数。MIST+Neuraldecipher 为29/42/49，MIST+MSNovelist为25/50/53，MIST+MolForge为6/23/27，因此超过三者需至少30/51/54。当前 DiffMS-FT 为7/21/28，FRIGID-FT 为85/107/119；若要求超过全部五类 baseline，当前报告下的严格目标是至少 **86/108/120**。DiffMS 有522/885条 unsupported，FRIGID有499/885条 unsupported；比较中应把unsupported按全量分母记为失败，同时附报两种方法各自受支持子集上的配对结果，不能只比较覆盖率不同的分母。模型名称、是否官方权重/微调、训练数据和支持数都必须随指标展示。

### 2026-12-01 主执行路线：目标为超过全部 baseline

本节覆盖并取代本文较早的待执行建议。当前不可变 Base36 是 epoch36、17/49/66；历史21/52/67仅作参照。任何实验都从该只读模型复制到独立实验目录，不覆盖该权重。仅使用 `NIST20_third_subset`；实验进程以双卡 detached 启动，训练 stdout/stderr 丢弃，不创建服务器 `logs/`，所有设置、输入哈希、checkpoint哈希、进度和完整评测写入 manifest。

#### 当前已知基线与成功门槛

| 比较对象 | 当前 test Top1/5/10 命中/885 | 附加状态 | 严格超过所需命中 |
|---|---:|---|---:|
| Base36 | 17/49/66 | 不可变项目基线 | 目标是明显提升 |
| MIST+Neuraldecipher | 29/42/49 | 同一885条统一评分 | 30/51/54可超过三种MIST组合逐项最强值 |
| MIST+MSNovelist | 25/50/53 | 同一885条统一评分 | 同上 |
| MIST+MolForge | 6/23/27 | 同一885条统一评分 | 同上 |
| DiffMS-FT | 7/21/28 | 522/885 unsupported | 需另报363条受支持子集的配对比较 |
| FRIGID-FT | 85/107/119 | 499/885 unsupported | **86/108/120** 才能在全885分母严格超过 |

DiffMS当前项目微调清单记录从官方 checkpoint 开始，使用可训练全模型、12,095条可用三分之一训练谱图、75轮、batch96、AdamW LR `2e-4`、OneCycleLR；FRIGID清单记录从官方DLM与MIST编码器开始，使用12,914条可用训练谱图、10轮、batch64、LR `1e-5`、MIST冻结。两者都未使用 validation 选 checkpoint，所以现存分数是“项目微调、无验证选点”的探索性 baseline；不能写成未微调官方结果或经过验证选模的最终 baseline。已有清单分别为 `checkpoints/baseline_comparison_nist20_third_seed42/{diffms,frigid}/run_manifest.json`，源权重和训练后权重哈希均需保留。

已从同一885条保存预测按各方法 `status == null` 的 supported sample IDs 筛出子集，并用统一 evaluator 的 InChIKey exact-match 规则配对重算：DiffMS支持363条，Base36在这363条为7/17/26、DiffMS为7/21/28；FRIGID支持386条，Base36在这386条为9/20/29、FRIGID为85/107/119。两者的baseline命中均落在各自支持样本内。故FRIGID的优势不只是“unsupported按失败计分”造成；后续需在同一supported IDs上同时报告，并另处理adduct覆盖的产品问题。此为现存FT checkpoint的一次描述性比较，不作模型调参依据。

当前Base36 100候选池的 validation oracle 为74/876；已多次查看的 test 池 oracle 为85/885。Oracle表示候选中出现过真实 InChIKey 的谱图数，重排器无法超过它。特别是该固定 test 池即使完美重排，Top1/5/10也最多85，不能超过FRIGID-FT的85/107/119。因此不能把“重训ranker”当作击败所有baseline的充分方案，必须先提升候选生成召回。test oracle只作不可调参的可行性说明；后续候选预算和方法选择全部看 validation。

#### 执行顺序与判定门槛

1. **跑完当前冻结 Base36 的碎片监督分支。** 当前运行是seed42、双卡、每卡batch32、global batch64、12轮、Base36主干与谱图编码器冻结、annotation-pairs投影存在性/键类型监督各0.5；来源是只读17/49/66权重。训练结束先用validation损失选 `best.pt`，验证源主干与谱图编码器仍与源Base36逐张量相同，并保存配置/权重哈希。不能按test挑epoch。
2. **validation教师强制纠错门。** 对best checkpoint在完整876条validation运行 `src.audit_fragment_correction`，使用t=300/100/20、`--max-samples 876`、两卡各一个shard。这个审计把真值只用于模型前向之后的诊断。报告每个t的fix/harm、base/guided edge NLL、support AUC、coverage和按谱图配对区间。若关键timestep fix不大于harm，或NLL有实质回退，则不跑全候选生成、不跑test；据错误类型进入第5步的可靠度/异步证据小实验。
3. **validation全候选评估。** 只有教师强制门通过才在876条validation上按锁定协议生成100候选、每候选末步最多32次尝试、连通性筛选、无分子式修复、零成键bias；用项目统一评测器报告所有指标、候选池oracle及逐谱图命中迁移。以冻结Base36作配对对照。Top1/5/10优先，其他结构指标不得出现不可接受退化。
4. **先提升生成池oracle，再选择reranker。** 从validation中按不同分子 InChIKey 固定抽取200条、每分子一张谱图，记录抽样manifest；每张只生成一次最大500候选，再从同一候选序列的前100、前300、全部500分别计分，避免用不同随机流比较预算。记录每个前缀的unique valid候选、oracle@pool、Top1/5/10、公式一致性、时耗和显存。若oracle随预算增加仍未接近超过baseline所需的池覆盖，先检查采样多样性/重复率与扩散误差；不允许拿test调采样温度、bias或预算。只有候选池覆盖足够，才对全876 validation验证选定预算。
5. **碎片证据的后续方法按单变量分支。** 先看第2步各t的fix/harm：若证据只在部分扩散时间有用，再从Base36初始化零增量的t-conditioned trust gate，让模型按timestep、峰/解释置信度和投影不确定度决定证据幅度；先做teacher-forced audit，再做validation生成。若错误主要来自注释歧义，则先做候选质量软权重/来源子结构与product-ion修饰的可靠度区分，未注释峰始终视为未知而非负例。课程学习只作为其后的独立训练日程对照（固定架构和总步数，渐进启用碎片损失），不与时间门控一次性混改。已有 `correction_error_focus_weight=0.2` 和仅加大原始support力度的路线已被validation证据否决，不重跑。
6. **reranker只在固定候选池上研究。** 重新用选定生成器从第三分之一train的不同InChIKey分组生成候选，按完整InChIKey做grouped 5-fold OOF；训练/验证候选池独立，验证阶段只测一次。可用raw生成分数、重复频次、有效性/化学特征，以及经验证非零且有用的碎片支持/置信度/跨timestep稳定性。禁止使用真值InChIKey或test标签作输入。旧ranker validation虽从11/41/54升到19/46/60，但test Top1从21降到19且碎片特征全为0；所以不原样复跑。验证上需稳定提高Top1且Top5/10不实质下降，才有资格进入锁定test。
7. **重做baseline正式参考。** 首先分别用未改官方权重在同一validation/test输入评估DiffMS和FRIGID，保留原始支持状态；再从官方权重启动项目三分之一train微调，确保只用可处理且有标签的train样本训练，完整validation选checkpoint，不把test用于梯度、epoch、超参或adduct规则选择。FRIGID与DiffMS的输入/adduct/元素适配必须遵循各自原代码和论文；不能把不支持样本偷偷删出总分母或伪造adduct。官方零样本、现存无validation选点FT、新validation选点FT三种结果分列。必要时另报各自supported IDs上的Base36配对分数。
8. **锁定后只做一次最终885-test对照。** 在validation选定Base/碎片模型、candidate预算和reranker之后，冻结所有设置，统一生成/评分Base36及五类baseline；主表使用全885分母与full InChIKey exact match，unsupported计未命中，另表给supported-only配对结果。报告Accuracy@1/5/10命中数和比例、Validity、Uniqueness、Formula Match/Consistency、Tanimoto、Morgan、FGSim、MRR、MCES@1/5/10、候选oracle、支持率、推理时长；MCES timeout/null必须如实报告。目标至少达到FRIGID全量分母严格门槛86/108/120，并超过MIST阈值30/51/54；达不到就报告未超过，不能以某一子集或单一指标宣称胜出。

#### Base36训练重开条件

已完成的full-budget validation stage comparison为epoch24 5/24/36、epoch30 6/34/51、epoch32 7/32/51、epoch36 4/33/54。epoch32在validation Top1领先、epoch36在Top10领先，故epoch36仍是按历史链定义的锚点，epoch32保留作对照。当前先完成碎片分支；只有纠错/候选扩增后仍显示基础去噪器是主要瓶颈，才重开Base36训练。若重开，只从已有epoch24/30/32选择父权重，在总epoch36封顶内一次改变注意力冻结/解冻时点或有效batch实现，不做36轮后续训。每条分支单独目录，原Base36永远只读保留；先看876 validation，最终test只在整条方法锁定后运行。

### 断点恢复的逐 rank RNG 状态（2026-11-30）

提交 `42ac1f2` 为后续训练增加了 epoch 边界的随机数状态续接：每个 rank 在验证完成后捕获 Python、NumPy、PyTorch CPU 与当前 CUDA device RNG；通过现有 Gloo control group 汇总所有 rank 状态，并写入 epoch boundary checkpoint。`--resume` 在 world size 匹配且 checkpoint 带完整状态时恢复本 rank 状态。Base36 阶段启动器在未完成阶段优先选择含完整 RNG 信息的 `last_epoch.pt`，否则才使用 step checkpoint。

step checkpoint 明确标记为 `mid_epoch_rank0_without_all_rank_rng`，因为目前只有 rank 0 定期保存 step checkpoint，不能伪称它可精确续接全部 rank 的随机流。旧权重不含该字段，因此新逻辑不能补回历史 RNG；它只能让之后产生的完整 epoch checkpoint 更可靠地续跑。该改动只通过远端 Conda 环境 `py_compile` 和 CUDA0 上 RNG capture/restore 加 `torch.save`/`torch.load` 往返验证；没有启动 DDP 训练，也没有训练效果验证。工作站无 PyTorch，因此未做本地 torch 测试。

### 2026-12-02 用户指定的 test-only 碎片实验策略

本轮按用户要求不使用 validation 选择方法或 checkpoint。训练数据仍仅为 NIST20 三分之一 train；test 标签只在固定训练方案完成、checkpoint 预先确定后用于统一 evaluator，不参与训练梯度、候选过滤或特征拟合。NIST20 test 既往已反复用于内部比较，因此本轮所有 test 数字均标为内部探索，不作为独立泛化结论。

服务器恢复时发现 2026-12-01 的 annotation-pairs DDP 已停止，step550 `latest.pt` 和 `checkpoint_step_00000550.pt` 均存在且哈希一致；载荷记录 `epoch=1`、`batch_in_epoch=98`、`global_step=550`、`rng_checkpoint_scope=mid_epoch_rank0_without_all_rank_rng`。载荷的 `best_val=1.1877158526416238` 证明该运行第一个 epoch 已评估 validation。2026-12-02 已从 step550 恢复，使用 `--skip-validation` 续跑；当前进程仍在运行，step750→800耗时799.108秒，step800 checkpoint SHA-256 为 `69416847cd55d4bd09ce308f5985703d366f068005aefeba667613d2a6415d04`。训练终点预先固定为12轮最终 checkpoint。step550中途检查点没有所有 rank 的 RNG 状态，故优化器与模型状态可续接，但续跑后的随机流不能宣称逐位复现。

执行顺序：

1. **已完成：** 核对 step550 checkpoint、数据哈希、源 Base36 哈希和当前代码提交；确认没有重复训练进程后，以双卡 detached 方式从 step550 续跑。恢复后使用 `--skip-validation`，固定完成12轮；最终用 `last_epoch.pt`/最终 `latest.pt`，不按 validation 或 test 挑选中间 epoch。当前最新进度 global_step 904（固定步快照 step900）；后续只监控该进程和 checkpoint，不另起同配置训练。
2. 先对当前 annotation-pairs 分支使用固定 seed42 和历史推理预算（885条、每谱图100候选、每候选最多32次末步尝试、连通性筛选、无公式修复、bond bias=0）跑完整 test。Base36 对照使用只读17/49/66 checkpoint与同一 evaluator。报告 evaluator 所有指标、候选 oracle 和逐样本 Top-k 命中迁移。
3. 若完整测试耗时过高，可先用预先固定的200条 test 谱图筛查，但样本列表和哈希必须在看到结果前写入 manifest；通过后才跑885条全量。子集结果不和885分母的 baseline 混比。
4. 对有潜力的碎片分支，下一项单变量实验为零初始化 timestep-conditioned trust gate，使证据强度随扩散步、峰解释置信度和 mapping 不确定性变化。候选解释保持边缘化；未注释峰、跨映射未覆盖边按未知处理；来源子结构键与 product-ion 修饰分开。之后才独立比较软可靠度和固定总步数的课程学习，不同时改变架构和训练日程。
5. 只有候选池 oracle 有提升后才做 reranker：仅用 train 生成的候选和 train reference，按完整 InChIKey 做 grouped OOF；模型与超参数在训练 fold 内确定，test 只做评分。不得把 test InChIKey 或测试命中标签用于候选特征、训练或调参。
6. DiffMS/FRIGID 后续微调使用论文预先固定的训练配置与 epoch，不使用 validation 选 checkpoint；官方零样本、已有微调版和论文配置重训版分别报告。最终统一比较必须同时列全885分母和相同 supported IDs 的配对结果。

每个分支的探索性门槛：相对17/49/66至少增加2个 Top1 且 Top5/10 不下降，其他主要指标无明显退化，才继续投入；达到历史21/52/67是追平目标。超过 MIST 家族需要至少30/51/54；严格超过当前FRIGID-FT则需86/108/120。现有Base36 test 100候选池 oracle 为85，故 reranker 单独无法达到FRIGID门槛，必须先提高生成覆盖。即使达到门槛，反复使用的test只支持内部探索结论。

### Validation inference-mode pinning (2026-11-30)

The archived `17/49/66` test state file does not record `condition_encoding_mode`, so it cannot prove whether that evaluation used cached condition encoding or the historical repeated-candidate-batch path. The 200-spectrum paired audit found no Top1/5/10 hit migration between these two paths, but this only bounds that validation sample. The pending full-validation stage comparison therefore explicitly passes `--legacy-condition-batch-encoding` to match the sampler implementation at historical commit `9669710`; the new result JSON records this mode. Preserve the existing 17/49/66 artifact as-is and report its inference-mode metadata as unknown.

### Full-budget legacy-path stage comparison (2026-11-30; complete)

After user approval, evaluated the existing stage checkpoints on all 876 spectra of `NIST20_third_subset/validation` with the legacy repeated-candidate-batch condition path. This is an inference-only comparison: no training ran, and all source checkpoints remained read-only. Each stage used seed42, 100 candidates per spectrum, up to 32 final-step attempts, connected-molecule filtering, zero bond-presence bias, no formula-guided repair, graph output enabled, and the full evaluator with MCES enabled. Code commit was `f3b13a1c30f87a3d249d3ba62f67960b921329a2`; validation input SHA-256 `f37fd8bc103e86a4240fc049cf5cf7e5daa6f01f58e5409b1a8768fd3ea01994` and reference SHA-256 `8523250c5257cc7b01fdbbe2043cc09d00f74d7f76e4ed952589bf0feb83fbe5`. Outputs are under server directory `checkpoints/decoder/base36_rebuild_batch512/evaluation/base36_stage_comparison_approval_20261130/`, with launch metadata, sampler progress, state files, and merged candidate JSON. The four evaluated checkpoint SHA-256 values were Base24 epoch24 `e5696e84e31d929fe1deb727e1366d0eca1fe035482ad284f580d7801139cc1c`, frozen attention epoch30 `e978f803bc9cbbd3cf4f4548d6b5ce7af2c4feb493c1b91af6a305055a6f4353`, frozen epoch32 `3a6987c86a5592de200758d7f852e6b19acf41819ba07557b1f84922a3415134`, and joint epoch36 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`.

| Stage checkpoint | Accuracy@1/5/10 hits | Validity | Uniqueness | Formula match | Formula consistency | Tanimoto@1/5/10 | Morgan Tanimoto@1/5/10 | FGSim | MRR@10 | Seconds/spectrum | MCES timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Base24 epoch24 | 5 / 24 / 36 | 0.48781 | 0.95687 | 0.20531 | 0.83938 | 0.27742 / 0.36879 / 0.40133 | 0.17097 / 0.24244 / 0.27107 | 0.59000 | 0.01422 | 23.8882 | 244 |
| Frozen attention epoch30 | 6 / 34 / 51 | 0.61608 | 0.91415 | 0.30002 | 0.92626 | 0.30544 / 0.40229 / 0.44283 | 0.19026 / 0.27249 / 0.31124 | 0.63599 | 0.01997 | 24.5879 | 334 |
| Frozen through epoch32 | 7 / 32 / 51 | 0.60041 | 0.90784 | 0.32418 | 0.92660 | 0.30519 / 0.39750 / 0.44062 | 0.19020 / 0.26933 / 0.30597 | 0.63061 | 0.02074 | 24.5005 | 331 |
| Joint epoch36 | 4 / 33 / 54 | 0.62087 | 0.90972 | 0.32349 | 0.93025 | 0.30547 / 0.40544 / 0.44369 | 0.19167 / 0.27447 / 0.31074 | 0.63375 | 0.02038 | 24.5353 | 333 |

MCES was enabled in all three completed stages, but 244/334/331 candidate-reference searches timed out. Accordingly the stage JSON reports `MCES@1/5/10 = null` where any rank's minimum could not be established; null is unknown, not zero. Exact-match accuracy and the other listed metrics completed for all 876 references. The table's decimal metrics are proportions; the accuracy cells are integer hit counts.

The observed validation change from epoch24 to epoch30 is +1/+10/+15 exact hits at Top1/5/10, with clear gains in validity, formula agreement and structural similarity. From epoch30 to epoch32 the result is mixed: +1/−2/0 hits, with slightly improved formula match/consistency and slightly lower validity/similarity. From epoch32 to epoch36, joint fine-tuning gives −3/+1/+3 exact hits; validity, uniqueness, formula match/consistency, similarity and MRR are all mixed. Epoch36's Top1 and Top5 validation hits (4/33) equal the previously cached-condition result, while Top10 is 54 (the per-stage output is now confirmed to have 876 references). These are validation results and do not establish test-set superiority. Stage36 improves Top10 versus epoch32, but epoch32 has the strongest Top1; neither dominates across all metrics.

At the last successful remote check on 2026-11-30, the epoch36 progress file contained all 876 spectra in both shards and its detached `src.sample --resume` worker was still computing final MCES-enabled metrics on CPU. After reconnecting, the final merged JSON was present and the worker had exited; the run is complete. Per-stage output SHA-256 values are epoch24 `da8e2ae7e22797f98471a43ea93f89a3bd1e69df0e5957d0e9ae41e40b54897c`, epoch30 `15529cafcbea04982097b86afd75715218bed6533f043061ba1c87cf8304878b`, epoch32 `cb62d8618bf2480237a81ee92e32a1f02736f23ccedcf01295ee70657061be87`, and epoch36 `38593f6330acc36709914b0b0e32255274cd4c4b060ab2eac9af84741b26ed65`. These are verified SHA-256 values from the server files and refer to each merged `validation_top100.json`.

A paired exact-hit audit was recomputed from the saved per-candidate outputs using RDKit full InChIKeys. Each cell below is `both / A-only / B-only` across the same 876 spectra; `100` is candidate-pool coverage, not rank accuracy.

| Checkpoint pair (A vs B) | Top1 | Top5 | Top10 | Top100 pool |
| --- | ---: | ---: | ---: | ---: |
| epoch30 vs epoch32 | 1 / 5 / 6 | 18 / 16 / 14 | 37 / 14 / 14 | 51 / 16 / 19 |
| epoch32 vs epoch36 | 2 / 5 / 2 | 22 / 10 / 11 | 39 / 12 / 15 | 54 / 16 / 20 |
| epoch30 vs epoch36 | 2 / 4 / 2 | 21 / 13 / 12 | 39 / 12 / 15 | 54 / 13 / 20 |

Epoch36 therefore covers 74 validation references in its 100-candidate pool versus 70 for epoch32, but the pools share only 54 references: epoch36 adds 20 and loses 16 relative to epoch32. At Top1, epoch32 has five hits absent from epoch36 while epoch36 has two absent from epoch32; at Top10 the counts are nearly balanced (12 epoch32-only, 15 epoch36-only). This is a small validation sample difference and does not establish statistical superiority. Keep epoch36 as the historically aligned Base36 anchor, and retain epoch32 as a useful frozen-stage comparison for subsequent fragment experiments.

Full per-spectrum outputs and all metrics remain available at the server paths above. The summary values here omit verbose decode-failure dictionaries; consult each immutable output JSON for those. Keep the original epoch36 checkpoint and its 17/49/66 test report unchanged. This stage comparison alone does not authorize test-set tuning; use validation for any checkpoint selection.

### Historical Base36 code-diff applicability (2026-11-30)

Static diff of `9669710..HEAD` shows the changed `FragmentRelationEncoder` capacity/defaults (local nodes16→32, local edges24→64, chunk/checkpoint options, mapping auxiliaries) are not active in Base24/Base36 `global_only` forward: `encode_condition` skips fragment-relation encoding for that ablation, and the new correction-focus weight defaults to0. The GraphTransformer/peak-attention implementation itself is unchanged; the Base36 pipeline toggles the existing zero-gated peak attention at the recorded stage. The global-only base-valence projection was refactored, but code inspection shows the same masked softmax → expected-valence excess → three penalty updates from original base log-probabilities → symmetrize/normalize equation when configured as the historical run did (`true`, weight0.1, three iterations); this is a static equivalence assessment, not a numeric replay. In `src/train.py`, raw split/reference plumbing and future RNG checkpointing were added, while the historical warm-start, optimizer reset, inherited global_step, per-batch backward/step and warmup logic remain. Raw-vs-annotation input parity was separately verified exactly. Thus the established training-trajectory differences remain chiefly the missing identity/RNG of the historical encoder/Base24 restart and continuation DDP topology/microbatch (8×4 historical vs 2×16 current), rather than the later fragment loss/options being silently enabled.
