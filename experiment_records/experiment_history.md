# 实验过程与结果

本文集中保存 Base24/Base36 的训练阶段、实验结果、评测协议、服务器运行说明和基线复现记录。方法定义与公式保留在仓库根目录 README。

## 近期碎片架构筛选与代码回滚（2026-11-24）

在相同的前 200 条 validation 谱图上，固定 Base36 及编码器、每谱图 100 候选和 32 次末步尝试，对 300 步额外训练的对照及图条件碎片解释门控作配对比较。来源 checkpoint 的 Top1/5/10/候选池命中为 **4/11/12/14**；续训对照和门控组均为 **3/10/11/13**。两组命中的是完全相同的样本，门控没有新增命中。Tanimoto@10 为来源 0.4544、对照 0.4500、门控 0.4486；Morgan@10 与有效率也未改善。训练日志中的投影校准改善没有转化为生成收益，因此门控不进入通用模型，也不扩展到测试集。此前局部节点辅助监督同样未带来命中提升，相关实验入口已回滚。未做效果筛选的图消息适配器只保留历史记录和 smoke checkpoint，不留在通用代码中。详细配置、结果及来源路径见 [图条件门控记录](graph_conditioned_trust_20261124.json)、[局部节点监督记录](local_fragment_nodes_screen_20261124.json) 和 [图适配器记录](fragment_graph_adapter_20261124.json)。

## 阶段实验结果
### 同一评测器复核历史碎片模型与三个 MIST（2026-11-24）

使用已保存的候选重新计分，没有重跑生成。所有方法均以全部 885 条测试谱图为分母；逐条校验输入编号和顺序，本方法转换时还校验参考结构与分子式。完整记录见 [统一比较记录](unified_fragment_comparison_20261124.json)。本次明确跳过 MCES，该项为 N/A。

| 模型 | Top1 / Top5 / Top10 命中 | Tanimoto@10 | Morgan@10 | 统一 FGSim | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base36 | 21 / 52 / 67 | 0.456147 | 0.318817 | 0.442574 | 0.038838 |
| 普通监督级联 | 25 / 52 / 67 | 0.459135 | 0.320902 | 0.438056 | 0.041076 |
| support 级联 | 22 / 55 / 70 | 0.457466 | 0.321634 | 0.439744 | 0.040682 |
| 投影监督 V4 | 24 / 52 / 67 | 0.455998 | 0.319999 | 0.448065 | 0.041209 |
| MIST+Neuraldecipher | 29 / 42 / 49 | 0.241822 | 0.204279 | 0.279176 | 0.039640 |
| MIST+MSNovelist | 25 / 50 / 53 | 0.112676 | 0.102788 | 0.125122 | 0.040152 |
| MIST+MolForge | 6 / 23 / 27 | 0.159218 | 0.152726 | 0.199911 | 0.013583 |

这里 FGSim 使用第一候选的二值官能团指纹；采样日志中约 0.64 的数值使用前十候选的最大计数指纹相似度，两者不可混用。准确率复核未变，但普通级联和 support 的统一 FGSim 略低于 Base36，尚无全面提升。原生成预算仍须披露：本方法 100 候选、32 次末步尝试；MIST 为已保存的 10 候选结果。本表保留修复投影端点问题之前生成的历史候选，不代表当前代码重新生成的成绩。

### 碎片证据级联测试（2026-11-22）

在冻结 Base36 主模型后训练 cascade_supervised 分支，并按相同测试集、100 候选/32 次末步尝试和连通性规则评测。统一 InChIKey 评测结果如下：

| 模型 | Top1 / Top5 / Top10 命中 | Validity | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: |
| Base36 | 21 / 52 / 67 | 0.6381 | 0.4561 | 0.3188 |
| 冻结 Base36 的监督碎片级联 | **25** / 52 / 67 | 0.6319 | 0.4591 | 0.3209 |
| 支持约束级联（support） | 22 / **55** / **70** | 0.6351 | **0.4575** | **0.3216** |
| 支持约束 + 价态引导（support_valence） | 22 / **55** / **70** | 0.6352 | **0.4575** | 0.3215 |

两种引导均使用同一监督级联 checkpoint、885 条测试谱图、100 候选和32次末步尝试；support_valence 在 support 的每步投影修正上增加价态惩罚。Top1/5/10 与 support 完全相同（22/55/70），Validity 从0.6351微升至0.6352，Tanimoto@10持平，Morgan Tanimoto@10从0.3216微降至0.3215，未显示有意义的总体提升。该轮跳过耗时较长的精确 MCES，support_valence 推理约34.45秒/谱图（Base36约24.63秒）。因此无 support 级联当前 Top1 最好（25），两种 support 引导的 Top5/10最好（55/70），但所有碎片级联方法的Top1仍低于README记录的最强 baseline 29。下一步重点提升训练得到的碎片预测和母体边投影，而不是继续叠加采样规则。候选级命中迁移和限制见准确率提升计划。NIST20 test 已用于项目内部迭代，不是独立泛化评估集。

### Base24 第 30 轮解冻时机实验（2026-11-21）

从门控逐峰注意力分支第 30 轮检查点继续训练：注意力保持开启，在第 30 轮开始联合微调谱图编码器，训练至总第 36 轮；训练期间不加载验证集。使用与此前第 33 轮解冻实验相同的去噪器/编码器学习率 2e-5/2e-6、三分之一训练集、全局 batch 32 和 BF16。测试时统一开启连通性过滤，采用 885 条谱图、每条 100 个候选和 32 次末步尝试，88500 个候选完整生成；MCES 按要求跳过。

| 解冻时机 | Top1 / Top5 / Top10 命中数 | Validity | Uniqueness | Formula consistency | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 30 轮解冻，训练到第 36 轮（本实验） | **20 / 44 / 55** | 0.6278 | 0.8958 | 0.9198 | 0.4485 | 0.3092 |
| 第 33 轮解冻，训练到第 36 轮（此前均衡方案） | 14 / **51 / 64** | 0.6349 | 0.8912 | 0.9261 | 0.4537 | 0.3147 |

提前到第 30 轮解冻的结果为 20/44/55；第 32 轮解冻的后续实验达到 21/52/67，成为目前更均衡的 epoch36 方案。见 [experiment_records/base24_attention_freeze8_unfreeze4_seed42_manifest.json](experiment_records/base24_attention_freeze8_unfreeze4_seed42_manifest.json)。NIST20 test 已用于项目内部迭代，不是未触碰的最终泛化集。

### Base24 第 32 轮解冻时机实验（2026-11-21）

从已启用门控逐峰注意力、编码器冻结的第 30 轮权重继续冻结训练 2 轮至第 32 轮，然后以去噪器/编码器学习率 2e-5/2e-6 联合微调 4 轮至第 36 轮。两阶段均用三分之一 train 子集、8 张 GPU、全局 batch 32、BF16；训练不加载验证集。测试开启连通性过滤，885 条谱图均生成 100 个候选、每候选最多 32 次末步尝试，88500 个候选完整保存；MCES 跳过。

| 解冻时机 | Top1 / Top5 / Top10 命中 | Validity | Uniqueness | Formula consistency | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 30 轮解冻，训练到第 36 轮 | 20 / 44 / 55 | 0.6278 | 0.8958 | 0.9198 | 0.4485 | 0.3092 |
| 第 32 轮解冻，训练到第 36 轮（当前最佳） | **21 / 52 / 67** | **0.6381** | **0.8920** | 0.9209 | **0.4561** | **0.3188** |
| 第 33 轮解冻，训练到第 36 轮 | 14 / 51 / 64 | 0.6349 | 0.8912 | **0.9261** | 0.4537 | 0.3147 |

第 32 轮解冻方案在三项准确率上都优于另外两个时机。它比第 33 轮解冻多 7/1/3 个 Top1/5/10 命中，比第 30 轮解冻多 1/8/12 个命中；有效率、唯一率、Tanimoto@10 和 Morgan@10 也较高，分子式一致性则略低于第 33 轮方案。相比 MIST+MSNovelist 的 25/50/53，本模型 Top5/10 多 2/14 个命中，Top1 仍少 4 个。当前连通性筛选的最佳 checkpoint 为该分支 epoch36，但尚未全面超过 baseline。完整记录见上述 manifest。

### 当前最佳 checkpoint 上的末步成键偏置组合（2026-11-21）

固定第32轮解冻、联合微调到第36轮的 checkpoint 和100候选/32次末步尝试，在连通性筛选基础上只增加 bond_presence_logit_bias=0.1。885条测试谱图全部完成，共88,500个候选；MCES跳过。

| 推理设置 | Top1 / Top5 / Top10 命中 | Validity | Formula consistency | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 连通性筛选，偏置0 | 21 / 52 / 67 | 0.6381 | 0.9209 | 0.4561 | 0.3188 |
| 连通性筛选，偏置0.1 | **22** / 52 / 66 | 0.6375 | 0.9212 | 0.4556 | 0.3187 |

偏置带来1个Top1命中、Top5持平、Top10少1个；其余变化都很小，不构成一致提升。保留偏置关闭为当前默认。完整配置、哈希及指标见 [experiment_records/base24_epoch36_connected_bias01_unfreeze32_seed42_manifest.json](experiment_records/base24_epoch36_connected_bias01_unfreeze32_seed42_manifest.json)。

### Base24 逐峰注意力 + 谱图编码器联合微调（2026-11-21）

从 Base24 epoch 24 latest.pt 初始化，在三分之一 train 子集继续训练至总 epoch 33（新增 9 epoch）；启用逐层零门控逐峰注意力并解冻谱图编码器。8 张 GPU，每卡 batch size 4（全局 32），去噪器学习率 5e-5，编码器学习率 5e-6，BF16。只做训练内验证损失计算，没有验证集候选采样。最终以 epoch 33 latest.pt 按 100 候选/32 次末步尝试评测全部 885 条 test 谱图；MCES 汇总因耗时停止，其他指标由完整的 88,500 个候选重新汇总。

| 方法 | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM（top-1 二值协议） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 原始模型 | 1.469% | 3.616% | 5.085% | 0.4073 | 0.2719 | 0.3016 |
| 冻结编码器的门控逐峰注意力 | 1.808% | 4.294% | 5.537% | 0.4417 | 0.3044 | 0.3343 |
| 联合微调（本实验） | 1.469% | 4.859% | 6.102% | 0.4458 | 0.3038 | 0.3464 |
| MIST+Neuraldecipher | 3.277% | 4.746% | 5.537% | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

本实验在 Accuracy@10 上以 54/885 命中超过 MIST+MSNovelist 的 53/885；Accuracy@5 为 43/885，也略高于 Neuraldecipher 的 42/885。Accuracy@1 仍是 13/885，与 Base24 一样且低于两个强 baseline，因此当前提升集中在 Top‑k 覆盖，不能说所有排名位置都已超过 baseline。FGSim top‑1 数值已按统一评测器的连通结构规则重算；先前未排除不连通预测的值不再用于横向比较。NIST20 test 曾用于多轮迭代，这些数字仅作项目内部比较。

完整配置和指标见 [experiment_records/base24_peak_attention_encoder_joint_seed42_manifest.json](experiment_records/base24_peak_attention_encoder_joint_seed42_manifest.json)；服务器产物位于 checkpoints/runs/base24_peak_attention_encoder_joint_seed42_v2/。

### 门控逐峰模型的低学习率编码器续训（2026-11-21）

从冻结编码器的门控逐峰注意力模型 epoch 33 初始化，解冻谱图编码器续训 6 epoch 至 epoch 39；去噪器学习率 2e-5、编码器学习率 2e-6，其余仍是三分之一 train 子集、8 卡、全局 batch 32、BF16。测试 latest.pt 使用同一 885 条谱图、100 候选/32 次末步尝试。完整记录见 [experiment_records/base24_gated_peak_attention_encoder_unfreeze_seed42_manifest.json](experiment_records/base24_gated_peak_attention_encoder_unfreeze_seed42_manifest.json)。

| checkpoint | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 Base24 | 1.469% | 3.616% | 5.085% | 0.4073 | 0.2719 | 0.3016 |
| 联合微调 epoch 33 | 1.469% | 4.859% | 6.102% | 0.4458 | 0.3038 | 0.3464 |
| 低 LR 编码器微调 latest epoch 39 | 1.356% | 4.520% | 5.989% | 0.4485 | 0.3089 | 0.3487 |
| 低 LR 编码器微调 best epoch 36 | 1.469% | 5.085% | 7.006% | 0.4493 | 0.3133 | 0.3568 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

best epoch 36 的 Top‑1/5/10 为 13/45/62 条：Top‑1 与 Base24 持平，Top‑5 比 Base24 多 13 条，Top‑10 多 17 条；Top‑10 比 MIST+MSNovelist 的 53/885 多 9 条，但 Top‑1 和 Top‑5 仍落后。相较 epoch 39，epoch 36 的 Top‑1/5/10 分别多 1/5/9 条，Morgan@10 也由 0.3089 增至 0.3133。统一连通结构协议下的 top‑1 FGSim 为 0.3568，高于 Base24 的 0.3016。epoch 36 的有效率为 0.6348、唯一率为 0.8909；与 epoch 39 相比有效率略低、唯一率略高。MCES 因耗时汇总停止而不可用。本实验已完成 best checkpoint 评测，但仍未在所有准确率位置超过最强 baseline。

### best epoch 36 的低学习率续训（2026-11-21）

从上述 best epoch 36 权重续训至 epoch 42，使用三分之一 train 子集、8 张 A800、全局 batch size 32、BF16；去噪器学习率 1e-5、编码器学习率 1e-6，新增 6 轮，训练期间不加载验证集。测试沿用 885 条谱图、每条 100 个候选和末步最多 32 次尝试。88500 个候选已完整生成并完成非 MCES 指标计算；为避免 MCES 长时间阻塞，在候选完整保存后跳过精确 MCES 搜索，因此 MCES 指标不可用。

| checkpoint | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM top-1（连通结构） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| best epoch 36 | 1.469% | 5.085% | 7.006% | 0.4493 | 0.3133 | 0.3568 |
| 低学习率续训 epoch 42 | 1.469% | 5.311% | 6.667% | 0.4496 | 0.3176 | 0.3393 |

epoch 42 相比 epoch 36 的 Accuracy@1 持平、Accuracy@5 增加 2 个命中，但 Accuracy@10 减少 3 个命中，top-1 连通 FGSim 下降；Tanimoto@10、Morgan@10 和有效率略升。该续训没有全面优于 epoch 36，因此 epoch 36 仍是当前首选 checkpoint。相较 Base24 原始模型，epoch 42 的 Accuracy@1 持平、Accuracy@5/10 更高；但相较 MIST+MSNovelist，Top-1/5 仍较低，只有 Top-10 较高，不能称为全面超过 baseline。

详细参数、产物路径及指标口径见 [experiment_records/base24_best36_low_lr_continuation_seed42_manifest.json](experiment_records/base24_best36_low_lr_continuation_seed42_manifest.json)。

### best epoch 36 的连通性约束推理（2026-11-21）

使用同一个 epoch36 checkpoint、同一 885 条测试谱图和 seed 42，在每个候选末步增加“只接受单连通结构”的约束；候选数和末步尝试数仍为 100/32，没有训练或修改模型代码。88500 个候选均已保存。精确 MCES 搜索耗时过长，候选完整后跳过，MCES 指标记为不可用。

| checkpoint / 推理设置 | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | top-1 二值 FGSim（连通） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| epoch36，原始采样约束 | 1.469% | 5.085% | 7.006% | 0.4493 | 0.3133 | 0.3579* |
| epoch36，要求候选连通 | 1.582% | 5.763% | 7.232% | 0.4537 | 0.3147 | 0.4446 |
| MIST+Neuraldecipher | 3.277% | 4.746% | 5.537% | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

要求连通后，Accuracy@1/5/10 分别比 epoch36 原始采样多 1/6/2 个命中；Tanimoto@10、Morgan@10 和按相同代码重算的 top-1 二值 FGSim 也提高。Validity 从 0.6348 到 0.6349、uniqueness 从 0.8909 到 0.8912，变化很小；Formula Consistency 从 0.9567 降到 0.9261。与 MIST+MSNovelist 相比，Top-5/10 现高 1/11 个命中，但 Top-1 仍低 11 个命中，因此还没有全面超过最强 baseline。该测试集已用于多轮迭代，结果仅用于项目内部比较。

* epoch36 的二值 FGSim 使用本次同一脚本从保存的原始候选文件重算为 0.3579；历史 manifest 的 0.3568 来自早先一次重算。两者均使用连通结构置零规则，本表采用同口径重算值。推理输出内的 FGSim 字段是 top-10 最大值，不等于此处 top-1 二值 FGSim。

完整参数、sha256、原始输出路径及指标口径见 [experiment_records/base24_best36_connected_bias01_seed42_manifest.json](experiment_records/base24_best36_connected_bias01_seed42_manifest.json) 和 [experiment_records/base24_best36_require_connected_seed42_manifest.json](experiment_records/base24_best36_require_connected_seed42_manifest.json)。

### epoch36 连通性约束 + 分子式引导修复（2026-11-21）

在上一轮 epoch36 的单连通候选约束基础上增加已有的分子式引导边修复，仍使用相同 checkpoint、seed 42、885 条测试谱图、100 候选/32 次末步尝试；未修改模型权重。88500 个候选完整保存。MCES 指标未计算。

| 设置 | Accuracy@1/5/10 命中 | Tanimoto@10 | Morgan@10 | 输出 FGSim（top-10 最大） | Formula Consistency | Validity | Uniqueness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅连通性约束 | 14 / 51 / 64 | 0.4537 | 0.3147 | 0.6412 | 0.9261 | 0.6349 | 0.8912 |
| 连通性 + 分子式引导修复 | 14 / 51 / 64 | 0.4580 | 0.3182 | 0.6469 | 0.9618 | 0.6349 | 0.8738 |

分子式引导修复提高了结构相似度和 Formula Consistency，但准确率没有变化，uniqueness 下降约 0.0175；因此目前保留“仅连通性约束”作为首选推理设置。两种设置都只在 Top-5/10 超过 MIST+MSNovelist，Top-1 仍低 11 个命中，尚未全面超过 baseline。top-1 二值 FGSim 用同一临时脚本重算为 0.4461 → 0.4471（仅 +0.0011）；历史 manifest 中的 0.4446 使用较早的重算口径，不与此处小差值混用。MCES 搜索为跳过耗时计算而关闭，其 timeout 字段已清空，不代表 0 次超时或实际测得的超时数。NIST20 test 多次用于项目内比较，不能视为独立留出集。

完整配置、产物路径、哈希与指标说明见 [experiment_records/base24_best36_connected_formula_repair_seed42_manifest.json](experiment_records/base24_best36_connected_formula_repair_seed42_manifest.json)。

### Base24 门控逐峰注意力实验（2026-11-21）

从 Base24 epoch 24 latest.pt warm-start，冻结谱图编码器，增加逐层零初始化 tanh 门控的逐峰交叉注意力，续训至 epoch 33；使用三分之一 train 子集，8 张 GPU，目标全局 batch size 32，学习率 2e-4。测试使用 NIST20 third-subset 的全部 885 条谱图，每条 100 个候选、末步最多 32 次尝试。候选采样完整；MCES 汇总因一个分片在 MCES 耗时限制内未结束而不可用。

| 方法 | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM（共享 top-1 协议） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 原始模型 | 1.469% | 3.616% | 5.085% | 0.4073 | 0.2719 | 0.3016 |
| 门控逐峰注意力 | 1.808% | 4.294% | 5.537% | 0.4417 | 0.3044 | 0.3343 |
| MIST+Neuraldecipher | 3.277% | 4.746% | 5.537% | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

该实验提升了原始 Base24 的 Accuracy@1/5/10 及列出的相似度指标；Accuracy@10 与 MIST+Neuraldecipher 持平，仍低于 MIST+MSNovelist，故尚未超过最强 baseline。验证损失较 warm-start 模型变差，说明训练 loss 选模与测试表现并不完全一致。详细结果、限制及产物路径记录于服务器 checkpoints/runs/base24_gated_peak_attention_seed42/experiment_manifest.json；测试候选保存在同目录下的 test_latest_seed42/。

### 已归档的失败实验：Base24 候选重排序（2026-11-21）

本次训练使用三分之一训练注释，10 epoch、AdamW、学习率 3e-4、每个正例 32 个同分子式负例，seed 42；测试只重排已保存的 Base24 100 候选池。对 885 条测试谱图的统一评测结果如下：

| 方法 | Accuracy@1 | Accuracy@5 | Accuracy@10 | MCES@10 | Tanimoto@10 | Morgan@10 | FGSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 原始排序 | 1.47% | 3.62% | 5.08% | 12.0458 | 0.4073 | 0.2719 | 0.3016 |
| Base24 候选重排序 | 1.02% | 3.39% | 4.41% | 12.1887 | 0.4013 | 0.2663 | 0.2851 |
| MIST+Neuraldecipher | 3.28% | 4.75% | 5.54% | 29.0169 | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.82% | 5.65% | 5.99% | 38.5791 | 0.1127 | 0.1028 | 0.1356 |

重排序实现已从代码库移除。本次结果仅作为历史记录：重排序没有带来提升，且 Top-1/Top-5/Top-10 与相似度指标均低于 Base24 原始排序。服务器上的指标、权重和训练日志保留在 checkpoints/runs/base24_candidate_ranker_seed42/，不属于当前训练/推理代码。

test/ 保留 9 个核心回归测试模块，分别覆盖数据准备与缓存、模型训练行为、采样、报告指标及基线评测协议；仅移除了已经删除的诊断功能专属测试。

## 附录 B：当前实验协议与服务器运行

### B.1 数据边界与可复用编码器

谱图编码器使用 data/Processed data/NIST20_json_split_seed42/train.json 的全部有效训练谱图；validation.json 仅用于每轮检索评估与选择最佳检查点；test 不参与训练或选模。该阶段读取谱图、分子式及训练期辅助实验字段，不读取母体边图、SDF、碎片注释或参考 SMILES。每轮按分子组遍历合格谱图，匹配条件下的谱图优先配对。训练上限为 20 轮，至少训练 10 轮；同分子式检索 R@1 连续 5 轮没有达到 0.002 的实质提升后早停。单纯规定 8 轮不足以判断收敛，实际采用验证集最佳轮次。批大小分别按每卡分子组数和每次优化更新的全局分子组数设定。

编码器预训练由专用入口执行，可按本次运行指定 GPU、随机种子、每卡批大小和全局有效批大小。GPU 选择应依据实际空闲资源，不固定使用某些卡号。

新产物独立保存在 checkpoints/encoders/nist20_full_train_seed42_gpu45_bs256_v2/：最佳权重供后续生成实验复用，最新权重用于中断续训；每轮验证分数、吞吐率和显存峰值写入指标记录，训练配置与清单记录输入文件状态、GPU、随机种子和有效批大小。新目录不会覆盖上一版编码器权重。每卡 256 组、两卡合计 512 组、梯度累积 1 次；相较之前每卡 64 组、累积 4 次，保持每次更新的全局分子组数 512，同时给 GPU 更大的连续计算批次。批内对比学习的负例池随微批变大，因此是否改善表征仍以固定验证指标为准。逐峰增强损失和跨能量损失已改为批量张量计算，减少逐谱图 GPU 同步；确定性的谱图预处理在首轮后从内存复用，原始谱图与训练标签没有删减。相同训练设置可续训或复用完成的权重；数据或参数变化时使用新的实验目录。

### B.2 Base24 训练、测试与基线比较

默认数据使用全量 NIST20 train/validation 注释，默认推理预算为 100 个候选、32 次末步尝试。Base36 使用已准备好的三分之一训练子集。训练、验证、测试的结果写入独立目录 checkpoints/runs/<run-name>/；编码器权重从 checkpoints/encoders/ 读取。

Base36 默认训练策略由三个连续阶段组成，使用同一全量训练预训练编码器和固定三分之一 train 子集。第一阶段训练 global-only Base24 共 24 轮，开启可微 Base 价态投影、冻结谱图编码器，学习率为 $10^{-3}$；该阶段不启用逐峰交叉注意力。第二阶段从 Base24 检查点继续，在编码器冻结时启用零门控逐峰交叉注意力训练至总第 32 轮，学习率为 $2\times10^{-4}$。第三阶段从第 32 轮继续，解冻编码器并以去噪器学习率 $2\times10^{-5}$、编码器学习率 $2\times10^{-6}$ 联合训练至第 36 轮。后两阶段使用 BF16、全局 batch 32，且不加载验证集。当前通用模型与训练配置的取值对应第三阶段；前两阶段按上述训练阶段参数切换。完整阶段边界、配置与权重哈希见对应实验清单。

通用训练入口默认仍读取全量训练注释；Base36 的已测方案使用固定三分之一 train 子集。训练阶段、数据范围、随机种子、批大小和空闲 GPU 可按单次运行配置。验证集评估与测试集评估可以分别执行；正式对比应使用同一测试子集、100 候选/32 次末步尝试及同一评测器。基线比较由正式比较入口完成。

### 诊断与消融代码归档

一次性诊断、消融比较和候选重排脚本已从 src/ 移除，以保留基础训练、推理与正式基线评测流程。已完成实验的 manifest、汇总和配置快照仍保存在 experiment_records/，作为历史记录；其中记录的旧采样预算和旧数据路径仅用于复现历史结果。


## 基线复现代码

baseline/ 是 MS2Mol-baselines 提交 5a42d9e12f062f03c18fb9aedd9b4b977707097d 的源码快照，保留原有目录结构和方法代码；未复制数据、检查点或运行结果。主项目的 [比较入口](src/compare_baselines_nist20.py) 直接传入根目录 data/ 下的 SDF、实验划分、输出路径；不创建 baseline/data 链接，也不改基线网络或训练逻辑。

基线项目默认对完整 NIST20 测试集生成至多 10 个候选；已登记的旧主线输出采用每谱图 5 个候选；本方法新运行默认生成 100 个候选。跨方法主表统一谱图 ID、参考结构、评测器和最终输出的前 10 个名次；各方法生成预算作为方法配置差异单独列出。配对消融仍保持相同生成预算。

### 与三种 MIST 组合及 MSAnchor 在相同测试子集比较

基线比较使用相同划分目录中的训练、验证和测试输入，指定独立的结果目录，并选择待运行的模型。固定三分之一子集的输入和参考结构取自 data/Processed data/NIST20_third_subset/。三个 MIST 组合的 decoder 按指定 train/validation 训练，并共用原方法公开预训练的 MIST 谱图编码器。GPU 应依据运行时空闲资源选择。

该比较流程依次调用基线训练器、推理器和统一评测器；结果汇总在独立比较目录的报告文件中。论文式主表评测各方法**最终输出**的候选：本方法使用按推理策略筛选、排序后的 SMILES，其他方法使用各自输出的候选；同一个评测器对它们执行 RDKit 合法性、单连通、去重和分子式检查，无效候选占据原名次，不递补。本方法未经筛选的原始生成指标只作内部诊断，不能与主表混用。Accuracy、MCES、Tanimoto、Morgan Tanimoto 报告 @1/@5/@10；Formula Consistency 报告 @1/@10，表示前 k 个有效候选中是否至少一个满足目标分子式；MRR 限于前 10 名。MCES 求解失败时使用真值与候选的总键数作为惩罚。旧结果每谱图生成 5 个候选时，@10 与 MRR@10 显示 N/A；新主表使用各方法各自的生成预算并注明数值，统一比较前 10 名。本地统一评测采用当前代码定义，不能直接声称与图中其他论文的公开数字完全同口径。服务器须已有该数据子集、NIST20 原始 SDF，以及本方法的测试候选和进度记录。入口会核对本方法输出中每条谱图的分子式、参考结构与顺序，避免误配不同测试子集。比较时可分别执行训练与评估，也可只选择一种模型。选择 Neuraldecipher 时，入口会在指定可见卡上准备独立的 CDDD 环境，并关闭 JAX 的启动时显存预分配；MIST 权重只从当前项目的基线权重目录读取，用户可从旧项目手动复制。论文中必须分别报告本方法与 MIST 的编码器预训练来源。

MSAnchor 是单独的可选实验。原适配器两阶段均读取所指定的数据划分，不改变训练逻辑。该复现存在论文未公开参数的实现选择，不能标注为官方原始实现，训练量也明显高于三种 MIST decoder。

### 其他生成基线的数据入口

DiffMS、FRIGID、MADGEN、MBGen 可通过比较流程选择。入口将同一测试谱图 JSONL 和根目录 data/ 路径传给原推理适配器，不要求创建基线专用数据链接。它们目前是**已有权重的推理入口**：DiffMS、FRIGID 可使用其资源准备流程；MADGEN、MBGen 没有公开的端到端权重，必须指定已训练权重。FRIGID 需要包含整套权重的目录。MADGEN 还依赖其仅使用训练数据的 scaffold 检索器，不能只凭生成器权重完成推理。权重的训练数据来源应在报告中单独标明，不能把外部预训练结果写成相同子集训练结果。

已有 DiffMS 权重可在相同测试输入上单独评估，并由统一评测器与本方法比较。其他生成基线也可按模型名称选择；需要本地权重的方法需提供对应权重位置。统一汇总写入比较结果目录中的报告文件。


## 仓库结构与运行入口

| 路径 | 用途 |
| --- | --- |
| configs/ | 数据、模型和训练参数。 |
| data_processing/ | NIST20 划分、参考结构整理和碎片注释生成。 |
| src/datasets/ | 谱图与注释数据读取。 |
| src/models/ | 谱图编码器、图去噪器和碎片证据模块。 |
| src/diffusion/ | 扩散噪声调度与转移计算。 |
| src/analysis/、src/metrics/ | 化学结构处理与评估指标。 |
| src/pretrain_nist20_encoder.py、src/experiment_nist20.py | 可复用谱图编码器训练入口（默认全量划分，可显式指定 train/validation 文件）与固定三分之一生成实验入口。 |
| src/train_global_spectrum_encoder.py、src/train.py、src/sample.py | 底层训练与推理入口。 |
| test/ | 核心行为测试。 |
| data/、checkpoints/、outputs/ | 本地数据、权重和实验结果，不纳入 Git；清理源码时保留。 |

训练、推理和评测由仓库中的对应入口完成。历史权重与结果保存在服务器原有目录；旧训练代码可通过 Git 历史恢复。

## 当前 Base36 默认基线与评测登记（2026-12-01）

当前默认模型是 epoch36 重建权重，不是已删除的历史最佳权重。只读归档为 `checkpoints/archive/base36_17_49_66_immutable_20261130/`，归档清单确认保存完整；主权重 SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`，正式885谱图结果为 **17/49/66**。历史最好 **21/52/67** 只作为结果对照。

当前统一比较（分母885）为：Base36 17/49/66；MIST+Neuraldecipher 29/42/49；MIST+MSNovelist 25/50/53；MIST+MolForge 6/23/27；DiffMS-FT 7/21/28；FRIGID-FT 85/107/119。DiffMS-FT有522个不支持样本、FRIGID-FT有499个不支持样本，均按全体885谱图计命中并另行披露支持范围。二者是项目微调结果，不能标成未经微调的官方基线。完整二级指标在 HPC `checkpoints/baseline_comparison_nist20_third_seed42/metrics_mces_parallel/final_combined/metrics.json`，SHA-256 `5a09f29493f0b90ca623525213691755087b37acb8e9345aeedfba8fc58396e3`；摘要 CSV SHA-256 `0ff405fba0a7809f712f16c393b8112d7fd2b72fc2529c0a44a12dd5948700bb`。不同批次 MCES timeout 不一致，不能直接比较其 MCES 列。

配置文件当前默认指向 Base36 最终联合阶段：seed42、global-only、门控逐峰注意力开启、编码器解冻、decoder/encoder LR `2e-5`/`2e-6`、BF16、双卡每卡batch16、有效batch32；推理为100候选、32次末步尝试、连通性筛选、无分子式修复、成键偏置0。全量分阶段训练必须使用 `src/reproduce_base36.py`，其中 Base24/attention/frozen/joint 阶段仍分别显式覆盖其参数。

历史 `base36_annotation_pairs` 训练计划引用的旧21/52/67 checkpoint 已删除，服务器上没有该任务的有效模型产物或运行进程；原计划和旧运行登记已标记为过期/未启动，不能照旧执行。下一次碎片实验应从上述只读保存的当前 Base36 初始化，单独建立新清单和输出目录；不会改变或覆盖 Base36 默认权重。
