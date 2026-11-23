# 基于谱图条件与局部碎片证据的分子图离散扩散生成

给定串联质谱峰列表及目标分子式，模型推断满足元素组成约束的分子连接图。目标分子式确定图的原子类别与数量；离散扩散过程仅生成原子对的化学键类别。方法先在完整 train split 上预训练并独立保存谱图编码器，再用固定三分之一 train 子集训练基础图去噪器，最后冻结基础图去噪器，训练碎片证据预测器与级联键修正器。推理时，在每个反向扩散步将局部碎片证据投影到当前母体图，对键类别分布进行修正。

## 当前默认配置与目录约定

`configs/config.yaml` 是唯一通用模型配置，数据集、训练、模型和采样配置由它组合。默认训练/验证注释读取 `data/Processed data/NIST20_json_split_seed42_annotation_chem/` 下的全量文件。推理默认每谱图生成 100 个候选，每个候选末步最多尝试 32 次（初始采样加最多 31 次补抽），并要求最终候选为单连通分子；末步成键对数几率偏置默认关闭，可通过 `--bond-presence-logit-bias 0.1` 显式启用。当前最佳 epoch36 时机方案在连通性筛选下为 21/52/67；叠加偏置0.1后为22/52/66，属于Top1与Top10之间的轻微权衡，因此暂不作为默认。参数可按单次运行覆盖，通用默认不绑定任何 checkpoint 或训练轮数。

固定轮次续训且不使用验证集时，训练入口支持 `--skip-validation`：它不会加载或评估验证集，并会把每轮最后的模型保存为 `best.pt`；此模式的 `eval_metrics.json` 中验证损失为 `null`。

推理时，同一谱图的多个候选共用一次谱图/碎片条件编码，再沿候选维广播；每个候选仍独立执行扩散采样。此处理避免碎片局部键解码随候选数重复占用显存，不改变候选数、末步重试设置或模型权重。

需要使用三分之一数据时，显式传入 `--fraction 0.3333333333333333` 和 `--data-dir "data/Processed data/NIST20_third_subset"`；默认值保持全量。原始数据放在 `data/Raw data/`，全量拆分与注释放在 `data/Processed data/`，派生子集也只放在 `data/Processed data/`。编码器权重统一放入 `checkpoints/encoders/`，新训练输出放入 `checkpoints/runs/<run-name>/`；已登记的旧实验目录和 `experiment_records/` 历史快照保留原位，避免破坏可复现路径。

当前保留的主流程入口是 `src.train`、`src.sample`、`src.experiment_nist20`、`src.experiment_subset_nist20`、`src.pretrain_nist20_encoder`、`src.run_top10_nist20` 和正式汇总/基线评测代码。一次性诊断、实验专用重排序和消融比较代码均已清理。

后续 Base24 准确率提升计划见 [`experiment_records/accuracy_improvement_plan.md`](experiment_records/accuracy_improvement_plan.md)。

### 碎片证据级联测试（2026-11-22）

在冻结 Base36 主模型后训练 `cascade_supervised` 分支，并按相同测试集、100 候选/32 次末步尝试和连通性规则评测。统一 InChIKey 评测结果如下：

| 模型 | Top1 / Top5 / Top10 命中 | Validity | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: |
| Base36 | 21 / 52 / 67 | 0.6381 | 0.4561 | 0.3188 |
| 冻结 Base36 的监督碎片级联 | **25** / 52 / 67 | 0.6319 | 0.4591 | 0.3209 |
| 支持约束级联（support） | 22 / **55** / **70** | 0.6351 | **0.4575** | **0.3216** |
| 支持约束 + 价态引导（support_valence） | 22 / **55** / **70** | 0.6352 | **0.4575** | 0.3215 |

两种引导均使用同一监督级联 checkpoint、885 条测试谱图、100 候选和32次末步尝试；`support_valence` 在 `support` 的每步投影修正上增加价态惩罚。Top1/5/10 与 `support` 完全相同（22/55/70），Validity 从0.6351微升至0.6352，Tanimoto@10持平，Morgan Tanimoto@10从0.3216微降至0.3215，未显示有意义的总体提升。该轮跳过耗时较长的精确 MCES，`support_valence` 推理约34.45秒/谱图（Base36约24.63秒）。因此无 support 级联当前 Top1 最好（25），两种 support 引导的 Top5/10最好（55/70），但所有碎片级联方法的Top1仍低于README记录的最强 baseline 29。下一步重点提升训练得到的碎片预测和母体边投影，而不是继续叠加采样规则。候选级命中迁移和限制见准确率提升计划。NIST20 test 已用于项目内部迭代，不是独立泛化评估集。

### Base24 第 30 轮解冻时机实验（2026-11-21）

从门控逐峰注意力分支第 30 轮检查点继续训练：注意力保持开启，在第 30 轮开始联合微调谱图编码器，训练至总第 36 轮；训练期间不加载验证集。使用与此前第 33 轮解冻实验相同的去噪器/编码器学习率 `2e-5`/`2e-6`、三分之一训练集、全局 batch 32 和 BF16。测试时统一开启连通性过滤，采用 885 条谱图、每条 100 个候选和 32 次末步尝试，88500 个候选完整生成；MCES 按要求跳过。

| 解冻时机 | Top1 / Top5 / Top10 命中数 | Validity | Uniqueness | Formula consistency | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 30 轮解冻，训练到第 36 轮（本实验） | **20 / 44 / 55** | 0.6278 | 0.8958 | 0.9198 | 0.4485 | 0.3092 |
| 第 33 轮解冻，训练到第 36 轮（此前均衡方案） | 14 / **51 / 64** | 0.6349 | 0.8912 | 0.9261 | 0.4537 | 0.3147 |

提前到第 30 轮解冻的结果为 20/44/55；第 32 轮解冻的后续实验达到 21/52/67，成为目前更均衡的 epoch36 方案。见 [`experiment_records/base24_attention_freeze8_unfreeze4_seed42_manifest.json`](experiment_records/base24_attention_freeze8_unfreeze4_seed42_manifest.json)。NIST20 test 已用于项目内部迭代，不是未触碰的最终泛化集。

### Base24 第 32 轮解冻时机实验（2026-11-21）

从已启用门控逐峰注意力、编码器冻结的第 30 轮权重继续冻结训练 2 轮至第 32 轮，然后以去噪器/编码器学习率 `2e-5`/`2e-6` 联合微调 4 轮至第 36 轮。两阶段均用三分之一 train 子集、8 张 GPU、全局 batch 32、BF16；训练不加载验证集。测试开启连通性过滤，885 条谱图均生成 100 个候选、每候选最多 32 次末步尝试，88500 个候选完整保存；MCES 跳过。

| 解冻时机 | Top1 / Top5 / Top10 命中 | Validity | Uniqueness | Formula consistency | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 30 轮解冻，训练到第 36 轮 | 20 / 44 / 55 | 0.6278 | 0.8958 | 0.9198 | 0.4485 | 0.3092 |
| 第 32 轮解冻，训练到第 36 轮（当前最佳） | **21 / 52 / 67** | **0.6381** | **0.8920** | 0.9209 | **0.4561** | **0.3188** |
| 第 33 轮解冻，训练到第 36 轮 | 14 / 51 / 64 | 0.6349 | 0.8912 | **0.9261** | 0.4537 | 0.3147 |

第 32 轮解冻方案在三项准确率上都优于另外两个时机。它比第 33 轮解冻多 7/1/3 个 Top1/5/10 命中，比第 30 轮解冻多 1/8/12 个命中；有效率、唯一率、Tanimoto@10 和 Morgan@10 也较高，分子式一致性则略低于第 33 轮方案。相比 MIST+MSNovelist 的 25/50/53，本模型 Top5/10 多 2/14 个命中，Top1 仍少 4 个。当前连通性筛选的最佳 checkpoint 为该分支 epoch36，但尚未全面超过 baseline。完整记录见上述 manifest。

### 当前最佳 checkpoint 上的末步成键偏置组合（2026-11-21）

固定第32轮解冻、联合微调到第36轮的 checkpoint 和100候选/32次末步尝试，在连通性筛选基础上只增加 `bond_presence_logit_bias=0.1`。885条测试谱图全部完成，共88,500个候选；MCES跳过。

| 推理设置 | Top1 / Top5 / Top10 命中 | Validity | Formula consistency | Tanimoto@10 | Morgan@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 连通性筛选，偏置0 | 21 / 52 / 67 | 0.6381 | 0.9209 | 0.4561 | 0.3188 |
| 连通性筛选，偏置0.1 | **22** / 52 / 66 | 0.6375 | 0.9212 | 0.4556 | 0.3187 |

偏置带来1个Top1命中、Top5持平、Top10少1个；其余变化都很小，不构成一致提升。保留偏置关闭为当前默认。完整配置、哈希及指标见 [`experiment_records/base24_epoch36_connected_bias01_unfreeze32_seed42_manifest.json`](experiment_records/base24_epoch36_connected_bias01_unfreeze32_seed42_manifest.json)。

### Base24 逐峰注意力 + 谱图编码器联合微调（2026-11-21）

从 Base24 epoch 24 `latest.pt` 初始化，在三分之一 train 子集继续训练至总 epoch 33（新增 9 epoch）；启用逐层零门控逐峰注意力并解冻谱图编码器。8 张 GPU，每卡 batch size 4（全局 32），去噪器学习率 `5e-5`，编码器学习率 `5e-6`，BF16。只做训练内验证损失计算，没有验证集候选采样。最终以 epoch 33 `latest.pt` 按 100 候选/32 次末步尝试评测全部 885 条 test 谱图；MCES 汇总因耗时停止，其他指标由完整的 88,500 个候选重新汇总。

| 方法 | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM（top-1 二值协议） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 原始模型 | 1.469% | 3.616% | 5.085% | 0.4073 | 0.2719 | 0.3016 |
| 冻结编码器的门控逐峰注意力 | 1.808% | 4.294% | 5.537% | 0.4417 | 0.3044 | 0.3343 |
| 联合微调（本实验） | 1.469% | 4.859% | 6.102% | 0.4458 | 0.3038 | 0.3464 |
| MIST+Neuraldecipher | 3.277% | 4.746% | 5.537% | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

本实验在 Accuracy@10 上以 54/885 命中超过 MIST+MSNovelist 的 53/885；Accuracy@5 为 43/885，也略高于 Neuraldecipher 的 42/885。Accuracy@1 仍是 13/885，与 Base24 一样且低于两个强 baseline，因此当前提升集中在 Top‑k 覆盖，不能说所有排名位置都已超过 baseline。FGSim top‑1 数值已按统一评测器的连通结构规则重算；先前未排除不连通预测的值不再用于横向比较。NIST20 test 曾用于多轮迭代，这些数字仅作项目内部比较。

完整配置和指标见 [`experiment_records/base24_peak_attention_encoder_joint_seed42_manifest.json`](experiment_records/base24_peak_attention_encoder_joint_seed42_manifest.json)；服务器产物位于 `checkpoints/runs/base24_peak_attention_encoder_joint_seed42_v2/`。

### 门控逐峰模型的低学习率编码器续训（2026-11-21）

从冻结编码器的门控逐峰注意力模型 epoch 33 初始化，解冻谱图编码器续训 6 epoch 至 epoch 39；去噪器学习率 `2e-5`、编码器学习率 `2e-6`，其余仍是三分之一 train 子集、8 卡、全局 batch 32、BF16。测试 `latest.pt` 使用同一 885 条谱图、100 候选/32 次末步尝试。完整记录见 [`experiment_records/base24_gated_peak_attention_encoder_unfreeze_seed42_manifest.json`](experiment_records/base24_gated_peak_attention_encoder_unfreeze_seed42_manifest.json)。

| checkpoint | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 Base24 | 1.469% | 3.616% | 5.085% | 0.4073 | 0.2719 | 0.3016 |
| 联合微调 epoch 33 | 1.469% | 4.859% | 6.102% | 0.4458 | 0.3038 | 0.3464 |
| 低 LR 编码器微调 latest epoch 39 | 1.356% | 4.520% | 5.989% | 0.4485 | 0.3089 | 0.3487 |
| 低 LR 编码器微调 best epoch 36 | 1.469% | 5.085% | 7.006% | 0.4493 | 0.3133 | 0.3568 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

best epoch 36 的 Top‑1/5/10 为 13/45/62 条：Top‑1 与 Base24 持平，Top‑5 比 Base24 多 13 条，Top‑10 多 17 条；Top‑10 比 MIST+MSNovelist 的 53/885 多 9 条，但 Top‑1 和 Top‑5 仍落后。相较 epoch 39，epoch 36 的 Top‑1/5/10 分别多 1/5/9 条，Morgan@10 也由 0.3089 增至 0.3133。统一连通结构协议下的 top‑1 FGSim 为 0.3568，高于 Base24 的 0.3016。epoch 36 的有效率为 0.6348、唯一率为 0.8909；与 epoch 39 相比有效率略低、唯一率略高。MCES 因耗时汇总停止而不可用。本实验已完成 best checkpoint 评测，但仍未在所有准确率位置超过最强 baseline。

### best epoch 36 的低学习率续训（2026-11-21）

从上述 best epoch 36 权重续训至 epoch 42，使用三分之一 train 子集、8 张 A800、全局 batch size 32、BF16；去噪器学习率 `1e-5`、编码器学习率 `1e-6`，新增 6 轮，训练期间不加载验证集。测试沿用 885 条谱图、每条 100 个候选和末步最多 32 次尝试。88500 个候选已完整生成并完成非 MCES 指标计算；为避免 MCES 长时间阻塞，在候选完整保存后跳过精确 MCES 搜索，因此 MCES 指标不可用。

| checkpoint | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM top-1（连通结构） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| best epoch 36 | 1.469% | 5.085% | 7.006% | 0.4493 | 0.3133 | 0.3568 |
| 低学习率续训 epoch 42 | 1.469% | 5.311% | 6.667% | 0.4496 | 0.3176 | 0.3393 |

epoch 42 相比 epoch 36 的 Accuracy@1 持平、Accuracy@5 增加 2 个命中，但 Accuracy@10 减少 3 个命中，top-1 连通 FGSim 下降；Tanimoto@10、Morgan@10 和有效率略升。该续训没有全面优于 epoch 36，因此 epoch 36 仍是当前首选 checkpoint。相较 Base24 原始模型，epoch 42 的 Accuracy@1 持平、Accuracy@5/10 更高；但相较 MIST+MSNovelist，Top-1/5 仍较低，只有 Top-10 较高，不能称为全面超过 baseline。

详细参数、产物路径及指标口径见 [`experiment_records/base24_best36_low_lr_continuation_seed42_manifest.json`](experiment_records/base24_best36_low_lr_continuation_seed42_manifest.json)。

### best epoch 36 的连通性约束推理（2026-11-21）

使用同一个 epoch36 checkpoint、同一 885 条测试谱图和 seed 42，在每个候选末步增加现有的 `--require-connected` 约束；候选数和末步尝试数仍为 100/32，没有训练或修改模型代码。88500 个候选均已保存。精确 MCES 搜索耗时过长，候选完整后跳过，MCES 指标记为不可用。

| checkpoint / 推理设置 | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | top-1 二值 FGSim（连通） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| epoch36，原始采样约束 | 1.469% | 5.085% | 7.006% | 0.4493 | 0.3133 | 0.3579* |
| epoch36，要求候选连通 | 1.582% | 5.763% | 7.232% | 0.4537 | 0.3147 | 0.4446 |
| MIST+Neuraldecipher | 3.277% | 4.746% | 5.537% | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

要求连通后，Accuracy@1/5/10 分别比 epoch36 原始采样多 1/6/2 个命中；Tanimoto@10、Morgan@10 和按相同代码重算的 top-1 二值 FGSim 也提高。Validity 从 0.6348 到 0.6349、uniqueness 从 0.8909 到 0.8912，变化很小；Formula Consistency 从 0.9567 降到 0.9261。与 MIST+MSNovelist 相比，Top-5/10 现高 1/11 个命中，但 Top-1 仍低 11 个命中，因此还没有全面超过最强 baseline。该测试集已用于多轮迭代，结果仅用于项目内部比较。

* epoch36 的二值 FGSim 使用本次同一脚本从保存的原始候选文件重算为 0.3579；历史 manifest 的 0.3568 来自早先一次重算。两者均使用连通结构置零规则，本表采用同口径重算值。推理输出内的 `FGSim` 字段是 top-10 最大值，不等于此处 top-1 二值 FGSim。

完整参数、sha256、原始输出路径及指标口径见 [`experiment_records/base24_best36_connected_bias01_seed42_manifest.json`](experiment_records/base24_best36_connected_bias01_seed42_manifest.json) 和 [`experiment_records/base24_best36_require_connected_seed42_manifest.json`](experiment_records/base24_best36_require_connected_seed42_manifest.json)。

### epoch36 连通性约束 + 分子式引导修复（2026-11-21）

在上一轮 epoch36 + `--require-connected` 推理上增加现有的 `--formula-guided-edge-repair`，仍使用相同 checkpoint、seed 42、885 条测试谱图、100 候选/32 次末步尝试；未修改代码或模型权重。88500 个候选完整保存。MCES 指标未计算。

| 设置 | Accuracy@1/5/10 命中 | Tanimoto@10 | Morgan@10 | 输出 FGSim（top-10 最大） | Formula Consistency | Validity | Uniqueness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅连通性约束 | 14 / 51 / 64 | 0.4537 | 0.3147 | 0.6412 | 0.9261 | 0.6349 | 0.8912 |
| 连通性 + 分子式引导修复 | 14 / 51 / 64 | 0.4580 | 0.3182 | 0.6469 | 0.9618 | 0.6349 | 0.8738 |

分子式引导修复提高了结构相似度和 Formula Consistency，但准确率没有变化，uniqueness 下降约 0.0175；因此目前保留“仅连通性约束”作为首选推理设置。两种设置都只在 Top-5/10 超过 MIST+MSNovelist，Top-1 仍低 11 个命中，尚未全面超过 baseline。top-1 二值 FGSim 用同一临时脚本重算为 0.4461 → 0.4471（仅 +0.0011）；历史 manifest 中的 0.4446 使用较早的重算口径，不与此处小差值混用。MCES 搜索为跳过耗时计算而关闭，其 timeout 字段已清空，不代表 0 次超时或实际测得的超时数。NIST20 test 多次用于项目内比较，不能视为独立留出集。

完整配置、产物路径、哈希与指标说明见 [`experiment_records/base24_best36_connected_formula_repair_seed42_manifest.json`](experiment_records/base24_best36_connected_formula_repair_seed42_manifest.json)。

### Base24 门控逐峰注意力实验（2026-11-21）

从 Base24 epoch 24 `latest.pt` warm-start，冻结谱图编码器，增加逐层零初始化 `tanh` 门控的逐峰交叉注意力，续训至 epoch 33；使用三分之一 train 子集，8 张 GPU，目标全局 batch size 32，学习率 `2e-4`。测试使用 NIST20 third-subset 的全部 885 条谱图，每条 100 个候选、末步最多 32 次尝试。候选采样完整；MCES 汇总因一个分片在 MCES 耗时限制内未结束而不可用。

| 方法 | Accuracy@1 | Accuracy@5 | Accuracy@10 | Tanimoto@10 | Morgan@10 | FGSIM（共享 top-1 协议） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 原始模型 | 1.469% | 3.616% | 5.085% | 0.4073 | 0.2719 | 0.3016 |
| 门控逐峰注意力 | 1.808% | 4.294% | 5.537% | 0.4417 | 0.3044 | 0.3343 |
| MIST+Neuraldecipher | 3.277% | 4.746% | 5.537% | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.825% | 5.650% | 5.989% | 0.1127 | 0.1028 | 0.1356 |

该实验提升了原始 Base24 的 Accuracy@1/5/10 及列出的相似度指标；Accuracy@10 与 MIST+Neuraldecipher 持平，仍低于 MIST+MSNovelist，故尚未超过最强 baseline。验证损失较 warm-start 模型变差，说明训练 loss 选模与测试表现并不完全一致。详细结果、限制及产物路径记录于服务器 `checkpoints/runs/base24_gated_peak_attention_seed42/experiment_manifest.json`；测试候选保存在同目录下的 `test_latest_seed42/`。

### 已归档的失败实验：Base24 候选重排序（2026-11-21）

本次训练使用三分之一训练注释，10 epoch、AdamW、学习率 `3e-4`、每个正例 32 个同分子式负例，seed 42；测试只重排已保存的 Base24 100 候选池。对 885 条测试谱图的统一评测结果如下：

| 方法 | Accuracy@1 | Accuracy@5 | Accuracy@10 | MCES@10 | Tanimoto@10 | Morgan@10 | FGSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 原始排序 | 1.47% | 3.62% | 5.08% | 12.0458 | 0.4073 | 0.2719 | 0.3016 |
| Base24 候选重排序 | 1.02% | 3.39% | 4.41% | 12.1887 | 0.4013 | 0.2663 | 0.2851 |
| MIST+Neuraldecipher | 3.28% | 4.75% | 5.54% | 29.0169 | 0.2418 | 0.2043 | 0.2792 |
| MIST+MSNovelist | 2.82% | 5.65% | 5.99% | 38.5791 | 0.1127 | 0.1028 | 0.1356 |

重排序实现已从代码库移除。本次结果仅作为历史记录：重排序没有带来提升，且 Top-1/Top-5/Top-10 与相似度指标均低于 Base24 原始排序。服务器上的指标、权重和训练日志保留在 `checkpoints/runs/base24_candidate_ranker_seed42/`，不属于当前训练/推理代码。

`test/` 保留 9 个核心回归测试模块，分别覆盖数据准备与缓存、模型训练行为、采样、报告指标及基线评测协议；仅移除了已经删除的诊断功能专属测试。


## 1. 任务输入、输出与符号

**推理输入**：一张 MS/MS 谱图 $S=\{(m_k,I_k)\}_{k=1}^{K}$ 与已知目标分子式 $F$。$m_k$ 是第 $k$ 个峰的质荷比，$I_k$ 是归一化强度，$K\leq64$。分子式给出元素清单；输入不包含真实分子图、碎片注释或原子映射。

**推理输出**：模型内部生成母体分子图 $G_0=(X,E_0)$，推理文件输出其解码后的规范化 SMILES、校验结果、排序分数及评估指标；默认不逐候选保存完整键张量。$X\in\{0,1\}^{N\times22}$ 是由 $F$ 固定的显式原子类别矩阵；$E_0\in\{0,1\}^{N\times N\times5}$ 是要生成的对称键张量，最后一维依次表示无键、单键、双键、三键和芳香键。普通氢作为隐式氢，氘 `D` 是显式原子类别。生成后检查化学合法性和完整分子式（包括隐式氢）；连通性另作评估，不保证每张采样图都连通。

分子式还被编码为 $f_F=(\log(1+n_1(F)),\ldots,\log(1+n_{120}(F)))\in\mathbb R^{120}$，其中 $n_z(F)$ 是分子式在元素位置 $z$ 的计数。$f_F$ 是编码器条件，不直接指定母体原子间的连接。

**训练专用信息**：真实母体边图用于去噪目标；可用的碎片候选和原子映射用于碎片监督。验证或测试参考 SMILES 只在生成结束后计算指标，不进入推理条件。

训练和推理共用峰选择规则：过滤非有限、非正质荷比或非正强度峰；若超过 64 个，先取强度最高的 48 个，再从剩余峰的质荷比范围均匀选取 16 个；最后按质荷比排序，并以原谱最大强度归一化。峰掩码区分有效峰与填充位置。

完整批量形状保留批次轴 $B$；分析单个样本时才省略它。默认隐藏维度 $d=256$，每峰局部解释数 $J=4$，每个解释的局部原子槽位数 $L=32$，每个解释投影的局部边最多 64 条。$t\in\{1,\ldots,T\}$ 为整数扩散步，$\tau=t/T$ 为输入网络的归一化时间，默认 $T=500$。

### 1.1 张量维度与索引约定

下文先给出完整的批量形状，再在公式中省略批次索引。每个轴的含义固定如下。

| 索引 | 取值范围 | 含义 |
|---|---|---|
| $b$ | $1,\ldots,B$ | 批次中的第 $b$ 个样本。 |
| $k,l$ | $1,\ldots,K$ | 输入谱图中的两个峰；$K\leq64$。 |
| $s$ | $1,\ldots,J$ | 同一峰的第 $s$ 个局部碎片假设；默认 $J=4$。 |
| $u,v$ | $1,\ldots,L$ | 局部碎片假设中的两个原子槽位；默认 $L=32$。 |
| $i,j$ | $1,\ldots,N$ | 目标母体图中的两个显式原子槽位，$N$ 由分子式决定。 |
| $a$ | $1,\ldots,22$ | 模型支持的显式原子类别。 |
| $r$ | $0,\ldots,4$ | 键类别：无键、单键、双键、三键、芳香键。 |
| $r_R$ | $1,\ldots,5$ | 峰对关系通道；与键类别轴 $r$ 不同。 |
| $\mu$ | $1,\ldots,d$ | 隐藏向量的特征坐标；默认 $d=256$。 |

例如，$A[b,k,s,u,v,r]$ 是“样本 $b$、峰 $k$、解释 $s$、局部槽位对 $(u,v)$ 的第 $r$ 类键概率”。形状 $(B,K,J,L,L,5)$ 就按此顺序读。$X[b,i,a]$ 是母体原子 $i$ 属于元素类别 $a$ 的 one-hot 值；$E_t[b,i,j,r]$ 是扩散时间 $t$ 的母体边类别。隐藏特征坐标 $\mu$ 没有预先指定的化学语义，而元素和键类别的坐标具有明确含义。

## 2. 方法总览与模块输入输出

谱图编码器和碎片证据预测器在一条采样链中各运行一次。分子式同时决定固定原子类别 $X$。图去噪、局部原子映射、边修正与反向采样随当前边图 $E_t$ 在每个扩散步重复执行。

```mermaid
flowchart LR
    S["MS/MS 谱图 S"] --> ENC["谱图编码器：一次"]
    F["分子式 F"] --> ENC
    F --> X["固定原子类别 X"]
    ENC --> GS["全谱表征 g_S"]
    ENC --> HK["逐峰表征 h_k"]
    HK --> FRAG["预测峰关系与局部碎片：一次"]
    X --> ET["当前边图 E_t；初始 E_T 来自边先验"]
    ET --> DENOISE["母体图去噪：每步"]
    X --> DENOISE
    GS --> DENOISE
    DENOISE --> BASE["基础干净键分布与母体节点状态"]
    FRAG --> MAP["局部图到当前母体图的软映射：每步"]
    BASE --> MAP
    X --> MAP
    MAP --> CORR["碎片证据修正与软价态约束：每步"]
    BASE --> CORR
    CORR --> POST["离散反向后验"]
    ET --> POST
    POST --> NEXT["采样 E_(t-1)"]
    NEXT -->|t>1| ET
    NEXT -->|t=1| DECODE["解码、化学校验、去重与排序"]
```

| 模块 | 输入 | 输出 | 运行时机 |
| --- | --- | --- | --- |
| 谱图编码器 | $S,F$ 与峰掩码 | 全谱 $g_S$、逐峰 $H=\{h_k\}$ | 每条采样链一次 |
| 碎片证据预测器 | $H$、峰掩码及由 $F$ 得到的元素信息 | 峰对关系 $R$、局部图假设、解释权重和置信度 | 每条采样链一次 |
| 图去噪器 | $X,E_t,t,g_S$ | 母体节点状态与基础干净键分布 $P_{\rm base}^{(t)}$ | 每个反向步 |
| 证据映射与修正器 | 局部图、母体节点状态、$X$、$P_{\rm base}^{(t)}$ | 修正后的干净键分布 $q^{(t)}$ | 每个反向步 |
| 反向采样器 | $E_t,q^{(t)}$ 与已知转移矩阵 | 下一步边图 $E_{t-1}$ | 每个反向步 |
| 解码与评估 | $X,E_0$；参考结构仅供生成后评估 | 候选 SMILES、合法性、分子式与结构指标 | 采样结束后 |

“局部碎片”是模型从谱峰提出的结构假设，不是推理时已知的真实碎片图。模型先预测基础键分布，再利用这些假设在当前母体图上修正它；修正结果仍是对干净图 $E_0$ 的预测，须经反向后验才能采样 $E_{t-1}$。

## 3. 谱图编码器：全谱与逐峰表征

**输入**：谱峰矩阵 $S$、有效峰掩码和由 $F$ 得到的元素计数向量。

**输出**：全谱向量 $g_S$ 与逐峰向量 $H$；前者只送入母体图去噪器，后者送入碎片证据预测器。训练阶段还输出辅助预测以计算预训练损失，这些辅助头不增加推理输入。

每个训练组取同一分子的两张谱图作为正视图；其他连接结构作为批内负例。相同二维连接、只有立体信息不同的分子不会被当作拓扑负例。该阶段使用训练集训练、验证集选检查点，不使用母体边图、碎片注释或原子映射。

编码器把每个峰的连续质量 Fourier 特征与三个强度特征拼接：

$$
\phi(m)=[\sin(m\omega_1),\ldots,\sin(m\omega_{32}),\cos(m\omega_1),\ldots,\cos(m\omega_{32})],
\quad \omega_j=2\pi\,10^{-3+5(j-1)/31},\quad j=1,\ldots,32.
$$

$$
x_k=[\phi(m_k),I_k,\sqrt{I_k+10^{-8}},\log(1+10I_k)].
$$

峰特征与分子式向量 $f_F$ 分别经过多层感知机。序列前面加入可学习的全谱标记和分子式标记：$Z^{(0)}=[z_{\rm global},z_F,z_1,\ldots,z_K]\in\mathbb R^{(K+2)\times d}$。对注意力头 $a$，标记 $i$ 对标记 $j$ 的未归一化分数是

$$
u_{ij}^{(a)}=\frac{(W_Q^{(a)}z_i)^\top(W_K^{(a)}z_j)}{\sqrt{d/4}}
+\mathbf1[i,j\in\mathcal I_{\rm peak}]\,B_a(|m_i-m_j|),\qquad
\alpha_{ij}^{(a)}=\frac{\exp u_{ij}^{(a)}}{\sum_{j'\,\in\mathcal I_{\rm valid}}\exp u_{ij'}^{(a)}}.
$$

$\mathcal I_{\rm peak}$ 是峰标记位置集合，$\mathcal I_{\rm valid}$ 是全部有效标记位置集合；这两个集合均包含英文下标，以便公式与正文区分。$B_a$ 是质量差的连续嵌入所产生的关系偏置，仅用于峰与峰之间。这个质量差是观测特征，不直接等同于中性丢失。经过四层、四头自注意力后，全谱标记给出 $g_S\in\mathbb R^d$，峰标记给出 $H=[h_1;\ldots;h_K]\in\mathbb R^{K\times d}$。例如三峰输入产生三行逐峰表示，每行 256 个学习到的特征值；全谱表示是一行 256 个特征值。

第一阶段有五类训练目标。遮峰预测头对每个峰位置输出 $(B,K,2049)$ 的整数质荷比区间分数和 $(B,K)$ 的强度预测；实验字段辅助头从 $(B,d)$ 全谱向量分别输出仪器、离子模式、加合状态的分类分数，以及能量和前体信息的数值预测。这些辅助头仅在预训练中用于计算损失。

| 目标 | 从什么预测什么 |
|---|---|
| $L_{\rm mol}$ | 用全谱投影向量区分同分子的两张谱图与批内其他分子；温度 0.07。 |
| $L_{\rm aug}$ | 用逐峰投影向量匹配原谱与强度扰动谱中的对应峰；温度 0.1。 |
| $L_{\rm cross}$ | 在前体状态、离子模式和仪器可比时，匹配不同碰撞能谱图中互为质量近邻的峰。 |
| $L_{\rm mask}$ | 遮住部分峰后，从该位置预测整数质荷比区间与变换后的强度；区间分类 CE 加 $0.1$ 倍强度 Smooth L1。 |
| $L_{\rm meta}$ | 从全谱向量预测仪器、离子模式、加合状态、能量和前体辅助标签。 |

实际加权总式为

$$
L_1=L_{\rm mol}+a(u)\,[0.25L_{\rm aug}+0.25L_{\rm cross}+0.10L_{\rm mask}]+0.05L_{\rm meta},
\qquad a(u)=\min(1,u/0.1),
$$

其中 $u$ 是训练进度占总 epoch 的比例；前三项逐峰目标在前 10% 训练进度逐渐升权。实验字段只作训练标签，不进入编码器的推理输入。编码器在后续基础去噪训练和级联训练中整体冻结，使所有对照组共享完全相同的谱图表征。

## 4. 碎片证据预测器：峰关系与局部图

**输入**：逐峰向量 $H$、峰掩码和由分子式构造的元素信息。当前边图 $E_t$ 不进入本模块。

**输出**：五通道峰对关系 $R$、每峰多个局部图假设、解释权重 $\pi$、置信度 $c$ 与局部边证据。该预测每条采样链只计算一次。

### 4.1 峰对关系

 谱图编码器产生 $H=[h_1;\ldots;h_K]\in\mathbb R^{K\times d}$。对于任意两个有效峰 $(k,l)$，关系预测器输出

$$
R_{klr_R}=\sigma\!\left(f_{\mathrm{rel},r_R}(h_k,h_l)\right),
\qquad R\in[0,1]^{K\times K\times5}.
$$

$f_{\mathrm{rel},r_R}$ 表示第 $r_R$ 个关系通道的分数，$\sigma$ 是 sigmoid。实现先从有序峰对特征 $[h_k,h_l,h_k\odot h_l,|h_k-h_l|]$ 预测三个原始分数：共享、包含和中性丢失；共享分数与反向峰对取平均，另外两类的反向通道直接取反向峰对的对应分数，因此最终得到五个通道。它们依次表示共享子结构、$k$ 的结构包含 $l$、$l$ 的结构包含 $k$、$k\to l$ 中性丢失、$l\to k$ 中性丢失。共享子结构通道对称；包含与中性丢失保留方向。各通道分别经 sigmoid，故 $\sum_{r_R}R_{klr_R}$ 不要求为 1；反向通道共享同一个打分头的参数。稀疏消息图先按每个峰、每种关系取分数最高的至多 8 个邻峰，再对共享子结构通道做对称合并；随后用加权消息更新逐峰表示，记为 $\widehat h_k\in\mathbb R^d$。峰关系监督仅使用能够从候选注释确定的通道；中性丢失监督限定为 H2、H2O、CO、CO2、NH3、CH2O 等已知式，未知关系不视为负例。

### 4.2 多解释局部图

 单一谱峰可能对应多个结构解释。因此，对每个峰 $k$ 设置 $J=4$ 个解释槽位。第 $s$ 个解释由一个隐藏向量 $g_{ks}\in\mathbb R^d$ 表示，它由更新后的峰向量 $\widehat h_k$ 和可学习的解释标识共同生成。模型先预测该解释的相对权重与绝对置信度：

$$
\pi_{ks}=\frac{\exp \eta^{\rm mix}_{ks}}{\sum_{s'=1}^{J}\exp \eta^{\rm mix}_{ks'}},
\qquad
c_{ks}=\sigma\!\left(\frac{\eta^{\rm conf}_{ks}}{\tau_c}\right).
$$

$\eta^{\rm mix}_{ks}$ 与 $\eta^{\rm conf}_{ks}$ 是分别由 $g_{ks}$ 预测的两个标量，前者用于解释间归一化，后者用于单个解释的可信程度；$\tau_c>0$ 是置信度温度。$\pi_{ks}$ 衡量解释 $s$ 相对同峰其他解释的重要程度，满足 $\sum_s\pi_{ks}=1$；$c_{ks}$ 衡量该解释自身是否可靠，四个 $c_{ks}$ 可以同时很低。两者作用不同，不能合并成一个 softmax。

在完整批量中，解释向量的形状是 $(B,K,J,d)$，解释权重 $\pi$ 和置信度 $c$ 的形状都是 $(B,K,J)$。固定一个样本和一个峰后，$\pi_{k:}$ 与 $c_{k:}$ 各是长度为 4 的向量；前者和为 1，后者没有求和约束。

**局部原子。** 每个解释提供 $L=32$ 个潜在原子槽位。槽位编号 $u$ 只是局部图内部的位置，不是母体原子编号。将解释向量 $g_{ks}$ 与第 $u$ 个可学习位置向量结合，得到初始局部表示 $z_{ksu}^{(0)}\in\mathbb R^d$。三个预测头分别给出

$$
p^{\rm on}_{ksu}=\sigma\!\left(f_{\mathrm{exist}}(z_{ksu})\right),\qquad
T_{ksua}=\operatorname{softmax}_{a}\!\left(f_{\mathrm{atom}}(z_{ksu})\right)_a,\qquad
b_{ksu}=\sigma\!\left(f_{\mathrm{boundary}}(z_{ksu})\right).
$$

$p^{\rm on}_{ksu}$ 是槽位是否包含局部原子的概率；$T_{ksu:}$ 是该原子在 22 类显式元素上的概率分布，满足 $\sum_aT_{ksua}=1$；$b_{ksu}$ 是该原子在局部碎片边界的概率，即它在完整母体图中可能连接到片段外原子。三个量分别回答“是否存在”“是什么元素”“是否位于边界”，相互不能替代。局部表示 $z_{ksu}$ 本身是用于后续消息传递与母体映射的隐藏向量，不是额外的原子标签。

$f_{\mathrm{exist}}$ 和 $f_{\mathrm{boundary}}$ 各输出一个标量，$f_{\mathrm{atom}}$ 输出 22 个元素分数；它们都是共享于所有峰与解释的可学习预测头。完整批量形状分别为 $p^{\rm on},b:(B,K,J,L)$，$T:(B,K,J,L,22)$，$z:(B,K,J,L,d)$。固定一个解释后，$p^{\rm on}_{ks:}$ 是长度为 32 的存在概率向量，而 $T_{ks::}$ 是 32 行、22 列的元素概率矩阵。

**局部键。** 对同一解释中的槽位对 $(u,v)$，键预测器将两端的局部表示 $z_{ksu},z_{ksv}$、逐维乘积 $z_{ksu}\odot z_{ksv}$ 以及解释向量 $g_{ks}$ 拼接，再由共享的多层感知机产生五类未归一化分数 $\ell^{\rm loc}_{ksuvr}$。先对 $(u,v)$ 和 $(v,u)$ 的分数取平均，再沿键类别轴归一化：

$$
\widetilde\ell^{\rm loc}_{ksuvr}=\tfrac12(\ell^{\rm loc}_{ksuvr}+\ell^{\rm loc}_{ksvur}),\qquad
A_{ksuvr}=\operatorname{softmax}_{r}(\widetilde\ell^{\rm loc}_{ksuv:})_r.
$$

$A_{ksuvr}$ 是槽位 $u,v$ 之间属于键类别 $r$ 的概率，$r=0,1,2,3,4$ 分别代表无键、单键、双键、三键和芳香键。对固定 $(k,s,u,v)$，五个概率和为 1；对角线强制为无键。完整张量 $A$ 的批量形状是 $(B,K,J,L,L,5)$，各轴顺序与第 1.1 节一致。

**一次拓扑反馈。** 初始键分布用于让可能相连的局部槽位交换信息。令

$$
\widetilde A_{ksuv}=p^{\rm on}_{ksu}p^{\rm on}_{ksv}\sum_{r=1}^{4}A_{ksuvr}\,\mathbf1[u\ne v],
\qquad
z'_{ksu}=\operatorname{LN}\!\left(z_{ksu}+\frac{\sum_v\widetilde A_{ksuv}W_mz_{ksv}}{\max(1,\sum_v\widetilde A_{ksuv})}\right).
$$

$\widetilde A_{ksuv}$ 是局部槽位间的软邻接权重：两端存在概率越高、有键概率越高，消息越强。$W_m$ 是可学习的消息变换，$\operatorname{LN}$ 是层归一化。模型使用更新后的 $z'_{ksu}$ **重新预测** $p^{\rm on},T,b,A$，下文均指这轮更新后的结果。最终，按 $p^{\rm on}_{ksu}p^{\rm on}_{ksv}(1-A_{ksuv0})$ 选择每个解释中最多 64 条局部边，供**推理时的母体投影**使用；训练时的局部键监督覆盖候选中匹配到的全部原子对，不依赖此预测排序。

### 4.3 片段组成与逐峰证据

 局部图还给出期望元素计数。对 22 种显式元素，计数为 $f_{ksa}=\sum_up^{\rm on}_{ksu}T_{ksua}$；普通氢计数由解释向量上的单独非负预测头产生。因此片段式预测张量形状为 $(B,K,J,23)$，最后一维是 22 种显式元素加普通氢。局部节点表示按存在概率汇总，再用解释权重和置信度得到逐峰证据：

$$
\bar z_{ks}=\frac{\sum_up^{\rm on}_{ksu}z'_{ksu}}{\sum_up^{\rm on}_{ksu}+\epsilon},
\qquad e_k=\sum_{s=1}^{J}\pi_{ks}c_{ks}\bar z_{ks}.
$$

$e_k\in\mathbb R^d$ 概括峰 $k$ 的局部结构证据；低置信度解释对它的贡献更小。推理时，这些局部图和关系只预测一次。下一节才将局部槽位与随扩散图变化的母体原子槽位关联起来。

## 5. 母体图扩散与逐步碎片修正

**输入**：固定原子类别 $X$、当前边图 $E_t$、时间 $t$、全谱向量 $g_S$，以及第 4 节一次性预测的局部碎片证据。

**输出**：基础干净键分布 $P_{\rm base}^{(t)}$、母体节点状态，以及证据修正后的干净键分布 $q^{(t)}$。映射和修正依赖当前图状态，故每个反向步都重算；碎片证据本身保持不变。

### 5.1 离散前向噪声与基础去噪

训练集有效原子对的五类键频率组成边缘分布 $m$。令 $I$ 为 $5\times5$ 单位矩阵，$\mathbf1m^\top$ 的每行都等于 $m$。对每个有效无序原子对，前向转移为

$$
Q^t=(1-\beta_t)I+\beta_t\mathbf1m^\top,\qquad
\bar Q^t=\bar\alpha_t I+(1-\bar\alpha_t)\mathbf1m^\top,\qquad
\bar\alpha_t=\prod_{s=1}^{t}(1-\beta_s),
$$

$$
E_t^{ij}\sim\operatorname{Cat}(E_0^{ij}\bar Q^t).
$$

$Q^t$ 的上标表示时间步，并非矩阵乘方。每个无向原子对只采样一次，再镜像到 $(j,i)$。

若 $m=(m_0,m_1,m_2,m_3,m_4)$，则单步转移矩阵从键类别 $r$ 到键类别 $r'$ 的元素为 $Q^t_{rr'}=(1-\beta_t)\mathbf1[r=r']+\beta_tm_{r'}$。把五行展开，即

$$
Q^t=\begin{bmatrix}
1-\beta_t+\beta_tm_0&\beta_tm_1&\beta_tm_2&\beta_tm_3&\beta_tm_4\\
\beta_tm_0&1-\beta_t+\beta_tm_1&\beta_tm_2&\beta_tm_3&\beta_tm_4\\
\beta_tm_0&\beta_tm_1&1-\beta_t+\beta_tm_2&\beta_tm_3&\beta_tm_4\\
\beta_tm_0&\beta_tm_1&\beta_tm_2&1-\beta_t+\beta_tm_3&\beta_tm_4\\
\beta_tm_0&\beta_tm_1&\beta_tm_2&\beta_tm_3&1-\beta_t+\beta_tm_4
\end{bmatrix}.
$$

行是加噪前的键类别，列是加噪后的键类别。每行和为 1。累积矩阵 $\bar Q^t$ 具有相同结构，只需将 $\beta_t$ 换成 $1-\bar\alpha_t$。对训练示例中的单键标签 $E_0^{12}=(0,1,0,0,0)$，乘积 $E_0^{12}\bar Q^t$ 正好取出 $\bar Q^t$ 的第 1 类那一行，然后据此采样 $E_t^{12}$。

图去噪网络输出

$$
(p^{(t)},\ell^{(t)})=f_{\rm denoise}(X,E_t,\tau,g_S),\qquad
P^{(t)}_{\rm base,ij:}=\operatorname{softmax}_r(\ell^{(t)}_{ij:}).
$$

$p_i^{(t)}$ 是用于当前映射的母体节点隐藏状态；$\ell_{ij:}^{(t)}$ 是每个原子对五类键的未归一化分数；$P_{\rm base}$ 是“干净边属于哪类键”的基础预测，并非下一步 $E_{t-1}$ 的分布。网络内部还产生边隐藏状态，但训练目标直接监督的是最终键类别。原子类别由分子式给定，没有另设原子类别预测损失。

### 5.2 局部证据映射与逐步键修正

**局部原子映射。** 图去噪器在时间 $t$ 输出母体节点状态 $p_i^{(t)}\in\mathbb R^d$。局部图中的 $z'_{ksu}\in\mathbb R^d$ 是峰 $k$、解释 $s$、局部槽位 $u$ 的最终表示。两者通过可学习矩阵 $W_q,W_p\in\mathbb R^{d\times d}$ 投影到共同空间；元素分布 $T_{ksu:}$ 与母体 one-hot 元素向量 $X_i$ 的内积表示类别相容度。匹配分数为

$$
s_{ksui}^{(t)}=\frac{(W_qz'_{ksu})^\top(W_pp_i^{(t)})}{\sqrt d}
+\log(\langle T_{ksu},X_i\rangle+\epsilon),\qquad
P_{ksui}^{(t)}=\operatorname{softmax}_{i\in\operatorname{top4}(s_{ksu:}^{(t)})}s_{ksui}^{(t)}.
$$

第一项比较局部与母体节点的隐藏结构特征，第二项惩罚元素类别不相容。$\epsilon>0$ 防止取零的对数。对固定 $(k,s,u)$，只保留至多 4 个得分最高且有效的母体原子位置，再在这些位置上对 $i$ 做 softmax；未入选位置的 $P_{ksui}^{(t)}=0$。完整概率张量的概念形状为 $(B,K,J,L,N)$，五个轴依次是样本、峰、解释、局部原子、母体原子。由于当前母体节点状态随 $E_t$ 改变，这个映射每个反向扩散步都重新计算。

固定峰 $k$ 和解释 $s$ 后，$P_{ks}^{(t)}$ 是“局部槽位 $\times$ 母体原子”的矩阵。只展示三个局部槽位与三个母体原子的示意时，一步的映射可能为

$$
P_{ks}^{(t)}=\begin{array}{c|ccc}
 &i=1\ (\mathrm C)&i=2\ (\mathrm C)&i=3\ (\mathrm O)\\\hline
u=1&0.75&0.20&0.05\\
u=2&0.15&0.80&0.05\\
u=3&0.02&0.08&0.90
\end{array}.
$$

每一行对母体位置求和为 1。例如局部槽位 3 最可能对应母体氧原子，但映射仍保留不确定性。实际矩阵有 32 行、$N$ 列；每行至多保留 4 个非零位置，示例中由于 $N=3$，三列均可保留。多个局部原子可以映射到同一母体槽位，因此这不是一对一的图同构。随着 $E_t$ 改变，$p_i^{(t)}$ 发生变化，$P_{ks}^{(t)}$ 也可能在下一个扩散步改变。

模型还把局部槽位的存在概率与边界概率投影成母体节点成员、边界和隐藏证据。对局部边 $(u,v)$ 投向母体边 $(i,j)$ 的权重为

$$
w_{ksuvij}^{(t)}=m_k\pi_{ks}c_{ks}p^{\rm on}_{ksu}p^{\rm on}_{ksv}P_{ksui}^{(t)}P_{ksvj}^{(t)}\mathbf1[i\ne j].
$$

这里 $m_k\in\{0,1\}$ 是有效峰掩码；填充峰的 $m_k=0$，对边支持、节点证据、成员关系与边界投影均无贡献。$\pi_{ks}c_{ks}$ 控制整个解释的贡献，$p^{\rm on}_{ksu}p^{\rm on}_{ksv}$ 要求局部边两端确实存在，$P_{ksui}^{(t)}P_{ksvj}^{(t)}$ 衡量两端同时落在母体位置 $(i,j)$ 的程度，指示函数排除母体自环。这个权重不是键类别概率；具体键类别仍由 $A_{ksuvr}$ 决定。

令 $\mathcal E_{ks}$ 为选中的局部边集合。投影器只累计正键类别 $r=1,\ldots,4$，并向反向边同时投票：

$$
C_{ij}^{(t)}=\sum_{k,s,(u,v)\in\mathcal E_{ks}}w_{ksuvij}^{(t)}\sum_{r=1}^{4}A_{ksuvr},\qquad
D_{ijr}^{(t)}=\frac{\sum_{k,s,(u,v)\in\mathcal E_{ks}}w_{ksuvij}^{(t)}A_{ksuvr}}{\max(C_{ij}^{(t)},10^{-6})}\quad(r>0),
$$

且 $D_{ij0}^{(t)}=0$。$C$ 是可大于 1 的支持量；$D$ 是正键支持内部的类别比例，不能单独解释为“这条母体边一定存在”的概率。分母的 $10^{-6}$ 是当前实现的数值下界：若支持度低于该值，$D$ 的幅度也会随之降低，因此新实验必须同时报告支持度的数值尺度。实际实现对正反方向累加并对称化。注意 $e_k$ 经局部节点证据进入边修正器，并非单独的键标签。

令 $M_i^{(t)}$ 为原子 $i$ 属于预测局部碎片的聚合概率，$B_i^{(t)}$ 为它处于局部碎片边界的聚合概率。连接局部边界与外部原子的特征为

$$
U_{ij}^{(t)}=\operatorname{clip}\bigl(B_i^{(t)}(1-M_j^{(t)})+B_j^{(t)}(1-M_i^{(t)}),0,1\bigr).
$$

边修正器的输入向量逐项展开为

$$
z_{ij}^{(t)}=\bigl[
\underbrace{\log P_{\rm base,ij:}^{(t)}}_{5},
\underbrace{D_{ij:}^{(t)}}_{5},
\underbrace{p_i^{(t)},p_j^{(t)}}_{2d},
\underbrace{e_i^{(t)},e_j^{(t)}}_{2d},
\underbrace{\log(1+C_{ij}^{(t)}),U_{ij}^{(t)},\tau}_{3}
\bigr]\in\mathbb R^{4d+13}.
$$

$e_i^{(t)}$ 是投影到母体原子 $i$ 的碎片节点证据；它与逐峰证据 $e_k$ 的索引和含义不同。五类键的基础对数概率与五类投影证据各占 5 个位置，四个端点向量各占 $d$ 个位置，最后三个标量分别是支持强度、边界特征与时间。修正网络输出五类分数改变量，再对两个方向取平均，保证无向边的修正对称：

$$
\widetilde\Delta_{ij:}^{(t)}=f_{\rm corr}(z_{ij}^{(t)}),\qquad
\Delta_{ij:}^{(t)}=\tfrac12(\widetilde\Delta_{ij:}^{(t)}+\widetilde\Delta_{ji:}^{(t)}).
$$

修正强度为

$$
\lambda(\tau)=\lambda_0(1-\tau)^\gamma,\qquad \lambda_0=1,\ \gamma=2.
$$

$\lambda_0$ 控制碎片修正的最大幅度，$\gamma$ 控制幅度随反向时间变化的曲线。因此靠近纯噪声的早期反向步修正较弱，靠近生成末端时更强。当前主实验将修正后的原始键分布作为训练目标和反向采样输入：

$$
q_{ij:}^{(t)}=\operatorname{softmax}_r[\log P_{\rm base,ij:}^{(t)}+\lambda(\tau)\Delta_{ij:}^{(t)}].
$$

有效边仍强制对称，无效位置和自环仍设为无键。价态软投影是独立的推理选项，不参与当前配对实验的训练或默认采样；最终生成图始终接受 RDKit 化学合法性与分子式检查。此处 $q^{(t)}$ 是修正后的**干净图预测分布**；$Q^t$ 是前向噪声转移矩阵，两者不要混淆。

## 6. 分阶段训练目标

**输入**：训练谱图与分子式、真实母体边图，以及存在时的碎片候选和原子映射注释。

**输出**：一份可复用的谱图编码器、一份基础图去噪器，以及从同一基础检查点初始化的三个级联对照模型。

谱图编码器只在完整 train split 上预训练，以完整 validation split 选择检查点。图生成阶段只使用固定的三分之一 train 子集。一个训练样本提供谱图、分子式和**真实母体连接图**；若有碎片候选与原子映射，还提供局部结构监督。真实图仅作训练目标，不作推理条件。

基础图去噪器和级联修正器都采用相同的前向加噪方式：

1. 随机置换母体原子槽位，并同步置换真实键图与碎片映射标签。
2. 从 $\{1,\ldots,T\}$ 为每张图均匀抽一个时间步 $t$；固定原子类型 $X$，只给真实边图 $E_0$ 加噪，得到 $E_t$。
3. 使用冻结的谱图编码器算 $h_k,g_S$。
4. 基础阶段仅从 $(X,E_t,\tau,g_S)$ 预测 $P_{\rm base}$ 并更新去噪器；保存同一基础检查点。
5. 级联阶段冻结编码器及基础去噪器，用当前母体节点状态重新映射碎片证据，训练修正器得到 $q^{(t)}$。碎片预测器与映射器保留到修正损失的梯度路径；有监督组额外计算碎片损失。

对每张图的有效无序原子对集合 $\mathcal P=\{(i,j):i<j\}$，基础阶段与级联阶段分别使用

$$
L_{\rm base}=-\frac{1}{|\mathcal P|}\sum_{(i,j)\in\mathcal P}\sum_{r=0}^{4}E_{0,ijr}\log(P_{\rm base,ijr}^{(t)}+\epsilon),\qquad
L_{\rm corr}=-\frac{1}{|\mathcal P|}\sum_{(i,j)\in\mathcal P}\sum_{r=0}^{4}E_{0,ijr}\log(q_{ijr}^{(t)}+\epsilon).
$$

$E_{0,ijr}$ 是真实干净键类别的 one-hot 标签；$P_{\rm base,ijr}^{(t)}$ 与 $q_{ijr}^{(t)}$ 分别是基础头和级联头对类别 $r$ 的概率。基础阶段只优化 $L_{\rm base}$；级联阶段只对可训练的碎片分支与修正器反传 $L_{\rm corr}$，但同时记录冻结基础头的 $L_{\rm base}$ 以便配对检查。

碎片监督仅作用于带有可用候选注释的峰。设 $\xi$ 表示该峰的第 $\xi$ 个候选碎片，$\zeta$ 表示候选 $\xi$ 的一种母体原子映射，$s$ 表示模型提出的局部图解释。三者都是**训练时的备选解释索引**；推理时不会输入候选或真实映射。对一个组合 $(\xi,\zeta,s)$，局部图误差为

$$
\ell_k(\xi,\zeta,s)=
L_{\rm member}+L_{\rm descriptor}
+0.5L_{\rm bond}+0.25L_{\rm formula}+0.5L_{\rm boundary}.
$$

$L_{\rm member}$ 比较映射后母体原子是否属于候选碎片，使用二元交叉熵；$L_{\rm descriptor}$ 比较原子与键类别比例、度分布、环秩和片段大小，使用 Smooth L1；$L_{\rm formula}$ 比较预测与注释片段式的元素计数，使用 Smooth L1，片段式不可解析时为零；$L_{\rm boundary}$ 比较映射后原子的片段边界，使用正例加权二元交叉熵。各项前的数值是默认损失权重。$L_{\rm bond}$ 的匹配及分类目标具体如下。

对候选映射 $(\xi,\zeta)$，设 $C_{k\xi\zeta}$ 是其母体原子集合，$|C_{k\xi\zeta}|\leq L$。固定解释 $s$，根据**不含预测键类别**的局部到母体匹配分数和局部原子存在概率，求一个将 $C_{k\xi\zeta}$ 中每个原子分配到不同局部槽位的最大权匹配 $\phi_{ks}^{\xi\zeta}$。匹配仅用于训练标签对齐，对离散匹配本身不反向传播；模型推理仍使用第 5.2 节的 top-4 软映射。令 $U_{ks}^{\xi\zeta}$ 是匹配到的局部槽位集合，$y_{uv}=\operatorname{class}(E_{0,\phi(u),\phi(v)})\in\{0,1,2,3,4\}$ 是真实母体子图给出的键类别，$\mathcal P_+=\{(u,v):u<v,\ y_{uv}>0\}$，$\mathcal P_0=\{(u,v):u<v,\ y_{uv}=0\}$。定义

$$
L_{\rm bond}^{\xi\zeta s}=\begin{cases}
\alpha\,|\mathcal P_+|^{-1}\!\sum_{(u,v)\in\mathcal P_+}-\log A_{ksuv,y_{uv}}
+(1-\alpha)\,|\mathcal P_0|^{-1}\!\sum_{(u,v)\in\mathcal P_0}-\log A_{ksuv,0},&|\mathcal P_+|,|\mathcal P_0|>0,\\
|\mathcal P_+\cup\mathcal P_0|^{-1}\!\sum_{(u,v)\in\mathcal P_+\cup\mathcal P_0}-\log A_{ksuv,y_{uv}},&\text{仅一种类别存在},\\
0,&|C_{k\xi\zeta}|<2,
\end{cases}\qquad\alpha=0.5.
$$

$A_{ksuv,r}$ 是局部槽位对的五类预测概率。实现对未归一化分数直接计算数值稳定的交叉熵。分类损失覆盖所有匹配槽位对，正键和无键在两类都存在时分别取平均；权重 $\alpha$ 是固定超参数，**不由预测的成键概率决定**。旧实现用 $p^{\rm on}_{ksu}p^{\rm on}_{ksv}(1-A_{ksuv0})$ 给局部键损失自身加权，当成键概率趋零时监督也会消失；这正是重新训练碎片分支的原因。候选质量先验及下文的候选边缘化保持不变。

训练日志另记录有效峰的平均解释置信度、被选中局部边的平均成键概率，以及有效母体原子对的平均投影支持度。这些诊断量不进入损失；尤其要检查局部成键概率是否再次趋零。新旧实验的 $L_{\rm frag}$ 定义不同，不能用两次训练的损失数值直接比较模型优劣。

候选质量先验首先给候选 $\xi$ 一个未归一化权重

$$
\kappa_\xi=\exp\!\left[-\tfrac12\left(\frac{|\Delta_{\rm ppm,\xi}|}{\sigma_{\rm ppm}}\right)^2\right]
\frac{\rho_{\rm complete,\xi}\rho_{\rm topology,\xi}}{\sqrt{\max(M_\xi,1)}},
\qquad \sigma_{\rm ppm}=10.
$$

$\Delta_{\rm ppm,\xi}$ 是候选质量相对观测峰的 ppm 误差，$M_\xi$ 是该候选在输入注释中的原子映射总数。不完整候选的 $\rho_{\rm complete}=0.7$，拓扑不相容候选的 $\rho_{\rm topology}=0.25$，其余情况取 1。误差缺失或过大时使用有限的低权重，最终权重有数值下界。训练损失对每个候选最多均匀抽取 4 个源映射；记实际选中数为 $\widehat M_\xi$。每个有效选中映射分得 $\kappa_\xi/\widehat M_\xi$，再在同峰全部有效候选映射上归一化，得到 $p_k(\xi,\zeta)$。因此 $1/\sqrt{M_\xi}$ 是候选质量权重的一部分，而 $1/\widehat M_\xi$ 在该候选的选中映射间分配权重；若部分映射无效，其份额也随全局归一化处理。

由于候选、原子映射与模型解释都可能不唯一，不指定其中任何一个为唯一正确标签，而对它们边缘化：

$$
L_{\rm graph,k}=-\log\sum_{\xi,\zeta,s}
p_k(\xi,\zeta)\,\pi_{ks}\exp[-\ell_k(\xi,\zeta,s)].
$$

这里 $p_k(\xi,\zeta)$ 是上述训练候选先验，$\pi_{ks}$ 是模型自身对解释 $s$ 的相对权重，$\ell_k$ 衡量该组合的结构误差。损失对可行组合的加权似然求和，再取负对数；实现中以 log-sum-exp 计算以保持数值稳定。

置信度目标由候选组合的后验权重构造。令 $\Gamma_{k\xi\zeta s}$ 为 $p_k(\xi,\zeta)\pi_{ks}\exp[-\ell_k(\xi,\zeta,s)]$ 在全部组合上归一化后的值；则解释 $s$ 的目标质量是

$$
\widehat c_{ks}=
\frac{\sum_{\xi,\zeta}\Gamma_{k\xi\zeta s}\kappa_\xi}
{\sum_{\xi,\zeta}\Gamma_{k\xi\zeta s}+\epsilon},
\qquad
L_{\rm conf,k}=\operatorname{BCE}(c_{k:},\widehat c_{k:}).
$$

$\Gamma$ 是训练目标中对“哪个候选、映射和解释更可信”的软分配；$\kappa_\xi$ 是候选质量先验。置信度损失使模型预测的 $c_{ks}$ 与软分配所支持的候选质量一致。峰关系损失 $L_{\rm rel,kl}$ 则只对注释可确定的关系通道计算二元交叉熵；未知通道不进入该损失。令 $\langle\cdot\rangle$ 表示对有监督的峰或峰对取平均，则总目标为

$$
L_{\rm frag}=\langle L_{\rm graph,k}\rangle+0.2\langle L_{\rm conf,k}\rangle+0.2\langle L_{\rm rel,kl}\rangle,
\qquad L_{\rm cascade}^{\rm supervised}=L_{\rm corr}+0.1L_{\rm frag}.
$$

`cascade_masked` 将碎片证据全部置零，只训练修正器；`cascade_unsupervised` 输入模型预测的碎片证据，但仅优化 $L_{\rm corr}$；`cascade_supervised` 同时优化上式。局部原子/键、映射和置信度通过 $L_{\rm frag}$ 学习，也会通过影响 $q^{(t)}$ 接收 $L_{\rm corr}$ 的梯度。三组使用同一冻结基础模型，修正器输出层初始化为零，因此初始 $q=P_{\rm base}$。验证集用于比较与选择设置；测试集仅在方案冻结后评测。

可选的投影辅助监督在级联训练时直接以真实母体图监督 `edge_support` 导出的边存在概率和 `edge_evidence` 中的条件键类型：存在损失按分子平衡正负边，键类型损失只用于有预测 support 的真实键。`projected_edge_presence_loss_scope=all_pairs` 将无投影支持的母体边也作为负例；`projected_pairs` 则只监督 `edge_support > 1e-6` 覆盖到的原子对，将其他原子对视作未标注。两项损失权重默认均为0；开启后只改变训练目标，推理仍由逐扩散步的模型 logits 产生候选，不做生成后修图。训练日志的 precision/recall 和 Brier 仍按完整母体图统计，同时记录被投影证据覆盖的原子对比例；键类型准确率只统计有 support 的真实键。

令 $M_{uv}=1$ 表示母体原子对有效，且在 `projected_pairs` 模式下还有 $\mathrm{edge\_support}_{uv}>10^{-6}$；`all_pairs` 模式只要求原子对有效。$p^{\rm proj}_{uv}=1-\exp(-\mathrm{edge\_support}_{uv})$，$y_{uv}=1$ 表示真实母体边存在。令 $L_{\rm proj-pres}^{M}$ 为仅在 $M_{uv}=1$ 的原子对上计算、按正负边平衡的 BCE，$L_{\rm proj-type}^{M}$ 为有投影支持的真实母体边上的条件键类型交叉熵，则级联训练的总目标是

$$
L_{\rm total}=L_{\rm corr}+\eta\left(L_{\rm frag}+\lambda_{\rm pres}L_{\rm proj-pres}^{M}+\lambda_{\rm type}L_{\rm proj-type}^{M}\right),
\qquad \eta=\texttt{cascade\_fragment\_weight}.
$$

本轮 `projected_pairs` 实验使用 $\eta=0.1$、$\lambda_{\rm pres}=0.5$、$\lambda_{\rm type}=0.5$；因此两项投影损失在总目标中的系数分别为0.05。权重均为0时，目标退化为上面的基础级联公式。

## 7. 推理、解码与候选排序

**输入**：谱峰 $S$、分子式 $F$ 和训练后的检查点。

**输出**：经化学与分子式校验的候选 SMILES、原始候选诊断、排序分数和评估指标。候选图在采样与 RDKit 解码过程中使用，默认结果文件不保存完整图张量。

输入只有峰列表 $S$ 与分子式 $F$，以及训练后的检查点。先生成 $X$ 并从边缘分布 $m$ 初始化对称噪声边图 $E_T$。固定的 $(h_k,g_S)$ 与局部图只算一次。对 $t=T,T-1,\ldots,1$，重新去噪、映射、修正，再用离散后验采样：

$$
H_t(r_{\rm prev}\mid r_t,r_0)
=\frac{Q^t_{r_{\rm prev},r_t}\bar Q^{t-1}_{r_0,r_{\rm prev}}}{\bar Q^t_{r_0,r_t}},\qquad
p_\theta(E_{t-1}^{ij}=r_{\rm prev}\mid E_t,S,F)
=\sum_{r_0=0}^{4}H_t(r_{\rm prev}\mid r_t,r_0)q_{ijr_0}^{(t)},
$$

其中 $r_t=E_t^{ij}$ 是当前键类别，$r_0$ 是假设的干净键类别，$r_{\rm prev}$ 是待采样的前一步类别。$H_t$ 是已知干净类别与当前类别时的解析后验；对所有可能的 $r_0$ 按模型输出 $q_{ijr_0}^{(t)}$ 加权，才得到下一步采样分布。采样器不直接把 $q^{(t)}$ 当作 $E_{t-1}$。

最终的分子解码器接收原子类别矩阵 $X$ 和采样所得的 one-hot 键张量 $E_0$：第 $i$ 行 $X_i$ 指定第 $i$ 个原子的元素，$E_{0,ij,:}$ 指定第 $i,j$ 个原子的键类型。解码器按这些离散标签构造化学图，检查化学有效性，并转换成规范化 SMILES。由于当前原子类别不区分芳香 `[nH]` 与 `n`，解码器对两邻接芳香氮枚举可行的氢赋值，并用输入分子式选择；此操作不修改原子或键的预测类别，但不能解决形式电荷等未编码属性。每个生成候选先解码原始扩散图；若其分子式不匹配，再从同一最终边分布最多补抽 31 张图，优先选分子式正确的合法图，否则保留第一个合法图。默认每谱图生成 100 个候选，每个候选末步最多尝试 32 次（至多补抽 31 次）；可分别用 `--samples-per-input` 与 `--final-step-attempts` 覆盖。对比实验必须使用相同预算。结果同时记录补抽前的 `initial_validity`、`initial_formula_match` 和补抽后的 `validity`、`formula_match`；后者属于固定额外采样预算的指标，不能与旧 pilot 的单次结果直接比较。无效分子或分子式不匹配者不进入候选列表；其余候选按规范化 SMILES 去重。

排序分数来自对**补抽前**的最终采样图 $E_0^{\rm init}$ 再运行一次 $\tau=0$ 去噪所得到的分布 $q^{(0)}(E_0^{\rm init})$。同一输入的补抽候选也在这一次分布下打分；实现不会对每个补抽图重新去噪。对最终选中的图 $E_0^{\rm chosen}$，平均对数概率为：

$$
\operatorname{fit}(E_0^{\rm chosen}\mid E_0^{\rm init})=\frac{1}{|\mathcal P|}\sum_{(i,j)\in\mathcal P}\log q_{ij,E_{0,\rm chosen}^{ij}}^{(0)}(E_0^{\rm init}).
$$

在同一输入的采样结果内对该分数做标准化后排序。它是**模型对生成图的自拟合分数**，不是观测谱图与理论碎裂谱的独立相似度，也不是校准过的分子概率。当前实现没有生成后前向碎裂一致性重排。测试参考结构只用于生成完成后的指标计算，不参与输入、去噪或排序。

## 8. 方法适用范围

此框架将分子式视为已知条件，因此只解决固定元素组成下的分子连接预测；普通氢由化学价态和分子解码过程隐式处理。局部碎片图、峰关系与局部原子映射都是从谱图推断的潜变量，其概率不等于实验确认的唯一碎裂路径。峰间质量差用于表示观测关联；只有注释条件充分时，特定中性丢失关系才作为监督标签。

生成候选的有效性检查包括分子图能否化学解码，以及生成分子式是否与目标分子式一致。候选排序采用最终图在模型下的自拟合分数；框架当前没有独立的生成后理论碎裂谱匹配模型。因此，局部碎片证据的作用发生在反向扩散过程中，而非候选生成完毕后的二次碎裂一致性重排。

方法是否改善结构恢复率、相似度或分子式一致率，仍需在固定分子级训练、验证和测试划分上报告实测结果。验证集用于模型选择；测试参考结构只用于最终评估，不参与谱图编码、图去噪或候选排序。

## 9. 仓库结构与运行入口

| 路径 | 用途 |
| --- | --- |
| `configs/` | 数据、模型和训练参数。 |
| `data_processing/` | NIST20 划分、参考结构整理和碎片注释生成。 |
| `src/datasets/` | 谱图与注释数据读取。 |
| `src/models/` | 谱图编码器、图去噪器和碎片证据模块。 |
| `src/diffusion/` | 扩散噪声调度与转移计算。 |
| `src/analysis/`、`src/metrics/` | 化学结构处理与评估指标。 |
| `src/pretrain_nist20_encoder.py`、`src/experiment_nist20.py` | 可复用全量谱图编码器训练与固定三分之一生成实验入口。 |
| `src/train_global_spectrum_encoder.py`、`src/train.py`、`src/sample.py` | 底层训练与推理入口。 |
| `test/` | 核心行为测试。 |
| `data/`、`checkpoints/`、`outputs/` | 本地数据、权重和实验结果，不纳入 Git；清理源码时保留。 |

请从仓库根目录运行 `python -m src.<入口名>`。历史权重与结果保存在服务器原有目录；旧训练代码可通过 Git 历史恢复。

## 附录 A：三峰、三原子示例

### A.1 一个三峰、三原子样本的张量展开

以下数值仅用于解释索引，不代表实际测量。设目标分子式为 $\mathrm{C_2H_4O}$，其显式母体原子依次为 C、C、O；设谱图中有三个有效峰，则峰矩阵为

$$
S=\begin{bmatrix}
29.0&0.40\\
43.0&1.00\\
44.0&0.25
\end{bmatrix}_{3\times2}.
$$

**行是峰，列依次为质荷比和归一化强度。** 实际输入补齐至 64 行，峰掩码为 $(1,1,1,0,\ldots,0)$。一批 $B$ 张谱图的输入形状是 $(B,64,2)$，峰掩码是 $(B,64)$。分子式另表示为 120 维、按元素位置排列的 $\log(1+\mathrm{count})$ 向量；该向量携带隐式氢数，但不指定原子之间的键。

母体原子矩阵的行对应显式原子槽位，列对应 22 种原子类别。只画出其中三个元素列时，它是

$$
X=\begin{array}{c|ccc|c}
 &\mathrm C&\mathrm N&\mathrm O&\cdots\\\hline
\mathrm{atom}_1&1&0&0&\cdots\\
\mathrm{atom}_2&1&0&0&\cdots\\
\mathrm{atom}_3&0&0&1&\cdots
\end{array}_{3\times22}.
$$

$X$ 只给出元素，不给出连接。若真实结构的显式连接是 $\mathrm{C{-}C{=}O}$，干净边张量 $E_0$ 可以展开成**五张** $3\times3$ 邻接矩阵：

$$
\underbrace{E_0[:,:,0]}_{\text{no bond}}=\begin{bmatrix}1&0&1\\0&1&0\\1&0&1\end{bmatrix},\quad
\underbrace{E_0[:,:,1]}_{\mathrm{single}}=\begin{bmatrix}0&1&0\\1&0&0\\0&0&0\end{bmatrix},\quad
\underbrace{E_0[:,:,2]}_{\mathrm{double}}=\begin{bmatrix}0&0&0\\0&0&1\\0&1&0\end{bmatrix},
$$

$$
\underbrace{E_0[:,:,3]}_{\mathrm{triple}}=\underbrace{E_0[:,:,4]}_{\mathrm{aromatic}}=
\begin{bmatrix}0&0&0\\0&0&0\\0&0&0\end{bmatrix}.
$$

例如 $E_0[1,2,:]=(0,1,0,0,0)$ 表示原子 1 与 2 为单键，$E_0[2,3,:]=(0,0,1,0,0)$ 表示双键，$E_0[1,3,:]=(1,0,0,0,0)$ 表示无键。第三轴的五个值对每个原子对恰有一个为 1；每一层关于主对角线对称。训练时 $E_0$ 是目标标签，推理时它未知。批量边张量形状为 $(B,N_{\max},N_{\max},5)$，其中 $N_{\max}$ 是该批次补齐后的最大原子数。

模型输出的键分布不是 one-hot：例如 $q_{12:}^{(t)}=(0.05,0.80,0.10,0.02,0.03)$ 表示原子 1 与 2 属于五类键的当前概率，单键概率为 0.80。每个有效原子对的五类概率和为 1。峰关系张量中的五个通道则是独立概率，同一个峰对可同时具有多种关系。

### A.2 从一个峰到一个局部图

沿用三峰示例，只观察第 2 个峰。模型对其四个局部图解释给出

$$
\pi_{2:}=(0.55,0.25,0.15,0.05),\qquad
c_{2:}=(0.90,0.60,0.20,0.10).
$$

两者都是长度为 $J=4$ 的向量，但只有 $\pi_{2:}$ 的和必须为 1。第一个解释相对权重最高且置信度较高。继续只看该解释前 3 个局部原子槽位，可以有

$$
p^{\rm on}_{2,1,1:3}=(0.98,0.94,0.96),\qquad
b_{2,1,1:3}=(0.10,0.20,0.85),
$$

$$
T_{2,1,1:3,\{\mathrm C,\mathrm N,\mathrm O\}}=
\begin{bmatrix}
0.95&0.03&0.02\\
0.90&0.02&0.08\\
0.02&0.03&0.95
\end{bmatrix}.
$$

三个 $p^{\rm on}$ 值表示这些槽位大概率启用；$T$ 的三行分别主要支持 C、C、O；第三个槽位的 $b=0.85$ 表示它较可能位于局部片段边界。这个 $3\times3$ 小矩阵只展示实际 $32\times22$ 元素分布矩阵中的三行与三列；其余元素列在本示例中视为零。

局部键张量在三个槽位对上的五类概率可写为

$$
A_{2,1,1,2,:}=(0.05,0.80,0.10,0.02,0.03),\quad
A_{2,1,2,3,:}=(0.03,0.08,0.84,0.02,0.03),\quad
A_{2,1,1,3,:}=(0.90,0.05,0.02,0.01,0.02).
$$

因此模型倾向于提出局部 $\mathrm{C{-}C{=}O}$ 连接：槽位 1–2 偏向单键，2–3 偏向双键，1–3 偏向无键。它仍是概率假设，并未指定这三个槽位分别对应母体图中的哪个原子；对应关系由第 5.2 节的 $P_{ksui}^{(t)}$ 在每个扩散步推断。

## 附录 B：当前实验协议与服务器运行

### B.1 数据边界与可复用编码器

谱图编码器使用 `data/Processed data/NIST20_json_split_seed42/train.json` 的全部有效训练谱图；`validation.json` 仅用于每轮检索评估与选择 `best.pt`；test 不参与训练或选模。该阶段读取谱图、分子式及训练期辅助实验字段，不读取母体边图、SDF、碎片注释或参考 SMILES。每轮按分子组遍历合格谱图，匹配条件下的谱图优先配对。训练上限为 20 轮，至少训练 10 轮；同分子式检索 R@1 连续 5 轮没有达到 0.002 的实质提升后早停。单纯规定 8 轮不足以判断收敛，实际采用验证集最佳轮次。`--batch-size` 是每卡分子组数，`--effective-batch-size` 是每次优化更新的全局分子组数。

从仓库根目录、已激活服务器环境运行；当前只使用物理 4、5 号 A800：

```bash
python -m src.pretrain_nist20_encoder --gpus 4 5 --seed 42 --batch-size 256 --effective-batch-size 512
```

新产物独立保存在 `checkpoints/encoders/nist20_full_train_seed42_gpu45_bs256_v2/`：`best.pt` 供后续生成实验复用，`latest.pt` 用于中断续训，`metrics.jsonl` 记录每轮验证分数、每秒谱图数和显存峰值，`train_config.yaml` 和 `manifest.json` 记录输入文件状态、GPU、随机种子和有效批大小。新目录不会覆盖上一版编码器权重。每卡 256 组、两卡合计 512 组、梯度累积 1 次；相较之前每卡 64 组、累积 4 次，保持每次更新的全局分子组数 512，同时给 GPU 更大的连续计算批次。批内对比学习的负例池随微批变大，因此是否改善表征仍以固定验证指标为准。逐峰增强损失和跨能量损失已改为批量张量计算，减少逐谱图 GPU 同步；确定性的谱图预处理在首轮后从内存复用，原始谱图与训练标签没有删减。重跑相同命令会继续或复用完成的权重；数据或参数变化时需使用新 `--output-dir`。

### B.2 Base24 训练、测试与基线比较

默认数据使用全量 NIST20 train/validation 注释，默认推理预算为 100 候选、32 次末步尝试。运行三分之一数据实验时，显式传入 `--fraction 0.3333333333333333` 和已准备好的 `--data-dir "data/Processed data/NIST20_third_subset"`。训练、验证、测试的结果写入独立目录 `checkpoints/runs/<run-name>/`；编码器权重从 `checkpoints/encoders/` 读取。

下面的命令只训练 Base24 `global_only`，使用已保存的全量训练编码器，训练 24 轮，并通过通用配置的 CLI 覆盖启用 Base 投影。GPU 编号应换成当前空闲卡；若不做投影消融，删除整段 `--set` 参数即可。

```bash
python -m src.experiment_nist20 \
  --phase all --gpus 3 4 --seeds 42 --ablations global_only \
  --run-dir checkpoints/runs/base24_seed42 \
  --data-dir "data/Processed data/NIST20_third_subset" \
  --fraction 0.3333333333333333 --epochs 24 --batch-size 16 \
  --encoder-checkpoint checkpoints/encoders/nist20_fullencoder_v4/best_encoder_weights.pt \
  --samples-per-input 100 --final-step-attempts 32 \
  --set model.base_valence_projection=true model.base_valence_projection_weight=0.1 model.base_valence_projection_iterations=3
```

`--phase all` 在训练完成后先评估 validation，再评估 test，并保存逐谱图输出和汇总。测试指标只作最终报告，不用于选择 checkpoint。可用 `--phase train`、`--phase evaluate`、`--phase test` 分开运行；继续使用同一个 `--run-dir` 可从该目录已有 checkpoint 恢复。正式对比需复用同一测试子集、100 候选/32 次末步尝试及同一评测器；基线比较入口为 `src.compare_baselines_nist20`。

训练入口默认从全量 `data/Processed data/NIST20_json_split_seed42_annotation_chem/` 读取注释；固定子集生成器支持 `--fraction` 参数，默认 1.0。指定 `--fraction 0.3333333333333333` 后会按分子连接结构和固定种子准备子集，validation/test 不会进入训练。

### 诊断与消融代码归档

一次性诊断、消融比较和候选重排脚本已从 `src/` 移除，以保留基础训练、推理与正式基线评测流程。已完成实验的 manifest、汇总和配置快照仍保存在 `experiment_records/`，作为历史记录；其中记录的旧采样预算和旧数据路径仅用于复现历史结果。


## 基线复现代码

`baseline/` 是 `MS2Mol-baselines` 提交 `5a42d9e12f062f03c18fb9aedd9b4b977707097d` 的源码快照，保留原有目录结构和方法代码；未复制数据、检查点或运行结果。主项目的 [比较入口](src/compare_baselines_nist20.py) 直接传入根目录 `data/` 下的 SDF、实验划分、输出路径；不创建 `baseline/data` 链接，也不改基线网络或训练逻辑。

基线项目默认对完整 NIST20 测试集生成至多 10 个候选；已登记的旧主线输出采用每谱图 5 个候选；新运行默认采用 100 个候选。比较时必须统一谱图 ID、候选预算与评测器，不可直接并列表中分数。

### 与三种 MIST 组合及 MSAnchor 在相同测试子集比较

`--data-dir` 指定包含 `train.json`、`validation.json` 的划分目录。默认使用全量生成数据目录；若比较固定三分之一子集，应传入 `data/Processed data/NIST20_third_subset`，并从该目录的 `test_inputs.jsonl.gz`、`test_references.json.gz` 生成标准测试输入与真值。全量划分也可传入 `--data-dir`，并用 `--test-input`、`--ground-truth` 指定已准备好的标准 JSONL 测试文件；每种设置使用独立的 `--comparison-dir`。三个 MIST 组合的 decoder 按指定 train/validation 训练，共用原方法公开预训练的 MIST 谱图编码器。先运行当前三分之一子集的 MSNovelist、MolForge，与最新的 24＋12 完整方法比较；`--gpus` 后填写该服务器实际可用的物理卡号：

```bash
python -m src.compare_baselines_nist20 \
  --phase all --gpus 0 \
  --data-dir "data/Processed data/NIST20_third_subset" \
  --comparison-dir checkpoints/runs/base24_baseline_comparison \
  --models MIST+MSNovelist MIST+MolForge \
  --ours-output checkpoints/runs/base24_seed42/seed42/global_only/test_samples.json \
  --top-k 5
```

命令依次调用原训练器、推理器和统一评测器；结果见 `checkpoints/runs/base24_baseline_comparison/report/summary.csv`。论文式主表评测各方法**最终输出**的候选：本方法使用 `test_samples.json` 中按推理策略筛选、排序后的 `smiles`，其他方法使用各自输出的候选；同一个评测器对它们执行 RDKit 合法性、单连通、去重和分子式检查，无效候选占据原名次，不递补。本方法 `raw_smiles` 的原始生成指标只作内部诊断，不能与主表混用。Accuracy、MCES、Tanimoto、Morgan Tanimoto 报告 @1/@5/@10；Formula Consistency 报告 @1/@10，表示前 k 个有效候选中是否至少一个满足目标分子式；MRR 限于前 10 名。MCES 求解失败时使用真值与候选的总键数作为惩罚。旧结果每谱图生成 5 个候选时，@10 与 MRR@10 显示 `N/A`；新运行需所有对比方法统一使用相同候选预算。本地统一评测采用当前代码定义，不能直接声称与图中其他论文的公开数字完全同口径。服务器须已有该数据子集、NIST20 原始 SDF，以及上面指定的本方法 `test_samples.json` 和对应 `.progress.jsonl`。入口会核对本方法输出中每条谱图的分子式、参考结构与顺序，避免误配不同测试子集。可用 `--phase train` 与 `--phase evaluate` 分开执行。若只先跑一个方法，可加 `--models MIST+MSNovelist`。选择 Neuraldecipher 时，入口会在 `--gpus` 指定的可见卡上准备独立的 CDDD 环境，并关闭 JAX 的启动时显存预分配；MIST 权重只从当前项目的 `baseline/baselines/FRIGID/checkpoints/` 读取，用户可从旧项目手动复制。论文中必须分别报告本方法与 MIST 的编码器预训练来源。

MSAnchor 是单独的可选实验：追加 `--include-msanchor`。它的原适配器两阶段均读取所指定的 `--data-dir`，不改变训练逻辑。该复现存在论文未公开参数的实现选择，不能标注为官方原始实现，训练量也明显高于三种 MIST decoder。

### 其他生成基线的数据入口

`--other-models` 可指定 `DiffMS`、`FRIGID`、`MADGEN`、`MBGen`。比较入口将同一测试谱图 JSONL 和根目录 `data/` 路径传给原推理适配器，不要求 `baseline/data` 链接。它们目前是**已有权重的推理入口**：DiffMS、FRIGID 可使用其资源准备流程；MADGEN、MBGen 没有公开的端到端权重，必须分别用 `--other-checkpoint MADGEN=...` 或 `MBGen=...` 指定已训练权重。FRIGID 的 `--other-checkpoint FRIGID=...` 指包含整套权重的目录。MADGEN 还依赖其 train-only scaffold retriever，不能只凭生成器权重完成推理。权重的训练数据来源应在报告中单独标明，不能把外部预训练结果写成相同子集训练结果。

例如仅在相同测试输入上运行已有 DiffMS 权重，并与本方法统一评测：

```bash
python -m src.compare_baselines_nist20 \
  --phase evaluate --gpus 1 --models \
  --other-models DiffMS \
  --data-dir "data/Processed data/NIST20_third_subset" \
  --ours-output checkpoints/runs/base24_seed42/seed42/global_only/test_samples.json
```

`--models` 不跟 MIST 名称时表示只运行 `--other-models`。其它方法换用相应名称；有本地权重时加 `--other-checkpoint 方法名=路径`。统一输出仍在 `--comparison-dir/report/summary.csv`。
