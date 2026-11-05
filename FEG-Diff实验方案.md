# FEG-Diff 实验与方法优化方案

**版本：** 1.0（实验设计稿）  
**日期：** 2026-11-05  
**用途：** HKUST-GZ 服务器上的可复现实验、错误定位和方法迭代。本文定义待执行方案，不代表任何正式测试集结果或 SOTA 结论。

## 1. 项目目标与方法边界

任务是输入 MS/MS 峰的 m/z、强度和目标分子式，生成符合分子式的分子结构，并以规范 SMILES 输出。方法主张保持不变：一个全谱条件分支预测基础分子图/键分布；另一个逐峰碎片关系分支预测局部碎片结构、峰间关系及不确定度；将局部证据稀疏投影到母体原子对，在离散反向扩散过程中逐步调整具体键类别概率。

不把“再增加一个普通注意力层”当作核心贡献。每一项改动都应检验至少一个可证伪的假设：碎片内部键证据是否有效；跨峰包含/共享/中性丢失关系是否增加信息；原子映射是否能把局部结构正确落到母体边；置信度是否能在碎片注释错误时抑制有害引导；基于前向碎裂的推理期修正是否值得额外计算。

推荐方法名称暂用 FEG-Diff（Fragment-Evidence-Guided Discrete Graph Diffusion）。论文写作时应明确中间状态是分子图/SMILES，而不是宣称模型直接逐 token 生成 SMILES。

## 2. 已核对的项目状态与服务器依据

本机仓库已有两阶段谱图编码器、FEGDiff 图扩散模型、碎片关系编码器、稀疏 parent-edge 投影、消融开关、采样器、训练入口、split 参考结构表和 Top-k 指标实现。配置默认第二阶段采用 256 维、6 层、8 头、500 步，batch size 16；这些是当前代码默认值，尚不是通过 HKUST-GZ 资源测量确定的正式参数。

通过用户授权查看 TraeCN，确认远程连接标签为 `HKUST-GZ`，远程工程中有 `LDX_MSMS_Diffusion` 环境，依赖文件指向 `/hpc2hdd/home/qxiao183/miniforge3`。远端已有 `checkpoints/smoke`、`checkpoints/legacy`、`data/smoke`、`outputs`，以及全谱编码器和第二阶段训练目录。可见训练日志记录：CUDA、单卡、batch size 1、1 个训练样本、1 个 batch、1 个 epoch，`train/L_relation=0`，并已写入 checkpoint。该记录仅是启动/保存检查点的冒烟检查，不能视为有效学习或模型性能证据。尚未获得服务器具体 GPU 型号/显存、CPU 核数/内存、正式数据量、完整评测指标、baseline 原始预测文件，因此不在本方案中虚构它们；首阶段要从 HKUST-GZ 作业环境的资源探测结果补齐。

本地 Python 环境不能替代服务器判断：base Python 3.13 缺 `omegaconf`；本机 `pytorch` 环境导入即以 Windows 异常码退出；pytest 也未安装。因此本地测试状态是“未能运行”，不是“代码通过”。不要为此修改模型结构或将本机环境写成服务器要求。

## 3. 研究问题与工作假设

| 编号 | 假设 | 观测证据 | 否定/停止条件 |
|---|---|---|---|
| H1 | 全谱条件生成提供稳定的基础边分布，逐峰分支带来额外结构信息 | 同 split、同采样预算下 full 比 global-only 的 Top-1/5、MCES、公式一致率改善 | 多 seed 下无改善且碎片辅助任务可学时，简化碎片目标或缩小引导 |
| H2 | 局部碎片边比仅预测碎片式或峰间关系更能指导母体图 | 加入局部键监督/边证据后指标提高，且相关消融下降 | 标签噪声/映射错误导致无稳定增益时，先修数据标签而非堆模型 |
| H3 | 软映射、候选边缘化和置信度比单一硬匹配鲁棒 | 注释覆盖率分层中均不恶化；低质量候选的置信度降低且校准改善 | 置信度失准或高噪声切片明显退化，则减少/门控该证据 |
| H4 | 非均匀的时间相关引导优于固定强度引导 | λ(t)、引导 warm-up 和 guidance dropout 消融 | 验证集 Pareto 不占优，则保留简单零/固定引导 |
| H5 | 前向碎裂一致性可提高推理计算换准确率 | 固定候选数与不同额外计算预算下，Top-k/结构分数提高 | 只增耗时、不增准确性或过度依赖外部预测器则不纳入主模型 |

## 4. 正式实验开始前：服务器与数据准入门槛

### 4.1 服务器资源探测

在 HKUST-GZ 的交互作业或调度作业中记录：主机/分区、CPU 型号与可用核数、内存上限、GPU 型号/数量/显存、驱动版本、CUDA runtime、PyTorch/CUDA 构建、RDKit、Python、磁盘/配额、数据目录可读性。由服务器当前作业可见的资源决定 `device`、AMP dtype、batch size、worker 数；CPU 不用于正式训练，除非资源探测表明无 GPU，并经小规模速度测量证明可行。服务器提交/调度系统尚未在仓库资料中确认，不预设 Slurm 命令。

```bash
hostname
date -Is
nvidia-smi
lscpu
free -h
df -h
conda info --envs
conda run -n LDX_MSMS_Diffusion python -c "import sys,torch,rdkit,omegaconf; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(rdkit.__version__, omegaconf.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

若训练由调度器分配 GPU，必须在实际作业 shell 中执行并保留输出；登录节点上的 `nvidia-smi` 不能证明训练作业可以看到 GPU。若环境名不存在，以服务器已有、能导入依赖的环境为准；先用 `conda list`/导入检查，再决定是否安装，避免盲目重建环境。锁定 Python 3.10（当前 environment.yml）和服务器匹配的 PyTorch/CUDA 组合，保存 `conda env export --from-history`、pip freeze、Git commit 和资源报告。

### 4.2 数据划分审计（正式训练阻断项）

仓库 `data_processing/split_nist20.py` 当前以完整 InChIKey 哈希后随机分组。同一 connectivity block 的立体异构体可能落入不同集合，造成结构近邻泄漏。参考表脚本 `build_split_references.py` 检查完整 InChIKey 是否跨集合，但这不足以检出 connectivity 泄漏。正式报告前应：

1. 统计重复 canonical SMILES、完整 InChIKey、InChIKey 第一段、分子式、谱图数及每分子多谱图数在各 split 的交集。
2. 以 InChIKey connectivity block 为分组单位，固定 seed，生成新的 train/validation/test 清单；同一分子的全部碰撞能/仪器谱图必须留在同一个 split。公开原始 NIST20 划分可作为传统协议复现，但要与严格 connectivity split 分开报告。
3. 新划分写到新目录和新版本清单，保留旧 split，不覆盖原始数据。记录每个 split 的结构数、谱图数、公式分布、注释覆盖率、无效/失败注释、跨集合重复数（必须为 0）。
4. 对测试集进行分子级 deduplicate。指标以分子为单位主报；如另给谱图级结果，需同时报告各分子谱图数加权影响，不能把同分子多谱图伪装为独立结构样本。
5. 碎片候选、原子映射、annotation、SDF 中真值以及测试参考 SMILES 只能进训练监督或离线评测；推理与排序只能读取峰和分子式。另用字段审计确认 reference 没有进入 `encode_condition`、采样器或 fit score。

先比较旧划分与新划分的重叠比例。如果旧划分已有论文/基线结果需保留，须同时呈现并明确写出协议，不能直接把新划分的数值与旧划分结果排名。

### 4.3 现有代码与训练数据准入

执行远端单元测试、静态导入和小 batch 前向/反向；先修复阻断错误并保留错误栈、最小复现和修复前后 checkpoint/config。检查一个真实 batch 的样本数、峰数、原子数、有效碎片候选数、mapping 数及损失是否有限。尤其核对 `L_relation`、fragment/local bond/formula/boundary/confidence 各子损失是否非零且梯度有流入；若 batch 没有注释或不满足约束，不能把 0 当作碎片监督通过。

运行至少 1 个 optimizer step、完整 validation 小集、checkpoint 保存/恢复、单谱图和多谱图推理、SMILES RDKit 解析、分子式匹配、Top-10 失败补位、确定 seed 重跑一致性。完成 before/after smoke JSON 和资源日志。仅此阶段通过后才做正式训练。

## 5. 服务器资源基准与规模选择

使用训练 split 的分层样本：小、中、大分子式原子数，低/中/高峰数，无/少/多碎片注释。建议 128–512 个分子进行 50–100 optimizer steps 的基准；固定模型、随机种子、样本顺序和配置，对每档 batch size 测训练样本/秒、峰显存、主存、GPU 利用率、OOM、validation 时间。选择不 OOM 且有 10–15% 显存余量的最大 batch；需要时用梯度累积保持有效 batch，禁止把 per-GPU batch 和有效 batch 混写。`num_workers=0` 是当前数据流读取的配置，先实测后改；避免直接假定 worker 越多越快。

先用较短的 timesteps 做训练/采样 smoke，正式设置仍与基线协议一致。500 步推理可能较慢，独立测试 100/250/500 步的时间-准确率曲线；若训练/推理步数不一致，要记录具体离散转移和采样器，并做充分验证，不能仅按速度挑步数。

## 6. 研究阶段与迭代矩阵

### 阶段 A：可靠基线与训练健康性

目标：给“只有基础谱图条件扩散”的版本建立可复现下限。固定数据协议、模型宽度、数据和训练预算，只训练 global-only；保存每 epoch train/validation 的图去噪 NLL、公式匹配率、有效率、候选重复率、谱图/秒、耗时和峰显存。测试集此时不用于选超参数。

建议首轮超参范围（以验证集和服务器基准为准）：学习率 `{1e-4, 3e-4, 1e-3}`；weight decay `{1e-5,1e-4}`；warmup `{2%,5%}`；梯度裁剪 `{0.5,1.0}`；dropout `{0,0.1}`。一次只做小型筛选，确定后冻结主设置。AMP 仅在目标 GPU 支持时开，记录 BF16/FP16 与 scaler 行为。

### 阶段 B：碎片证据逐项加入（主消融）

所有配置使用相同 split、seed、训练更新数、训练分子数、生成候选数、验证选模规则和算力预算。每项至少 3 个 seed；确认提升后重要比较扩成 5 个 seed。

| ID | 配置 | 目的 |
|---|---|---|
| B0 | global-only，无碎片分支 | 全谱基线 |
| B1 | 全部碎片辅助损失，但禁用母体映射/键修正 | 判断辅助表征本身是否改善基础骨干 |
| B2 | 碎片成员/分子式/边界，不监督局部键 | 判断组成与成员监督贡献 |
| B3 | B2 + 局部 fragment bond | 检验局部结构信息 |
| B4 | B3 + 峰间共享/包含/中性丢失关系 | 检验跨峰关系贡献 |
| B5 | B4 + 软原子映射与母体边证据，但 λ=0（仅特征融合） | 区分一般特征融合与概率修正 |
| B6 | 完整逐步 edge-distribution correction | 验证核心机制 |
| B7 | B6 + 置信度门控 | 测试证据质量自适应 |

采用代码已有模式：`global_only`、`no_fragment_supervision`、`no_peak_relations`、`no_fragment_mapping`、`no_fragment_correction`，但在真正跑之前检查每个分支的精确定义，并对照日志确保被禁用组件没有梯度/不进推理。

### 阶段 C：核心机制调优

只在 B6/B7 的基础上逐组搜索。建议范围：

| 组件 | 初筛范围 | 必须观察 |
|---|---|---|
| λ0 与时间衰减 | λ0 `{0.25,0.5,1,2}`；γ `{0,1,2,4}` | early/mid/late 引导增益、invalid/valence、Top-k |
| correction iterations | `{1,2,3,5}` | 指标、耗时、梯度稳定 |
| mapping top-k | `{1,2,4,8}` | mapping entropy、错误投影率、速度 |
| 局部槽数/最大节点 | slots `{1,2,4,8}`；nodes `{16,32,48}` | 注释覆盖率、截断率、显存 |
| 候选权重 | uniform / mass / composite | 注释质量分层表现、校准 |
| loss 权重 | 对每个 auxiliary 权重做 `{0.25×,1×,4×}` 级别 | validation 主指标及各 loss 梯度范数 |
| guidance dropout | `{0,0.1,0.3}` | 缺注释/错注释鲁棒性 |
| 价态惩罚 | `{0,0.05,0.1,0.2}` | 化学有效率与准确率冲突 |

使用分阶段搜索：先单因素筛明显无效设置，再对最多 2–3 个敏感因素做小型因子实验。报告完整候选范围、停止理由和验证集选择规则，不只公布最好 seed。约束原子价数的硬解码仅作为独立后处理消融，不能混为网络证据引导收益。

### 阶段 D：训练数据效率和预训练

先保证 B6 可稳定复现，再测试：第一阶段 spectrum encoder 预训练有/无；冻结/全量微调/逐层解冻；未注释谱图继续图扩散训练；局部碎片监督样本比例 25/50/100%；从可公开获得且许可明确的分子结构构造 formula-conditioned graph pretraining。严格去除与 validation/test 重复的 connectivity block，并报告分子量/结构域分布。无标签分子预训练只提升基础结构先验，不能声称增加了谱图证据。

### 阶段 E：推理期 scaling（次要实验）

保持基础候选生成不变，比较采样预算 `{10,50,100}` 和步数 `{100,250,500}`；候选重排只在 validation 训练/选择。随后尝试由 forward fragmentation predictor（如 ICEBERG，若许可、依赖和输入协议可用）计算生成候选与输入 MS/MS 的一致性，做低置信碎片局部 remask/refine。对照：无 forward score、只 rerank、局部重采样/修复。报告额外 GPU 秒/谱图、候选数和准确率曲线。不得以测试集挑选 refinement 阈值。

## 7. 公平 baseline 比较

图示中的 Spec2Mol、MS2Mol、MIST+Neuraldecipher、MIST+MolForge、MIST+MSNovelist、MADGEN、DiffMS、FRIGID、MSAnchor、MBGen、MARLIN 等，按“可复现代码/模型且任务与输入一致”“仅有论文数值”“结构不同无法直接比较”标注。先统一定义，不能对缺失格子自行补数。

主表应在同一测试谱图、同一 target formula 已知条件、同一结构真值、相同候选数 K（至少列 K=1/5/10）下比较；说明每个 baseline 是否原生接收 formula，是否使用参考库/检索、实验元数据、碎片注释或 oracle scaffold。若原论文协议不同，另设“论文原报告”列，不将其混为同一测试划分上的直接排名。baseline 模型若无法统一重跑，应明确标注数字来源、版本、数据协议和非严格可比原因。

主结果至少在图中当前 NIST20 设置上报告一次，并选一个公开独立基准（优先 MassSpecGym；另视许可证/数据和 baseline 可用性选 CANOPUS 或 NPLIB1）作跨数据验证。测试集在所有模型、λ、阈值、步数及 reranking 设计锁定之前保持封存。对所有方法使用分子级结构划分，并分别报告同分子多谱图如何归并。

强烈建议新增专门的“无库 de novo”对比，和“可检索 scaffold/数据库候选”分开。MADGEN 使用 scaffold retrieval + scaffold-conditioned completion；DiffMS 是公式约束图扩散并以指纹/结构预训练；FRIGID 使用中间指纹表示和规模化结构训练，并研究推理期循环修正；MBGen 聚焦 many-body/high-order edge interaction；MSAnchor 采用 anchor-extended scaffold 约束搜索。它们适合指导控制变量、预训练、推理扩展、结构分解等实验，不能直接把不同 benchmark 上的论文数字当统一胜负。

## 8. 指标、统计和主表规范

对齐图中指标并补充可靠性指标：

| 类别 | 结果 |
|---|---|
| 结构恢复 | exact canonical isomeric SMILES Accuracy@1/5/10、MRR@10 |
| 结构相似 | MCES@1/5/10（确认库/实现对无效结构的失败惩罚和 timeout 处理一致）；RDK Tanimoto@K；Morgan Tanimoto@K |
| 官能团 | FGSim 的确切定义、RDKit 版本和计分方向 |
| 化学约束 | 分子式一致率、SMILES 有效率、价态有效率、唯一性、重复候选率 |
| 计算代价 | batch=1 和 batch=固定数的秒/谱图、GPU 型号、采样步数、候选数、峰显存 |
| 碎片支路 | fragment formula/bond/relation AUROC/AP 或 NLL；映射 recall@k；置信度 ECE/Brier；标注覆盖率 |

先审计当前 `ranked_metrics` 的精确定义并冻结版本。当前实现从指标代码看，MCES 对无效候选填较大距离、超时作为 unknown；Formula Consistency 在组内 10 个 rank 上计算成功候选比例；Accuracy@K 是 exact hit；Morgan/RDK 和 FGSim 是 Top-K 最好相似度。这些口径与表图脚注存在出入风险：例如图中公式一致率写作 @1/@10，但代码返回一个比例；FGSim 是否按 Top-10 best 尚需核对基线实现。必须在 README/评测协议解释，不直接沿用表头。

主表用每 seed 得到的分子级指标，报告均值 ± 标准差和 95% bootstrap CI；同一批样本上使用配对 bootstrap（至少 10,000 次）计算 full 相对 B0 的差值区间。正式的核心差异采用配对置换或 bootstrap 检验并报告效应量。多重比较以预先定义的主指标（建议 Accuracy@10 + MCES@10，Accuracy@1 作为关键目标）为准，其余标注探索性。MCES timeout 率、缺失参考结构数、无法 decode 数和无效 SMILES 数必须单独报告。

为避免随机采样给单次结果造波动，固定每样本 seed 规则，至少 3 个模型 seed；测试抽样 seed 不随模型变化。报告两类候选预算：固定 compute 的主表，以及候选数/推理时间曲线。实时计时需 warmup、同步 CUDA、至少重复两次；说明是否包括模型初始化、SMILES 解码、前向碎裂器和磁盘 IO。

## 9. 可靠迭代与回滚机制

1. 每次方法变更开独立 Git commit/branch，命名含实验 ID 和假设；训练前保存 `git status`、commit hash、配置快照、环境、数据 manifest 和 seed。
2. 代码/配置、训练产物、日志、预测 JSON 分开放版本目录。不得覆盖 `best.pt`、原始 split、旧 baseline 结果；产物目录名称含日期、配置 hash、split ID、seed。
3. 每阶段先跑 schema/import/test，再跑固定 tiny batch；下一阶段不通过则停在当前 commit。发现 bug 时先保存错误栈、坏配置和最小输入，修复后再从已验证 commit cherry-pick/重做，不在不明状态下继续正式训练。
4. 实验注册表记录：假设、改动差异、参数、数据 manifest hash、硬件、耗时、checkpoint、best validation epoch、测试指标（只有最终冻结后）、异常和决策。未提升的实验也记录，防止重复试错。
5. 只有验证集决定 checkpoint/超参；固定最终方案后一次性跑 test。不得因测试结果不好再调模型后继续称为“独立测试”。如果测试后改方法，应明确用新测试集或把原 test 降级为开发集。
6. “SOTA”只在同一 benchmark、split、输入条件、K、计算预算和评测实现下成立。否则写“在本协议下优于某 baseline”，并给置信区间。

## 10. 建议执行日程与每阶段交付物

| 周期 | 工作 | 结束门槛 / 交付物 |
|---|---|---|
| 第 0 阶段 | HKUST-GZ 硬件/软件探测、路径确认、测试与 smoke 修复 | `server_profile.txt`、依赖锁定、错误清单、可复现 tiny run |
| 第 1 阶段 | NIST20 数据、泄漏、注释质量、指标定义审计 | split manifest、统计报告、评测脚本版本和指标单测 |
| 第 2 阶段 | B0 global-only 稳定训练、验证和采样 | 三 seed 训练曲线、基础 benchmark JSON、时间/显存记录 |
| 第 3 阶段 | B1–B7 消融，每项先 3 seed | 主张是否成立的配对结果、碎片监督质量诊断 |
| 第 4 阶段 | λ/映射/损失/不确定度调优 | validation 选定冻结配置、所有搜索记录 |
| 第 5 阶段 | 可行的预训练/跨 benchmark/推理 scaling | 外部基准、训练数据效率、accuracy-compute 曲线 |
| 第 6 阶段 | 冻结代码和配置、一次最终测试、baseline 对齐 | 完整结果 CSV/JSON、置信区间、表图、运行说明、commit tag |

实际周期由服务器排队和训练速度决定，以门槛为进度依据，不在缺少 GPU 资料时虚报“几天完成”。

## 11. 首轮服务器执行清单

1. 在 HKUST-GZ 交互/计算节点生成资源报告和软件版本快照。
2. 对远端 `data/smoke`、`outputs/smoke_data` 与 `checkpoints/smoke` 核对样本规模、训练/验证路径、checkpoint config、完整日志与 eval JSON；当前已看到的日志明确只是 1 sample/1 batch/1 epoch 且 relation loss 为 0。
3. 在远端跑测试。如果失败，先修复真实异常；测试依赖不足则按服务器环境说明补齐 pytest，不用本机异常判断远端结果。
4. 用有碎片候选的数据样本重复 forward/backward，验证碎片 loss/梯度非零；单独跑无注释样本并验证图扩散仍能训练且未知关系未被当作负例。
5. 完成数据泄漏审计并生成新 connectivity split 版本，明确是否要同时复现旧 split；生成 references 并核验测试参考不进入排序。
6. 做 batch-size/采样步数基准，冻结资源配置后先训练 B0，再按消融矩阵逐项验证。

### 11.1 服务器探测与首个标注集 pilot（2026-11-05）

- 已通过 Trae CN 的 `HKUST-GZ` SSH 会话确认远端项目根目录为 `/hpc2hdd/home/qxiao183/LDX/MSMS-Diffusion`，当前分支 `main`。conda 环境为 `LDX_MSMS_Diffusion`，Python 3.10.22、PyTorch 2.3.1+cu118、CUDA 11.8。
- 节点可见 8 张 NVIDIA A800-SXM4-80GB，64 CPU cores，约 2.0 TiB RAM。首次探测时 GPU 0–3、6–7 已有明显占用；GPU 4 显存约 4 MiB、利用率为 0%，因此 pilot 固定使用 GPU 4（进程内 `CUDA_VISIBLE_DEVICES=4`）。正式跑前仍需重新检查该资源是否可用。
- smoke 文件仅含 1 个未带碎片标注的乙醇样本，因此其 relation loss 为 0 不能验证碎片监督。本轮改用 `data/Processed data/NIST20_json_split_seed42_annotation_chem/train_annotation.json.gz` 和 `validation_annotation.json.gz`；前者约 51 GB、后者约 6 GB。此前尝试读取的 `outputs/smoke_data/{train,validation}.json` 路径并不存在，不能作为训练数据路径。
- 已启动首个完整标注集 pilot：1 epoch、batch size 1、seed 42、diffusion timesteps 20，日志写入 `outputs/diagnostic_20261105/train_real_labeled.log`，PID 记录在 `outputs/diagnostic_20261105/train_real_labeled.pid`，输出根目录 `checkpoints/experiments/`。模块入口 `python -m src.train` 可正常导入；首次以脚本路径启动时发生 `No module named src.datasets.fegdif_dataset`，该失败日志保留在 `outputs/diagnostic_20261105/train.log`，之后已改为模块入口重启。
- 截至本记录时，PID `4118891` 仍运行于 `Computing bond prior` 阶段，已扫描约 1,805 条谱图，CPU 约 100%、RSS 约 568 MiB，GPU 4 尚未进入训练。故该 pilot 目前只证明真实标注集能进入数据扫描流程，**尚无训练 loss、checkpoint 或验证指标**；不得把 smoke 结果或扫描进度报告为模型表现。下一检查点是确认先验扫描完成、首个优化步骤出现非零监督 loss，并检查 CUDA 利用率、吞吐、显存和验证流程。若数据扫描确认需要数小时以上，应先实现可复现的分层 pilot 子集/缓存和记录其样本清单，再决定完整训练资源配置；不得在未记录的临时截断数据上报告结果。
- 本轮仅启动 pilot，尚未改动远端模型代码。`manifest.json` 在数据目录中未找到；需要后续从文件实际结构或数据生成记录确认样本总数、注释覆盖率和 split 统计，并保存校验和。

## 12. 外部论文和协议参考

- DiffMS：Bohde et al., *Diffusion Generation of Molecules Conditioned on Mass Spectra*, 公式约束离散图扩散、峰/中性丢失特征、结构/指纹预训练与消融。 [arXiv:2502.09571](https://arxiv.org/abs/2502.09571)
- FRIGID：Bohde et al., *Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time*, 指纹中间表示、结构规模化训练、forward fragmentation 引导的推理期循环修正。 [arXiv:2604.16648](https://arxiv.org/abs/2604.16648)
- MSAnchor：Qin et al., *MSAnchor: De Novo Molecular Generation from Mass Spectrometry Data with Anchor-Extended Molecular Scaffolds*, 两阶段 scaffold/anchor 建模。 [AAAI 2026 论文页](https://ojs.aaai.org/index.php/AAAI/article/view/37064)
- MADGEN：Wang et al., *Mass-Spec Attends to De Novo Molecular Generation*, 对比式 scaffold retrieval 与 scaffold-conditioned completion，并区分 predictive/oracle retrieval。 [ICLR 2025/OpenReview](https://openreview.net/forum?id=78tc3EiUrN)
- MBGen：Sun et al., *De Novo Molecular Generation from Mass Spectra via Many-Body Enhanced Diffusion*, 高阶相互作用和 many-body edge modeling。 [arXiv:2602.01643](https://arxiv.org/abs/2602.01643)
- MassSpecGym：统一的公开数据和 benchmark 资源，作为独立外测候选。 [MassSpecGym](https://github.com/pluskal-lab/MassSpecGym)

论文页面和预印本的会议版本/任务设置可能更新；正式论文中逐一核对最终版本、数据许可、输入条件和报告指标。

## 13. 持续实验续跑记录（2026-11-05，HKUST-GZ）

### 已确认的修复与版本点

- 首次真实标注集训练因 `_iter_json_object` 对大型 JSON 记录反复 `raw_decode` 而在 CPU 侧极慢。已改用 `ijson.kvitems` 流式读取，并在远端提交 `70b30bb4ca13035b732287beb3e0ba1f82636553`；修复前副本保存在远端 `outputs/diagnostic_20261105/fegdif_dataset.pre_parser_fix.py`。验证包括编译、smoke JSON 以及真实 train 文件前 72 个 molecule groups / 2,532 spectra 的读取耗时。
- parser 修复后的尝试进一步发现带电 SMILES 分子式后缀导致纯文本比较误报（例如 annotation `C21H21O10` 与 RDKit `C21H21O10+`）。`parse_formula_counts` 现仅剥离末尾净电荷符号及可选整数，再比较元素计数。中性、正/负电及 `+2` 公式的直接断言和 py_compile 均通过。独立提交 `2cfc05d063a2b55a721a8779ed6d0645aacc9a9`，先前尝试无 optimizer step / 无模型指标，按数据校验失败记录，不计入性能结果。
- 运行日志、启动包装器和逐次诊断位于远端 `outputs/diagnostic_20261105/`。固定入口为 `bash outputs/diagnostic_20261105/launch_pilot.sh`，会检查 PID 文件防止重复启动；正式重启前先验证旧 PID 已退出，并保留每次不同时间戳日志与命令元数据。

### 当前 pilot 状态（最近一次已核验：2026-11-05 02:32:30 服务器时间）

- PID `21970`，日志 `outputs/diagnostic_20261105/train_real_labeled_20261105_020839.log`，元数据同路径后缀 `.command.txt`。
- 设置：NIST20 annotated train/validation、seed 42、1 epoch、batch size 1、diffusion timesteps 20、CUDA_VISIBLE_DEVICES=4。提交前代码 HEAD 为 `2cfc05d063a2b55a721a8779ed6d0645aacc9a9`；后续只增加了日志提交 `ef5da18`、`b7becc0`，未改训练代码。
- 当时已越过 charged-formula 样本，bond-prior 预扫描到约 124,501 spectra、进程约 23:47 elapsed、CPU 约 1 核、RSS 约 1.8 GB；尚无 optimizer step、checkpoint 或有效模型指标。此数据仅说明预处理仍推进，**不代表训练已成功**。下次续跑必须先以 PID、日志及 checkpoint 目录重新确认状态，不能假定仍存活或已结束。
- 代码显示该预扫描按 `(SMILES, formula)` 去重后逐个构建 RDKit parent graph 并统计键型，属于 CPU 启动阶段。保持当前运行不变直到完成；收集首轮耗时后，另开版本验证带数据/代码/schema 指纹的先验磁盘缓存，只有键计数完全等价且缓存失效规则正确时才采用。

### 下次启动步骤与检查频率

1. 通过 Trae CN 连接 `HKUST-GZ`，进入 `/hpc2hdd/home/qxiao183/LDX/MSMS-Diffusion`，激活 `LDX_MSMS_Diffusion`。
2. 先核验 PID `21970` 和日志尾部。若仍存活，不重启；若已退出，读取退出码和完整 traceback，确认是否写出 step/checkpoint 后再决定修复或启动。
3. 当前这种长时间且持续推进的 bond-prior 阶段约每 10 分钟集中检查一次，不需要几十秒一查。观察到首次 optimizer step 或 checkpoint 后，2–3 分钟后做一次确认；进入稳定训练后约每 10–15 分钟检查一次。仅在进程退出/异常栈、两次检查均无进度、内存异常增长或 OOM 时提前查看。
4. 每次状态检查合并记录服务器时间、日志的 scanned spectra 数和 elapsed、PID/CPU/RSS、GPU 利用率/显存、checkpoint/metrics 文件、退出码。阶段切换时追加实验记录并提交，不把仍在进行中的扫描数或 smoke loss 当结果。
5. 完成后核验训练更新数、best/last checkpoint、validation 指标、无效 SMILES/公式一致率、运行总时长与资源使用，再决定进入 B0/B1–B7 对照。当前 pilot 只是数据管线与运行稳定性检查，不能替代完整预注册多 seed 消融。

### 后续状态增量（2026-11-05 02:35:33）

最近一次远端合并检查重新确认 PID `21970` 仍存活；bond prior 到 132,935 条谱（累计 26:49），CPU 约 1 核、RSS 约 1.8 GB；无 checkpoint、optimizer step 或模型指标，GPU 4 仍空闲。远端实验记录已提交 `d938049`。下一次按约 10 分钟间隔检查；不得因该阶段耗时较长而重启。

### 2026-11-05 02:48:15 远端进度

按约 10 分钟节奏复核 PID `21970` 仍运行。bond-prior 已扫描 191,476 条谱；从 02:35:33 的 132,935 条增长 58,541 条，用时 12 分 42 秒（约 77 条/秒）。进程 elapsed 39:36、约 1 CPU 核、RSS 约 2.0 GB；仍无 checkpoint / optimizer step，GPU4 空闲。远端记录已提交 `d3619af`。按记录继续当前任务，下一次约 10 分钟后集中核验。

### 2026-11-05 03:00 远端进度与续跑经验

- 通过 Trae CN 一次性执行合并状态检查：服务器时间 03:00:52，PID `21970` elapsed 52:13、CPU 100%（约 1 核）、RSS 约 2.14 GB；bond-prior 达 239,727 spectra、日志显示 134.13 spectra/s。相对 02:48:15 的 191,476 条约增加 48,251 条；仍无 optimizer step 或 checkpoint。
- GPU4 仍仅占 4 MiB，表示当前阶段尚在 CPU 侧扫描/构图；训练前 GPU 空闲是预期状态。不要因此判为 GPU 配置错误，也不要在当前预处理尚有稳定进度时重启。
- 远端实验记录已提交 `95818ec`。休眠等待采用约 10 分钟区间再集中检查，避免高频轮询；看到连续进度即可继续按该节奏。日志没有可信总样本数时，不以瞬时速度推算完成 ETA。
- 重新启动时遵循：先合并检查 PID、日志计数、资源和检查点；只在旧进程确定退出后分析 traceback 并决定重启。所有增量日志提交应单独进行，不能混入模型代码变更。

### 2026-11-05 03:12 远端进度

服务器 03:12:19 的集中检查确认 PID `21970` 仍正常运行，elapsed 1:03:41、CPU 约 100%（单核）、RSS 约 2.23 GB。bond-prior 扫描达 292,420 条；相比 03:00:52 的 239,727 条增加 52,693 条，日志速率约 106.79 spectra/s。GPU4 占用仍为 4 MiB，当前仍是 CPU 预处理阶段，无 optimizer step/checkpoint。远端日志提交 `8b182ee`。计数持续增长且速率波动，继续约 10 分钟后集中检查；没有可靠总数前不估算完成时间。

### 2026-11-05 03:23 远端进度

03:23:31 检查：PID `21970` elapsed 1:14:52，CPU 约 100%（单核），RSS 约 3.01 GB。bond-prior 扫描到 338,010 条；相比 03:12:19 的 292,420 条增加 45,590 条，日志显示约 89.24 spectra/s。没有 optimizer step/checkpoint，GPU4 仅 4 MiB。记录 RSS 增长并继续观察资源限制；扫描计数仍在增加，因此不重启。远端日志提交 `ad579c5`。

### 2026-11-05 03:34 远端状态与内存限制核验

PID `21970` 在 elapsed 1:26:26 时仍以单核满载推进；最新 bond-prior 计数 378,394，约一分钟后复核已达 378,394/近 378k，短间隔内增长约 667 条；进程 RSS 约 7.3 GB，无 optimizer step/checkpoint，GPU4 仍空闲。核查 `/proc/21970/cgroup` 与 cgroup v2 得到 `memory.max=max`；主机约 2.6 TiB RAM。RSS 上涨需要持续记录，但目前看不到硬 cgroup 上限逼近，且任务仍在前进，所以保留运行。读资源风险时应结合进程 RSS 和实际 cgroup limit，不单看整机内存或某一次 RSS 增量；用扫描计数是否前进判断是否停滞，瞬时 tqdm 速率有较大波动。

有一次只读辅助命令因目录名拼写不符而未能统计标注文件大小，不影响实验；不得从该命令推断输入规模。远端记录提交 `a0a1e75`。

## 14. 核心方法不变量与正式数据边界（用户确认，2026-11-05）

### 核心 idea 不变量

本项目的研究主线固定为：给定 MS/MS 谱图与分子式，通过分子图扩散生成 SMILES；扩散过程中的中间碎片证据用于修正和引导生成。现有双编码器设计属于方法主干：base 编码器产生基础成键概率，碎片级编码器把谱图碎片证据转化为对扩散中间结构的修正/引导。架构、损失、融合、证据置信度、引导时机/强度、采样、数值实现和效率可以迭代，但任何实验分支都必须保留“base 成键概率 + 扩散中的碎片证据修正/引导”这一核心机制。禁止用检索/骨架补全或其他生成范式替换该主线；如需对照，只能作为外部 baseline，不得改写本方法的主目标。

每次算法改动的实验卡必须写出：它保留了哪个核心机制、改动的具体变量、预期影响的指标、验证集选择规则、回滚 commit。若改动移除了任一核心机制，该分支不作为本项目主方法。

### Train / validation / test 边界

- Train split 用于参数学习；任何训练期先验统计（包括 bond-prior）原则上只从 train split 计算，避免 validation/test 信息进入训练条件。需从数据集构建代码和运行日志确认这一点，不能仅凭命令行同时传入 train/validation 文件推断先验范围。
- Validation split 用于模型选择、超参数和流程优化、错误分析及消融决策；每轮均记录选择指标与 checkpoint 规则。
- Test split 在模型、超参数、阈值和推理策略冻结后用于最终一次主比较，和 baseline 使用相同 test 样本、输入条件、候选数、推理预算及指标实现。test 指标不得反复用于调参或选择 checkpoint。若最终 test 没有提升，先依据 train/validation 的诊断和错误分层提出下一轮改动；需再次验证时使用新的独立 holdout 或明确标注为探索性分析，不能把已反复查看的 test 继续称为未触碰的最终测试集。
- Pilot 当前显式指定 NIST20 seed42 train 与 validation 输入，未指定 test；pilot 仅用于验证管线与资源，不构成模型性能结论。远端预处理阶段还须核实 bond-prior 实际扫描范围，并将代码行、输入路径及计数写入运行记录。

### 版本和结果治理

核心机制说明、split manifest/hash、命令行、配置、seed、git commit、环境、资源、训练/验证/test 指标与日志路径绑定到同一 run ID。先修复被日志/复现确认的问题并保留前后版本；随后依次跑可复现 baseline、主方法、预注册消融、多 seed。只在 validation 上选定最终配置后执行 test；报告均值/标准差和计算预算，完整保留无提升或失败的实验，不挑选性汇报。

### 2026-11-05 03:54 进度复核与 split 审计

服务器 03:54:17 检查 PID `21970` 仍存活，elapsed 1:45:38，单核 CPU 约 100%，RSS 3,899,304 KiB；bond-prior 到 443,000 spectra（tqdm 86.67 spectra/s）。GPU4 仍为 4 MiB；未见 optimizer step 或 checkpoint，先验矩阵还未完成。远端记录提交 `a234ae2`。

源码核验 `src/train.py` 第 421 行先构造 `train_ds`、第 422 行构造 `val_ds`，只有提供 test path 才构造 `test_ds`（423–424）；当前命令传入 train 与 validation annotation，无 test。bond-count 扫描迭代数据集对象自己的 `_iter_records(shard=False)`，因此当前第一个扫描对应先构造的 `train_ds`。还需继续核实验证集对象是否会重复单独计算 prior，以及训练究竟消费哪个 prior；模型拟合绝不能使用 validation/test 推得的先验。当前 pilot 继续运行，不在进程中途改代码。

### 2026-11-05 03:59 训练先验范围与表示形式确认

- 源码核验完成：`src/train.py` 仅调用 `train_ds.compute_edge_marginals()` 生成传入 `build_edge_transition(...)` 和 `FEGDiffModel(...)` 的先验；`val_ds` 与可选 `test_ds` 均不参与该统计。DDP 下由 rank 0 统计并广播同一向量。pilot 命令未传 test annotation。
- 这里的 bond prior 是长度为 `num_bond_types` 的全局 bond 类别边际概率向量，不是已计算好的每个分子的 N×N 键概率矩阵。它按训练 split 中有有效谱峰且分子图可解析的 parent molecule 累加键型计数，平滑并归一化；扩散代码再将该向量广播成 `(batch, N, N, bond_classes)` 的初始转移概率张量。因此上一记录中“先验矩阵还未完成”应精确理解为：训练集边际向量扫描尚未完成，分子维矩阵/批张量会在之后按样本构造。
- 当前最新可核验远端观测仍是 03:54:17（443,000 spectra），不足一个检查周期；本机直接 SSH 使用 `.ssh/id_ed25519_msms_codex` 重试仍返回 `Permission denied (password,publickey)`，本机 SSH agent 也未运行。获取 Trae 窗口状态时前台画面已切换到 Codex；没有向非目标窗口发送命令，也没有伪报 03:59 的远端进程状态或改动/停止远端任务。下一次恢复远端操作时应先刷新 Trae 窗口，再检查 PID、日志计数、GPU 和 checkpoint；如果仍未能连接，先恢复已授权的 SSH 会话/认证后继续，避免重复启动导致重复扫描。

## 15. 碎片证据网络命名与扩散期动态引导（待验证设计）

### 15.1 术语和职责拆分

“Encoder”并非错误：它准确描述从 MS/MS 峰和分子式抽取上下文表示的子模块。但如果该组件还直接输出碎片内部结构、峰/碎片间关系和碎片到母体的映射/对齐，那么把整个组件只称为“fragment encoder”会低估其预测职责。建议论文和图中将整体称为**碎片证据建模网络（Fragment Evidence Modeling Network, FEMN）**，内部保留 fragment encoder，并显式画出三个预测头：

1. 碎片内部结构头：对候选碎片的原子组成、内部键和局部图表示给出概率/不确定度；
2. 碎片间关系头：预测跨峰的包含、共享子结构、中性丢失等关系及置信度；
3. 碎片—母体对齐头：在母体原子尚未知时输出稀疏的软映射/候选原子集合，而非使用真实母体原子映射作推理输入。

此命名强调整个模块预测的是训练期由注释监督、推理期由谱图与分子式条件预测的碎片证据假设。真实 fragment annotations、真值母体结构及 atom mapping 只可用于训练监督和离线评价；推理阶段必须屏蔽这些标签。主方法仍是 base encoder 给出基础键分布，FEMN 证据通过扩散中间图逐步修正/引导。

### 15.2 建议的静态表征 + 动态交互设计

不建议每一步都从原始谱图重新运行整套碎片网络：原始谱证据在一次采样内不变，重复预测会增加推理代价，并可能引入逐步漂移。优先验证以下因子分解：

```text
H_spec = GlobalEncoder(spectrum, formula)                 # 基础条件表征
H_frag = FragmentEncoder(spectrum, formula)                # 一次计算并缓存
E_frag = EvidenceHeads(H_frag)                             # 内部结构/碎片关系/软母体对齐分布
Delta_t = StateEvidenceInteraction(E_frag, G_t, H_spec, t) # 每个反向步只更新交互/投影
logits_t = base_logits_t + lambda(t) * confidence_t * Delta_t
```

这里 `H_frag` 与 `E_frag` 表示同一个样本内的固定证据假设；`Delta_t` 会因当前带噪图 `G_t`、时间步以及当前键分布变化。因而“证据随 t 变化”应首先实现为**证据和当前状态的兼容性/投影随 t 更新，以及引导强度随 t 调度**，不是每一步重做一次谱图证据生成。软 atom mapping 的分布可在每步利用 `G_t` 重新加权，但需限制更新幅度并避免把早期随机键当作硬真值。

扩散时间约定需显式记录：令前向 `t=T` 最噪、反向从 `T` 走向 `0`，定义反向进度 `s=1-t/T`。第一轮只在 validation 对比固定系数、平滑 warm-up（如 `lambda_max * s^gamma`）、分段 schedule 和有界的 learned gate；不要假定单调增强一定最好。可检验假设是早期图不确定时软化局部硬约束，中期结合图状态消歧，后期稳定高置信关系、避免末端翻转。置信度门控应使用校准后的证据置信度，并记录高/低注释质量子集上的伤害与收益。

### 15.3 预注册对照与成本控制

先保持主干参数、训练数据、候选数和随机种子一致，比较：

| 编号 | 扩散期间证据处理 | 验证目的 |
|---|---|---|
| D0 | 不进行碎片证据修正（global-only 控制） | 基线 |
| D1 | 固定证据、固定引导强度 | 估计基本引导增益 |
| D2 | 固定证据、时间步 schedule | 判断何时引导更合适 |
| D3 | 固定证据表征，按当前 `G_t` 动态重算软映射/边兼容性，强度固定 | 分离状态交互贡献 |
| D4 | D3 + 时间 schedule/置信度门控 | 检验联合增益与鲁棒性 |
| D5 | 每步重算证据预测（仅作昂贵对照，不作默认方案） | 测量是否有足以抵消额外成本的收益 |

以 validation 选择 `lambda(t)`、软映射更新频率和阻尼上限；每个配置至少 3 个训练 seed。除结构指标、公式一致率、化学有效率外，同报每谱秒数、FEMN 前向次数、额外显存及不同注释覆盖率下的置信度校准。先用固定少量候选做机制实验，再在锁定配置上测候选/采样预算曲线。D5 若仅有微小指标增益而推理成本显著增加，不进入主方案。所有结论完成前不碰测试集；这些只是待验证方案，不代表已实现或已优于当前模型。

### 2026-11-05 04:03 远端 pilot 状态核验与日志续接提示

- 服务器 04:03:43 CST 的只读核验确认 PID `21970` 仍存活（elapsed 1:55:03，CPU 约 100% 单核，RSS 3,950,880 KiB），bond-prior 到 471,295 spectra（约 51.05 spectra/s）。相较 03:54:17 的 443,000 条，增加 28,295 条/9 分 26 秒。速率变化明显，不外推 ETA。GPU4 仍 0% / 4 MiB；未发现 optimizer step 或 checkpoint，尚在 CPU 先验扫描，不是训练结果。继续保持当前进程，不因慢而重启。
- 远端仓库在日志更新前为干净，HEAD `a234ae2`。日志追加内容已核对并用 `git add -f`（outputs 被 .gitignore 忽略）单文件提交，commit `2bd3a1d`，终端随后恢复到 shell prompt；无模型代码或运行文件改动。单次未加 `-f` 的 `git add` 被 .gitignore 拒绝，没有产生部分暂存；force-add 后提交成功。下次先核验 `git status` 和最新 commit，再进行日志追加，保持每次只提交实验记录。
- 同次状态核验确认训练 prior 来源为 `train_ds.compute_edge_marginals()`，只使用 train split；它是平滑归一化的全局 bond-type 边际向量，在扩散转移中广播到边维度，并非已缓存的分子级 N×N 矩阵。Pilot 无 test annotation 路径。此前 03:54 条目里“继续核实 validation 是否单独参与 prior”现已由入口代码审计排除。

### 2026-11-05 04:15 远端 pilot 状态复核

- 04:14:59 CST 同一进程 PID `21970` 仍在运行，elapsed 2:06:20，CPU 约 100% 单核，RSS 4,025,456 KiB；bond-prior 扫描达到 515,130 spectra，tqdm 显示 40.03 spectra/s。相较 04:03:43 的 471,295 条，11 分 16 秒增加 43,835 条。仍不据此外推完成时间。
- GPU4 为 0% / 4 MiB；未找到 `latest.pt`，日志无 optimizer step。继续保留运行，当前仍是 CPU 先验扫描阶段。
- 远端实验记录的 04:15 增量经 `git diff --check` 后单文件提交 `e45e6fc`（`docs: record 04:15 pilot progress`）；期间没有代码/config/运行文件改动。

### 2026-11-05 04:29 远端 pilot 状态与轮询开销

- 04:29:35 CST 核验：PID `21970` 仍运行，elapsed 2:20:55，CPU 约 100% 单核，RSS 4,086,928 KiB；bond-prior 569,453 spectra，tqdm 49.24 spectra/s。相较 04:14:59 的 515,130 增加 54,323 条/14 分 36 秒。GPU4 0% / 4 MiB，未见训练更新或 checkpoint。
- 合并状态命令中递归搜索整个 `checkpoints/experiments` 耗时约 5 分钟（04:24:39 开始、04:29:35 返回）。后续监控禁止无边界递归遍历整个产物树；只用 PID、训练日志尾部、GPU 查询、`git status/log` 和本次 run 的浅层 checkpoint 目录检查。
- 远端日志单文件提交 `b7b8020`（`docs: record 04:29 pilot progress`），提交前最新是 `e45e6fc`；无模型或配置变动。扫描仍有增量，继续保留，不重启。

### 2026-11-05 04:46 远端 pilot 进度

- 04:45:20 CST 观察到 636,294 条；04:46:35 CST 同一 PID `21970` elapsed 2:37:56，CPU 约 100% 单核、RSS 4,173,036 KiB，先验扫描到 639,749（tqdm 26.09 spectra/s），75 秒增加 3,455 条。对比 04:29:35 的 569,453 条，增加 70,296。吞吐和 RSS 有波动，不估 ETA、不单凭采样认定泄漏。
- GPU4 仍 0% / 4 MiB；未见 optimizer step/checkpoint；顶层 checkpoint 目录浅查显示 `total 0`。持续扫描，保留进程。
- 远端日志在 `git diff --check` 后单文件提交 `0fe47c5`（`docs: record 04:46 pilot progress`），上一提交 `b7b8020`；无模型/config/进程变更。后续状态轮询不再递归扫描 checkpoints 全目录。

### 2026-11-05 05:03 远端 pilot 续记

- Trae SSH 会话恢复成功；服务器 05:03:01 CST 的观察确认 PID `21970` 仍在运行，elapsed 2:54:21，单核 CPU 约 100%，RSS 4,063,588 KiB。train-only bond prior 累计扫描 703,041 条，相比 04:46:35 的 639,749 条增加 63,292 条/16 分 26 秒；不同采样速率波动明显，不据此估算 ETA。
- GPU4 0% / 4 MiB；05:02 浅查 `checkpoints/experiments` 为 `total 0`。还未 optimizer step、checkpoint、validation 指标或 test 结果。这是启动耗时/数据预处理 pilot，不是模型效果实验。
- 远端实验记录已追加并在 `git diff --check` 后单文件提交，commit `773bca9`（`docs: record 05:03 pilot progress`），前一 HEAD `0fe47c5`。远端仅实验日志发生变化；运行进程未动。
- 下一次间隔约 10 分钟做一次轻量观察。先看 PID 和 tqdm 计数；不要遍历整个 checkpoints 树。等扫描完成后再计量先验初始化总时长和是否真正进入训练，随后根据证据决定是否实现 train-prior cache/并行统计等启动性能优化，保留可回滚版本，并继续按 train/validation/test 隔离规则推进。

### 2026-11-05 05:07 pilot 续记与 prior 性能审计

- 最新已提交远端日志 `9deed02`（`docs: record 05:07 pilot and memory samples`）。远程 05:07:29 CST 的证据：PID `21970` 仍运行，elapsed 2:58:50，CPU 单核约 100%，prior 到 713,897 spectra，GPU4 0%/4 MiB。过程还未进入训练/validation/test。
- 短采样 RSS 在约 4.2–11.8 GiB 间波动；`/proc` 报告 VmHWM 约 30.6 GiB 且超过同次 VmSize 约 15 GiB，字段不自洽，因此只作为异常原始读数留档，不能判断泄漏。进程没有被更改或重启。
- 对当前本机代码做只读性能审计（注意本机分支 `main` / HEAD `699bc7a`，和远端 `codex/exp-streaming-json-parser` / `9deed02` 不同，不把两边源码误认为同一快照）：`compute_edge_marginals()` 流式读完整个训练 split，逐谱确认有效峰，并通过 `graph_counts` 缓存每个不同 `(smiles, formula)` 的边计数；该字典没有容量上限，而底层 `_graph_cache` 有 512 项 LRU。它可能贡献较高常驻内存，尚未由数据或 profile 证明是根因。
- Pilot 完成前不改远程运行代码。之后先用相同训练 split 和输入 hash确认可复现 prior 向量，再评估两类工程优化：给重复分子图使用有界缓存以限制 RAM（明确记录重复 SMILES 比例与 RDKit 重算代价）；保存带 split manifest/hash、代码版本、bond vocab 和平滑参数的 train-only prior 缓存，以供后续 run 复用。缓存失效时必须重算，严禁从 validation/test 构造先验。性能改动需要报告向量逐项一致性、初始化时间、RSS/CPU 和总训练时间，且不改变碎片证据引导的核心模型方法。
- 本机实验计划继续作为未跟踪文件保留；远端变更范围截至该提交只有被 force-add 的诊断日志。后续轮询按约 10 分钟间隔进行，关注 PID、进度、内存和训练目录的浅层状态。

### 2026-11-05 05:20 远端 pilot 续记

- 05:20:42 CST 的新观察：PID `21970` 仍运行，elapsed 3:12:03，CPU 单核约 100%，RSS 4,285,860 KiB。bond prior 到 768,709 spectra；相较 05:07:29 的 713,897，13 分 13 秒增加 54,812（约 69.1 spectra/s）。GPU4 0%/4 MiB，train prior 扫描仍未结束，尚无训练、验证或测试结果。
- 内存回到约 4.29 GiB；05:07 的不自洽 VmHWM/VmSize 字段仍只记为采样异常。浅层 `checkpoints/experiments` 显示 `total 0`。
- 远端实验日志经 `git diff --check` 后单文件提交 `4506b8c`（`docs: record 05:20 pilot progress`），前一 HEAD `9deed02`；无代码、配置、数据或进程变更。

### 2026-11-05 05:34 pilot 进入 epoch 1

- 05:34:08 CST：prior 全集扫描已经结束，PID `21970` 进入 `Train 1/1`。日志显示 174/约 458 batches（38%）、1.47 batch/s；当时 diffusion/fragment/sample/total loss 分别为 0.517/8.460/0.173/8.977，训练进度条显存约 4,347 MiB。run 目录时间戳 `20261105_053232...`，相对进程启动 02:08:39，先验初始化估计约 3h23m53s，需用最终训练日志核准。
- Run 输出目录已创建，浅层可见一个 run；等 epoch 结束后检查 `latest.pt`、`best.pt`、eval metrics 和 validation 日志，确认无 test 路径。该单 seed 单 epoch pilot 只用于验证端到端流程和成本，不能作为 baseline 结论。
- 远端实验记录提交 `5d5cd83`（`docs: record first pilot epoch start`），只改诊断日志，前一 HEAD `4506b8c`。下一步等训练/验证收尾，不重启进程。

### 2026-11-05 续接记录：证据时序设计与远端连接状态

- 设计结论（待验证，不是结果）：碎片网络可称为“碎片证据建模网络”，其内部区分谱图/公式编码、碎片局部结构与峰间关系预测、碎片到母体的状态相关映射、时间步条件的边分布修正。推理时固定缓存原始谱图证据；每个反向时间步依据当前带噪分子图重算软映射/兼容度，并通过 `lambda(t)` 调整引导强度。该分解保留“base 键概率 + 碎片证据在扩散过程中修正/引导”的核心 idea。
- 当前建议对照：固定引导；时间步强度 schedule；状态相关软映射但固定强度；状态相关映射 + schedule/置信度门控。逐步重算全部谱图证据仅作为昂贵对照。所有方案先用 validation 选择，测试集保持未触碰。
- 本轮直接 SSH 只读连接 `HKUST-GZ` 返回 `Permission denied (password,publickey)`，没有执行远端训练、改代码或写远端日志；Trae 中仍显示远端 IDE，但在本地无法安全复用它的认证通道执行 shell 命令。
- 远端最后一次已验证快照（2026-11-05 前一轮）：训练/诊断进程已结束；实验目录各 checkpoint 均为 global_step 1800；`latest.pt` 与 `latest_pre_guard.pt` 的模型权重逐项相同。这个是历史状态，不表示本轮实时状态。下一次取得认证后，先只读核实 PID、训练日志、checkpoint 时间/step、GPU资源，再决定从复制出的 checkpoint 做有限复现；不可覆盖原始 run 或启动全量训练。
- 本文件位于本机 `main` 工作树，和 HKUST-GZ 远端分支/日志并非同一提交；本续接记录是本地恢复提示，不能当作远端实验日志已同步。

### 2026-11-05 08:04 CST 远端异常重放新证据

- 通过 Trae 只读打开远端 `outputs/diagnostic_20261105/anomaly_forward.log` 与 `anomaly_trace.log`：full ablation、CUDA、world_size=1，从 step-1800 检查点运行第一个后续训练 batch（日志标为 1801）；在 `src/train.py` 的 `process_batch -> loss.backward()` 触发 `NativeLayerNormBackward0 returned nan values`。异常发生在 optimizer update 之前。
- 这确认第一步重放的 backward 出现 NaN，但不能据此断定 LayerNorm forward、具体损失项或哪个上游激活是根因。下一诊断应在同一 train batch 上检查 LayerNorm 输入/输出及反向梯度有限性，并分离各损失项；不调目标权重、不覆盖原检查点、不访问 test。
- 本轮 08:00 CST 本机直连 SSH 仍因 password/publickey 拒绝。该 trace 是远端已有诊断日志的只读观察；当前实时进程状态仍未知。对应远端日志已通过 Trae 保存，尚未执行 shell 命令或 Git 提交。
