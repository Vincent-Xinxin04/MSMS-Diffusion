# 碎片分支项目状态盘点

日期为 2026-12-16。此记录核对了本地实现、已提交的实验结果，以及最近一次成功 SSH 检查时的服务器状态。

## 代码与运行状态

- 本地固定分支为 Base36。Base36 权重、谱图编码器和 Base Diffusion 均未修改。
- 已完成的 64 张验证谱图 paired screen 使用 Stage-3 control checkpoint，哈希为 ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8aaf3。normal 与 greedy joint-mapping 两臂使用相同检查点、seed 43、100 个候选、最多 32 次末步尝试和连接性过滤。
- 该 screen 的 manifest 记录运行提交为 d03e922。与后续报告提交间只有报告和分析脚本变化，没有模型推理代码差异。
- 最近一次成功登录时，服务器工作树干净并位于 da6c0a3，没有本项目的训练或采样进程。GPU 上另有其他任务。本地当前提交为 22c9071，已推送 GitHub。后续提交包含双卡候选结构追踪、精确复现末步 32 次重采样的诊断代码和更新后的记录，远端尚未确认拉取。密码认证和现有本机 SSH key 均未能登录，故未启动该后续诊断。
- 第一批配对碎片追踪已完成。服务器输出位于 fragment_traces_20261216/，每臂 11 个样本，每样本记录 6 个反向时间点，所有选定候选回放均匹配保存结构。该批峰值显存约 7.9 GiB。详细 JSON 尚未取回本地，不能据其内容对具体边作因果结论。第二批脚本现已复现末步多次重采样和接受条件，并计划分配 GPU 0/1 并行，但只完成本地编译和 shell/内嵌 Python 语法检查，远端运行仍待认证恢复。
- 200 候选部分任务已按用户要求停止，不纳入任何对比。Reranker 未启用，未改候选数，未用测试集选方案。

## 实际代码路径与监督清单

| 模块 | 输入与输出 | 可学习参数和监督 | 主要失败模式与当前证据 |
| --- | --- | --- | --- |
| 碎片候选与峰关系 | 原始峰和注释假设进入 src/datasets/fegdif_dataset.py。src/models/fragment_relation_encoder.py 的关系头生成共享子结构、包含和方向性中性丢失关系，并保留每类稀疏邻居。 | relation_head、关系 value 层和归一化层学习峰关系。监督由训练注释中的候选映射组合构成。候选或对称映射多时，关系目标会被组合均值稀释。 | 注释候选是质量和拓扑假设，记录中均未验证。大量峰没有候选。单一峰对标签不构成真实裂解树。见 fragment_evidence_dataflow_analysis_20261212.md。 |
| 局部碎片原子图与键 | 每峰最多 4 个局部图槽，每图最多 32 个局部原子。输出原子元素、活性、边界、边的 no-bond/键类别概率、槽选择和置信度。代码路径在 fragment_relation_encoder.py 的 forward 和局部边解码。 | 槽 query/seed、原子和活性头、边 MLP、边界头、置信度头和局部消息层均可学习。局部结构损失对候选、映射和槽作边缘化。投影边监督在后续训练阶段另行计算。 | 候选先验并非校准概率，多个候选可能互斥。投影边监督历史上提高过部分 recall，但 precision 与整分子命中没有稳定改善。 |
| 碎片原子到母体映射 | 每个反向步骤用当前母体节点表示与局部节点表示重算映射。parent_key 和 local_query 生成匹配分数，输出 top-4 parent 索引及权重，并可选 unmatched/capacity 处理。 | query/key 投影可训练。映射监督和投影损失依阶段启用。当前 greedy joint-mapping 推理选每个活性局部原子的最高权重映射，整组有碰撞时拒绝该假设，并用活性原子的平均映射权重缩放证据。 | 软映射或独立映射可把多个局部原子折叠到同一 parent 原子。joint screen 的整分子指标没有变化，故不能把映射作为已证实的主瓶颈。 |
| 多峰、多槽证据融合 | 槽选择、置信度、峰时间权重、局部活性、映射权重和局部边概率共同累积到 parent atom pair。 | 峰时间 gate 与碎片模块在相关阶段可训练。当前权重基于候选/槽置信度和时间 gate，不是真实注释可靠性的外部校准。 | 多峰证据以边为单位池化，不保留整组候选、整张局部图和单个映射的联合身份。错峰或错映射可与正确证据相互混合。 |
| 局部边向母体投影 | map_to_parent 将局部边按两端映射、活性、槽权重和峰权重散射到母体边，输出条件键类别 edge_evidence、edge_support 及可靠性诊断量。 | 映射 query/key 与局部键概率共同影响投影。投影监督存在时，presence 和 conditional bond-type 使用不同掩码。 | 条件键类型会隐藏总支持低的问题。单条错误映射即可把整条局部边投到错误 parent pair。当前投影的高 recall 曾伴随低 precision。 |
| 修正器、融合与扩散时间 | diffusion_model.py 的 _correct_edge_distribution 输入 Base 键分布、碎片边证据、support、节点表示、边界和时间，输出对称 logit 残差及 guided probabilities。denoise 每个去噪步重算映射和投影。 | edge_corrector 和可选 trust/time gate 可学习。Stage 3 主目标是扩散损失加投影损失。采样强度为 lambda0 * (1-t)^gamma，默认越接近反向链末端，残差越强。 | support 和 confidence 作为特征不能自动校准错误证据。历史 trust gate、signed evidence、显式正向修正及教师强制边审计都未通过分子级晋级门槛。 |
| 采样、合法性、去重与排序 | src/sample.py 逐步独立采样键类别。终点最多进行 32 次边分布重采样，接受需满足 RDKit 解码、分子式和配置中的连接性。候选过滤后按最终图对 final_probs 的拟合分数排序，用 InChIKey 去重。 | Base Diffusion 输出分布固定。此处主要是非学习的采样、解码和排序逻辑。 | 独立键采样产生大量不合法芳香/Kekulé 子图。去重后平均每谱约有 24.2 个不同接受分子。ranked_metrics 对最终候选执行完整 InChIKey exact 检查。 |

关键实现位置包括 diffusion_model.py 的 encode_condition、denoise 和 _correct_edge_distribution，fragment_relation_encoder.py 的 forward、map_to_parent 和 fragment_relation_loss，train.py 的阶段损失，sample.py 的反向采样、终点尝试和输出排序，以及 metrics/molecular_metrics.py 的分子级评测。

## 配对失败样本与干预变化

固定 100 候选的 Stage-3 control baseline 在 64 张验证谱图上得到 Top-1/5/10 为 0/3/5，pool exact 为 8/64。normal 与 greedy joint mapping 的 Top-k、pool 命中集合及 exact 首次名次完全相同。

| 诊断组 | NIST 谱图 ID | baseline 首个 exact 名次或最近候选 | 观察 |
| --- | --- | --- | --- |
| Exact pool hits | 535871、9172、751856、510854、190072、449986、727064、680093 | 13、4、16、7、11、7、5、5 | 两臂命中集合和名次不变 |
| Connectivity-only | 4934、390143 | 5、1 | 第一 InChIKey block 相同而完整 key 不同，需核对立体化学和标准化 |
| 高相似度但非 exact | 633193、490916、25736、376478 | Morgan 0.657、0.571、0.642、0.733 | 最佳结构仍不是 exact |

screen 报告中 66/6,400 个候选结构变化，是对齐最终排名位置后的 SMILES 差异，混入排序变化。将进度文件按输入谱图和原始 candidate_index 对齐后，实际解码 SMILES 变化为 10/6,400。发生变化的原始输入及候选编号为 (0,10)、(14,49)、(23,96)、(33,29)、(38,0)、(42,44)、(50,38)、(54,19)、(54,35) 和 (60,16)。其中只有四个改变接受输出：输入 0、33、42 的候选由分子式不匹配变为匹配并通过接受条件，输入 60 的一个接受结构变成另一个接受结构。没有一个成为 exact。该纠正已同时写入对应实验记录。

第一批 reverse-chain trace 覆盖 6 个 exact 命中、1 个 connectivity-only 和 4 个高 Morgan 相似 miss，配对 replay 均匹配。重新登录失败后，无法本地读取其中的峰级预测、映射候选、projected parent edges 和逐步 logit 改变量。实际发生 raw-candidate 变化的 4 个样本将在新脚本中补追踪，分别为 input index 和 candidate index 的组合 (0,10)、(33,29)、(42,44)、(60,16)。任务设计为 GPU 0 和 GPU 1 并行运行，当前尚未启动。

## 当前主瓶颈判断

**已观测事实**是原始采样的有效率和分子式一致性很低，终点 decode 失败以 Kekulé sanitization 为主。64 张谱图中有 53 张的最佳 Morgan 相似度低于 0.70。针对映射的单因素干预没有增加一个 exact pool hit，且只改变少量原始采样结构。

**当前解释**是固定候选预算下的整分子结构召回与化学可解码性优先级高于继续调节映射权重或修正器强度。低相似度说明仅修复无效性不一定提升 exact recall。逐步 trace 的原子映射和边证据仍待读取，所以尚不能判断无效芳香键是首因还是母体图生成偏差的伴随现象。

**尚未验证**的是约束终点解码能否在不增加每谱 100 个候选、不改变 Base36 权重的条件下同时增加 pool exact 并提高主要 Top-k。现有公式引导单键修复历史实验提高了部分相似度/公式诊断，但 Accuracy@1/5/10 没有上升，因此不重复该方向。

## 最小实验建议

待完成 changed-candidate trace 的人工核对后，若错误集中在末步采样且 Base posterior 对正确键仍有足够概率，可登记一个推理侧小实验。唯一改动是将每个现有反向链的最后独立边类别抽样替换成 valence-consistent 的联合终点抽样。每个反向链仍只产出一个终点图，每谱仍固定 100 个候选，Base36、谱图编码器、Stage-3 control checkpoint、其余反向扩散步骤和排序规则保持不变。若 trace 显示主要误差来自更早步骤或碎片投影，则不启动这一实验，先另拟有证据支持的单因素方案。

- 初筛在相同 64 张验证谱图、seed 43、common random numbers 上配对比较，checkpoint 与输入文件沿用原 Stage-3 screen。reference 只用于推理后的 exact 评估。
- 主要指标为 pool exact 命中数和 Top-1/5/10 的逐谱新增、丢失和净变化。
- 诊断指标为有效率、目标分子式匹配率、连通率、去重后候选数和每谱最佳 Morgan 相似度。
- 成功须增加 pool exact，并且 Top-5/10 配对净变化为正且没有明显丢失原命中。只有化学有效率增加不晋级。失败则停止终点约束解码路线。若命中变化过少或只集中在个例，结论记为不确定并先扩大验证配对样本，而不训练模型。
- 两臂分别运行在 GPU 0 和 GPU 1，记录各卡显存峰值、提交、配置、输入/参考哈希、checkpoint 哈希、seed、日志、逐谱输出和退出状态。远端通过 nohup 或等效 detached launcher 启动。安全中断保留 progress JSONL 和独立输出目录，恢复时先校验 manifest 与进度签名。

由于具体 parent-edge trace 尚未核对，当前不启动训练或上述采样改动。
