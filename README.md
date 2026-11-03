# 基于碎片关系表征的质谱分子图生成

## 摘要

本项目从 MS/MS 峰列表和目标分子式生成候选分子结构。整体由全局谱图编码器、逐峰碎片关系编码器和图扩散去噪器组成。推理接口只接收峰的 m/z、强度和目标分子式；前体离子、碰撞能量、仪器与离子模式等实验字段不作为模型输入。

全局谱图编码器输出全谱向量 g_S 和逐峰向量 h_k。g_S 为母体图扩散提供基础条件；h_k 输入碎片关系编码器。碎片关系编码器为每个峰预测少量局部碎片图、稀疏峰间关系和置信度，再通过 top-k 软映射将局部碎片键证据投影到当前母体原子槽位。扩散去噪器将这些证据用于逐步修正边类别分布，而不是先抽取多个完整图再进行兼容性打分。

```mermaid
flowchart LR
    S[MS/MS 峰列表] --> G[全局谱图编码器]
    F[目标分子式] --> G
    G -->|g_S| D[母体图去噪器：基础边分布]
    G -->|h_k| R[峰间关系 R 与关系消息]
    R --> L[每峰局部碎片图 A_local、π、c、e_k]
    L --> P[稀疏局部到母体映射 P]
    D --> P
    P --> E[聚合母体边证据 E_frag]
    D --> C[逐步边分布修正器]
    E --> C
    C --> Q[修正分布 Q_t]
    Q --> X[离散反向扩散采样]
    X --> D
    T[训练期实验字段与注释] -. 只构造辅助标签 .-> G
    T -. 碎片监督 .-> L
```

## 1. 输入与训练数据边界

### 1.1 推理输入

每个样本包含：

- 目标分子式，例如 C9H4Cl2O2S；
- MS/MS 峰列表，每个峰包含 m/z 和相对强度。

模型不要求前体离子类型、前体 m/z、碰撞能量、仪器类型、离子模式、碎片注释、候选碎片、母体 SMILES 或 atom mapping。分子式被编码为全局编码器的 formula token，也展开为母体重原子类型列表 X，供图扩散和局部碎片映射使用。

图节点词表由本地 NIST20 train/validation/test 分子式元素并集确定，顺序为 C、N、O、S、P、F、Cl、Br、I、B、Si、Se、As、Ag、Au、Co、Cu、Fe、Pt、Sn、V、D，共 22 类。普通氢不建成图节点，而由分子式约束隐式氢；D 表示显式氘节点。分子式 token 保留元素原子序数位置，碎片组成计数向量按上述 22 类再加 H 的顺序排列。

### 1.2 仅训练期使用的字段

训练集可以带有实验条件与碎片注释，它们只用于构造辅助监督标签：

| 数据字段 | 使用位置 | 是否进入推理模型输入 |
| --- | --- | --- |
| precursor_type、precursor_mz、collision_energy、instrument_type、ion_mode | 全局编码器的训练期辅助目标；判断峰间关系标签是否可用；跨碰撞能峰匹配 | 否 |
| candidates[].base_formula | 监督局部碎片的组成向量 | 否 |
| candidates[].ion_formula | 同一谱图内的中性丢失弱标签 | 否 |
| candidates[].mass_error_ppm | 构造候选质量先验和置信度目标 | 否 |
| candidate_occurrences[].atom_indices_original_smiles | 监督碎片成员、来源子图内部键、边界和峰间映射关系 | 否 |
| candidate_occurrences_complete、is_topology_compatible | 折减候选监督权重 | 否 |
| chemical_event_type、graph_edits、candidate_product_smiles、theoretical_mz | 当前数据管线保留，但当前损失未使用 | 否 |

注释缺失的谱图不会因此被删除：第一阶段使用原始 train/validation 谱图；第二阶段没有碎片标签时仍参与扩散图训练，只跳过候选级碎片监督。

## 2. 全局谱图编码器

### 2.1 输入、编码和输出

每个有效峰的输入是连续 m/z 与归一化强度。m/z 使用多频 Fourier 嵌入，强度使用 I、sqrt(I)、log(1+10I) 三个尺度。分子式通过 120 维元素计数向量编码。峰对的绝对 m/z 差只作为注意力关系偏置；由于产物离子电荷与加合状态未知，这个差值不会被直接称作中性丢失。

序列为：

$$
Z_0=[z_{\mathrm{CLS}},z_{\mathrm{formula}},z_1^{\mathrm{peak}},\ldots,z_K^{\mathrm{peak}}]
\in\mathbb{R}^{B\times(K+2)\times d}.
$$

经多层谱图 Transformer 得到：

$$
g_S=Z_{L,0,:}\in\mathbb{R}^{B\times d},\qquad
H_S=Z_{L,2:,:}=\{h_k\}_{k=1}^K\in\mathbb{R}^{B\times K\times d}.
$$

CLS 与峰 token 在注意力中交互，所以 h_k 除了保留本峰 m/z/强度，也含有该谱图的上下文。下游接口仍然区分两种用途：g_S 给扩散去噪骨干提供基础条件；h_k 单独交给碎片关系编码器，关系编码器不拼接 g_S。

### 2.2 训练目标

第一阶段通过 configs/train_global_spectrum_encoder.yaml 配置，读取传统 train.json 与 validation.json，不读取注释文件、SDF 或母体结构。每个分子组的全部有效 MS2 谱图都会在 epoch 中遍历；同分子的谱图按成对视图分批进入显存，不要求把该分子的所有谱图同时塞进一个 batch。单谱图分子使用强度扰动形成第二视图。训练目标包括：

$$
\mathcal L_{\mathrm{stage1}} =
\mathcal L_{\mathrm{global}}
+\lambda_{\mathrm{aug}}\mathcal L_{\mathrm{peak\_aug}}
+\lambda_{\mathrm{cross}}\mathcal L_{\mathrm{peak\_cross}}
+\lambda_{\mathrm{mask}}\mathcal L_{\mathrm{mask}}
+\lambda_{\mathrm{meta}}\mathcal L_{\mathrm{metadata}}.
$$

- L_global：同一分子不同谱图作为正例的对比学习；不同结构作为批内负例。
- L_peak_aug：原谱与增强谱的有效峰表示做双向对比一致性。
- L_peak_cross：在同一前体/仪器/离子模式下，对不同碰撞能谱图中的互为最近邻峰进行质量容差匹配。
- L_mask：随机屏蔽峰后预测整数 m/z 区间和变换后的强度。
- L_metadata：由 g_S 辅助预测仪器、离子模式、加合物类别、能量向量和前体向量。字段只作为训练目标，不作为编码器的输入，因此推理不依赖实验元数据。

第一阶段的完整参数见 configs/train_global_spectrum_encoder.yaml。检查点包含 encoder_state_dict，可由扩散模型通过 --global-spectrum-encoder-checkpoint 加载。扩散训练时编码器主干继续参与训练；对比投影、遮峰重构和 metadata 辅助头被冻结，因为这些头不在第二阶段的目标中。

运行命令：

    python -m src.train_global_spectrum_encoder --config configs/train_global_spectrum_encoder.yaml

如需小规模流程检查，可通过 --max-train-groups、--max-val-groups、--max-steps-per-epoch 和 --epochs 限制样本与步数。正式实验应使用固定的 train/validation split，测试集只用于最终评估。

## 3. 碎片关系编码器

### 3.1 输入边界与张量

FragmentRelationEncoder 直接接收：

- 全局编码器的逐峰表示 H_S；
- 分子式展开的母体重原子类型 X；
- 峰掩码与母体原子掩码；
- 由分子式得到的元素计数上界。

它不直接读取原始 m/z、强度、g_S、实验条件、候选碎片或母体连接图。峰的信息已经由 h_k 编码；X 只描述“有哪些原子”，不透露这些原子的真实连接方式。训练时真实母体图只用于构造监督标签。

每个峰有 J 个潜在槽位，每个槽位包含 L 个局部原子位置。默认 J=4、L=16。槽位不是注释器候选的排名；它们是模型学习的少量局部解释。主要张量为：

| 张量 | 含义 | 默认形状（省略 batch 维） |
| --- | --- | --- |
| V_ksl | 局部节点隐表示 | K × J × L × d |
| T_ksla | 局部节点的原子类别分布 | K × J × L × 22 |
| q_ksl | 局部节点是否属于碎片的概率 | K × J × L |
| B_kslmr | 局部节点对的键类别概率 | K × J × L × L × d_E |
| b_ksl | 局部节点位于碎片切边处的概率 | K × J × L |
| π_ks | 峰 k 对各潜在槽位的归一化后验 | K × J |
| c_ks | 槽位监督可靠度 | K × J |
| e_k | 由槽位后验与可靠度加权的逐峰压缩证据 | K × d |
| R_klr | 峰间关系概率 | K × K × 5 |

键类别顺序为无键、单键、双键、三键、芳香键。局部键矩阵是每个槽位自己的 L×L 矩阵，并非每个候选都复制一份母体 N×N 矩阵。局部节点经过一次基于预测键的消息传递后再计算键分布，使局部节点表征能够利用碎片内部拓扑。碎片组成向量为 23 维，顺序是上述 22 个节点类别加 H。

逐峰证据由局部节点池化得到，再按槽位后验与置信度汇总：e_k = sum_s π_ks c_ks Pool(V_ks)。映射时将 e_k 回注到对应局部节点表征，随后聚合成母体节点证据，供边分布修正器读取。

### 3.2 槽位后验与置信度

π_ks 和 c_ks 不是同一个量：

$$
\pi_{ks}=\operatorname{softmax}_s(a_{ks}),\qquad
c_{ks}=\operatorname{sigmoid}(u_{ks}/\tau_c).
$$

π 表示同一峰的多个局部解释之间如何分配相对概率，满足 sum_s π_ks=1。c 表示该槽位对应的候选监督有多可靠，不在槽位之间归一化。质量误差、候选完整性和拓扑兼容性共同形成训练期质量权重；候选 mapping 和槽位通过边缘化进入损失，而非固定挑选单一候选。推理时没有候选注释，模型直接预测 π 和 c。

### 3.3 峰间关系矩阵 R

关系头为每一对峰产生五种有向/无向关系概率：

1. 共享子结构；
2. 左峰候选包含右峰候选；
3. 右峰候选包含左峰候选；
4. 左峰到右峰的中性丢失；
5. 右峰到左峰的中性丢失。

共享子结构对称；包含和中性丢失保留方向。关系概率 R 以 K×K×5 张量监督；消息传递时，每个峰和每种关系只保留概率最高的 relation_neighbors 个邻居（默认 8），形成稀疏消息图，再用关系类型专属的 value 映射聚合邻峰消息，得到关系增强后的逐峰表示。因此，完整 R 只用于监督，稀疏 top-k 邻接用于编码，不会让消息传递随所有峰对完整展开。

训练期中，共享/包含关系由候选 mapping 的母体原子集合计算；中性丢失使用 ion_formula 的元素计数差。只有两个峰都存在可比较 ion_formula，且当前谱图 precursor_type 与 ion_mode 可用时，才把中性丢失通道作为已知标签；这些实验字段只控制标签是否可信，不进入模型前向。无法判断的关系通道按缺失标签处理，不制造负例。

## 4. 局部碎片映射与边分布修正

### 4.1 局部到母体的稀疏映射

每个扩散步，去噪骨干根据当前带噪母体边图输出节点隐状态 v_i。映射头使用局部节点 V_ksl、母体节点 v_i 和原子类型兼容度计算分数：

$$
s_{ksli}=
\frac{(W_qV_{ksl})^\top(W_pv_i)}{\sqrt d}
+\log\left(\sum_a T_{ksla}X_{ia}\right).
$$

每个局部节点只保留 mapping_topk 个母体节点候选（默认 4），在这些候选内归一化为稀疏软映射 P_ksli。映射结合当前图去噪状态，因此每个反向步会重新估计 P；但原始谱图编码结果 g_S、h_k、局部碎片图和 R 在整条采样链中只编码一次。

映射后将局部边证据、节点证据、成员概率和边界概率聚合。局部键分布按两个端点的映射权重投影到一份共享的母体边证据张量：

$$
E^{\mathrm{frag}}\in\mathbb{R}^{B\times N\times N\times d_E},\qquad
W^{\mathrm{support}}\in\mathbb{R}^{B\times N\times N\times1}.
$$

投影按峰分块执行（projection_peak_chunk 默认 8），只为有限个局部边和 top-k 映射累加；不会为每个峰/槽位/注释候选保存完整母体矩阵。映射是软近似，多个局部节点可能竞争同一母体节点，不能把它解释为已经确定的原子编号。

单个槽位的核心映射可写成稀疏矩阵乘法。令 P_ks∈[0,1]^(L×N) 为局部节点到母体原子映射，A_ks^(r)∈[0,1]^(L×L) 为局部键型 r 的概率矩阵，则该键型的母体边证据近似为：

$$
E_{ks}^{(r)} = P_{ks}^{\top} A_{ks}^{(r)} P_{ks},\qquad
E_{ij}^{(r)} = \sum_{l,m}P_{ksli}A_{kslm}^{(r)}P_{ksmj}.
$$

实现不构造每个 k、s 各自的稠密 N×N 结果，而是仅遍历保留的局部边和 top-k 映射组合，把贡献累加进共享的 E_frag 与 support 张量。这就是局部矩阵能复用、并将存储从每候选 N² 降到局部 L² 加稀疏映射的原因。

### 4.2 每个扩散步修正键类别分布

图去噪骨干输出基础边类别分布 P_base。边修正器对每个母体原子对读取：基础边对数概率、投影局部键分布与支持强度、两端母体节点状态、两端聚合碎片节点证据、边界特征和扩散时间，预测一组可学习的结构化修正量 Δ_ij。随后计算：

$$
Q_t(i,j)=\operatorname{softmax}\left(
\log P_{\mathrm{base}}(i,j)
+\lambda(t)\Delta_{ij}
-\eta V_{ij}
\right),
\qquad \lambda(t)=\lambda_0(1-t)^\gamma.
$$

t 从 1 反向走向 0，因此早期修正较弱，后期逐步增强。V_ij 是通过若干轮迭代计算的软超价惩罚，使预期键价不要超过由 X 推导的元素最大价。修正后的 Q_t 经过对称化和有效原子对掩码后，直接提供给离散扩散反向后验。采样过程不再从多个完整提案中按碎片兼容分数重采样。

边界概率表示局部碎片节点是否邻接母体子图外部的真实键。切边表示“碎片与母体之间可能存在连接”，不表示对应母体边必定为无键；去噪器将边界与成员关系作为边修正器的上下文特征学习其影响。

## 5. 监督损失与注释数据

数据集从注释文件和 original_record 构造训练样本。母体图从 original_record.smiles 与 formula 经 RDKit 构造；每条谱图的峰优先读取 peak_annotations 中的 mz、normalized_intensity 和 peak_index，缺少有效注释峰时回退到原始峰列表。候选及映射作为 CPU 侧稀疏监督标签保留。

每个候选-映射对应的质量权重为：

$$
w_{\mathrm{mass}}=
\exp\left[-\frac12\left(\frac{|\Delta_{\mathrm{ppm}}|}{\sigma_{\mathrm{ppm}}}\right)^2\right].
$$

默认 sigma_ppm=10。复合策略还对不完整候选乘 0.7、拓扑不兼容候选乘 0.25，并按 occurrence 数折减。每峰最多保留 16 个候选、每候选最多保留 16 个 mapping；配置见 configs/dataset/fegdif.yaml。

碎片关系损失包含：

- **成员监督：**用 atom_indices_original_smiles 对局部节点在映射母体上的成员概率做 BCE。
- **局部图结构监督：**将预测局部边经稀疏映射与真实母体来源子图边比较，用键类别交叉熵监督。
- **碎片描述监督：**监督原子类别比例、键类别比例、度分布、环秩和规模。
- **组成监督：**以 base_formula 监督碎片元素计数。
- **边界监督：**真实映射原子若在母体图上连接到碎片集合外部，则作为切边节点标签。
- **置信度监督：**用候选 ppm 质量、完整性和拓扑兼容性形成软目标。
- **峰间关系监督：**由映射集合构造共享/包含标签；已知离子式差时监督中性丢失关系。

候选、mapping 与槽位的关系通过带质量先验的 log-sum-exp 边缘化，不强制某个注释枚举候选是唯一真值。每个已标注峰对最多采样 relation_pair_limit 个 mapping 组合（默认 64）。没有候选注释的峰不作为负例；没有碎片注释的整条谱图仍参与扩散边损失。

第二阶段总目标为：

$$
\mathcal L_{\mathrm{stage2}}=
\mathcal L_{\mathrm{diffusion}}+
\mathcal L_{\mathrm{fragment\_relation}}.
$$

L_diffusion 在有效母体原子对上最大化真实键类别的修正后分布 Q_t。L_fragment_relation 训练局部图、映射与 R。其组成权重见 configs/model/model_default.yaml。

## 6. 训练与推理流程

### 6.1 编码器训练

    python -m src.train_global_spectrum_encoder --config configs/train_global_spectrum_encoder.yaml

配置读取 train_file 和 validation_file。所有有效谱图均进入第一阶段；同分子谱图按配对视图轮转，不会只抽取某分子的固定两条谱图训练。best.pt/latest.pt 保存 encoder_state_dict、优化器和训练状态。

### 6.2 扩散训练

扩散训练使用注释输出生成带母体图标签的样本。可从第一阶段检查点初始化谱图编码器：

    python -m src.train --config configs/config.yaml --global-spectrum-encoder-checkpoint checkpoints/global_spectrum_encoder/best.pt

候选注释缺失时样本仍保留；碎片损失自动跳过，仅保留扩散图监督。训练时通过 atom permutation 同步打乱母体节点、真实边和 mapping 索引，避免模型依赖 SMILES 原子顺序。

### 6.3 推理

    python -m src.sample --config configs/config.yaml --checkpoint checkpoints/model/best.pt --samples data/test.json --samples-per-input 10

每条谱图只输入分子式和峰列表。模型先编码一次得到 g_S、h_k、局部碎片图与 R；反向扩散初始化边图后，从 t=T 逐步到 1。每步重新计算当前母体图的节点状态和稀疏映射，修正边类别分布，再从离散反向后验直接抽取下一图。最后把边图转为 RDKit 分子，检查分子式、规范化 SMILES、去重并按扩散拟合分数排序。

guidance=none 或消融 no_fragment_correction 会关闭边分布修正；其它消融名称及结构见 configs/model/model_default.yaml 与 src/models/diffusion_model.py。

## 7. 消融与评价

当前实现支持以下对照：

| 模式 | 移除内容 |
| --- | --- |
| full | 完整模型 |
| global_only | 只使用全谱基础条件 |
| no_fragment_supervision | 保留碎片分支，但不使用碎片标签损失 |
| no_peak_relations | 不用 R 消息与关系监督 |
| no_fragment_mapping | 不把局部碎片图映射到母体 |
| no_fragment_correction | 保留证据编码，不用其修正扩散边分布 |

结构生成报告指标为 Accuracy@1/5/10、MCES@1/5/10、Tanimoto@1/5/10、Morgan Tanimoto@1/5/10、FGSim、Inference Time、MRR@10 和 Formula Consistency。第一阶段的全谱检索、同分子式检索、跨能量峰匹配及遮峰质量恢复指标应单独报告，不与结构生成指标混在一起。

## 8. 代码入口与注意事项

- src/models/global_spectrum_encoder.py：峰/分子式编码与 g_S、h_k 输出。
- src/train_global_spectrum_encoder.py：第一阶段对比、遮峰、跨能量与实验元数据辅助训练。
- src/datasets/spectra_dataset.py：原始 NIST20 train/validation 数据读取与分子谱图配对。
- src/models/fragment_relation_encoder.py：局部碎片图、稀疏 R、软映射、投影证据和碎片监督损失。
- src/models/diffusion_model.py：基础图去噪与逐步边分布修正。
- src/datasets/fegdif_dataset.py：注释训练样本和稀疏监督标签构造。
- src/train.py：扩散训练入口。
- src/sample.py：只依赖分子式和峰列表的图生成入口。

当前 top-k 映射和潜在局部图都是连续软表示，属于可训练的结构化近似，不等价于确定的碎片 SMILES 或唯一原子映射。实验条件辅助头、候选质量先验和 neutral-loss 标签只在训练时发挥作用。所有性能结论仍需在固定划分上实际训练与评测；本文档描述的是当前代码实现，不代表已获得实验结果。
