# 基于谱图条件与局部碎片证据的分子图离散扩散生成

给定串联质谱峰列表及目标分子式，模型推断满足元素组成约束的分子连接图。目标分子式确定图的原子类别与数量；离散扩散过程仅生成原子对的化学键类别。方法先在完整 train split 上预训练并独立保存谱图编码器，再用固定三分之一 train 子集训练基础图去噪器，最后冻结基础图去噪器，训练碎片证据预测器与级联键修正器。推理时，在每个反向扩散步将局部碎片证据投影到当前母体图，对键类别分布进行修正。

## 当前项目状态、默认配置与目录约定

### 1. 四模块整体架构与当前版本
项目采用**无外部指纹预测器（无 MIST）**的纯内生四模块解耦框架，在 `NIST20_third_subset`（`28,842` train / `876` val / `885` test）上基于统一 2D **`InChIKey-14`** 口径评测：
1. **Module 1（Base Diffusion）**：离散图扩散基础主干（当前锁定 `Base36_v1`：`checkpoints/decoders/base36/checkpoint_epoch36.pt`；基础全流程训练入口已重命名为 `src.train_base_diffusion`）。
2. **Module 2（Hierarchical Structural Conditioning，Stage 2 + Stage 3A）**：
   - `Stage 2`（`configs/stage2_fragment_pretrain.yaml`）：冻结 Base，训练 `FragmentRelationEncoder`（峰对关系 + 4 槽局部碎片图 + 峰存在概率）。
   - `Stage 3A`（`configs/stage3a_fragment_backbone_adapt.yaml`，当前 **`v4`** 正在双卡 A800 训练）：在全局流 $g_S$ 加入零初始化 **8 维 `GlobalTopologyHead`**（环数、芳香键/原子、多环标记、杂芳原子、多重键、平均度），在逐峰流 $h_k$ 加入 **6 维物理峰摘要** + Top-12 时间门控 Adapter，并以全速 LoRA（`lr=2e-4`）+ 顶层 2 层 `GraphTransformer` 微调（`2e-5`）将骨架与碎片条件注入去噪器。
3. **Module 3（Top-K Purified Projection & Low-Noise Edge Corrector，Stage 3B）**：`configs/stage3b_projection_corrector.yaml`，在 `map_to_parent` 中仅保留 `Top-12` 高置信度峰过滤噪声峰，解冻对齐头（`local_query / parent_key / dustbin_head`），并在低噪窗口 $t \le 250$ 训练关系边修正器与可信度门控。
4. **Module 4（Spectrum–Graph Reranker）**：`src/reranker/apply_static_reranker.py`，基于候选频次、模型自拟合分、拟合稳定性、碎片支持度、补抽次数与修边次数做轻量重排。

### 2. 仓库目录结构与默认配置
- `src/`：核心训练与采样入口（`train.py`、`train_base_diffusion.py`、`sample.py`、`pretrain_nist20_encoder.py`），子目录 `src/models/`（模型定义）、`src/audit/`（各类诊断审计脚本）、`src/reranker/`（候选重排器）。
- `configs/`：`config.yaml`（默认聚合配置）以及分阶段独立配置单 `stage2_fragment_pretrain.yaml`、`stage3a_fragment_backbone_adapt.yaml`、`stage3b_projection_corrector.yaml`、`stage4_joint_finetune.yaml`。
- `data/`：`Raw data/` 与 `Processed data/NIST20_third_subset/`（`raw_data/` 存基础输入，`annotation_data/` 存碎片注释与评测参考）。
- `checkpoints/`：`encoders/pretrained_rebuild_batch512/best.pt`（共享预训练编码器）、`decoders/base36/`（锁定 `Base36_v1`）、`decoders/fragments/`（各阶段碎片/级联权重）。
- `experiment_records/`：正式实验记录（如 [record_v3_test885_ik14.md](experiment_records/record_v3_test885_ik14.md)、[experiment_history.md](experiment_records/experiment_history.md)）、运行脚本 `scripts/` 与历史归档 `archive/`。
- `test/`：全项目单元测试套件。

推理默认每张谱图生成 100 个候选、末步最多尝试 32 次、要求单连通、额外成键偏置为 0，并默认开启芳香键与单键分子式引导修复（评测同时记录修边前后对照指标）。主流程包括谱图编码器预训练、图生成训练、扩散采样和统一评测；数据与方法的数学定义见下方各节。
## 1. 任务输入、输出与符号

**推理输入**：一张 MS/MS 谱图 $S=\{(m_k,I_k)\}_{k=1}^{K}$ 与已知目标分子式 $F$。$m_k$ 是第 $k$ 个峰的质荷比，$I_k$ 是归一化强度，$K\leq64$。分子式给出元素清单；输入不包含真实分子图、碎片注释或原子映射。

**推理输出**：模型内部生成母体分子图 $G_0=(X,E_0)$，推理文件输出其解码后的规范化 SMILES、校验结果、排序分数及评估指标；默认不逐候选保存完整键张量。$X\in\{0,1\}^{N\times22}$ 是由 $F$ 固定的显式原子类别矩阵；$E_0\in\{0,1\}^{N\times N\times5}$ 是要生成的对称键张量，最后一维依次表示无键、单键、双键、三键和芳香键。普通氢作为隐式氢，氘 D 是显式原子类别。生成后检查化学合法性和完整分子式（包括隐式氢）；连通性另作评估，不保证每张采样图都连通。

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

每条采样链先用谱图与分子式计算全谱表示和逐峰表示，并由分子式固定母体原子类别。碎片分支用逐峰表示预测峰关系和局部碎片假设。随后从边先验初始化当前母体图；每个反向扩散步都运行图去噪器，并按当前节点状态将局部碎片软映射到母体原子对，修正干净键分布后经离散反向后验采样得到下一步边图。逐峰表示还可通过交叉注意力直接进入去噪器；该通路在当前默认 Base36 模型中开启，在基础通用配置中可单独控制。最后将生成的原子与键类别解码为分子，执行化学、分子式与连通性检查，并对候选去重和排序。

| 模块 | 输入 | 输出 | 运行时机 |
| --- | --- | --- | --- |
| 谱图编码器 | $S,F$ 与峰掩码 | 全谱 $g_S$、逐峰 $H=\{h_k\}$ | 每条采样链一次 |
| 碎片证据预测器 | $H$、峰掩码及由 $F$ 得到的元素信息 | 峰对关系 $R$、局部图假设、解释权重和置信度 | 每条采样链一次 |
| 图去噪器 | $X,E_t,t,g_S$；启用逐峰交叉注意力时还接收 $H=\{h_k\}$ | 母体节点状态与基础干净键分布 $P_{\rm base}^{(t)}$ | 每个反向步 |
| 证据映射与修正器 | 局部图、母体节点状态、$X$、$P_{\rm base}^{(t)}$ | 修正后的干净键分布 $q^{(t)}$ | 每个反向步 |
| 反向采样器 | $E_t,q^{(t)}$ 与已知转移矩阵 | 下一步边图 $E_{t-1}$ | 每个反向步 |
| 解码与评估 | $X,E_0$；参考结构仅供生成后评估 | 候选 SMILES、合法性、分子式与结构指标 | 采样结束后 |

“局部碎片”是模型从谱峰提出的结构假设，不是推理时已知的真实碎片图。模型先预测基础键分布；Base36 还让图去噪器通过零门控逐峰交叉注意力读取峰级表示。模型再利用局部碎片假设在当前母体图上修正基础预测；修正结果仍是对干净图 $E_0$ 的预测，须经反向后验才能采样 $E_{t-1}$。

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

其中 $u$ 是训练进度占总 epoch 的比例；前三项逐峰目标在前 10% 训练进度逐渐升权。实验字段只作训练标签，不进入编码器的推理输入。基础去噪训练初期冻结谱图编码器；Base36 在后段联合微调编码器与去噪器。训练碎片级联时，基础模型保持冻结。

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

**输入**：固定原子类别 $X$、当前边图 $E_t$、时间 $t$、全谱向量 $g_S$，可选的逐峰表示 $H$，以及第 4 节一次性预测的局部碎片证据。Base36 开启逐峰交叉注意力；通用配置是否启用该通路由模型设置决定。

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

模型还把局部槽位的存在概率与边界概率投影成母体节点成员、边界和隐藏证据。

对局部边 $(u,v)$ 投向母体边 $(i,j)$ 的权重为

$$
w_{ksuvij}^{(t)}=m_k\pi_{ks}c_{ks}p^{\rm on}_{ksu}p^{\rm on}_{ksv}P_{ksui}^{(t)}P_{ksvj}^{(t)}\mathbf1[i\ne j].
$$

这里 $m_k\in\{0,1\}$ 是有效峰掩码；填充峰的 $m_k=0$，对边支持、节点证据、成员关系与边界投影均无贡献。$\pi_{ks}c_{ks}$ 控制整个解释的贡献，也用于节点证据、成员及边界的汇总；$p^{\rm on}_{ksu}p^{\rm on}_{ksv}$ 要求局部边两端确实存在，$P_{ksui}^{(t)}P_{ksvj}^{(t)}$ 衡量两端同时落在母体位置 $(i,j)$ 的程度，指示函数排除母体自环。这个权重不是键类别概率；具体键类别仍由 $A_{ksuvr}$ 决定。

令 $\mathcal E_{ks}$ 为选中的无向局部边集合，每条边只记录一次。投影器只累计正键类别 $r=1,\ldots,4$；同一局部边两端映射到 $(i,j)$ 或 $(j,i)$ 都支持该母体无向边，因此定义

$$
\widetilde w_{ksuvij}^{(t)}=w_{ksuvij}^{(t)}+w_{ksuvji}^{(t)}.
$$

正反方向使用相同的证据质量，交换的是母体端点，不能仅交换 top-k 候选列表的排列。于是

$$
C_{ij}^{(t)}=\sum_{k,s,(u,v)\in\mathcal E_{ks}}\widetilde w_{ksuvij}^{(t)}\sum_{r=1}^{4}A_{ksuvr},\qquad
D_{ijr}^{(t)}=\frac{\sum_{k,s,(u,v)\in\mathcal E_{ks}}\widetilde w_{ksuvij}^{(t)}A_{ksuvr}}{\max(C_{ij}^{(t)},10^{-6})}\quad(r>0),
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

有效边仍强制对称，无效位置和自环仍设为无键。Base36 默认启用基础分布的可微价态投影，级联训练与采样均先计算相同的投影基础分布，再在其对数概率上加修正；因此上式在此设置下以投影后的基础分布代替 $P_{\rm base}$，而修正器输入仍保留原始基础头的对数概率。级联修正后的额外价态投影默认关闭。最终生成图接受 RDKit 化学合法性、分子式与连通性检查。此处 $q^{(t)}$ 是修正后的**干净图预测分布**；$Q^t$ 是前向噪声转移矩阵，两者不要混淆。

## 6. 分阶段训练目标

### 全项目分阶段解耦训练流程总览

项目整体训练按以下**四模块解耦流程**依次推进（与 `src/train.py` 的 `--training-stage` 及 `configs/stage*.yaml` 一一对应）：

| 阶段 / 模块 | 训练内容与配置入口 | 冻结模块 | 可训练模块 | 核心目标 |
|---|---|---|---|---|
| **Module 1（Stage 1）** | **谱图编码器与 Base36 基础扩散**<br>（`src.pretrain_nist20_encoder` → `src.train_base_diffusion`） | 编码器预训练后，Base36 初期冻结编码器、末段 `joint36` 联合微调 | `GlobalSpectrumEncoder` → `Base36` 图扩散去噪器 | 学习全谱/逐峰表征与基础分子图扩散生成（锁定 `Base36_v1`：`checkpoint_epoch36.pt`） |
| **Module 2A（Stage 2）** | **碎片分支预训练**<br>（`configs/stage2_fragment_pretrain.yaml`，`fragment_pretrain`） | Base36、修正器、`peak_time_gate` | `FragmentRelationEncoder` + `Encoder LoRA` | 专注优化峰间关系、4 槽局部碎片图、元素组成、峰存在概率与映射 |
| **Module 2B（Stage 3A）** | **层次化结构条件注入（拓扑 + 峰摘要 Adapter）**<br>（`configs/stage3a_fragment_backbone_adapt.yaml`，`backbone_adapt`） | `FragmentRelationEncoder`（`no_grad`）、修正器 | `GlobalTopologyHead`（8 维 `g_S` 残差）、`FragmentBackboneAdapter`（6 维峰摘要 + Top-12）、全速 LoRA（`2e-4`）+ 顶层 2 层 `GraphTransformer`（`2e-5`） | `L_base + 0.2 * L_global_topology`，强化高/中噪声步的骨架与环系拓扑生成 |
| **Module 3（Stage 3B）** | **Top-K 纯化投影与低噪边修正器**<br>（`configs/stage3b_projection_corrector.yaml`，`corrector_train`） | Base、编码器、`GlobalTopologyHead`、Adapter、局部碎片解码主体 | 投影对齐头（`local_query / parent_key / dustbin_head`）、关系边修正器、`correction_trust_gate` | 在 Top-12 高置信度峰投影与低噪窗 $t \le 250$ 内精准修边（`L_diff + focus + 0.02 * no_harm`） |
| **Module 4（后处理）** | **轻量候选重排器**<br>（`src/reranker/apply_static_reranker.py`） | 全模型冻结 | 验证集调优静态特征权重 | 融合候选频次、自拟合分、稳定性、碎片支持度与修边代价提升 Top-1/5/10 |

### 历史最佳 Base36 复现入口

先单独预训练共享编码器，再从 Base24 开始训练逐峰注意力：该冻结运行到总第 33 轮，并保留第 30 轮 checkpoint；从第 30 轮分支冻结续到第 32 轮，再联合微调到第 36 轮。两张 GPU 时，编码器使用每卡 64、累积 4 次（有效 batch 512）；decoder launcher 自动使用每卡 batch 16（有效 batch 32）。输出根目录由调用者传入，不在代码中固定到某个实验路径。若中断，可使用相同参数重跑 launcher，它会根据清单和阶段 checkpoint 续接；输入、GPU 数或代码版本改变时会拒绝复用该输出目录。

```bash
python -m src.pretrain_nist20_encoder --gpus 0 1 --batch-size 64 --effective-batch-size 512 --output-dir "$PRETRAINED_ENCODER_DIR"
python -m src.train_base_diffusion --gpus 0 1 --encoder-checkpoint "$PRETRAINED_ENCODER_DIR/best.pt" --train-data "$NIST20_THIRD_TRAIN_JSON" --val-data "$NIST20_THIRD_VALIDATION_JSON" --output-dir "$BASE36_EXPERIMENT_DIR"
```

`src.train_global_spectrum_encoder` 是底层训练引擎；正常预训练使用 `src.pretrain_nist20_encoder` 包装器，以便固定全量输入、有效 batch、早停和来源 manifest。通用 `src.experiment_nist20` 只消费共享预训练编码器，不会在某个 decoder 实验目录里悄悄另训一份。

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

$A_{ksuv,r}$ 是局部槽位对的五类预测概率。实现对未归一化分数直接计算数值稳定的交叉熵。分类损失覆盖所有匹配槽位对，正键和无键在两类都存在时分别取平均；权重 $\alpha$ 是固定超参数，**不由预测的成键概率决定**。候选质量先验及下文的候选边缘化共同处理碎片注释中的多解性。

候选质量先验首先给候选 $\xi$ 一个未归一化权重

$$
\kappa_\xi=\exp\!\left[-\tfrac12\left(\frac{|\Delta_{\rm ppm,\xi}|}{\sigma_{\rm ppm}}\right)^2\right]
\frac{\rho_{\rm complete,\xi}\rho_{\rm topology,\xi}}{\sqrt{\max(M_\xi,1)}},
\qquad \sigma_{\rm ppm}=10.
$$

$\Delta_{\rm ppm,\xi}$ 是候选质量相对观测峰的 ppm 误差，$M_\xi$ 是该候选在输入注释中的原子映射总数。不完整候选的 $\rho_{\rm complete}=0.7$，拓扑不相容候选的 $\rho_{\rm topology}=0.25$，其余情况取 1。误差缺失或过大时使用有限的低权重，最终权重有数值下界。训练损失对每个候选最多均匀抽取 4 个源映射；记实际选中数为 $\widehat M_\xi$。每个有效选中映射分得 $\kappa_\xi/\widehat M_\xi$，再在同峰全部有效候选映射上归一化，得到 $p_k(\xi,\zeta)$。因此 $1/\sqrt{M_\xi}$ 是候选质量权重的一部分，而 $1/\widehat M_\xi$ 在该候选的选中映射间分配权重；若部分映射无效，其份额也随全局归一化处理。

上述完整性因子表示候选出现位置的搜索是否完整，不表示碎片结构已被实验验证；候选质量权重是启发式先验，而非真实碎片的后验概率。来源子图、局部反应产物与前体解释也不能混为同一种已验证结构。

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

cascade_masked 将碎片证据全部置零，只训练修正器；cascade_unsupervised 输入模型预测的碎片证据，但仅优化 $L_{\rm corr}$；cascade_supervised 同时优化上式。局部原子/键、映射和置信度通过 $L_{\rm frag}$ 学习，也会通过影响 $q^{(t)}$ 接收 $L_{\rm corr}$ 的梯度。级联模型使用同一冻结基础模型，修正器输出层初始化为零，因此初始 $q=P_{\rm base}$。不同实验是否使用验证集，以对应实验记录为准；测试集结果用于最终报告和内部比较。

可选的投影辅助监督在级联训练时，以真实母体图监督投影证据给出的边存在概率及条件键类型。边存在损失平衡正负边，键类型损失只作用于具有投影支持的真实键。对缺少投影支持的原子对，可以作为负例，也可以视作未标注；这一选择改变训练监督范围。该辅助目标默认关闭。开启后只改变训练信号，推理仍由模型逐扩散步生成候选，不会在生成后修图。

令 $M_{uv}=1$ 表示母体原子对进入边存在监督。all_pairs 模式只要求原子对有效；projected_pairs 模式还要求模型当前预测的 $\mathrm{edge\_support}_{uv}>10^{-6}$；annotation_pairs 模式要求两个原子属于同一训练候选碎片的至少一个已监督原子映射。annotation_pairs 中，同一映射碎片内的原子对具有完整键标签，跨碎片及未映射原子对仍视为未标注，避免把候选未覆盖误当成无键负例。投影边存在概率为 $p^{\rm proj}_{uv}=\min(1-10^{-6},1-\exp[-(\max(\mathrm{edge\_support}_{uv},0)+10^{-6})])$，其中 $10^{-6}$ 是数值稳定项。$y_{uv}=1$ 表示真实母体边存在。令 $L_{\rm proj-pres}^{M}$ 为仅在 $M_{uv}=1$ 的原子对上计算、按正负边平衡的 BCE，$L_{\rm proj-type}^{M}$ 为有投影支持的真实母体边上的条件键类型交叉熵，则级联训练的总目标是

$$
L_{\rm total}=L_{\rm corr}+\eta\left(L_{\rm frag}+\lambda_{\rm pres}L_{\rm proj-pres}^{M}+\lambda_{\rm type}L_{\rm proj-type}^{M}\right),
\qquad \eta=\texttt{cascade\_fragment\_weight}.
$$

投影辅助监督是可选训练目标；关闭时，总目标退化为基础级联公式。annotation_pairs 的映射和覆盖掩码只存在于训练损失中；推理不读取训练注释或尚未生成的覆盖率，因此不会把测试参考结构信息送入模型。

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

最终的分子解码器接收原子类别矩阵 $X$ 和采样所得的 one-hot 键张量 $E_0$：第 $i$ 行 $X_i$ 指定第 $i$ 个原子的元素，$E_{0,ij,:}$ 指定第 $i,j$ 个原子的键类型。解码器按这些离散标签构造化学图，检查化学有效性，并转换成规范化 SMILES。由于当前原子类别不区分芳香氮的两种质子化形式，解码器对相邻芳香氮枚举可行的氢赋值，并用输入分子式选择；此操作不修改原子或键的预测类别，但不能解决形式电荷等未编码属性。每个生成候选先解码原始扩散图；若其分子式不匹配，再从同一最终边分布最多补抽 31 张图，优先选分子式正确的合法图，否则保留第一个合法图。默认每谱图生成 100 个候选，每个候选末步最多尝试 32 次（至多补抽 31 次）。配对消融保持相同预算；跨方法主表将生成预算作为方法配置差异如实列出，统一评测各方法最终输出的前 10 名。结果同时记录补抽前后的有效性和分子式匹配指标；补抽后指标属于固定额外采样预算，不能与旧 pilot 的单次结果直接比较。无效分子或分子式不匹配者不进入候选列表；其余候选按规范化 SMILES 去重。

排序分数来自对**补抽前**的最终采样图 $E_0^{\rm init}$ 再运行一次 $\tau=0$ 去噪所得到的分布 $q^{(0)}(E_0^{\rm init})$。同一输入的补抽候选也在这一次分布下打分；实现不会对每个补抽图重新去噪。对最终选中的图 $E_0^{\rm chosen}$，平均对数概率为：

$$
\operatorname{fit}(E_0^{\rm chosen}\mid E_0^{\rm init})=\frac{1}{|\mathcal P|}\sum_{(i,j)\in\mathcal P}\log q_{ij,E_{0,\rm chosen}^{ij}}^{(0)}(E_0^{\rm init}).
$$

在同一输入的采样结果内对该分数做标准化后排序。它是**模型对生成图的自拟合分数**，不是观测谱图与理论碎裂谱的独立相似度，也不是校准过的分子概率。当前实现没有生成后前向碎裂一致性重排。测试参考结构只用于生成完成后的指标计算，不参与输入、去噪或排序。

## 8. 方法适用范围

此框架将分子式视为已知条件，因此只解决固定元素组成下的分子连接预测；普通氢由化学价态和分子解码过程隐式处理。当前原子与键类别不编码原子手性或双键顺反，解码器也不预测立体构型；完整 InChIKey 精确匹配仍区分立体异构体。局部碎片图、峰关系与局部原子映射都是从谱图推断的潜变量，其概率不等于实验确认的唯一碎裂路径。峰间质量差用于表示观测关联；只有注释条件充分时，特定中性丢失关系才作为监督标签。

生成候选的有效性检查包括分子图能否化学解码，以及生成分子式是否与目标分子式一致。候选排序采用最终图在模型下的自拟合分数；框架当前没有独立的生成后理论碎裂谱匹配模型。因此，局部碎片证据的作用发生在反向扩散过程中，而非候选生成完毕后的二次碎裂一致性重排。

方法是否改善结构恢复率、相似度或分子式一致率，仍需在固定分子级训练、验证和测试划分上报告实测结果。验证集用于模型选择；测试参考结构只用于最终评估，不参与谱图编码、图去噪或候选排序。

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


## 实验记录与统一评测

由于 2D 图扩散不建模立体手性，全项目主表统一采用 **2D 连接层 `InChIKey-14`** 作为 Top-k 精确匹配主口径（同时记录完整 27 位 `InChIKey-27` 供对照）。所有 885 张测试谱图均计入分母，空候选不剔除；跨方法主表比较使用 `baseline/src/reproduction/evaluate_predictions.py` 统一评测最终输出的前 10 名。

当前已锁定 `test885` 主表结果（`InChIKey-14`，详表见 [record_v3_test885_ik14.md](experiment_records/record_v3_test885_ik14.md)）：

| 模型 | 预算 / 外部依赖 | Top-1 | Top-5 | Top-10 | Pool-100 | Oracle-Morgan |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `DiffMS` | 100 候选（无 MIST） | `10 (1.13%)` | `28 (3.16%)` | `37 (4.18%)` | `79 (8.93%)` | `0.2106` |
| `Base36_v1`（0-repair） | 100 候选（无 MIST） | `20 (2.26%)` | `55 (6.21%)` | `73 (8.25%)` | `94 (10.62%)` | `0.3559` |
| `Base36_v1`（对称修边 ON） | 100 候选（无 MIST） | `20 (2.26%)` | `50 (5.65%)` | `68 (7.68%)` | `97 (10.96%)` | `0.3774` |
| `Ours_v3`（Stage 3B，无 Reranker） | 100 候选（无 MIST） | `19 (2.15%)` | `50 (5.65%)` | `69 (7.80%)` | `101 (11.41%)` | `0.3839` |
| `FRIGID` *(参考上限)* | 230M PubChem + MIST-4M + ICEBERG | `100 (11.30%)` | `126 (14.24%)` | `139 (15.71%)` | `144 (16.27%)` | `0.2819` |

完整训练阶段、逐轮结果、评测协议、基线复现与服务器运行细节见[实验记录](experiment_records/experiment_history.md)。
