# 基于谱图条件与局部碎片证据的分子图离散扩散生成

给定串联质谱峰列表及目标分子式，模型推断满足元素组成约束的分子连接图。目标分子式确定图的原子类别与数量；离散扩散过程仅生成原子对的化学键类别。方法先在完整 train split 上预训练并独立保存谱图编码器，再用固定三分之一 train 子集训练基础图去噪器，最后冻结基础图去噪器，训练碎片证据预测器与级联键修正器。推理时，在每个反向扩散步将局部碎片证据投影到当前母体图，对键类别分布进行修正。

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

最终的分子解码器接收原子类别矩阵 $X$ 和采样所得的 one-hot 键张量 $E_0$：第 $i$ 行 $X_i$ 指定第 $i$ 个原子的元素，$E_{0,ij,:}$ 指定第 $i,j$ 个原子的键类型。解码器按这些离散标签构造化学图，检查化学有效性，并转换成规范化 SMILES。由于当前原子类别不区分芳香 `[nH]` 与 `n`，解码器对两邻接芳香氮枚举可行的氢赋值，并用输入分子式选择；此操作不修改原子或键的预测类别，但不能解决形式电荷等未编码属性。每个生成候选先解码原始扩散图；若其分子式不匹配，再从同一最终边分布最多补抽 7 张图，优先选分子式正确的合法图，否则保留第一个合法图。默认 `--final-step-attempts 8`，两组实验必须使用相同值。结果同时记录补抽前的 `initial_validity`、`initial_formula_match` 和补抽后的 `validity`、`formula_match`；后者属于固定额外采样预算的指标，不能与旧 pilot 的单次结果直接比较。无效分子或分子式不匹配者不进入候选列表；其余候选按规范化 SMILES 去重。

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

### B.2 三分之一数据上的基础模型与级联对照

生成实验复用已固定的 `checkpoints/experiment_nist20_third/data/`。这个目录的 train、validation、test 子集先按连接结构去重，再各自选取约三分之一分子；训练每个分子最多四张不同采集条件的谱图。程序检查子集 manifest 和源文件状态，不重新执行 NIST SDF 注释。完整 train 预训练编码器可能覆盖比生成子集更多的 train 分子，但不会用 validation/test 训练编码器；固定子集的 validation/test 与完整 train 的连接结构隔离。

当前新实验采用五组生成模型，使用同一个新训练的编码器 `best.pt`、固定子集和训练参数。旧 `v2/v3` 结果只留档，不作为这轮的初始化权重：

| 组别 | 初始化及可训练模块 | 损失 | 检验内容 |
| --- | --- | --- | --- |
| `global_only` | 冻结编码器，仅训练基础去噪器 | $L_{\rm base}$ | 新编码器下的基础生成能力。 |
| `global_only_extended` | 从 `global_only` 最终检查点继续训练相同轮数，恢复优化器和累计更新数 | $L_{\rm base}$ | 检验基础模型是否因训练不足而落后。 |
| `cascade_masked` | 从同一基础检查点初始化并冻结它；只训练修正器，碎片证据置零 | $L_{\rm corr}$ | 修正网络本身的贡献。 |
| `cascade_unsupervised` | 冻结基础，训练碎片分支与修正器 | $L_{\rm corr}$ | 生成损失能否自行学出有用碎片证据。 |
| `cascade_supervised` | 与上一组相同 | $L_{\rm corr}+0.1L_{\rm frag}$ | 显式碎片监督的增量作用。 |

三个级联组均从**同一个** `global_only/latest.pt` 初始化；修正器最后一层置零，使初始预测等于基础头。冻结基础参数后，修正损失只更新碎片分支和修正器；碎片预测、每步母体映射与修正器之间不断开梯度。当前主实验不在修正概率中启用软价态投影，避免与学习到的证据修正混淆；最终生成图仍接受 RDKit 合法性、连通性和分子式检查。

**全新五组实验（v4）**：默认从零训练完整 train 集编码器，使用完整 validation 选择其 `best.pt`；固定三分之一生成子集上先训练 `global_only` 12 轮，再从同一检查点把 `global_only_extended` 继续训练 12 轮，同时把三个级联组各训练 12 轮。级联训练冻结相同的基础模型，只更新各组指定的分支。默认以 5 候选/谱图、8 次末步尝试依次评估三分之一 validation 与三分之一 test，保存配对报告和图。旧权重目录不变。物理 GPU 由 `--gpus` 自定，例如 4、7 号卡：

```bash
python -m src.experiment_nist20 --phase all --gpus 4 7 --seeds 42 --batch-size 16
```

默认编码器训练上限 20 轮（验证早停）、每卡 256 分子组、有效 batch 512；生成阶段每卡 batch 16。所有生成模型采用预先确定的最终轮 `latest.pt`，不依据 test 调整权重或推理参数。报告重点比较 `cascade_masked` 与 `global_only_extended`，以及 `cascade_supervised` 与另外四组；五组不等计算成本，报告推理时间并单独解释参数容量与训练步数。输出位于 `checkpoints/experiment_nist20_third_cascade_fullencoder_v4/`，分别查看 `reports/validation/summary.json` 和 `reports/test/summary.json`；若中断，原命令可按检查点续跑。测试集仅在所有组训练完成后评测一次，不应据此重新选择模型。

已有 24 轮基础模型可在独立目录继续训练，并按相同采样预算比较第 24、36、48 轮的**验证集**生成指标；命令复制旧的训练日志、验证结果和配置到新目录的 `history/`，将第 1–24 轮的逐轮记录合并到新 `train.log`，并复用检查点中的模型与优化器状态。先完成全部训练并保存指定轮次的检查点，再统一进行验证推理。各 GPU 同时处理不同谱图，最后合并逐谱图结果并重新计算完整指标；分片保持原始谱图的随机种子。不执行测试集推理，也不覆盖原实验。`--gpus` 由运行时指定，下面的 `3 4` 仅是例子，可换为其它物理卡号，单卡用 `--gpus 3`：

```bash
python -m src.continue_base_nist20 \
  --source checkpoints/experiment_nist20_third_cascade_fullencoder_v4/seed42/global_only_extended/latest.pt \
  --output-dir checkpoints/base_continuation_seed42_24to48 \
  --data-dir checkpoints/experiment_nist20_third/data \
  --gpus 3 4 --end-epoch 48 --interval 12
```

每轮检查点和汇总的 `validation_epoch*.json` 保存在新目录，各卡的推理进度可独立续跑。验证推理时终端显示两张卡合计完成的谱图进度条，完成后打印 Accuracy@1、Accuracy@5、Morgan Tanimoto@5、合法率与分子式一致率。运行中断后使用完全相同的命令续跑。根据验证集结果决定是否延长训练；不要用已有测试集结果选检查点。

**基础模型编码器解冻对照**：沿用原来的谱图编码器预训练检查点和固定 NIST20 子集，从头训练一个 `global_only` 模型至第 12、24 轮。基础去噪器保持原学习率，谱图编码器用独立的 `1e-4` 学习率更新；不训练碎片证据器或修正器。全部训练完成后，以相同的 5 候选、8 次末步尝试和随机种子在验证集上做多卡推理，并与原冻结编码器基础模型的第 12、24 轮结果比较：

```bash
python -m src.experiment_base_encoder_finetune_nist20 \
  --output-dir checkpoints/base_encoder_unfrozen_seed42_12to24 \
  --gpus 3 4
```

结果保存在新目录的 `validation_epoch12.json`、`validation_epoch24.json` 和 `validation_comparison.json`；中断后用同一命令续跑。可用 `--frozen-dir`、`--frozen-24`、`--encoder-checkpoint`、`--data-dir` 指定其他已有路径。只使用验证集比较，不运行测试集。

实验入口为每个训练或采样阶段创建独立进程组。按 `Ctrl+C` 或向实验入口发送 `SIGTERM` 时，会停止该阶段的 `torchrun` 与 GPU worker；阶段报错时也会清理同组残留进程。`SIGKILL` 无法被程序捕获；更新代码前已经脱离入口的旧进程需单独检查并停止。

旧 `v3` 的局部键监督修复试跑只验证训练可执行；旧 `v2` 的基线权重复用方案已由上述从零实验取代。

### B.3 评估、诊断和扩大实验

如需分阶段执行，可先使用 `--phase train`，再分别使用 `--phase evaluate` 和 `--phase test`。两个评估阶段均以每谱图 5 个候选、每候选最多 8 次末步补抽评估五组，并生成逐谱图结果、配对 bootstrap 95% 区间和结构图：

```bash
python -m src.experiment_nist20 --phase evaluate --gpus 4 7 --seeds 42
python -m src.experiment_nist20 --phase test --gpus 4 7 --seeds 42
```

主指标为原始候选 Morgan Tanimoto@5，无效候选记零；同时报告 RDKit 合法率、单连通且分子式正确的谱图比例、Accuracy@1/@5、失败类型和推理时间。`reports/validation/summary.json` 既比较各级联组与 `global_only`，也直接比较有无碎片证据及有无 $L_{\rm frag}$。真实图加噪诊断对相同 $E_t$ 在 $t=1,5,10,50,250,500$ 计算基础与级联预测的 NLL、Brier、AP、Top-$M$ 召回；它不能替代从随机边先验自由生成的指标。参考 SMILES 只在采样结束后计算指标或绘图，不进入模型输入、候选排序或修正器。

先以种子 42 检查：`cascade_supervised` 相比 `cascade_unsupervised`、`cascade_masked`、`global_only_extended` 的配对原始 Morgan@5 是否提高，以及化学合法率是否下降。test 是固定三分之一 test 子集，不是完整 NIST20 test。只有 validation 的方案确定后才解释 test；训练、指标或方法若没有改善，应报告实际结果，不把真实图加噪排名改善表述为完整生成改善。

### B.4 同一检查点的碎片证据干预

为区分碎片证据的实际作用与四组模型的训练差异，可固定 `cascade_supervised/latest.pt`，在相同谱图及逐谱图随机种子下比较三种推理：`normal` 使用预测证据，`zero` 将投影后的边、节点、支持度和边界证据置零，`rotate` 将这些证据在母体原子位置循环错位。后两者只作因果诊断，不作为正式模型。基础去噪器权重、谱图、分子式、采样预算和随机数均保持一致。

```bash
python -m src.compare_fragment_evidence --gpu 4 --max-samples 128
```

每种模式的采样结果和 `comparison.json` 写入 `checkpoints/experiment_nist20_third_cascade_fullencoder_v2/diagnostics/fragment_evidence_seed42_n128/`。脚本复用已完成的模式并续跑中断的模式；报告给出按谱图配对的原始 Morgan@5、原始合法率、连通且分子式正确@5 及 95% bootstrap 区间。`rotate` 是故意破坏证据与母体原子位置对应的对照，不保证得到化学上合理的碎片解释。若 128 条结果显示明显变化，再用 `--max-samples 876` 复测。

逐键机制检查复用同一 `cascade_supervised/latest.pt`，对相同的真实图在各时间步抽相同的加噪图，随后在同一个 (E_t) 上切换三种证据。验证集真实图仅用于构造 (E_t) 与计分，不进入模型条件。输出真实键及非键的平均成键概率变化、AP、Top-$M$ 召回、NLL、预期超价，以及每分子配对区间；它不代表自由生成效果。

```bash
python -m src.diagnose_fragment_evidence_edges --gpu 4 --max-molecules 128 --draws 3
```

结果写入 `checkpoints/experiment_nist20_third_cascade_fullencoder_v2/diagnostics/fragment_evidence_edges_seed42_n128.json`。

### 推理期选择性碎片修正对照

在逐键诊断中，正确对齐的证据相对错位证据带来很小的真实键排名增益，但正常修正也增加了非键成键概率与预期超价。因此固定已训练的 `cascade_supervised/latest.pt`，只改变推理规则，比较三组：`normal` 为原方法；`support` 仅在局部碎片边实际投影到的母体原子对上使用学习修正；`support_valence` 再对修正导致的额外预期超价施加软惩罚。所有模式仍经同一扩散反向后验采样及相同的化学解码。此对照不重新训练，也不改变基础模型或修正器权重。

设 $s_{ij,t}\geq0$ 是局部碎片边投影到母体原子对 $(i,j)$ 的支持度，$\Delta_{ij,r,t}$ 是原修正器给第 $r$ 类键的 logit 修正，$\ell^{\rm base}_{ij,r,t}=\log P_{\rm base}(E_{0,ij}=r\mid E_t,S,F)$。第一组使用**确定性支持门控** $g_{ij,t}=\mathbf1[s_{ij,t}>0]$，并计算

$$\ell^{\rm support}_{ij,r,t}=\ell^{\rm base}_{ij,r,t}+\lambda(t)g_{ij,t}\Delta_{ij,r,t},\qquad q^{\rm support}_{ij,t}=\operatorname{softmax}_r(\ell^{\rm support}_{ij,:,t}).$$

其中 $\lambda(t)=\lambda_0(1-t)^\gamma$，代码中的 $t\in[0,1]$ 是归一化噪声时间。门控对称，并在每个反向步随局部碎片向当前母体节点的重新映射而更新。它不是新增可学习网络，也没有用真实碎片标签参与推理；$g=0$ 时该边保留基础头分布。这个设计检验一个具体假设：可信的碎片证据应主要修正其能映射到的原子对，不应在缺少局部边支持的位置传播无约束修正。

第二组另设原子 $i$ 的预期价态 $v_i(q)=\sum_{j,r}o_rq_{ijr}$、元素价态上限 $V_i$ 和基础头超额 $e_i^{\rm base}=[v_i(P_{\rm base})-V_i]_+$。对当前修正分布 $q$，只惩罚**新增**超额 $a_i(q)=[[v_i(q)-V_i]_+-e_i^{\rm base}]_+$；把 $g_{ij,t}(a_i+a_j)o_r$ 从该原子对第 $r$ 类键的 logit 扣除。实现中迭代两次更新此软惩罚。它不保证最终采样图必然化学合法，仍须按相同规则解码和检查；其作用是检验局部修正造成的额外价态压力能否减小。论文中应将两组视为固定检查点上的推理消融，不能把结果解释为门控经过端到端训练后的收益。

```bash
python -m src.compare_selective_guidance --gpu 4 --max-samples 128
```

脚本复用先前 `compare_fragment_evidence` 生成的 `normal` 128 条结果，检查其输入和检查点签名，再分别运行两组新推理。结果保存于 `checkpoints/experiment_nist20_third_cascade_fullencoder_v2/diagnostics/selective_guidance_seed42_n128/comparison.json`，包含按谱图配对的原始 Morgan@5、合法率、连通且分子式匹配@5、失败类型及 95% bootstrap 区间。此处先作机制筛查；只有验证集出现一致改善后，才扩大评估规模。

### 冻结检查点的完整诊断

128 条筛查的连通且分子式匹配@5 提升约 0.055，但配对区间下界为零；Morgan@5 与合法率没有明确改善。为定位原因，可运行一个连续诊断：先在 256 个验证分子、每个噪声步三次相同前向加噪抽样上，比较 `normal`、`support`、`support_valence` 的真实键 AP、非键成键概率变化、预期超价，以及碎片投影对真实键和非键的覆盖率；再对完整 876 条 validation 谱图做三组自由生成配对比较。逐键诊断只用于机制分析，真实验证图不进入自由生成模型条件。

```bash
python -m src.full_diagnosis_nist20 --gpu 4
```

该入口复用已保存的 `cascade_supervised` 检查点及完整 `normal` 采样进度文件，不重新训练，也不重复正常模式采样。已有新模式结果可复用；未完成的新模式按逐谱图进度续跑。完整报告为 `checkpoints/experiment_nist20_third_cascade_fullencoder_v2/diagnostics/selective_guidance_audit_seed42.json`，同目录生成 `edge_mechanism.png/.svg` 和 `generation_metrics.png/.svg`。默认逐键阶段为 256 个分子，自由生成阶段为 876 条谱图；可分别用 `--edge-molecules`、`--generation-spectra` 修改。报告中须同时检查配对区间，不能把图上的点估计单独作为改善证据。

### 投影支持度的辨别力检查

在 256 个验证分子的相同前向加噪图上，`edge_support>0` 同时覆盖约 86% 真实键和 86% 非键，因此二值门控无法区分两类。下一步固定检查点，检验**连续支持度**本身是否能将真实键排在非键之前：按分子报告支持度 AP 与真实键占比、ROC AUC、Top-$M$ 召回、真实键与非键的支持度中位数和 90% 分位数，以及投影键类型在受支持真实键上的准确率与多数键类别基线。每个分子汇总三次前向加噪抽样，再给出支持度 AP 减去该分子键占比、ROC AUC 减去 0.5 的配对 bootstrap 区间。真实图只用于制造加噪图和计分；不作为模型输入，也不根据本次 validation 结果调门槛。

```bash
python -m src.diagnose_fragment_evidence_edges --gpu 4 --max-molecules 256 --draws 3 --support-scores
```

结果为 `checkpoints/experiment_nist20_third_cascade_fullencoder_v2/diagnostics/fragment_support_scores_seed42_n256.json` 及同名 PNG/SVG。若连续分数明显高于键占比且 AUROC 大于 0.5，可在训练子集确定稀疏阈值或校准软门控，再用 validation 验证；若连续分数也缺乏辨别力，则应先改局部碎片预测和母体映射。

### 极小支持度与填充峰投影的定位

已观察到母体键支持度中位数约为 $10^{-16}$，同时真实键与非键的连续支持度 ROC AUC 在 $t=50,250$ 分别约为 0.489、0.471。先前逐分子诊断的 batch 大小为 1，本身没有谱峰填充，因此极小支持度不能归因于填充峰；需检查解释置信度、局部原子存在概率、局部边概率和映射权重。另一方面，多谱图训练批次会填充峰，而当前 `map_to_parent` 使用 `choice × confidence × local_active × mapping_weight` 投影边时没有显式峰掩码。诊断脚本把单谱图显式补齐到 64 峰，分别对比未屏蔽与**临时屏蔽填充峰**的投影，不修改权重或正式推理结果。

```bash
python -m src.diagnose_fragment_projection --gpu 4 --max-molecules 128
```

输出 `checkpoints/experiment_nist20_third_cascade_fullencoder_v2/diagnostics/fragment_projection_seed42_n128.json`，汇总有效/填充峰的置信度、槽位权重、局部边分数、映射 top-1 权重、训练注释候选质量、填充峰对总支持质量的贡献，以及边证据数值尺度。它同时比较 `cascade_unsupervised` 与 `cascade_supervised`，用于区分质量监督是否令置信度收缩。代码目前以 `max(edge_support, 10^{-6})` 归一化投影边证据；若支持度处于 $10^{-16}$，归一化后的边证据也可能被压到极小，须以报告实测。这里的临时屏蔽仅是因果诊断；是否修正训练和推理应依据实测结果决定。

旧版 `v2` 检查点的诊断显示：无监督组的有效峰置信度约为 $1.5\times10^{-9}$；有监督组约为 $0.91$，但局部边平均监督权重趋近零，投影支持度仍约为 $10^{-15}$。两组未屏蔽投影中约 86% 的支持质量来自填充峰。旧检查点的只读报告 `fragment_local_bond_seed42_n128.json` 保留这些数据，供新训练完成后比较；它不能代表修复后的 `v3` 模型。

现有局部键损失用预测的 `local_edge_scores` 自身加权：$L_{\rm local\ bond}=\sum_e w_e\ell_e/\max(\sum_e w_e,10^{-6})$。如果所有预测边权趋近零，该损失存在同时压低权重与损失的路径。新诊断只量化是否进入该区间，不从观测到的低分数直接推断训练梯度；修复训练目标前需保留原检查点并做受控对照。

## 基线复现代码

`baseline/` 是 `MS2Mol-baselines` 提交 `5a42d9e12f062f03c18fb9aedd9b4b977707097d` 的源码快照，保留原有目录结构和方法代码；未复制数据、检查点或运行结果。主项目的 [比较入口](src/compare_baselines_nist20.py) 直接传入根目录 `data/` 下的 SDF、实验划分、输出路径；不创建 `baseline/data` 链接，也不改基线网络或训练逻辑。

基线项目默认对完整 NIST20 测试集生成至多 10 个候选；当前主线实验只从每个选定测试分子取一张谱图并生成 5 个候选。正式比较前必须对齐谱图 ID、候选预算与评测器，不可直接并列表中分数。

### 与三种 MIST 组合及 MSAnchor 在相同测试子集比较

`--data-dir` 指定包含 `train.json`、`validation.json` 的划分目录。默认使用现有三分之一子集，并从该目录的 `test_inputs.jsonl.gz`、`test_references.json.gz` 生成标准测试输入与真值。全量划分也可传入 `--data-dir`，并用 `--test-input`、`--ground-truth` 指定已准备好的标准 JSONL 测试文件；每种设置使用独立的 `--comparison-dir`。三个 MIST 组合的 decoder 按指定 train/validation 训练，共用原方法公开预训练的 MIST 谱图编码器。先运行当前三分之一子集的 MSNovelist、MolForge，与最新的 24＋12 完整方法比较；`--gpus` 后填写该服务器实际可用的物理卡号：

```bash
python -m src.compare_baselines_nist20 \
  --phase all --gpus 0 \
  --data-dir checkpoints/experiment_nist20_third/data \
  --comparison-dir checkpoints/experiment_nist20_third/baseline_comparison \
  --models MIST+MSNovelist MIST+MolForge \
  --ours-output checkpoints/experiment_nist20_third_cascade_base24_supervised12_gpu12/seed42/cascade_supervised/test_samples.json \
  --top-k 5
```

命令依次调用原训练器、推理器和统一评测器；结果见 `checkpoints/experiment_nist20_third/baseline_comparison/report/summary.csv`。论文式主表评测各方法**最终输出**的候选：本方法使用 `test_samples.json` 中按推理策略筛选、排序后的 `smiles`，其他方法使用各自输出的候选；同一个评测器对它们执行 RDKit 合法性、单连通、去重和分子式检查，无效候选占据原名次，不递补。本方法 `raw_smiles` 的原始生成指标只作内部诊断，不能与主表混用。Accuracy、MCES、Tanimoto、Morgan Tanimoto 报告 @1/@5/@10；Formula Consistency 报告 @1/@10，表示前 k 个有效候选中是否至少一个满足目标分子式；MRR 限于前 10 名。MCES 求解失败时使用真值与候选的总键数作为惩罚。当前每谱图只生成 5 个候选，因此 @10 与 MRR@10 显示 `N/A`，不能用 @5 代替；要填写图中完整 @10 列，需要所有方法在相同 10 候选预算下重新推理。本地统一评测采用当前代码定义，不能直接声称与图中其他论文的公开数字完全同口径。服务器须已有该数据子集、NIST20 原始 SDF，以及上面指定的本方法 `test_samples.json` 和对应 `.progress.jsonl`。入口会核对本方法输出中每条谱图的分子式、参考结构与顺序，避免误配不同测试子集。可用 `--phase train` 与 `--phase evaluate` 分开执行。若只先跑一个方法，可加 `--models MIST+MSNovelist`。选择 Neuraldecipher 时，入口会在 `--gpus` 指定的可见卡上准备独立的 CDDD 环境，并关闭 JAX 的启动时显存预分配；MIST 权重只从当前项目的 `baseline/baselines/FRIGID/checkpoints/` 读取，用户可从旧项目手动复制。论文中必须分别报告本方法与 MIST 的编码器预训练来源。

MSAnchor 是单独的可选实验：追加 `--include-msanchor`。它的原适配器两阶段均读取所指定的 `--data-dir`，不改变训练逻辑。该复现存在论文未公开参数的实现选择，不能标注为官方原始实现，训练量也明显高于三种 MIST decoder。

### 其他生成基线的数据入口

`--other-models` 可指定 `DiffMS`、`FRIGID`、`MADGEN`、`MBGen`。比较入口将同一测试谱图 JSONL 和根目录 `data/` 路径传给原推理适配器，不要求 `baseline/data` 链接。它们目前是**已有权重的推理入口**：DiffMS、FRIGID 可使用其资源准备流程；MADGEN、MBGen 没有公开的端到端权重，必须分别用 `--other-checkpoint MADGEN=...` 或 `MBGen=...` 指定已训练权重。FRIGID 的 `--other-checkpoint FRIGID=...` 指包含整套权重的目录。MADGEN 还依赖其 train-only scaffold retriever，不能只凭生成器权重完成推理。权重的训练数据来源应在报告中单独标明，不能把外部预训练结果写成相同子集训练结果。

例如仅在相同测试输入上运行已有 DiffMS 权重，并与本方法统一评测：

```bash
python -m src.compare_baselines_nist20 \
  --phase evaluate --gpus 1 --models \
  --other-models DiffMS \
  --data-dir checkpoints/experiment_nist20_third/data \
  --ours-output checkpoints/experiment_nist20_third_cascade_base24_supervised12_gpu12/seed42/cascade_supervised/test_samples.json
```

`--models` 不跟 MIST 名称时表示只运行 `--other-models`。其它方法换用相应名称；有本地权重时加 `--other-checkpoint 方法名=路径`。统一输出仍在 `--comparison-dir/report/summary.csv`。
