# FEG-Diff: 碎片证据引导的离散图扩散分子结构推断框架

## 研究故事线与初步贡献

从 MS/MS 谱图恢复分子结构是一个多解逆问题：不同分子可能产生相似谱图，而同一分子在不同加合离子和碰撞能量下也会呈现不同碎裂模式。现有生成方法已经证明，谱图条件可以用于分子图、分子序列或支架生成；近期工作也开始在扩散过程中使用 motif 先验，或在候选生成后用碎裂模拟器、LLM 做定向修正。因此，本项目的研究重点不是泛泛地提出“谱图引导扩散”，而是研究如何把**峰级碎片—子图对应证据**学习出来，并用于 MS/MS 条件下的离散分子图生成。

本项目拟将问题表述为：预训练阶段利用实验条件元数据提升谱图结构表征；结构解析阶段依据 MS/MS 谱图和分子式，推断谱峰与母体分子局部结构的对应，并将这些局部证据转化为图扩散的反向更新。加合离子和碰撞能量仅用于预训练监督，不作为结构解析阶段的模型输入。以下是初步贡献主张，仍需通过方法实现、相关工作比较和实验结果验证。

1. **采集条件辅助的跨条件结构对齐预训练**：利用 NIST20 中同一分子在不同加合离子、碰撞能量下的实验谱图，将采集元数据用于组织跨条件训练视图；通过分子结构对齐和同分子跨条件一致性，降低全谱结构表征对已观测采集条件变化的敏感性，同时保留逐峰信息供局部证据学习使用。元数据仅用于预训练的视图采样与分组，后续扩散训练和结构解析不依赖这些字段。其下游收益及元数据相对于普通同分子多视图训练的增益，均需通过消融验证。
2. **多候选碎片标注监督的峰级局部结构证据学习**：考虑到同一 MS/MS 谱峰可能对应多个质量与拓扑相容的碎片候选，利用现有外部算法生成的候选子图及其原子映射，学习该峰对应的原子共属关系、碎片内部键型与候选断裂边界，将谱峰转化为结构化的局部结构证据。外部注释仅作为监督来源，本项目不主张提出新的碎裂注释算法。
3. **峰级碎片证据驱动的离散扩散反向转移算法**：设计从峰—局部结构对应及其置信度，到键类别后验和扩散反向转移的映射，使局部碎片证据能够按扩散时间步影响分子图更新。该模块回答“局部证据如何改变每一步的图去噪”。

三项贡献的边界是：**第一项学习谱图表征，第二项估计峰级局部结构证据，第三项规定如何用该证据更新扩散反向转移**。以下方法给出拟议的目标框架与公式，不代表当前代码已完全实现；多候选监督、预训练权重迁移及按解析后验训练反向转移，仍需后续同步到代码。

## 1. 问题定义与符号系统 (Problem Formulation & Notations)

### 1.1 输入与输出定义
* **输入 (Input)**：
  1. 待测前体分子的高分辨 MS/MS 实验质谱：
     $$S = \{(m_k, I_k)\}_{k=1}^K$$
     * $S$：输入实验串联质谱集合；
     * $K$：选取的质谱峰总数；
     * $m_k \in \mathbb{R}^+$：第 $k$ 个谱峰的质荷比（$m/z$）；
     * $I_k \in [0, 1]$：第 $k$ 个谱峰的归一化相对强度（基峰强度归一化为 1.0）。
  2. 由高分辨前体数据确定的分子式 $C$（如 $\text{C}_a\text{H}_b\text{N}_c\text{O}_d$）。分子式确定重原子种类及数量；若模型不显式扩散氢原子，则最终结构还须检查隐式氢数是否与 $C$ 一致。
* **输出 (Output)**：
  满足输入质谱特征与化学合法性的母体分子二维拓扑图 $G^0 = (X, A^0)$，并导出规范 SMILES。

### 1.2 分子图表示空间
母体分子表示为无向离散属性图 $G = (X, A)$：
* **节点特征矩阵 $X \in \{0, 1\}^{n \times d_v}$**：
  * $n$：分子包含的重原子总数（由 $C$ 中非氢元素的计数决定）；
  * $d_v$：预定义的化学元素种类数量（涵盖 C, N, O, S, P, 卤素等）；
  * $X$ 的第 $i$ 行为原子 $i$ 元素种类的 One-hot 编码。在扩散全过程中 $X$ 保持已知固定，因此生成图保持重原子元素组成。
* **化学键邻接张量 $A \in \{0, 1\}^{n \times n \times d_e}$**：
  * $d_e = 5$：预定义的离散化学键类别总数（$0$: 无键, $1$: 单键, $2$: 双键, $3$: 叁键, $4$: 芳香键）；
  * $A_{ij} \in \{0, 1\}^{d_e}$：原子对 $(i, j)$ 之间连接键型的 One-hot 向量，满足无向对称性 $A_{ij, r} = A_{ji, r}$、类别互斥性 $\sum_{r=0}^{d_e-1} A_{ij, r} = 1$ 以及对角线无自环约束 $A_{ii, 0} = 1$。

---

## 2. 离散图扩散前向动力学 (Forward Discrete Diffusion)

遵循离散马尔可夫扩散，前向过程对每个无序原子对的键类别独立扰动；对角线固定为无键，节点类型 $X$ 不加噪。

### 2.1 累积转移核与边缘分布先验
对离散时间步 $t \in \{1, \dots, T\}$，单步转移由行随机矩阵 $Q^t \in \mathbb{R}^{d_e \times d_e}$ 驱动。令 $\boldsymbol{\pi}_E$ 为训练集键类别边缘分布，则：
$$Q^t = (1-\beta_t)I + \beta_t\mathbf{1}_{d_e}\boldsymbol{\pi}_E^\top, \qquad \bar{Q}^t = Q^1Q^2\cdots Q^t = \bar{\alpha}_t I +(1-\bar{\alpha}_t)\mathbf{1}_{d_e}\boldsymbol{\pi}_E^\top$$
$$q(a_{ij}^t \mid a_{ij}^0) = \operatorname{Cat}\!\left(a_{ij}^t; a_{ij}^0\bar{Q}^t\right)$$
* $a_{ij}^0 \in \{0, 1\}^{d_e}$：初始干净图上原子对 $(i, j)$ 的边类别 One-hot 向量；
* $a_{ij}^t \in \{0, 1\}^{d_e}$：时间步 $t$ 时加噪图上原子对 $(i, j)$ 的边类别 One-hot 向量；
* $Q^t \in \mathbb{R}^{d_e \times d_e}$：从步 $t-1$ 到步 $t$ 的单步类别转移矩阵，其中 $Q^t_{uv} = P(a_{ij}^t = v \mid a_{ij}^{t-1} = u)$，且 $\beta_t=1-\bar\alpha_t/\bar\alpha_{t-1}$；
* $\bar{Q}^t \in \mathbb{R}^{d_e \times d_e}$：从初始步 $0$ 到当前步 $t$ 的累积转移矩阵。

采用归一化余弦调度。令 $f(t)=\cos^2\!\left(\frac{\pi}{2}\frac{t/T+s}{1+s}\right)$，则：
$$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad \bar{\alpha}_0=1, \qquad \bar{\alpha}_T\approx 0, \qquad \bar{\beta}_t=1-\bar{\alpha}_t$$
* $\boldsymbol{\pi}_E \in \Delta^{d_e-1}$：训练集化学键类别的经验边缘分布，满足 $\sum_r \pi_{E,r}=1$；
* $I \in \mathbb{R}^{d_e \times d_e}$：单位矩阵，表示保留初始类别的概率权重；
* $\mathbf{1}_{d_e} \in \mathbb{R}^{d_e}$：全 1 列向量；
* $\bar{\alpha}_t \in [0, 1]$：时间步 $t$ 处保留原始结构信息的余弦衰减因子；
* $\bar{\beta}_t = 1 - \bar{\alpha}_t$：向数据边缘分布 $\boldsymbol{\pi}_E$ 发生随机转移的累计噪声比例；
* $T$：扩散总步数；
* $s$：余弦噪声调度的偏移量。

### 2.2 理论闭式反向后验
在给定真实干净边类别 $a_{ij}^0 = w$ 的条件下，单步反向后验具有严格闭式解：
$$H_{ij}^t(u \mid v, w) \triangleq q(a_{ij}^{t-1} = u \mid a_{ij}^t = v, a_{ij}^0 = w) = \frac{Q^t_{u, v} \bar{Q}^{t-1}_{w, u}}{\bar{Q}^t_{w, v}}$$
* $u, v, w \in \{0, \dots, d_e-1\}$：分别代表上一时刻 $t-1$ 的类别、当前时刻 $t$ 的类别以及真实初始时刻 $0$ 的类别；
* $H_{ij}^t(u \mid v, w)$：反向转移条件概率矩阵元 $P(a_{ij}^{t-1}=u \mid a_{ij}^t=v, a_{ij}^0=w)$；
* $Q^t_{u, v}$：单步转移矩阵第 $u$ 行第 $v$ 列元素；
* $\bar{Q}^{t-1}_{w, u}, \bar{Q}^t_{w, v}$：对应累积转移矩阵中的对应元素。

---

## 3. 训练阶段：从输入到联合损失 (Training Phase)

扩散阶段以第一阶段预训练得到的谱图编码器参数 $\psi$ 初始化，并联合优化谱图编码器 $\psi$、图去噪器 $\theta$ 与峰级证据估计器 $\phi$。加合离子和碰撞能量只作为预训练监督信号，不作为本阶段输入。

### 步骤 1：训练样本与多候选碎片标签

每个结构解析训练样本写为：
$$\mathcal{D}_i=\left(S_i,\mathcal{C}_i,A_i^0,\{\mathcal{H}_{ik}\}_{k=1}^{K_i}\right), \qquad \mathcal{H}_{ik}=\{h_{ikr}\}_{r=1}^{R_{ik}}$$
其中 $\mathcal{C}_i$ 是由前体数据得到的分子式，$A_i^0$ 是参考分子图；$\mathcal{H}_{ik}$ 是外部注释算法对峰 $k$ 返回的候选集合。每个候选 $h_{ikr}$ 包含离子/分子式假说、原子集合 $V_{ikr}$、碎片内部键标签 $A^{F_{ikr}}$ 和候选边界键标签 $B^{F_{ikr}}$。重复候选按离子假说和原子映射去重；不同原子映射保留为不同候选。这些候选仅用于训练监督；候选排序不解释为概率。

对候选 $h_{ikr}$ 定义：
$$M^*_{ikr,uv}=\mathbb{I}[u\in V_{ikr}\land v\in V_{ikr}], \qquad B^*_{ikr,uv}=\mathbb{I}[(u,v)\text{ 属于该候选的母体边界}]$$
* $M^*_{ikr,uv}$：原子对 $(u,v)$ 是否共同位于候选碎片内部；
* $A^{F_{ikr}}_{uv}$：候选碎片内部原子对的键类别标签；仅在 $M^*_{ikr,uv}=1$ 时计算键类别损失；
* $B^*_{ikr,uv}$：候选碎片对应的母体分子边界键标签；
* $R_{ik}$：谱峰 $k$ 的候选数。$R_{ik}=0$ 表示注释算法在当前搜索范围内未返回候选，不代表该峰必然没有化学解释。

训练前对分子实施随机节点置换，并同步置换所有候选的原子索引：
$$P\sim\operatorname{Uniform}(\Pi_n)$$
* $\Pi_n$：$n$ 阶置换矩阵集合；$P\in\{0,1\}^{n\times n}$ 为随机采样的置换矩阵。$X,A^0,M^*_{ikr},B^*_{ikr},A^{F_{ikr}}$ 均执行一致的节点重排；谱峰及候选顺序不变。

### 步骤 2：前向加噪构造中间态

随机采样 $t\sim\operatorname{Uniform}\{1,\ldots,T\}$，并对有效无序原子对独立采样：
$$a^t_{ij}\sim\operatorname{Cat}\!\left(a^0_{ij}\bar{Q}^t\right),\qquad 1\le i<j\le n;\qquad A^t_{ji}=A^t_{ij}$$
* $A^t\in\{0,1\}^{n\times n\times d_e}$：时间步 $t$ 的对称加噪图；padding 节点和对角线不参与损失，对角线保持无键类别。

### 步骤 3：全谱与图状态表征

谱图编码器输出预训练得到的结构全谱表征和逐峰表征；图去噪器再结合全谱条件、固定原子类型和当前加噪图提取节点与边表征：
$$\left(g_S^{\mathrm{str}},\{h_k^S\}_{k=1}^{K}\right)=\operatorname{Enc}_{\psi}(S),\qquad \left(\{h_i^t\},\{h_{ij}^t\},\ell^t\right)=\operatorname{Denoiser}_{\theta}(X,A^t,g_S^{\mathrm{str}},\tau)$$
* $g_S^{\mathrm{str}}\in\mathbb{R}^d$：预训练得到并迁移的结构全谱表征，作为图去噪器的全局条件；
* $h_k^S\in\mathbb{R}^d$：峰 $k$ 的上下文表征；
* $h_i^t,h_{ij}^t\in\mathbb{R}^d$：当前图状态下的节点和无序原子对表征；
* $\ell^t_{ij,r}$：去噪器对干净键类别 $r$ 的基础 logits；
* $\tau=t/T$：归一化扩散时间。分子式通过固定节点类型 $X$ 提供，不将加合离子或碰撞能量传入去噪器。

### 步骤 4：峰级局部结构证据估计

证据估计器 $f_\phi$ 基于当前边表征、逐峰表征和扩散时间预测候选结构证据：
$$\hat m_{k,ij}^t=\sigma\!\left(f_m([h_{ij}^t\|h_k^S\|e_t])\right)$$
$$\hat b_{k,ij,:}^t=\operatorname{Softmax}\!\left(f_b([h_{ij}^t\|h_k^S\|e_t])\right),\qquad
\hat c_{k,ij}^t=\sigma\!\left(f_c([h_{ij}^t\|h_k^S\|e_t])\right)$$
* $\hat m_{k,ij}^t$：原子对 $(i,j)$ 共同属于峰 $k$ 所支持碎片的预测概率；
* $\hat b_{k,ij,r}^t$：在碎片内部条件下，该原子对为键类别 $r$ 的预测概率；
* $\hat c_{k,ij}^t$：母体键 $(i,j)$ 属于候选碎片边界的预测概率；
* $e_t\in\mathbb{R}^d$：扩散时间 $\tau$ 的嵌入；$f_m,f_b,f_c$ 为可学习预测头。

令 $\mathcal{P}(X)=\{(i,j):i<j,\ i,j\text{ 为有效原子}\}$。逐峰共属预测的平均 Bernoulli 熵为：
$$u_k^t=-\frac{1}{\max(1,|\mathcal{P}(X)|)}\sum_{(i,j)\in\mathcal{P}(X)}
\left[\hat m_{k,ij}^t\log(\hat m_{k,ij}^t+\delta)+(1-\hat m_{k,ij}^t)\log(1-\hat m_{k,ij}^t+\delta)\right]$$
峰级证据权重由归一化强度和预测歧义共同确定：
$$w_k^t=\frac{\exp(\kappa_I I_k-\kappa_Uu_k^t)}
{\sum_{k'\in\mathcal{K}}\exp(\kappa_I I_{k'}-\kappa_Uu_{k'}^t)}$$
* $u_k^t$：当前共属预测的平均熵，表示预测歧义，不等同于经校准的认知不确定性；
* $\mathcal{K}$ 为非 padding 峰索引集合；$w_k^t$ 为归一化相对权重；$\kappa_I,\kappa_U>0$ 为缩放系数，$\delta$ 为数值稳定项。

### 步骤 5：多候选峰—子图监督

对二元标签 $y$，记 $N_c(y)=\sum_{(u,v)\in\mathcal{P}(X)}\mathbb{I}[y_{uv}=c]$，并令 $\mathcal{C}(y)=\{c\in\{0,1\}:N_c(y)>0\}$。定义类别平衡二元交叉熵：
$$\operatorname{BCE}_{\mathrm{bal}}(p,y)=-\frac{1}{|\mathcal{C}(y)|}\sum_{c\in\mathcal{C}(y)}\frac{1}{N_c(y)}\sum_{(u,v)\in\mathcal{P}(X):y_{uv}=c}\left[y_{uv}\log(p_{uv}+\delta)+(1-y_{uv})\log(1-p_{uv}+\delta)\right]$$
对候选 $h_{ikr}$，定义三类预测的候选损失：
$$\begin{aligned}
\ell_{ikr}^t={}&\lambda_m\operatorname{BCE}_{\mathrm{bal}}(\hat m_k^t,M^*_{ikr})\\
&+\lambda_b\frac{\sum_{(u,v)\in\mathcal{P}(X)}M^*_{ikr,uv}\,
\operatorname{CE}(\hat b_{k,uv,:}^t,A^{F_{ikr}}_{uv})}
{\sum_{(u,v)\in\mathcal{P}(X)}M^*_{ikr,uv}+\delta}\\
&+\lambda_c\operatorname{BCE}_{\mathrm{bal}}(\hat c_k^t,B^*_{ikr}),
\end{aligned}$$
其中 $\operatorname{CE}(p,y)=-\sum_r y_r\log(p_r+\delta)$。类别平衡使碎片内部/外部和边界/非边界的稀疏标签不被大量负原子对主导；若某候选标签只含一个类别，则只计算该类别项。
候选排序不作为软标签；候选集合内各假说以相同先验质量参与边缘化：
$$\mathcal{I}_{\mathrm{ann}}=\{(i,k):R_{ik}>0\},\qquad
\mathcal{L}_{\mathrm{set}}=
\mathbb{E}_{t,P}\left[
-\frac{1}{|\mathcal{I}_{\mathrm{ann}}|}
\sum_{(i,k)\in\mathcal{I}_{\mathrm{ann}}}
\log\left(\frac{1}{R_{ik}}\sum_{r=1}^{R_{ik}}\exp(-\ell_{ikr}^t)\right)
\right]$$
该集合损失要求模型解释候选集合中的至少一个碎片假说，不强迫算法排序第一的候选成为唯一真值。候选集合为空不作为“无碎片”的确定负例；若一个批次没有候选标注，则跳过该批次的集合损失。由于“算法是否返回候选”不等价于“该峰证据是否可靠”，本框架不将候选是否存在直接作为峰级可靠性标签。

### 步骤 6：由峰级证据构造键类别偏置

对每个无序原子对定义碎片覆盖度和覆盖条件下的键类别分布：
$$\gamma_{ij}^t=\sum_{k\in\mathcal{K}}w_k^t\hat m_{k,ij}^t$$
$$\tilde p_{ij,r}^t=
\begin{cases}
\displaystyle\frac{\sum_{k\in\mathcal{K}}w_k^t\hat m_{k,ij}^t\hat b_{k,ij,r}^t}{\gamma_{ij}^t},&\gamma_{ij}^t>\delta,\\[6pt]
\pi_{E,r},&\gamma_{ij}^t\le\delta .
\end{cases}$$
其中 $\boldsymbol{\pi}_E$ 是边类别的经验边缘分布。内部键偏置定义为相对于边缘分布的对数证据比：
$$\Delta\ell_{ij,r}^{\mathrm{intra},t}
=\tanh(\beta\gamma_{ij}^t)
\log\frac{\tilde p_{ij,r}^t+\delta}{\pi_{E,r}+\delta}$$
边界支持量及其偏置为：
$$\zeta_{ij}^t=\sum_{k\in\mathcal{K}}w_k^t\hat c_{k,ij}^t,\qquad
\Delta\ell_{ij,r}^{\mathrm{bound},t}=
\begin{cases}
-\eta\zeta_{ij}^t,&r=0,\\
\displaystyle\eta\zeta_{ij}^t\frac{\pi_{E,r}}{\sum_{q=1}^{d_e-1}\pi_{E,q}},&r\ge1 .
\end{cases}$$
$$\Delta\ell_{ij,r}^t=\Delta\ell_{ij,r}^{\mathrm{intra},t}
+\Delta\ell_{ij,r}^{\mathrm{bound},t}$$
* $\gamma_{ij}^t$：峰级证据支持该原子对共同位于碎片内部的加权程度；
* $\zeta_{ij}^t$：峰级证据支持该原子对位于碎片边界的加权程度；
* $\beta,\eta>0$：分别控制覆盖度门控和边界偏置的强度。无覆盖时内部偏置为零。

### 步骤 7：引导干净图分布与反向转移

令 $\tau=t/T$，以时间相关系数调节局部证据强度：
$$\lambda(\tau)=\lambda_0(1-\tau)^\gamma$$
定义由峰级证据产生的图能量：
$$E_{\mathrm{frag}}^t(A^0;A^t,S)=
-\sum_{1\le i<j\le n}\sum_{r=0}^{d_e-1}A^0_{ij,r}\Delta\ell_{ij,r}^t$$
以该能量对基础干净图分布进行 Gibbs 倾斜：
$$\tilde p_{\theta,\phi}(A^0\mid A^t,X,S)=
\frac{p_\theta(A^0\mid A^t,X,g_S^{\mathrm{str}})
\exp[-\lambda(\tau)E_{\mathrm{frag}}^t(A^0;A^t,S)]}{Z_t}$$
其中 $Z_t$ 是归一化常数。若基础分布按无序边因子化，且证据能量按边可加，该式等价于逐边 logits 修正：
$$\ell_{ij,r}^{t,\mathrm{guided}}=\ell_{ij,r}^t+\lambda(\tau)\Delta\ell_{ij,r}^t,\qquad
\tilde p_{\theta,\phi}(a_{ij}^0=r\mid A^t,X,S)
=\operatorname{Softmax}_r(\ell_{ij,:}^{t,\mathrm{guided}})$$
该调度使反向过程初期的局部偏置较弱、接近干净图时逐渐增强；Gibbs 倾斜是拟议的证据整合方式，不是由前向噪声核直接推出的精确贝叶斯后验。

利用第 2.2 节的解析后验，对干净图类别边缘化得到单步反向分布：
$$p_{\theta,\phi}(a_{ij}^{t-1}=u\mid A^t,X,S)
=\sum_{r=0}^{d_e-1}H_{ij}^t(u\mid a_{ij}^t,r)\,
\tilde p_{\theta,\phi}(a_{ij}^0=r\mid A^t,X,S)$$
其中 $H_{ij}^t$ 是前向马尔可夫链给出的闭式后验。该边缘化在模型采用的逐边条件独立参数化下执行。

### 步骤 8：联合训练目标

为使训练目标直接对应实际采样的反向转移，使用真实前向后验与模型反向分布之间的 KL：
$$\mathcal{L}_{\mathrm{diff}}=
\mathbb{E}_{i,t,A_i^t}\left[
\frac{1}{|\mathcal{P}(X_i)|}
\sum_{(u,v)\in\mathcal{P}(X_i)}
D_{\mathrm{KL}}\!\left(
q(a_{i,uv}^{t-1}\mid a_{i,uv}^t,a_{i,uv}^0)
\;\middle\Vert\;
p_{\theta,\phi}(a_{i,uv}^{t-1}\mid A_i^t,X_i,S_i)
\right)
\right]$$
其中 $q(a^{t-1}\mid a^t,a^0)$ 由第 2.2 节闭式后验给出；当 $t=1$ 时，该目标退化为对真实 $a^0$ 的交叉熵。候选监督损失 $\mathcal{L}_{\mathrm{set}}$ 如上。总目标为：
$$\mathcal{L}_{\mathrm{total}}=
\mathcal{L}_{\mathrm{diff}}+
\alpha_{\mathrm{set}}\mathcal{L}_{\mathrm{set}}$$
$\alpha_{\mathrm{set}}\ge0$ 为候选监督损失权重；预训练谱图编码器 $\psi$ 在扩散训练中按验证结果冻结或微调。

---

## 4. 推理阶段：从质谱到分子生成 (Inference Phase)

推理时仅使用待测谱图 $S$、分子式 $\mathcal{C}$ 和训练完成的模型；不使用参考分子图、候选碎片注释或注释算法输出。加合离子与碰撞能量不作为输入。

### 步骤 1：初始化

由分子式 $\mathcal{C}$ 得到固定的重原子类型矩阵 $X$。对有效无序原子对从训练集边类别边缘分布初始化：
$$a_{ij}^T\sim\operatorname{Cat}(\boldsymbol{\pi}_E),\qquad 1\le i<j\le n,\qquad A_{ji}^T=A_{ij}^T$$

### 步骤 2：反向采样

对 $t=T,T-1,\ldots,1$ 执行：
1. 使用 $S$ 得到结构全谱和逐峰表征 $(g_S^{\mathrm{str}},\{h_k^S\})$；结合当前图 $A^t$ 估计 $\hat m^t,\hat b^t,\hat c^t$ 及强度/歧义权重 $w^t$。
2. 根据步骤 6 计算逐峰证据产生的边类别偏置，并得到干净图边类别分布 $\tilde p_{\theta,\phi}(A^0\mid A^t,X,S)$。
3. 用闭式后验 $H^t$ 对干净图类别边缘化，计算 $p_{\theta,\phi}(A^{t-1}\mid A^t,X,S)$。
4. 对每个有效无序原子对采样 $a_{ij}^{t-1}$，再对称化得到 $A^{t-1}$。

推理时不存在训练标签中的候选集合 $\mathcal{H}_{ik}$；模型必须从谱图和当前图状态直接估计证据。逐边反向分布是模型采用的条件独立参数化，整体图的化学约束还需在采样后检查。

### 步骤 3：结构解析与合法性检查

在 $t=0$ 得到 $G^0=(X,A^0)$ 后，解析化学价态、连通分量及隐式氢数；仅保留满足预设化学约束的图并转换为规范 SMILES。固定 $X$ 保证重原子元素组成，但本身不能保证连通性、合法价态或输入氢原子计数。
## 5. 核心设计机理与学术对比 (Rationales & Academic Comparison)

### 5.1 原子置换等变性

分子图的原子编号没有化学意义。对任意节点置换矩阵 $P$，图和所有候选碎片标签必须同步变换；模型的节点/边证据应满足置换等变性：
$$f_\phi(PX,PA^tP^\top,S)=P f_\phi(X,A^t,S)P^\top$$
随机置换增强用于减少模型对原子槽位的依赖。它不能代替候选原子映射的正确同步，也不应被表述为自动解决所有数据泄漏问题。

### 5.2 局部证据的先验校正与覆盖度门控

内部键偏置使用 $\log(\tilde p_{ij,r}^t/\pi_{E,r})$ 比较峰级证据分布与训练集键类别边缘分布，可解释为相对背景类别频率的对数证据增量。覆盖度门控 $\tanh(\beta\gamma_{ij}^t)$ 使没有碎片支持的原子对不产生内部偏置。该项是加入去噪 logits 的局部校正，不是完整的贝叶斯后验推导；其数值尺度、校准性及与全谱条件的互补性需要通过验证集和消融实验检验。
### 5.3 与代表性前人工作的本质差异

| 工作 | 核心思路 | 与本项目的关系 |
|---|---|---|
| [DiffMS (ICML 2025)](https://proceedings.mlr.press/v267/bohde25a.html) | 分子式约束的离散图扩散；谱图编码利用峰分子式和中性丢失等信息。 | 直接图扩散基线。本项目拟进一步使用外部峰级碎片注释，学习峰与候选子图的对应关系。 |
| [MADGEN (2025)](https://arxiv.org/abs/2501.01950) | 先检索分子支架，再以谱图条件生成支架上的完整结构。 | 说明中间结构先验和生成过程中的谱图注意力已有先例；本项目聚焦峰级碎片—子图监督与离散图扩散。 |
| [FRIGID (ICML 2026)](https://proceedings.mlr.press/v306/bohde26a.html) | 使用 SAFE 掩码扩散生成结构，并用 ICEBERG 模拟谱图、定位不一致碎片后定向重掩码和再去噪。 | 与碎片证据参与生成过程最接近。本项目拟学习峰级证据并将其用于图扩散的逐步反向转移。 |
| [DiffGCMS (2026)](https://arxiv.org/abs/2610.03066) | 对 GC–EI–MS 使用离散图扩散生成候选，再用 LLM 进行解释、修复和重排。 | 代表候选生成后的证据核验路线；其谱图类型为 GC–EI–MS，后处理方式与本项目的逐步图扩散引导不同。 |
| [MAST (2026 预印本)](https://arxiv.org/abs/2610.12067) | 从多模态光谱预测 motif 先验，将其注入联合 2D–3D 去噪，并通过 MCTS 搜索扩散轨迹。 | 是“中间证据进入去噪过程”的重要近邻，不能声称该一般思想首次提出。本文拟区分于其 motif 存在性先验，重点研究 MS/MS 单峰到候选分子子图的对应监督及 2D 图扩散。 |

因此，本项目不主张首次进行谱图条件生成，也不主张首次将结构证据注入扩散。拟研究的差异在于：预训练时利用实验条件元数据组织跨条件结构对齐；对 MS/MS 峰建立**注释监督的局部结构对应**；并设计将该对应转化为**离散图反向转移校正**的算法。该定位仍需通过与相关方法的对照及消融验证。

---
