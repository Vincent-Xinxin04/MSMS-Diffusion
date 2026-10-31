# 基于碎片证据链监督的可控离散图扩散质谱结构解析方法

## 研究背景与方法动机

### 任务定义

本研究关注串联质谱（MS/MS）条件下的分子结构解析逆问题：给定待测分子的高分辨实验串联质谱与前体分子式，生成与观测实验数据高度相容的真实母体分子二维拓扑图。分子式确定了重原子的种类和数量，但无法确定化学键的拓扑连接；模型需要依据谱图碎裂特征恢复完整的分子图拓扑。该任务具有高度的多解病态性与不确定性：结构差异显著的同分异构体可能产生相似谱图，而同一种分子的解离碎裂表现又受碰撞能量与加合离子条件的剧烈调控。

### 两个核心问题

**问题一：全局谱图表示对峰级局部证据过于粗粒度。**  
将全谱汇聚为一个全局向量能够表征分子的宏观物化属性（如分子量、整体官能团类型），但抹杀了来自不同解离反应路径的局部结构线索，无法显式回答“哪个质谱峰支持母体中的哪一部分局域子结构”。同时，谱峰强度与其物理信息量紧密挂钩；单个峰往往存在多种同分异构的候选碎片解释，且同一个候选碎片也可能映射至母体分子中的多个自同构原子子集。因此，单纯依赖全局谱图表示难以有效利用峰级局部结构证据，必须在统一表征框架下建立显式的单峰及其碎片映射机制。

**问题二：常规全谱条件下的离散图反向去噪缺少碎片级局部结构引导。**  
现存的条件图扩散模型依据谱图特征逐步预测母体分子，但常规图去噪损失仅约束全局连接分布，未将质谱峰对应的候选碎片作为显式局部拓扑先验纳入反向去噪马尔可夫链。导致去噪网络在决定局部共价键类型时缺少物理约束。为此，我们利用外部碎片候选及其母体原子映射构造弱监督信号，训练依赖当前噪声状态的证据预测模块；在反向去噪采样过程中，该模块将局域拓扑证据转化为键类别概率的对数似然比软校正，显著增强生成结构与实验碎片的拓扑一致性。

### 方法思路与演进路线

针对上述问题，本研究围绕**“碎片证据链（Fragment Evidence Chain）”**这一核心灵魂，提出了两阶段由浅入深的扩散演进体系：**Version 1 与 Version 2 本质上都是以证据链为核心，分别代表了“局域证据链软引导扩散”与“级联证据链驱动局部到整体扩散”两个深度层次**：

1. **Version 1.0（局域碎片证据链引导扩散架构）**：
   * **局域证据链建模**：建立“质谱峰 $\to$ 候选碎片 $\to$ 母体局部原子/内部键/断键边界映射”的**局域碎片证据链**，通过多候选 Soft-Min 边缘化抵御外部注释的不确定性；
   * **证据链对扩散的软引导**：在离散图扩散各时间步，从证据链中预测局部原子覆盖度、内部键型和边界断键支持度，转化为对数似然比（LLR）偏置，以**全局统一时间衰减调度**软校正反向去噪 logits，实现证据链对离散图扩散的先验指导。
2. **Version 2.0（级联碎片证据链驱动扩散架构）**：
   * **级联证据链深化 (Evidence Chain DAG)**：显式注入加合离子与碰撞能量；通过中性丢失将局域证据链深化为**因果级联碎片证据链有向无环图**，利用母子图拓扑嵌套包含关系（$V_{\text{child}} \subset V_{\text{parent}}$）实现候选碎片的**几何自洽硬剪枝**，彻底消除假阳性候选；
   * **用级联证据链主导扩散过程 (Local-to-Global Diffusion)**：将证据链上的**碎片尺度参数**与**扩散时间步**进行高斯共振对齐，**直接用级联证据链指挥扩散的时空生成轨迹**——将质谱物理碎裂（“母体 $\to$ 级联中性丢失 $\to$ 局部核心”）在反向扩散中逆转为“**刚性耐碎核心优先锚定 $\to$ 沿证据链向外级联生长桥接 $\to$ 全局外围缝合与价态修剪**”，实现真正的局部到整体定向装配。

后续章节依次给出共有数学基础、Version 1.0 基础设计以及 Version 2.0 进阶设计的严格定义。

---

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
  * $X$ 的第 $i$ 行为原子 $i$ 元素种类的 One-hot 编码。在扩散全过程中 $X$ 保持已知固定，因此生成图严格保持重原子元素组成。
* **化学键邻接张量 $A \in \{0, 1\}^{n \times n \times d_e}$**：
  * $d_e = 5$：预定义的离散化学键类别总数（$0$: 无键, $1$: 单键, $2$: 双键, $3$: 叁键, $4$: 芳香键）；
  * $A_{ij} \in \{0, 1\}^{d_e}$：原子对 $(i, j)$ 之间连接键型的 One-hot 向量，满足无向对称性 $A_{ij, r} = A_{ji, r}$、类别互斥性 $\sum_{r=0}^{d_e-1} A_{ij, r} = 1$ 以及对角线无自环约束 $A_{ii, 0} = 1$。

---

## 2. 离散图扩散前向动力学 (Forward Discrete Diffusion)

### 2.0 扩散动力学核心思想：从连续高斯到离散图扰动

扩散模型的核心逻辑在于**“前向破坏信息、反向重建信息”**：
1. **前向加噪过程**：人为设计一个信息消散动力学，将清晰的分子结构在离散时间步 $t = 1, \dots, T$ 中逐步扰动，直至在 $t=T$ 退化为无序的纯噪声先验。
2. **反向去噪过程**：训练条件神经网络学习该随机过程的时间反演，从而能够从先验噪声中逐步抽丝剥茧，在谱图和碎片线索的引导下恢复出符合化学规律的分子图。

在传统图像扩散（如 DDPM）中，数据是连续的像素空间，通常叠加微小的高斯白噪声；而本任务中，前体分子式已固定了重原子集合 $X$（节点类型在扩散全过程中不加噪），生成的自由度全部集中在**原子对之间的化学键类型**。化学键属于离散类别（$0$: 无键, $1$: 单键, $2$: 双键, $3$: 叁键, $4$: 芳香键），无法叠加连续加性噪声，因此前向过程采用**离散状态空间上的马尔可夫转移核**，通过“类别状态转移”实现结构扰动；且对角线固定为无键（无自环），无向边保持对称。

---

### 2.1 累积转移核与边缘分布先验

对离散时间步 $t \in \{1, \dots, T\}$，单步转移由行随机矩阵 $Q^t \in \mathbb{R}^{d_e \times d_e}$ 驱动。令 $\boldsymbol{\pi}_E$ 为训练集键类别边缘分布，则：
$$Q^t = (1-\beta_t)I + \beta_t\mathbf{1}_{d_e}\boldsymbol{\pi}_E^\top, \qquad \bar{Q}^t = Q^1Q^2\cdots Q^t = \bar{\alpha}_t I +(1-\bar{\alpha}_t)\mathbf{1}_{d_e}\boldsymbol{\pi}_E^\top$$
$$q(a_{ij}^t \mid a_{ij}^0) = \operatorname{Cat}\!\left(a_{ij}^t; a_{ij}^0\bar{Q}^t\right)$$

#### 符号与参数定义：
* $a_{ij}^0 \in \{0, 1\}^{d_e}$：初始干净图上原子对 $(i, j)$ 的边类别 One-hot 向量；
* $a_{ij}^t \in \{0, 1\}^{d_e}$：时间步 $t$ 时加噪图上原子对 $(i, j)$ 的边类别 One-hot 向量；
* $Q^t \in \mathbb{R}^{d_e \times d_e}$：从步 $t-1$ 到步 $t$ 的单步类别转移矩阵，其中 $Q^t_{uv} = P(a_{ij}^t = v \mid a_{ij}^{t-1} = u)$，且 $\beta_t=1-\bar\alpha_t/\bar\alpha_{t-1}$；
* $\bar{Q}^t \in \mathbb{R}^{d_e \times d_e}$：从初始步 $0$ 到当前步 $t$ 的累积转移矩阵；
* $\boldsymbol{\pi}_E \in \Delta^{d_e-1}$：训练集化学键类别的经验边缘分布，满足 $\sum_r \pi_{E,r}=1$；
* $I \in \mathbb{R}^{d_e \times d_e}$：单位矩阵，表示保留上一时刻类别的概率权重；
* $\mathbf{1}_{d_e} \in \mathbb{R}^{d_e}$：全 1 列向量；
* $\bar{\alpha}_t \in [0, 1]$：时间步 $t$ 处保留原始结构信息的余弦衰减因子；
* $\bar{\beta}_t = 1 - \bar{\alpha}_t$：向数据边缘分布 $\boldsymbol{\pi}_E$ 发生随机转移的累计噪声比例；
* $T$：扩散总步数；
* $s$：余弦噪声调度的偏移量。

#### 公式机理解释：
1. **单步转移矩阵 $Q^t$ 的构造与化学先验**：
   矩阵乘积项 $\mathbf{1}_{d_e}\boldsymbol{\pi}_E^\top$ 构成一个每一行均为 $\boldsymbol{\pi}_E^\top$ 的全秩为 1 的矩阵。因此，$Q^t$ 的物理含义非常直观：在从步 $t-1$ 到步 $t$ 时，原子对 $(i, j)$：
   * 以 $1-\beta_t$ 的概率**保留上一时刻的原键型**；
   * 以 $\beta_t$ 的概率**遗忘历史，直接从真实分子库的键型经验分布 $\boldsymbol{\pi}_E$ 中重抽样**。
   > **为何采用经验边缘分布 $\boldsymbol{\pi}_E$ 而非均匀分布（Uniform）？**  
   > 分子图中“无键”（稀疏性）占据了绝大多数比例（通常 >85%）。若向均匀分布转移，噪声图中将充斥大量化学不合法的密集三键与芳香键，严重背离真实分子的稀疏特性；采用 $\boldsymbol{\pi}_E$ 作为扩散极限先验，既消除了原图拓扑信息，又保留了自然的化学稀疏性先验。

2. **核心采样公式：$q(a_{ij}^t \mid a_{ij}^0) = \operatorname{Cat}\!\left(a_{ij}^t; a_{ij}^0\bar{Q}^t\right)$ 的深层机理与化学实例**：
   * **$\operatorname{Cat}(x; \mathbf{p})$ 的数学定义**：
     $\operatorname{Cat}$ 表示**离散类别分布（Categorical Distribution）**，参数为概率单纯形向量 $\mathbf{p} = [p_0, p_1, \dots, p_{d_e-1}] \in \Delta^{d_e-1}$（满足 $p_r \ge 0$ 且 $\sum_r p_r = 1$）。随机变量 $x$ 落在化学键类别 $r$ 的概率即为 $P(x=r) = p_r$。
   * **真实化学键加噪演化实例（对乙酰氨基酚 Acetaminophen, $\text{C}_8\text{H}_9\text{NO}_2$）**：
     考虑对乙酰氨基酚中的羰基碳氧共价键 $(C_9, O_{10})$。在基态纯净分子图 $G^0$ 中，该键为**双键（类别 $r=2$）**，其 One-hot 行向量严格表示为：
     $$a_{9,10}^0 = [0, 0, 1, 0, 0]$$
     当 One-hot 向量右乘累积转移矩阵 $\bar{Q}^t$ 时，线性代数性质保证其等价于直接提取出矩阵 $\bar{Q}^t$ 的第 2 行（索引从 0 起算）：
     $$a_{9,10}^0 \bar{Q}^t = [0, 0, 1, 0, 0] \begin{bmatrix}
     \bar{Q}_{0,0}^t & \bar{Q}_{0,1}^t & \cdots & \bar{Q}_{0,4}^t \\
     \bar{Q}_{1,0}^t & \bar{Q}_{1,1}^t & \cdots & \bar{Q}_{1,4}^t \\
     \mathbf{\bar{Q}_{2,0}^t} & \mathbf{\bar{Q}_{2,1}^t} & \cdots & \mathbf{\bar{Q}_{2,4}^t} \\
     \bar{Q}_{3,0}^t & \bar{Q}_{3,1}^t & \cdots & \bar{Q}_{3,4}^t \\
     \bar{Q}_{4,0}^t & \bar{Q}_{4,1}^t & \cdots & \bar{Q}_{4,4}^t
     \end{bmatrix} = \left[ \bar{Q}_{2,0}^t, \bar{Q}_{2,1}^t, \bar{Q}_{2,2}^t, \bar{Q}_{2,3}^t, \bar{Q}_{2,4}^t \right]$$
     根据累积转移核定义 $\bar{Q}^t = \bar{\alpha}_t I + (1-\bar{\alpha}_t)\mathbf{1}_{d_e}\boldsymbol{\pi}_E^\top$，该条件转移概率行向量严格展开为：
     $$\bar{Q}_{2,:}^t = \bar{\alpha}_t \cdot [0, 0, 1, 0, 0] + (1-\bar{\alpha}_t) \cdot [\pi_{E,0}, \pi_{E,1}, \pi_{E,2}, \pi_{E,3}, \pi_{E,4}]$$
     设训练集化学键统计边缘分布为 $\boldsymbol{\pi}_E = [0.880, 0.080, 0.015, 0.001, 0.024]$（对应自然界分子中无键占绝大多数的稀疏性）。当扩散前向演化进行至时间步 $t$（对应余弦保留率 $\bar{\alpha}_t = 0.60$）时：
     $$a_{9,10}^0 \bar{Q}^t = 0.60 \times [0, 0, 1, 0, 0] + 0.40 \times [0.880, 0.080, 0.015, 0.001, 0.024] = [0.352, 0.032, 0.606, 0.0004, 0.0096]$$
     **化学物理意义**：此时该原子对保留为原始羰基双键的概率为 $60.6\%$，但已有 $35.2\%$ 的概率退化为无键断裂状态，有 $3.2\%$ 的概率突变为单键。从该多项参数分布 $\operatorname{Cat}(a_{9,10}^t; a_{9,10}^0 \bar{Q}^t)$ 中单次抽样即可得到加噪状态 $a_{9,10}^t$。
   * **时间复杂度优势：$\mathcal{O}(1)$ 常数时间闭式加噪**：
     不同于传统序列马尔可夫链需迭代 $t$ 次矩阵连乘抽样，该解析形式使得任意高噪声时间步 $t$ 的边张量 $A^t$ 均可在常数时间 $\mathcal{O}(1)$ 内独立、并行采样完成，为大规模分子扩散的高效批量训练提供了算法基础。

3. **归一化余弦调度（Cosine Schedule）**：
   令 $f(t)=\cos^2\!\left(\frac{\pi}{2}\frac{t/T+s}{1+s}\right)$，则 $\bar{\alpha}_t = \frac{f(t)}{f(0)}$，满足 $\bar{\alpha}_0=1, \bar{\alpha}_T\approx 0$。  
   相比线性调度在早期过快破坏信息，余弦调度曲线在 $t=0$ 与 $t=T$ 处导数平缓，保证了分子拓扑在早期阶段的微观细节平滑退化，在后期噪声阶段平稳过渡至先验分布。

---

### 2.2 理论闭式反向后验 (Analytic Reverse Posterior)

#### 1. 核心动机：为什么需要条件反向后验？
扩散模型的终极目标是**反向去噪**，即在离散时间步从加噪状态 $a_{ij}^t$ 倒退恢复到上一状态 $a_{ij}^{t-1}$。
* **无条件后验的不可行性**：若只给定当前的噪声观测 $a_{ij}^t$，真实的单步反向后验 $q(a_{ij}^{t-1} \mid a_{ij}^t)$ 是**不可计算的（Intractable）**，因为要想知道噪声从何而来，必须对整个数据集所有的可能分子图 $a_{ij}^0$ 进行积分或遍历边际化；
* **引入条件打破僵局**：令人惊奇的是，如果额外**以初始时刻的干净边类别 $a_{ij}^0 = w$ 作为已知条件**，根据马尔可夫链的贝叶斯定理，后验概率 $q(a_{ij}^{t-1} \mid a_{ij}^t, a_{ij}^0)$ 就存在**极其简洁、严格可计算的闭式解析解**。

---

#### 2. 闭式解定义与符号系统
在给定真实干净边类别 $a_{ij}^0 = w$ 的条件下，单步反向后验具有严格闭式解：
$$H_{ij}^t(u \mid v, w) \triangleq q(a_{ij}^{t-1} = u \mid a_{ij}^t = v, a_{ij}^0 = w) = \frac{Q^t_{u, v} \bar{Q}^{t-1}_{w, u}}{\bar{Q}^t_{w, v}}$$

* $w \in \{0, \dots, d_e-1\}$：**真实起点**，即初始时刻 $0$ 处的真实干净边类别（Ground Truth）；
* $v \in \{0, \dots, d_e-1\}$：**当前终点**，即时间步 $t$ 处观察到的当前加噪边类别；
* $u \in \{0, \dots, d_e-1\}$：**中间候选**，即待推算评估的上一时刻 $t-1$ 处的边类别；
* $H_{ij}^t(u \mid v, w)$：反向转移后验概率 $P(a_{ij}^{t-1}=u \mid a_{ij}^t=v, a_{ij}^0=w)$；
* $Q^t_{u, v}$：单步前向转移概率，即已知 $t-1$ 步状态为 $u$，经过 1 步转移到 $t$ 步状态 $v$ 的概率；
* $\bar{Q}^{t-1}_{w, u}$：累积前向转移概率，即从干净起点 $w$ 累积加噪 $t-1$ 步到达中间状态 $u$ 的概率；
* $\bar{Q}^t_{w, v}$：累积前向转移概率，即从干净起点 $w$ 累积加噪 $t$ 步到达最终状态 $v$ 的概率。

---

#### 3. 几何与物理直观：“路径概率法”
该公式在形式上极为直观，本质是**“特定经过路径概率”除以“所有到达路径的总概率”**：

$$\begin{array}{rcccl}
t=0 & \longrightarrow & t-1 & \longrightarrow & t \\
w & \xrightarrow{\bar{Q}^{t-1}_{w, u}} & u & \xrightarrow{Q^t_{u, v}} & v
\end{array}$$

*(其中 $w$ 为初始真实类别，$u$ 为 $t-1$ 步候选类别，$v$ 为 $t$ 步当前观测类别)*

* **分子 $Q^t_{u, v} \bar{Q}^{t-1}_{w, u}$（特定路径概率）**：  
  表示从初始真实类别 $w$ 出发，先在前 $t-1$ 步恰好转移到类别 $u$（概率 $\bar{Q}^{t-1}_{w, u}$），紧接着在第 $t$ 步从 $u$ 突变到当前观测状态 $v$（概率 $Q^t_{u, v}$）。两者相乘就是“指定经过中间节点 $u$ 到达 $v$”的路径联合概率。
* **分母 $\bar{Q}^t_{w, v}$（全路径归一化常数）**：  
  根据矩阵乘法的行全概率公式，$\bar{Q}^t_{w, v} = \sum_{u'=0}^{d_e-1} \bar{Q}^{t-1}_{w, u'} Q^t_{u', v}$。分母正是所有能够从初始 $w$ 到达最终 $v$ 的路径概率之和。
* **比值结论**：  
  特定路径概率除以所有路径总概率，恰好回答了：“**既然我们已经知道分子键最初是 $w$、且现在加噪到了 $v$，那么它在上一时刻 $t-1$ 刚好处于候选状态 $u$ 的概率是多少？**”

---

#### 4. 严密的数学推导 (Step-by-step Derivation)
根据条件概率公式与贝叶斯定理：
$$q(a^{t-1}=u \mid a^t=v, a^0=w) = \frac{q(a^t=v, a^{t-1}=u, a^0=w)}{q(a^t=v, a^0=w)}$$

将联合分布链式展开：
$$= \frac{q(a^t=v \mid a^{t-1}=u, a^0=w) \cdot q(a^{t-1}=u \mid a^0=w) \cdot q(a^0=w)}{q(a^t=v \mid a^0=w) \cdot q(a^0=w)}$$

1. 分子与分母中的边缘先验 $q(a^0=w)$ 相消；
2. **利用前向马尔可夫链的无后效性（条件独立性）**：当给定时间步 $t-1$ 的状态时，未来时间步 $t$ 的状态与初始步 $0$ 条件独立，即：
   $$q(a^t=v \mid a^{t-1}=u, a^0=w) = q(a^t=v \mid a^{t-1}=u) = Q^t_{u, v}$$
3. 根据第 2.1 节累积转移定义：
   $$q(a^{t-1}=u \mid a^0=w) = \bar{Q}^{t-1}_{w, u}, \qquad q(a^t=v \mid a^0=w) = \bar{Q}^t_{w, v}$$

代入即严格闭式得证：
$$q(a^{t-1}=u \mid a^t=v, a^0=w) = \frac{Q^t_{u, v} \bar{Q}^{t-1}_{w, u}}{\bar{Q}^t_{w, v}} = H_{ij}^t(u \mid v, w)$$

---

## 3. Version 1.0 架构：基于局域碎片证据链软引导的离散图扩散 (Local Evidence-Chain Guided Discrete Graph Diffusion)

Version 1.0 确立了“质谱峰 $\to$ 候选碎片 $\to$ 母体原子映射”的局域碎片证据链建模体系。整体流程由**跨条件谱图多尺度预训练**与**局域证据链弱监督图扩散**两个阶段组成：
* **前一阶段**：从多碰撞能量实验谱图中学习可迁移的全局全谱表征与逐峰局部上下文表征；
* **后一阶段**：以谱图和分子式为条件，利用局域证据链提取的三元结构矩阵（原子共属矩阵、内部键型张量、断键边界矩阵）进行多候选弱监督学习，并将其转化为对数似然比（LLR）软校正偏置，以全局统一时间衰减调度参与离散扩散反向去噪。真实分子结构和外部注释仅用于训练监督，推理时不作为输入。

---

### 3.1 跨条件谱图预训练与多尺度表征空间 (Cross-Condition Spectrum Representation Learning)

#### 1. 谱图连续张量化与高频位置编码
输入样本包含分子 $i$ 在实验碰撞能量条件 $c$ 下测得的串联质谱 $S_i^{(c)} \in \mathbb{R}^{K_i \times 2}$。第 $k$ 个谱峰由连续质荷比与归一化相对强度二元组表示：$\mathbf{p}_{ik} = (m_{ik}, I_{ik}) \in \mathbb{R}^+ \times [0, 1]$。
为了突破连续浮点数值对神经网络高频分辨能力的限制，模型对质荷比采用**高频正弦/余弦位置编码 (Sinusoidal Positional Encoding)**，对相对强度采用对数压缩与线性投影：
$$\operatorname{PE}_{2j}(m_{ik}) = \sin\left(\frac{m_{ik}}{10000^{2j/d}}\right), \qquad \operatorname{PE}_{2j+1}(m_{ik}) = \cos\left(\frac{m_{ik}}{10000^{2j/d}}\right), \quad j \in \left\{0, \dots, \frac{d}{4}-1\right\}$$
$$\mathbf{e}_{ik}^{(0)} = \mathbf{W}_{\text{mz}} \operatorname{PE}(m_{ik}) + \mathbf{W}_{\text{int}} \left[\log(I_{ik} + \epsilon_{\text{int}}), \ I_{ik}\right]^\top + \mathbf{b}_{\text{peak}} \in \mathbb{R}^d$$
其中 $\mathbf{W}_{\text{mz}} \in \mathbb{R}^{d \times (d/2)}$，$\mathbf{W}_{\text{int}} \in \mathbb{R}^{d \times 2}$ 为可学习线性投影矩阵。

#### 2. 双向自注意力谱图编码器
在谱峰序列头部拼接可学习的全局汇聚虚拟节点（CLS Token）$\mathbf{z}_{\text{cls}} \in \mathbb{R}^d$，构成初始序列矩阵 $\mathbf{E}_i^{(0)} = [\mathbf{z}_{\text{cls}}, \mathbf{e}_{i, 1}^{(0)}, \dots, \mathbf{e}_{i, K_i}^{(0)}]^\top \in \mathbb{R}^{(K_i+1) \times d}$。经 $L_{\text{spec}}$ 层多头自注意力 Transformer 交互：
$$\mathbf{E}_i^{(l+1)} = \operatorname{TransformerBlock}\left(\mathbf{E}_i^{(l)}\right), \quad l \in \{0, \dots, L_{\text{spec}}-1\}$$
编码器输出解耦为全局表征与局部逐峰表征：
$$\left(\mathbf{z}_i^{(c)}, H_i^{(c)}\right) = \operatorname{Enc}\left(S_i^{(c)}\right)$$
* $\mathbf{z}_i^{(c)} = \mathbf{E}_{i, 0}^{(L_{\text{spec}})} \in \mathbb{R}^d$：**全局全谱上下文向量**，汇聚整体质量分布、特征裂解指纹与官能团宏观拓扑；
* $H_i^{(c)} = [\mathbf{h}_{i1}^{(c)}, \mathbf{h}_{i2}^{(c)}, \dots, \mathbf{h}_{iK_i}^{(c)}]^\top = \mathbf{E}_{i, 1:K_i+1}^{(L_{\text{spec}})} \in \mathbb{R}^{K_i \times d}$：**逐峰上下文表示矩阵**，每一行 $\mathbf{h}_{ik}^{(c)} \in \mathbb{R}^d$ 既保留该峰自身的质荷比和强度属性，又融合了与其他所有碎片峰之间的中性丢失依赖关系。

#### 3. 预训练自监督损失函数体系
预训练联合优化三项目标：
$$\mathcal L_{\mathrm{pre}}=
\lambda_{\mathrm{align}}\mathcal L_{\mathrm{align}}+
\lambda_{\mathrm{cross}}\mathcal L_{\mathrm{cross}}+
\lambda_{\mathrm{mask}}\mathcal L_{\mathrm{mask}}$$

* **$\mathcal{L}_{\mathrm{align}}$（图—谱跨模态对比对齐损失）**：  
  采用分子图编码器 $\operatorname{GNN}(G_i^0) \to \mathbf{g}_i \in \mathbb{R}^d$ 提取分子图全局向量。在一批 $B$ 个分子图与谱图对中，采用 InfoNCE 对比损失对齐潜空间度量：
  $$\mathcal{L}_{\mathrm{align}} = -\frac{1}{B} \sum_{i=1}^B \log \frac{\exp\left(\operatorname{sim}\left(\mathbf{z}_i, \mathbf{g}_i\right)/\tau_{\text{align}}\right)}{\sum_{j=1}^B \exp\left(\operatorname{sim}\left(\mathbf{z}_i, \mathbf{g}_j\right)/\tau_{\text{align}}\right)}$$
  其中 $\operatorname{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$ 为余弦相似度，$\tau_{\text{align}} > 0$ 为温度超参数。
* **$\mathcal{L}_{\mathrm{cross}}$（同分子跨碰撞能量一致性损失）**：  
  同一分子在不同碰撞能量 $c_1, c_2$ 下测得的质谱应指向相同的分子骨架拓扑。通过拉近同分子不同能量谱图全谱表征的距离，增强特征对仪器参数的鲁棒性：
  $$\mathcal{L}_{\mathrm{cross}} = \frac{1}{B} \sum_{i=1}^B \left(1 - \operatorname{sim}\left(\mathbf{z}_i^{(c_1)}, \mathbf{z}_i^{(c_2)}\right)\right)$$
* **$\mathcal{L}_{\mathrm{mask}}$（掩码峰自监督重构损失）**：  
  随机选取 $15\%$ 的谱峰索引集合 $\mathcal{M}_i \subset \{1, \dots, K_i\}$，用可学习掩码向量 $\mathbf{e}_{\text{mask}}$ 替代其输入，要求模型基于上下文注意力重构被遮蔽峰的物理属性：
  $$\mathcal{L}_{\mathrm{mask}} = \frac{1}{|\mathcal{M}_i|} \sum_{k \in \mathcal{M}_i} \left[ \left\|\widehat{m}_{ik} - m_{ik}\right\|_2^2 + \lambda_{\text{int}} \left\|\widehat{I}_{ik} - I_{ik}\right\|_2^2 \right]$$
  迫使逐峰嵌入 $H_i$ 深度内化峰间质量差（中性丢失）的物理裂解规律。

---

### 3.2 局域碎片证据链的三元矩阵建模与化学实例 (Matrix Formulation of Evidence Chains & Chemical Exemplar)

#### 1. 贯穿化学实例：对乙酰氨基酚 (Acetaminophen, $\text{C}_8\text{H}_9\text{NO}_2$, 重原子数 $n=11$)
为了严密阐释矩阵建模过程，本节以经典药物分子**对乙酰氨基酚 (Acetaminophen / Paracetamol)** 作为贯穿全节的化学实例：
* **分子式**：$\text{C}_8\text{H}_9\text{NO}_2$（单同位素质量 $151.0633 \ \text{Da}$，重原子总数 $n=11$）；
* **重原子拓扑标号约定**：
  * $C_1 \sim C_6$：对位取代苯环碳原子（编号 $1 \sim 6$）；
  * $O_7$：酚羟基氧原子（编号 $7$，共价连接于 $C_1$）；
  * $N_8$：酰胺基氮原子（编号 $8$，共价连接于 $C_4$）；
  * $C_9$：乙酰基羰基碳原子（编号 $9$，共价连接于 $N_8$）；
  * $O_{10}$：乙酰基羰基氧原子（编号 $10$，与 $C_9$ 形成共价双键）；
  * $C_{11}$：乙酰基末端甲基碳原子（编号 $11$，共价连接于 $C_9$）。
* **特征质谱峰与化学解离机制**：
  在正离子模式下，质子化准分子离子 $[\text{M}+\text{H}]^+$（$m/z = 152.0712$）经碰撞诱导解离（CID），最显著的碎片峰之一位于 **$m/z = 110.0604$**。该过程发生**酰胺键 $(N_8, C_9)$ 的均裂/异裂**，脱除中性乙烯酮分子（$\text{CH}_2=\text{C}=\text{O}$，丢失质量 $42.0106 \ \text{Da}$），生成稳定的**4-氨基苯酚阳离子 $[\text{C}_6\text{H}_7\text{NO}+\text{H}]^+$**。
* **重原子集合分割**：
  * 峰 $k$ 对应的真实碎片子图包含重原子集合：$V_k = \{1, 2, 3, 4, 5, 6, 7, 8\}$（$|V_k| = 8$）；
  * 母体分子中未包含在该碎片中的剩余原子集合：$\bar{V}_k = \{1, \dots, n\} \setminus V_k = \{9, 10, 11\}$（$|\bar{V}_k| = 3$）；
  * 定义碎片原子归属指示向量 $\mathbf{v}_k \in \{0, 1\}^{11}$：
    $$\mathbf{v}_k = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]^\top$$

#### 2. 三元结构矩阵与张量的严格代数定义

基于指示向量 $\mathbf{v}_k$ 与母体分子基准图 $G^0 = (X, A^0)$，定义局域碎片证据链的三元矩阵结构：

##### (1) 原子共属矩阵 (Atom Membership Matrix) $M_k \in \{0, 1\}^{n \times n}$
定义为指示向量 $\mathbf{v}_k$ 的自外积矩阵：
$$M_k = \mathbf{v}_k \mathbf{v}_k^\top \in \{0, 1\}^{n \times n}, \qquad M_{k, uv} = \mathbb{I}(u \in V_k) \cdot \mathbb{I}(v \in V_k)$$
* **矩阵形态与化学含义**：在对乙酰氨基酚示例中，$M_k$ 呈现严密的分块矩阵形态：
  $$M_k = \begin{bmatrix}
  \mathbf{1}_{8 \times 8} & \mathbf{0}_{8 \times 3} \\
  \mathbf{0}_{3 \times 8} & \mathbf{0}_{3 \times 3}
  \end{bmatrix}$$
  对任意属于 4-氨基苯酚局域的原子对（例如苯环原子与氨基氮 $(C_4, N_8)$），$M_{k, 4, 8} = 1$；而任何涉及甲基或羰基的原子对（如 $(C_4, C_9)$），$M_{k, 4, 9} = 0$。该矩阵严格界定了质谱峰在母体分子上的局域原子覆盖。

##### (2) 碎片内部键型张量 (Intra-Fragment Bond Tensor) $\mathcal{A}_k^{\text{intra}} \in \{0, 1\}^{n \times n \times d_e}$
定义为原子共属矩阵与母体初始化学键 One-hot 邻接张量 $A^0$ 的哈达玛乘积（逐元素相乘）：
$$\mathcal{A}_{k, uv, r}^{\text{intra}} = M_{k, uv} \cdot A_{uv, r}^0, \qquad r \in \{0, \dots, d_e-1\}$$
* **矩阵形态与化学含义**：只有当原子 $u, v$ 同时位于碎片内部（$M_{k, uv}=1$）时，才继承母体分子的真实化学键类型（例如芳香键 $A_{1,2,4}^0=1$、酚羟基单键 $A_{1,7,1}^0=1$、芳香单键 $A_{4,8,1}^0=1$）；跨越碎片边界或完全在碎片外部的原子对元素全被强制置为无键（$r=0$）。

##### (3) 母体边界断键矩阵 (Cleavage Boundary Matrix) $B_k \in \{0, 1\}^{n \times n}$
令母体图共价连接二值邻接矩阵为 $A^{\text{adj}} \in \{0, 1\}^{n \times n}$，其元素为 $A_{uv}^{\text{adj}} = \sum_{r=1}^{d_e-1} A_{uv, r}^0$（存在共价键则为 1，无键为 0）。边界断键矩阵定义为母体邻接矩阵与割集指示矩阵的哈达玛乘积：
$$B_k = A^{\text{adj}} \odot \left( \mathbf{v}_k (\mathbf{1}_n - \mathbf{v}_k)^\top + (\mathbf{1}_n - \mathbf{v}_k) \mathbf{v}_k^\top \right)$$
展开其元素标量表达式：
$$B_{k, uv} = A_{uv}^{\text{adj}} \cdot \mathbb{I}\Big(\mathbb{I}(u \in V_k) \ne \mathbb{I}(v \in V_k)\Big) = A_{uv}^{\text{adj}} \cdot \Big( v_{k, u}(1 - v_{k, v}) + (1 - v_{k, u})v_{k, v} \Big)$$
* **矩阵形态与化学含义**：该定义要求原子对 $(u, v)$ 同时满足两个充要条件：
  1. 母体分子中原子 $u$ 与 $v$ 之间**存在真实共价键**（$A_{uv}^{\text{adj}} = 1$）；
  2. 原子的从属关系**恰好一内一外**（异或逻辑，即割集边）。
  在对乙酰氨基酚示例中，跨越碎片 $V_k$（4-氨基苯酚）与离去基团 $\bar{V}_k$（乙酰基）的化学键**物理上仅有一条酰胺共价单键 $(N_8, C_9)$**。因此边界矩阵的具体数值极其稀疏且精准：
  $$B_{k, 8, 9} = B_{k, 9, 8} = 1, \qquad \forall (u, v) \notin \{(8, 9), (9, 8)\}, \ B_{k, uv} = 0$$
  这在代数上严格刻画了碰撞诱导解离过程中发生物理断裂的共价单键。

---

### 3.2.1 建模改进草案：先判断原子归属，再判断原子对关系

> **方案讨论稿，尚未实现到训练代码。** 下面用 4 个原子把目标矩阵和概率矩阵直接列出来。

设母体是一条简单链，峰 $k$ 对应的碎片包含 A、B、C，不包含 D：

```text
母体：A — B — C — D
碎片：A — B — C
```

矩阵行列顺序都是 A、B、C、D。`S` 表示单键，`0` 表示无键。$M=vv^T$ 保留对角线上的原子归属 1；其他矩阵中的 `-` 表示对角线，训练时不把自原子对计入损失。

#### 一、候选映射给出的三个目标矩阵

原子归属向量：

```text
v = [1, 1, 1, 0]
```

两个原子是否都在碎片里的共属矩阵 $M=vv^T$：

```text
M =       A  B  C  D
      A [ 1  1  1  0 ]
      B [ 1  1  1  0 ]
      C [ 1  1  1  0 ]
      D [ 0  0  0  0 ]
```

注意 A、C 的共属值为 1，但 A、C 之间没有直接键。内部键矩阵还要再看母体键图：

```text
A_intra = A  B  C  D
      A [ -  S  0  0 ]
      B [ S  -  S  0 ]
      C [ 0  S  -  0 ]
      D [ 0  0  0  - ]
```

边界矩阵只标出“恰好一端在碎片内，并且母体里确实有键”的原子对：

```text
B_boundary = A  B  C  D
          A [ -  0  0  0 ]
          B [ 0  -  0  0 ]
          C [ 0  0  -  1 ]
          D [ 0  0  1  - ]
```

所以 C—D 是边界键；A—D 虽然一内一外，但母体里没有这条键，因此边界值为 0。

#### 二、模型先预测原子归属概率

训练时，候选映射提供上面的 0/1 向量。模型学习输出每个原子属于峰碎片的概率。例如：

```text
p = [0.95, 0.90, 0.80, 0.10]
      A     B     C     D
```

由这个向量计算三种原子对状态。下面矩阵中的对角线省略；每个非对角位置都有：

```text
Q_in + Q_cross + Q_out = 1
```

两个原子都在碎片内的概率：

```text
Q_in =       A      B      C      D
         A [  -   0.855  0.760  0.095 ]
         B [0.855   -    0.720  0.090 ]
         C [0.760 0.720    -    0.080 ]
         D [0.095 0.090 0.080    -   ]
```

恰好一个原子在碎片内的概率：

```text
Q_cross =    A      B      C      D
         A [  -   0.140  0.230  0.860 ]
         B [0.140   -    0.260  0.820 ]
         C [0.230 0.260    -    0.740 ]
         D [0.860 0.820 0.740    -   ]
```

两个原子都在碎片外的概率：

```text
Q_out =      A      B      C      D
         A [  -   0.005  0.010  0.045 ]
         B [0.005   -    0.020  0.090 ]
         C [0.010 0.020    -    0.180 ]
         D [0.045 0.090 0.180    -   ]
```

例如 C—D：`0.080 + 0.740 + 0.180 = 1`。它最可能跨越碎片边界，但这还不能说明 C—D 一定有键。

#### 三、再预测对应关系下的键类别

对 `Q_in` 较大的原子对，模型预测内部键类别；对 `Q_cross` 较大的原子对，模型预测跨界键类别。两种预测都包含“无键”类别。

例如，假设跨界键头给出：

```text
P(母体有键 | 跨界)：C—D = 0.95，A—D = 0.10
```

则边界键支持约为：

```text
C—D：Q_cross(C,D) × 0.95 = 0.740 × 0.95 = 0.703
A—D：Q_cross(A,D) × 0.10 = 0.860 × 0.10 = 0.086
```

虽然 A—D 很可能一内一外，但模型认为它们之间没有键，所以边界支持仍然低。原来的矩阵由这些条件概率得到：

```text
M_hat       = Q_in
A_intra_hat = Q_in × P(内部键类别)
B_hat       = Q_cross × P(跨界键类别为任意有键类别)
```

“两个原子都在外面”的 `Q_out` 不产生这张峰的内部键或边界键证据。

#### 训练和评估

训练时，分别用候选映射监督原子归属；只在两个原子都属于碎片的原子对上计算内部键损失；只在恰好一个原子属于碎片的原子对上计算边界键损失，并对真实跨界键加权。多个候选和对称映射仍可用 Soft-Min 做软选择，但这个权重只是当前训练目标下的软分配，不保证候选就是真实碎片。

这个结构预计能减少三个独立矩阵相互矛盾的情况。它仍不能自动保证碎片连通、分子价态合法或候选注释正确。评估时应分别看原子归属 F1、内部键型准确率、边界键精确率/召回率、置信度校准和最终结构解析指标。

---

### 3.3 多候选多映射弱监督与 Soft-Min 边缘化损失 (Weak Supervision & Soft-Min Marginalization)

在实际质谱结构解析任务中，测试阶段并无真实母体图；训练阶段外部注释算法（如 CFM-ID、MetFrag）对实验峰 $k$ 往往给出包含大量假阳性异构体在内的**候选碎片集合 $\mathcal{C}_{ik} = \{c_1, \dots, c_{|\mathcal{C}_{ik}|}\}$**。每个候选碎片 $c$ 在母体图上因对称性可能对应多个自同构**原子映射集合 $\mathcal{O}_{ikc} = \{o_1, \dots, o_{|\mathcal{O}_{ikc}|}\}$**。

#### 1. 单映射三元结构预测损失
对于候选 $c$ 的特定原子映射 $o$，设其对应的三元标签矩阵分别为 $M^{(ikco)}, A^{\text{intra}, (ikco)}, B^{(ikco)}$。在扩散时间步 $t$ 下，模型预测的三元概率张量分别为 $\hat{M}_k^t \in [0, 1]^{n \times n}$、$\hat{\mathcal{B}}_k^t \in \Delta^{n \times n \times d_e}$、$\hat{C}_k^t \in [0, 1]^{n \times n}$。单映射预测损失 $\ell_{ikco}^t$ 由三项构成：
$$\ell_{ikco}^{t} = \lambda_M \ell_{\mathrm{member},ikco}^{t} + \lambda_A \ell_{\mathrm{bond},ikco}^{t} + \lambda_B \ell_{\mathrm{boundary},ikco}^{t}$$

* **原子共属二元交叉熵损失 $\ell_{\mathrm{member}}$**：
  $$\ell_{\mathrm{member},ikco}^{t} = -\frac{1}{|\mathcal{P}|} \sum_{(u, v) \in \mathcal{P}} \left[ M_{uv}^{(ikco)} \log(\hat{m}_{k, uv}^t + \epsilon) + (1 - M_{uv}^{(ikco)}) \log(1 - \hat{m}_{k, uv}^t + \epsilon) \right]$$
  其中 $\mathcal{P} = \{(u, v) \mid 1 \le u < v \le n\}$ 为所有无序原子对集合，$|\mathcal{P}| = \frac{n(n-1)}{2}$。
* **碎片内部键型掩码交叉熵损失 $\ell_{\mathrm{bond}}$**：
  $$\ell_{\mathrm{bond},ikco}^{t} = -\frac{\sum_{(u, v) \in \mathcal{P}} M_{uv}^{(ikco)} \sum_{r=0}^{d_e-1} A_{uv, r}^0 \log(\hat{b}_{k, uv, r}^t + \epsilon)}{\sum_{(u, v) \in \mathcal{P}} M_{uv}^{(ikco)} + \epsilon}$$
  通过原子共属矩阵 $M_{uv}^{(ikco)}$ 作为布尔掩码，确保内部键型分类损失仅在碎片内部原子对上计算。
* **边界断键加权交叉熵损失 $\ell_{\mathrm{boundary}}$**：
  考虑到分子中绝大多数原子对非割集边界键（正负样本极度不平衡，正样本通常仅 1~2 个键），引入正样本加权因子 $\alpha_{\text{pos}} = \frac{|\mathcal{P}| - \sum B_{uv}}{\sum B_{uv} + \epsilon}$：
  $$\ell_{\mathrm{boundary},ikco}^{t} = -\frac{1}{|\mathcal{P}|} \sum_{(u, v) \in \mathcal{P}} \left[ \alpha_{\text{pos}} B_{uv}^{(ikco)} \log(\hat{c}_{k, uv}^t + \epsilon) + (1 - B_{uv}^{(ikco)}) \log(1 - \hat{c}_{k, uv}^t + \epsilon) \right]$$

#### 2. Soft-Min 多候选边缘化损失函数
为了抵抗外部注释库中的假阳性候选，定义整体峰—碎片边缘化损失：
$$\mathcal L_{\mathrm{frag}} = -\mathbb{E}_{i,t,G^t}\frac{1}{|\mathcal K_i^+|} \sum_{k\in\mathcal K_i^+} \log\left[ \frac{1}{|\mathcal C_{ik}|} \sum_{c\in\mathcal C_{ik}} \frac{1}{|\mathcal O_{ikc}|} \sum_{o\in\mathcal O_{ikc}}\exp(-\ell_{ikco}^{t}) \right]$$

#### 3. 数学推导与自适应梯度机制（抗噪自提纯证明）
对模型参数 $\theta$ 求损失梯度：
$$\nabla_\theta \mathcal{L}_{\mathrm{frag}} = \sum_{c \in \mathcal{C}_{ik}} \sum_{o \in \mathcal{O}_{ikc}} \omega_{ikco}^t \nabla_\theta \ell_{ikco}^t$$
其中后验权重因子 $\omega_{ikco}^t$ 为：
$$\omega_{ikco}^t = \frac{\frac{1}{|\mathcal{C}_{ik}| |\mathcal{O}_{ikc}|} \exp(-\ell_{ikco}^t)}{\sum_{c' \in \mathcal{C}_{ik}} \sum_{o' \in \mathcal{O}_{ikc'}} \frac{1}{|\mathcal{C}_{ik}| |\mathcal{O}_{ikc'}|} \exp(-\ell_{ikc'o'}^t)}$$
* **理论性质分析**：
  $\omega_{ikco}^t \in (0, 1)$ 构成概率单纯形（$\sum_{c, o} \omega_{ikco}^t = 1$）。
  若某候选 $c_{\text{false}}$ 是错误的假阳性结构，模型基于带噪图与谱图无法有效拟合其拓扑，其单项损失极大（$\ell_{\text{false}} \gg 0$），则分子项 $\exp(-\ell_{\text{false}}) \to 0$，导致该错误候选的梯度权重被**指数级衰减抑制**；
  相反，符合物理碎裂规律的真阳性候选损失最小，其权重 $\omega \to 1$ 占据主导地位。因此，**Soft-Min 结构在数学上等价于期望最大化（EM）算法中的后验软分配，实现了对注释噪声的自适应动态自提纯**。

---

### 3.4 离散图去噪网络主干与三分支证据预测头 (Denoising Backbone & Evidence Prediction Heads)

#### 1. 图去噪主干网络张量交互
图去噪网络以带噪图 $G^t = (X, A^t)$、扩散时间步 $t$、全谱表示 $\mathbf{z}_i$ 及分子式先验为输入，采用 $L_{\text{diff}}$ 层 Graph Transformer（例如 DiGress 骨干）：
* 初始节点特征矩阵：$V^{(0)} = \mathbf{W}_v X + \operatorname{MLP}_t(\mathbf{e}_t) \in \mathbb{R}^{n \times d_n}$；
* 初始边特征张量：$E_{uv}^{(0)} = \mathbf{W}_e A_{uv}^t \in \mathbb{R}^{d_e^{\text{hidden}}}$；
* 时间步 $t$ 与全谱向量 $\mathbf{z}$ 经特征线性调制层（FiLM）逐层注入：
  $$V^{(l+1)} = \operatorname{NodeTransformerLayer}\left(V^{(l)}, E^{(l)}, \mathbf{z}, \mathbf{e}_t\right) \in \mathbb{R}^{n \times d_n}$$
  $$E^{(l+1)} = \operatorname{EdgeTransformerLayer}\left(E^{(l)}, V^{(l)}, \mathbf{z}, \mathbf{e}_t\right) \in \mathbb{R}^{n \times n \times d_e^{\text{hidden}}}$$
* 主干去噪 Logits 头输出基础未归一化矩阵：
  $$\mathcal{L}_{uv, :}^{\mathrm{base}, t} = \mathbf{W}_{\text{out}} E_{uv}^{(L_{\text{diff}})} + \mathbf{b}_{\text{out}} \in \mathbb{R}^{d_e}$$

#### 2. 三分支证据预测头的代数结构
证据预测头将主干网络的原子对局部特征 $E_{uv}^{(L_{\text{diff}})}$、端点特征 $V_u^{(L_{\text{diff}})}, V_v^{(L_{\text{diff}})}$ 与预训练的逐峰表示向量 $\mathbf{h}_k$ 深度融合。构建跨模态原子对—谱峰联合表征向量：
$$\mathbf{f}_{k, uv}^t = \left[ E_{uv}^{(L_{\text{diff}})} \parallel V_u^{(L_{\text{diff}})} \parallel V_v^{(L_{\text{diff}})} \parallel \mathbf{h}_k \parallel \mathbf{e}_t \right] \in \mathbb{R}^{d_e^{\text{hidden}} + 2d_n + 2d}$$
三分支预测头分别定义为：
* **碎片空间覆盖度头**：
  $$\hat{m}_{k, uv}^t = \sigma\left(\operatorname{MLP}_{\text{cov}}(\mathbf{f}_{k, uv}^t)\right) \in [0, 1]$$
* **内部键型分布头**：
  $$\hat{\mathbf{b}}_{k, uv}^t = \operatorname{Softmax}\left(\operatorname{MLP}_{\text{bond}}(\mathbf{f}_{k, uv}^t)\right) \in \Delta^{d_e-1}, \qquad \hat{\mathbf{b}}_{k, uv}^t = [\hat{b}_{k, uv, 0}^t, \dots, \hat{b}_{k, uv, d_e-1}^t]^\top$$
* **边界断键概率头**：
  $$\hat{c}_{k, uv}^t = \sigma\left(\operatorname{MLP}_{\text{bound}}(\mathbf{f}_{k, uv}^t)\right) \in [0, 1]$$
三者全部满足无向对称性：$\hat{m}_{k, uv}^t = \hat{m}_{k, vu}^t$、$\hat{\mathbf{b}}_{k, uv}^t = \hat{\mathbf{b}}_{k, vu}^t$、$\hat{c}_{k, uv}^t = \hat{c}_{k, vu}^t$。

---

### 3.5 预测不确定度度量与玻尔兹曼自适应赋权 (Uncertainty & Boltzmann Softmax Weighting)

不同谱峰所对应的物理信息确定性不同。模型通过覆盖度预测的平均伯努利信息熵量化该峰在当前带噪状态下的**预测不确定度 (Uncertainty)**：
$$u_k^t = -\frac{1}{|\mathcal{P}|} \sum_{(u, v) \in \mathcal{P}} \left[ \hat{m}_{k, uv}^t \log(\hat{m}_{k, uv}^t + \epsilon) + (1 - \hat{m}_{k, uv}^t) \log(1 - \hat{m}_{k, uv}^t + \epsilon) \right]$$
* **信息论内涵**：若模型对原子对从属碎片边界模棱两可（$\hat{m} \approx 0.5$），信息熵达到最大值 $\log 2 \approx 0.693$；若模型判断确定（$\hat{m} \approx 0$ 或 $1$），信息熵趋近于 0。

构造各谱峰的置信能量函数并进行玻尔兹曼 Softmax 赋权：
$$w_k^t = \frac{\exp\left(\kappa_I I_k - \kappa_U u_k^t\right)}{\sum_{j \in \mathcal{K}} \exp\left(\kappa_I I_j - \kappa_U u_j^t\right)}, \qquad \mathbf{w}^t = [w_1^t, \dots, w_K^t]^\top \in \Delta^{K-1}$$
其中 $\kappa_I > 0$ 控制实验峰强度的物理正激励，$\kappa_U > 0$ 控制预测不确定度的惩罚力度。从而确保高强度、低不确定度的可靠谱峰在反向去噪中主导引导。

---

### 3.6 证据张量加权聚合与对数似然比 (LLR) 软校正偏置 (Evidence Aggregation & LLR Biases)

#### 1. 证据矩阵与张量聚合
对全图任意原子对 $(u, v)$，将全部谱峰的局部预测汇总为三个宏观张量：
* **综合碎片覆盖度矩阵 $\Gamma^t \in [0, 1]^{n \times n}$**：
  $$\Gamma_{uv}^t = \sum_{k \in \mathcal{K}} w_k^t \hat{m}_{k, uv}^t$$
* **加权碎片内部键分布张量 $\widetilde{\mathcal{P}}^t \in \Delta^{n \times n \times d_e}$**：
  $$\widetilde{\mathcal{P}}_{uv, r}^t = \begin{cases}
  \displaystyle\frac{\sum_{k \in \mathcal{K}} w_k^t \hat{m}_{k, uv}^t \hat{b}_{k, uv, r}^t}{\Gamma_{uv}^t}, & \Gamma_{uv}^t > \epsilon_{\text{cov}}, \\[6pt]
  \pi_{E, r}, & \Gamma_{uv}^t \le \epsilon_{\text{cov}}
  \end{cases}$$
* **综合边界断键支持度矩阵 $\mathcal{Z}^t \in [0, 1]^{n \times n}$**：
  $$\mathcal{Z}_{uv}^t = \sum_{k \in \mathcal{K}} w_k^t \hat{c}_{k, uv}^t$$

#### 2. 对数似然比软校正偏置张量定义
为了保证扩散模型整体生成的化学合理性，避免因局部碎片强拼接而导致分子出现超价态或断裂错误，模型将碎片证据转化为去噪 logits 的**加性软修正偏置**：

##### (1) 内部键偏置张量 $\Delta\mathcal{L}^{\mathrm{intra}, t} \in \mathbb{R}^{n \times n \times d_e}$：
$$\Delta\mathcal{L}_{uv, r}^{\mathrm{intra}, t} = \tanh\left(\beta_{\mathrm{gate}} \Gamma_{uv}^t\right) \log\left(\frac{\widetilde{\mathcal{P}}_{uv, r}^t + \epsilon}{\pi_{E, r} + \epsilon}\right)$$
* **对数似然比项 $\log \frac{\widetilde{\mathcal{P}}_{uv, r}^t}{\pi_{E, r}}$**：若碎片内部成键概率高于真实分子库的统计背景比例 $\pi_{E, r}$，该项为正，主动提高该键型生成几率；反之为负，主动抑制；
* **平滑门控因子 $\tanh(\beta_{\mathrm{gate}} \Gamma_{uv}^t)$**：在无任何碎片覆盖的区域（$\Gamma_{uv}^t \approx 0$），$\tanh(0) = 0$，偏置自动清零，完全不干扰主干网络的全局生成；唯有被碎片高度覆盖时门控开启。

##### (2) 边界断键偏置张量 $\Delta\mathcal{L}^{\mathrm{boundary}, t} \in \mathbb{R}^{n \times n \times d_e}$：
$$\Delta\mathcal{L}_{uv, r}^{\mathrm{boundary}, t} = \begin{cases}
-\eta \mathcal{Z}_{uv}^t, & r = 0, \\[6pt]
\displaystyle\eta \mathcal{Z}_{uv}^t \frac{\pi_{E, r}}{\sum_{q=1}^{d_e-1} \pi_{E, q}}, & r \in \{1, \dots, d_e-1\}
\end{cases}$$
* 对无键类别（$r=0$）施加负向抑制惩罚 $-\eta \mathcal{Z}_{uv}^t$；
* 对所有共价成键类别（$r > 0$）按其自然边缘比例赋予正向提升，确保碎片割集边界处能正确成键闭合。

---

### 3.7 干净键类别引导与反向马尔可夫转移卷积 (Analytic Reverse Posterior Convolution)

#### 1. 引导 Logits 组合与余弦衰减调度
将两类软校正偏置注入去噪器主干基础 logits：
$$\mathcal{L}_{uv, r}^{\mathrm{guided}, t} = \mathcal{L}_{uv, r}^{\mathrm{base}, t} + \lambda_t \left( \Delta\mathcal{L}_{uv, r}^{\mathrm{intra}, t} + \Delta\mathcal{L}_{uv, r}^{\mathrm{boundary}, t} \right)$$
$$\widetilde{p}\left(a_{uv}^0 = r \mid G^t, S, \mathcal{C}\right) = \operatorname{Softmax}_r\left(\mathcal{L}_{uv, :}^{\mathrm{guided}, t}\right) = \frac{\exp\left(\mathcal{L}_{uv, r}^{\mathrm{guided}, t}\right)}{\sum_{q=0}^{d_e-1} \exp\left(\mathcal{L}_{uv, q}^{\mathrm{guided}, t}\right)}$$
* **时间自适应衰减因子 $\lambda_t = \lambda_0 (1 - t/T)^\rho$**：
  在扩散早期高噪声阶段（$t \to T$），$(1 - t/T) \to 0 \Rightarrow \lambda_t \to 0$，去噪过程由全局全谱表征与边缘先验主导，防止早期错误局部偏置引起生成早熟；
  在扩散后期接近干净分子阶段（$t \to 0$），$\lambda_t \to \lambda_0$，局域碎片证据链全功率介入，高精度矫正局部的单/双键与芳香环构型。

#### 2. 反向转移概率的全概率卷积计算
最后，依据全概率公式，将局域证据链修正后的干净图后验估计 $\widetilde{p}(a_{uv}^0)$ 与第 2.2 节给出的理论分析核 $H_{uv}^t$ 卷积结合：
$$p\left(a_{uv}^{t-1} = s \mid a_{uv}^t = v, G^t, S, \mathcal{C}\right) = \sum_{r=0}^{d_e-1} H_{uv}^t(s \mid v, r) \, \widetilde{p}\left(a_{uv}^0 = r \mid G^t, S, \mathcal{C}\right)$$
代入第 2.2 节闭式核 $H_{uv}^t(s \mid v, r) = \frac{Q^t_{s, v} \bar{Q}^{t-1}_{r, s}}{\bar{Q}^t_{r, v}}$，得到严格的单步反向转移分布矩阵。在每个时间步从该多项分布中抽样，即可完成由局域碎片证据链软引导的离散图反向生成。

---

## 4. Version 1.0: 基础证据链引导的推理与生成流程 (Inference Phase)

推理时仅使用待测谱图 $S$、分子式 $\mathcal{C}$ 和训练完成的模型；不使用参考分子图、候选碎片注释或注释算法输出。加合离子与碰撞能量不作为输入。

### 步骤 1：初始化

由分子式 $\mathcal{C}$ 得到固定的重原子类型矩阵 $X$。对有效无序原子对从训练集边类别边缘分布初始化：
$$a_{ij}^T \sim \operatorname{Cat}(\boldsymbol{\pi}_E), \qquad 1 \le i < j \le n, \qquad A_{ji}^T = A_{ij}^T$$

* **公式含义**：在反向采样的起点 $t=T$ 处，分子图处于完全加噪状态（$\bar{\alpha}_T \approx 0$）。因此，所有原子对 $(i, j)$ 之间的化学键直接从训练集背景经验分布 $\boldsymbol{\pi}_E$ 中独立抽样，并施加对称性约束 $A_{ji}^T = A_{ij}^T$，生成满足先验边缘分布的纯随机图作为去噪初值。

### 步骤 2：反向采样

对于时间步 $t = T, T-1, \dots, 1$：
1. 模型接收带噪图 $G^t=(X, A^t)$、待测谱图 $S$ 及分子式 $\mathcal{C}$；
2. 证据预测器输出每个谱峰的三元预测（覆盖度 $\hat{m}$、内部键型分布 $\hat{\mathbf{b}}$、边界断键支持度 $\hat{c}$）；
3. 计算预测不确定度 $u_k^t$ 与动态玻尔兹曼权重 $w_k^t$，聚合得到全局指标 $\Gamma_{uv}^t, \widetilde{\mathcal{P}}_{uv}^t, \mathcal{Z}_{uv}^t$；
4. 计算局部软校正偏置 $\Delta\mathcal{L}^{\mathrm{intra}, t}$ 与 $\Delta\mathcal{L}^{\mathrm{boundary}, t}$，结合衰减调度 $\lambda_t$ 注入基础去噪网络 logits，得到修正后的干净图后验 $\widetilde{p}(a_{uv}^0 \mid G^t, S, \mathcal{C})$；
5. 利用理论转移核进行卷积：
   $$p(a_{uv}^{t-1} = s \mid a_{uv}^t = v, G^t, S, \mathcal{C}) = \sum_{r=0}^{d_e-1} H_{uv}^t(s \mid v, r) \, \widetilde{p}(a_{uv}^0 = r \mid G^t, S, \mathcal{C})$$
6. 从类别分布中独立采样 $a_{ij}^{t-1} \sim \operatorname{Cat}\big(p(a_{ij}^{t-1} \mid a_{ij}^t, \dots)\big)$，并强制对称 $A_{ji}^{t-1} = A_{ij}^{t-1}$。

推理时不存在训练标签中的候选集合 $\mathcal{C}_{ik}$；模型必须从谱图和当前图状态直接估计证据。逐边反向分布是模型采用的条件独立参数化，整体图的化学约束还需在采样后检查。

### 步骤 3：结构解析与合法性检查

在 $t=0$ 得到 $G^0 = (X, A^0)$ 后，解析化学价态、连通分量及隐式氢数；仅保留满足预设化学约束的图并转换为规范 SMILES。固定 $X$ 保证重原子元素组成，但本身不能保证连通性、合法价态或输入氢原子计数。

---

## 5. Version 2.0 架构：基于级联碎片证据链驱动的局部到整体时空共振扩散 (Cascade Evidence-Chain Driven Local-to-Global Graph Diffusion)

### 5.1 核心动机与证据链演进 (Motivation & Evidence-Chain Evolution)

在 Version 1.0 中，模型初步构建了“质谱峰 $\to$ 候选碎片 $\to$ 母体原子映射”的基础碎片证据链，并实现了证据链对离散反向扩散的软校正引导。然而，从证据链的物理完备性与扩散时序来看，仍存在两个根本性的提升空间：
1. **证据链的单峰孤立性与假阳性残留**：Version 1.0 仅在单峰维度建模证据映射，各峰之间的证据链缺少级联物理依赖；外部注释不可避免包含假阳性候选，单峰层面的 Soft-Min 无法从拓扑网络层面彻底剪除与整体裂解规律相违背的候选。
2. **证据链引导缺乏时序演进层级**：Version 1.0 使用统一时间衰减调度 $\lambda_t$，所有证据链上的线索同时对全图施加影响。然而在质谱物理中，碎裂本身是一条“从母体经级联中性丢失崩解至耐碎核心小基团”的级联证据链，反向去噪天然应当沿证据链实现“由局部核心到整体骨架”的阶梯式反演。

因此，Version 2.0 围绕**“证据链的深度拓扑化与局部到整体时空共振”**展开进阶演进：
* **证据链级联深化**：引入中性丢失，构建**级联碎片证据链有向无环图 (DAG)**，利用母子子图拓扑嵌套包含关系实现候选碎片的**几何自洽硬剪枝**，彻底消除假阳性候选；
* **证据链驱动局部到整体扩散**：建立**证据链碎片尺度参数与扩散时间步的时空共振调度**，驱动反向去噪过程沿证据链实现“刚性核心优先锚定 $\to$ 级联向外延伸桥接 $\to$ 全局外围缝合与价态修剪”的有序演进。

---

### 5.2 物理条件注入：加合离子与碰撞能量表征增强

质谱裂解并非无条件发生，而是由**加合离子形式**（决定电荷中心与初始质子化位点，从而决定电荷诱导解离起始位置）和**碰撞能量**（决定活化深度与裂解级数）严格调控。Version 2.0 显式将其作为先验条件编码入表征空间：
$$\left(z_i, \{h_{ik}\}_{k=1}^K\right) = \operatorname{Enc}\left(S_i, \mathcal{C}_i, \mathbf{a}_{\text{adduct}}, \epsilon_{\text{CE}}\right)$$

* $\mathbf{a}_{\text{adduct}} \in \{0, 1\}^{d_{\text{add}}}$：加合离子类型的 One-hot 编码（如 $[\text{M}+\text{H}]^+, [\text{M}+\text{Na}]^+, [\text{M}-\text{H}]^-$ 等）；
* $\epsilon_{\text{CE}} \in \mathbb{R}^+$：归一化碰撞能量标量（或阶段式能量序列嵌入）；
* **机理价值**：使逐峰嵌入 $h_{ik}$ 不仅包含局部 $m/z$ 和强度，还能直接感知该峰处于裂解网络的“浅层”还是“深层”。

---

### 5.3 碎片证据链 (Evidence Chain DAG) 的构建与拓扑包含硬剪枝

#### 1. 证据链有向无环图构建
给定谱峰集合 $\mathcal{K}$，对于任意两个谱峰 $j, k \in \mathcal{K}$（设 $m_j > m_k$），计算其质量差 $\Delta m_{jk} = m_j - m_k$。若 $\Delta m_{jk}$ 在预设容差 $\delta_{\text{tol}}$ 内匹配化学常见**中性丢失库 $\mathcal{D}_{\text{loss}}$**（如 $\text{H}_2\text{O}: 18.0106, \text{CO}: 27.9949, \text{CO}_2: 43.9898, \text{NH}_3: 17.0265, \text{C}_2\text{H}_4: 28.0313$ 等），则在峰 $j$ 与峰 $k$ 之间建立一条有向解离边 $j \xrightarrow{\Delta m_{jk}} k$。所有边共同构成**碎片证据链有向无环图 $\mathcal{G}_{\text{evid}} = (\mathcal{K}, \mathcal{E}_{\text{loss}})$**。

#### 2. 拓扑母子包含约束 (Subgraph Containment Constraint)
对证据链上的任意有向边 $j \to k$，母碎片候选 $c_j \in \mathcal{C}_j$ 与子碎片候选 $c_k \in \mathcal{C}_k$ 在母体分子图的原子映射集合中必须严格满足**母子图拓扑嵌套关系**：
$$V(c_k) \subset V(c_j) \subset V(G^0), \qquad \text{Mass}\big(V(c_j) \setminus V(c_k)\big) = \Delta m_{jk}$$

#### 3. 证据链自洽硬剪枝 (Consistency Pruning)
外部注释库给出的原始候选集合 $\mathcal{C}_k$ 包含大量孤立的假阳性结构。Version 2.0 引入证据链自洽过滤算法：
* 任何候选碎片 $c_k$，**如果无法在证据链 $\mathcal{G}_{\text{evid}}$ 中找到至少一条能延伸至前体母体或核心碎片的有效包含路径，则直接将其判定为假阳性并强制剔除**；
* 该机制利用多峰间的物理级联约束，在训练与推理前自动完成对注释噪声的高强度过滤。

---

### 5.4 链式多候选边缘化损失 (Chain-level Marginalization Loss)

在 Version 2.0 中，监督信号从“单峰孤立边缘化”升级为“整条证据链路径的联合相容度优化”。

#### 1. 碎片尺度参数定义
对于证据链上的每个碎片 $k$，定义其相对母体分子的**尺度参数 (Scale Parameter)**：
$$\tau_k = \frac{|V(c_k)|}{n} \in (0, 1]$$
* $\tau_k \to 0$：对应耐碎的小基团核心（如苯环、吡啶环等刚性骨架）；
* $\tau_k \to 1$：对应接近母体分子的大碎片（浅层解离产物）。

#### 2. 链式覆盖越界惩罚 (Chain Consistency Loss)
若证据链中存在解离边 $j \to k$（即 $j$ 裂解生成 $k$），则模型预测的原子空间覆盖概率必须满足**单调包含不等式** $\hat{m}_{k, uv}^t \le \hat{m}_{j, uv}^t$。若子碎片预测的原子覆盖超出了母碎片预测的范围，施加链式不一致越界惩罚：
$$\ell_{\mathrm{chain}, jk}^t = \frac{1}{|\mathcal{P}|} \sum_{(u, v) \in \mathcal{P}} \max\left(0, \ \hat{m}_{k, uv}^t - \hat{m}_{j, uv}^t\right)^2$$

#### 3. 全链联合相容度损失
对证据链 $\mathcal{G}_{\text{evid}}$ 上的每一条可能解离路径 $\pi = (k_1 \to k_2 \to \dots \to k_L)$，定义路径联合损失 $\ell_\pi^t = \sum_{l=1}^L \ell_{k_l}^t + \mu \sum_{l=1}^{L-1} \ell_{\mathrm{chain}, k_l k_{l+1}}^t$。整体损失在所有自洽证据链路径上进行边缘化：
$$\mathcal L_{\mathrm{evid\_dag}} = -\log \sum_{\pi \in \operatorname{Paths}(\mathcal{G}_{\text{evid}})} \exp\left(-\ell_\pi^t\right)$$
促使模型学习沿整条物理裂解链条自洽的特征表示。

---

### 5.5 证据链时空共振调度与局部到整体反向生成 (Local-to-Global Resonant Guidance)

这是 Version 2.0 最具突破性的生成控制机制：**打破所有碎片平权退火的传统设计，建立扩散时间步 $t$ 与碎片尺度 $\tau_k$ 之间的时空共振对齐机制**。

#### 1. 高斯时空共振调度函数
定义碎片 $k$ 在扩散时间步 $t$ 的引导强度调度为高斯共振核：
$$\lambda_{k, t} = \lambda_0 \cdot \exp\left( - \frac{\big|t/T - (1 - \tau_k)\big|^2}{2\sigma_{\tau}^2} \right)$$
* $t/T \in [0, 1]$：反向去噪的时间演化进程（从 $1$ 退化到 $0$）；
* $1 - \tau_k \in [0, 1)$：碎片尺度在反向生成轨迹中的**理论共振中心**：
  * 当碎片为**耐碎刚性小核心**时（$\tau_k \to 0$），共振中心 $1 - \tau_k \to 1$（对应扩散起点 $t \approx T$）；
  * 当碎片为**中等大小基团**时（$\tau_k \approx 0.5$），共振中心处于扩散中期（$t \approx 0.5T$）；
  * 当碎片为**接近母体的大子图**时（$\tau_k \to 1$），共振中心处于扩散晚期（$t \to 0$）。
* $\sigma_{\tau}$：共振带宽参数，控制各尺度碎片在时间轴上的激活窗口宽度。

---

#### 2. 三阶段局部到整体反向动力学生成机理

该共振机制驱动反向去噪过程自然涌现出**物理因果可解释的“局部到整体”三阶段装配过程**：

```
反向去噪起点 (t = T)                                           反向去噪终点 (t = 0)
[ 高噪声阶段: t ∈ [0.67T, T] ]   [ 中噪声阶段: t ∈ [0.33T, 0.67T] ]   [ 低噪声阶段: t ∈ [0, 0.33T] ]
      阶段一：核心基团锚定             阶段二：级联中性丢失延伸             阶段三：全局骨架闭合与微调
   小尺度碎片 (τ_k ≈ 0.2)           中尺度碎片 (τ_k ≈ 0.5)           大尺度外围 (τ_k ≈ 0.8)
  高斯核在 t ≈ 0.8T 达到峰值       高斯核在 t ≈ 0.5T 达到峰值       高斯核在 t ≈ 0.2T 达到峰值
  ------------------------>       ------------------------>       ------------------------>
   优先恢复确定性最高的刚性核心     沿证据链解离边向外拼接延伸       缝合外围侧链、闭合全部分子边界
  （芳香环、多官能团稳定骨架）     （跨越脱水、脱羰等裂解边界）     （化学价态修剪、隐式氢数核验）
```

1. **阶段一：高噪声期（$t \in [0.67T, T]$）——耐碎刚性核心优先锚定**：
   * 此时全图处于重度噪声，全局连接极不确定；
   * 对应 $\tau_k$ 极小的耐碎核心碎片（如苯环、吲哚环、三嗪环等，质谱中通常表现为低 $m/z$ 且极稳定的特征离子）触发高斯共振，$\lambda_{k, t}$ 达到最大；
   * 模型优先在图的一组局部原子槽位上确定性地结晶出这些核心 motif 的内部单双键与芳香键，作为整张分子的“成核位点（Nucleation Anchor）”。
2. **阶段二：中噪声期（$t \in [0.33T, 0.67T]$）——级联中性丢失延伸与外向桥接**：
   * 核心基团已稳固成型，中尺度碎片（$\tau_k \approx 0.4 \sim 0.7$）的高斯共振窗口被依次激活；
   * 引导偏置沿证据链有向边 $j \xrightarrow{\Delta m} k$ 反向施加，将脱除的中性基团（如糖基、烷基链、脱羧基团）精准“拼接”在已锚定的核心骨架外侧，完成中距离结构的骨架延伸与跨基团桥接。
3. **阶段三：低噪声期（$t \in [0, 0.33T]$）——全图骨架闭合与微观化学价态精修**：
   * 宏观拓扑与主要官能团已组装就绪，接近全图尺度的大碎片（$\tau_k \to 1$）与母体分子边界键生效；
   * 模型全力修复外围极性侧链、端基修饰，并结合化学价态规则压制超价与游离碎片，最终精确闭合为满足前体分子式 $C$ 的合法母体分子图 $G^0$。

---

### 5.6 Version 2.0 推理与生成全流程 (Inference Pipeline)

1. **输入与物理条件嵌入**：输入待测谱图 $S$、分子式 $C$、加合离子类型 $\mathbf{a}_{\text{adduct}}$ 及碰撞能量 $\epsilon_{\text{CE}}$，获取增强上下文向量 $(z, \{h_k\})$；
2. **先验噪声初始化**：固定重原子种类 $X$，化学键从训练集经验先验采样 $A^T \sim \operatorname{Cat}(\boldsymbol{\pi}_E)$；
3. **时空共振反向迭代采样（$t = T \to 1$）**：
   * 在当前步 $t$，证据预测器输出各峰的局部预测 $(\hat{m}_k^t, \hat{b}_k^t, \hat{c}_k^t)$ 并评估各峰不确定度 $u_k^t$；
   * **动态计算时空共振权重**：根据各峰预测的原子覆盖规模评估其当前尺度 $\tau_k^t = \frac{1}{n}\sum_u \hat{m}_{k, uu}^t$，计算时空共振激活系数 $\lambda_{k, t}$；
   * 聚合偏置并调制去噪网络 logits：
     $$\ell_{uv, r}^{\mathrm{guided}, t} = \ell_{uv, r}^{\mathrm{base}, t} + \sum_{k \in \mathcal{K}} \lambda_{k, t} \cdot w_k^t \left( \Delta\ell_{k, uv, r}^{\mathrm{intra}, t} + \Delta\ell_{k, uv, r}^{\mathrm{boundary}, t} \right)$$
   * 经解析后验转移核 $H_{uv}^t$ 卷积后，采样得到上一时间步结构 $A^{t-1}$；
4. **终点化学核验**：在 $t=0$ 导出图拓扑，执行分子式氢平衡检查与规范 SMILES 转化。

---

### 5.7 Version 1.0 与 Version 2.0 架构特性对比表

| 架构维度 | Version 1.0 (局域证据链引导架构) | Version 2.0 (级联证据链驱动架构) |
| :--- | :--- | :--- |
| **物理条件输入** | 质谱峰与分子式 $(S, \mathcal{C})$ | 显式注入加合离子与碰撞能量 $(S, \mathcal{C}, \mathbf{a}_{\text{adduct}}, \epsilon_{\text{CE}})$ |
| **碎片证据链形式** | **局域证据链**：质谱峰 $\to$ 候选碎片 $\to$ 母体映射三联体 | **级联证据链**：中性丢失驱动的母子图拓扑嵌套有向无环图 (DAG) |
| **证据链假阳性控制** | 单峰候选间 Soft-Min 平滑边缘化 | **证据链母子包含几何硬剪枝** + 全链联合 Soft-Min 路径优化 |
| **证据链扩散引导机制** | **统一时间衰减调度**：$\lambda_t = \lambda_0(1-t/T)^\rho$ | **时空共振调度**：$\lambda_{k, t} \propto \exp\big(-|t/T - (1-\tau_k)|^2\big)$ |
| **反向扩散生成演进** | 证据链同步引导，全局均质成键 | **证据链级联反演，局部到整体生长**（核心锚定 $\to$ 级联桥接 $\to$ 全局闭环） |
| **化学可解释性** | 基础（可解释单峰对应哪些母体局部） | **极高（完整复现沿中性丢失级联反应的化学自组装轨迹）** |

---

## 6. 核心设计机理与学术对比 (Rationales & Academic Comparison)

### 6.1 原子置换等变性

分子图的原子编号没有化学意义。对任意节点置换矩阵 $P \in \{0, 1\}^{n \times n}$，图和所有候选碎片标签必须同步变换；模型的节点/边证据应满足置换等变性：
$$f(PX,PA^tP^\top,S)=P f(X,A^t,S)P^\top$$

* **公式含义**：若分子的原子排列顺序发生置换（通过置换矩阵 $P$ 作用于节点矩阵 $X$ 与邻接张量 $A^t$），模型的边预测输出张量也必须经历完全相同的代数置换 $P f(\cdot) P^\top$。这保证了模型对任意原子编号顺序具有拓扑不变性，不会因输入顺序的不同而产生化学矛盾。
* 随机置换增强用于减少模型对原子槽位的依赖。它不能代替候选原子映射的正确同步，也不应被表述为自动解决所有数据泄漏问题。

### 6.2 局部证据的先验校正与覆盖度门控

内部键型预测将峰级碎片支持转化为局部类别校正，并以边类别的训练分布作为背景参照；缺少碎片支持的原子对不应产生明显的内部键偏置。该校正是对基础去噪分布的局部修正，并非完整的贝叶斯后验推导；其强度、校准性及与全谱条件的互补性需要通过验证集和消融实验检验。

### 6.3 与代表性前人工作的本质差异

| 工作 | 核心思路 | 与本项目的关系 |
|---|---|---|
| [DiffMS (ICML 2025)](https://proceedings.mlr.press/v267/bohde25a.html) | 分子式约束的离散图扩散；谱图编码利用峰分子式和中性丢失等信息。 | 直接图扩散基线。本项目拟进一步使用外部峰级碎片注释，学习峰与候选子图的对应关系。 |
| [MADGEN (2025)](https://arxiv.org/abs/2501.01950) | 先检索分子支架，再以谱图条件生成支架上的完整结构。 | 说明中间结构先验和生成过程中的谱图注意力已有先例；本项目聚焦峰级碎片—子图监督与离散图扩散。 |
| [FRIGID (ICML 2026)](https://proceedings.mlr.press/v306/bohde26a.html) | 使用 SAFE 掩码扩散生成结构，并用 ICEBERG 模拟谱图、定位不一致碎片后定向重掩码和再去噪。 | 与碎片证据参与生成过程最接近。本项目拟学习峰级证据并将其用于图扩散的逐步反向转移。 |
| [DiffGCMS (2026)](https://arxiv.org/abs/2610.03066) | 对 GC–EI–MS 使用离散图扩散生成候选，再用 LLM 进行解释、修复和重排。 | 代表候选生成后的证据核验路线；其谱图类型为 GC–EI–MS，后处理方式与本项目的逐步图扩散引导不同。 |
| [MAST (2026 预印本)](https://arxiv.org/abs/2610.12067) | 从多模态光谱预测 motif 先验，将其注入联合 2D–3D 去噪，并通过 MCTS 搜索扩散轨迹。 | 是“中间证据进入去噪过程”的重要近邻，不能声称该一般思想首次提出。本文拟区分于其 motif 存在性先验，重点研究 MS/MS 单峰到候选分子子图的对应监督及 2D 图扩散。 |

---

---

## 7. Version 1.0 代码运行流程

当前仓库的训练代码实现 Version 1.0。Version 2.0 的级联证据 DAG、链级损失和尺度—时间共振调度仍是研究设计，不属于当前训练模型。

### 7.1 从现有 NIST20 划分生成碎片注释输入

仓库的 NIST20 划分是按 InChIKey 分组的 JSON 对象，谱峰保存在每个分子的 `spectra` 数组中。先从 SDF 恢复目标 SMILES，再展平成注释器需要的 JSONL：

```bash
python data_processing/prepare_nist20.py --export-annotation-inputs \
  --output-dir "data/Processed data/NIST20_fegdif_inputs"
```

该命令为 train、validation、test 分别写出 `spectra.jsonl` 和 `smiles.json`。SMILES 仅用于训练期的分子图与碎片监督构造；推理输入仍不包含目标结构。

### 7.2 生成 V1 碎片候选注释

分别运行注释器，输出目录要与训练配置指向的文件对应：

```bash
python data_processing/annotate_icicle_msms.py \
  --smiles "data/Processed data/NIST20_fegdif_inputs/train/smiles.json" \
  --spectra "data/Processed data/NIST20_fegdif_inputs/train/spectra.jsonl" \
  --output "data/Processed data/NIST20_fegdif_annotations/train"

python data_processing/annotate_icicle_msms.py \
  --smiles "data/Processed data/NIST20_fegdif_inputs/validation/smiles.json" \
  --spectra "data/Processed data/NIST20_fegdif_inputs/validation/spectra.jsonl" \
  --output "data/Processed data/NIST20_fegdif_annotations/validation"

python data_processing/annotate_icicle_msms.py \
  --smiles "data/Processed data/NIST20_fegdif_inputs/test/smiles.json" \
  --spectra "data/Processed data/NIST20_fegdif_inputs/test/spectra.jsonl" \
  --output "data/Processed data/NIST20_fegdif_annotations/test"
```

训练器直接流式读取每个输出目录中的 `annotations.jsonl.gz`。候选与候选的不同母体原子映射采用等先验，并以 Soft-Min 边缘化；高强度、低不确定度谱峰通过 V1 的双轨 LLR 偏置参与反向去噪。

### 7.3 预训练与扩散训练

先运行全局谱图预训练，并将生成的 `best_global_spectra_encoder.pt` 路径传给扩散训练。预训练与扩散模型使用相同的谱图编码器维度、层数、注意力头数及原始 m/z 输入约定。

例如，先以完整双塔配置运行谱图预训练：

```bash
CUDA_VISIBLE_DEVICES=0,2,3 torchrun --nproc_per_node=3 \
  -m src.pretrain_global_spectra \
  --config configs/pretrain_global_spectra.yaml \
  --ablation 6
```

训练完成后，在对应实验目录中找到 `best_global_spectra_encoder.pt`。扩散模型会严格加载谱图编码器权重；隐藏维度或层数不匹配时会明确报错。

再启动扩散训练。将 `CUDA_VISIBLE_DEVICES` 和 `--nproc_per_node` 改成当前分配到的卡：

```bash
CUDA_VISIBLE_DEVICES=0,2,3 torchrun --nproc_per_node=3 -m src.train \
  --config configs/config.yaml \
  --train-annotations "data/Processed data/NIST20_fegdif_annotations/train/annotations.jsonl.gz" \
  --val-annotations "data/Processed data/NIST20_fegdif_annotations/validation/annotations.jsonl.gz" \
  --test-annotations "data/Processed data/NIST20_fegdif_annotations/test/annotations.jsonl.gz" \
  --pretrained-encoder "checkpoints/pretrain_global_spectra_<时间戳>/<实验目录>/best_global_spectra_encoder.pt"
```

扩散训练会根据 torchrun 的 `WORLD_SIZE`、`LOCAL_RANK` 和进程可见 GPU 动态初始化 DDP；未通过 torchrun 启动时运行单卡。每卡默认 batch size 为 64，CUDA 默认采用 BF16 autocast。日志、运行配置、最优检查点和周期检查点写入 `outputs/fegdif_v1_<时间戳>/`。

### 7.4 推理与化学检查

推理输入可使用 `prepare_nist20.py` 生成的 `model_input.jsonl`。输入谱峰会按强度归一化，m/z 保留原始 Da 数值，与预训练编码器保持一致。反向采样完成后会运行 RDKit 化学消毒，并比较生成结构的完整分子式（含隐式氢数）；不匹配的结构返回空 SMILES。

```bash
python data_processing/prepare_nist20.py
python -m src.sample \
  --config configs/config.yaml \
  --checkpoint "outputs/fegdif_v1_<时间戳>/best.pt" \
  --samples "data/Processed data/NIST20_reproduction/model_input.jsonl" \
  --output "outputs/nist20_predictions.json"
```
