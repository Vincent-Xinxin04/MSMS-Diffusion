# FEG-Diff: 碎片证据引导的离散图扩散分子结构推断框架

## 1. 问题定义与符号系统 (Problem Formulation & Notations)

### 1.1 输入与输出定义
* **输入 (Input)**：
  1. 待测前体分子的高分辨 MS/MS 实验质谱：
     $$S = \{(m_k, I_k)\}_{k=1}^K$$
     * $S$：输入实验串联质谱集合；
     * $K$：选取的质谱峰总数；
     * $m_k \in \mathbb{R}^+$：第 $k$ 个谱峰的质荷比（$m/z$）；
     * $I_k \in [0, 1]$：第 $k$ 个谱峰的归一化相对强度（基峰强度归一化为 1.0）。
  2. 由高分辨前体分子量确定的化学分子式 $C$（如 $\text{C}_a\text{H}_b\text{N}_c\text{O}_d$）。
* **输出 (Output)**：
  满足输入质谱特征与化学合法性的母体分子二维拓扑图 $G^0 = (X, A^0)$，并导出规范 SMILES。

### 1.2 分子图表示空间
母体分子表示为无向离散属性图 $G = (X, A)$：
* **节点特征矩阵 $X \in \{0, 1\}^{n \times d_v}$**：
  * $n$：分子包含的重原子总数（由分子式 $C$ 严格决定）；
  * $d_v$：预定义的化学元素种类数量（涵盖 C, N, O, S, P, 卤素等）；
  * $X$ 的第 $i$ 行为原子 $i$ 元素种类的 One-hot 编码。在扩散全过程中 $X$ 保持已知固定，严格保证元素守恒。
* **化学键邻接张量 $A \in \{0, 1\}^{n \times n \times d_e}$**：
  * $d_e = 5$：预定义的离散化学键类别总数（$0$: 无键, $1$: 单键, $2$: 双键, $3$: 叁键, $4$: 芳香键）；
  * $A_{ij} \in \{0, 1\}^{d_e}$：原子对 $(i, j)$ 之间连接键型的 One-hot 向量，满足无向对称性 $A_{ij, r} = A_{ji, r}$、类别互斥性 $\sum_{r=0}^{d_e-1} A_{ij, r} = 1$ 以及对角线无自环约束 $A_{ii, 0} = 1$。

---

## 2. 离散图扩散前向动力学 (Forward Discrete Diffusion)

遵循离散马尔可夫扩散理论，前向加噪过程对边类别在有限状态空间 $\{0, \dots, d_e-1\}$ 上独立扰动。

### 2.1 累积转移核与边缘分布先验
对离散时间步 $t \in \{1, \dots, T\}$，单步转移由行随机矩阵 $Q^t \in \mathbb{R}^{d_e \times d_e}$ 驱动。从干净图 $A^0$ 转移至任意步 $A^t$ 的累积转移核为：
$$q(a_{ij}^t \mid a_{ij}^0) = a_{ij}^0 \bar{Q}^t, \quad \bar{Q}^t = Q^1 Q^2 \cdots Q^t$$
* $a_{ij}^0 \in \{0, 1\}^{d_e}$：初始干净图上原子对 $(i, j)$ 的边类别 One-hot 向量；
* $a_{ij}^t \in \{0, 1\}^{d_e}$：时间步 $t$ 时加噪图上原子对 $(i, j)$ 的边类别 One-hot 向量；
* $Q^t \in \mathbb{R}^{d_e \times d_e}$：从步 $t-1$ 到步 $t$ 的单步类别转移矩阵，其中 $Q^t_{uv} = P(a_{ij}^t = v \mid a_{ij}^{t-1} = u)$；
* $\bar{Q}^t \in \mathbb{R}^{d_e \times d_e}$：从初始步 $0$ 到当前步 $t$ 的累积转移矩阵。

采用基于数据边缘分布 $m \in \Delta^{d_e-1}$ 的余弦调度转移核：
$$\bar{Q}^t = \bar{\alpha}_t I + \bar{\beta}_t \mathbf{1}_{d_e} m^\top, \quad \bar{\alpha}_t = \cos^2\left(\frac{\pi(t/T + \epsilon)}{2(1 + \epsilon)}\right), \quad \bar{\beta}_t = 1 - \bar{\alpha}_t$$
* $m \in \Delta^{d_e-1}$：训练集化学键类别的经验边缘概率分布向量（满足 $\sum_r m_r = 1$）；
* $I \in \mathbb{R}^{d_e \times d_e}$：单位矩阵，表示保留初始类别的概率权重；
* $\mathbf{1}_{d_e} \in \mathbb{R}^{d_e}$：全 1 列向量；
* $\bar{\alpha}_t \in [0, 1]$：时间步 $t$ 处保留原始结构信息的余弦衰减因子；
* $\bar{\beta}_t = 1 - \bar{\alpha}_t$：向数据边缘分布 $m$ 发生随机转移的噪声注入系数；
* $T$：扩散总步数；
* $\epsilon$：防止边界截断的小常数。

### 2.2 理论闭式反向后验
在给定真实干净边类别 $a_{ij}^0 = w$ 的条件下，单步反向后验具有严格闭式解：
$$H_{ij}^t(u \mid v, w) \triangleq q(a_{ij}^{t-1} = u \mid a_{ij}^t = v, a_{ij}^0 = w) = \frac{Q^t_{u, v} \bar{Q}^{t-1}_{w, u}}{\bar{Q}^t_{w, v}}$$
* $u, v, w \in \{0, \dots, d_e-1\}$：分别代表上一时刻 $t-1$ 的类别、当前时刻 $t$ 的类别以及真实初始时刻 $0$ 的类别；
* $H_{ij}^t(u \mid v, w)$：反向转移条件概率矩阵元 $P(a_{ij}^{t-1}=u \mid a_{ij}^t=v, a_{ij}^0=w)$；
* $Q^t_{u, v}$：单步转移矩阵第 $u$ 行第 $v$ 列元素；
* $\bar{Q}^{t-1}_{w, u}, \bar{Q}^t_{w, v}$：对应累积转移矩阵中的对应元素。

---

## 3. 训练阶段：从输入到联合损失 (Training Phase)

训练阶段旨在端到端联合优化去噪骨干网络参数 $\theta$ 与物理证据估计器参数 $\phi$。

### 步骤 1：训练数据表示与置信度掩码
每个训练样本表示为七元组：
$$\mathcal{D} = \{(S, C, A^0, M^*, B^*, \{A^{(F_k)}\}_{k=1}^K, M^{\text{valid}})\}$$
* $S$：输入实验 MS/MS 质谱；
* $C$：前体分子化学式；
* $A^0 \in \{0, 1\}^{n \times n \times d_e}$：真实分子图化学键邻接张量；
* $M^{\text{valid}} \in \{0, 1\}^K$：谱峰注释有效性掩码向量，定义为：
  $$M_k^{\text{valid}} = \begin{cases} 1, & \text{谱峰 } k \text{ 成功匹配到有效拓扑假说} \\ 0, & \text{谱峰 } k \text{ 属于预算外未匹配峰 (unmatched)} \end{cases}$$
* $M^* \in \{0, 1\}^{K \times n \times n}$：真实碎片成对共属张量，$M^*_{k, ij} = 1$ 表示在首选主假说中原子对 $(i, j)$ 同时存在于碎片子图 $F_k$ 内部；
* $B^* \in \{0, 1\}^{K \times n \times n}$：真实边界断裂键张量，$B^*_{k, uv} = 1$ 表示生成碎片 $F_k$ 时母体分子中被切断的共价键 $(u, v)$；
* $A^{(F_k)} \in \{0, 1\}^{n \times n \times d_e}$：碎片 $F_k$ 内部保留的真实键型张量。

训练前对分子实施随机节点置换增强：
$$P \sim \operatorname{Uniform}(\Pi_n)$$
* $\Pi_n$：$n$ 阶置换矩阵集合；
* $P \in \{0, 1\}^{n \times n}$：随机采样的置换矩阵。执行同步重排：$X \leftarrow PX$、$A^0 \leftarrow P A^0 P^\top$、$M^* \leftarrow P M^* P^\top$、$B^* \leftarrow P B^* P^\top$ 与 $A^{(F_k)} \leftarrow P A^{(F_k)} P^\top$。

### 步骤 2：前向加噪构造中间态
随机采样时间步 $t \sim \operatorname{Uniform}(1, T)$，构造加噪邻接张量：
$$A^t \sim q(A^t \mid A^0) = A^0 \bar{Q}^t$$
* $A^t \in \{0, 1\}^{n \times n \times d_e}$：时间步 $t$ 处的加噪分子图邻接张量。

### 步骤 3：特征提取
去噪骨干网络提取节点、边与谱峰的稠密表征：
$$(h_i^t, h_{ij}^t, h_k^S) = \operatorname{Encoder}(X, A^t, S, \text{PE}(t))$$
* $h_i^t \in \mathbb{R}^d$：节点 $i$ 在步 $t$ 的潜在表征向量；
* $h_{ij}^t \in \mathbb{R}^d$：原子对 $(i, j)$ 的对称边表征向量（满足 $h_{ij}^t = h_{ji}^t$）；
* $h_k^S \in \mathbb{R}^d$：谱峰 $k$ 的条件特征向量；
* $\text{PE}(t) \in \mathbb{R}^d$：时间步 $t$ 的正弦位置编码向量；
* $d$：模型隐层表征维度。

### 步骤 4：物理证据估计
证据估计器 $f_\phi$ 预测三层拓扑证据：
1. **成对共属概率 (Pairwise Co-membership)**：
   $$\hat{m}_{k, ij}^t = \sigma\left( \mathbf{w}_m^\top [h_{ij}^t \,\|\, h_k^S \,\|\, \text{PE}(t)] \right)$$
   * $\hat{m}_{k, ij}^t \in (0, 1)$：原子对 $(i, j)$ 同属碎片 $k$ 的后验概率；
   * $\sigma(\cdot)$：Sigmoid 激活函数；
   * $\mathbf{w}_m \in \mathbb{R}^{3d}$：可学习投影参数向量；
   * $[ \cdot \,\|\, \cdot ]$：向量拼接操作。
2. **碎片内部键相容性分布 (Intra-Fragment Bond)**：
   $$\hat{b}_{k, ij, r}^t = \operatorname{Softmax}_r\left( \mathbf{W}_b [h_{ij}^t \,\|\, h_k^S \,\|\, \text{PE}(t)] \right)_r$$
   * $\hat{b}_{k, ij, r}^t \in [0, 1]$：碎片 $k$ 内部原子对 $(i, j)$ 键类别为 $r$ 的概率，满足 $\sum_{r=0}^{d_e-1} \hat{b}_{k, ij, r}^t = 1$；
   * $\mathbf{W}_b \in \mathbb{R}^{d_e \times 3d}$：可学习分类权重矩阵。
3. **边界断裂键相容概率 (Boundary Cleavage)**：
   $$\hat{c}_{k, uv}^t = \sigma\left( \mathbf{w}_c^\top [h_{uv}^t \,\|\, h_k^S \,\|\, \text{PE}(t)] \right)$$
   * $\hat{c}_{k, uv}^t \in (0, 1)$：化学键 $(u, v)$ 为生成碎片 $k$ 所切断边界切口的概率；
   * $\mathbf{w}_c \in \mathbb{R}^{3d}$：边界断键预测参数向量。
4. **认知不确定性与动态峰权重**：
   $$u_k^t = -\frac{1}{\binom{n}{2}} \sum_{1 \le i < j \le n} \left[ \hat{m}_{k, ij}^t \log \hat{m}_{k, ij}^t + (1 - \hat{m}_{k, ij}^t) \log (1 - \hat{m}_{k, ij}^t) \right]$$
   $$w_k^t = \frac{\exp(\kappa_1 I_k - \kappa_2 u_k^t)}{\sum_{k'=1}^K \exp(\kappa_1 I_{k'} - \kappa_2 u_{k'}^t)}$$
   * $u_k^t \ge 0$：谱峰 $k$ 在全图原子对上的平均二元成对共属信息熵（衡量拓扑边界不确定性）；
   * $\binom{n}{2} = \frac{n(n-1)}{2}$：无序原子对总数；
   * $w_k^t \in (0, 1)$：谱峰 $k$ 在当前步的归一化置信度权重（满足 $\sum_{k=1}^K w_k^t = 1$）；
   * $\kappa_1, \kappa_2 > 0$：分别控制实验峰强度与不确定性抑制力度的温度超参数。

### 步骤 5：双轨拓扑能量偏置计算
综合内部凝聚与外部缝合，定义拓扑偏置项：
$$\Delta \ell_{ij, r}^t = \Delta \ell_{ij, r}^{\text{intra}, t} + \Delta \ell_{ij, r}^{\text{bound}, t}$$
* $\Delta \ell_{ij, r}^t \in \mathbb{R}$：注入边 Logits 的综合拓扑偏置标量；
* $\Delta \ell_{ij, r}^{\text{intra}, t}$：内部凝聚偏置项；
* $\Delta \ell_{ij, r}^{\text{bound}, t}$：外部缝合偏置项。

#### 轨 A（内部凝聚偏置）具体公式：
$$C_{ij}^t = \sum_{k=1}^K w_k^t M_k^{\text{valid}} \hat{m}_{k, ij}^t$$
$$\tilde{p}_{ij, r}^t = \frac{\sum_{k=1}^K w_k^t M_k^{\text{valid}} \hat{m}_{k, ij}^t \hat{b}_{k, ij, r}^t}{C_{ij}^t + \delta}$$
$$\Delta \ell_{ij, r}^{\text{intra}, t} = \tanh(\beta C_{ij}^t) \cdot \log\left( \frac{\tilde{p}_{ij, r}^t + \delta}{m_r + \delta} \right)$$
* $C_{ij}^t \in [0, 1]$：原子对 $(i, j)$ 在有效谱峰中的累积覆盖置信度；
* $\tilde{p}_{ij, r}^t \in [0, 1]$：已知存在碎片覆盖条件下，键类别 $r$ 的局部条件多项概率；
* $m_r$：类别 $r$ 在训练集上的自然经验边缘概率；
* $\delta = 10^{-8}$：防止除零与对数未定义的数值平滑标量；
* $\beta > 0$：覆盖度门控增长陡度超参数；
* $\tanh(\beta C_{ij}^t) \in [0, 1]$：覆盖度软门控系数（无覆盖时平滑归零）。

#### 轨 B（外部缝合偏置）具体公式：
$$S_{ij}^t = \sum_{k=1}^K w_k^t M_k^{\text{valid}} \hat{c}_{k, ij}^t$$
$$\Delta \ell_{ij, r}^{\text{bound}, t} = \begin{cases} -\eta S_{ij}^t, & r = 0 \\ +\eta S_{ij}^t \cdot \frac{m_r}{\sum_{r'=1}^{d_e-1} m_{r'}}, & r \ge 1 \end{cases}$$
* $S_{ij}^t \in [0, 1]$：原子对 $(i, j)$ 作为边界断键被切断的累积可信度；
* $\eta > 0$：边界缝合引导强度缩放超参数；
* $\frac{m_r}{\sum_{r'=1}^{d_e-1} m_{r'}}$：各类成键在非零键型中的相对经验先验权重。

### 步骤 6：干净图预测分布构造
注入时间自适应调度偏置：
$$\ell_{ij, r}^{t, \text{guided}} = \ell_{ij, r}^t + \lambda(t) \cdot \Delta \ell_{ij, r}^t, \quad \lambda(t) = \lambda_0 \left(\frac{T-t}{T}\right)^\gamma$$
$$\hat{p}_\theta^{\text{guided}}(A_{ij}^0 = w \mid G^t, S, \hat{C}^t) = \frac{\exp(\ell_{ij, w}^{t, \text{guided}})}{\sum_{r=0}^{d_e-1} \exp(\ell_{ij, r}^{t, \text{guided}})}$$
* $\ell_{ij, r}^t \in \mathbb{R}$：去噪骨干网络输出的基础无引导 Logits；
* $\ell_{ij, r}^{t, \text{guided}} \in \mathbb{R}$：注入碎片拓扑偏置后的修正 Logits；
* $\lambda(t) \ge 0$：时间步多项式退火调度系数；
* $\lambda_0 > 0$：基准引导强度常数；
* $\gamma \ge 1$：退火曲率指数；
* $\hat{C}^t = (\hat{m}^t, \hat{b}^t, \hat{c}^t, w^t)$：步 $t$ 估计的物理证据全集；
* $\hat{p}_\theta^{\text{guided}}(A_{ij}^0 = w \mid G^t, S, \hat{C}^t)$：引导修正后的最终干净图边类别后验分布。

### 步骤 7：端到端联合训练目标
总损失函数为：
$$\mathcal{L}_{\text{total}}(\theta, \phi) = \mathcal{L}_{\text{diff}}^{\text{guided}}(\theta, \phi) + \alpha_1 \mathcal{L}_{\text{comem}}(\phi) + \alpha_2 \mathcal{L}_{\text{bond}}(\phi) + \alpha_3 \mathcal{L}_{\text{bound}}(\phi)$$
* $\mathcal{L}_{\text{total}}$：总标量损失；
* $\theta, \phi$：分别表示去噪网络和证据估计器的模型参数；
* $\alpha_1, \alpha_2, \alpha_3 > 0$：辅助任务损失权重超参数。

各分项损失定义如下：
1. **引导扩散损失**：
   $$\mathcal{L}_{\text{diff}}^{\text{guided}} = \mathbb{E}_{t, P, G^0, G^t} \left[ \sum_{1 \le i < j \le n} \sum_{w=0}^{d_e-1} - A_{ij, w}^0 \log \hat{p}_\theta^{\text{guided}}(A_{ij}^0 = w \mid G^t, S, \hat{C}^t) \right]$$
   * $A_{ij, w}^0 \in \{0, 1\}$：真实干净图边类别的 One-hot 真实标签。
2. **掩码碎片成对共属二元交叉熵损失**：
   $$\mathcal{L}_{\text{comem}} = \mathbb{E}_{t, P} \left[ \frac{1}{\sum_k M_k^{\text{valid}} \binom{n}{2}} \sum_{k=1}^K M_k^{\text{valid}} \sum_{1 \le i < j \le n} \ell_{\text{BCE}}(\hat{m}_{k, ij}^t, M^*_{k, ij}) \right]$$
   * $\ell_{\text{BCE}}(p, y) = - y \log p - (1 - y) \log (1 - p)$：标准二元交叉熵损失函数。
3. **掩码碎片内部键相容性多分类交叉熵损失**：
   $$\mathcal{L}_{\text{bond}} = \mathbb{E}_{t, P} \left[ \frac{1}{\sum_{k, i < j} M_k^{\text{valid}} M^*_{k, ij}} \sum_{k=1}^K M_k^{\text{valid}} \sum_{1 \le i < j \le n} \mathbb{I}[M^*_{k, ij} = 1] \sum_{r=0}^{d_e-1} - A_{ij, r}^{(F_k)} \log \hat{b}_{k, ij, r}^t \right]$$
   * $\mathbb{I}[\cdot]$：指示函数（条件满足为 1，否则为 0）；
   * $A_{ij, r}^{(F_k)} \in \{0, 1\}$：真实碎片内部键的 One-hot 分类标签。
4. **掩码边界断裂键二元交叉熵损失**：
   $$\mathcal{L}_{\text{bound}} = \mathbb{E}_{t, P} \left[ \frac{1}{\sum_k M_k^{\text{valid}} \binom{n}{2}} \sum_{k=1}^K M_k^{\text{valid}} \sum_{1 \le u < v \le n} \ell_{\text{BCE}}(\hat{c}_{k, uv}^t, B^*_{k, uv}) \right]$$
   * $B^*_{k, uv} \in \{0, 1\}$：真实边界断键二元标签。

---

## 4. 推理阶段：从质谱到分子生成 (Inference Phase)

推理阶段**仅输入待测谱图 $S$ 与推导分子式 $C$**，严禁访问任何真实拓扑标注。

### 步骤 1：初始化
依据分子式 $C$ 初始化重原子特征矩阵 $X \in \{0, 1\}^{n \times d_v}$。依据边缘经验分布独立采样完全噪声邻接张量：
$$a_{ij}^T \sim \operatorname{Categorical}(m), \quad \forall 1 \le i < j \le n$$
* $a_{ij}^T \in \{0, \dots, d_e-1\}$：$t=T$ 时采样的无向初始离散类别；
* $\operatorname{Categorical}(m)$：以向量 $m$ 为概率权重的离散多项分布抽样。

### 步骤 2：反向动力学受控采样循环
从 $t = T$ 逐步迭代至 $t = 1$：
1. **证据前向估计**：基于当前图 $G^t = (X, A^t)$ 与谱图 $S$，前向推断证据全集 $\hat{C}^t = (\hat{m}^t, \hat{b}^t, \hat{c}^t, w^t)$；
2. **拓扑偏置修正**：计算综合双轨偏置 $\Delta \ell_{ij, r}^t$，获得干净图后验 $\hat{p}_\theta^{\text{guided}}(A^0 \mid G^t, S, \hat{C}^t)$；
3. **闭式马尔可夫物理后验边缘化**：利用理论转移核 $H_{ij}^t$ 边际化所有潜在干净类别 $w$：
   $$p_\theta^{\text{guided}}(a_{ij}^{t-1} = u \mid A^t, X, S) = \sum_{w=0}^{d_e-1} H_{ij}^t(u \mid a_{ij}^t, w) \cdot \hat{p}_\theta^{\text{guided}}(A_{ij}^0 = w \mid G^t, S, \hat{C}^t)$$
   * $p_\theta^{\text{guided}}(a_{ij}^{t-1} = u \mid A^t, X, S)$：受控反向单步转移后验概率；
   * $H_{ij}^t(u \mid a_{ij}^t, w)$：闭式解析反向转移概率（见 2.2 节定义）。
4. **离散状态转移抽样**：
   $$a_{ij}^{t-1} \sim \operatorname{Categorical}\left( p_\theta^{\text{guided}}(a_{ij}^{t-1} \mid A^t, X, S) \right)$$
   * $a_{ij}^{t-1} \in \{0, \dots, d_e-1\}$：采样得到的下一时刻离散化学键类别。

### 步骤 3：结构解析与合法性检验
在 $t=0$ 获得生成图 $G^0 = (X, A^0)$，通过 RDKit 执行化学价态检查与连通分量解析，输出规范 SMILES 字符串。

---

## 5. 核心设计机理与学术对比 (Rationales & Academic Comparison)

### 5.1 规避规范序信息泄露与对称性破缺机理
* **理论困境**：RDKit 规范序由全图拓扑后验导出：$\pi = f_{\text{rdkit}}(A^0)$。推理初始步 $t=T$ 仅有分子式 $C$，同类元素（如 6 个 C 原子）完全全同，规范序号物理不可得。强行监督会导致置换等变网络输出全同均值（$\hat{z} \to 1/n$），引发严重梯度抵消；
* **对策**：成对共属张量 $M^*$ 与断裂边界张量 $B^*$ 严格定义在无序原子对空间，天然满足置换等变性：
  $$f_\phi(PX, P A^t P^\top) = P f_\phi(X, A^t) P^\top$$
  配合训练期随机置换 $P$，彻底根除了绝对槽位记忆与信息泄露。

### 5.2 避免多分类稀释塌缩的贝叶斯 PMI 优势比机理
* **理论困境**：二元几率比 $\log\frac{\mathcal{E}}{1-\mathcal{E}}$ 仅适用于 Bernoulli 变量。在谱峰数 $K \approx 50$ 的谱图中，单个局部键的综合支持度被全局权重稀释后往往 $<0.1$，二元公式会产生全局负偏置；且在无碎片覆盖时退化为极小负值 $\log \epsilon$；
* **对策**：局部条件多项分布 $\tilde{p}_{ij, r}^t$ 确保概率和为 1，贝叶斯优势比 $\log(\tilde{p}/m_r)$ 衡量超出背景丰度的相对信息增益。覆盖度饱和门控 $\tanh(\beta C_{ij}^t)$ 严格保证在无碎片证据时偏置为 0，实现平滑的物理中性回退。

### 5.3 与代表性前人工作的本质差异

```text
======================================================================================================
对比维度                DiffMS (ICML 2025)            FRIGID (ICML 2026)          FEG-Diff (本文)
------------------------------------------------------------------------------------------------------
表示空间                离散分子图 (X, A)             1D SAFE 序列               离散分子图 (X, A)
碎片物理建模            全局单向量池化压缩            无中间态建模                中间态显式预测 (m̂, b̂, ĉ)
碎片引导发生阶段        仅作为条件输入 (静态)         生成完毕后 (事后修补)       反向马尔可夫单步 (动态导航)
引导数学机制            无 (仅靠黑盒注意力隐式学习)   外挂前向模拟器局部重掩码    双轨拓扑偏置修正 Logits
推理时延开销            1× (标准扩散)                 > 5× (多轮前向模拟器迭代)   ~ 1.15× (轻量头单步前向)
======================================================================================================
```

---

## 6. 第一阶段：谱图编码器预训练 (Stage 1: Spectrum Encoder Pre-training)

针对大规模实验配对质谱数据（NIST20 中 102.7 万张实验 MS/MS 谱图与 2.7 万个分子），第一阶段首要训练**谱图编码器 (Spectrum Encoder)**。该阶段不依赖扩散模型，旨在建立从连续质谱信号到离散分子化学子结构空间的特征映射。

```mermaid
flowchart LR
    Peaks["实验谱峰: S = {(m_k, I_k)}"] --> Embed["1. 谱峰高频正弦与强度嵌入"]
    Embed --> TF["2. 谱图 Transformer (自注意力交互)"]
    TF --> CLS["[CLS] 全局表征 h_global"]
    TF --> PeakFeat["谱峰局部特征 h_k^S<br/>(保留至扩散阶段)"]
    CLS --> MLP["3. 指纹预测头 (MLP + Sigmoid)"]
    MLP --> Loss["4. 目标指纹损失 L_enc (BCE)<br/>与真实指纹 y 计算梯度"]
```

### 步骤 1：输入数据与监督标签定义
* **输入谱图 (Input Spectrum)**：
  $$S = \{(m_k, I_k)\}_{k=1}^K$$
  * $S$：输入实验串级质谱；
  * $K$：选取的特征峰数量（若不足则补零掩码，若超出按丰度排序截断）；
  * $m_k \in \mathbb{R}^+$：第 $k$ 个峰的质荷比（$m/z$）；
  * $I_k \in [0, 1]$：第 $k$ 个峰的归一化相对丰度。
* **监督指纹标签 (Ground-Truth Fingerprint)**：
  根据配对分子的规范 SMILES 计算 Morgan 结构指纹（ECFP4，半径为 2）：
  $$y \in \{0, 1\}^{d_y}$$
  * $y$：分子结构指纹的真实二元向量；
  * $d_y = 2048$：结构指纹向量的位宽（Bit dimension）。

### 步骤 2：谱峰多模态连续嵌入
对每个离散谱峰 $(m_k, I_k)$，融合高频物理位置编码与非线性丰度投影：
$$e_k = \mathbf{W}_e \left[ \text{PE}(m_k) \,\|\, \operatorname{MLP}_I(\sqrt{I_k}) \right]$$
* $e_k \in \mathbb{R}^d$：第 $k$ 个谱峰的输入稠密嵌入向量；
* $d$：模型隐藏层特征维度；
* $\text{PE}(m_k) \in \mathbb{R}^{d/2}$：基于正弦与余弦函数的高频质量位置编码；
* $\operatorname{MLP}_I(\cdot)$：对平方根丰度进行非线性缩放的单层多层感知机；
* $\mathbf{W}_e \in \mathbb{R}^{d \times d}$：线性融合投影矩阵；
* $[ \cdot \,\|\, \cdot ]$：特征拼接操作。

并在谱峰序列首位拼接一个可学习的全局总结标记：
$$E = [e_{\text{cls}}, e_1, e_2, \dots, e_K] \in \mathbb{R}^{(K+1) \times d}$$
* $e_{\text{cls}} \in \mathbb{R}^d$：可学习的 `[CLS]` 分类标记向量。

### 步骤 3：谱图自注意力特征提取
通过多层 Transformer 编码器建立碎片峰间的全解离关系（捕捉母离子与碎片峰、碎片峰之间的中性丢失质量关联）：
$$H = \operatorname{TransformerEncoder}(E)$$
$$h_{\text{global}} = H_0 \in \mathbb{R}^d, \quad h_k^S = H_k \in \mathbb{R}^d \quad (1 \le k \le K)$$
* $H \in \mathbb{R}^{(K+1) \times d}$：Transformer 输出的上下文特征矩阵；
* $h_{\text{global}} \in \mathbb{R}^d$：聚合全谱图宏观信息的全局表征向量；
* $h_k^S \in \mathbb{R}^d$：第 $k$ 个局部峰的稠密上下文表征向量（冻结或作为后续扩散引导模块的特征输入）。

### 步骤 4：分子结构指纹概率预测
将全局表征 $h_{\text{global}}$ 投射至分子子结构指纹空间：
$$\hat{y} = \sigma\left( \mathbf{W}_2 \operatorname{GELU}(\mathbf{W}_1 h_{\text{global}} + \mathbf{b}_1) + \mathbf{b}_2 \right)$$
* $\hat{y} \in (0, 1)^{d_y}$：编码器对目标分子各子结构片段存在性的预测概率向量；
* $\mathbf{W}_1 \in \mathbb{R}^{d_{\text{ff}} \times d}, \mathbf{b}_1 \in \mathbb{R}^{d_{\text{ff}}}$：预测头第一层前馈权重与偏置；
* $\mathbf{W}_2 \in \mathbb{R}^{d_y \times d_{\text{ff}}}, \mathbf{b}_2 \in \mathbb{R}^{d_y}$：输出层权重与偏置；
* $\sigma(\cdot)$：逐元素 Sigmoid 激活函数；
* $\operatorname{GELU}(\cdot)$：高斯误差线性单元激活函数。

### 步骤 5：训练损失函数与优化目标
采用多标签二元交叉熵损失函数（BCE Loss）监督编码器参数 $\psi$：
$$\mathcal{L}_{\text{enc}}(\psi) = -\frac{1}{d_y} \sum_{d=1}^{d_y} \left[ y_d \log \hat{y}_d + (1 - y_d) \log (1 - \hat{y}_d) \right]$$
* $\mathcal{L}_{\text{enc}}(\psi)$：谱图编码器在单张质谱上的标量训练损失；
* $\psi$：编码器全部可学习参数集合（含嵌入层、Transformer 与预测头）；
* $y_d \in \{0, 1\}$：第 $d$ 个分子结构指纹位点的真实二元标签；
* $\hat{y}_d \in (0, 1)$：模型对第 $d$ 个位点的预测置信概率。

### 步骤 6：预训练质量评估准则
在验证集上采用化学结构通用相似度指标评价编码器表征质量：
1. **宏观 Tanimoto / Jaccard 相似度**（阈值 $\tau = 0.5$ 二值化）：
   $$\operatorname{Tanimoto}(\hat{y}, y) = \frac{\sum_{d=1}^{d_y} \mathbb{I}[\hat{y}_d > \tau \land y_d = 1]}{\sum_{d=1}^{d_y} \mathbb{I}[\hat{y}_d > \tau \lor y_d = 1]}$$
   * $\mathbb{I}[\cdot]$：指示函数；Tanimoto 分数达到 $0.70 \sim 0.85$ 表明编码器已具备优异的质谱拓扑解析能力。
2. **余弦相似度 (Cosine Similarity)**：
   $$\operatorname{Cosine}(\hat{y}, y) = \frac{\hat{y}^\top y}{\|\hat{y}\|_2 \|y\|_2}$$
   * 衡量连续预测概率向量与真实分子指纹向量的方向对齐程度。

