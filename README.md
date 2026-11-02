# 基于碎片证据引导的离散图扩散质谱结构解析

本项目研究从 **MS/MS 实验谱图与母体分子式生成母体分子图，再转换为规范 SMILES**。整体过程分为三个部分：先学习全局谱图和逐峰表征，再学习逐峰碎片证据，最后将证据动态定位到当前母图，修正离散图扩散中的局部键型概率。

本文给出完整的方法设计与验证路线。仓库已具备谱图编码、稀疏候选映射监督和键概率修正等基础；显式碎片向量预测、更强的动态定位等模块仍需实现与验证。设计参数是实验起点，不代表已测得的最优配置或性能结论。

## 1. 任务定义与信息边界

### 1.1 输入和输出

输入实验谱图为：

$$
S=\{(m_k,I_k)\}_{k=1}^{K},
$$

其中 $m_k$ 为峰的原始质荷比，$I_k$ 为归一化强度。另输入已知母体分子式 $C$；加合物、离子模式、前体质荷比和碰撞能量等实验条件在可用时使用，缺失时需有明确标记。

输出母体二维图 $G^0=(X,A^0)$，经化学合法性和完整分子式检查后转换为规范 SMILES。固定重原子类型与数量并不保证氢数正确，最终必须检查隐式氢。初始版本以明确标准化规则下的二维拓扑为评估对象，不宣称恢复全部立体化学。

### 1.2 训练候选不能作为推理输入

当前[碎片注释器](data_processing/README.md)读取已知母体 SMILES，枚举连通子图并匹配谱峰。因此训练时可获得：

$$
(S,C,G^0,\{\mathcal F_k\}),
$$

其中 $\mathcal F_k$ 是峰 $k$ 的候选碎片及母体原子映射集合。实际推理时只拥有谱图、分子式及可获得的实验条件：

$$
(S,C)\longrightarrow\widehat G\longrightarrow\mathrm{SMILES}.
$$

真实母体图、由真实母体枚举的候选、母体原子编号与注释覆盖标记，只用于训练标签或离线诊断，不进入推理条件。模型必须学会从逐峰表征预测碎片证据，并结合当前噪声图进行定位。

若未来引入仅依赖谱图和分子式的外部候选生成器，需要单独验证其候选召回率，并在训练和推理中使用一致的输入来源。

### 1.3 整体信息流

```mermaid
flowchart TD
    S[MS/MS 谱图与可用实验条件] --> SE[谱图编码器]
    SE --> GS[全局谱图向量]
    SE --> HS[逐峰表征]
    HS --> FP[预测碎片证据向量]
    C[母体分子式] --> X[固定重原子类型与数量]
    X --> GD[图扩散去噪器]
    AT[当前噪声图与时间] --> GD
    GS --> GD
    GD --> HP[原子和原子对表征]
    HP --> LOC[碎片动态定位与局部证据预测]
    FP --> LOC
    LOC --> BIAS[局部键型 logits 修正]
    GD --> BIAS
    BIAS --> REV[结合解析后验反向采样]
    REV --> OUT[合法母图与规范 SMILES]
    ANN[训练专用：候选碎片和原子映射] -.监督.-> FP
    ANN -.监督.-> LOC
```

## 2. 注释、多候选与数据规模控制

### 2.1 区分结构、映射和事件

对峰 $k$，设有 $J_k$ 个候选结构：

$$
\mathcal F_k=\{F_{kc}\}_{c=1}^{J_k}.
$$

候选 $c$ 可能在母体中具有多个映射 $\mathcal O_{kc}$，其数量为 $M_{kc}$。需要分别保存：

| 信息 | 内容 | 用途 |
| --- | --- | --- |
| 碎片结构 | 元素、内部连接、键型 | 学习碎片向量 |
| 母体映射 | 对应母体原子集合及索引转换 | 定位监督 |
| 化学事件 | 氢转移、重排、离子状态、图编辑 | 区分来源子图与产物结构 |

同构碎片尽量共享结构编码，多个出现位置作为独立映射保留。去重时不能丢失与监督有关的事件差异。结构编码器不使用母体原子编号。

当前注释器包含直接子图、局部氢转移和 McLafferty 重排假设。**母体来源子图与最终产物离子不一定具有相同键型**：不能把重排产物中新形成的双键直接作为母体双键标签。第一版优先验证直接子图证据，再加入带事件标记的候选。

### 2.2 等先验与候选竞争

没有可信候选置信度时，同一峰内候选等先验，候选内部的多个映射均分其先验：

$$
\rho_{kc}=\frac1{J_k},\qquad
\rho_{kco}=\frac1{J_kM_{kc}}.
$$

这避免映射数量多的候选自动获得更大先验。注释器排序与候选排名不解释为校准概率。

候选是可能的解释，不能要求所有候选同时成立；一个观测峰也可能对应多个形成途径，因此不预设恰好存在唯一真实候选。不同峰的候选不构造笛卡尔积，而是逐峰计算监督，再通过共享谱图上下文和母图建模关联。

### 2.3 无注释峰

无候选峰继续参与谱图编码、全局结构学习和适用的自监督任务，只跳过需要候选标签的损失。无注释表示监督缺失，不表示该峰没有结构信息或所有结构假设均错误。完全无注释的谱图仍可训练基础图扩散。

必须分开使用：

- `peak_mask`：是否为真实观测峰，区别于 padding。
- `annotation_mask`：训练时是否具有可用候选监督。
- 预测证据门控：推理时由可见输入计算的贡献权重，可选且需验证。

训练期的 `annotation_mask` 不能直接充当推理期门控。

### 2.4 分开设置峰和候选预算

| 预算 | 建议实验起点 | 策略 |
| --- | --- | --- |
| 谱图编码峰数 $K_{\mathrm{spec}}$ | 128，后续比较 256 | 强峰与质量区间覆盖结合 |
| 每次碎片监督峰数 $K_{\mathrm{frag}}$ | 32～64 | 从有标签峰中轮换采样 |
| 每峰候选数 | 4～8 | 超限时均匀随机抽样 |
| 每候选映射数 | 2～4 | 去重后轮换采样 |
| 隐层及碎片向量维度 | 256 | 先与现有主干一致 |

这些是拟验证参数，当前配置仍以仓库配置文件为准。谱图编码可读取更多峰，同时只对部分峰计算昂贵的碎片损失。

不能永久截取候选排序最前面的若干项，否则候选等先验会被排序规则隐式改变。轮换抽样可提高覆盖，但子集上的对数边缘损失只是完整目标的近似，需比较抽样规模带来的偏差。若要保留完整目标，分块计算全部候选并稳定累计 `logsumexp`。

磁盘和 batch 中保存共享碎片图、稀疏原子索引、候选分组及事件元数据，避免预存“峰×候选×映射×母体原子对×键类别”的稠密标签。

## 3. 第一步：端到端学习全局谱图与逐峰表征

### 3.1 共享编码器的两类输出

谱图编码器输出：

$$
(g_S,\{h_k\}_{k=1}^{K_{\mathrm{spec}}})
=\operatorname{SpecEnc}(S;C,\mathrm{metadata}),\qquad g_S,h_k\in\mathbb R^d.
$$

$g_S$ 提供母体整体结构条件，$h_k$ 表示峰在整张谱图上下文中的含义，用于碎片预测。谱图编码器不单独预训练：每次扩散训练都从随机初始化（或明确指定的已有检查点）开始，并与图去噪器和碎片证据头一起优化。默认训练不传入预训练检查点，谱图编码器通过最终生成损失和碎片监督损失获得梯度。

峰输入包括连续质量编码、多尺度强度 $I_k,\sqrt{I_k},\log(1+10I_k)$ 和可用的前体质量差。可进一步在注意力中建模峰间质量差。只有在电荷和加合物等条件允许时，质量差才能解释为中性丢失；不能以最大观测峰静默替代真实前体并赋予相同物理语义。

### 3.2 直接训练目标

$$
\mathcal L_{\mathrm{direct}}
=\mathcal L_{\mathrm{diff}}
+\mathcal L_{\mathrm{frag}}
+\lambda_z\mathcal L_{\mathrm{vector}}.
$$

- **生成监督**：$\mathcal L_{\mathrm{diff}}$ 通过全局向量 $g_S$ 反向更新谱图编码器。
- **碎片监督**：$\mathcal L_{\mathrm{frag}}$ 通过逐峰向量 $h_k$ 更新谱图编码器和证据头；$\mathcal L_{\mathrm{vector}}$ 训练候选碎片描述向量。

上述损失在同一训练过程中联合优化，不设置独立的谱图预训练阶段。逐峰表征的碎片语义由第 4 节监督学习；某张谱图没有候选时，该样本仍通过扩散损失训练编码器，只跳过缺少标签的碎片证据和描述向量损失。可用实验条件若未接入当前模型，则按现有接口处理，不改变其余模型环节。

## 4. 第二步：碎片向量预测与母图动态定位

### 4.1 从候选子图构造训练描述

对每个候选映射，从训练母体图中提取一个定长碎片描述目标，包括：原子元素组成比例、映射内部的键类别比例、原子度数分布、环秩特征和碎片大小。这样候选映射保持稀疏，不需要把所有候选展开为稠密图张量。该描述刻画子图的组成和部分拓扑统计，不等同于完整、唯一的碎片结构编码；带电状态和重排事件仍须按注释字段区分。

### 4.2 从峰表征预测碎片证据

推理使用预测向量：

$$
\widehat z_k=\operatorname{FragPredictor}(h_k).
$$

预测向量 $\widehat z_k$ 经描述头映射为 $\widehat y_k$。训练对每个候选映射构造目标 $y_{kco}$，计算描述损失 $d_{kco}=\operatorname{SmoothL1}(\widehat y_k,y_{kco})$，并按均等候选和映射先验软边缘化：

$$
\mathcal L_{\mathrm{vector},k}
=-\log\sum_{c,o}\rho_{kco}\exp(-d_{kco}),
\qquad \sum_{c,o}\rho_{kco}=1.
$$

该目标允许多个合理候选参与训练，不预先把它们平均成一个可能不存在的结构。预测向量还与图主干的原子对表征进行低秩交互，参与共属、内部键和边界证据预测，因此训练时的碎片描述学习会影响最终键 logits。推理时模型只根据逐峰表征产生该向量，不需要真实候选或映射。

目前每峰预测一个向量；更完整的候选图编码及多槽位预测可作为后续扩展，须通过单独消融验证。

### 4.3 预测原子对证据并影响母图

当前噪声图主干输出原子对表示 $h_{ij}^t$。证据头将它与逐峰碎片向量 $\widehat z_k$ 做低秩交互，直接预测共属概率、内部键型分布和边界连接概率：

$$
\widehat b_{kijr}^t=P(a_{ij}^0=r\mid\text{同属碎片及当前条件}),
\qquad
\widehat c_{kij}^t=P((i,j)\text{ 为真实母体边界连接键}\mid\text{当前条件}).
$$

内部键分布包含“无键”类别。共属不意味着两原子直接相连，不能把碎片内所有原子对都推向成键。边界输出预测真实母体中跨越碎片边界的连接键，后续引导时提高母图有键概率。当前实现以原子对为单位预测共属，不单独预测节点归属，也不强制共属矩阵对应连通子图；节点级归属和连通约束可作为后续扩展。

### 4.4 多候选映射监督

令 $v_{kco,i}$ 为候选映射的真实原子归属，构造：

$$
M_{kco,ij}=v_{kco,i}v_{kco,j},\qquad
B_{kco,ij}=|v_{kco,i}-v_{kco,j}|\mathbf1[A^0_{ij}\neq0].
$$

内部键标签取真实母体 $A^0$，只在共属原子对上使用。每个候选映射的损失为：

$$
D_{kco}^t=
\alpha_v\ell_{\mathrm{atom}}
+\alpha_m\ell_{\mathrm{membership}}
+\alpha_b\ell_{\mathrm{bond}}
+\alpha_c\ell_{\mathrm{boundary}}.
$$

各项按有效原子或原子对归一化，检查无键类别不平衡；无有效内部原子对时跳过相应项，不能产生除零。随后软边缘化：

$$
\mathcal L_{\mathrm{frag},k}^t
=-\log\sum_{c,o}\rho_{kco}\exp(-D_{kco}^t).
$$

这是加权弱监督软选择目标，不是经校准的候选真实性后验。低损失候选也可能只是更容易拟合；需记录候选覆盖和拟合选择的变化，防止只学习容易的解释。

训练时同步随机置换母图与所有候选映射，确保模型依赖结构而不是原子编号。碎片描述向量、动态原子对证据与局部损失共同训练，但真实映射只进入监督路径。

## 5. 第三步：局部碎片证据引导图扩散

### 5.1 固定原子，扩散键类别

$X\in\{0,1\}^{n\times d_v}$ 由分子式决定重原子类型与数量；仅对无序原子对的键类别加噪。设 $d_e=5$，分别对应无键、单键、双键、三键和芳香键。全程保持无向对称、类别归一化和对角线无键。

令训练集键类别边缘分布为 $\pi_E$：

$$
Q^t=(1-\beta_t)I+\beta_t\mathbf1\pi_E^\top,\qquad
\bar Q^t=Q^1\cdots Q^t
=\bar\alpha_t I+(1-\bar\alpha_t)\mathbf1\pi_E^\top.
$$

训练时直接从 $q(a_{ij}^t\mid a_{ij}^0)=\operatorname{Cat}(a_{ij}^0\bar Q^t)$ 抽取随机时间步的噪声图。基础去噪器输出对干净图的预测：

$$
\ell_{\mathrm{base}}^t=f_\theta(X,A^t,t/T,g_S).
$$

### 5.2 内部键证据聚合

候选等先验与峰贡献权重是两个概念。第一版对参与聚合的真实峰等权；后续比较强度加权和可学习门控。令非负峰权重为 $w_k$，总和为 1；使用门控时可再乘 $g_k^t\in[0,1]$，避免归一化抵消绝对置信度。

定义局部覆盖度和内部键分布：

$$
C_{ij}^t=\sum_k w_kg_k^t\widehat m_{kij}^t,
\qquad
\bar b_{ijr}^t=
\frac{\sum_kw_kg_k^t\widehat m_{kij}^t\widehat b_{kijr}^t}
{C_{ij}^t+\epsilon}.
$$

第一版可令 $g_k^t=1$。候选监督峰的抽样不应被解释为推理时已知哪些峰有正确证据；推理根据可见峰统一执行预测。若为节省推理开销筛峰，训练与推理采用相容的筛选规则。

以训练键频率为参考，采用有界修正：

$$
\Delta\ell_{\mathrm{intra},ijr}^t
=\tanh(\beta C_{ij}^t)
\operatorname{clip}\!\left(
\log\frac{\bar b_{ijr}^t+\epsilon}{\pi_{E,r}+\epsilon},-L,L\right).
$$

显式保证 $C_{ij}^t=0$ 时修正为零，并检查小覆盖度下的数值稳定性。该式是启发式偏置，不等同于校准后的证据似然比。

### 5.3 边界连接与时间调度

真实母体中的边界键在碎裂时被切断，但母体生成时应恢复连接。因此边界证据支持母体“有键”，不能直接将其作为删除母体键的指令。

令 $S_{ij}^t=\sum_kw_kg_k^t\widehat c_{kij}^t$。一种第一版设计是对无键类别减去 $\eta S_{ij}^t$，对所有有键类别加上相同偏置，以保留它们之间由基础模型决定的相对概率；后续再比较边界键型预测。该等量偏置与当前按键先验分配偏置的实现需要独立消融。

最终修正为：

$$
\ell_{\mathrm{guided},ijr}^t
=\ell_{\mathrm{base},ijr}^t
+\lambda(t)(\Delta\ell_{\mathrm{intra},ijr}^t+\Delta\ell_{\mathrm{bound},ijr}^t),
\qquad
\lambda(t)=\lambda_0(1-t/T)^\gamma.
$$

反向过程从 $T$ 走向 0，先弱引导、后强引导。可从 $\gamma=2$ 开始比较，防止高噪声时错误定位被放大。预测熵或峰强度并不是经过校准的可靠性，门控不能仅凭降低损失就宣称识别了错误候选。

### 5.4 从干净图预测到反向采样

先计算：

$$
\widehat p_{ij}^t(w)=\operatorname{softmax}(\ell_{\mathrm{guided},ij}^t)_w.
$$

这是 $A^0$ 的预测，不是 $A^{t-1}$ 的分布。令当前键类别为 $v$、待抽样类别为 $u$、干净类别为 $w$：

$$
q(u\mid v,w)=\frac{Q^t_{u,v}\bar Q^{t-1}_{w,u}}{\bar Q^t_{w,v}},
\qquad
p_\theta(a_{ij}^{t-1}=u\mid A^t,S,C)
=\sum_wq(u\mid v,w)\widehat p_{ij}^t(w).
$$

从键边缘分布初始化 $A^T$，逐步抽样至 $A^0$。谱图条件和碎片预测向量可在一次采样开始前缓存，动态定位与局部证据需随当前噪声图更新；联合训练时缓存不能跨越编码器参数更新。所有抽样保持对称和有效图掩码。

## 6. 单阶段端到端训练与损失

谱图编码器、基础图去噪器和碎片证据分支从同一训练开始共同优化。谱图编码器默认随机初始化；不先运行独立谱图预训练，也不要求预训练检查点。若显式提供已有编码器检查点，则作为可选初始化，训练时仍参与联合更新。

联合损失为：

$$
\mathcal L=
\mathcal L_{\mathrm{diff}}
+\mathcal L_{\mathrm{frag}}
+\lambda_z\mathcal L_{\mathrm{vector}}.
$$

其中 $\mathcal L_{\mathrm{diff}}$ 是当前引导后键类别的扩散去噪损失，$\mathcal L_{\mathrm{frag}}$ 是候选映射软边缘化得到的共属、内部键和边界证据损失，$\mathcal L_{\mathrm{vector}}$ 是候选子图描述向量损失。三项分别经全局向量 $g_S$、逐峰向量 $h_k$ 和预测碎片向量更新谱图编码器、证据头及向量预测头，使编码器从随机初始化开始直接学习生成任务需要的表示。训练时证据头在不同噪声时间步学习，不能只在干净图上拟合后直接用于高噪声图。

无候选样本的碎片监督项跳过，其余适用损失继续计算。新增损失权重、温度及门控策略均以验证集选择，不把多项损失下降直接解释为最终结构准确率提升。

## 7. A800 80G 与动态多卡训练

### 7.1 计算和显存开销

主要量级为谱图注意力 $O(BK_{\mathrm{spec}}^2d)$、母图表征 $O(Bn^2d)$ 和逐峰证据 $O(BK_{\mathrm{frag}}n^2d_e)$。节点归属本身可用 $O(BKn)$ 表示，但重构内部键和边界证据仍涉及原子对运算，不能据此宣称整体开销降为线性。

训练损失还受到候选数与映射数影响。优先使用共享碎片编码、稀疏映射、峰与候选分块，以及按分子大小、峰数和候选预算分桶。分块时应检查自动微分保存的中间量，避免只在前向中分块但反向仍保留全部激活。

### 7.2 根据可见 GPU 调整

目标服务器为 A800 80G，每次可用卡数可能不同。根据 `CUDA_VISIBLE_DEVICES` 后实际可见设备设置进程数，支持单卡及任意可用卡数，不写死 8 卡：

$$
B_{\mathrm{effective}}
=B_{\mathrm{perGPU}}\times N_{\mathrm{visibleGPU}}\times N_{\mathrm{accumulation}}.
$$

采用 BF16 混合精度作为服务器实验选项。每卡 batch 先按真实尺寸分布短测，再逐步提高，为最大分子、峰数波动和验证采样保留余量。优先提高每秒处理谱图或分子数，显存占用作为辅助指标；变更有效 batch 时重新检查学习率与收敛。

分布式训练需要验证数据分片、有效损失归一化、变长样本负载均衡与同步步数，避免缺注释样本造成不同进程的训练路径不一致。

### 7.3 日志与全流程检查

持久化保存配置、随机种子、检查点和训练日志。至少记录损失分项、验证指标、吞吐量、峰值显存、实际 batch、可见卡数、候选截断与采样覆盖统计；终端只显示必要进度和异常。

后续修改训练代码时，使用 conda 的 `pytorch` 环境与现有小规模数据完成短测，覆盖随机初始化的谱图编码器联合训练、候选监督、反向传播、检查点保存/恢复和少量分子采样。检查应覆盖无注释峰、单原子碎片、多候选、多映射及掩码情况，不为检查新增测试脚本；必要训练产物保存到已有或配置指定的输出位置。

## 8. 输出、实验与失败情形

### 8.1 最终结构处理

对生成候选执行价态、芳香性、连通性、完整分子式及隐式氢检查，再生成规范 SMILES 并去重。固定元素和五类键不能完整覆盖全部带电体系，需明确支持元素、形式电荷、盐和标准化范围。

生成多个候选后，可以使用推理可计算的谱图一致性分数排序。任何依赖真实目标结构的注释分数只能用于诊断，不能用于实际候选筛选。

### 8.2 端到端消融实验

按分子身份或骨架隔离训练、验证和测试集；同一分子的不同能量谱不得跨集合。每个模式均从随机初始化训练谱图编码器，使用相同训练数据、模型大小、batch、训练轮数、检查点选择方法和采样预算。建议每种模式使用相同的 3 个随机种子（例如 42、123、2024），以验证损失选择 checkpoint，测试集只做最终报告。

为控制峰数 × 候选数 × 原子映射数造成的计算量，数据读取默认每峰最多保留 16 个候选、每候选最多 16 个来源映射；每个训练步再对每峰每候选最多随机取 4 个映射，验证时固定取前 4 个。抽样后仍在有效候选之间均分先验概率，并在每个候选内部均分所选映射概率；实际使用的上限写入 `train.log`。

| 模式 | 代码开关 | 改动 | 主要回答的问题 |
| --- | --- | --- | --- |
| 完整模型 | `full` | 碎片监督、内部键与边界引导、动态峰权重全部启用 | 完整系统的基准表现 |
| 全局谱图基线 | `global_only` | 只使用全局谱图向量和图扩散；关闭局部引导与碎片损失 | 峰级碎片链路相对基础条件扩散的收益 |
| 仅碎片监督 | `supervision_only` | 保留碎片映射损失，但不让局部证据修改扩散 logits | 碎片监督对编码器的辅助学习效果 |
| 无碎片监督 | `no_fragment_supervision` | 保留局部证据引导，移除候选/映射监督损失 | 弱监督标签对局部证据的作用 |
| 无碎片向量 | `no_fragment_vector` | 不预测或使用峰级碎片向量，也移除碎片描述向量损失；保留峰表征驱动的局部证据和映射监督 | 学到的碎片向量是否改善局部证据与结构生成 |
| 无内部键引导 | `no_internal_guidance` | 只保留边界连接证据 | 内部键型信息的独立贡献 |
| 无边界引导 | `no_boundary_guidance` | 只保留碎片内部证据 | 边界连接信息的独立贡献 |
| 等权峰 | `uniform_peak_weights` | 将动态强度/不确定性峰权重改为有效峰均分 | 自适应峰权重是否优于均匀聚合 |

启动例子（为每个模式分别运行；按实际数据路径补齐参数，并分别用 `--seed 42`、`--seed 123`、`--seed 2024` 重复）：

```powershell
conda run -n pytorch python -m src.train --ablation full --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
conda run -n pytorch python -m src.train --ablation global_only --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
conda run -n pytorch python -m src.train --ablation supervision_only --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
conda run -n pytorch python -m src.train --ablation no_fragment_supervision --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
conda run -n pytorch python -m src.train --ablation no_fragment_vector --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
conda run -n pytorch python -m src.train --ablation no_internal_guidance --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
conda run -n pytorch python -m src.train --ablation no_boundary_guidance --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
conda run -n pytorch python -m src.train --ablation uniform_peak_weights --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
```

每次运行写入独立的 `fegdif_<mode>_seed<seed>_<timestamp>` 目录，包含实际配置、训练日志、验证损失最优的 `best.pt` 和 `eval_metrics.json`。`batch_size` 是每张卡的批量大小；使用单卡时直接运行上面的命令。多卡时只需将 `CUDA_VISIBLE_DEVICES` 设为要使用的卡，并令 `torchrun --nproc_per_node` 等于可见卡数，例如在 PowerShell 中：

```powershell
$env:CUDA_VISIBLE_DEVICES = "0,2,5"
$gpuCount = ($env:CUDA_VISIBLE_DEVICES -split ",").Count
conda run -n pytorch torchrun --nproc_per_node=$gpuCount -m src.train --ablation full --seed 42 --train-annotations "path\to\train_annotations.jsonl.gz" --val-annotations "path\to\validation_annotations.jsonl.gz" --test-annotations "path\to\test_annotations.jsonl.gz"
```

该例会使用 3 张可见卡；改成任意卡子集时，相应设置 `CUDA_VISIBLE_DEVICES` 即可。每卡 batch 从 `configs/train/train_default.yaml` 的 `batch_size` 调整，默认 64；根据实际分子大小和峰数先做短跑，确认显存余量后再调高。

所有模式完成后可生成跨随机种子汇总：

```powershell
conda run -n pytorch python -m src.analysis.evaluate_ablations --diffusion-ablation --checkpoint-dir outputs
```

对每个模式的最佳检查点，在同一测试输入和相同随机种子下进行重复采样。`--ablation` 必须与训练检查点对应，`--samples-per-input` 控制每张谱图生成数，输出含 Top-1、Top-k、合法率、分子式符合率和唯一率：

```powershell
conda run -n pytorch python -m src.sample --ablation full --seed 42 --checkpoint "outputs\fegdif_full_seed42_<timestamp>\best.pt" --samples "path\to\test_samples.json" --samples-per-input 10 --output "outputs\sampling_full_seed42.json"
```

对八个模式和三个训练/采样种子重复以上流程，再次运行 `--diffusion-ablation` 可同时汇总训练损失和 `sampling_*.json` 中的结构指标。测试结构不得用于选 checkpoint 或调参。碎片定位指标只在有可靠人工或参考映射的数据上计算；注释器生成的弱标签拟合分数不能解释成真实碎裂准确率。

## 9. 相关研究

- [DiffMS](https://arxiv.org/abs/2502.09571)：分子式约束的谱图到离散分子图扩散，为主干设计提供参考。
- [DreaMS](https://www.nature.com/articles/s41587-025-02663-3)：谱图上下文表征学习相关研究，仅作背景参考；本项目当前训练流程不采用单独预训练。
- [注释器说明](data_processing/README.md)：当前候选枚举、化学事件、原子映射及局限的具体定义。

本方案新增的峰—碎片对齐、动态定位和局部引导组合需要独立验证，不将上述工作的实验结果直接归属于本项目。

## 10. 当前实现与下一步

| 模块 | 当前基础 | 计划补充或验证 |
| --- | --- | --- |
| [谱图编码](src/models/spectra_encoder.py) | 全局与逐峰向量；训练时可随机初始化并接收扩散及证据损失梯度 | 分子式接入、更多峰预算、与扩散任务一致的条件接口 |
| [候选数据](src/datasets/fegdif_dataset.py) | 稀疏候选映射与固定数量上限 | 轮换采样、共享碎片图、事件区分 |
| [训练流程](src/train.py) | 通过扩散、候选/映射证据和碎片描述向量损失端到端训练；可选加载编码器检查点 | 候选图结构编码及映射轮换采样 |
| [证据估计](src/models/evidence_estimator.py) | 碎片描述向量参与低秩原子对交互，预测共属、内部键和边界证据 | 候选图结构向量、节点归属与连通约束 |
| [扩散模型](src/models/diffusion_model.py) | 全局条件、局部 logits 修正与可切换消融；注释掩码只用于训练监督 | 修正限幅及边界策略比较 |
| [采样](src/sample.py) | 分子图反向生成；支持指定消融模式、随机种子及每个输入多次采样，并报告 Top-1/Top-k | 更完整的结构化消融汇总与证据诊断 |

当前直接训练默认每张谱图最多使用 64 个峰；注释数据接口默认候选与映射上限均为 16，不等于本文建议的采样预算。训练入口只有显式传入 `--pretrained-encoder` 或配置检查点时才加载编码器检查点；省略该选项即从随机初始化开始联合训练。当前扩散前向不传入额外实验元数据，也未接入显式碎片图编码器，因此本文其他尚未接入的方案仍需实现和验证。

建议后续加强动态定位交互，改进候选轮换和分块，逐步纳入化学事件并运行完整消融。每一步检查信息泄漏、数值稳定性与实际显存开销，再进入服务器全量训练。
