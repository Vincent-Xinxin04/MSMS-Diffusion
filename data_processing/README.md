# MS/MS 碎片注释算法

本文档说明 [`annotate_icicle_msms.py`](./annotate_icicle_msms.py) 如何为实验 MS/MS 峰生成母体结构上的碎片候选。注释结果是用于训练和后续复核的**候选证据**，不等同于已验证的产物离子结构或已证实的反应路径。

## 算法流程

### 1. 构建母体碎片拓扑

程序读取母体 SMILES，建立 RDKit 分子图，并使用 ICICLE/MAGMa 风格的逐步原子移除方法枚举连通子图。默认最多扩展 3 层，断键权重预算为 6。重复子图以图哈希合并，同时保留父节点、移除原子和断键边界等来源信息。

### 2. 为直接碎片建立离子候选

对每个子图计算分子式，并按前体加合物和离子模式建立产物离子假设。候选质量使用单同位素质量、电子质量修正和前体电荷计算。质量索引保留母体原子掩码、子图分子式、离子分子式、内部键、边界键、拓扑深度和前驱碎片路径。

### 3. 扩展有来源记录的化学事件

在直接拓扑候选之外，程序可以启用以下候选事件：

* **局部氢转移**：仅考察只有一根边界键的碎片。跨越该断键的两端中，供氢原子必须在母体结构上至少有一个氢；程序分别尝试互补部分向保留碎片转移一个氢，以及保留碎片向互补部分转移一个氢。保留侧和互补侧都必须通过 RDKit 结构/价态检查，且两侧分子式变化必须守恒，才保留该候选。
* **McLafferty 重排**：只在正离子模式尝试。程序查找羰基碳—α 碳—β 碳—γ 碳路径，要求 α—β 是当前唯一边界键，γ 碳有可转移氢。候选图记录 α—β 断裂、γ 氢转移至羰基氧、离子侧 C—O 与 C—α 键级变化，以及互补侧 β—γ 成键级变化；两侧结构和分子式均须通过 RDKit 检查并保持氢守恒。

每个化学事件记录规则 ID、事件 ID、氢转移方向、供体/受体原子索引、净氢变化、边界键和图编辑。原始直接碎片候选始终保留，规则候选不会覆盖它。

### 4. 将候选质量匹配到谱峰

每个观测峰按配置的 ppm 容差和保留的原始 m/z 精度匹配候选。排序依次参考质量误差、证据等级、离子状态优先级、断键分数和拓扑深度。`candidate_rank` 只是排序，不是概率；当前实现不会输出校准后的 posterior probability。

### 5. 处理 NIST 前体类型

解析器识别 `[M...]`、`[nM...]`、`[Cat...]` 和 `[An...]`。多聚体前体的质量检查按分子倍数计算；当前碎片候选只覆盖多聚体解离后来自单个母体分子的离子，`precursor_type_status` 会标为 `supported_multimer_monomer_products_only`，并在 `ion_state_origin` 中说明这一假设。多聚体整体前体峰另作为质量假设输出，其聚集结构没有建图。已在 split 中出现的 V、Cu、Ag、Sn、Pt 和 Au 也纳入元素表。

`+ni` 表示前体选中了非单同位素体。由于当前算法没有追踪重同位素落在碎片侧还是中性丢失侧，这类谱图标为 `unsupported_precursor_isotope_variant`，不再按单同位素质量生成候选。无法解析的前体类型同样标为 `unsupported_precursor_type`，不再静默套用 `[F+H]+` 或 `[F-H]-`。显式同位素标记的结构也会以清楚的枚举错误拒绝，避免用普通元素质量误算。

## 证据等级

| 候选类型 | 输出的 `candidate_evidence_tier` | 含义 |
| --- | --- | --- |
| 直接拓扑碎片 | `direct_subgraph_hypothesis` | 母体连通子图及离子/加合物质量假设 |
| 单断键局部氢转移 | `local_transfer_rule_hypothesis` | 有供体、受体和断键记录的一氢转移候选 |
| McLafferty 模式 | `motif_supported_rearrangement_hypothesis` | 满足羰基与 γ-H 局部模式的重排候选 |
| 多聚体前体质量 | `explicit_multimer_precursor_hypothesis` | 按 `[nM...]` 前体类型计算的聚集体质量；聚集结构本身未建图 |

证据等级表示候选生成方式，不代表实验确认度。`candidate_product_smiles` 和 `complementary_product_smiles` 表示不含离子态加合物的反应产物骨架；加合物和电荷仍单独表示为质量假设。局部转移规则暂不区分转移的是 H 原子还是质子，`charge_localization_status` 会标记电荷位置未建模。RDKit 检查不能替代能量计算、碰撞能量条件或人工谱图核验。

## 输出字段

注释记录使用 `icicle_msms_fragment_hypothesis_annotation_v7` schema。`domain` 中包含 `precursor_type_status`、`precursor_base_species`、`precursor_molecule_multiplier` 和 `precursor_isotope_offset`，用于说明前体类型如何解析。每个峰的 `candidates` 中，除质量误差和原有拓扑来源字段外，还包括：

* `chemical_event_type`、`candidate_evidence_tier`、`event_rule_id`、`event_id`、`charge_localization_status`
* `hydrogen_shift`、`hydrogen_transfer`
* `graph_edits`
* `candidate_product_formula`、`candidate_product_smiles`、`candidate_product_structure_status`
* `complementary_product_formula`、`complementary_product_smiles`、`complementary_product_structure_status`、`formula_balance_status`

原子索引属于注释器内部经过 InChI 往返后的母体图；氢供体/受体也会提供原始 SMILES 索引映射及其唯一性状态。若原始 SMILES 的映射不唯一，映射状态会明确标出。`candidate_product_smiles` 只用于通过结构检查的化学事件候选；直接子图仍使用原有的 `fragment_smiles` 表示。

`hydrogen_shift` 是相对直接拓扑子图的氢数变化；`candidate_product_formula` 和产品 SMILES 不含后续的前体加合物。用于峰匹配的最终元素组成在 `ion_formula` 中，离子电荷在 `ion_charge` 中。

主输出目录包括：

* `annotations.jsonl.gz`：逐谱图完整结果，包含所有候选和来源字段。
* `peak_annotations.tsv.gz`：逐峰、逐候选的表格导出；嵌套事件字段使用 JSON 编码。
* `molecules.jsonl.gz`、`smiles_mapping.jsonl.gz`：结构碎片 DAG 和输入 SMILES 对应关系。
* `errors.jsonl`：输入或处理错误记录。

## 参数与运行

局部氢转移和正离子 McLafferty 重排默认都启用。两个开关相互独立，也可以分别关闭。下面第一条仅查看配置；其余选项应添加到正式运行命令中：

```powershell
# 查看默认配置，不开始处理数据
conda run -n pytorch python data_processing/annotate_icicle_msms.py `
  --describe

# 关闭局部氢转移，保留 McLafferty 重排
--no-hydrogen-transfer-hypotheses

# 关闭 McLafferty 重排，保留局部氢转移
--no-mclafferty-rearrangement
```

如果要关闭两者，同时传入 `--no-hydrogen-transfer-hypotheses --no-mclafferty-rearrangement`。也可以显式写正向开关 `--hydrogen-transfer-hypotheses --mclafferty-rearrangement`。

常规运行参数、数据 split、输出目录和限量调试选项见脚本 `--help`。运行前应确认输入谱图为 MS/MS，母体结构与前体离子信息相符，并为 train、validation、test 使用按母体或骨架隔离的 split。

每个输出目录会绑定输入、运行参数和注释器版本签名。若目录中留有旧版 checkpoint 且签名不一致，脚本会拒绝混写；升级注释算法后应指定新的 `--output` 目录。

运行脚本内置的无文件自检：

```powershell
conda run -n pytorch python data_processing/annotate_icicle_msms.py --self-test
```

## 当前范围与后续扩展

这版实现没有把任意 ±H 质量偏移当成化学事件，也没有实现完整的 MS-FINDER 氢重排规则集、全部环开裂模式、同位素峰扩展或基于谱峰集合的学习式候选评分。规则候选限定在单边界局部转移和一类明确羰基/γ-H 重排；其它真实碎裂可暂时作为直接拓扑候选或公式/质量层面的未解释候选，不能据此断言其不存在。MS3/MS4 因当前输入没有可用于重建前级产物离子的路径结构，仍会标记为 `unsupported_spectrum_type`，不会误当作 MS2 注释。

后续可逐条加入带适用条件和原子映射的氢重排规则，并以人工确认或参考谱构建验证集，报告候选召回率、Top-k 精确率、公式准确率和校准情况。规则依据可参考 [MS-FINDER 的氢重排规则研究](https://doi.org/10.1021/acs.analchem.6b00770)；更广的 ESI-MS/MS 氢变化候选表示也见 [FIORA](https://www.nature.com/articles/s41467-025-57422-4)。这些文献提供的是规则和建模思路，不意味着当前注释候选都已被实验验证。
