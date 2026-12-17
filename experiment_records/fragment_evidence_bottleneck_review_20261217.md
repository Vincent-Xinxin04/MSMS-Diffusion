# 碎片证据瓶颈复核与下一轮训练决定

日期：2026-12-17

## 结论摘要

当前证据不支持直接跳到新的推理搜索、重新掩码或整套 Stage E 联合训练。碎片链条仍有前置模块质量门槛未过。最明显的问题集中在②局部图的完整结构学习和③母体映射的整组可靠性，之后④修正器又几乎没有把现有证据变成离散纠错。①关系模块只通过了训练 smoke，尚无关系质量配对验证。另一方面，最近 B treatment 每臂只做了一个 epoch、8,192条谱图呈现，约占训练注释集28,842条的28.4%；128到512批指标有改善。因此，当前还不能把失败定性为结构性不可行，训练量不足仍是未排除因素。

决定是继续四模块分阶段路线，但在正式推进 C/D/E 前插入一次有明确停止条件的 B 阶段收敛配对。以当前最强 control 监督配置和候选—槽 treatment 做同初始化、同随机流的三 epoch 配对，每 epoch最多601个batch、batch16，相当于每 epoch呈现约9,616条训练记录，约占train annotation的三分之一；三 epoch总计约28,848条样本呈现，约等于一次训练注释集总量的呈现预算。每 epoch在固定128条 validation上看分项损失，结束后用固定512谱图局部图审计和固定128谱图完整映射审计。此实验回答“目前的差距是否主要因为B只训练了一轮”，不代表完整 Stage E 或最终分子生成提升。

## 指标锚点：项目内 FRIGID 与本项目基线

| 项目内运行 | 数据/评价 | Top-1/5/10 | 与 Base36 的差值 |
|---|---|---:|---:|
| FRIGID 项目微调 | NIST20 third-subset，885条，common full-InChIKey scorer；官方初始化后微调10 epochs，seed42，未用 validation 选 checkpoint；最多100候选 | 85/107/119 | +68/+58/+53 |
| Base36 当前锁定权重 | 同885条测试与 common scorer | 17/49/66 | 基准 |
| 历史最好级联 | 同一历史 NIST20 test 记录，100候选/最多32次末步尝试 | 25/52/67 | +8/+3/+1 |
| 旧碎片 peak-time router | NIST20 third-subset test，100候选 | 14/45/59 | -3/-4/-7 |

FRIGID 在项目中的 Top-1/5/10 rate 分别为9.60%、12.09%、13.45%。其 MCES@1/5/10 为28.179/27.588/27.421，Tanimoto@10 为0.3063，Morgan Tanimoto@10 为0.2730；支持386/885，另499条为 unsupported adduct。FRIGID 指标来自 `checkpoints/baselines/FRIGID/NIST20-third/metrics/mces/metrics.json`，统一对照说明见 `unified_baseline_status_20261212.md` 和 `unified_main_comparison_mces_20261125.json`。

这些 NIST20 项目内结果使用统一分母和 scorer，但不同方法的训练语料、候选支持率和生成方式不同。FRIGID 项目微调没有 validation checkpoint selection，且 NIST20 test 已被项目多次用于内部迭代。这些数据适合作为实际项目差距和历史回顾，不能作为干净的受控算法因果比较，也不等同官方 FRIGID 论文在 MassSpecGym 上的结果。

## 按阶段复核

### A：生成基线与可归因性

当前 Base36 与旧 Stage-3 在固定64条 validation、每谱100链、同 seed/顺序下均为 pool exact 8/64；Top-1为0/64，Top-5为3/64，Top-10为5/64，命中谱集合相同。说明该旧碎片分支没有创造新的 exact 候选覆盖，Top-k也没有净变化。样本只有64条，能支持“没有明显信号”和“不扩大到876”，不能精确估计小幅变化。它与885条测试的 Top-k 结果不可直接横比。

### B：四槽局部碎片图

旧 Stage-3 checkpoint 的随机 train/validation各512谱中，注释有候选的峰分别4,163/4,083个；槽内预测图对6,437/5,696种注释canonical graph type均为0命中。活性集合完整命中约1.04%/1.36%，槽图重复率42.8%/45.0%。oracle活性F1约0.66，元素准确率约0.78，键存在F1约0.23，条件键型准确率约0.20。严格 graph exact=0很重要，但因 exact 同时要求原子、元素和所有键都正确，必须结合分项指标解释。

候选—槽开关的512-batch配对中，control/treatment活性F1为0.6975/0.6927，键存在F1为0.2362/0.2325，canonical图命中均0/1,097；treatment没有胜过control。membership权重1.0/0.5配对中，活性原子数量命中率从3.82%增至5.89%，但活性F1从0.69316降至0.69197，键存在F1从0.23168降至0.22855，映射F1从0.73379降至0.72648，完整图命中仍为0。4批梯度审计得到active与membership平均cosine -0.607，但这只是探索线索，降权配对没有证明冲突假说。

**尺度解释**：训练注释集有28,842条记录；512个batch×16为8,192条呈现，即28.4%，不是只看了极少数数据。但这两个配对都从 Stage-3 checkpoint warm-start到 epoch15，分别只更新一个 epoch。因而“单 epoch收敛不足”仍未排除，单纯把一 epoch从512批扩大到601批只增加17.4%，信息量不够。三 epoch配对提供约3.5倍于原512-batch arm的更新数，并在每个epoch使用约三分之一训练记录，是比直接开大分子生成更有判别力的下一步。

### C：峰间关系

候选条件化关系损失完成了前向/反向和单次 optimizer update smoke。峰对上限16相对64的单 batch时间8.02秒对19.32秒，显存约6.18GiB，但这只证明运行成本受峰对采样量影响。没有验证集关系校准、候选间冲突或训练配对收益。C现在属于“实现可运行、效果未验证”，不能当作主瓶颈已解决，也不应为追求吞吐直接把16设为正式默认。

### D：整组映射与三态support

旧 Stage-3 checkpoint上，native/global assignment的atom-set F1约0.734/0.757，但完整atom-set exact仅train 0.145%、validation 0.030%；多个独立候选/映射变体也只取得2/3,334 validation exact。映射bond projection precision/recall约14%–15%/47%–53%，当前 support 不能当作可靠概率。一个独立验证来源组合的边 precision约22%–24%，覆盖全部预测正边仅1.17%，仍有约四分之三为假边。unmatched CE和matched-only assignment CE配对没有改善F1，键相容beam同beam内也未提高 exact。

这些 D 审计主要使用旧 Stage-3 权重；它们定位了风险，不证明新 B 模型一定同样差。D阶段没有通过完整映射质量门槛，所以现阶段把这些不成熟support直接交给E强力修正风险较高。

### E：修正器

旧修正器在validation[512:876] teacher-forced audit中，25,801条投影正边里Base错408条，guided只纠正3条、误改1条；独立来源高分组301条边里Base错10条，旧修正器没有argmax变化。该结果显示“有少量边级排序信号”并没有变成足够的结构改写。该审计不是完整分子生成实验，但足以说明现有E不能被视为已充分利用上游信息。

当前实现也给出一个清楚的路线约束：`edge_negative_support`在投影输出和审计中已存在，但配置 `signed_fragment_evidence_enabled=false` 时，修正器主要按正支持量门控，明确无键支持没有进入signed evidence概率。此处是可编码的模块④改进候选，但应等B规模配对和D映射诊断完成后，再与正/无键/未知三态、来源可靠性和no-harm目标一起训练验证；不能仅开启 signed 开关便宣称效果。

## 目前能确定与不能确定的事

能确定的是：旧碎片分支在64谱生成筛查中没有pool或Top-k净增；局部整图与整组映射很弱；新增候选匹配、membership降权和映射监督实验没有显示收益；旧修正器很少改变正确区域。不能确定的是：更新后的B损失多训数个epoch能否明显改善；候选条件关系是否提高跨峰解释；D弱是局部图错误传播所致还是映射目标本身也不足；signed/no-bond correction在新checkpoint上是否有收益。当前不能把问题归结为注释器错标。

## 下一步实验和决策门

继续原四模块结构，执行 `run_stageB_one_third_convergence_pair_20261217.sh`。两臂使用相同 Stage-3初始化 SHA、seed42、batch16、每epoch最多601 batches、共3 epochs、固定validation前128谱每epoch评估；唯一差异是候选—槽matching false/true。两臂均使用 active loss weight0.5、membership weight1.0，候选关系loss和新增mapping CE关闭。以最后epoch为预登记比较点，不从多个validation epoch挑最佳模型。结束后对相同随机512 validation谱做局部图审计，对相同validation前128谱做整组映射审计，并报告每个epoch训练/验证分项损失、样本呈现量、峰值显存和耗时。

如果两臂相对512-batch checkpoint的局部构件和映射都持续改善，且matching treatment在最终validation上胜过control，则采纳该B设置并进入C的正式关系配对，然后D/E。若两臂同幅改善而matching仍不胜，拒绝matching，采用control进一步定位局部键头。若分项指标仍停滞或映射恶化，停止扩大训练量，先修改局部图目标与assignment不确定性边缘化，再复测。此阶段不启动876谱或885 test生成，不对test调参。

GPU在启动前检查显存与活动进程；runner要求至少30GiB空闲，训练batch16，并在每臂开始前再次检查。任一臂显存不足或OOM即保留已有checkpoint/log，不自动降低batch或覆写目录。
