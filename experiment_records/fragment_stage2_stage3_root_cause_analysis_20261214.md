# 阶段二/三效果回退诊断（2026-12-14）

## 当前处置

- 按要求停止了后续可信度门控微调。停止前最近完整保存点是父阶段三之后第 1 个完整追加轮次：checkpoint 标记 `epoch=25, batch_in_epoch=0, global_step=11300`。
- 删除了 `checkpoints/decoders/fragment_pipeline_20261214_trust_gate_refinement/training/` 内所有 `.pt` 权重。保留配置、启动清单和非权重训练记录，作为失败/中止记录。
- 新阶段二权重保留，SHA-256：`bcd72e6c37ee454feac13b16a580f193ba002de6b83d8af731937bd491eee1a6`。
- 新阶段三权重保留，SHA-256：`ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`。
- Base36 权重未改，SHA-256：`25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。

## 已有证据

| 观察 | 数值/证据 | 对原因的含义 |
|---|---|---|
| Base36 主干一致性 | 阶段三与 Base36 的 backbone 共 198 个张量、198 个完全相同；谱图编码器共 83 个、83 个完全相同 | 回退不是因为阶段二/三误载或改坏了 Base36/谱图编码器。差异来自新增碎片、映射、投影与修正路径。 |
| 阶段二拟合/是否充分 | 12 轮、5,424 updates、每轮 452 batches。epoch1→12 的训练总损失 10.636→3.521，映射损失 2.974→1.831；固定诊断 train `L_total=3.463`、validation=3.474，validation `L_mapping=1.832` | 训练/验证损失接近，没有明显过拟合；损失到第12轮仍缓慢下降，因此不能说已完全收敛。但没有映射准确率、Top-k/碰撞率诊断，单纯延长轮数缺少证据。 |
| 阶段三训练目标/去噪增益 | 12 个追加轮次、5,424 updates。固定诊断 `L_total=1.292→1.078`，但其中 `L_diff=0.17654→0.17644` 几乎不变；总损失下降主要来自 `L_projection_presence=1.668→1.303`、`L_projection_type=0.563→0.501`。验证 `L_base=0.200460`，`L_diff=0.200298`，仅改善约 0.000163 | 训练确实优化了投影辅助目标，但没有相应降低扩散去噪损失；这不是“没跑完轮数”的直接证据，反而说明当前辅助目标没有转化成有效的母体键分布改进。 |
| 投影监督 | 验证投影存在 precision/recall = 0.152/0.326；annotation coverage=0.611，pair coverage=0.838，受支持键型准确率=0.799 | 投影边证据覆盖和存在判断是明显薄弱处；约 39% 的注释映射未形成被监督投影覆盖，且存在判断召回偏低。 |
| 教师强制逐边审计（876 条验证） | `t=300` 改错 32、伤害 35；`t=100` 改错 21、伤害 5；`t=20` 改错 1、伤害 2。投影 support precision 约 0.092–0.095、recall 约 0.912–0.941 | 当前证据支持很宽但精度低。修正在不同噪声阶段表现不一致：只在 `t=100` 有明确小幅收益，另外两个点净效果为零或负。它是“证据质量/校准问题”的直接信号。 |
| 测试候选与排序/碎片净影响 | 阶段三 Top1/5/10=13/36/61，候选池 oracle=90/885；Base36 历史汇总=17/49/66，已记录 oracle=85/885 | 聚合结果表现为候选池约 +5 个真值，但最终 Top-k 为 -4/-13/-5；碎片当前没有转化为最终命中增益，且 Top5 退化最大。旧 Base36 逐谱图候选不存在，因此暂不能精确给出新增/丢失样本数。正在用同一当前推理代码、同一测试集和采样协议重采 Base36，完成后做逐谱图配对。 |
| FRIGID 差距 | FRIGID-FT=85/107/119（885 全分母，499 unsupported 计失败） | 阶段三当前 oracle 90 已低于 FRIGID Top5/Top10 命中数；只加 reranker 不可能补出池外真值。首要仍是提升候选召回，同时避免错误碎片证据破坏排序。 |

## 结论与把握程度

1. **目前没有发现去噪器原子隐状态来源错误。** 新阶段三确实沿用同一 Base36 backbone 和谱图编码器张量；`parent_nodes` 是当前带噪图/时间步上的固定母体上下文。主干权重一致性已排除“预训练/加载错模型”这个原因。
2. **最有证据支持的近因是母体边证据质量不足且跨时间步不校准。** 投影 presence 召回低，support 高召回但 precision 约 9%–10%；教师强制审计显示 `t=300` 和 `t=20` 没有稳定收益。这样的边证据进入扩散修正后会同时漏掉真键、引入错误支持，并在部分时间步干扰原始 Base36 分布。
3. **阶段二目前不像主要的过拟合故障。** 训练/验证局部损失接近，但这只能说明局部监督损失能泛化到该固定诊断集，不能证明映射足够准；缺少明确的母体原子映射命中率、碰撞率分桶和投影边级 PR 诊断。
4. **Top-k 下降的精确逐谱图迁移还没被证明。** 旧 Base36 候选输出未保存，本次比较只有其聚合分数；因此“oracle +5、Top-k -4/-13/-5”是很强的方向性证据，但不是成对谱图因果统计。当前阶段三结果和历史 17/49/66 的分母、预算相同，但历史单样本候选缺失。
5. 历史普通 cascade 的 25/52/67 不能当作当前代码的严格目标控制：实验记录指出它是对 projection 端点修复前生成的候选重新评分，训练父权重与生成配置哈希不全，旧权重也不可用。它证明“碎片级联曾出现更高分数”，但不能证明当前这条两阶段训练链只差一个小超参。

## 下一步诊断（不加训）

阶段三逐候选文件已保存，但旧 Base36 单谱图输出不存在。为补齐成对比较，已启动一次**只做评测、不训练**的 Base36 当前代码对照：使用保留的 Base36 checkpoint/config、相同 885 条输入与 references、seed42、100 候选、32 次末步尝试、连通性过滤、无公式修复、键偏置 0、cached single-condition，跳过 MCES；2 张 GPU 各负责一个 shard。入口为 `python -m src.run_top10_nist20`，输出在 `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/05_base36_paired_evaluation/`，进程已脱离 SSH 会话且不写 server console log。运行完成后将按谱图 InChIKey 对比 Base36 与阶段三的 Top1/5/10 新增、丢失、共同命中和 pool oracle。拿到逐谱图迁移集合前，不继续训练门控、投影或修正器，也不启动 reranker。

## 数据位置

- 阶段二/三测试评测及逐候选输出：`checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_test_evaluation/`
- 阶段二训练/验证诊断：`checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/02_fragment_branch/`
- 阶段三训练/验证诊断：`checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector/`
- 教师强制逐边审计：`checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/04_teacher_forced_audit/full_validation_summary.json`
