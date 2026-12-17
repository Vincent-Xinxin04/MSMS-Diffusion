# Stage D 投影来源 trace 一致性修复

日期：2026-12-17  
代码提交：`415b02a`

## 发现与修复

`joint_fragment_mapping_enabled=true` 时，`map_to_parent` 的边投影用每个局部原子的 argmax parent assignment，并用 joint confidence 缩放整槽证据；模型输出和 `trace_fragment_evidence._edge_source_map` 原先仍只读取常规 top-k soft `mapping_indices/mapping_weights`，并按 `choice × confidence` 重建 slot 权重。因此 joint arm 的 trace 可能报告了实际未用于投影的 atom-pair 来源，且无法从 trace 精确复算边 support。

现在 `map_to_parent` 显式返回 `edge_mapping_indices`、`edge_mapping_weights` 和最终的 `edge_projection_slot_weight`。trace 优先读取这三项来还原来源，并额外报告实际投影 mapping 的 argmax collision 数；原有 soft mapping 字段保留，继续用于 entropy 和 uncertainty 诊断。无 joint mapping 时，这些字段等于常规投影映射，不改变输出分布或 checkpoint 参数。

## 验证

- 服务器 `PYTHONPATH=. python test/test_structured_diffusion.py StructuredDiffusionTests.test_joint_fragment_mapping_trace_uses_actual_projection_assignment`：通过。合成单峰/单边检查投影映射为单值，且按 trace 汇总的来源 support 与映射投影的 parent-edge support 相等。
- 服务器 `PYTHONPATH=. python test/test_structured_diffusion.py StructuredDiffusionTests.test_joint_fragment_mapping_guidance_is_finite`：通过。
- Python compile 检查通过。该改动无新增模型参数，无训练或生成任务。

## 范围限制

这只是让诊断正确对应当前实际使用的投影 mapping，不验证该 mapping 的化学正确性。`joint_fragment_mapping` 仍是逐原子 argmax 加冲突时整槽降权的 greedy diagnostic 路径，不能当作计划要求的完整 assignment，也不作为默认或推荐推理方案。下一步仍需按 Stage D 设计实现/核验同一局部图的一对一完整映射、unmatched 质量与多来源分歧，并保留峰/槽/映射来源 trace。没有改变 Base diffusion、谱图编码器、碎片修正器、训练 checkpoint 或采样器。
