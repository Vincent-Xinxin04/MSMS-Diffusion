# Stage B/C 联合路由训练冒烟

日期：2026-12-17  
代码提交：`4d8bed2`  
初始化 checkpoint：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`。初始 `epoch=14, global_step=5956`。

## 有效运行

- stage：`fragment_pretrain`，ablation `cascade_supervised`。
- batch size 16，`max_train_batches=1`，只训练 1 个 batch，不运行 validation。
- overrides：`fragment_candidate_slot_matching_enabled=true`、`fragment_local_active_loss_weight=0.5`、`fragment_candidate_conditioned_relation_loss_enabled=true`、`fragment_candidate_relation_peak_pair_limit=16`。
- `signed_fragment_evidence_enabled=false`、`joint_fragment_mapping_enabled=false`、`correction_trust_gate_peak_count_feature_enabled=false`。
- 使用 15 作为总 epoch 上限，是因为 warm-start checkpoint 的 epoch 为14；循环实际执行 epoch 15 的一个 batch。global step 从5956到5957，确认发生一次 optimizer update。
- 16个样本，14个有碎片监督；候选关系观察数874，mapping loss 1.7514，fragment raw loss 8.2717，graph loss 8.1323，local-active loss 0.7350，local-bond loss 0.5879，候选关系 component loss 0.4420。
- batch耗时5.89秒，日志吞吐2.63 samples/s，峰值分配显存6.18 GiB，FP32 retry为0，没有OOM。
- checkpoint比较显示40个张量发生变化，均在 `fragment_relation_encoder`；Base backbone 和谱图编码器未变化。这个训练阶段冻结 correction head，故这次只验证 B/C loss 路由及其与当前映射路径的联合前后向，不是 B/C/D/E 最终联合训练，不是 accuracy 结果。

输出位于服务器 `checkpoints/decoders/fragments/stage2proj/03stage3/stageBCD_joint_route_smoke_e15_20261217/`。另有一个同日无有效训练的空跑目录 `stageBCD_joint_route_smoke_20261217/`。最初将 `--epochs` 设成1，小于 warm-start epoch14，训练循环为空且没有生成 checkpoint；发现后改成上述 e15 命令重跑。这个空跑目录保留用于追踪，不计作实验结果。

## 阶段结论

B/C候选槽匹配与候选条件关系损失可以在同一个16样本 batch中完成前后向和 optimizer update，显存约6.18 GiB。没有证明生成准确率、推理速度或验证收益。Base diffusion 和谱图编码器保持冻结。Stage D 的完整 assignment、明确有键/明确无键/未知来源 trace 仍未完成，不能把该 smoke 当作进入 Stage E 或启动正式联合训练的依据。下一项工作仍是按 Stage D 交付实现/核验完整映射与来源级三态 support。
