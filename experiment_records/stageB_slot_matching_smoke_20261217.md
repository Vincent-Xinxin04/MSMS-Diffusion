# 阶段 B 候选—槽匹配 smoke 记录

日期：2026-12-17

## 验证目标

验证阶段 B 新损失可以加载当前 Stage-3 checkpoint、跑实际训练数据前向和反向、完成一次 optimizer 更新，并且只改变碎片编码器参数。该 smoke 不是模型效果评测，也不用于选择超参数。

## 代码和配置

- 代码提交：`28fc546e09d3f8d333a8ddacf352f462e09d6084`
- 初始化 checkpoint：`checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt`
- 初始化 checkpoint SHA256：`ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`
- 数据：train annotations，未读取 validation/test 标签
- 更新开关：`fragment_candidate_slot_matching_enabled=true`
- 活性损失系数：`fragment_local_active_loss_weight=0.5`
- training stage：`fragment_pretrain`
- Base diffusion、谱图编码器和 edge corrector 按阶段配置冻结
- GPU：NVIDIA A800 80GB；运行前 free memory 为 61,883 MiB

## 16 谱单批结果

输出目录位于服务器
`checkpoints/decoders/fragments/stage2proj/03stage3/stageB_slot_matching_smoke_b16_e15_20261217/`。

| 项目 | 结果 |
|---|---:|
| 实际 batch | 16 张谱图，1 batch |
| batch 耗时 | 约 4.90 秒 |
| 记录吞吐 | 3.14 谱/秒 |
| PyTorch 峰值分配显存 | 6.18 GiB |
| 总损失 | 8.2039 |
| 候选—槽图损失 | 8.0969 |
| 局部活性损失 | 0.7446 |
| supervised spectra / peaks / mappings | 14 / 111 / 297 |
| BF16 retry | 0 |

吞吐只对应一个训练 batch，且共享 GPU 的利用率约 95%。它不是去噪或分子生成推理速度指标，不能据此推断总体推理加速或长时间训练吞吐。

## 参数冻结检查

将 smoke 更新后的 `last_epoch.pt` 与初始化 checkpoint 逐张量比较。两者 state dict 都有 348 个键，40 个张量变化且全部属于 `fragment_relation_encoder`，其他 308 个张量保持逐位相同。这确认了本轮 optimizer 更新没有触碰 Base diffusion、谱图编码器或其他冻结模块。

- smoke checkpoint SHA256：`1259b68c6c8636ddd7d4e27bfe506753a804d0f4701d1530e0a21ead61452a87`
- run config SHA256：`f86e821e35a8a147044e233b70fff42184f7a5828c48d2d07b1624e2311af3a7`
- 逐轮指标：服务器输出目录中的 `epoch_metrics.jsonl`
- smoke 脚本：`experiment_records/run_stageB_slot_matching_smoke_20261217.sh`

## 未完成事项

该 smoke 只证明阶段 B 实现可训练，不证明局部图质量或分子 exact 指标提升。第一版新损失仍需在后续 B/C/D/E 联合 treatment 中学习和评估。阶段 C 已复用旧关系头实现候选条件损失。首轮 16 谱 C smoke 发现逐峰对调用耗时偏高，已在本地改成批量计算，优化版仍待服务器计时。生成评测仍限于最多 64 谱、每谱 100 链的配对筛查，暂不跑 876 谱。

第一次 smoke 曾将 `--epochs` 设成 1，小于初始化 checkpoint 已记录的 epoch 14，训练循环未执行。空跑产物保留在服务器目录 `stageB_slot_matching_smoke_20261217/`，不纳入上述结果。修正后运行到 epoch 15 并完成一个 optimizer step。
