# Stage D 显式 unmatched 映射监督 smoke

日期：2026-12-17  
代码提交：`aa0c3df`  
初始化 checkpoint：旧 Stage-3 `control/last_epoch.pt`，SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`  
服务器环境：`dexinliu_MSDiffusion`，`PYTHONNOUSERSITE=1`

## 修改内容

当前训练映射 CE 仅监督 Hungarian 对齐到注释母体原子的局部行。partial Sinkhorn 推理分配包含显式 dustbin，但原损失没有 dustbin 类或未匹配局部行监督。新增默认关闭的 `model.fragment_mapping_unmatched_supervision_enabled`：对有效候选和每个槽，将 Hungarian 匹配行作为 parent atom 类，其余局部行作为 dustbin 类；matched 与 unmatched 分别取均值后等权合并。无效或跳过的 singleton 候选不构造监督。该实现复用现有 partial-Sinkhorn logit，不增加模型参数。启用时要求输入中存在 partial-Sinkhorn assignment logits。

assignment logits 只由训练用 `project_edges=False` 路径返回，不进入常规采样投影结果。默认关闭时旧映射损失保持原样。实验签名记录该开关状态。

## 验证结果

| 检查 | 结果 |
|---|---:|
| 本地定向测试 | 9/9 通过 |
| 服务器直接执行测试函数 | 9/9 通过 |
| 服务器 Python 编译检查 | 通过 |
| batch size | 16 谱，1 个训练 batch / 1 次 optimizer update |
| 单 batch 时间 | 6.60 秒 |
| 记录吞吐 | 2.35 谱/秒 |
| 峰值分配显存 | 6.18 GiB |
| FP32 retry / OOM | 0 / 0 |
| `train/L_mapping` | 4.2766 |
| `train/L_fragment_raw` | 11.2189 |
| 训练前后变化张量 | 40/348，全部位于 `fragment_relation_encoder` |
| Base diffusion 与谱图编码器 | 未变化 |
| 训练后 GPU | 81,154 MiB 可用，1 MiB 已用，0% 利用率 |

本轮同时显式开启已有 B/C treatment 和 unmatched 监督，关系观察数为874。该 smoke 证明新的损失能进入真实训练 batch 并完成更新。没有验证生成、没有比较分子 exact/Top-k，也没有证明 unmatched 监督提升映射质量。6.60 秒是单 batch 训练时间，不是推理速度。下一步应在固定 train 子集检查 unmatched 预测校准、parent assignment 的 precision/recall/exact 和来源冲突，再用 validation 作预登记复核；未完成前 Stage D 不验收，也不进入 Stage E。

## 测试环境说明

服务器 conda 环境未安装 `pytest`，因此没有运行 pytest runner；通过 `importlib` 直接导入测试文件并执行其中全部9个测试函数。`py_compile` 成功。Windows 默认 Python 可运行该定向测试文件，但导入完整 structured-diffusion 测试时缺少 `omegaconf`，因此未把本地全套测试报告为通过。
