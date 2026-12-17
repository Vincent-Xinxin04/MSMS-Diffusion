# Matched-only partial-Sinkhorn assignment 配对实验

日期：2026-12-17  
代码版本：`643fa71`  
初始化：共同 Stage-3 `control/last_epoch.pt`，SHA256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`。两臂 seed=42、batch=16、epoch15、128训练批次，B/C flags完全相同。control关闭新增 assignment loss；treatment启用 `fragment_mapping_matched_assignment_supervision_enabled`。每臂处理2,048个样本，global step增加128。

## 动机与变更

此前 unmatched CE 将每个候选中未被 Hungarian 对齐的局部行都标为 dustbin。候选碎片以外的局部槽位由 `local_active` 监督是否启用，这类行并不能说明“启用的局部原子无法映射到母体”。因此新增默认关闭的 matched-only loss，只对 Hungarian 对齐的局部行以完整 parent+dustbin logits监督母体原子标签，未匹配行在 mapping loss 中忽略。定向测试检查了匹配行梯度正常、其余行对 assignment loss 梯度为0。

## 训练及审计结果

固定 train/validation 前128条谱，timestep=100、seed=42、unmatched bias=0，选中槽以 choice×confidence确定。F1、precision、recall为按候选组的 parent atom-set macro平均。

| 划分 | 方案 | P | R | F1 | Exact | 候选组 | 重复映射率 | unmatched fraction | dustbin balanced Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | control | 0.65854 | 0.79571 | 0.70634 | 3/4,149 | 4,149 | 26.09% | 3.41% | 0.48786 |
| Train | matched-only | 0.65931 | 0.79187 | 0.70567 | 3/4,149 | 4,149 | 25.52% | 3.10% | 0.48726 |
| Validation | control | 0.65848 | 0.85862 | 0.73549 | 1/3,334 | 3,334 | 26.94% | 4.94% | 0.48215 |
| Validation | matched-only | 0.65986 | 0.85147 | 0.73395 | 3/3,334 | 3,334 | 27.47% | 4.99% | 0.47891 |

control/treatment `L_mapping` 为1.82682/1.74692。训练 loss下降没有转成映射F1增益。Validation F1下降0.154个百分点、recall下降0.715个百分点；exact增加2组，但总计3,334个候选组，证据不足以证明收益。unmatched比例基本不变，说明这版没有重现旧 unmatched CE 的弃配崩塌，但也没有改善主要映射指标。

## 决策

两种新增监督均保持默认关闭。Stage D 尚未通过质量门槛，不把现有映射送入 Stage E，也不运行64/876谱生成。当前更需要检查并改善局部碎片结构和母体映射间的结构相容性及来源追踪，之后用固定同一审计协议复测。

训练峰值显存12.0937 GiB，FP32 retries=0，GPU未OOM，审计结束后空闲显存81,154 MiB。服务器原始输出已同步为 `remote_stageD_unmatched_audit_20261217/matched128_{control,treatment}_{train,validation}_128.json`。本地定向测试13项通过；服务器 importlib定向执行两项通过，py_compile与bash -n通过。Windows本机 Python 进程退出时另有不影响测试结论的 PyTorch `wcwidth.wcswidth` atexit异常。
