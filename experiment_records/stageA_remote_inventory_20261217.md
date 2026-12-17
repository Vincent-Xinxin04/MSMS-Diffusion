# 阶段 A 远端核验记录（2026-12-17）

## SSH 与代码状态

- 已通过交互式 SSH 密码登录 `haonan_wp@10.120.18.240:6988`。服务器侧映射用户名为 `fye374`。
- 本机 `~/.ssh/config` 增加专用别名 `MSMS-GPU`，持久保存 HostName、User、Port 6988 和 password-only 认证偏好。`ssh -G MSMS-GPU` 已验证解析正确。密码未写入配置。
- 远端仓库 `/hpc2hdd/home/fye374/LDX/MSMS-Diffusion` 位于 `da6c0a3107849d4d4d6030e1afa733f86503fec0`，分支 main，工作树干净。本地 main 为 `c521447e523d57a4ab3c80c85719c6388998ef57`，包含远端提交。

## GPU 共享状态

- 只有 GPU 0 可见，是 NVIDIA A800-SXM4-80GB。
- 查询时显存使用 16155 MiB，空闲约 64999 MiB，GPU 利用率约 89%。进程 206999 属于其他用户的 `eval_scf.py`，约 40 分钟 CPU 运行。
- 本轮未启动新 GPU 进程。用户允许显存足够时共享，后续评测需采用低批次并监测空闲显存与进程状态。

## 已有阶段 A trace

- 远端已有固定 64 谱 joint-mapping screen 的 11 例成对反向链 trace，覆盖 6 个 pool exact、1 个 connectivity-only 样本和 4 个高 Morgan 相似 miss。
- 每臂 11 样本，每样本 6 个时间点。模型没有读取参考标签或注释候选来生成预测；该 trace 不计算 Top-k 或 MCES，只用于机制归因。
- 文件已拉取到 `experiment_records/remote_stageA_trace_20261217/`。`baseline.json` SHA256 为 `40D94820B41B3E3593B4D0587CA895B46733BA44C725A0D8E03C74CA301EC55D`；`joint_mapping.json` SHA256 为 `CD1A71D79B96DD2E1E62F59AF028551FA6DDCCE9F1D76FA3EE8376DABA69AA95`；manifest SHA256 为 `8221CE31EC57A32E92DB7DE5F944ECA3705934A54DE641033E506D63A2B2517D`。
- Trace checkpoint SHA256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3`。映射对照两臂使用同一 checkpoint。

## 阶段 A 尚需完成

- Base36 权重在远端 `checkpoints/decoders/base36/checkpoint_epoch36.pt`，SHA256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。其配置 SHA256 `70fa23ec1c8a89b64350bef8b140f2b1834ff5d490bb17c9fa093cca2ff6c830`。
- Stage-3 control 权重已确认，SHA256 同上 `ff58...8af3`。输入谱图和注释哈希见 trace manifest。
- 现有记录有 Base36 seed-43、876 谱、100 候选基准和一个历史碎片分支全量 validation screen；但它的 checkpoint 不是当前 Stage-3 control。当前 Stage-3 control 的严格 876 谱、100 候选对照尚未核验到可直接配对复用的完整输出。
- 所以尚不能把 64 谱结果外推为全验证集结论。需要完成当前 Stage-3 control 全量 validation 生成，并与可核验的 Base36 基准按输入及 candidate index 配对。运行前需确认随机流与配置可比，并继续采用低批次共享 GPU。
