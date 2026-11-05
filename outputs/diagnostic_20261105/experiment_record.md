# FEG-Diff annotated NIST20 pilot

## Registration
- Experiment ID: FEG-NIST20-ANN-PILOT-20261105-S42
- Status: RUNNING; currently in pre-training empirical edge prior scan. No optimizer step or validation metric confirmed yet.
- Host/session: HKUST-GZ, project /hpc2hdd/home/qxiao183/LDX/MSMS-Diffusion
- Branch/commit at launch: main / 699bc7a9e2d838bb30f9ce587744f469e9652
- Environment: conda LDX_MSMS_Diffusion; Python 3.10.22; PyTorch 2.3.1+cu118; CUDA 11.8
- Hardware observed: 8 x NVIDIA A800-SXM4-80GB; 64 CPU cores; about 2.0 TiB RAM. GPU 4 was selected when idle; recheck before any new launch.
- Data: train_annotation.json.gz and validation_annotation.json.gz under data/Processed data/NIST20_json_split_seed42_annotation_chem/. Approximate sizes observed earlier: 51 GB train, 6 GB validation. No manifest.json found in this directory.
- Protocol: 1 epoch, batch size 1, seed 42, model.timesteps=20. This is a pipeline pilot, not a final benchmark.
- Launch command:
  python -u -m src.train --train-annotations 'data/Processed data/NIST20_json_split_seed42_annotation_chem/train_annotation.json.gz' --val-annotations 'data/Processed data/NIST20_json_split_seed42_annotation_chem/validation_annotation.json.gz' --epochs 1 --batch-size 1 --seed 42 --outdir checkpoints/experiments --set model.timesteps=20
- CUDA_VISIBLE_DEVICES=4; PID 4118891.
- Main log: outputs/diagnostic_20261105/train_real_labeled.log
- PID file: outputs/diagnostic_20261105/train_real_labeled.pid
- Checkpoints/results: checkpoints/experiments/ (the trainer creates a timestamped run directory)

## Event log
- 2026-11-05: Initial direct-file launch failed before training with ModuleNotFoundError for src.datasets.fegdif_dataset. Failure retained in outputs/diagnostic_20261105/train.log.
- 2026-11-05: Restarted with module entry python -m src.train; imports succeeded and the process entered Computing bond prior.
- Last observed: about 2,195 spectra scanned at 12:05 elapsed; process used about 100% of one CPU core and about 705 MiB RSS; GPU 4 had not entered training. This progress is a data preprocessing status only, not model performance.
- Smoke data contains one unannotated ethanol sample; its zero relation loss is not evidence about fragment supervision. It is excluded from this pilot.
- Next checkpoints: (1) prior scan completes; (2) first train step logs finite total and component losses, with nonzero fragment supervision on annotated examples; (3) validation runs; (4) checkpoint and exact metrics are recorded. On failure, preserve traceback/config and stop before interpreting results.

## Reproducibility and restart
- The script launch_pilot.sh in this folder repeats this configuration, activates the named conda environment, and refuses to launch while the recorded PID is alive.
- A rerun is a new run with the same fixed configuration and a separate timestamped stdout log. It does not overwrite the current log.
- Before a formal result, record current commit/status, data file hashes or immutable source IDs, annotation coverage, resolved config, CUDA/GPU allocation, and all seed values. This pilot currently lacks a dataset manifest/hash and must not be presented as a final benchmark.

## Parser diagnosis and recovery
- The original full-set run was terminated with SIGTERM after its progress remained at 2,195 spectra for about 9 minutes while RSS grew from about 705 MiB to about 1.23 GiB and one CPU core stayed saturated. No GPU training step or checkpoint had started.
- Rollback point: original parser copied to outputs/diagnostic_20261105/fegdif_dataset.pre_parser_fix.py; working branch: codex/exp-streaming-json-parser.
- Root cause hypothesis confirmed by code inspection: the stdlib raw_decode retry path re-parsed the entire growing buffer whenever a large top-level molecule group was incomplete. This caused repeated work on large groups.
- Fix: switched grouped JSON reading to ijson.kvitems (single-pass incremental parsing), added ijson>=3.2.3 to requirements.txt and environment.yml, installed ijson 3.6.0 in the remote conda environment.
- Validation: py_compile passed; smoke train and validation JSON each yielded one valid group with one spectrum; real annotated train JSON yielded 72 groups and 2,532 spectra in 87.7 seconds, passing the point where the prior parser had stalled. The largest encountered group caused a visible pause, so full-split throughput and peak memory still need monitoring.
- The initial run remains an interrupted preprocessing attempt and has no model metrics. The restarted run will have a new timestamped log from launch_pilot.sh.

### Real labeled pilot retry: charged formula normalization

- Run launched at 2026-11-05 01:59:45 from the parser-fixed working tree (parser commit 70b30bb4ca13035b732287beb3e0ba1f82636553; launcher metadata captured the preceding HEAD because the parser commit happened immediately after process start).
- The run passed the prior large-JSON parsing stall and stopped at graph construction on a charged record: annotation formula C21H21O10, while RDKit rendered the SMILES formula as C21H21O10+. No optimizer step or model metric was produced.
- Diagnosis: parse_formula_counts compared elemental formula text literally and did not strip RDKit terminal net-charge suffix. Charge does not change the element counts used for formula consistency.
- Change: strip only a trailing +, -, +N, or -N before tokenizing the elemental formula. Graph/model/guidance behavior is unchanged.
- Verification: python -m py_compile src/analysis/rdkit_functions.py passed; direct assertions passed for neutral, positive, negative, and +2 forms, including C21H21O10+ equals C21H21O10.
- Next: commit this narrow fix and rerun the one-epoch full labeled pilot. Treat the prior attempt as a data-validation failure, not a model result.

### Pilot runtime observation (2026-11-05 02:11)

- Charged-formula fix is committed as 2cfc05d063a2b55a721a8779ed6d0645aacc9a9; parser fix remains independently recoverable at 70b30bb4ca13035b732287beb3e0ba1f82636553.
- Current full labeled pilot PID 21970 has passed the previous formula failure. Latest observed bond-prior scan: 12,655 spectra at 03:14 elapsed, about 116.6 spectra/s reported by tqdm; process remained alive at about 1.3 GB RSS and ~1 CPU core.
- Source inspection: the prepass iterates spectra, deduplicates by (SMILES, formula), builds each parent RDKit graph, and stores bond-type counts in an in-memory dict. This is CPU-bound startup work; it is not a stalled GPU training step.
- Do not change/kill this run for optimization. Follow-up candidate after collecting the baseline runtime: persist a fingerprinted bond-prior cache and benchmark it in a separate run; only retain if counts are byte/equality-equivalent and cache invalidates on data/code/schema changes.

### Resumption and monitoring cadence (2026-11-05)

- User preference: keep the remote run active; do not poll the terminal continuously. Bundle each status check into one observation and use longer intervals while a known long preprocessing stage is progressing.
- Current run PID 21970 was revalidated live after the previous UI interruption. At 2026-11-05 02:32:30 server time, bond-prior prepass reached 124,501 spectra at 23:47 elapsed; process was RUNNING at ~1 CPU core and ~1.8 GB RSS. No checkpoint or optimizer step had appeared yet.
- Monitoring plan: while bond prior continues progressing, check at roughly 10-minute intervals; when it transitions to the first optimizer/checkpoint stage, check once after ~2-3 minutes to catch startup errors, then use ~10-15-minute intervals for a stable epoch. Inspect sooner only on a terminal error, stalled progress across two checks, unexpected RSS growth, or GPU OOM.
- Resume entry: connect to HKUST-GZ, cd /hpc2hdd/home/qxiao183/LDX/MSMS-Diffusion, activate LDX_MSMS_Diffusion, inspect outputs/diagnostic_20261105/train_real_labeled_20261105_020839.log and PID file before taking action. Do not relaunch while PID 21970 is alive. launch_pilot.sh is the guarded restart entry if that process has exited; capture the new log path and PID in this record.
- Do not treat an unfinished prepass as a model result. Record wall time, scanned spectrum count, optimizer steps, checkpoint, validation metrics, and exit code separately.

### Scheduled status check (2026-11-05 02:35:33 server time)

- Revalidated existing PID 21970 is alive (elapsed 26:53, ~100% one CPU core, RSS 1.8 GB). The bond-prior progress line advanced from 124,501 to 132,935 spectra (tqdm elapsed 26:49; reported 167.32 spectra/s for the latest interval).
- No checkpoint files or optimizer-step output yet; GPU 4 remains idle. Continue the same run and use the planned ~10-minute interval for the next observation.

### Scheduled status check (2026-11-05 02:48:15 server time)

- PID 21970 remains alive at elapsed 39:36, ~100% of one CPU core, RSS 2.0 GB. Bond-prior scan reached 191,476 spectra (tqdm elapsed 39:33, latest rate 77.33 spectra/s). Compared with 132,935 at 02:35:33, this is +58,541 spectra in 12m42s (~77 spectra/s).
- No checkpoint/optimizer-step output; GPU 4 remains idle. The process is advancing through CPU preprocessing. Continue without restart; next routine check in about 10 minutes.

### 2026-11-05 03:00 server progress checkpoint
- PID 21970 remained alive after 52:13 elapsed, using ~100% of one CPU core and ~2.14 GB RSS.
- Bond-prior preprocessing reached 239,727 spectra at 134.13 spectra/s. Since the 02:48 checkpoint (191,476), +48,251 spectra in ~12 minutes.
- No training/optimizer/checkpoint output yet. This phase is CPU-bound; GPU4 remains idle (4 MiB), which is expected before the preprocessing scan completes. Other GPUs are shared and busy; continue to constrain this run to GPU4.
- Operational lesson: estimate checks from the observed scan rate and use ~10-minute intervals while the counter advances steadily. Avoid frequent terminal polling; one progress check is enough to distinguish healthy streaming from a stall. Do not infer a total ETA because the annotation JSON has no trusted total-group manifest.

### 2026-11-05 03:12 server progress checkpoint
- Server check at 03:12:19: PID 21970 alive, elapsed 1:03:41, ~100% of one CPU core, RSS ~2.23 GB.
- Bond-prior reached 292,420 spectra. From 03:00:52 (239,727), +52,693 in ~11.5 minutes; tqdm displayed ~106.79 spectra/s. Counter is monotonic and progressing, despite variable throughput.
- Still no optimizer step/checkpoint; GPU4 remains at 4 MiB. Keep the run untouched and continue ~10-minute checks. Current average speed does not give a safe completion ETA without a validated total record count.

### 2026-11-05 03:23 server progress checkpoint
- Server check 03:23:31: PID 21970 alive, elapsed 1:14:52, ~100% of one CPU core, RSS ~3.01 GB.
- Bond-prior reached 338,010 spectra. From 03:12:19 (292,420), +45,590 in ~11 minutes; tqdm rate shown as 89.24 spectra/s.
- No optimizer/checkpoint output; GPU4 still 4 MiB. RSS has grown by ~0.8 GB since the prior checkpoint, so record it and watch for continued growth or scheduler/memory limits. Counter continues advancing; no restart warranted at this point.

### 2026-11-05 03:35 server progress and memory check
- PID 21970 remained alive at elapsed 1:26:26; ~100% CPU, process RSS ~7.3 GB. Bond-prior log reached 378,394 spectra; it advanced 667 between two close reads, confirming it was still moving. No optimizer/checkpoint output; GPU4 remains idle.
- Checked /proc/21970/cgroup and cgroup v2 memory limit: memory.max is max (no hard cgroup cap visible). Host reports ~2.6 TiB RAM. Thus the RSS increase warrants monitoring, but there is no evidence of an imminent enforced memory limit or a reason to kill this advancing run.
- One auxiliary file-size command used a path spelling that does not exist and returned an error; it was read-only and did not affect the run. Do not infer input-file size from that command.
- Operational lesson: use process RSS plus the actual cgroup limit, not host RAM alone or a single RSS delta, to assess OOM risk. Prefer monotonic progress over a noisy instantaneous tqdm rate when deciding whether to interrupt.

### 2026-11-05 03:54 server progress and split audit
- Server check 03:54:17: PID 21970 alive, elapsed 1:45:38, CPU ~100% on one core, RSS 3,899,304 KiB (~3.7 GiB). Bond-prior scan reached 443,000 spectra (tqdm: 1:45:33, 86.67 spectra/s). GPU4 remains idle at 4 MiB; no checkpoint or optimizer-step output. Prior matrix is not yet complete/available.
- Source audit: src/train.py constructs train_ds first (line 421), val_ds second (422), and test_ds only if a test path is supplied (423-424). This pilot command passes train and validation paths, with no test path. The bond-count loop scans self._iter_records(shard=False), tied to the dataset object's annotation_path; the currently visible first scan is therefore the train_ds initialization. Continue checking whether the subsequent val_ds object also recomputes a separate prior before training; never use a validation-derived prior for model fitting.
- GPU query confirms GPU4 stays unused while this CPU preprocessing runs. Keep run unchanged; there is no evidence of a stall or impending memory cap.
### 2026-11-05 04:03 remote pilot progress and prior-split audit

- Server check at 04:03:43 CST: PID 21970 remains live (elapsed 1:55:03, CPU about 100% on one core, RSS 3,950,880 KiB). Bond-prior progress reached 471,295 spectra at about 51.05 spectra/s; versus 443,000 at 03:54:17, this is +28,295 in 9m26s. Rate varies, so no completion ETA is extrapolated.
- GPU4 remains idle (0%, 4 MiB). No optimizer-step output or checkpoint was found. This is still CPU-side prior preprocessing, not model training or a performance result. Keep the process unchanged while the scan advances.
- Correction to the 03:54 source-audit note: src/train.py computes e_marginals only via train_ds.compute_edge_marginals() (line 466) and passes that same train-derived vector to the transition and model. Validation and optional test datasets are not used to compute this prior; the pilot supplies no test annotation path. The prior is a smoothed, normalized global bond-type marginal vector, later broadcast across graph edges, not a precomputed per-molecule NxN probability matrix.
- Remote repository was clean before this log-only update at a234ae2. No model code or active-run files were changed.
### 2026-11-05 04:15 remote pilot progress

- Server check at 04:14:59 CST: PID 21970 remains live (elapsed 2:06:20, CPU about 100% on one core, RSS 4,025,456 KiB). Bond-prior scan reached 515,130 spectra (tqdm rate 40.03 spectra/s); since 471,295 at 04:03:43, this is +43,835 in 11m16s. Throughput varies; do not extrapolate completion time.
- GPU4 remains idle at 0% / 4 MiB. No optimizer step or checkpoint was found; the run is still in CPU preprocessing. Preserve the live run because the scan counter continues to advance.
- The prior-split audit and previous progress entry were committed as 2bd3a1d. Repository was clean at the start of this check. This update changes only the experiment log; no model code, config, or running process was changed.
### 2026-11-05 04:29 remote pilot progress and monitor-command adjustment

- The combined status command completed at 04:29:35 CST. PID 21970 remains live (elapsed 2:20:55, CPU about 100% on one core, RSS 4,086,928 KiB). Bond-prior scan reached 569,453 spectra at 49.24 spectra/s; compared with 515,130 at 04:14:59, this is +54,323 in 14m36s. Progress continues; no ETA extrapolated.
- GPU4 remains idle (0%, 4 MiB). No optimizer-step output or checkpoint path was printed; the pilot remains in CPU preprocessing, not training.
- The recursive checkpoint search made the combined read-only status command take about 5 minutes (first printed timestamp 04:24:39, shell returned around 04:29:35). Avoid find across all of checkpoints/experiments in routine polling; inspect the known run directory or use a bounded shallow listing instead.
- The latest committed state before this log update was e45e6fc. No model/config/process changes were made.
### 2026-11-05 04:46 remote pilot progress

- At 04:45:20 CST, the live scan showed 636,294 spectra; PID 21970 elapsed 2:36:41, CPU about 100% on one core, RSS 5,592,872 KiB. At 04:46:35 CST, the same PID remained live (elapsed 2:37:56, CPU about 100%, RSS 4,173,036 KiB) and bond-prior progress reached 639,749 spectra (tqdm 26.09 spectra/s). The latest interval advanced 3,455 records in 75 seconds; total progress since 04:29:35 was +70,296. Rate and RSS fluctuate; do not infer ETA or a memory leak from one sample.
- GPU4 remains idle (0%, 4 MiB). No optimizer step or checkpoint was found; a bounded top-level listing of checkpoints/experiments returned total 0. The run is still CPU preprocessing and continues to advance, so keep it unchanged.
- The recursive checkpoint scan has been removed from the monitoring command. The previous commit before this update is b7b8020. This entry changes only the experiment record.

### 2026-11-05 05:03 远端 pilot 进度

- 05:03:01 CST 复核：PID `21970` 仍在运行（elapsed 2:54:21，CPU 约 100% 单核，RSS 4,063,588 KiB）；bond-prior 扫描到 703,041 条。相较 04:46:35 的 639,749 条增加 63,292 条/16 分 26 秒，吞吐在不同采样窗口波动，不外推 ETA。
- GPU4 查询显示 0% / 4 MiB；05:02 浅层检查 `checkpoints/experiments` 仍为 `total 0`。当前仍为 CPU 预处理，没有 optimizer step/checkpoint/validation 指标，也没有 test 结果；此 pilot 只用于诊断数据扫描与资源开销。保留进程，不重启。
- 远端状态核验前 HEAD 为 `0fe47c5`，工作区仅实验记录有待提交修改；本次只追加本记录，随后执行 diff whitespace 检查并单文件提交。

### 2026-11-05 05:07 远端 pilot 进度与内存波动复核

- 05:07:29 CST：同一 PID `21970` 仍运行（elapsed 2:58:50，CPU 约 100% 单核，RSS 4,253,504 KiB），bond-prior 到 713,897 条；tqdm 显示约 75.14 spectra/s（瞬时/滚动速率会变化）。GPU4 仍 0% / 4 MiB。进度继续增加，pilot 尚处于 CPU prior 扫描，没有模型训练/验证/test 指标。
- 为复核内存：短间隔观测中 `ps RSS` 先后约 11,808,052、4,240,388、8,199,596、4,253,504 KiB，显示明显波动而非本次观测内持续单调上升。`/proc/21970/status` 同时读到 VmSize 约 14,968,664 kB、VmRSS 4,253,504 kB、VmHWM 30,604,792 kB；VmHWM 大于 VmSize，字段组合不相容，暂视为环境/采样读数异常，不能用来判定峰值或泄漏。后续在正常间隔再复核；不停止或重启进程。
- 本次核验没有修改代码/配置/进程。以下只追加实验记录并提交，避免影响正在使用的数据扫描。

### 2026-11-05 05:20 远端 pilot 低频进度

- 05:20:42 CST：PID `21970` 存活，elapsed 3:12:03，CPU 约 100% 单核，RSS 4,285,860 KiB；bond-prior 为 768,709 spectra，tqdm 约 57.72 spectra/s。对比 05:07:29 的 713,897 条，13 分 13 秒增加 54,812 条，约 69.1 条/s。GPU4 仍 0% / 4 MiB。
- 扫描仍在 CPU 预处理阶段，训练/validation/test 尚无结果。短时内存回落到约 4.29 GiB；此前 VmHWM/VmSize 不相容的读数保持为未解决采样异常，不作泄漏结论。浅层 checkpoints 检查仍显示 `total 0`。保留原进程。
- 本次仅追加实验记录；提交前检查 diff whitespace，远端工作区截至上一条仅该记录为改动，HEAD 为 `9deed02`。

### 2026-11-05 05:34 bond prior 完成，pilot 进入训练

- 05:34:08 CST 观察：PID `21970` 存活，elapsed 3:25:28，CPU 约 100%，RSS 4,085,728 KiB。此前的 `Computing bond prior` 阶段已结束；远端 stdout/log 现显示 `Train 1/1`，174 batches、约 38%，1.47 batch/s，当前 diffusion loss 0.517、fragment loss 8.460、sample loss 0.173、total loss 8.977，训练进度条报告约 4,347 MiB。
- 新 run 目录 `checkpoints/experiments/20261105_053232_fegdif_full_hybrid_localgraph_formula0p25_localbond0p5_boundary0p5_relation0p2_concat0p2_seed42` 已出现；从启动时间 02:08:39 到训练开始约 3 小时 23 分 53 秒，作为该 pilot 的一次性 prior 初始化耗时估计（以 run 时间戳/训练进度为据，最终结束日志再核对）。浅层输出目录现有 1 个 run，需继续检查该 run 的 checkpoint/验证产物。
- 当前仍是单 seed、单 epoch 管线 pilot，不是可与 baseline 比较的正式结果。未提供 test annotation；测试集未参与。本次只记录观察，保持进程运行并等待 epoch 与 validation 完成。
- 本次开始前远端 HEAD `4506b8c`，工作区干净；实验记录后续单独提交。

### 2026-11-05 05:58 pilot epoch 1 中断与证据模块时间语义

- Run `20261105_053232_fegdif_full_hybrid_localgraph_formula0p25_localbond0p5_boundary0p5_relation0p2_concat0p2_seed42` 已退出。保留 `latest.pt`；只读检查其元数据为 epoch=0、batch_in_epoch=1500、global_step=1500。未生成验证指标，未输入测试标注/测试集。该 run 仍仅为 train+validation 配置的一轮 pipeline diagnostic，不能用于 baseline 比较。
- 旧日志回溯到 `fragment_relation_loss` 的调用路径，最后 Python frame 指向 `src/models/fragment_relation_encoder.py:581` 的 `map_priors` 对数归一化；CUDA 报错是异步呈现，现阶段不把此行当作已证实根因。下一步从已保存断点恢复，并启用 `CUDA_LAUNCH_BLOCKING=1` 定位首个非法 CUDA 操作；修复前保留代码/检查点快照，先单独复现再改。
- 架构记录：谱图侧峰表示、候选局部碎片图及峰间关系属于固定条件证据，应每条谱图编码一次；反向扩散每一步根据当前母体节点隐状态重新计算软局部到母体映射、证据投影与边修正。当前 `sample_molecules` / `encode_condition` + `denoise` 路径已采用“一次编码、逐步投影/引导”，强度使用时间步调度。整体论文术语建议为 Fragment Evidence Modeling Network，内部区分 Spectrum-to-Fragment Encoder / Local Graph Predictor 与 Time-conditioned Parent Projector / Edge Guidance；类名重构延后，避免无必要改变 checkpoint key。
- 后续验证比较固定证据与逐步动态投影/不同引导调度；逐步从噪声图重做整套碎片证据仅作为 validation 消融，需同时报告质量收益、推理时间和显存。核心 MS/MS+分子式条件生成及碎片证据逐步引导保持不变。

### 2026-11-05 总损失反传复现（step 1800）

- 从 `checkpoints/experiments/20261105_053232_fegdif_full_hybrid_localgraph_formula0p25_localbond0p5_boundary0p5_relation0p2_confidence0p2_correction1_valence0p1_seed42/checkpoint_step_00001800.pt` 恢复；full ablation，seed 42，batch size 1，20 个 diffusion steps，`train.amp=false`，boundary loss weight 0.005。仅传入 train/validation 标注路径，未使用 test split。
- `DIAG_AUTOGRAD_TOTAL=1` 的整合损失 backward 正常完成，输出 `DIAG_AUTOGRAD_TOTAL_NONFINITE_GRADS=[]`。随后按诊断钩子主动抛出 `RuntimeError: DIAG_AUTOGRAD_TOTAL completed; optimizer update intentionally skipped`；该运行没有 optimizer step，也没有更改 checkpoint 权重。
- 先前报告的 non-finite gradient 在这次使用明确的 `train.amp=false` 设置的 step 1801 复现中未出现。AMP/config 差异是待检验解释，不视为已证实根因。
- 下一步从同一 step-1800 checkpoint 以相同配置关闭 `DIAG_AUTOGRAD_TOTAL` 做实际续训；新建独立日志和 run directory，保留原 checkpoint。若有限性检查再次失败，停止该 run 并记录首个异常参数/阶段，不覆盖此断点。
