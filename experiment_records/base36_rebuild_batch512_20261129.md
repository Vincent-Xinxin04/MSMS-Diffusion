# Base36 重训记录（batch512，2026-11-29）

## 当前默认配置登记（2026-12-01）

本次 `17/49/66` 重建链现作为当前 Base36 默认基线。配置默认文件中的训练参数指向 epoch36 联合阶段：seed 42、global-only、逐峰门控注意力开启、谱图编码器解冻、decoder/encoder LR `2e-5`/`2e-6`、BF16、两张 GPU 每卡 batch 16、有效 batch 32、warmup 配置1000、weight decay `1e-4`、gradient clip `1.0`。完整训练仍必须使用 `src.reproduce_base36.py`：Base24 24轮（LR `1e-3`、冻结编码器、无逐峰注意力）→ attention阶段从 epoch24 初始化并训练到保存 epoch30（LR `2e-4`，冻结）→ 冻结至 epoch32（LR `2e-4`）→ 联合微调至 epoch36（LR `2e-5`/`2e-6`）。启动器对每个阶段显式覆盖默认值，因此默认文件不会把整个分阶段方案误作单阶段训练。

当前模型默认引用共享编码器 `checkpoints/encoders/pretrained_rebuild_batch512/best.pt`，SHA-256 `26f7726c60b95bae5a81eef84e865cbcb899053225d2cdf39a99155ac7668dbc`；测试推理默认参数仍为100候选、32次末步尝试、连通性筛选开启、分子式修复关闭、成键偏置0。完整检查点、配置与评测均由 `ARCHIVE_MANIFEST.json` 校验并只读保留。新 Base36 候选使用独立目录，不覆盖当前基线。

## 结果

本次从头训练并按旧评测协议完成 885 条 test 评测，生成 88,500 个候选。正式结果为：

| 指标 | 命中数 | 比例 |
|---|---:|---:|
| Top1 | 17/885 | 1.9209% |
| Top5 | 49/885 | 5.5367% |
| Top10 | 66/885 | 7.4576% |

历史最佳是 **21/52/67 命中**（2.3729% / 5.8757% / 7.5706%），本次分别少 **4/3/1** 个命中：结果非常接近，但不能记作已恢复。旧重训权重的正式结果是 **8/32/55**；本次增加 **9/17/11**。

全量逐谱图配对比较使用同一批 885 条参考结构，参考结构不匹配数为 0：

| TopK | 旧模型命中 | 本次命中 | 两者都命中 | 本次新增命中 | 旧模型独有命中 |
|---|---:|---:|---:|---:|---:|
| Top1 | 8 | 17 | 3 | 14 | 5 |
| Top5 | 32 | 49 | 20 | 29 | 12 |
| Top10 | 55 | 66 | 39 | 27 | 16 |

这里的 17/49/66 是**命中条数**，不是百分比。最终评测文件为 `checkpoints/decoder/base36_rebuild_batch512/evaluation/test_top100.json`，SHA-256：`b1502716631271beb8641cd194e47c88f47c6da12afdab91e76751e3070fbd3c`。

## 本次实验身份与可复现性限制

- 项目提交：`70cbf44fd35c81d3ea6df83b39040f7c582f9884`（运行时服务器工作区干净）。
- 环境：`dexinliu_MSDiffusion`；Python 3.10.22、PyTorch 2.5.1+cu118、CUDA 11.8。
- GPU：2 × NVIDIA A800-SXM4-80GB，driver 570.86.10。
- 随机种子：42；decoder 有效全局 batch 32。
- 本次仍不是历史最佳的字节级复原：历史最佳 Base24 直接父模型使用的编码器 SHA-256 未被记录；历史 epoch24→36 continuation 是 8 卡 × 每卡 4，本次为 2 卡 × 每卡 16。全局 batch 相同，但 DDP rank、样本分片和 RNG 流不同。
- 本次编码器 SHA-256 是 `26f7726c60b95bae5a81eef84e865cbcb899053225d2cdf39a99155ac7668dbc`，不能证明它与历史最佳直接父编码器相同。

## 数据与权重哈希

### 谱图编码器

使用完整初始 split 的 train/validation，测试集不参与编码器训练或权重选择。

| 文件 | SHA-256 |
|---|---|
| `data/Processed data/NIST20_json_split_seed42/train.json` | `3cdc920b3a237c0a4ce8e8c5227bb685b5800f962763fb3e6799e0c194061ac2` |
| `data/Processed data/NIST20_json_split_seed42/validation.json` | `652a5f314ce25b15d95cd0606cffcf508692968e75d95031ec286568aa79c497` |
| `checkpoints/encoders/pretrained_rebuild_batch512/best.pt` | `26f7726c60b95bae5a81eef84e865cbcb899053225d2cdf39a99155ac7668dbc` |

编码器快照：`train_config.yaml` SHA-256 `eeacaa44af32039e973d4068a05f4f815e5b293a5aa840d508623cf807fcfdbc`；`manifest.json` SHA-256 `a64d9b1fc2a5521bf16be2929eb9ef313af545e6019f5a26ada5edaf970e7f86`。

编码器 checkpoint 为 best epoch 20；本次候选编码器验证集 same-formula Recall@1 为 0.95177375。此前保留的 batch128/grad-accumulation4 编码器验证集 Recall@1 为 0.96138996。检索 Recall@1 略低并未阻止本次 Base36 生成指标相对旧重训明显提高；两者衡量不同任务，不能据前者单独判断最终结构恢复率。

### Decoder 数据

decoder 训练只使用第三分之一子集 raw train/validation、母体参考表和预训练谱图编码器；不读取碎片注释文件，`global_only` 不包含碎片监督损失。

| 文件 | SHA-256 |
|---|---|
| `data/Processed data/NIST20_third_subset/raw_data/train.json` | `702b450ee66fd08bb855326401cb7a0ca0a61507266d59fc0aec6dbe96d4cbf5` |
| `data/Processed data/NIST20_third_subset/raw_data/validation.json` | `42b72933e746a99188772834c3581d0ab65f490b20a5786285a5b8d04ccbfd01` |
| `data/Processed data/NIST20_json_split_seed42/references/train_references.json.gz` | `71b0e24771d75755547abe60343fa4c705f2e32fd2ebde2d1a8064d705f4158b` |
| `data/Processed data/NIST20_json_split_seed42/references/validation_references.json.gz` | `c3d3adc90ce8935c961496566bdd35a28a5f18071b7fdb4a553edc8ced241727` |
| `data/Processed data/NIST20_third_subset/raw_data/test_inputs.jsonl.gz` | `b640ce0777d11f889d6efebb9a326f41a638349f2b17ea648de330a72f6c2fec` |
| `data/Processed data/NIST20_third_subset/annotation_data/test_references.json.gz` | `00dce09e5850770f44229a56f9c8b84e41718c0739d95d79583595a2af9fda53` |

## 训练方案和实际参数

### 1. 谱图编码器预训练

配置文件：`configs/train_global_spectrum_encoder.yaml`；实际快照：`checkpoints/encoders/pretrained_rebuild_batch512/train_config.yaml` 和 `manifest.json`。

- seed 42；最多 20 epochs；完整 train split；validation 选 best；未使用 test。
- 2 张 GPU，每卡 256 molecules/groups；全局 batch 512；gradient accumulation 1。
- 模型：hidden 256，4 层，4 heads，dropout 0.1，mass bins 2049，最多 64 peaks。
- AdamW；LR `3e-4`，最低 LR `3e-5`，weight decay `1e-4`；warmup fraction 0.05；gradient clip 1.0；AMP。
- peak dropout 0.1、intensity jitter 0.1；global/peak temperature 0.07/0.1；peak warmup fraction 0.1；loss weights：peak augmentation 0.25、peak cross 0.25、mask 0.1、metadata 0.05。
- 至少 10 epochs；early stopping patience 5、min delta 0.002；每 200 steps 保存 checkpoint。

### 2. Base24：总 epoch 1–24

- Decoder 从随机初始化开始；载入预训练谱图编码器并冻结。
- `global_only`；关闭逐峰交叉注意力；无碎片注释监督。
- 2 GPU × 每卡 batch 16，有效 batch 32；seed 42；24 epochs。
- Decoder LR `1e-3`；AdamW，weight decay `1e-4`；warmup 1000 steps；gradient clip 1.0；BF16。
- 模型：hidden 256、6 layers、8 heads、dropout 0；hybrid backbone；500 diffusion steps；cosine schedule；`lambda0=1`、`gamma=2`、3 correction iterations。
- Base valence projection 开启，weight 0.1、iterations 3；`kekulize_aromatic_bonds=false`。
- 本次验证最佳 epoch 2，loss `0.18176156`；旧重训 Base24 最佳 loss `0.18228147`。

### 3. 加入门控逐峰注意力的验证阶段

- 从 Base24 `latest.pt`（完整 epoch24）初始化；编码器继续冻结；开启零门控逐峰 cross-attention。
- 脚本将该阶段训练到总 epoch33并做 validation；LR `2e-4`，其余 batch、seed、weight decay、warmup、BF16 不变。
- 保存的 epoch30 checkpoint 是**最终分支真正使用的来源**；epoch33 `latest.pt` 不作为后续冻结分支父 checkpoint。
- 最佳验证 epoch25，loss `0.19054127`；旧重训对应值 `0.18889495`。

### 4. 冻结编码器补到总 epoch32

- 从上一步 `checkpoint_epoch30.pt` 初始化，继续冻结编码器、保持 attention 开启，训练至 epoch32；validation 跳过。
- Decoder LR `2e-4`；2 GPU × 每卡 batch16，有效 batch32；保存间隔32。

### 5. 联合微调到总 epoch36

- 从 `frozen32/latest.pt`（完整 epoch32）初始化；attention 开启，解冻谱图编码器；训练4 epochs。
- Decoder LR `2e-5`；encoder LR `2e-6`；BF16；有效 batch32；validation 跳过；保存 epoch36。
- 每次跨阶段 `initialize-from-checkpoint` 都重新创建 AdamW 优化器状态并保留 global step，符合本次脚本记录。
- 最终 `joint36/latest.pt`、`best.pt`、`checkpoint_epoch36.pt` SHA-256 均为 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。

### 阶段模型文件哈希

| 阶段文件 | SHA-256 |
|---|---|
| `base24/latest.pt` / `base24/checkpoint_epoch24.pt` | `e5696e84e31d929fe1deb727e1366d0eca1fe035482ad284f580d7801139cc1c` |
| `attention_to33/checkpoint_epoch30.pt` | `e978f803bc9cbbd3cf4f4548d6b5ce7af2c4feb493c1b91af6a305055a6f4353` |
| `attention_to33/latest.pt`（总 epoch33，非最终分支来源） | `d87e0f1ac624310a3280acf7720661f498928fa1a3b208d35ea3d1ae55d79e70` |
| `frozen32/latest.pt` | `3a6987c86a5592de200758d7f852e6b19acf41819ba07557b1f84922a3415134` |
| `joint36/latest.pt` / `best.pt` / `checkpoint_epoch36.pt` | `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9` |

decoder 训练清单 `checkpoints/decoder/base36_rebuild_batch512/base36_reproduction_manifest.json` 的 SHA-256 为 `4819f4e971c98b19a21d3e1278370bce253eb48c2c8bb75ed78d46e18c83e67f`。各阶段 `run_config.yaml` SHA-256：Base24 `91074ecf3ccc2ac92d6f0a9a051f74bb88993c7ded62b23cfbf9148c8f1b964b`；attention_to33 `a5a29a525f9f3ec773b4e483c13d5dd53b7ba291343e6350a322239bcc94e619`；frozen32 `324e663d740e6e8de57e9b34b37d52d2b628b21ae9d4409a29112c34c04b8ec7`；joint36 `55756a78eeb9a0a38ea38c2e2e9a64a142770b02b54b1eb236056cfc25b50c27`。

阶段的完整实际配置均保存在 `checkpoints/decoder/base36_rebuild_batch512/{base24,attention_to33,frozen32,joint36}/run_config.yaml`。这些配置与前一条 8/32/55 重训链的同阶段 YAML 逐项一致；主要模型侧差异是编码器 checkpoint SHA 不同。当前 commit 相对旧运行 commit `12a7d12254d3221966b0f71923690f7d63602232` 只有一个提交，调整编码器 launcher batch profile 和修正历史 encoder SHA 的登记，不改 decoder train 核心实现。

## 推理协议和其他指标

- 数据：第三分之一 test，885 spectra；seed 42。
- 每条 100 candidates；final-step attempts 32；connectivity filter 开启。
- Formula-guided edge repair 关闭；bond-presence logit bias 0；normal spectrum condition control。
- 两卡各一个 shard；跳过耗时较长的 MCES 搜索；其他指标仍由统一评测器计算。
- 官方输出：`checkpoints/decoder/base36_rebuild_batch512/evaluation/test_top100.json`。
- 其他指标：validity 0.632079、uniqueness 0.901387、formula_match 0.331898、Formula Consistency 0.925198、Tanimoto@1/5/10 = 0.3194/0.4176/0.4542、Morgan Tanimoto@1/5/10 = 0.2027/0.2861/0.3205；MCES 为 null（按命令跳过）。

## 历史链补充核查（2026-11-29）

- **编码器身份仍未完全确认。** `base24_validation_registry.json` 登记的 reusable fullencoder_v4 编码器 SHA-256 是 `f66b8a426654d66415b111b2be5e0bd1cb5b87c455220c6cc890d1b894566e3a`，并记录它与 registry 中的 *official Base24* checkpoint 编码器逐张量一致（83 tensors，L2 difference 0）。但 21/52/67 最佳链的直接 Base24 父模型是另一个 `base24_non_kekule_projection` checkpoint（SHA-256 `a08e9d9b7fd0e1b437e42fd63f1668cce5c6c018a9864103ff21e2bf3b8bde0e`）。它的训练 manifest 和配置快照没有记下实际 `--global-spectrum-encoder-checkpoint` 参数或编码器 SHA；因此 `f66b8a...` 是已知的历史候选编码器，不能据 official Base24 的记录断言它就是最佳分支父模型中的编码器。
- **历史编码器的 batch 线索。** Git 历史 `9c4f871` 的预训练启动器默认使用 GPU 4、5，每卡 batch 256、effective batch 512；对应的 YAML 曾写 64/2，但 launcher 会按 CLI 参数覆盖为 256/1。当前 batch512 重训使用 2×256、累积1，与该启动器默认的全局 batch 对齐。之前保存的 SHA `59ccc16f...` 使用 batch128/累积4，不符合这条历史启动器默认配置。fullencoder_v4 当次实际启动参数清单没有保存，所以这里确认的是历史启动器默认值，不是该次运行参数的直接日志证据。
- **Base24 中断恢复不能由 seed 完全重放。** 最佳直接父 Base24 的 manifest 记录 epoch 1、batch 398 处中断并从部分检查点继续。该提交的训练检查点保存模型、AdamW、epoch、batch cursor 和 global step，但不保存 Python/NumPy/PyTorch RNG 状态。恢复进程重新设 seed 后，后续随机原子排列等 RNG 序列无法与不中断训练或原进程连续训练相同。这是 seed 42 相同仍可能走出不同权重轨迹的具体来源。
- **训练硬件仍有确定差异。** 历史 epoch24→36 continuation 是 8×4、有效 batch32；本次为 2×16、有效 batch32。总 batch 一致，但 DDP rank 分片和每 rank 的随机流不同。Base24 历史 manifest 是 2 卡、全局 batch32；不过它有上述中断恢复差异。
- **推理代码有一项可能影响数值的实现变化。** 在历史 best commit `9669710` 到本次运行 commit `70cbf44` 之间，`src/sample.py` 将每个候选重复编码的条件计算改成每条谱图只编码一次并广播给候选；其余记录的 `ranking_score` 标准化顺序保持相同。该改动数学上等价，但不同 batch 形状可能产生微小浮点差异，是否足以改变离散采样候选尚未实测。采样代码按原始谱图索引构造每条谱图的 RNG seed，因此 shard 数量本身不会改变该谱图的 seed；历史 8 shard 与当前 2 shard 不应仅因分片数而改变随机流。
- **当前差距主要体现在候选排序。** 本次 pool 中有 85 个精确参考结构，历史最佳候选池记录也有 85 个；本次排入 Top1/5/10 为 17/49/66，历史为 21/52/67。候选池上限相同，当前比此前 8/32/55 重训的 pool 84 个精确结构多 1 个；不过本次 Top1/5/10 比历史少 4/3/1，不能写作完全恢复。
- **验证集 A/B 已完成。** current checkpoint 与之前 8/32/55 checkpoint 分别在 GPU0、GPU1 对相同的 876 条 validation 输入评测；seed42、每谱图100个候选、末步最多32次尝试、连通性筛选开启、跳过 MCES。输入及参考 InChIKey 完全对齐（876/876，无参考不匹配），每组生成87,600个候选。current 输出 `checkpoints/decoder/base36_rebuild_batch512/validation_diagnostic_new/validation_top100.json`，SHA-256 `c50f41e907c85ec69931de41893803b06949dd2923f527fddc79b692e97f719c`；旧模型输出 `checkpoints/decoder/base36_rebuild_batch512/validation_diagnostic_old/validation_top100.json`，SHA-256 `2ceee68f290ad019f80d7900ad8817c6b057895114057c50f40ce77235f19e31`。

| Validation 指标 | 新模型：本次重训 | 旧模型：此前 8/32/55 | 新−旧 |
|---|---:|---:|---:|
| Top1 命中 | 4/876（0.46%） | 8/876（0.91%） | −4 |
| Top5 命中 | 33/876（3.77%） | 39/876（4.45%） | −6 |
| Top10 命中 | 54/876（6.16%） | 53/876（6.05%） | +1 |
| Top100 候选池包含参考结构 | 74/876 | 70/876 | +4 |

逐谱图配对结果（both / new-only / old-only）：Top1 为 `2 / 2 / 6`，Top5 为 `17 / 16 / 22`，Top10 为 `33 / 21 / 20`，Top100 为 `46 / 28 / 24`。对候选池中含参考结构的谱图统计其最佳正确候选排名：新模型覆盖74条、旧模型70条；正确候选排名中位数为6.5/5.0、均值为8.96/7.89，命中子集条件 MRR@100 为0.2564/0.3003（新/旧）。在两边候选池都含参考结构的46条谱图中，新模型排名更高22条、旧模型更高20条、相同4条，配对名次差（旧名次−新名次）中位数0、均值−1.07。新模型有更多谱图生成了正确结构，但总体 Top1/Top5 与条件排名质量较低；它在 Top10/Top100 覆盖略有优势。这更像候选覆盖和靠前排序之间的权衡，而不是生成能力全面提升。

结合 test 上本次17/49/66、旧重训8/32/55，test 的提升没有在 validation 的 Top1/5 上复现。更合理的结论是本次 test 表现接近历史最佳，但目前没有证据证明它相对旧重训具有稳定的跨数据集优势；不要用这份已反复查看的 test 继续拟合参数。验证集平均推理时间为新模型24.61秒/谱图、旧模型24.52秒/谱图；validity为0.6209/0.6025、uniqueness为0.9072/0.9141、formula_match为0.3235/0.3242、Formula Consistency为0.9303/0.9361（新/旧）。
- ranker 不是当前首选的直接修复项：此前 train-only ranker 的独立 validation 由 11/41/54 提升到 19/46/60，但在 historical test 上 Top1 从21降到19、Top5/10升到57/69。见 `experiment_records/base36_candidate_ranker_plan_20261125.json`；不应重复同一 blend 并把 test 当调参集。

## 从头重跑

以下命令应在服务器项目目录运行，代码先 checkout/pull 到记录的提交，激活 `dexinliu_MSDiffusion`。为保留本次结果，完整重跑使用新的输出目录；不要覆盖本次 checkpoint。训练和评测都用 `nohup setsid` 脱离 SSH 会话，stdout/stderr 丢到 `/dev/null`，不创建 `logs/`。

```bash
cd /hpc2hdd/home/fye374/LDX/MSMS-Diffusion
conda activate dexinliu_MSDiffusion

# 1) 预训练共享 encoder。此命令使用配置文件中的完整初始 split，产出 best.pt。
nohup setsid -f env PYTHONUNBUFFERED=1 \
  /hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python -u -m src.pretrain_nist20_encoder \
  --gpus 0 1 --seed 42 --epochs 20 --batch-size 256 --effective-batch-size 512 \
  --output-dir checkpoints/encoders/pretrained_rebuild_batch512_rerun_20261129 \
  >/dev/null 2>&1 </dev/null &

# encoder 完成且 best.pt 已生成后，再启动 decoder 全阶段复现。
nohup setsid -f env PYTHONUNBUFFERED=1 \
  /hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python -u -m src.reproduce_base36 \
  --base-gpus 0 1 --continuation-gpus 0 1 --seed 42 --loader-workers 2 \
  --encoder-checkpoint checkpoints/encoders/pretrained_rebuild_batch512_rerun_20261129/best.pt \
  --train-data 'data/Processed data/NIST20_third_subset/raw_data/train.json' \
  --val-data 'data/Processed data/NIST20_third_subset/raw_data/validation.json' \
  --train-references 'data/Processed data/NIST20_json_split_seed42/references/train_references.json.gz' \
  --val-references 'data/Processed data/NIST20_json_split_seed42/references/validation_references.json.gz' \
  --output-dir checkpoints/decoder/base36_rebuild_batch512_rerun_20261129 \
  >/dev/null 2>&1 </dev/null &

# decoder 完成后执行历史评测。新实验用自己的 evaluation 子目录。
nohup setsid -f env PYTHONUNBUFFERED=1 \
  /hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python -u -m src.run_top10_nist20 \
  --stage checkpoints/decoder/base36_rebuild_batch512_rerun_20261129/joint36 \
  --checkpoint checkpoints/decoder/base36_rebuild_batch512_rerun_20261129/joint36/latest.pt \
  --data-dir 'data/Processed data/NIST20_third_subset' \
  --output-dir checkpoints/decoder/base36_rebuild_batch512_rerun_20261129/evaluation \
  --gpus 0 1 --split test --seed 42 --samples-per-input 100 \
  --final-step-attempts 32 --skip-mces \
  >/dev/null 2>&1 </dev/null &
```

`src.pretrain_nist20_encoder` 会校验已有 manifest；若是相同配置且存在 `latest.pt`，会续训，若已完成则复用 `best.pt`。`src.reproduce_base36` 会按阶段的 `latest.pt` 自动续训，并核对 manifest 和阶段 checkpoint 哈希。续跑时保持原来的参数、encoder 和 `--output-dir` 不变；不要对运行中的 shard 再启动重复评测。只有 2 张 GPU 时继续使用每卡16、全局batch32；要复现历史 continuation 的硬件轨迹，需要 8 卡 × 每卡4，不能把两者宣称为严格相同。

## 本次重跑后的诊断结论

本次 test 为17/49/66，距历史最佳21/52/67差4/3/1；相较此前8/32/55重训，test 提升9/17/11。但完整 paired validation 对照显示 Top1/5 为4/33，低于旧重训的8/39，Top10为54对53、Top100覆盖为74对70；新模型覆盖到的正确结构略多，但更难排在靠前位置。故应将这次结果描述为“test 上接近历史最佳、validation 上未显示稳定的 Top1/Top5 改善”，而不是已经恢复或整体优于旧重训。由于最佳链直接父编码器哈希缺失，且 continuation 卡数从8变为2，目前仍不能证明严格复原。后续优化应针对验证集上候选覆盖与排序之间的落差，使用独立训练/验证数据做排序诊断，固定并避免继续调 test；本次 A/B 没有改变训练权重或评测协议。

## 固定候选排序器诊断（2026-11-29）

在上述 Base36 结果及训练链记录完成后，另做一次只改变候选排序、不重新采样、不修改 decoder/encoder 权重的诊断。该排序器只在 train 子集标签上训练，五折按 reference full InChIKey 分组做 OOF 选择；validation 只评估一次。此前 876 条 validation 原始候选池和正确结构集合保持不变。

- Train subset：seed 42、1,000 条谱图/1,000 个唯一母体分子；实际产生至少一个有效候选的有 982 条。候选生成 100 条/谱图、末步最多32次尝试，使用当前重建 Base36 checkpoint 和 `joint36/run_config.yaml`，两张 GPU；跳过 MCES。候选文件为 `checkpoints/decoder/base36_rebuild_batch512/ranker_diagnostic/train_generation/train_top100.json`。
- 固定 train subset 输出 SHA-256：inputs `085cfa5d454085b4ddc0b7766f6ff19a4f9c20e5e4df6512180b08d45ee81254`，references `4df6a37594f1bc2e836d230cae4e5ccb16558f229b7c6f6a88b00ca933bb5c0e7`。源文件视图 symlink 指向 `data/Processed data/NIST20_third_subset/raw_data/train_inputs.jsonl.gz` 和 `data/Processed data/NIST20_third_subset/annotation_data/train_references.json.gz`。
- 训练特征：`ranker/train_examples.jsonl`，24,891 条有效候选、140 个正例，982 条有有效候选的谱图。Validation 特征：`ranker/validation_examples.jsonl`，20,829 条有效候选，876 条输入中有候选的为858条，另18条原候选池没有有效结构。确切输入特征为 `log_frequency, standardized_fit_score, fragment_support_mean, fragment_support_coverage, fragment_bond_type_logp, final_step_attempts_used, num_bonds, num_aromatic_bonds, num_rings, num_hetero_atoms, num_rotatable_bonds, original_rank_fraction`；InChIKey 只用于 train 标签/GroupKFold 分组及 validation 计分，没有作为输入特征。
- 拟合配置（`src/fit_candidate_ranker.py`）：HistGradientBoostingClassifier，max_iter=100、max_leaf_nodes=7、max_depth=3、min_samples_leaf=30、L2=5、learning_rate=0.05、balanced class weight、random_state=42；5-fold GroupKFold 按参考 full InChIKey。基于 train OOF Top1/5/10 选出 alpha=1.0（纯 ranker 分数）。Train OOF 从原始 23/68/93/140 改为 32/81/111/140（分母982条有候选谱图）。
- Validation 上 alpha=1.0 的模型内统计为7/35/54/74（分母858条有有效候选的谱图）。为了和所有输入的正式分母一致，对876条输入逐条重新计分，18条空候选仍计作未命中：原始排序为4/33/54/74，固定 ranker 排序为 **7/35/54/74**。差异分别为+3/+2/0/0；逐谱图 ranker-only/base-only 为 Top1 `5/2`、Top5 `9/7`、Top10 `6/6`、Top100 `0/0`。所以它改善了验证集靠前排序的小幅度，但没有增加正确候选覆盖，不能解释为生成能力提升。
- Validation 输入/reference 均逐条完全对齐（876/876），候选池相同、每谱图100个；采用 full InChIKey exact match。原始 validation output SHA-256 `c50f41e907c85ec69931de41893803b06949dd2923f527fddc79b692e97f719c`；排序后 output SHA-256 `1d2880c5b4e13a9832f8b83dd9291a673011b302cc28c1440915e2cae7dcc0aa`；排序器 SHA-256 `bebc3144b0391802c05529e883ab8df79dd08bfa780cbeadb191ea49debc946f`。审计 JSON：`checkpoints/decoder/base36_rebuild_batch512/ranker_diagnostic/validation_ranker_audit.json`；模型汇总：`ranker/model/summary.json`。
- 运行排序器时发现 `dexinliu_MSDiffusion` 缺 `scikit-learn` 和 `joblib`，导致最初自动后处理在两份特征导出后退出。仓库 `requirements.txt` 已声明 `scikit-learn>=1.0.0`。在该 Conda 环境安装 `scikit-learn==1.5.2`（连同 joblib 1.6.0）后完成拟合/验证；未改仓库源代码或模型权重。复跑排序诊断前需在同一环境满足 `requirements.txt`，或安装 `scikit-learn==1.5.2`。
- 该排序器选择完全来自 train OOF，validation 结果支持把它作为固定排序诊断。test 已被多次查看；任何后续单次 test 对照只能算内部诊断，不得再按 test 结果调 alpha/特征或宣称独立泛化。此次 validation 结果不足以证明整体恢复到历史 21/52/67。

### 排序器诊断重跑命令

在代码提交 `296b62c00e98c512aa3e686cf3e4450e36291b76`、Conda 环境有 `scikit-learn`/`joblib`、原始数据和 Base36 checkpoint 可用时执行。输出目录需要为空/新建；所有长任务脱离 SSH 且不生成 logs：

```bash
cd /hpc2hdd/home/fye374/LDX/MSMS-Diffusion
conda activate dexinliu_MSDiffusion

R=checkpoints/decoder/base36_rebuild_batch512/ranker_diagnostic_rerun
mkdir -p "$R/source_view"
ln -s 'data/Processed data/NIST20_third_subset/raw_data/train_inputs.jsonl.gz' "$R/source_view/train_inputs.jsonl.gz"
ln -s 'data/Processed data/NIST20_third_subset/annotation_data/train_references.json.gz' "$R/source_view/train_references.json.gz"
nohup setsid -f env PYTHONUNBUFFERED=1 python -u -m src.prepare_ranker_train_subset \
  --source-dir "$R/source_view" --output-dir "$R/train_subset" --molecules 1000 --seed 42 \
  >/dev/null 2>&1 </dev/null &

# 生成 train 候选；GPU0、GPU1 各一个 shard。
nohup setsid -f env PYTHONUNBUFFERED=1 python -u -m src.run_top10_nist20 \
  --stage checkpoints/decoder/base36_rebuild_batch512/joint36 \
  --checkpoint checkpoints/decoder/base36_rebuild_batch512/joint36/latest.pt \
  --data-dir "$R/train_subset" --output-dir "$R/train_generation" \
  --gpus 0 1 --split train --seed 42 --samples-per-input 100 \
  --final-step-attempts 32 --max-samples 1000 --skip-mces \
  >/dev/null 2>&1 </dev/null &

# train_top100.json 完成后，分别导出 train 与固定 validation 的特征；确认两份 summary.json 已写出后再拟合。
nohup setsid -f env PYTHONUNBUFFERED=1 python -u -m src.export_candidate_rank_features \
  --progress "$R/train_generation/train_top100.json.progress.jsonl" \
  --output "$R/train_examples.jsonl" --expected-spectra 1000 --candidate-budget 100 --portable \
  >/dev/null 2>&1 </dev/null &
nohup setsid -f env PYTHONUNBUFFERED=1 python -u -m src.export_candidate_rank_features \
  --progress checkpoints/decoder/base36_rebuild_batch512/validation_diagnostic_new/validation_top100.json.progress.jsonl \
  --output "$R/validation_examples.jsonl" --expected-spectra 876 --candidate-budget 100 --portable \
  >/dev/null 2>&1 </dev/null &
# 两个特征导出完成后再启动 fit。
nohup setsid -f env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -u -m src.fit_candidate_ranker --train "$R/train_examples.jsonl" \
  --validation "$R/validation_examples.jsonl" --output-dir "$R/model" \
  >/dev/null 2>&1 </dev/null &
```

上面 fit 完后可用 `src.apply_candidate_ranker` 对固定 validation 候选做排序，并用 `src.paired_candidate_audit` 的等价 full-InChIKey 计分逻辑核查命中数。不要据 validation 曲线或已反复查看的 test 再调参；正式模型的 21/52/67 评测依然应报告原始 Base36 sampler，不把候选后排序结果混称为模型 checkpoint 指标。

### 固定排序器在测试候选上的一次性内部对照

验证集评估完成后，将固定的 train-OOF ranker（alpha=1.0）应用到已保存的 885 条 test 候选；候选特征导出使用 `--no-labels`，不读取参考结构，未重新采样、未调 alpha/特征。之后仅用于最终 exact-match 计分。相同候选池和完整 InChIKey 配对得分如下：

| Test 命中数（分母885） | 原始排序 | 固定 ranker | 变化 |
|---|---:|---:|---:|
| Top1 | 17 | 19 | +2 |
| Top5 | 49 | 54 | +5 |
| Top10 | 66 | 62 | −4 |
| Top100 pool | 85 | 85 | 0 |

逐谱图配对 ranker-only/base-only：Top1 `8/6`、Top5 `12/7`、Top10 `5/9`、Top100 `0/0`。对历史最佳 `21/52/67`，排序后结果仍是 Top1 少2、Top5 多2、Top10 少5；候选池仍有85个精确结构。因此这改善了前5名命中，但牺牲了一部分 Top10，不能算恢复历史指标，也没有提升生成覆盖。此 test 已被反复用于内部比较，以上只作为固定方案的一次性诊断；不要继续在 test 上选参数。

- 原始 test output SHA-256 `b1502716631271beb8641cd194e47c88f47c6da12afdab91e76751e3070fbd3c`；ranker 输出 SHA-256 `918fd6aa14482bc56908dc4da8e75a4cbf2727c1f52c1d9331cfb128ebe0d080`；排序器模型 SHA-256 `bebc3144b0391802c05529e883ab8df79dd08bfa780cbeadb191ea49debc946f`。审计文件：`checkpoints/decoder/base36_rebuild_batch512/ranker_diagnostic/test_ranker_audit.json`。该对照只重排候选，不改动 Base36 checkpoint。

## 历史 checkpoint 可恢复性核查（2026-11-29）

- 本地 Git/LFS 没有跟踪模型权重。服务器项目当前只有 `checkpoints/decoder/base36/`、`checkpoints/decoder/base36_rebuild_batch512/` 两条 decoder 重训树，以及 `checkpoints/encoders/pretrained/`、`checkpoints/encoders/pretrained_rebuild_batch512/` 两条编码器树；仓库其他（非 data/checkpoints）路径没有模型权重文件。
- 对服务器 `checkpoints/` 下全部 `.pt` 文件逐一计算 SHA-256，未找到历史 Base24 直接父 checkpoint `a08e9d9b7fd0e1b437e42fd63f1668cce5c6c018a9864103ff21e2bf3b8bde0e`、候选历史编码器 `f66b8a426654d66415b111b2be5e0bd1cb5b87c455220c6cc890d1b894566e3a`、历史 frozen32 `5e8f91d8135426bcf23747636f3adbe6c054338eed6f467ff9b43a54f54d2e15` 或历史 joint36 `0b3cc8dfbd85a7c38bb8b3594cb85abedb64fc40ce2b6d13e0e2c0afe537d3d5`。因此这些权重无法从当前项目文件或 Git/LFS 恢复；外部备份不在此次核查范围内。
- 清理前旧重训 8/32/55 权重包括：`checkpoints/decoder/base36/joint36/best.pt` SHA-256 `df9341155b61c9669e0ff3a7d3f8bb0b7e7a504185c0d6f6252a452e29699d94`、其 Base24 epoch24 SHA-256 `d986f6697ec34fb794077dac27a3c9e2e90e892e7885f59190397de2bda927cb`，以及旧 encoder `checkpoints/encoders/pretrained/best.pt` SHA-256 `59ccc16fbaa3a11372cc6de85f26f76a5b3dc7f6b1f762bd493acc6ef2b6086d`。它们已按用户确认的清理清单删除。本轮重建 encoder SHA-256 `26f7726c60b95bae5a81eef84e865cbcb899053225d2cdf39a99155ac7668dbc`、Base24 epoch24 SHA-256 `e5696e84e31d929fe1deb727e1366d0eca1fe035482ad284f580d7801139cc1c`、joint36 SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`；这些本轮权重均保留。
- 重建 run 根 manifest 记录实际 encoder 文件路径为 `checkpoints/encoders/pretrained_rebuild_batch512/best.pt`、SHA 为 `26f772…`。四个阶段 `run_config.yaml` 的 `global_spectrum_encoder_checkpoint` 却保存为 `checkpoints/encoders/pretrained/best.pt`。核查 `src/train.py` 后确认实际加载时 CLI `--global-spectrum-encoder-checkpoint` 优先于 YAML；`src/reproduce_base36.py` 每阶段都传入了实际重建 encoder 路径，因此这是训练配置快照失真，不是本次 decoder 实际加载错 encoder。已在 `src/train.py` 修正后续运行的快照记录：把生效路径写入 cfg 后再保存 YAML；不改变模型加载逻辑，也不改变本次已训练权重。当前旧 run_config 保留原样，实际输入以 root manifest 为准。
- 额外只读检索了本人 home 下的 `.recycle_bin`、`.cache` 与本地 W&B run metadata。回收区约98GB，但只找到3个 `optimizer.pt`（文件时间为2026-03，早于本次 Base36 训练），SHA-256 分别为 `99367b77b11177cd679698e027797c468b9a5c272ba040be773f6e8f414bf07f`、`388bb29da67c6bcd5e1ad28f0781e9a3319502b069ae960449d6a38eddc24f02`、`70d1652c5ff8f2036ad1027b55c80692b1c73e64327eddce7a5e31fa1561b87b`，均不匹配历史权重哈希；没有 Base36/MSMS/encoder/checkpoint 命名的权重或相关压缩包。`.cache` 命中的是其他模型缓存，没有 Base36/MSMS/fullencoder 命名文件；`~/wandb` 没有2026-11 run 目录、Base36/encoder artifact 名称或相关配置匹配。之后核查了服务器 `~/wandb` 的97个离线 run 目录，其 config/metadata/summary 中也没有 MSMS-Diffusion、Base36、Base24 或 NIST20 标记。服务器账户存在 W&B 认证条目，但只读 GraphQL 查询返回 HTTP 403；禁用代理直连仍返回相同 HTTP 403，响应为通用 HTML Forbidden。因此远端 W&B 项目与 artifact 目前无法核实，不能据此声称远端不存在历史权重。另对账号 home 做定向文件名搜索时因目录规模较大而中止；该全 home 搜索不构成“未找到”的证据。限定复查本人回收区、output、results、W&B 离线目录及两个近期会话快照中的权重/压缩包扩展名后，只发现上述3个旧 optimizer 文件，没有新的 Base36 checkpoint 候选。外部备份仍未完成核查。
- 只读核查 GitHub 恢复渠道：经仓库认证 API 查询，release 数为0，GitHub Actions artifacts 数为0；远端10个分支的递归 Git tree 中均无 `.pt`、`.pth`、`.ckpt`、`.safetensors`、归档文件或大型 checkpoint 命名 blob。故当前 GitHub 仓库分支、release 与 Actions artifact 未提供可恢复权重；此结论不覆盖 W&B 远端、机构存储或其他外部备份。
- W&B 403 补充判别：服务器没有设置自定义 `WANDB_BASE_URL`，`~/.config/wandb/settings` 为空；带现有认证和匿名的 GraphQL 请求均返回相同 HTTP 403 HTML，禁用代理直连亦相同。因此现有证据无法区分网络出口/服务访问策略，不能断言是 API key 失效，也不能判断远端账户下是否有 artifact。本人 home 未配置 rclone、AWS 或 GCloud 备份目标，shell 历史中没有匹配到模型权重同步命令；这只说明当前本机没有发现这些备份线索。
- 用户确认后执行权重清理（2026-11-29）：删除旧 `checkpoints/decoder/base36/` 下25个 `.pt`（3,243,199,558 bytes）、旧 `checkpoints/encoders/pretrained/` 下5个 `.pt`（178,429,728 bytes），以及非目标分数的排序器 `checkpoints/decoder/base36_rebuild_batch512/ranker_diagnostic/ranker/model/ranker.joblib`（70,056 bytes），共31个文件、3,421,699,342 bytes（约3.19 GiB）。保留 17/49/66 重建链 `base36_rebuild_batch512` 下25个 decoder `.pt` 与 `pretrained_rebuild_batch512` 下5个 encoder `.pt`；删除后核实两处旧目录均无 `.pt`，目标最终 `joint36/best.pt` SHA-256 仍为 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`，测试评测 JSON 仍存在。清理仅删除上述权重文件和 ranker 模型文件，评测结果、配置与报告均保留；命令使用 `nohup setsid` 脱离 SSH 会话且未生成 logs。

## 历史/当前条件编码路径配对审计（2026-11-30）

为检验 `src/sample.py` 在 2026-11-22 从“先扩展候选 batch 再编码谱图条件”改为“单次编码后广播”的差异是否能解释当前与历史 Base36 的指标差距，固定同一 epoch36 checkpoint、同一验证输入前200条、seed42、100候选、末步最多32次尝试、连通性筛选、2卡分片，只切换 `--legacy-condition-batch-encoding`。当前采样器通过兼容开关重现旧的重复条件编码路径，与默认缓存式路径配对。两臂完整输出均生成；MCES 按筛查方案跳过，其余 sampler 指标均计算。

- 当前模型 checkpoint：`joint36/best.pt`，SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`；阶段配置 SHA-256 `55756a78eeb9a0a38ea38c2e2e9a64a142770b02b54b1eb236056cfc25b50c27`；代码提交 `35fdbeb`。
- 验证输入 `raw_data/validation_inputs.jsonl.gz` SHA-256 `f37fd8bc103e86a4240fc049cf5ba7e5daa6f01f58e5409b1a8768fd3ea01994`；验证 references SHA-256 `8523250c5257cc7b01fdbbe2043cc09d00f74d7f76e4ed952589bf0feb83fbe5`。

| 配对指标 | 当前缓存路径 | 历史重复编码路径 | 差值 |
|---|---:|---:|---:|
| Top1 命中 | 0/200 | 0/200 | 0 |
| Top5 命中 | 9/200 | 9/200 | 0 |
| Top10 命中 | 12/200 | 12/200 | 0 |
| Top100 候选池含真值 | 17/200 | 17/200 | 0 |
| 有效率 | 0.621000 | 0.621000 | 0 |
| 唯一率 | 0.917633 | 0.917633 | 0 |
| Formula Match | 0.322900 | 0.322900 | 0 |
| Formula Consistency | 0.941000 | 0.941000 | 0 |
| Tanimoto@1/5/10 | 0.296310 / 0.404202 / 0.442610 | 相同 | 0 |
| Morgan Tanimoto@1/5/10 | 0.183592 / 0.276269 / 0.310607 | 相同 | 0 |
| FGSim / MRR@10 | 0.639445 / 0.019464 | 相同 | 0 |

候选逐谱图核对：198/200 条谱图的100个候选及顺序完全一致；另2条各仅有1个候选位置不同。两种路径在 Top1、Top5、Top10、Top100 均没有命中迁移。结论：批次形状变化会造成极少数候选差异，但本配对屏查没有发现其影响准确率或其他已计算结构指标的证据；它不足以解释历史21/52/67与当前17/49/66的差距，因此不再对历史路径做重复的876谱图全量重采样。

服务器产物（均在 `checkpoints/decoder/base36_rebuild_batch512/evaluation/base36_epoch36_val200x100_a32_legacy_encoding/`）：

- 历史路径候选输出 `validation_top100.json` SHA-256：`8ccebb6542c8ea069c541dada298643c907fc529c2b06f85bf975db708ddf066`。
- 配对 InChIKey/全部已计算指标报告 `paired_cached_vs_legacy.json` SHA-256：`c7845a5a1beb68f8a80f3a60c44f9dd34588a7fa8d292e0de79633a73a97b5e3`。
- 逐谱图候选序列差异报告 `paired_candidate_identity.json` SHA-256：`a8e4796c89e0bc2ac75b4301d07cab7d88035479d4c6bbc47aefa273ec63908f`。
- 当前缓存路径200谱图控制输出 SHA-256：`6ca1fdd07f8d7a58e18f3bb6d74831ec4e28af0146f5e401e532a51d430be5c3`。
- MCES未计算，记录为 null/N/A，不表示零。该配对使用验证集，仅用于定位推理路径差异；历史 test 已被反复用于项目内比较。

另有一轮重复的876谱图缓存路径任务在生成443/876与220/876后被终止。核实它与已完成的 `validation_diagnostic_new/validation_top100.json` 使用相同checkpoint、seed、预算和模式，首谱图候选也逐项一致。部分文件保留，状态标为 `cancelled_duplicate`；既有全量验证结果未被覆盖。

## 三分之一子集编码器验证基线（2026-11-30）

为后续只用三分之一子集重训编码器建立可配对比较的 validation 基线。直接加载现有 batch512/accumulation1 编码器，只调用 `src.train_global_spectrum_encoder.evaluate`，没有反向传播或修改 checkpoint。validation 使用该子集专为编码器准备的 `raw_data/encoder_validation.json`，而非 `raw_data/validation.json`：后者每个分子组只有一张谱图，不能构造同分子谱图配对；encoder validation 有876组、1,746张谱图，其中870组可构造配对。

- checkpoint `checkpoints/encoders/pretrained_rebuild_batch512/best.pt` SHA-256：`26f7726c60b95bae5a81eef84e865cbcb899053225d2cdf39a99155ac7668dbc`（epoch20）。
- 训练划分用于排除验证检索中的训练 connectivity，7,265个分子组/28,842张谱图，SHA-256：`702b450ee66fd08bb855326401cb7a0ca0a61507266d59fc0aec6dbe96d4cbf5`。
- encoder validation：876个分子组/1,746张谱图，SHA-256：`9f5f5b699ab2847198b1fb5d5c31a82bea0cae9f95664c614a4098b90407d0db`。使用 CUDA:0，validation batch_groups=64；训练集 connectivity 与验证组无交集。
- 评估代码提交：`ca2ed48`；训练配置来源 `checkpoints/encoders/pretrained_rebuild_batch512/train_config.yaml`。validation 选组种子为42；评估过程中未写 checkpoint 或指标文件。

| 指标 | 结果 |
|---|---:|
| 实际配对组 / hard groups | 870 / 57 |
| Retrieval R@1 / R@5 | 0.942529 / 0.987356 |
| Same-formula R@1 / R@5 | 0.842105 / 1.000000 |
| Peak cross-energy R@1（4,974 peak pairs） | 0.999798 |
| Masked mass-bin accuracy | 0.078777 |

这组指标作为后续 128/4 编码器在同一 validation 文件、同一代码与同一排除规则下的对照。Same-formula R@1 仅基于57个 hard groups，方差较大；此前报告的0.95177375来自完整初始划分 validation，数据划分不同，不能直接与本数值比较。本次仅评估，没有启动训练。

## Base36 epoch36 确定性回放复核（2026-11-30）

对 `base36_rebuild_batch512` 的 epoch36 检查点做完整 885 谱图回放，确认当前 17/49/66 结果及采样候选能否重复得到。回放使用 seed 42、每张谱图 100 个候选、每候选末步最多32次尝试、连通性筛选开启、分子式引导修复关闭、成键偏置0；在 GPU 0、1 上分片运行。MCES 按本次命令显式跳过，其余 `src.sample` 指标均计算。

- 原 checkpoint：`checkpoints/decoder/base36_rebuild_batch512/joint36/checkpoint_epoch36.pt`，SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。
- 回放 checkpoint：`checkpoints/decoder/base36_rng_resume_replay_20261201/joint36/checkpoint_epoch36.pt`，SHA-256 `71f97c98595519ed860458908e191705448eeb9b9fc9167f06d7dc0f7d119724`。PyTorch 逐项比较得到相同的334个模型张量、0个不同张量；checkpoint 文件 SHA 不同是因为 `initialization_checkpoint` 来源路径元数据不同。
- 完成885/885张谱图，共88,500个候选。新旧输出的 `(input_index, candidate_index, smiles, raw_smiles, generated_formula, formula_match)` 全部88,500条相同，候选顺序也完全一致。
- 回放输出 `checkpoints/decoder/base36_rng_resume_replay_20261201/evaluation/test_top100_a32/test_top100.json`，SHA-256 `32923fc325c651894f59882b59e3d02aa92846195a9b070412dea6ca2b9bc186`。基线输出 `checkpoints/decoder/base36_rebuild_batch512/evaluation/test_top100.json`，SHA-256 `b1502716631271beb8641cd194e47c88f47c6da12afdab91e76751e3070fbd3c`。

| 指标 | 完整回放结果 |
|---|---:|
| Top1 / Top5 / Top10 命中数（885） | **17 / 49 / 66** |
| Accuracy@1 / @5 / @10 | 0.019209 / 0.055367 / 0.074576 |
| Validity / Uniqueness | 0.632079 / 0.901387 |
| Formula Match / Formula Consistency | 0.331898 / 0.925198 |
| Tanimoto@1 / @5 / @10 | 0.319436 / 0.417585 / 0.454215 |
| Morgan Tanimoto@1 / @5 / @10 | 0.202737 / 0.286110 / 0.320453 |
| FGSim / MRR@10 | 0.642572 / 0.033931 |
| MCES@1 / @5 / @10 | N/A（本次跳过） |

除推理耗时的微小波动外，新旧汇总指标相同；本次平均推理时间24.66秒/谱图。独立旧文件 `evaluation/mces_rescore_full.json` 曾尝试计算 MCES，但260次超时使 MCES@1/5/10 聚合值仍为 null，不能解释为0。结论：当前17/49/66 checkpoint与其完整回放一致；这次没有产生新模型或准确率提升。没有启动新训练。

## Base36 输入与边先验逐项一致性复核（2026-11-30）

为判断 raw split 训练入口和 Base24 的边类别先验是否可能解释当前与历史最佳的差异，读取服务器上的 `input_parity_audit.json` 和 `prior_parity_audit.json`。两项审计均为只读，不修改数据、配置或权重。

- raw `train.json` 与 `annotation_data/train_annotation.jsonl.gz` 按 InChIKey + spectrum ID 配对，双方均为 28,842/28,842 条有效谱图、无重复 ID、无无效记录；原子类别 `X`、母体边 `A`、谱图输入 `S` 与分子式的逐条差异数均为0。这说明 Base24 训练不读取碎片字段时，改用 raw split 没有改变送入 global-only 去噪器的这些输入张量。
- 边先验的 checkpoint、当前 raw split 重算值、按历史注释集与子集参考表模拟的重算值完全相同：`[0.9221065044, 0.0454594083, 0.0059679672, 0.0001193023, 0.0263467971]`。三者最大绝对差和 L1 差均为0，float32 SHA-256 均为 `648f784b781f63539ceed9f4d16bdf698c6ebeb1c65d146adde86d70d68c3af0`。因此当前 Base24 训练入口的数据张量和键先验已与可复核的历史候选做精确对齐。
- 这两项排除了“raw split 替代注释容器改变了母体/谱图训练输入”及“边先验来源造成差异”这两类原因，但不能排除编码器权重身份、分布式卡数/RNG、未保存 RNG 的历史中断恢复、或历史模型 checkpoint 本身造成的差异。
- 编码器目录中还留有已删除权重对应的配置证据：`checkpoints/encoders/pretrained/manifest.json` 记录 `molecules_per_batch=128`、`grad_accumulation=4`、2张卡、effective batch512；该目录目前只剩清单与配置，没有 `.pt`。当前 `pretrained_rebuild_batch512` 则是512/1，同为2张卡、effective batch512，且 train/validation 文件 SHA-256 完全相同。微批与累积方式不同会改变优化噪声，但无法据目录名或清单证明哪种设置生成了历史最佳 Base36 直接父模型的编码器；历史最佳父模型未记录 encoder SHA，已知的 `fullencoder_v4` SHA 也无法在服务器找到。
- 历史 Base36 decoder checkpoint 与历史 Base24 中断恢复点不含 Python/NumPy/PyTorch RNG state；Base24 在 epoch1/batch398 中断后续跑，因此 seed42 不足以重现其连续训练轨迹。2026-11-30 的代码提交 `42ac1f2` 已为后续训练加入 epoch 边界的逐 rank RNG 保存/恢复（实现与验证范围见 `accuracy_improvement_plan.md`）。该改动不能恢复历史缺失的 RNG，也不会令新训练自动成为历史权重。
- 机器清单字段名是 `code_commit`、`completed_stages`、`train_references`、`validation_references` 和 `phases`，不是 `commit`、`stages`、`references`。这些实际字段均有值；其中 `code_commit` 为 `70cbf44fd35c81d3ea6df83b39040f7c582f9884`，`phases` 记录四段的来源轮次、目标轮次、冻结状态和学习率，`completed_stages` 记录各阶段 checkpoint SHA，训练与验证 references 也含路径和哈希。因此清单对该次训练链是完整的；不要用不存在的简写字段名判定它缺失。

审计产物位于 `checkpoints/decoder/base36_rebuild_batch512/input_parity_audit.json` 与 `prior_parity_audit.json`。它们支持继续以当前 raw split 入口开展实验，不支持把数据表示或边先验视为本次17/49/66与历史21/52/67差距的解释。

## Base36 重建入口维护（2026-12-13）

- `src/reproduce_base36.py` 已由 recipe `base24_attention_frozen_to32_joint_to36_v1` 调整为 `base24_attention_to30_frozen_to32_joint_to36_v2`。注意力阶段现在以总 epoch30 为目标，并将冻结阶段来源命名为 `attention_to30/checkpoint_epoch30.pt`；冻结至32和联合微调至36的边界不变。旧实现会把注意力阶段继续训练至 epoch33，但冻结阶段仍从 epoch30 checkpoint 分支，因此 epoch31–33 不进入最终权重。此次改动只缩短未来复现流程，没有训练或改写任何权重。
- recipe v2 的阶段目录名不同，已完成或未完成的 v1 输出目录不会被自动迁移；新完整运行需指定新的 `--output-dir`。2026-11-30 保存的 17/49/66 权重仍按原 v1 清单记录，不应把旧清单改写成 v2。
- 服务器 `checkpoints/decoders/base36/run_config.yaml` 的编码器路径元数据已修正。修改前文件 SHA-256 为 `55756a78eeb9a0a38ea38c2e2e9a64a142770b02b54b1eb236056cfc25b50c27`，其中路径误写为 `checkpoints/encoders/pretrained/best.pt`；实际使用的编码器路径是 `checkpoints/encoders/pretrained_rebuild_batch512/best.pt`，SHA-256 为 `26f7726c60b95bae5a81eef84e865cbcb899053225d2cdf39a99155ac7668dbc`。路径更正后 run_config SHA-256 为 `70fa23ec1c8a89b64350bef8b140f2b1834ff5d490bb17c9fa093cca2ff6c830`。原 SHA 保留于此作为修订前证据；`checkpoints/decoders/base36/checkpoint_epoch36.pt` 未修改，SHA-256 仍为 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`。
- 代码提交 `0c2b93a` 已推送并由服务器 fast-forward 拉取。修改后通过 AST 语法解析、阶段引用搜索和 `git diff --check`；未启动训练或评测。
