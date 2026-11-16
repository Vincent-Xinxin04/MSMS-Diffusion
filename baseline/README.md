# MS2Mol-baselines 复现说明

## 统一架构

所有复现顺序、方法登记、数据准备、MBGen 多 seed 训练、推理调度和评测入口统一放在 `src/reproduction/run_reproduction.py`。各 baseline 目录保留论文作者的模型实现；`src/reproduction/{方法}.py` 负责把统一 JSONL 输入接到对应原生实现。

运行命令都从仓库根目录执行。NIST20 派生数据、训练数据、权重、checkpoint 和结果都在 Git 忽略目录；服务器 `git pull` 后需重建。统一入口会自动准备 `mbgen` 环境、下载 MBGen 训练数据，并调用各方法适配器准备权重。服务器需安装 Conda、Bash、wget、tar，并能访问下载源；ZIP 文件由 Python 标准库解压，不需要系统 `unzip`。

## 当前方法状态与复现顺序

按“先用公开权重；没有端到端权重时再训练”的顺序执行：

| 顺序 | 方法 | 当前状态 | 执行方式 |
| --- | --- | --- | --- |
| 1 | NIST20 数据 | 原始 MSP/SDF 已在服务器时可重建统一输入 | `python -X utf8 src/reproduction/run_reproduction.py --prepare-data` |
| 2 | DiffMS | 有官方权重下载与推理入口 | 见下方 DiffMS 命令 |
| 3 | FRIGID | 有官方权重下载与完整推理入口 | 见下方 FRIGID 命令 |
| 4 | MADGEN | NIST20 train split 从随机初始化训练生成器和对比式 scaffold 检索器 | 默认运行 seed 42/43/44 |
| 5 | MBGen | 没有公开端到端权重；从 FP2Mol/MassSpecGym 训练 seed 42/43/44 | 先准备训练数据，再训练和推理 |
| 6 | MSAnchor | 按论文方法接入 NIST20 两阶段训练、推理和统一评测；只跑 seed 42 | 论文未公开代码；已发表的训练步数、batch size、学习率和轮数按原文，未披露的网络/扩散细节见下文 |
| 7 | MIST+Neuraldecipher | NIST20 train 训练指纹到 CDDD 回归器；使用预训练 CDDD 解码器 | 仅 seed 42；最多 500 epochs，validation patience 50；训练需 CDDD runtime |
| 8 | MIST+MolForge | NIST20 train 训练 Morgan bit 到 SMILES Transformer | 仅 seed 42；最多 100 epochs，validation patience 10；MIST 概率阈值 0.5、beam width 10 |
| 9 | MIST+MSNovelist | NIST20 train 训练分子式引导的指纹到 SMILES LSTM | 仅 seed 42；最多 300 epochs，validation patience 20；beam width 100 |

三个 decoder baseline 的统一输入、训练调度和输出仍由 `run_reproduction.py` 管理；模型结构各自位于对应的 `baselines/MIST*` 目录，统一适配代码位于 `src/reproduction/mist_decoder_adapter.py`。

## 1. 重建 NIST20 处理数据

确认服务器保留了以下原始文件：

```text
data/Raw data/NIST20 Data/hr_msms_nist.MSP
data/Raw data/NIST20 Data/hr_msms_nist.SDF
```

然后运行一次；入口会先按分子划分数据，再生成模型输入和独立真值：

```bash
python -X utf8 src/reproduction/run_reproduction.py --prepare-data
```

生成文件位于 `data/Processed data/NIST20_json_split_seed42/` 和 `data/Processed data/NIST20_reproduction/`。模型只读取 `model_input.jsonl`；评测器读取 `ground_truth.jsonl`。

## 2. 优先运行有官方权重的方法

DiffMS：

```bash
python -X utf8 src/reproduction/run_reproduction.py --model DiffMS --run-inference --evaluate
```

FRIGID 完整模式：

```bash
python -X utf8 src/reproduction/run_reproduction.py --model FRIGID --run-inference --evaluate
```

FRIGID 完整模式默认执行 5 轮 ICEBERG。推理时终端每 15 秒显示总进度、当前样本/轮次和剩余时间；已完成的谱图会立即写入可恢复的 rank JSONL。DiffMS 默认每批联合采样 16 条谱图，显存不足会自动缩小批次，并将已完成谱图逐条保存。两个适配器会生成 `.progress.json` 状态文件，中断后用同一命令可从中间结果继续。

两个适配器会自动创建各自环境并下载、校验所需权重。推理与统一输入都需要 NIST20 数据已准备好。

## 3. 训练并运行 MBGen

MBGen 没有公开可下载的端到端 checkpoint。下面一条命令会按需创建环境、下载并预处理 FP2Mol/CANOPUS/MassSpecGym 数据，然后依次训练 seed 42/43/44，在 NIST20 上推理和评测。FP2Mol 下载会校验 HMDB SDF；HMDB 官方压缩包无法访问时会回退到带 MD5 校验的 `structures.sdf` 镜像。下载脚本会复用已有原始文件，遇到缺失或损坏的数据会立即报错：

```bash
python -X utf8 src/reproduction/run_reproduction.py --model MBGen --all
```

GPU 只需在命令前用 `CUDA_VISIBLE_DEVICES` 指定一次。MBGen 会将整组卡用于单个 seed 的 DDP 训练，seed 42、43、44 依次进行。例如：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -X utf8 -u src/reproduction/run_reproduction.py --model MBGen --all
```

统一入口的 MBGen 训练默认每卡 batch size 为 8，多卡时全局 batch size 为“每卡 batch × GPU 数”。这高于作者配置中的 batch size 1，可能改变优化轨迹；要按原 batch 配置运行可传 `--mbgen-batch-size-per-gpu 1`。若从旧 checkpoint 续训，新的 batch size 会从恢复点开始生效。实际每阶段的 GPU 和 batch size 会写入 `stage_complete.json` 及训练清单。训练和推理都会使用命令前指定的整组 GPU；推理按谱图分片，每张卡处理一部分输入并自动合并结果。

checkpoint 和训练清单写入 `data/Results/NIST20_baselines/MBGen/training/`；逐 seed 预测写入 `data/Results/NIST20_baselines/predictions/mbgen/`，seed 均值/标准差写入该目录的 `seed_aggregate.json` 和 `seed_aggregate.csv`。

## 4. 一键运行当前可执行的方法

在服务器已有 NIST20 原始 MSP/SDF 的前提下，下面的命令先准备 NIST20，再运行 DiffMS、FRIGID、MADGEN、MSAnchor 和 MBGen。MADGEN/MBGen 默认运行 seed 42/43/44；MSAnchor 按本项目要求固定为 seed 42。MSAnchor 的两阶段训练、推理和评测都接入统一入口：

```bash
python -X utf8 src/reproduction/run_reproduction.py --all
```

若 0–3 号卡可用，用环境变量一次指定即可。DiffMS、FRIGID、MADGEN 和 MBGen 都会使用这组卡并行处理推理或训练；MADGEN 和 MBGen 的 seed 依次运行，每个 seed 的训练和推理会使用整组卡。不同模型阶段不会同时占卡：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -X utf8 -u src/reproduction/run_reproduction.py --all
```

如果不设置 `CUDA_VISIBLE_DEVICES`，入口会尝试使用服务器上 `nvidia-smi` 列出的全部 GPU；若服务器有其他任务，建议在命令前显式指定空闲卡。

入口会把每一步状态原子写入 `data/Results/NIST20_baselines/run_state.json`。每个方法/seed 完成的预测会单独保留；重跑时会校验并复用完整预测。统一评测将所有本次选中的模型/seed 写入根目录 `metrics.json`、`summary.csv` 和 `summary.md`；MADGEN/MBGen 的跨 seed 均值与标准差另写在各自的 `predictions/<model>/seed_aggregate.*`。MBGen 每个 epoch 的 `last.ckpt` 或 Lightning 生成的 `last-vN.ckpt` 用于中断恢复，每个训练阶段成功后会写完成标记；已经完成的 seed 推理可跳过。FP2Mol 原始 SMILES 列表会先缓存，HMDB、DSSTox、COCONUT、MOSES 的 InChI 清洗每 5,000 条保存一次进度，中断后从上次进度继续。所有派生数据与权重仍在 Git 忽略目录，服务器更新代码后这些缓存不会被 Git 覆盖。

MBGen 的 FP2Mol/Spec2Mol 训练会在 BCE 指标更新前检查每个 DDP rank 的 logits、loss 和标签；异常 batch 会记录 rank、epoch、batch 与样本 idx，并在参数正常时跳过，避免一个 rank 的 CUDA 断言让其余 rank 等待 NCCL 超时。若模型参数本身已出现 NaN/Inf，会立即报错停止。OneCycleLR 会根据当前 dataloader 和 `n_epochs` 计算完整调度步数；恢复旧 checkpoint 时会保留已走步数并修正过期的总步数。每轮 last checkpoint 写入前会原子更新 `checkpoints/previous_epoch.ckpt`，保留上一轮完整状态。普通重跑从最新完整 epoch checkpoint 继续，因此会重跑中断的 epoch；加 `--mbgen-rerun-previous-epoch` 会让中断中的训练阶段额外回退一轮再训练，已经完成的阶段仍复用完成标记。若尚无滚动备份，该选项会使用最新 checkpoint，重跑中断的 epoch。

例如使用 0–5 号 GPU 续跑 seed 42，并从上一完整 epoch 重跑：

```bash
cd ~/LDX/MS2Mol-baselines
git pull --ff-only origin main
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python -X utf8 -u src/reproduction/run_reproduction.py --model MBGen --train --seeds 42 --mbgen-rerun-previous-epoch
```

运行 `--all` 时，若需要准备 MBGen 环境，会先尝试保存 DiffMS/FRIGID 推理结果；环境依赖检查失败时会列出缺少的包、版本或 PuLP 求解器。安装和检查只使用 Conda 环境本身，不把用户目录 `~/.local` 的包误认为环境依赖。入口会优先选用支持 `conda run` 的 Conda；若同名环境 Python 版本不兼容或其 `site-packages` 不可写，会保留旧环境并创建 `*_py39`、`*_py310` 或带 `_user` 的兼容环境。

## 5. MADGEN 换用 NIST20

MADGEN 的 Markov Bridge 生成器按 seed 42/43/44 从随机初始化在 NIST20 上训练；对应的对比式 scaffold 检索器也用 NIST20 train split 训练，已有完整检索器 checkpoint 时会复用。数据沿用预先按分子划分的 train/validation/test；生成器只从 train split 学习分子结构，validation 用 train-only 检索到的 scaffold 选择 checkpoint，test 只用于最终推理与独立评测。

每个 seed 先用 NIST20 train split 训练检索器，再从随机初始化训练 NIST20 生成器。生成器沿用 MADGEN 的 100 步 cosine diffusion、5 层图 Transformer 和 VLB 损失；本仓库的 NIST20 适配固定训练 20 个 epoch，并在首个和最后一个 epoch 计算生成指标。生成器默认每卡 batch size 为 128，并在 GPU 支持时自动使用 BF16 混合精度；全局 batch 会随实际可见 GPU 数动态变化，例如八张卡时为 1024。可通过 `MADGEN_BATCH_SIZE_PER_GPU=64` 调低每卡 batch，或通过 `MADGEN_PRECISION=32-true` 关闭混合精度。检索器与生成器 seed 权重分别保存在 `data/Results/NIST20_baselines/MADGEN/retriever/` 和 `data/Results/NIST20_baselines/MADGEN/generator/`；训练数据和处理后的图缓存也按 seed 分开保存。生成器每个 epoch 保存 `last.ckpt`；普通重跑可从未完成的 `last.ckpt` 续训，完成的 seed 默认复用。追加 `--force-retrain` 会删除所选 seed 的旧 retriever/generator 权重和续训状态，并用 NIST20 train split 从头训练两者；数据缓存会按新 retriever 权重签名重建。详细训练输出保存在 `data/Results/NIST20_baselines/MADGEN/generator/logs/<run-name>/console_rank_0_<attempt>.log`，数据准备日志保存在 `data/Results/NIST20_baselines/MADGEN/logs/adapter/`。

运行三个 seed 的 MADGEN 训练；首次训练时生成器从随机初始化开始，已有完整 checkpoint 的 seed 会复用：

MADGEN 可使用所有指定 GPU，保持每卡 batch size 为 128。例如使用 8 卡训练 seed 42，并将 DataLoader worker 控制在每卡 6 个：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MADGEN_BATCH_SIZE_PER_GPU=128 MADGEN_NUM_WORKERS_PER_GPU=6 \
python -X utf8 -u src/reproduction/run_reproduction.py --model MADGEN --train --seeds 42
```

不设置 `MADGEN_NUM_WORKERS_PER_GPU` 时，入口按可见 GPU 数将 DataLoader worker 总量控制在 48 个以内，每卡最多 8 个。训练启用固定 DDP 图，以减少未使用参数检测的逐步开销。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -X utf8 -u src/reproduction/run_reproduction.py --model MADGEN --train
```

从头训练后继续对 test split 推理并评测：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -X utf8 -u src/reproduction/run_reproduction.py --model MADGEN --all
```

已有完整 checkpoint 时，入口会复用它；要明确重新训练，追加 `--force-retrain`。训练完成后可单独运行 `--model MADGEN --run-inference --evaluate`，推理会自动选择对应 seed 的 NIST20 生成器 checkpoint。

## 6. MSAnchor：NIST20 seed 42

MSAnchor 论文采用两阶段流程：Transformer 从分子式和 top-100 谱峰预测带虚拟侧链锚点的 AEMS；随后用谱图条件、AEMS 固定边、侧链组成预测、CIB 和离散图扩散补全结构。实现保留论文明确给出的设置：AEMS beam width 5；第一阶段预训练 100,000 步、微调 20,000 步；第二阶段 AdamW、全局 batch size 40、学习率 1e-4、100 epochs；扩散余弦噪声日程使用 epsilon=0.008。NIST20 训练只读 `train.json`，validation 用于选择第二阶段 checkpoint，`test.json` 和测试真值只供推理/最终统一评测。

论文来源：[MSAnchor: De Novo Molecular Generation from Mass Spectrometry Data with Anchor-Extended Molecular Scaffolds](https://ojs.aaai.org/index.php/AAAI/article/view/37064)。

论文说明第一阶段预训练混合 NIST、SDBS Web 和 Alberts 等谱图库，但没有公开作者代码，也未在论文中披露 Transformer 宽度/层数、扩散步数、若干 CIB 权重和第一阶段 batch size。为服从“只使用当前 NIST20”的要求，本复现的 100k/20k 阶段均使用 NIST20 train split；未披露的实现参数集中记录在 `baselines/MSAnchor/msanchor_model.py` 的 `MSANCHOR_IMPLEMENTATION`，当前取 width=256、4 层、8 heads、100 个扩散步、第一阶段每卡 batch=128、CIB KL 权重 1e-3。因而这些部分是有记录的实现选择，不能等同于论文未公开的作者配置或多语料预训练。

运行 MSAnchor 完整 NIST20 流程：

```bash
python -X utf8 -u src/reproduction/run_reproduction.py --model MSAnchor --all --seeds 42
```

只训练后再单独推理/评测：

```bash
python -X utf8 -u src/reproduction/run_reproduction.py --model MSAnchor --train --seeds 42
python -X utf8 -u src/reproduction/run_reproduction.py --model MSAnchor --run-inference --evaluate --seeds 42
```

MSAnchor 训练会自动从 `stage1_seed_42.pt` 或 `stage2_seed_42.pt` 的最近可用断点继续：第一阶段每 1,000 步保存模型和 AdamW 状态，第二阶段每个 epoch 保存模型和 AdamW 状态。中断后用相同的训练命令重跑即可；第一阶段旧格式断点仍会恢复模型权重和 step，但因旧文件没有优化器状态，会重新初始化该阶段的 AdamW。更换可见 GPU 数时允许续训，并会在日志中提示 batch 配置变化；这会改变后续有效 batch 和训练轨迹。

例如用 GPU 0–5 续训 seed 42：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python -X utf8 -u src/reproduction/run_reproduction.py --model MSAnchor --train --seeds 42
```

适配器默认使用 Conda 环境 `pytorch`；可通过 `MSANCHOR_CONDA_ENV` 改名。若当前环境缺少 PyTorch 或 RDKit，统一运行器会按需准备环境。可见 GPU 会动态用于 DDP；例如设置 `CUDA_VISIBLE_DEVICES=1,3,5` 就只使用这三张卡。第二阶段保持论文全局 batch 40；非 40 可整除的卡数会用 `floor(40 / GPU数) × GPU数`，因此实际 batch 最多略小于 40。第一阶段每卡 batch 可用 `MSANCHOR_STAGE1_BATCH_PER_GPU` 调整；第二阶段 epoch、batch、worker 和扩散步数也有 `MSANCHOR_STAGE2_EPOCHS`、`MSANCHOR_STAGE2_BATCH_SIZE`、`MSANCHOR_NUM_WORKERS_PER_GPU`、`MSANCHOR_DIFFUSION_STEPS` 环境变量，改变论文参数时请在结果记录中注明。

推理默认每批 8 条谱图，批量进行 AEMS beam search 和图扩散采样；可用 `MSANCHOR_INFERENCE_BATCH_SIZE` 按可用显存调整。

第一阶段 checkpoint、第二阶段 last/best checkpoint、loss CSV 和训练日志位于 `data/Results/NIST20_baselines/MSAnchor/`；预测写入 `data/Results/NIST20_baselines/predictions/msanchor/msanchor.jsonl`，统一评测指标写入共享 `metrics.json`、`summary.csv` 和 `summary.md`。训练数据 SQLite 缓存仅包含 train/validation，并按源数据时间戳和大小复用。SDF 中缺少可验证结构或未通过图/分子式校验的分子会跳过，数量和原因会记录到训练日志和缓存元数据。检查完整小规模训练与验证推理（使用 NIST20 train/validation 的少量结构，并在临时目录清理产物）：

```bash
conda run -n pytorch python -X utf8 -u src/reproduction/msanchor.py --smoke
```

## 7. MIST + Neuraldecipher、MolForge、MSNovelist

三种方法都从 NIST20 `train.json` 对应的 SDF 结构训练 decoder，只使用 `validation.json` 选择 checkpoint；test split 只在推理和统一评测中使用。训练器依据 split 中的分子键筛选结构，不把 test 分子放入训练集。模型细节和来源分别见三个目录中的 README。

```bash
python -X utf8 src/reproduction/run_reproduction.py --model "MIST+Neuraldecipher" --all --seeds 42
python -X utf8 src/reproduction/run_reproduction.py --model "MIST+MolForge" --all --seeds 42
python -X utf8 src/reproduction/run_reproduction.py --model "MIST+MSNovelist" --all --seeds 42
```

也可以一次运行三种方法：

```bash
python -X utf8 src/reproduction/run_reproduction.py --model "MIST+Neuraldecipher" --model "MIST+MolForge" --model "MIST+MSNovelist" --all --seeds 42
```

推理阶段会生成共享的 MIST 4096-bit Morgan 概率矩阵并缓存到 `data/Processed data/NIST20_reproduction/mist_morgan4096_probs.npy`。MIST 按单张谱图推理，避免批量 padding mask 造成的预测偏差；缓存元数据记录输入文件和 checkpoint 的时间戳。训练 checkpoint 和预测文件都写入 `data/Results/NIST20_baselines/`。

### Linux 服务器一条命令启动

服务器上需要 Conda，以及仓库约定目录下的 NIST20 SDF/MSP 文件。脚本会自动准备 FRIGID/MIST Python 3.10 环境和独立的 CDDD Python 3.11 环境，并预下载、校验 MIST/CDDD 预训练权重；缺少 NIST20 split 或统一输入时会先生成，再训练 decoder、推理并评测。分开 Python 版本是为了匹配当前 JAX CDDD 依赖和 FRIGID 固定环境。首轮安装和权重下载需要服务器可访问 Conda/PyPI 与 GitHub release。

```bash
bash scripts/run_mist_decoders_server.sh
```

指定参与 decoder 训练的 GPU 索引（例如用 0、1 两张 A800 80G）：

```bash
GPU_IDS=0,1 bash scripts/run_mist_decoders_server.sh
```

如需逐个运行，可传入模型名；下面示例选择第 3 号 GPU：

```bash
GPU_IDS=3 bash scripts/run_mist_decoders_server.sh "MIST+Neuraldecipher"
GPU_IDS=3 bash scripts/run_mist_decoders_server.sh "MIST+MolForge"
GPU_IDS=3 bash scripts/run_mist_decoders_server.sh "MIST+MSNovelist"
```

解码器训练会将每个 batch 分到所选 GPU；MIST 指纹导出和候选解码使用所选 GPU。MIST+MSNovelist 默认每批并行解码 128 条谱图，并将已完成的预测 batch 追加到部分 JSONL；中断后验证并复用已有部分结果。可通过 `MIST_INFERENCE_BATCH_SIZE` 调整批次大小；续跑允许更改批次。每个预测文件有独占进程锁，避免重复推理同时写入。终端只显示训练准备/轮次、推理和评测进度，以及错误。服务器启动脚本将完整 stdout/stderr 保存在时间戳日志 `data/Results/NIST20_baselines/logs/` 中；直接使用统一入口运行单个或多个 MIST decoder 时也会筛除非进度输出。无效 beam-search SMILES 是模型生成的候选，会被过滤；RDKit 对这些候选的解析告警不再刷屏。checkpoint、预测与指标写入 `data/Results/NIST20_baselines/`。已有的 `train.json`、`validation.json`、`test.json` 会直接复用；不完整时才重建划分。首次训练会从 SDF 中按既有 train/validation InChIKey 恢复结构，并缓存结构、Morgan 指纹和 CDDD embedding，后续启动复用这些缓存。每个 epoch 原子保存 `last.ckpt`（模型、optimizer、scheduler、随机数状态和 epoch），中断后执行同一命令会从最近完成的 epoch 续训；完成的训练会跳过。`best.pt` 用于推理和验证集选模。只有显式传 `--force-retrain` 才从头训练。本项目只在 NIST20 train 上拟合解码器；公开预训练 MIST 与 CDDD 权重仍是固定组件。

MIST decoder 的续训 checkpoint 位于 `data/Results/NIST20_baselines/<model>/seed_42/last.ckpt`，最佳验证 checkpoint 为同目录的 `best.pt`；共用的 NIST20 结构与各方法特征缓存位于 `data/Results/NIST20_baselines/training/mist_decoder_data/`。训练配置或数据源变化时会拒绝错误续训并给出差异；如果确实要丢弃旧训练状态，可使用统一入口的 `--train --force-retrain`。

MolForge 原论文使用 DiffMS 提供的约 2.8M 个分子训练 6 epochs；本项目只用 NIST20 train（约 2.2 万个分子），因此将训练上限设为 100 epochs，并以 validation loss 连续 10 轮未改善早停。MolForge 原论文的外部语料结果不能直接套用于这里。Neuraldecipher 和 MSNovelist 的训练上限分别设为 500/300 epochs，并按验证集 patience 50/20 早停。三个 decoder 的普通重跑都会从最近 epoch checkpoint 续训，完成后复用；MIST+MSNovelist 仍只使用 NIST20 train 重训 formula-guided LSTM，避免依赖与 MIST 指纹空间不兼容的 CSI:FingerID 权重。

### 论文中的 baseline 写法

[MS-GPT](https://arxiv.org/abs/2607.23607) 把 MIST+Neuraldecipher、MIST+MSNovelist 和 MIST+MolForge 一并列在自回归序列 baseline 中；它说明表格数值来自各方法原论文，MolForge 使用 FRIGID 后续修订的结果。这一段是 baseline 归类与结果汇总，不是 MS-GPT 重新实现了这三种模型。

三种组合的结构说明分别对照各自方法论文：[DiffMS](https://arxiv.org/abs/2502.09571) 描述 MIST+Neuraldecipher 的 CDDD 回归与预训练 LSTM 解码，以及 MIST+MSNovelist 的 MIST 4096-bit Morgan 指纹、分子式引导 LSTM 和 beam-100 排序；[MIST+MolForge](https://arxiv.org/abs/2508.04180) 描述 MIST 概率阈值化为 on-bit 索引后输入 Transformer encoder-decoder，并用 beam search 解码。MolForge 原文的阈值实验包括固定 0.5 和训练集 on-bit 占比校准阈值；本项目默认 0.5，避免把 MassSpecGym 上估计的 0.172 直接移植到 NIST20。

方法描述来源：[DiffMS](https://arxiv.org/abs/2502.09571)、[MIST+MolForge](https://arxiv.org/abs/2508.04180)、[Neuraldecipher](https://doi.org/10.1039/D0SC03115A)、[MSNovelist](https://doi.org/10.1038/s41592-022-01486-3)。后续 MassSpecGym 审计发现 MIST+MolForge 批量推理曾因 padding mask bug 出现虚高结果；这里采用单谱图 MIST 推理。审计复现的 corrected Top-1/Top-10 为 10.73%/14.48%，原批量 bug 结果为 31.75%/40.55%（见 [审计论文](https://openreview.net/pdf/232c7367849f16949a8a87ff30e963b877be55de.pdf)）。

## 输出位置

所有方法的预测和推理中间文件都按模型隔离在 `data/Results/NIST20_baselines/predictions/<model>/`：DiffMS、FRIGID 使用 `diffms/`、`frigid/`；MADGEN、MBGen 的逐 seed 结果、可恢复分片和评测缓存使用 `madgen/`、`mbgen/`。统一评测文件 `metrics.json`、`summary.csv`、`summary.md` 与总运行状态 `run_state.json` 保存在 `data/Results/NIST20_baselines/` 根目录。训练 checkpoint、训练日志和训练清单仍保留在各模型结果目录。



# source /hpc2hdd/home/qxiao183/miniforge3/etc/profile.d/conda.sh
# export PYTHONNOUSERSITE=1
