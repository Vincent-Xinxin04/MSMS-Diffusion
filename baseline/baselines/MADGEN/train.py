import os
import argparse
import json
import sys
import time
from collections.abc import Mapping

from datetime import datetime

from src.utils import disable_rdkit_logging, parse_yaml_config, set_deterministic
from src.data.canopus_dataset import CanopusDataModule, Canopusinfos
from src.data import msgym_dataset
from src.data.msgym_dataset import (
    MsGymDataModule,
    MsGyminfos,
    compute_nist20_dataset_statistics,
    nist20_stats_signature,
)

from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
from src.metrics.sampling_metrics import SamplingMolecularMetrics
from src.analysis.visualization import MolecularVisualization
from src.frameworks.markov_bridge import MarkovBridge

from pytorch_lightning import Trainer, callbacks, loggers
from pytorch_lightning.strategies import DDPStrategy

from pdb import set_trace
import torch
torch.multiprocessing.set_sharing_strategy('file_system')


def enable_retrieved_validation_scaffolds():
    """Use the train-only retrieved scaffold for every NIST20 val graph."""
    started = time.monotonic()
    pickle_path = os.environ.get("MADGEN_MSGYM_PICKLE")
    if not pickle_path:
        raise RuntimeError("NIST20 generator training 缺少 MADGEN_MSGYM_PICKLE。")
    print(
        f"[MADGEN init][rank={current_local_rank()}] "
        "读取 validation 的 train-only 检索 scaffold。",
        flush=True,
    )
    records = msgym_dataset.load_pickle_with_progress(
        pickle_path, "载入 validation 检索 scaffold"
    )
    scaffold_map = {
        str(row["identifier"]): row["retrieved_scaffold"]
        for row in records
        if row.get("source") == "val" and row.get("retrieved_scaffold")
    }
    validation_ids = {
        str(row["identifier"]) for row in records if row.get("source") == "val"
    }
    if not validation_ids or validation_ids != set(scaffold_map):
        raise RuntimeError(
            "MADGEN validation 必须全部使用 train-only 检索 scaffold；"
            "请重新生成验证集缓存。"
        )
    print(
        f"[MADGEN init][rank={current_local_rank()}] 检索 scaffold 已载入："
        f"{len(scaffold_map):,} 条，耗时 {time.monotonic() - started:.1f} 秒。",
        flush=True,
    )

    original = msgym_dataset.create_scaffold_graph

    def create_with_retrieved_scaffold(
        smiles, atom_decoder, i, ms, sca_dict=None, key_list=None,
        use_scaffold=True, source="train",
    ):
        if source == "val":
            sca_dict = scaffold_map
        return original(
            smiles, atom_decoder, i, ms, sca_dict, key_list,
            use_scaffold=use_scaffold, source=source,
        )

    msgym_dataset.create_scaffold_graph = create_with_retrieved_scaffold


NIST20_STATS_ENV = "MADGEN_NIST20_DATASET_STATS"


class ConsoleLogStream:
    """Write full diagnostics to disk and show only progress/errors on screen."""

    def __init__(self, terminal, log_file, *, show_status, is_stderr):
        self.terminal = terminal
        self.log_file = log_file
        self.show_status = show_status
        self.is_stderr = is_stderr
        self.in_traceback = False
        self.pending = ""

    def write(self, text):
        if not text:
            return 0
        self.log_file.write(text)
        self.pending += text
        while True:
            separators = [pos for pos in (self.pending.find("\n"), self.pending.find("\r")) if pos >= 0]
            if not separators:
                break
            end = min(separators)
            delimiter = self.pending[end]
            line = self.pending[:end]
            rendered = line + delimiter
            self.pending = self.pending[end + 1:]
            if not self.show_status:
                continue
            if delimiter == "\r" and any(
                marker in line for marker in ("%|", "it/s", "Epoch")
            ):
                self.terminal.write(rendered)
                self.terminal.flush()
                continue
            if delimiter == "\r":
                continue
            if self.is_stderr:
                if "Traceback (most recent call last)" in line:
                    self.in_traceback = True
                if self.in_traceback or any(
                    marker in line for marker in ("Error:", "Exception:", "RuntimeError:")
                ):
                    self.terminal.write(rendered)
                    self.terminal.flush()
                    if self.in_traceback and not line.strip():
                        self.in_traceback = False
            elif any(marker in line for marker in ("[MADGEN]", "EXPERIMENT:", "错误：")):
                self.terminal.write(rendered)
                self.terminal.flush()
        return len(text)

    def flush(self):
        self.log_file.flush()
        self.terminal.flush()

    def isatty(self):
        return self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()

    @property
    def encoding(self):
        return self.terminal.encoding


def install_training_log(log_dir):
    rank = current_local_rank()
    log_dir = os.path.abspath(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    attempt = os.environ.setdefault(
        "MADGEN_LOG_ATTEMPT", datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    path = os.path.join(log_dir, f"console_rank_{rank}_{attempt}.log")
    log_file = open(path, "a", encoding="utf-8", buffering=1)
    sys.stdout = ConsoleLogStream(
        sys.stdout, log_file, show_status=rank == 0, is_stderr=False
    )
    sys.stderr = ConsoleLogStream(
        sys.stderr, log_file, show_status=rank == 0, is_stderr=True
    )
    if rank == 0:
        print(f"[MADGEN] 训练控制台日志：{path}", flush=True)
    return path


def resolve_precision(requested):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        try:
            if torch.cuda.is_bf16_supported():
                return "bf16-mixed"
        except (AttributeError, RuntimeError):
            pass
    return "32-true"


def current_local_rank():
    return int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))


def print_once(environment_key, message):
    if os.environ.get(environment_key) == "1":
        return
    print(message, flush=True)
    os.environ[environment_key] = "1"


def csv_safe_hparam(value):
    """Convert nested MADGEN hparams to values PyYAML can write to CSV logs."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): csv_safe_hparam(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [csv_safe_hparam(item) for item in value]

    # Preserve scalar values from NumPy and similar libraries when possible.
    scalar_value = getattr(value, "item", None)
    if callable(scalar_value):
        try:
            scalar_value = scalar_value()
        except (TypeError, ValueError, RuntimeError):
            scalar_value = value
        if scalar_value is not value:
            return csv_safe_hparam(scalar_value)

    value_type = type(value)
    return f"<non-serializable: {value_type.__module__}.{value_type.__qualname__}>"


class MADGENCSVLogger(loggers.CSVLogger):
    """Keep CSV metric logging while storing only YAML-safe hyperparameters."""

    def log_hyperparams(self, params):
        if isinstance(params, argparse.Namespace):
            params = vars(params)
        if isinstance(params, Mapping):
            params = csv_safe_hparam(params)
        else:
            params = {"value": csv_safe_hparam(params)}
        return super().log_hyperparams(params)


def build_nist20_dataset_infos(datamodule):
    signature = nist20_stats_signature(datamodule)
    cached = None
    try:
        payload = json.loads(os.environ.get(NIST20_STATS_ENV, ""))
        if payload.get("signature") == signature:
            cached = payload["statistics"]
    except (AttributeError, json.JSONDecodeError, KeyError, TypeError):
        pass

    if cached is None:
        rank = current_local_rank()
        print(
            f"[MADGEN stats][rank={rank}] 未命中 DDP 统计缓存；"
            "将对 train/validation 各扫描一次，并显示批次进度。",
            flush=True,
        )
        cached = compute_nist20_dataset_statistics(datamodule)
        os.environ[NIST20_STATS_ENV] = json.dumps(
            {"signature": signature, "statistics": cached},
            separators=(",", ":"),
        )
        print(f"[MADGEN stats][rank={rank}] 统计完成并缓存给 DDP 子进程。", flush=True)
    else:
        print(
            f"[MADGEN stats][rank={current_local_rank()}] 复用 rank 0 统计结果，"
            "跳过重复全量扫描。",
            flush=True,
        )

    return MsGyminfos(datamodule, recompute_statistics=False, meta=cached)


class SamplingMetricEarlyStopping(callbacks.EarlyStopping):
    """Check sampled generation metrics only when MADGEN actually computes them."""

    def on_validation_end(self, trainer, pl_module):
        val_counter = getattr(pl_module, "val_counter", 0)
        sample_every = getattr(pl_module, "sample_every_val", 1)
        if val_counter == 1 or (val_counter and val_counter % sample_every == 0):
            super().on_validation_end(trainer, pl_module)


def find_last_checkpoint(checkpoints_dir):
    if "last.ckpt" in os.listdir(checkpoints_dir):
        return os.path.join(checkpoints_dir, "last.ckpt")

    top_5_checkpoints_dir = os.path.join(checkpoints_dir, "top_5_accuracy")
    epoch2fname = [
        (int(fname.split("_")[0].split("=")[1]), fname)
        for fname in os.listdir(top_5_checkpoints_dir)
        if fname.endswith(".ckpt")
    ]
    latest_fname = max(epoch2fname, key=lambda t: t[0])[1]
    return os.path.join(top_5_checkpoints_dir, latest_fname)


def main(args):
    start_time = datetime.now().strftime("%d_%m_%H_%M_%S")
    run_name = args.run_name or f"{args.experiment_name}_{start_time}"
    experiment = run_name if args.resume is None else args.resume
    print_once("MADGEN_EXPERIMENT_PRINTED", f"EXPERIMENT: {experiment}")

    data_root = os.path.join(args.data, args.dataset)
    checkpoints_dir = os.path.join(args.checkpoints, experiment)
    graphs_dir = os.path.join(args.logs, "graphs", experiment)
    chains_dir = os.path.join(args.logs, "chains", experiment)

    os.makedirs(args.logs, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(chains_dir, exist_ok=True)

    set_deterministic(args.seed)
    if args.dataset in {"msgym", "nist20"}:
        if args.dataset == "nist20":
            validation_graph_cache = os.path.join(
                data_root, "processed", "msgym_val_final.pt"
            )
            if os.path.isfile(validation_graph_cache):
                print(
                    f"[MADGEN init][rank={current_local_rank()}] "
                    f"复用 validation 图缓存，跳过 scaffold pickle 读取："
                    f"{validation_graph_cache}",
                    flush=True,
                )
            else:
                enable_retrieved_validation_scaffolds()
            print(
                f"[MADGEN init][rank={current_local_rank()}] "
                f"加载 train/validation 图缓存：{data_root}",
                flush=True,
            )
        datamodule = MsGymDataModule(
            data_root=data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=args.shuffle,
            extra_nodes=args.extra_nodes,
            swap=args.swap,
            evaluation=False,
        )
        if args.dataset == "nist20":
            print(
                f"[MADGEN init][rank={current_local_rank()}] 图缓存已加载："
                f"train={len(datamodule.dataloaders['train'].dataset):,}，"
                f"validation={len(datamodule.dataloaders['val'].dataset):,}",
                flush=True,
            )
        dataset_infos = (
            build_nist20_dataset_infos(datamodule)
            if args.dataset == "nist20" else MsGyminfos(datamodule)
        )

    elif args.dataset == "canopus":
        datamodule = CanopusDataModule(
            data_root=data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=args.shuffle,
            extra_nodes=args.extra_nodes,
            swap=args.swap,
            evaluation=False,
        )
        dataset_infos = Canopusinfos(datamodule)
    else:
        raise ValueError(f"不支持的 MADGEN 数据集：{args.dataset}")

    extra_features = (
        ExtraFeatures(args.extra_features, dataset_info=dataset_infos)
        if args.extra_features is not None
        else DummyExtraFeatures()
    )
    domain_features = (
        ExtraMolecularFeatures(dataset_infos=dataset_infos)
        if args.extra_molecular_features
        else DummyExtraFeatures()
    )
    print(
        f"[MADGEN init][rank={current_local_rank()}] 计算模型输入/输出维度。",
        flush=True,
    )
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=args.use_context,
    )
    print(
        f"[MADGEN init][rank={current_local_rank()}] 输入/输出维度计算完成。",
        flush=True,
    )
    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    sampling_metrics = SamplingMolecularMetrics(dataset_infos, datamodule.train_smiles)
    visualization_tools = MolecularVisualization(dataset_infos)

    if args.model == "Madgen":
        model = MarkovBridge(
            experiment_name=experiment,
            chains_dir=chains_dir,
            graphs_dir=graphs_dir,
            checkpoints_dir=checkpoints_dir,
            diffusion_steps=args.diffusion_steps,
            diffusion_noise_schedule=args.diffusion_noise_schedule,
            transition=args.transition,
            lr=args.lr,
            weight_decay=args.weight_decay,
            n_layers=args.n_layers,
            hidden_mlp_dims=args.hidden_mlp_dims,
            hidden_dims=args.hidden_dims,
            lambda_train=args.lambda_train,
            dataset_infos=dataset_infos,
            train_metrics=train_metrics,
            sampling_metrics=sampling_metrics,
            visualization_tools=visualization_tools,
            extra_features=extra_features,
            domain_features=domain_features,
            use_context=args.use_context,
            log_every_steps=args.log_every_steps,
            sample_every_val=args.sample_every_val,
            samples_to_generate=args.samples_to_generate,
            samples_to_save=args.samples_to_save,
            samples_per_input=args.samples_per_input,
            chains_to_save=args.chains_to_save,
            number_chain_steps_to_save=args.number_chain_steps_to_save,
            fix_scaffold_nodes=args.fix_scaffold_nodes,
            loss_type=args.loss_type,
            condition=args.condition,
        )
    top_1_checkpoints_dir = os.path.join(checkpoints_dir, "top_1_accuracy")
    top_5_checkpoints_dir = os.path.join(checkpoints_dir, "top_5_accuracy")
    os.makedirs(top_1_checkpoints_dir, exist_ok=True)
    os.makedirs(top_5_checkpoints_dir, exist_ok=True)

    checkpoint_callbacks = [
        callbacks.ModelCheckpoint(
            dirpath=checkpoints_dir,
            filename="last_epoch_{epoch:04d}",
            save_top_k=0,
            save_last=True,
            every_n_epochs=1,
            save_on_train_epoch_end=True,
        ),
        callbacks.ModelCheckpoint(
            dirpath=top_1_checkpoints_dir,
            filename="{epoch:03d}_{top_1_accuracy:.3f}",
            save_top_k=5,
            monitor=f"top_1_accuracy",
            mode="max",
            every_n_epochs=args.sample_every_val,
            save_on_train_epoch_end=False,
        ),
        callbacks.ModelCheckpoint(
            dirpath=top_5_checkpoints_dir,
            filename="{epoch:03d}_{top_5_accuracy:.3f}",
            save_top_k=5,
            monitor=f"top_5_accuracy",
            mode="max",
            every_n_epochs=args.sample_every_val,
            save_on_train_epoch_end=False,
        ),
    ]
    if args.dataset == "nist20":
        checkpoint_callbacks.append(SamplingMetricEarlyStopping(
            monitor="top_1_accuracy", mode="max", patience=20,
            check_on_train_epoch_end=False, verbose=True,
        ))

    if args.disable_wandb:
        # CSVLogger probes this directory to choose a version and warns when
        # it is absent; create the run root before constructing the logger.
        os.makedirs(os.path.join(args.logs, experiment), exist_ok=True)
        training_logger = MADGENCSVLogger(save_dir=args.logs, name=experiment)
    else:
        training_logger = loggers.WandbLogger(
            save_dir=args.logs,
            project="Madgen",
            group=args.dataset,
            name=experiment,
            id=experiment,
            resume="allow" if args.resume is not None else "allow",
            entity=args.wandb_entity,
        )
    devices = args.devices if args.devices is not None else [0]
    precision = resolve_precision(args.precision)
    print_once(
        "MADGEN_PRECISION_PRINTED",
        f"[MADGEN] 训练精度：{precision}；每卡 batch={args.batch_size}；"
        f"GPU 数={torch.cuda.device_count()}。",
    )
    trainer = Trainer(
        max_epochs=args.n_epochs,
        logger=training_logger,
        callbacks=checkpoint_callbacks,
        accelerator=args.device,
        devices=devices,
        precision=precision,
        num_sanity_val_steps=0,
        enable_progress_bar=args.enable_progress_bar,
        log_every_n_steps=args.log_every_steps,
        # MADGEN's train graph and unused-parameter set are invariant across
        # batches. Static DDP avoids traversing the autograd graph every step
        # while still supporting parameters that are consistently unused.
        strategy=DDPStrategy(static_graph=True),
    )
    if isinstance(trainer.strategy, DDPStrategy):
        print(
            "[MADGEN] DDP static graph："
            f"{trainer.strategy._ddp_kwargs.get('static_graph', False)}",
            flush=True,
        )

    if args.resume is None:
        last_checkpoint = None
        print(f"No checkpoint was passed – training from scratch")
    else:
        last_checkpoint = find_last_checkpoint(checkpoints_dir)
        print(f"Training will be resumed from the latest checkpoint {last_checkpoint}")

    print_once(
        "MADGEN_TRAINER_FIT_PRINTED",
        "[MADGEN] 数据与模型初始化完成，正在启动 Lightning/DDP 训练器。",
    )
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=last_checkpoint)


if __name__ == "__main__":
    disable_rdkit_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=argparse.FileType(mode="r"), required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument(
        "--disable_wandb", action="store_true", required=False, default=False
    )
    parser.add_argument("--dataset", dest="dataset_override")
    parser.add_argument("--seed", dest="seed_override", type=int)
    parser.add_argument("--epochs", dest="epochs_override", type=int)
    parser.add_argument("--sample-every-val", dest="sample_every_val_override", type=int)
    parser.add_argument("--batch-size", dest="batch_size_override", type=int)
    parser.add_argument("--num-workers", dest="num_workers_override", type=int)
    parser.add_argument("--devices", dest="devices", type=int)
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16-mixed", "16-mixed", "32-true"),
        default="auto",
    )
    parser.add_argument("--data-root", dest="data_root_override")
    parser.add_argument("--checkpoints-dir", dest="checkpoints_override")
    parser.add_argument("--logs-dir", dest="logs_override")
    parser.add_argument("--run-name", dest="run_name")
    parser.add_argument("--resume", dest="resume_override")
    parsed_args = parser.parse_args()
    log_dir = os.environ.get(
        "MADGEN_LOG_DIR",
        os.path.join("logs", parsed_args.run_name or "MADGEN"),
    )
    install_training_log(log_dir)
    args = parse_yaml_config(parsed_args)
    for override, config_key in (
        ("dataset_override", "dataset"),
        ("seed_override", "seed"),
        ("epochs_override", "n_epochs"),
        ("sample_every_val_override", "sample_every_val"),
        ("batch_size_override", "batch_size"),
        ("num_workers_override", "num_workers"),
        ("data_root_override", "data"),
        ("checkpoints_override", "checkpoints"),
        ("logs_override", "logs"),
    ):
        value = getattr(args, override)
        if value is not None:
            setattr(args, config_key, value)
    if args.n_epochs < 1 or args.sample_every_val < 1:
        raise ValueError("训练 epochs 和 validation sampling 间隔必须为正整数")
    if args.resume_override is not None:
        args.resume = args.resume_override
    print_once(
        "MADGEN_EFFECTIVE_CONFIG_PRINTED",
        "[MADGEN] 有效训练参数："
        f"seed={args.seed}，可见 GPU={torch.cuda.device_count()}，"
        f"Trainer devices={args.devices}，每卡 batch={args.batch_size}，"
        f"DataLoader workers={args.num_workers}，epochs={args.n_epochs}，"
        f"validation sampling 每 {args.sample_every_val} epoch 一次",
    )
    main(args=args)
