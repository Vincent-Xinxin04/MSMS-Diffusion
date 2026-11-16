#!/usr/bin/env python3
"""NIST20 inference with the original MBGen spectrum encoder and graph sampler.

The native Lightning test_step reads target bonds for test losses. This bridge
uses only its spectrum encoder and sample_batch, with atom nodes from formula.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import random
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import ensure_conda_runtime, evaluate_available_predictions, read_jsonl, write_jsonl_atomic


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MSMS_DATA_ROOT", ROOT / "data"))
MAX_SUBFORMULA_COMBINATIONS = 1_000_000
DEFAULT_INPUT = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
DEFAULT_OUTPUT = DATA_ROOT / "Results" / "NIST20_baselines" / "predictions" / "mbgen" / "mbgen.jsonl"
DEFAULT_CHECKPOINT_DIR = ROOT / "baselines" / "MBGen" / "checkpoints"


def checkpoint_from_directory(folder: Path) -> Path:
    if folder.is_file():
        return folder
    if not folder.is_dir():
        raise FileNotFoundError(f"找不到模型权重目录：{folder}")
    candidates = [
        path for path in folder.rglob("*.ckpt")
        if "mist" not in path.name.lower() and "decoder" not in path.name.lower()
    ]
    if len(candidates) != 1:
        preview = ", ".join(str(path) for path in candidates[:5])
        raise RuntimeError(
            f"{folder} 中应有且只有一个端到端 checkpoint，实际找到 {len(candidates)} 个。"
            f"请用 --checkpoint 指定正确文件。候选：{preview}"
        )
    return candidates[0]


def visible_gpu_ids(torch) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or visible.strip().lower() == "all":
        return [str(index) for index in range(torch.cuda.device_count())]
    if visible.strip().lower() in {"", "-1", "nodevfiles", "no"}:
        return []
    return [item.strip() for item in visible.split(",") if item.strip()]


def _distributed_entry(local_rank: int, world_size: int, argv: list[str]) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    worker_args = list(argv)
    if "--distributed-worker" not in worker_args:
        worker_args.append("--distributed-worker")
    result = main(worker_args)
    if result:
        raise RuntimeError(f"MBGen DDP inference worker {local_rank} returned {result}")


def main(argv: list[str] | None = None) -> int:
    model_name = "MBGen"
    parser = argparse.ArgumentParser(description=f"{model_name} 的 NIST20 推理")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint", type=Path, help="端到端 Lightning checkpoint")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="只生成预测；供多 seed 编排器统一评测")
    parser.add_argument("--runtime-ready", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--distributed-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.top_k < 1:
        raise ValueError("--top-k 必须大于零")
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    try:
        checkpoint = args.checkpoint or checkpoint_from_directory(args.checkpoint_dir)
    except (FileNotFoundError, RuntimeError) as exc:
        raise FileNotFoundError(
            f"{model_name} 没有本地可用的端到端 checkpoint。官方仓库未公开可下载权重；"
            "请先运行 src/reproduction/run_reproduction.py --model MBGen --train 训练 seed 42/43/44，"
            "或通过 --checkpoint 指定已有权重。"
        ) from exc
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"缺少 {model_name} 端到端权重：{checkpoint}。官方仓库没有公开可下载的 checkpoint；"
            "请先运行 src/reproduction/run_reproduction.py --model MBGen --train，"
            "或通过 --checkpoint 指定已有权重。"
        )
    if not args.input.is_file():
        raise FileNotFoundError(
            f"找不到 NIST20 模型输入：{args.input}。请先运行 src/data_processing/prepare_nist20.py。"
        )
    truth_path = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "ground_truth.jsonl"
    if not args.skip_evaluation and not truth_path.is_file():
        raise FileNotFoundError(f"缺少统一评测真值：{truth_path}；请先运行 src/data_processing/prepare_nist20.py。")

    runtime_ready = ensure_conda_runtime(
        "mbgen",
        "import sys, torch, torch_geometric, pytorch_lightning, rdkit, omegaconf, myopic_mces; assert sys.version_info[:2] == (3, 9); assert torch.__version__.split('+')[0] == '2.3.1'",
        ["create", "-y", "-c", "conda-forge", "-n", "mbgen", "python=3.9", "rdkit=2024.09.4"],
        [
            ["python", "-m", "pip", "install", "torch==2.3.1", "--index-url", "https://download.pytorch.org/whl/cu118"],
            ["python", "-m", "pip", "install", "-e", str(ROOT / "baselines" / "MBGen")],
            ["python", "-m", "pip", "install", "pulp[cbc]"],
        ],
        "--runtime-ready",
        root=ROOT,
        python_version=(3, 9),
    )
    if not runtime_ready:
        return 0

    repo = ROOT / "baselines" / model_name
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    try:
        import numpy as np
        import torch
        from omegaconf import OmegaConf, open_dict
        from rdkit import Chem
        from torch_geometric.data import Batch, Data
        from src.diffusion_model_spec2mol import Spec2MolDenoisingDiffusion
        from src.analysis.visualization import MolecularVisualization
        from src.mist.data.data import Spectra
        from src.mist.data.featurizers import PeakFormula
        from src.mist.utils.chem_utils import ION_LST, VALID_ELEMENTS, ion_remap
        from src.mist.utils.spectra_utils import assign_subforms, process_spec_file
    except ImportError as exc:
        raise RuntimeError(f"请先安装 {model_name} 原仓库依赖") from exc

    gpu_ids = visible_gpu_ids(torch)
    if len(gpu_ids) > 1 and not args.distributed_worker:
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1", 0))
            master_port = port_socket.getsockname()[1]
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        print(
            f"MBGen seed {args.seed} 推理使用全部 {len(gpu_ids)} 张 GPU："
            + ", ".join(gpu_ids), flush=True,
        )
        torch.multiprocessing.spawn(
            _distributed_entry,
            args=(len(gpu_ids), list(sys.argv[1:] if argv is None else argv)),
            nprocs=len(gpu_ids),
            join=True,
        )
        return 0

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if distributed:
        device = torch.device("cuda", local_rank)

    # The checkpoint must carry the trained model configuration and the
    # dataset statistics used to construct its exact input/output dimensions.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hparams = saved.get("hyper_parameters", {})
    required = ("cfg", "dataset_infos", "extra_features", "domain_features")
    missing = [key for key in required if hparams.get(key) is None]
    if missing:
        raise RuntimeError(
            f"{checkpoint} 没有保存重建模型所需的 {missing}；"
            "请提供包含这些训练配置的官方端到端 Lightning checkpoint。"
        )
    cfg = OmegaConf.create(hparams["cfg"])
    with open_dict(cfg.general):
        # All trained weights come from the combined checkpoint. Author-local
        # decoder/encoder paths in the saved config must not be loaded again.
        cfg.general.decoder = None
        cfg.general.encoder = None
    infos = hparams["dataset_infos"]
    visualization = MolecularVisualization(cfg.dataset.remove_h, dataset_infos=infos)
    kwargs = dict(
        cfg=cfg,
        dataset_infos=infos,
        train_metrics=None,
        visualization_tools=visualization,
        extra_features=hparams["extra_features"],
        domain_features=hparams["domain_features"],
    )
    if model_name == "DiffMS":
        kwargs["load_pretrained_encoder"] = False
    model = Spec2MolDenoisingDiffusion.load_from_checkpoint(
        str(checkpoint), map_location="cpu", **kwargs
    ).to(device).eval()
    decoder = list(infos.atom_decoder)
    atom_to_index = {symbol: index for index, symbol in enumerate(decoder)}
    if "H" in atom_to_index:
        atom_to_index.pop("H")  # Native graph featurizer uses implicit hydrogens.

    class InputPeakFormula(PeakFormula):
        annotation = None

        def _get_peak_dict(self, spec):
            tree = self.annotation
            table = tree["output_tbl"]
            return {
                "frags": [] if table is None else table["formula"],
                "intens": [] if table is None else table["ms2_inten"],
                "ions": [] if table is None else table["ions"],
                "root_form": tree["cand_form"],
                "root_ion": tree["cand_ion"],
            }

    with tempfile.TemporaryDirectory() as empty_dir:
        featurizer = InputPeakFormula(
            subform_folder=empty_dir,
            cls_type=str(cfg.dataset.cls_type),
            inten_transform=str(cfg.dataset.inten_transform),
            max_peaks=int(cfg.dataset.max_peaks) if cfg.dataset.max_peaks else None,
            cache_featurizers=False,
        )

        def predict_rows():
            for input_index, row in enumerate(read_jsonl(args.input)):
                if distributed and input_index % torch.distributed.get_world_size() != rank:
                    continue
                start = time.perf_counter()
                sample_id = row["sample_id"]
                formula = row.get("formula")
                ion = ion_remap.get(row.get("precursor_type"), row.get("precursor_type"))
                reason = None
                if not isinstance(formula, str) or not formula:
                    reason = "missing_formula"
                    counts = {}
                else:
                    matches = re.findall(r"([A-Z][a-z]*)([0-9]*)", formula)
                    counts = {}
                    for symbol, amount in matches:
                        counts[symbol] = counts.get(symbol, 0) + int(amount or 1)
                    if "".join(symbol + amount for symbol, amount in matches) != formula:
                        reason = "invalid_formula"
                    elif any(symbol not in VALID_ELEMENTS for symbol in counts):
                        reason = "unsupported_formula"
                    elif math.prod(count + 1 for count in counts.values()) > MAX_SUBFORMULA_COMBINATIONS:
                        reason = "subformula_space_too_large"
                    elif any(symbol not in atom_to_index for symbol in counts if symbol != "H"):
                        reason = "unsupported_atom_type"
                    elif sum(count for symbol, count in counts.items() if symbol != "H") == 0:
                        reason = "no_heavy_atoms"
                if ion not in ION_LST:
                    reason = reason or "unsupported_adduct"
                peaks = row.get("peaks")
                if not isinstance(peaks, list) or not peaks:
                    reason = reason or "missing_peaks"
                if reason:
                    yield dict(_order=input_index, sample_id=sample_id, candidates=[],
                               inference_seconds=time.perf_counter() - start, status=reason)
                    continue

                peak_array = np.asarray(peaks, dtype=float)
                if peak_array.ndim != 2 or peak_array.shape[1] != 2:
                    raise ValueError(f"{sample_id} 峰数据形状错误")
                parentmass = row.get("precursor_mz")
                metadata = {}
                if isinstance(parentmass, (float, int)) and parentmass > 0:
                    metadata["parentmass"] = parentmass
                    peak_array = peak_array[peak_array[:, 0] <= parentmass + 1]
                if not len(peak_array) or float(peak_array[:, 1].max()) <= 0:
                    yield dict(_order=input_index, sample_id=sample_id, candidates=[],
                               inference_seconds=time.perf_counter() - start,
                               status="no_usable_peaks")
                    continue
                processed = process_spec_file(metadata, [("collision", peak_array)])
                if processed is None or not len(processed):
                    yield dict(_order=input_index, sample_id=sample_id, candidates=[],
                               inference_seconds=time.perf_counter() - start,
                               status="no_usable_peaks")
                    continue
                featurizer.annotation = assign_subforms(
                    formula, processed, ion, mass_diff_thresh=15
                )
                spectrum = Spectra(spectra_name=sample_id, spectra_formula=formula,
                                   instrument=str(row.get("instrument_type") or ""))
                batch = featurizer.collate_fn([featurizer.featurize(spectrum)])
                batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                         for key, value in batch.items()}

                atom_indices = [atom_to_index[symbol] for symbol, count in counts.items()
                                if symbol != "H" for _ in range(count)]
                nodes = torch.nn.functional.one_hot(
                    torch.tensor(atom_indices, dtype=torch.long), num_classes=len(decoder)
                ).float()
                graph = Batch.from_data_list([Data(
                    x=nodes,
                    edge_index=torch.empty((2, 0), dtype=torch.long),
                    edge_attr=torch.empty((0, 5), dtype=torch.float),
                    y=torch.zeros((1, int(cfg.dataset.morgan_nbits)), dtype=torch.float),
                )]).to(device)
                with torch.no_grad():
                    fp, aux = model.encoder(batch)
                    if model.merge == "mist_fp":
                        graph.y = aux["int_preds"][-1]
                    elif model.merge in {"merge-encoder_output-linear", "merge-encoder_output-mlp"}:
                        graph.y = model.merge_function(aux["h0"])
                    elif model.merge == "downproject_4096":
                        graph.y = model.merge_function(fp)
                    else:
                        raise RuntimeError(
                            f"{model_name} checkpoint 的 merge={model.merge!r} "
                            "没有可从谱图独立计算的条件；拒绝使用目标分子指纹。"
                        )
                    candidates = []
                    for _ in range(args.top_k):
                        molecule = model.sample_batch(graph)[0]
                        if molecule is None:
                            candidates.append(None)
                            continue
                        try:
                            smiles = Chem.MolToSmiles(molecule, canonical=True)
                            parsed = Chem.MolFromSmiles(smiles)
                            if parsed is None:
                                candidates.append(None)
                                continue
                            candidates.append(smiles)
                        except Exception:
                            candidates.append(None)
                            continue
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                yield dict(_order=input_index, sample_id=sample_id, candidates=candidates,
                           inference_seconds=time.perf_counter() - start)

        def public_predictions(records):
            for record in records:
                record.pop("_order", None)
                yield record

        if distributed:
            world_size = torch.distributed.get_world_size()
            partial_dir = args.output.parent / f"{args.output.name}.ddp_seed_{args.seed}"
            partial_dir.mkdir(parents=True, exist_ok=True)
            partial_path = partial_dir / f"rank_{rank}.jsonl"
            write_jsonl_atomic(partial_path, predict_rows())
            torch.distributed.barrier()
            merge_error = None
            if rank == 0:
                try:
                    merged = []
                    for source_rank in range(world_size):
                        source_path = partial_dir / f"rank_{source_rank}.jsonl"
                        merged.extend(read_jsonl(source_path))
                    merged.sort(key=lambda row: row["_order"])
                    write_jsonl_atomic(args.output, public_predictions(merged))
                except Exception as exc:
                    merge_error = f"{type(exc).__name__}: {exc}"
            merge_status = [merge_error]
            torch.distributed.broadcast_object_list(merge_status, src=0)
            if merge_status[0]:
                raise RuntimeError(f"MBGen 多卡预测合并失败：{merge_status[0]}")
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
        else:
            write_jsonl_atomic(args.output, public_predictions(predict_rows()))
    if not args.skip_evaluation and (not distributed or rank == 0):
        evaluate_available_predictions(ROOT, "MBGen", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
