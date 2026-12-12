"""Shared NIST20 train/inference adapter for the three MIST fingerprint decoders.

Decoder examples pair each train/validation spectrum with its reference
structure. The published MIST checkpoint supplies the spectrum-side Morgan
probabilities; reference structures supply only decoder targets. The
validation split selects checkpoints and is never used to fit decoder weights.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parent
REPRO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPRO_DIR))

from common import read_jsonl, validate_predictions, write_jsonl_atomic
from progress_output import enable_progress_only_output


METHODS = {
    "MIST+Neuraldecipher": {
        "slug": "mist_neuraldecipher",
        "model_path": ROOT / "baselines" / "MISTNeuraldecipher" / "model.py",
        "epochs": 500,
        "batch_size": 256,
        "patience": 50,
    },
    "MIST+MolForge": {
        "slug": "mist_molforge",
        "model_path": ROOT / "baselines" / "MISTMolForge" / "model.py",
        "epochs": 100,
        "batch_size": 128,
        "patience": 10,
    },
    "MIST+MSNovelist": {
        "slug": "mist_msnovelist",
        "model_path": ROOT / "baselines" / "MISTMSNovelist" / "model.py",
        "epochs": 300,
        "batch_size": 128,
        "patience": 20,
    },
}
THIRD_SUBSET_DIR = PROJECT_ROOT / "data" / "Processed data" / "NIST20_third_subset"
TRAIN_INPUTS = THIRD_SUBSET_DIR / "raw_data" / "train_inputs.jsonl.gz"
VALIDATION_INPUTS = THIRD_SUBSET_DIR / "raw_data" / "validation_inputs.jsonl.gz"
TRAIN_REFERENCES = THIRD_SUBSET_DIR / "annotation_data" / "train_references.json.gz"
VALIDATION_REFERENCES = THIRD_SUBSET_DIR / "annotation_data" / "validation_references.json.gz"
SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
SDF_PATH = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
DEFAULT_INPUT = ROOT / "data" / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
DEFAULT_RUN_ROOT = ROOT / "data" / "Results" / "NIST20_baselines"
DEFAULT_DATA_CACHE_DIR = DEFAULT_RUN_ROOT / "training" / "mist_decoder_data"
MIST_CHECKPOINT_DIR = ROOT / "baselines" / "FRIGID"
MIST_FEATURES = ROOT / "data" / "Processed data" / "NIST20_reproduction" / "mist_morgan4096_probs.npy"
FINGERPRINT_BITS = 4096
FORMULA_ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Na", "K", "Se")
FORMULA_SIZE = len(FORMULA_ELEMENTS) + 1
SMILES_TOKEN_PATTERN = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Ca|Fe|Al|@@?|%\d{2}|.")
TOP_LEVEL_KEY_PATTERN = re.compile(r'^  "([A-Z0-9-]+)": \{\s*$')
FORMULA_PATTERN = re.compile(r"([A-Z][a-z]*)([0-9]*)")
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
ADAPTER_VERSION = 3
DATA_CACHE_VERSION = 2


def model_class(method: str):
    spec = importlib.util.spec_from_file_location(
        f"{METHODS[method]['slug']}_model", METHODS[method]["model_path"]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模型文件：{METHODS[method]['model_path']}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokenize_smiles(smiles: str) -> list[str]:
    tokens = SMILES_TOKEN_PATTERN.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"SMILES 无法完整分词：{smiles}")
    return tokens


def formula_vector(formula: str) -> np.ndarray:
    # RDKit appends a terminal charge to ionic molecular formulae (for
    # example, ``C17H17N2+``). The formula feature represents atom counts, so
    # remove that charge suffix while retaining strict validation of the atoms.
    formula = re.sub(r"(?:[+-]\d*|\d+[+-])$", "", formula.strip().replace(" ", ""))
    counts = {element: 0 for element in FORMULA_ELEMENTS}
    other = 0
    consumed = ""
    for element, amount in FORMULA_PATTERN.findall(formula):
        consumed += element + amount
        count = int(amount) if amount else 1
        if element in counts:
            counts[element] += count
        else:
            other += count
    if consumed != formula:
        raise ValueError(f"不支持的分子式：{formula}")
    values = [math.log1p(counts[element]) for element in FORMULA_ELEMENTS]
    values.append(math.log1p(other))
    return np.asarray(values, dtype=np.float32)


def stream_split_keys(path: Path) -> set[str]:
    """Read just the top-level molecule keys from the pretty-printed split JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"NIST20 split 不存在：{path}；先运行 --prepare-data。")
    keys: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            match = TOP_LEVEL_KEY_PATTERN.match(line)
            if match:
                keys.add(match.group(1))
    if not keys:
        raise ValueError(f"没有从 NIST20 split 读取到分子键：{path}")
    return keys


def file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_source_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
            check=True, capture_output=True, text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def decoder_data_signature(args) -> dict[str, Any]:
    paths = {
        "train_inputs": args.train_inputs,
        "validation_inputs": args.validation_inputs,
        "train_references": args.train_references,
        "validation_references": args.validation_references,
    }
    signature = {name: {**file_signature(path), "sha256": sha256_file(path)} for name, path in paths.items()}
    mist_checkpoint = args.mist_checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"
    signature["official_mist_checkpoint"] = {
        **file_signature(mist_checkpoint),
        "sha256": sha256_file(mist_checkpoint),
    }
    signature["adapter_version"] = ADAPTER_VERSION
    signature["spectrum_limits"] = {
        "train": args.limit_train_spectra,
        "validation": args.limit_validation_spectra,
    }
    return signature


def _read_gzip_json(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def normalize_formula_charge(formula: str) -> str:
    return re.sub(r"(?:[+-]\d*|\d+[+-])$", "", formula.strip().replace(" ", ""))


def load_paired_spectra(args, cache_dir: Path, data_signature: dict[str, Any]):
    """Pair each split spectrum with its reference by InChIKey, preserving spectra."""
    cache_key = hashlib.sha256(
        json.dumps(data_signature, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    pair_dir = cache_dir / "paired_spectra" / cache_key
    metadata_path = pair_dir / "metadata.json"
    paths = {
        "train": (args.train_inputs, args.train_references),
        "validation": (args.validation_inputs, args.validation_references),
    }
    for split_paths in paths.values():
        for path in split_paths:
            if not path.is_file():
                raise FileNotFoundError(f"MIST decoder split data is missing: {path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("signature") == data_signature:
            outputs = metadata.get("outputs", {})
            valid = all((pair_dir / name).is_file() for name in outputs)
            valid = valid and all(
                sha256_file(pair_dir / name) == expected_hash
                for name, expected_hash in outputs.items()
            )
            valid = valid and len(outputs) == 4
            if valid:
                print(f"复用已配对的 train/validation 谱图缓存：{pair_dir}", flush=True)
                return pair_dir
    except (OSError, ValueError, json.JSONDecodeError):
        pass

    pair_dir.mkdir(parents=True, exist_ok=True)
    split_keys: dict[str, set[str]] = {}
    counts = {}
    for split, (input_path, references_path) in paths.items():
        references = _read_gzip_json(references_path).get("structures", {})
        if not references:
            raise ValueError(f"{split} reference file has no structures: {references_path}")
        inputs_path = pair_dir / f"{split}_inputs.jsonl"
        labels_path = pair_dir / f"{split}_labels.jsonl"
        seen_ids: set[str] = set()
        seen_keys: set[str] = set()
        rows = []
        labels = []
        with gzip.open(input_path, "rt", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                source_id = str(row.get("id", ""))
                inchikey = str(row.get("inchikey", ""))
                if not source_id or source_id in seen_ids:
                    raise ValueError(f"{split} spectrum ID is missing or duplicated at line {line_number}")
                if inchikey not in references:
                    raise ValueError(f"{split} spectrum {source_id} has no reference structure: {inchikey}")
                target = references[inchikey]
                smiles = target.get("smiles")
                formula = row.get("formula")
                if not isinstance(smiles, str) or not smiles or not isinstance(formula, str):
                    raise ValueError(f"{split} spectrum {source_id} has an invalid spectrum/structure pair")
                if normalize_formula_charge(formula) != normalize_formula_charge(str(target.get("formula", ""))):
                    raise ValueError(f"{split} spectrum {source_id} formula disagrees with its reference structure")
                sample_id = f"NIST20-{source_id}"
                seen_ids.add(source_id)
                seen_keys.add(inchikey)
                rows.append({
                    "sample_id": sample_id,
                    "precursor_type": row.get("precursor_type"),
                    "precursor_mz": row.get("precursor_mz"),
                    "formula": formula,
                    "instrument_type": row.get("instrument_type"),
                    "peaks": row.get("peaks"),
                })
                labels.append({
                    "sample_id": sample_id,
                    "inchikey": inchikey,
                    "smiles": smiles,
                    "formula": formula,
                })
        if not rows:
            raise ValueError(f"{split} spectrum input is empty: {input_path}")
        full_count = len(rows)
        limit = getattr(args, f"limit_{split}_spectra")
        if limit is not None:
            if limit < 1:
                raise ValueError(f"--limit-{split}-spectra must be positive")
            rows = rows[:limit]
            labels = labels[:limit]
        selected_unique_structures = len({row["inchikey"] for row in labels})
        write_jsonl_atomic(inputs_path, rows)
        write_jsonl_atomic(labels_path, labels)
        split_keys[split] = seen_keys
        counts[split] = {
            "spectra_in_source": full_count,
            "spectra_selected": len(rows),
            "unique_structures_in_source": len(seen_keys),
            "unique_structures_selected": selected_unique_structures,
        }
    overlap = split_keys["train"] & split_keys["validation"]
    if overlap:
        raise ValueError(f"train/validation share {len(overlap)} reference structures")
    metadata = {
        "signature": data_signature,
        "counts": counts,
        "train_validation_structure_overlap": 0,
        "pairing": "spectrum inchikey -> split reference structures; one paired example per spectrum",
        "outputs": {
            f"{split}_{suffix}.jsonl": sha256_file(pair_dir / f"{split}_{suffix}.jsonl")
            for split in paths for suffix in ("inputs", "labels")
        },
    }
    temporary = metadata_path.with_name(metadata_path.name + ".tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, metadata_path)
    print(
        "第三子集谱图-结构配对完成："
        f"train={counts['train']['spectra_selected']:,}/{counts['train']['spectra_in_source']:,} spectra，"
        f"validation={counts['validation']['spectra_selected']:,}/{counts['validation']['spectra_in_source']:,} spectra；"
        "跨 split 结构重叠=0。",
        flush=True,
    )
    return pair_dir


class RemoteCDDDModel:
    """通过常驻 Python 3.11 子进程调用 CDDD，隔离 FRIGID 的 Python 3.10。"""

    def __init__(self, prefix: Path):
        python = prefix / "bin" / "python"
        worker = REPRO_DIR / "cddd_runtime_worker.py"
        if not python.is_file():
            raise FileNotFoundError(f"找不到 CDDD Python 环境：{python}")
        environment = os.environ.copy()
        environment.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.2")
        self.process = subprocess.Popen(
            [str(python), "-u", str(worker)],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=environment,
        )
        ready_line = self.process.stdout.readline() if self.process.stdout else ""
        if not ready_line:
            return_code = self.process.poll()
            raise RuntimeError(
                f"CDDD worker 未启动（退出码 {return_code}）；查看上方 worker 日志。"
            )
        try:
            ready = json.loads(ready_line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"CDDD worker 启动响应无效：{ready_line!r}") from exc
        if not ready.get("ready"):
            raise RuntimeError(f"CDDD worker 未就绪：{ready}")

    def _request(self, request: dict[str, Any]):
        if self.process.poll() is not None:
            raise RuntimeError(f"CDDD worker 已退出，退出码 {self.process.returncode}。")
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("CDDD worker 标准输入/输出管道未创建。")
        self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        response_line = self.process.stdout.readline()
        if not response_line:
            raise RuntimeError("CDDD worker 在返回结果前退出。")
        response = json.loads(response_line)
        if "error" in response:
            raise RuntimeError(f"CDDD worker 调用失败：{response['error']}")
        return response

    def seq_to_emb(self, smiles: list[str]) -> np.ndarray:
        response = self._request({"operation": "encode", "smiles": smiles})
        return np.asarray(response["result"], dtype=np.float32)

    def emb_to_seq(self, embeddings, *, beam_width: int = 10, num_top: int = 1):
        response = self._request({
            "operation": "decode",
            "embeddings": np.asarray(embeddings, dtype=np.float32).tolist(),
            "beam_width": beam_width,
            "num_top": num_top,
        })
        return response["result"]

    def close(self) -> None:
        if self.process.poll() is not None:
            return
        try:
            self._request({"operation": "close"})
        except (BrokenPipeError, OSError, RuntimeError, json.JSONDecodeError):
            self.process.terminate()
        self.process.wait(timeout=30)


def load_cddd_backend(model_dir: Path | None):
    """Load CDDD from its separate runtime, then try local JAX and legacy APIs."""
    remote_prefix = os.environ.get("CDDD_CONDA_PREFIX")
    if remote_prefix:
        return RemoteCDDDModel(Path(remote_prefix)), "jax-cddd-remote"
    try:
        from jax_cddd.inference import CDDDModel

        try:
            kwargs = {"model_dir": str(model_dir)} if model_dir else {}
            engine = CDDDModel(**kwargs)
        except TypeError:
            engine = CDDDModel()
        return engine, "jax-cddd"
    except ImportError:
        try:
            from cddd.inference import InferenceModel
        except ImportError as exc:
            raise RuntimeError(
                "MIST+Neuraldecipher 需要 CDDD 的预训练 encoder/decoder。"
                "请在 FRIGID 环境安装 jax-cddd，或安装官方 cddd 并传 --cddd-model-dir。"
            ) from exc
        kwargs = {"model_dir": str(model_dir)} if model_dir else {}
        return InferenceModel(**kwargs), "cddd"


def cddd_embeddings(
    engine, smiles: list[str], *, backend_name: str, batch_size: int = 512,
) -> np.ndarray:
    if backend_name == "cddd":
        from cddd.preprocessing import preprocess_smiles

        prepared = [preprocess_smiles(value) for value in smiles]
        bad = [index for index, value in enumerate(prepared) if not value]
        if bad:
            raise ValueError(f"CDDD 预处理拒绝了 {len(bad)} 个 NIST20 SMILES")
        smiles = prepared
    embeddings = []
    for start in range(0, len(smiles), batch_size):
        chunk = smiles[start : start + batch_size]
        output = engine.seq_to_emb(chunk)
        embeddings.append(np.asarray(output, dtype=np.float32))
        if (start + len(chunk)) % 5000 < batch_size:
            print(f"CDDD 编码进度：{min(start + len(chunk), len(smiles)):,}/{len(smiles):,}", flush=True)
    result = np.concatenate(embeddings, axis=0)
    if result.shape != (len(smiles), 512):
        raise ValueError(f"CDDD 应输出 (N, 512)，实际为 {result.shape}")
    return result


def smiles_fingerprints(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_BITS)
    matrix = np.zeros((len(smiles), FINGERPRINT_BITS), dtype=np.float32)
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            raise ValueError(f"训练 SMILES 无法解析：{value}")
        bit_vector = generator.GetFingerprint(molecule)
        DataStructs.ConvertToNumpyArray(bit_vector, matrix[index])
        if (index + 1) % 5000 == 0 or index + 1 == len(smiles):
            print(
                f"训练准备进度：Morgan 指纹 {index + 1:,}/{len(smiles):,}",
                flush=True,
            )
    return matrix


def build_vocab(smiles: list[str]) -> dict[str, int]:
    tokens = set()
    for value in smiles:
        tokens.update(tokenize_smiles(value))
    ordered = list(SPECIAL_TOKENS) + sorted(tokens.difference(SPECIAL_TOKENS))
    return {token: index for index, token in enumerate(ordered)}


def encode_smiles(smiles: str, vocab: dict[str, int]) -> list[int]:
    unknown = vocab["<unk>"]
    return [vocab["<bos>"]] + [vocab.get(token, unknown) for token in tokenize_smiles(smiles)] + [vocab["<eos>"]]


def make_training_features(
    method: str,
    pair_dir: Path,
    cddd_model_dir: Path | None,
    *,
    cache_dir: Path,
    data_signature: dict[str, Any],
    mist_checkpoint_dir: Path,
):
    splits = {}
    mist_metadata = {}
    skipped = {}
    for split in ("train", "validation"):
        input_path = pair_dir / f"{split}_inputs.jsonl"
        labels_path = pair_dir / f"{split}_labels.jsonl"
        feature_path = cache_dir / "spectrum_fingerprints" / f"{split}_{pair_dir.name}.npy"
        matrix, meta = ensure_mist_fingerprint_cache(
            input_path, mist_checkpoint_dir, feature_path,
        )
        rows = list(read_jsonl(input_path))
        labels = list(read_jsonl(labels_path))
        if len(rows) != len(labels) or len(rows) != len(meta.get("sample_ids", [])):
            raise ValueError(f"{split} MIST input, target labels, and fingerprint rows are misaligned")
        if [row["sample_id"] for row in rows] != [row["sample_id"] for row in labels]:
            raise ValueError(f"{split} spectrum and reference sample_id order differs")
        if [row["sample_id"] for row in rows] != meta.get("sample_ids"):
            raise ValueError(f"{split} MIST fingerprint cache sample IDs are misaligned")
        paired = []
        for index, (spectrum, target) in enumerate(zip(rows, labels)):
            if meta["statuses"][index] != "ok":
                continue
            item = dict(target)
            item["formula"] = spectrum["formula"]
            item["fingerprint"] = np.asarray(matrix[index], dtype=np.float32)
            paired.append(item)
        if not paired:
            raise RuntimeError(f"No usable {split} paired spectra after MIST feature export")
        splits[split] = paired
        skipped[split] = len(rows) - len(paired)
        mist_metadata[split] = {
            "path": str(feature_path.resolve()),
            "checkpoint": meta.get("checkpoint"),
            "input": meta.get("input"),
            "statuses": {status: meta["statuses"].count(status) for status in sorted(set(meta["statuses"]))},
        }

    for metadata in mist_metadata.values():
        metadata["checkpoint"]["sha256"] = data_signature["official_mist_checkpoint"]["sha256"]

    vocab = None
    if method != "MIST+Neuraldecipher":
        vocab = build_vocab([row["smiles"] for row in splits["train"]])
    cddd_engine = None
    if method == "MIST+Neuraldecipher":
        cddd_engine, backend_name = load_cddd_backend(cddd_model_dir)
        print(f"CDDD runtime：{backend_name}", flush=True)
        unique_smiles = list(dict.fromkeys(
            row["smiles"] for split in ("train", "validation") for row in splits[split]
        ))
        embeddings = cddd_embeddings(cddd_engine, unique_smiles, backend_name=backend_name)
        embedding_by_smiles = dict(zip(unique_smiles, embeddings))
    else:
        embedding_by_smiles = None

    features = {}
    for split in ("train", "validation"):
        part = []
        for row in splits[split]:
            item = dict(row)
            if embedding_by_smiles is not None:
                item["cddd"] = embedding_by_smiles[row["smiles"]]
            if vocab is not None:
                item["tokens"] = encode_smiles(row["smiles"], vocab)
            if method == "MIST+MSNovelist":
                item["formula_vector"] = formula_vector(row["formula"])
            part.append(item)
        features[split] = part
        print(
            f"{split}: decoder 配对样本 {len(part):,}，MIST 不支持/失败 {skipped[split]:,}；"
            f"指纹来源={mist_metadata[split]['path']}",
            flush=True,
        )
    return features, vocab, cddd_engine, mist_metadata, skipped


def collate_batch(method: str, vocab: dict[str, int] | None, torch):
    pad_id = vocab["<pad>"] if vocab else 0

    def collate(items):
        if method == "MIST+Neuraldecipher":
            x = torch.from_numpy(np.stack([item["fingerprint"] for item in items]))
            y = torch.from_numpy(np.stack([item["cddd"] for item in items]))
            return x, y
        lengths = [len(item["tokens"]) for item in items]
        tokens = torch.full((len(items), max(lengths)), pad_id, dtype=torch.long)
        for index, item in enumerate(items):
            tokens[index, : lengths[index]] = torch.tensor(item["tokens"], dtype=torch.long)
        if method == "MIST+MolForge":
            pad_bit = FINGERPRINT_BITS
            # Match inference: MolForge receives the indices of MIST output
            # probabilities >= 0.5, not every nonzero sigmoid probability.
            bit_lists = [
                np.flatnonzero(item["fingerprint"] >= 0.5).astype(np.int64)
                for item in items
            ]
            width = max(1, max(len(value) for value in bit_lists))
            bits = torch.full((len(items), width), pad_bit, dtype=torch.long)
            for index, bit_list in enumerate(bit_lists):
                if len(bit_list):
                    bits[index, : len(bit_list)] = torch.from_numpy(bit_list)
                else:
                    bits[index, 0] = FINGERPRINT_BITS + 1
            return bits, tokens
        fingerprint = torch.from_numpy(np.stack([item["fingerprint"] for item in items]))
        formula = torch.from_numpy(np.stack([item["formula_vector"] for item in items]))
        return fingerprint, formula, tokens

    return collate


def build_model(method: str, torch, vocab: dict[str, int] | None):
    module = model_class(method)
    if method == "MIST+Neuraldecipher":
        return module.build_model(torch, fingerprint_bits=FINGERPRINT_BITS, cddd_size=512)
    if method == "MIST+MSNovelist":
        return module.build_model(
            torch, vocab_size=len(vocab), fingerprint_bits=FINGERPRINT_BITS,
            formula_size=FORMULA_SIZE,
        )
    return module.build_model(torch, vocab_size=len(vocab), fingerprint_bits=FINGERPRINT_BITS)


def masked_token_loss(torch, logits, tokens):
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        tokens[:, 1:].reshape(-1),
        ignore_index=0,
    )


def save_torch_checkpoint(torch, path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def checkpoint_config_differences(
    saved: Any,
    current: dict[str, Any],
    *,
    runtime_fields: set[str],
) -> tuple[dict[str, tuple[Any, Any]], dict[str, tuple[Any, Any]]]:
    if not isinstance(saved, dict):
        return {"training_config": (saved, current)}, {}
    keys = set(saved) | set(current)
    changed = {
        key: (saved.get(key), current.get(key))
        for key in sorted(keys)
        if key not in runtime_fields and saved.get(key) != current.get(key)
    }
    runtime_changed = {
        key: (saved.get(key), current.get(key))
        for key in sorted(keys)
        if key in runtime_fields and saved.get(key) != current.get(key)
    }
    return changed, runtime_changed


def capture_rng_state(torch) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(torch, state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(
        state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8)
    )
    cuda_states = state.get("torch_cuda", [])
    if torch.cuda.is_available() and len(cuda_states) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([
            rng_state.detach().to(device="cpu", dtype=torch.uint8)
            for rng_state in cuda_states
        ])
    elif cuda_states and torch.cuda.is_available():
        print(
            "續訓 GPU 數量與 checkpoint 不同；保留模型/optimizer 狀態，"
            "但 CUDA 隨機數狀態重新初始化。",
            flush=True,
        )


def train_model(args, method: str) -> Path:
    import torch
    from torch.utils.data import DataLoader

    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visible_gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    data_signature = decoder_data_signature(args)
    pair_dir = load_paired_spectra(args, args.data_cache_dir, data_signature)
    features, vocab, cddd_engine, mist_metadata, skipped = make_training_features(
        method, pair_dir, args.cddd_model_dir,
        cache_dir=args.data_cache_dir,
        data_signature=data_signature,
        mist_checkpoint_dir=args.mist_checkpoint_dir,
    )
    if cddd_engine is not None and hasattr(cddd_engine, "close"):
        cddd_engine.close()
    module = model_class(method)
    model = build_model(method, torch, vocab).to(device)
    if visible_gpu_count > 1:
        # CUDA_VISIBLE_DEVICES is set by the server launcher. DataParallel
        # distributes each decoder's supervised training batch across all
        # selected GPUs; device IDs here are the remapped visible IDs 0..N-1.
        model = torch.nn.DataParallel(
            model,
            device_ids=list(range(visible_gpu_count)),
        )
        print(
            f"{method} 训练使用 {visible_gpu_count} 张可见 GPU，"
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}",
            flush=True,
        )
    elif visible_gpu_count == 1:
        print(
            f"{method} 训练使用 GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '0')}",
            flush=True,
        )
    else:
        print(f"{method} 未检测到 GPU，使用 CPU。", flush=True)
    spec = METHODS[method]
    batch_size = args.batch_size or spec["batch_size"]
    epochs = args.epochs or spec["epochs"]
    workers = max(0, args.num_workers)
    loaders = {
        split: DataLoader(
            features[split], batch_size=batch_size,
            shuffle=(split == "train"), num_workers=workers,
            collate_fn=collate_batch(method, vocab, torch),
            pin_memory=device.type == "cuda",
            drop_last=(split == "train" and method == "MIST+Neuraldecipher"),
        )
        for split in ("train", "validation")
    }
    learning_rate = args.learning_rate or (1e-4 if method == "MIST+Neuraldecipher" else 5e-4 if method == "MIST+MolForge" else 1e-3)
    weight_decay = 5e-4 if method == "MIST+Neuraldecipher" else 0.0
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = None
    if method == "MIST+Neuraldecipher":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.7, patience=10,
        )

    run_dir = args.run_dir / spec["slug"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.ckpt"
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    patience = args.patience or spec["patience"]
    start_epoch = 0
    stopped_early = False
    training_config = {
        "adapter_version": ADAPTER_VERSION,
        "method": method,
        "seed": seed,
        "epochs": epochs,
        "fingerprint_bits": FINGERPRINT_BITS,
        "formula_size": FORMULA_SIZE,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "patience": patience,
        "data_signature": data_signature,
        "code_source": git_source_state(),
        "paired_spectra": str(pair_dir.resolve()),
        "mist_features": mist_metadata,
        "skipped_mist_spectra": skipped,
        "model_source": file_signature(spec["model_path"]),
        "model_source_sha256": sha256_file(spec["model_path"]),
        "cddd_model_dir": str(args.cddd_model_dir.resolve()) if args.cddd_model_dir else None,
        "data_parallel_gpu_count": visible_gpu_count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "num_workers": workers,
    }
    runtime_config = {
        "data_parallel_gpu_count": visible_gpu_count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "num_workers": workers,
    }

    def core_model():
        return model.module if isinstance(model, torch.nn.DataParallel) else model

    def checkpoint_matches(checkpoint: dict[str, Any], *, allow_legacy: bool = False):
        if (
            checkpoint.get("method") != method
            or checkpoint.get("seed") != seed
            or checkpoint.get("vocab") != vocab
            or not isinstance(checkpoint.get("model_state"), dict)
        ):
            return False, "method/seed/vocab/model_state 不匹配", {}
        saved_config = checkpoint.get("training_config")
        if saved_config is None and allow_legacy:
            old_config = checkpoint.get("config", {})
            legacy_matches = (
                checkpoint.get("adapter_version") == 1
                and old_config.get("fingerprint_bits") == FINGERPRINT_BITS
                and old_config.get("formula_size") == FORMULA_SIZE
                and old_config.get("dataset")
                == "NIST20 train split; validation used only for selection"
            )
            return legacy_matches, "旧版 best checkpoint" if legacy_matches else "旧版 best 配置不兼容", {}
        if checkpoint.get("adapter_version") != ADAPTER_VERSION:
            return False, "adapter_version 不匹配", {}
        comparable = dict(training_config)
        comparable["epochs"] = epochs
        saved = dict(saved_config or {})
        saved.setdefault("epochs", comparable["epochs"])
        # Extending/reducing the requested horizon and changing worker/GPU
        # topology do not alter the learned architecture or data protocol.
        runtime_fields = {
            "epochs", "patience", "data_parallel_gpu_count",
            "cuda_visible_devices", "num_workers",
        }
        changed, runtime_changed = checkpoint_config_differences(
            saved, comparable, runtime_fields=runtime_fields,
        )
        if changed:
            return False, "训练配置不匹配：" + ", ".join(
                f"{key} checkpoint={old!r}, current={new!r}"
                for key, (old, new) in changed.items()
            ), runtime_changed
        return True, "", runtime_changed

    if not args.force_retrain and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        matches, reason, runtime_changed = checkpoint_matches(checkpoint)
        if not matches:
            raise RuntimeError(
                f"发现 MIST decoder 续训 checkpoint，但不能安全恢复：{last_path}；{reason}。"
                "确认要从头训练时使用 --force-retrain。"
            )
        core_model().load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and checkpoint.get("scheduler_state") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint.get("completed_epochs", 0))
        best_loss = float(checkpoint.get("best_validation_loss", float("inf")))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        stopped_early = bool(checkpoint.get("stopped_early", False))
        if checkpoint.get("rng_state"):
            restore_rng_state(torch, checkpoint["rng_state"])
        print(
            f"从 MIST decoder checkpoint 续训：epoch {start_epoch}/{epochs}，{last_path}",
            flush=True,
        )
        if runtime_changed:
            print(
                "续训时运行配置变化（允许继续）："
                + ", ".join(
                    f"{key}: checkpoint={old!r}, current={new!r}"
                    for key, (old, new) in runtime_changed.items()
                ),
                flush=True,
            )
        # A crash between writing best.pt and last.ckpt can leave a newer best
        # model than the rolling training checkpoint. Keep its validation
        # score as the selection threshold while resuming from last.ckpt.
        if best_path.is_file():
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            best_matches, _, _ = checkpoint_matches(best_checkpoint)
            if best_matches and int(best_checkpoint.get("epoch", 0)) > best_epoch:
                best_loss = float(best_checkpoint["validation_loss"])
                best_epoch = int(best_checkpoint["epoch"])
    elif not args.force_retrain and best_path.is_file():
        # The previous adapter saved only best model weights. Reuse those
        # weights and continue after their best epoch; the old optimizer state
        # is unavailable, so the optimizer/scheduler start fresh once.
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        matches, reason, _ = checkpoint_matches(checkpoint, allow_legacy=True)
        if matches:
            core_model().load_state_dict(checkpoint["model_state"])
            start_epoch = int(checkpoint.get("epoch", 0))
            best_loss = float(checkpoint.get("validation_loss", float("inf")))
            best_epoch = start_epoch
            print(
                f"从旧版最佳权重接续：epoch {start_epoch}/{epochs}；"
                "旧 checkpoint 没有 optimizer 状态，本次只重置 optimizer/scheduler。",
                flush=True,
            )
        else:
            print(f"不复用旧 best.pt（{reason}），按当前配置初始化训练。", flush=True)

    if stopped_early:
        print(
            f"MIST decoder 训练已在 epoch {start_epoch} 按 validation patience 提前停止；"
            "复用现有最佳 checkpoint。",
            flush=True,
        )
    completed_epochs = start_epoch
    if not stopped_early and completed_epochs < epochs:
        print(
            f"{method} 训练进度：{completed_epochs}/{epochs} epochs，训练中",
            flush=True,
        )
    for epoch in range(start_epoch, epochs):
        if stopped_early:
            break
        model.train()
        train_sum = 0.0
        train_batches = 0
        for batch in loaders["train"]:
            batch = tuple(value.to(device, non_blocking=True) for value in batch)
            optimizer.zero_grad(set_to_none=True)
            if method == "MIST+Neuraldecipher":
                prediction = model(batch[0])
                loss = module.log_cosh_loss(torch, prediction, batch[1])
            elif method == "MIST+MolForge":
                logits = model(batch[0], batch[1])
                loss = masked_token_loss(torch, logits, batch[1])
            else:
                logits = model(batch[0], batch[1], batch[2])
                loss = masked_token_loss(torch, logits, batch[2])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{method} seed {seed} epoch {epoch + 1} loss 非有限")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_sum += float(loss.detach().cpu())
            train_batches += 1

        model.eval()
        validation_sum = 0.0
        validation_batches = 0
        # DataParallel runs replicas in worker threads. Inference mode is
        # thread-local, so an LSTM replica can receive inference tensors but
        # flatten its cuDNN weights outside that mode. no_grad avoids this.
        with torch.no_grad():
            for batch in loaders["validation"]:
                batch = tuple(value.to(device, non_blocking=True) for value in batch)
                if method == "MIST+Neuraldecipher":
                    loss = module.log_cosh_loss(torch, model(batch[0]), batch[1])
                elif method == "MIST+MolForge":
                    loss = masked_token_loss(torch, model(batch[0], batch[1]), batch[1])
                else:
                    loss = masked_token_loss(torch, model(batch[0], batch[1], batch[2]), batch[2])
                validation_sum += float(loss.cpu())
                validation_batches += 1
        train_loss = train_sum / max(train_batches, 1)
        validation_loss = validation_sum / max(validation_batches, 1)
        if scheduler:
            scheduler.step(validation_loss)
        print(
            f"{method} seed {seed} epoch {epoch + 1}/{epochs}: "
            f"train={train_loss:.5f} validation={validation_loss:.5f}",
            flush=True,
        )
        improved = validation_loss < best_loss
        if improved:
            best_loss = validation_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            save_torch_checkpoint(torch, best_path, {
                "adapter_version": ADAPTER_VERSION,
                "method": method,
                "seed": seed,
                "epoch": epoch + 1,
                "validation_loss": validation_loss,
                "vocab": vocab,
                "model_state": core_model().state_dict(),
                "training_config": training_config,
                "config": {
                    "fingerprint_bits": FINGERPRINT_BITS,
                    "formula_size": FORMULA_SIZE,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "dataset": "NIST20 train split; validation used only for selection",
                    "data_parallel_gpu_count": visible_gpu_count,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "cddd_model_dir": str(args.cddd_model_dir) if args.cddd_model_dir else None,
                },
            })
        else:
            epochs_without_improvement += 1
        stopped_early = epochs_without_improvement >= patience
        save_torch_checkpoint(torch, last_path, {
            "adapter_version": ADAPTER_VERSION,
            "method": method,
            "seed": seed,
            "completed_epochs": epoch + 1,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "stopped_early": stopped_early,
            "vocab": vocab,
            "model_state": core_model().state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "training_config": training_config,
            "runtime_config": runtime_config,
            "rng_state": capture_rng_state(torch),
        })
        completed_epochs = epoch + 1
        if stopped_early:
            print(f"{method} validation {patience} epochs 未改善，提前停止。", flush=True)
            break
    completion_state = "早停完成" if stopped_early else (
        "训练上限完成" if completed_epochs >= epochs else "训练中断"
    )
    print(
        f"{method} 训练进度：{completed_epochs}/{epochs} epochs，{completion_state}",
        flush=True,
    )
    if not best_path.is_file():
        raise RuntimeError(f"{method} 未保存 checkpoint：{best_path}")
    if last_path.is_file() and start_epoch >= epochs:
        print(f"{method} 已训练至 {start_epoch}/{epochs} epochs，跳过重复训练。", flush=True)
    print(
        f"{method} 最佳 checkpoint：{best_path} "
        f"(epoch={best_epoch}, validation loss={best_loss:.5f})",
        flush=True,
    )
    return best_path


def cache_metadata_path(matrix_path: Path) -> Path:
    return matrix_path.with_suffix(".meta.json")


def ensure_mist_fingerprint_cache(input_path: Path, checkpoint_dir: Path, output_path: Path):
    import frigid

    frigid.prepare_assets(full=False, mist_only=True)
    mist_path = checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"
    expected = {
        "path": str(input_path.resolve()),
        "size": input_path.stat().st_size,
        "mtime_ns": input_path.stat().st_mtime_ns,
    }
    checkpoint = {
        "path": str(mist_path.resolve()),
        "size": mist_path.stat().st_size,
        "mtime_ns": mist_path.stat().st_mtime_ns,
    }
    try:
        meta = json.loads(cache_metadata_path(output_path).read_text(encoding="utf-8"))
        matrix = np.load(output_path, mmap_mode="r")
        valid = (
            meta.get("input") == expected
            and meta.get("checkpoint") == checkpoint
            and meta.get("fingerprint") == "Morgan radius=2 bits=4096 probabilities"
            and matrix.shape == (len(meta.get("sample_ids", [])), FINGERPRINT_BITS)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        valid = False
    if not valid:
        print("缓存缺失或来源已变化，按单谱图 batch 重新计算 MIST 指纹。", flush=True)
        frigid.export_mist_fingerprints(input_path, output_path, checkpoint_dir)
    return np.load(output_path, mmap_mode="r"), json.loads(
        cache_metadata_path(output_path).read_text(encoding="utf-8")
    )


def canonical_valid_smiles(value: str, *, formula: str | None = None) -> str | None:
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors

    # Invalid beam-search outputs are expected; suppress RDKit's native stderr
    # parser diagnostics for each candidate while still filtering them below.
    if os.environ.get("MS2MOL_FULL_LOG") == "1":
        molecule = Chem.MolFromSmiles(value)
    else:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(value)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    if formula and rdMolDescriptors.CalcMolFormula(molecule) != formula:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _valid_sequence_candidates(candidates, top_k: int, *, formula: str | None = None):
    unique = []
    seen = set()
    for value in candidates:
        if not isinstance(value, str):
            continue
        smiles = canonical_valid_smiles(value, formula=formula)
        if smiles and smiles not in seen:
            seen.add(smiles)
            unique.append(smiles)
        if len(unique) >= top_k:
            break
    return unique


def transformer_beam_search(model, torch, bit_ids, vocab, *, beam_width: int, max_length: int, top_k: int):
    """Autoregressive MolForge beam search over encoder active-bit indices."""
    reverse_vocab = {index: token for token, index in vocab.items()}
    bos, eos = vocab["<bos>"], vocab["<eos>"]
    device = bit_ids.device
    source = bit_ids.unsqueeze(0)
    with torch.inference_mode():
        memory, source_mask = model.encode_bits(source)
        beams = [([bos], 0.0, False)]
        for _ in range(max_length):
            active = [beam for beam in beams if not beam[2]]
            if not active:
                break
            lengths = torch.tensor(
                [len(beam[0]) for beam in active], dtype=torch.long, device=device,
            )
            max_prefix_length = int(lengths.max().item())
            sequences = torch.full(
                (len(active), max_prefix_length), vocab["<pad>"],
                dtype=torch.long, device=device,
            )
            for index, (sequence, _score, _finished) in enumerate(active):
                sequences[index, :len(sequence)] = torch.tensor(
                    sequence, dtype=torch.long, device=device,
                )
            expanded_memory = memory.expand(len(active), -1, -1)
            expanded_mask = source_mask.expand(len(active), -1)
            all_logits = model.decode(expanded_memory, expanded_mask, sequences)
            logits = all_logits[
                torch.arange(len(active), device=device), lengths - 1,
            ]
            log_probs = torch.log_softmax(logits, dim=-1)
            candidates = [beam for beam in beams if beam[2]]
            for index, (sequence, score, _finished) in enumerate(active):
                next_scores, next_tokens = torch.topk(log_probs[index], k=min(beam_width, log_probs.shape[-1]))
                for delta, token in zip(next_scores.tolist(), next_tokens.tolist()):
                    candidates.append((sequence + [token], score + float(delta), token == eos))
            candidates.sort(key=lambda item: item[1], reverse=True)
            beams = candidates[:beam_width]
            if all(beam[2] for beam in beams):
                break
        decoded = []
        for sequence, _score, _finished in beams:
            tokens = []
            for token_id in sequence[1:]:
                if token_id == eos:
                    break
                tokens.append(reverse_vocab.get(token_id, ""))
            decoded.append("".join(tokens))
    return _valid_sequence_candidates(decoded, top_k)


def lstm_beam_search(model, torch, fingerprint, formula_vector_value, formula, vocab, *, beam_width: int, max_length: int, top_k: int):
    """Formula-conditioned MSNovelist beam search with cumulative log likelihood."""
    reverse_vocab = {index: token for token, index in vocab.items()}
    bos, eos = vocab["<bos>"], vocab["<eos>"]
    device = fingerprint.device
    with torch.inference_mode():
        formula_tensor = torch.from_numpy(formula_vector_value).unsqueeze(0).to(device)
        context = model.encode(fingerprint.unsqueeze(0), formula_tensor)
        state0 = model.initial_state(context)
        beams = [([bos], 0.0, state0[0], state0[1], False)]
        for _ in range(max_length):
            active = [beam for beam in beams if not beam[4]]
            if not active:
                break
            tokens = torch.tensor([beam[0][-1] for beam in active], dtype=torch.long, device=device).unsqueeze(1)
            hidden = torch.cat([beam[2] for beam in active], dim=1)
            cell = torch.cat([beam[3] for beam in active], dim=1)
            logits, (next_hidden, next_cell) = model.decode_step(tokens, (hidden, cell))
            log_probs = torch.log_softmax(logits, dim=-1)
            candidates = [beam for beam in beams if beam[4]]
            for parent, beam in enumerate(active):
                next_scores, next_tokens = torch.topk(log_probs[parent], k=min(beam_width, log_probs.shape[-1]))
                for delta, token in zip(next_scores.tolist(), next_tokens.tolist()):
                    candidates.append((
                        beam[0] + [token], beam[1] + float(delta),
                        next_hidden[:, parent : parent + 1],
                        next_cell[:, parent : parent + 1], token == eos,
                    ))
            candidates.sort(key=lambda item: item[1], reverse=True)
            beams = candidates[:beam_width]
            if all(beam[4] for beam in beams):
                break
        decoded = []
        for sequence, _score, _hidden, _cell, _finished in beams:
            tokens = []
            for token_id in sequence[1:]:
                if token_id == eos:
                    break
                tokens.append(reverse_vocab.get(token_id, ""))
            decoded.append("".join(tokens))
    return _valid_sequence_candidates(decoded, top_k, formula=formula)


def lstm_beam_search_batch(
    model, torch, fingerprints: np.ndarray, formula_vectors: np.ndarray,
    formulas: list[str], vocab: dict[str, int], *, beam_width: int,
    max_length: int, top_k: int,
) -> list[list[str]]:
    """Run equivalent formula-guided beam searches for a batch of spectra."""
    reverse_vocab = {index: token for token, index in vocab.items()}
    bos, eos, pad = vocab["<bos>"], vocab["<eos>"], vocab["<pad>"]
    device = next(model.parameters()).device
    batch_size = len(formulas)
    if batch_size == 0:
        return []

    fingerprint_tensor = torch.from_numpy(fingerprints).to(device)
    formula_tensor = torch.from_numpy(formula_vectors).to(device)
    with torch.inference_mode():
        context = model.encode(fingerprint_tensor, formula_tensor)
        initial_hidden, initial_cell = model.initial_state(context)
        layers, _, hidden_size = initial_hidden.shape
        hidden = initial_hidden.unsqueeze(2).expand(
            layers, batch_size, beam_width, hidden_size,
        ).reshape(layers, batch_size * beam_width, hidden_size).contiguous()
        cell = initial_cell.unsqueeze(2).expand(
            layers, batch_size, beam_width, hidden_size,
        ).reshape(layers, batch_size * beam_width, hidden_size).contiguous()

        sequences = torch.full(
            (batch_size, beam_width, max_length + 1), pad,
            dtype=torch.long, device=device,
        )
        sequences[:, :, 0] = bos
        beam_scores = torch.full(
            (batch_size, beam_width), float("-inf"), dtype=torch.float32, device=device,
        )
        beam_scores[:, 0] = 0.0
        finished = torch.zeros((batch_size, beam_width), dtype=torch.bool, device=device)

        for step in range(max_length):
            input_tokens = sequences[:, :, step].reshape(batch_size * beam_width, 1)
            logits, (next_hidden, next_cell) = model.decode_step(
                input_tokens, (hidden, cell),
            )
            vocab_size = logits.shape[-1]
            log_probs = torch.log_softmax(
                logits.reshape(batch_size, beam_width, vocab_size), dim=-1,
            )
            # A finished beam remains a candidate with its existing score.
            log_probs = log_probs.masked_fill(finished.unsqueeze(-1), float("-inf"))
            eos_scores = log_probs[:, :, eos]
            log_probs[:, :, eos] = torch.where(
                finished, torch.zeros_like(eos_scores), eos_scores,
            )

            candidate_scores = beam_scores.unsqueeze(-1) + log_probs
            beam_scores, flat_indices = torch.topk(
                candidate_scores.reshape(batch_size, beam_width * vocab_size),
                k=beam_width, dim=1,
            )
            parents = torch.div(flat_indices, vocab_size, rounding_mode="floor")
            next_tokens = flat_indices.remainder(vocab_size)

            sequence_indices = parents.unsqueeze(-1).expand(
                batch_size, beam_width, max_length + 1,
            )
            sequences = torch.gather(sequences, 1, sequence_indices)
            sequences[:, :, step + 1] = next_tokens
            finished = torch.gather(finished, 1, parents) | next_tokens.eq(eos)

            parent_offsets = (
                torch.arange(batch_size, device=device).unsqueeze(1) * beam_width
            )
            flat_parents = (parents + parent_offsets).reshape(-1)
            hidden = next_hidden.index_select(1, flat_parents).contiguous()
            cell = next_cell.index_select(1, flat_parents).contiguous()
            if bool(finished.all()):
                break

        decoded_sequences = sequences.detach().cpu().tolist()

    results = []
    for sample_sequences, formula in zip(decoded_sequences, formulas):
        decoded = []
        for sequence in sample_sequences:
            tokens = []
            for token_id in sequence[1:]:
                if token_id == eos:
                    break
                if token_id != pad:
                    tokens.append(reverse_vocab.get(token_id, ""))
            decoded.append("".join(tokens))
        results.append(_valid_sequence_candidates(decoded, top_k, formula=formula))
    return results


@contextmanager
def inference_output_lock(output_path: Path):
    """Prevent two runs from decoding into the same output at once."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output_path.with_name(output_path.name + ".lock")
    handle = lock_path.open("a+")
    locked = False
    try:
        if os.name == "posix":
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"检测到同一预测文件已有推理进程运行：{output_path}"
                ) from exc
            locked = True
        yield
    finally:
        if locked:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def path_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def load_partial_prediction_count(
    partial_path: Path,
    metadata_path: Path,
    expected_metadata: dict[str, Any],
    input_rows: list[dict[str, Any]],
) -> int:
    """Validate a resumable JSONL prefix and truncate a torn final write."""
    try:
        metadata_matches = json.loads(metadata_path.read_text(encoding="utf-8")) == expected_metadata
    except (OSError, ValueError, json.JSONDecodeError):
        metadata_matches = False

    if not metadata_matches:
        partial_path.write_bytes(b"")
        temporary = metadata_path.with_name(metadata_path.name + ".tmp")
        temporary.write_text(
            json.dumps(expected_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(metadata_path)
        return 0
    if not partial_path.is_file():
        partial_path.touch()
        return 0

    completed = 0
    invalid_prefix = False
    with partial_path.open("r+b") as source:
        while True:
            line_start = source.tell()
            line = source.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                source.truncate(line_start)
                break
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                invalid_prefix = True
                break
            if (
                completed >= len(input_rows)
                or not isinstance(row, dict)
                or row.get("sample_id") != input_rows[completed].get("sample_id")
                or not isinstance(row.get("candidates"), list)
            ):
                invalid_prefix = True
                break
            completed += 1
        if invalid_prefix:
            source.seek(0)
            source.truncate()
            completed = 0
    return completed


def append_prediction_batch(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
        target.flush()
        os.fsync(target.fileno())


def infer_msnovelist_batched(
    args,
    torch,
    input_path: Path,
    output_path: Path,
    matrix: np.ndarray,
    meta: dict[str, Any],
    input_rows: list[dict[str, Any]],
    checkpoint_path: Path,
    model,
    vocab: dict[str, int],
) -> Path:
    method = "MIST+MSNovelist"
    batch_size = args.inference_batch_size
    partial_path = output_path.with_name(output_path.name + ".partial")
    partial_meta_path = output_path.with_name(output_path.name + ".partial.meta.json")
    expected_metadata = {
        "version": 1,
        "method": method,
        "seed": args.seed,
        "top_k": args.top_k,
        "beam_width": 100,
        "max_smiles_length": args.max_smiles_length,
        "search_algorithm": "batched-global-topk-v1",
        "input": path_signature(input_path),
        "checkpoint": path_signature(checkpoint_path),
        "mist_features": path_signature(args.mist_features),
    }
    completed = load_partial_prediction_count(
        partial_path, partial_meta_path, expected_metadata, input_rows,
    )
    total = len(input_rows)
    started = time.perf_counter()
    print(
        f"{method} 开始推理：{total:,} 条谱图，续用 {completed:,} 条中间结果。",
        flush=True,
    )
    if completed == total:
        os.replace(partial_path, output_path)
        partial_meta_path.unlink(missing_ok=True)
        if not args.skip_evaluation:
            validate_predictions(input_path, output_path, top_k=args.top_k)
        return output_path

    last_reported = completed
    base_inference_seconds = meta.get("inference_seconds", [0.0] * total)
    statuses = meta.get("statuses", ["ok"] * total)
    for batch_start in range(completed, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch_rows = input_rows[batch_start:batch_end]
        candidate_lists: list[list[str]] = [[] for _ in batch_rows]
        valid_positions: list[int] = []
        formula_vectors: list[np.ndarray] = []
        formulas: list[str] = []
        for local_index, row in enumerate(batch_rows):
            if statuses[batch_start + local_index] != "ok":
                continue
            try:
                vector = formula_vector(row["formula"])
            except (KeyError, TypeError, ValueError):
                continue
            valid_positions.append(local_index)
            formula_vectors.append(vector)
            formulas.append(str(row["formula"]))

        batch_started = time.perf_counter()
        if valid_positions:
            fingerprint_batch = np.asarray(
                matrix[batch_start:batch_end], dtype=np.float32,
            )[valid_positions]
            decoded = lstm_beam_search_batch(
                model,
                torch,
                fingerprint_batch,
                np.stack(formula_vectors).astype(np.float32, copy=False),
                formulas,
                vocab,
                beam_width=100,
                max_length=args.max_smiles_length,
                top_k=args.top_k,
            )
            for local_index, candidates in zip(valid_positions, decoded):
                candidate_lists[local_index] = candidates
        elapsed_per_sample = (time.perf_counter() - batch_started) / len(batch_rows)
        prediction_batch = []
        for local_index, row in enumerate(batch_rows):
            global_index = batch_start + local_index
            previous_seconds = (
                float(base_inference_seconds[global_index])
                if global_index < len(base_inference_seconds) else 0.0
            )
            prediction_batch.append({
                "sample_id": row["sample_id"],
                "candidates": candidate_lists[local_index][:args.top_k],
                "inference_seconds": previous_seconds + elapsed_per_sample,
            })
        append_prediction_batch(partial_path, prediction_batch)
        completed = batch_end
        if completed // 500 != last_reported // 500 or completed == total:
            print(
                f"{method} 推理进度：{completed:,}/{total:,} "
                f"({100 * completed / max(total, 1):.1f}%)，"
                f"已用 {(time.perf_counter() - started) / 60:.1f} 分钟",
                flush=True,
            )
            last_reported = completed

    os.replace(partial_path, output_path)
    partial_meta_path.unlink(missing_ok=True)
    if not args.skip_evaluation:
        validate_predictions(input_path, output_path, top_k=args.top_k)
    return output_path


def infer_model(args, method: str) -> Path:
    with inference_output_lock(args.output):
        return _infer_model_locked(args, method)


def _infer_model_locked(args, method: str) -> Path:
    import torch

    input_path = args.input
    output_path = args.output
    if not input_path.is_file():
        raise FileNotFoundError(f"统一模型输入不存在：{input_path}；先运行 --prepare-data。")
    run_dir = args.run_dir / METHODS[method]["slug"] / f"seed_{args.seed}" / "best.pt"
    checkpoint_path = args.checkpoint or run_dir
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{method} checkpoint 不存在：{checkpoint_path}；先运行 --train。")

    matrix, meta = ensure_mist_fingerprint_cache(
        input_path, args.mist_checkpoint_dir, args.mist_features,
    )
    input_rows = list(read_jsonl(input_path))
    sample_ids = meta.get("sample_ids", [])
    if [row["sample_id"] for row in input_rows] != sample_ids:
        raise ValueError("MIST 指纹缓存中的 sample_id 顺序与当前输入不一致。")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("method") != method:
        raise ValueError(f"checkpoint 方法为 {checkpoint.get('method')}，当前为 {method}")
    vocab = checkpoint.get("vocab")
    model = build_model(method, torch, vocab)
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    cddd_model_dir = args.cddd_model_dir
    if cddd_model_dir is None and checkpoint.get("config", {}).get("cddd_model_dir"):
        cddd_model_dir = Path(checkpoint["config"]["cddd_model_dir"])
    cddd_engine = load_cddd_backend(cddd_model_dir)[0] if method == "MIST+Neuraldecipher" else None
    if method == "MIST+MSNovelist":
        return infer_msnovelist_batched(
            args,
            torch,
            input_path,
            output_path,
            matrix,
            meta,
            input_rows,
            checkpoint_path,
            model,
            vocab,
        )
    predictions = []
    started = time.perf_counter()
    print(f"{method} 开始推理：{len(input_rows):,} 条谱图。", flush=True)
    for index, row in enumerate(input_rows):
        sample_started = time.perf_counter()
        if meta["statuses"][index] != "ok":
            candidates = []
        elif method == "MIST+MolForge":
            active = np.flatnonzero(np.asarray(matrix[index]) >= 0.5).astype(np.int64)
            if len(active) == 0:
                active = np.asarray([FINGERPRINT_BITS + 1], dtype=np.int64)
            bit_ids = torch.from_numpy(active).to(device)
            candidates = transformer_beam_search(
                model, torch, bit_ids, vocab, beam_width=10,
                max_length=args.max_smiles_length, top_k=args.top_k,
            )
        else:
            fingerprint = torch.from_numpy(np.asarray(matrix[index], dtype=np.float32)).unsqueeze(0).to(device)
            with torch.inference_mode():
                latent = model(fingerprint).float().cpu().numpy()
            try:
                decoded = cddd_engine.emb_to_seq(
                    latent, beam_width=args.neuraldecipher_beam_width,
                    num_top=args.top_k,
                )
            except TypeError:
                decoded = cddd_engine.emb_to_seq(latent)
            if isinstance(decoded, str):
                decoded = [decoded]
            if decoded and isinstance(decoded[0], list):
                decoded = decoded[0]
            candidates = _valid_sequence_candidates(decoded, args.top_k)
        predictions.append({
            "sample_id": row["sample_id"],
            "candidates": candidates[: args.top_k],
            "inference_seconds": float(meta.get("inference_seconds", [0.0] * len(input_rows))[index])
            + time.perf_counter() - sample_started,
        })
        if (index + 1) % 500 == 0 or index + 1 == len(input_rows):
            print(
                f"{method} 推理进度：{index + 1:,}/{len(input_rows):,} "
                f"({100 * (index + 1) / max(1, len(input_rows)):.1f}%)，"
                f"已用 {(time.perf_counter() - started) / 60:.1f} 分钟",
                flush=True,
            )
    if cddd_engine is not None and hasattr(cddd_engine, "close"):
        cddd_engine.close()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(output_path, predictions, flush_every=1000)
    if not args.skip_evaluation:
        validate_predictions(input_path, output_path, top_k=args.top_k)
    return output_path


def run(method: str, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{method} NIST20 train/inference adapter")
    parser.add_argument("--train", action="store_true", help="在 NIST20 train split 训练 decoder")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN_ROOT / "predictions" / METHODS[method]["slug"] / f"{METHODS[method]['slug']}.jsonl")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "baselines" / METHODS[method]["slug"] / "checkpoints")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--data-cache-dir", type=Path, default=DEFAULT_DATA_CACHE_DIR)
    parser.add_argument("--train-inputs", type=Path, default=TRAIN_INPUTS)
    parser.add_argument("--validation-inputs", type=Path, default=VALIDATION_INPUTS)
    parser.add_argument("--train-references", type=Path, default=TRAIN_REFERENCES)
    parser.add_argument("--validation-references", type=Path, default=VALIDATION_REFERENCES)
    parser.add_argument("--limit-train-spectra", type=int,
                        help="仅用于隔离 pilot；不设置时使用完整第三子集 train")
    parser.add_argument("--limit-validation-spectra", type=int,
                        help="仅用于隔离 pilot；不设置时使用完整第三子集 validation")
    # Kept for compatibility with run_reproduction.py; paired spectrum data
    # above, rather than an SDF-only molecule list, defines decoder training.
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--sdf", type=Path, default=SDF_PATH)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--patience", type=int,
                        help="validation 早停耐心轮数；默认按方法分别设置")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force-retrain", action="store_true",
                        help="忽略已有续训状态，从头训练；默认自动复用/续训 checkpoint")
    parser.add_argument("--max-smiles-length", type=int, default=256)
    parser.add_argument(
        "--inference-batch-size", type=int,
        default=os.environ.get("MIST_INFERENCE_BATCH_SIZE", "128"),
        help="MSNovelist 批量解码的谱图数；beam width 固定为 100",
    )
    parser.add_argument("--neuraldecipher-beam-width", type=int, default=10)
    parser.add_argument(
        "--cddd-model-dir",
        type=Path,
        default=Path(os.environ["CDDD_MODEL_DIR"]) if os.environ.get("CDDD_MODEL_DIR") else None,
    )
    parser.add_argument("--mist-checkpoint-dir", type=Path, default=MIST_CHECKPOINT_DIR)
    parser.add_argument("--mist-features", type=Path, default=MIST_FEATURES)
    parser.add_argument("--skip-evaluation", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mist-decoder-runtime-ready", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if os.environ.get("MS2MOL_FULL_LOG") != "1":
        enable_progress_only_output()
    for value, label in ((args.top_k, "--top-k"), (args.max_smiles_length, "--max-smiles-length")):
        if value < 1:
            raise ValueError(f"{label} 必须大于零")
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("--epochs 必须大于零")
    if args.patience is not None and args.patience < 1:
        raise ValueError("--patience 必须大于零")
    if args.inference_batch_size < 1:
        raise ValueError("--inference-batch-size 必须大于零")
    for value, label in (
        (args.limit_train_spectra, "--limit-train-spectra"),
        (args.limit_validation_spectra, "--limit-validation-spectra"),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{label} 必须大于零")

    import frigid

    ready = frigid.ensure_frigid_runtime(
        full=False, ready_flag="--mist-decoder-runtime-ready"
    )
    if not ready:
        return 0
    # RDKit writes parser diagnostics directly to the native stderr file
    # descriptor, bypassing Python's progress-only stream filter. Invalid
    # beam-search candidates are expected, so keep those diagnostics silent.
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.run_dir = args.run_dir.resolve()
    args.data_cache_dir = args.data_cache_dir.resolve()
    args.train_inputs = args.train_inputs.resolve()
    args.validation_inputs = args.validation_inputs.resolve()
    args.train_references = args.train_references.resolve()
    args.validation_references = args.validation_references.resolve()
    args.mist_checkpoint_dir = args.mist_checkpoint_dir.resolve()
    args.mist_features = args.mist_features.resolve()
    if args.cddd_model_dir:
        args.cddd_model_dir = args.cddd_model_dir.resolve()
    if args.force_retrain and not args.train:
        raise ValueError("--force-retrain 必须与 --train 一起使用")
    if args.train:
        train_model(args, method)
    else:
        infer_model(args, method)
    return 0
