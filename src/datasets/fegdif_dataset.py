"""流式加载有效分子—谱图样本及稀疏候选注释。

默认保留有效但缺少注释的样本。真实候选、映射、来源子图和事件只供
监督；无候选峰不作为负例。母体无效或没有有效谱峰才跳过。
"""
from __future__ import annotations

import gzip
import hashlib
import ijson
import json
import os
import random
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset
from tqdm.auto import tqdm

from src.datasets.condition_vocab import collate_formula_features
from src.datasets.spectra_dataset import select_peaks
from src.analysis.rdkit_functions import (
    atom_element_type, formula_counts_match, mol_to_graph, molecule_formula,
    parse_formula_counts, smiles_to_mol,
)


_EDGE_MARGINAL_WORKER_ATOM_TYPES: tuple[str, ...] = ()
_EDGE_MARGINAL_WORKER_NUM_BOND_TYPES = 0
_EDGE_MARGINAL_WORKER_KEKULIZE_AROMATIC_BONDS = False


def _init_edge_marginal_worker(
    atom_types: list[str], num_bond_types: int,
    kekulize_aromatic_bonds: bool = False,
) -> None:
    global _EDGE_MARGINAL_WORKER_ATOM_TYPES, _EDGE_MARGINAL_WORKER_NUM_BOND_TYPES
    global _EDGE_MARGINAL_WORKER_KEKULIZE_AROMATIC_BONDS
    _EDGE_MARGINAL_WORKER_ATOM_TYPES = tuple(atom_types)
    _EDGE_MARGINAL_WORKER_NUM_BOND_TYPES = int(num_bond_types)
    _EDGE_MARGINAL_WORKER_KEKULIZE_AROMATIC_BONDS = bool(kekulize_aromatic_bonds)


def _count_molecule_edges(item: tuple[str, str, int]) -> tuple[np.ndarray, int]:
    """Build a parent graph in a worker process, weighted by its occurrence count."""
    smiles, formula, occurrence_count = item
    mol = smiles_to_mol(smiles)
    if mol is None:
        return np.zeros(_EDGE_MARGINAL_WORKER_NUM_BOND_TYPES, dtype=np.int64), 0
    if formula:
        if parse_formula_counts(formula) is None:
            raise ValueError(f"母体分子式无法解析: smiles={smiles!r}, formula={formula!r}")
        observed_formula = molecule_formula(mol)
        if not formula_counts_match(formula, observed_formula):
            raise ValueError(
                f"母体 SMILES/分子式不一致: smiles={smiles!r}, "
                f"record_formula={formula!r}, smiles_formula={observed_formula!r}"
            )
    if any(atom_element_type(atom) not in _EDGE_MARGINAL_WORKER_ATOM_TYPES for atom in mol.GetAtoms()):
        return np.zeros(_EDGE_MARGINAL_WORKER_NUM_BOND_TYPES, dtype=np.int64), 0
    try:
        _, adjacency = mol_to_graph(
            mol, list(_EDGE_MARGINAL_WORKER_ATOM_TYPES),
            _EDGE_MARGINAL_WORKER_NUM_BOND_TYPES,
            kekulize_aromatic_bonds=_EDGE_MARGINAL_WORKER_KEKULIZE_AROMATIC_BONDS,
        )
    except ValueError:
        return np.zeros(_EDGE_MARGINAL_WORKER_NUM_BOND_TYPES, dtype=np.int64), 0
    if isinstance(adjacency, torch.Tensor):
        adjacency = adjacency.detach().cpu().numpy()
    edge_ids = np.asarray(adjacency).argmax(axis=-1)
    upper = edge_ids[np.triu_indices(edge_ids.shape[0], k=1)]
    edge_counts = np.bincount(upper, minlength=_EDGE_MARGINAL_WORKER_NUM_BOND_TYPES)
    return edge_counts * int(occurrence_count), len(upper) * int(occurrence_count)


def _raw_spectrum_has_valid_peaks(spectrum: dict[str, Any]) -> bool:
    if spectrum.get("spectrum_type") not in (None, "MS2"):
        return False
    for peak in spectrum.get("peaks") or []:
        try:
            mz, intensity = (
                (peak["mz"], peak["intensity"])
                if isinstance(peak, dict) else peak[:2]
            )
            mz, intensity = float(mz), float(intensity)
        except (KeyError, TypeError, ValueError, OverflowError, IndexError):
            continue
        if np.isfinite(mz) and mz > 0 and np.isfinite(intensity) and intensity > 0:
            return True
    return False


def _read_ijson_value(events, first_event):
    """Build one JSON value from parser events without buffering its parent molecule."""
    _, event, value = first_event
    scalar_events = {"string", "number", "boolean", "null"}
    if event in scalar_events:
        return value
    if event == "start_map":
        root = {}
    elif event == "start_array":
        root = []
    else:
        raise ValueError(f"无法解析 JSON 事件: {event}")

    stack = [(root, None)]
    for _, event, value in events:
        if event == "map_key":
            container, _ = stack[-1]
            if not isinstance(container, dict):
                raise ValueError("JSON 数组中出现 map_key")
            stack[-1] = (container, value)
            continue

        if event in scalar_events or event in ("start_map", "start_array"):
            container, key = stack[-1]
            if event == "start_map":
                child = {}
            elif event == "start_array":
                child = []
            else:
                child = value
            if isinstance(container, list):
                container.append(child)
            else:
                if key is None:
                    raise ValueError("JSON 对象字段缺少键")
                container[key] = child
                stack[-1] = (container, None)
            if event in ("start_map", "start_array"):
                stack.append((child, None))
            continue

        if event in ("end_map", "end_array"):
            stack.pop()
            if not stack:
                return root

    raise ValueError("JSON 在对象或数组闭合前意外结束")


def _iter_json_object(path: Path):
    """Stream the key/value pairs of a top-level JSON object."""
    path = Path(path)
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as source:
        yield from ijson.kvitems(source, "", use_float=True)


def _iter_json_spectra(path: Path):
    """Yield spectra one by one so a large molecule cannot stall the cache progress."""
    opener = gzip.open if path.name.lower().endswith(".json.gz") else open
    scalar_events = {"string", "number", "boolean", "null"}
    with opener(path, "rb") as source:
        events = iter(ijson.parse(source, use_float=True))
        inchikey = None
        molecule = {}
        for prefix, event, value in events:
            if prefix == "" and event == "map_key":
                inchikey = value
                molecule = {}
                continue
            if inchikey is None:
                continue

            if event in scalar_events:
                for field in ("smiles", "formula", "inchikey"):
                    if prefix == f"{inchikey}.{field}":
                        molecule[field] = value
                        break

            spectrum_prefix = f"{inchikey}.spectra.item"
            if prefix == spectrum_prefix and event in (
                scalar_events | {"start_map", "start_array"}
            ):
                spectrum = _read_ijson_value(events, (prefix, event, value))
                if isinstance(spectrum, dict):
                    yield inchikey, molecule.copy(), spectrum
            elif prefix == inchikey and event == "end_map":
                inchikey = None
                molecule = {}


def _iter_expanded_annotation_rows(path: Path, retain_unannotated: bool):
    """Yield the same flat records consumed by FEGDiffAnnotationDataset."""
    if path.suffix.lower() == ".json" or path.name.lower().endswith(".json.gz"):
        for inchikey, molecule, spectrum in _iter_json_spectra(path):
            annotation = spectrum.get("annotation")
            if not isinstance(annotation, dict):
                annotation = {}
            if not retain_unannotated and annotation.get("status") != "ok":
                continue
            record = {
                key: value for key, value in spectrum.items()
                if key != "annotation"
            }
            record["smiles"] = record.get("smiles") or molecule.get("smiles")
            record["formula"] = record.get("formula") or molecule.get("formula")
            record["inchikey"] = record.get("inchikey") or molecule.get("inchikey") or inchikey
            record["sample_id"] = record.get("sample_id") or record.get("spectrum_index")
            yield {**annotation, "original_record": record}
        return

    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"注释 JSONL 第 {line_number} 行无法解析: {path}") from exc
            if row.get("original_record") and (
                retain_unannotated or row.get("status") == "ok"
            ):
                yield row


def prepare_annotation_rank_shards(
    annotation_path: str | Path,
    num_shards: int,
    retain_unannotated: bool,
    description: str,
    log: bool = True,
) -> tuple[Path, ...]:
    """Materialize reusable, independently readable annotation shards once."""
    num_shards = int(num_shards)
    if num_shards < 1:
        raise ValueError("训练注释分片数必须至少为 1")
    source = Path(annotation_path).resolve()
    source_stat = source.stat()
    signature = {
        "schema_version": 1,
        "source_path": str(source),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "num_shards": int(num_shards),
        "retain_unannotated": bool(retain_unannotated),
    }
    encoded_signature = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded_signature.encode("utf-8")).hexdigest()[:16]
    cache_dir = source.parent / ".training_shards" / f"{source.name}.{digest}"
    manifest_path = cache_dir / "manifest.json"
    shard_paths = tuple(cache_dir / f"part-{index:05d}.jsonl.gz" for index in range(num_shards))

    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        outputs = manifest.get("outputs", []) if isinstance(manifest, dict) else []
        valid = isinstance(manifest, dict) and manifest.get("signature") == signature
        valid = valid and isinstance(outputs, list) and len(outputs) == num_shards
        for path, record in zip(shard_paths, outputs):
            if not isinstance(record, dict):
                valid = False
                break
            valid = valid and path.is_file() and path.stat().st_size == record.get("size")
        if valid:
            if log:
                print(f"复用训练注释分片缓存: {cache_dir}", flush=True)
            return shard_paths
    except (OSError, ValueError, TypeError, AttributeError):
        pass

    # GPU count / loader worker changes alter the desired shard count. Reuse a
    # valid cache for the same source and repartition its JSONL records instead
    # of parsing and expanding the large annotation source again.
    cache_root = cache_dir.parent
    source_signature = {
        key: value for key, value in signature.items() if key != "num_shards"
    }
    compatible_caches = []
    if cache_root.is_dir():
        for candidate_dir in cache_root.glob(f"{source.name}.*"):
            if candidate_dir == cache_dir or not candidate_dir.is_dir():
                continue
            candidate_manifest_path = candidate_dir / "manifest.json"
            try:
                with candidate_manifest_path.open("r", encoding="utf-8") as stream:
                    candidate_manifest = json.load(stream)
                candidate_signature = candidate_manifest.get("signature", {})
                outputs = candidate_manifest.get("outputs", [])
                old_shard_count = int(candidate_signature.get("num_shards", 0))
                if (any(candidate_signature.get(key) != value
                        for key, value in source_signature.items())
                        or old_shard_count < 1 or old_shard_count == num_shards
                        or not isinstance(outputs, list)
                        or len(outputs) != old_shard_count):
                    continue
                old_paths = tuple(
                    candidate_dir / f"part-{index:05d}.jsonl.gz"
                    for index in range(old_shard_count)
                )
                valid = True
                for old_path, output in zip(old_paths, outputs):
                    if (not isinstance(output, dict) or not old_path.is_file()
                            or old_path.stat().st_size != output.get("size")):
                        valid = False
                        break
                if valid:
                    compatible_caches.append((old_shard_count, candidate_dir, old_paths))
            except (OSError, ValueError, TypeError, AttributeError):
                continue

    if compatible_caches:
        _, old_cache_dir, old_shard_paths = max(compatible_caches, key=lambda item: item[0])
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.unlink(missing_ok=True)
        temporary_paths = tuple(
            cache_dir / f".part-{index:05d}.{os.getpid()}.tmp"
            for index in range(num_shards)
        )
        try:
            with ExitStack() as stack:
                writers = [
                    stack.enter_context(gzip.open(path, "wb", compresslevel=1))
                    for path in temporary_paths
                ]
                record_count = 0
                for old_path in old_shard_paths:
                    with gzip.open(old_path, "rb") as reader:
                        for line in tqdm(
                            reader,
                            desc=f"Repartitioning cached shards ({description})",
                            unit="spectrum",
                            dynamic_ncols=True,
                            disable=not log,
                        ):
                            writers[record_count % num_shards].write(line)
                            record_count += 1

            output_records = []
            for temporary, path in zip(temporary_paths, shard_paths):
                with temporary.open("rb+") as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
                output_records.append({"name": path.name, "size": path.stat().st_size})

            manifest_temp = cache_dir / f".manifest.{os.getpid()}.tmp"
            try:
                with manifest_temp.open("w", encoding="utf-8") as stream:
                    json.dump(
                        {"signature": signature, "outputs": output_records,
                         "record_count": record_count},
                        stream,
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(manifest_temp, manifest_path)
            finally:
                manifest_temp.unlink(missing_ok=True)
            if log:
                print(
                    f"复用并重新分配已有训练注释分片缓存: {old_cache_dir} -> {cache_dir}",
                    flush=True,
                )
            return shard_paths
        finally:
            for path in temporary_paths:
                path.unlink(missing_ok=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    temporary_paths = tuple(
        cache_dir / f".part-{index:05d}.{os.getpid()}.tmp"
        for index in range(num_shards)
    )
    try:
        with ExitStack() as stack:
            streams = [
                stack.enter_context(gzip.open(path, "wt", encoding="utf-8", compresslevel=1))
                for path in temporary_paths
            ]
            record_count = 0
            for index, row in enumerate(tqdm(
                _iter_expanded_annotation_rows(source, retain_unannotated),
                desc=description,
                unit="spectrum",
                dynamic_ncols=True,
                disable=not log,
            )):
                stream = streams[index % num_shards]
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                stream.write("\n")
                record_count += 1

        output_records = []
        for temporary, path in zip(temporary_paths, shard_paths):
            with temporary.open("rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            output_records.append({"name": path.name, "size": path.stat().st_size})

        manifest_temp = cache_dir / f".manifest.{os.getpid()}.tmp"
        try:
            with manifest_temp.open("w", encoding="utf-8") as stream:
                json.dump(
                    {"signature": signature, "outputs": output_records, "record_count": record_count},
                    stream,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(manifest_temp, manifest_path)
        finally:
            manifest_temp.unlink(missing_ok=True)
        if log:
            print(f"已生成训练注释分片缓存: {cache_dir}", flush=True)
        return shard_paths
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


def annotation_shard_record_count(shard_paths: tuple[Path, ...]) -> int:
    """Return the cached row count, estimating old caches from their first shard."""
    if not shard_paths:
        return 0
    manifest_path = shard_paths[0].parent / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    for key in ("record_count", "estimated_record_count"):
        count = manifest.get(key)
        if isinstance(count, int) and count >= 0:
            return count

    # Shards are written round-robin, so their row counts differ by at most one.
    # This is needed only once for caches created before record_count was saved.
    first_shard_rows = 0
    with gzip.open(shard_paths[0], "rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            first_shard_rows += chunk.count(b"\n")
    estimated_count = first_shard_rows * len(shard_paths)
    manifest["estimated_record_count"] = estimated_count
    temporary = manifest_path.with_name(f".manifest-count.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, manifest_path)
    finally:
        temporary.unlink(missing_ok=True)
    return estimated_count


def collate_fegdif_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad graph/spectrum tensors while keeping sparse annotation labels on CPU."""
    if not batch:
        raise ValueError("不能批处理空样本列表")
    max_n = max(sample["X"].shape[0] for sample in batch)
    max_k = max(1, max(sample["S"].shape[0] for sample in batch))
    dx = batch[0]["X"].shape[1]
    de = batch[0]["A"].shape[2]
    size = len(batch)
    for sample in batch:
        n, k = sample["X"].shape[0], sample["S"].shape[0]
        if (sample["X"].ndim != 2 or sample["X"].shape[1] != dx
                or sample["A"].shape != (n, n, de)
                or sample["S"].shape != (k, 2)):
            raise ValueError(f"样本图/谱图维度不一致: {sample.get('sample_id')}")
        for name in ("candidate_mappings", "fragment_candidates"):
            if name in sample and len(sample[name]) != k:
                raise ValueError(f"样本 {name} 与谱峰数量不一致: {sample.get('sample_id')}")

    X = torch.zeros(size, max_n, dx)
    A = torch.zeros(size, max_n, max_n, de)
    S = torch.zeros(size, max_k, 2)
    node_mask = torch.zeros(size, max_n, dtype=torch.bool)
    peak_mask = torch.zeros(size, max_k, dtype=torch.bool)
    for b, sample in enumerate(batch):
        n, k = sample["X"].shape[0], sample["S"].shape[0]
        X[b, :n] = torch.as_tensor(sample["X"], dtype=torch.float32)
        A[b, :n, :n] = torch.as_tensor(sample["A"], dtype=torch.float32)
        S[b, :k] = torch.as_tensor(sample["S"], dtype=torch.float32)
        node_mask[b, :n] = True
        peak_mask[b, :k] = True

    result: dict[str, Any] = {
        "X": X,
        "A": A,
        "S": S,
        "node_mask": node_mask,
        "peak_mask": peak_mask,
        # Keep sizes as host metadata so loss code need not synchronize CUDA
        # just to recover the original, unpadded atom count.
        "num_atoms": [int(sample["X"].shape[0]) for sample in batch],
    }
    if all("candidate_mappings" in sample for sample in batch):
        result["candidate_mappings"] = [sample["candidate_mappings"] for sample in batch]
    if all("fragment_candidates" in sample for sample in batch):
        result["fragment_candidates"] = [sample["fragment_candidates"] for sample in batch]
    result["conditions"] = collate_formula_features(
        [str(sample.get("formula") or "") for sample in batch]
    )
    result["formula"] = [sample.get("formula") for sample in batch]
    result["sample_id"] = [sample.get("sample_id") for sample in batch]
    if all("supervision_metadata" in sample for sample in batch):
        result["supervision_metadata"] = [sample["supervision_metadata"] for sample in batch]
    return result


class FEGDiffAnnotationDataset(IterableDataset):
    """Stream samples from grouped NIST20 split JSON or JSONL annotation output.

    有效母体与谱图即可进入训练；是否保留无注释谱图由配置控制。
    候选与映射保留稀疏表示；来源片段图和事件元数据仅供监督。
    """

    def __init__(
        self,
        annotation_path: str,
        atom_types: list[str],
        num_bond_types: int = 5,
        max_peaks: int = 64,
        max_candidates_per_peak: int = 16,
        max_mappings_per_candidate: int = 16,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = False,
        shuffle_buffer_size: int = 256,
        seed: int = 0,
        retain_unannotated: bool = True,
        edge_marginal_cache: bool = True,
        kekulize_aromatic_bonds: bool = False,
        reference_path: str | Path | None = None,
    ):
        super().__init__()
        self.annotation_path = Path(annotation_path)
        if not self.annotation_path.is_file():
            raise FileNotFoundError(f"找不到训练数据文件: {self.annotation_path}")
        self.atom_types = list(atom_types)
        self.num_bond_types = int(num_bond_types)
        self.max_peaks = max(1, int(max_peaks))
        self.max_candidates_per_peak = max(1, int(max_candidates_per_peak))
        self.max_mappings_per_candidate = max(1, int(max_mappings_per_candidate))
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.shuffle = bool(shuffle)
        self.shuffle_buffer_size = max(1, int(shuffle_buffer_size))
        self.seed = int(seed)
        self.retain_unannotated = retain_unannotated
        self.edge_marginal_cache = bool(edge_marginal_cache)
        self.kekulize_aromatic_bonds = bool(kekulize_aromatic_bonds)
        self.reference_path = Path(reference_path) if reference_path is not None else None
        self._reference_structures: dict[str, Any] = {}
        if self.reference_path is not None:
            if not self.reference_path.is_file():
                raise FileNotFoundError(f"找不到训练 SMILES 参考表: {self.reference_path}")
            with gzip.open(self.reference_path, "rt", encoding="utf-8") as stream:
                reference_payload = json.load(stream)
            structures = reference_payload.get("structures")
            if not isinstance(structures, dict):
                raise ValueError(f"训练参考表缺少 structures 映射: {self.reference_path}")
            self._reference_structures = structures
        self.epoch = 0
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._rank_shard_paths: tuple[Path, ...] | None = None
        self._shards_per_rank = 1
        self._prepared_record_count = 0
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError(f"无效的数据分片参数: rank={rank}, world_size={world_size}")
        self._graph_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, str]] = OrderedDict()
        self._num_records, self._manifest_total_records = self._read_manifest_counts()

    def _read_manifest_counts(self) -> tuple[int, int]:
        manifest_paths = (
            self.annotation_path.with_name(self.annotation_path.name + ".manifest.json"),
            self.annotation_path.parent / "manifest.json",
            self.annotation_path.parent.parent / "manifest.json",
        )
        for manifest_path in manifest_paths:
            if not manifest_path.is_file():
                continue
            try:
                with manifest_path.open("r", encoding="utf-8") as stream:
                    manifest = json.load(stream)
                counts = manifest.get("counts", {}).get("spectra", {})
                if counts:
                    successful = int(counts.get("ok", 0))
                    total = sum(int(value) for value in counts.values())
                    return successful, total
                split_name = self.annotation_path.name.removesuffix(".gz").removesuffix(".json")
                split_counts = manifest.get("counts", {}).get(split_name, {})
                selected = split_counts.get("selected_spectra")
                if selected is not None:
                    return int(selected), int(selected)
            except (OSError, ValueError, TypeError):
                continue
        return 0, 0

    def __len__(self) -> int:
        records = self._manifest_total_records if self.retain_unannotated else self._num_records
        if records <= 0:
            raise TypeError("注释输出缺少可用的 manifest.json，无法报告数据集长度")
        return (records + self.world_size - 1) // self.world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._shared_epoch.fill_(self.epoch)

    def set_rank_shard_paths(
        self, paths: tuple[Path, ...], shards_per_rank: int, record_count: int = 0
    ) -> None:
        expected = self.world_size * int(shards_per_rank)
        if shards_per_rank < 1 or len(paths) != expected:
            raise ValueError(
                f"注释分片数量不匹配: got={len(paths)}, expected={expected}"
            )
        self._rank_shard_paths = tuple(Path(path) for path in paths)
        self._shards_per_rank = int(shards_per_rank)
        self._prepared_record_count = int(record_count)

    def _add_reference_smiles(self, record: dict[str, Any]) -> dict[str, Any]:
        if not self._reference_structures:
            return record
        inchikey = str(record.get("inchikey") or "")
        reference = self._reference_structures.get(inchikey)
        if reference is None:
            raise ValueError(
                f"结构参考表中缺少 InChIKey {inchikey!r}: {self.reference_path}"
            )
        if isinstance(reference, str):
            smiles, reference_formula = reference, None
        elif isinstance(reference, dict):
            smiles = reference.get("smiles")
            reference_formula = reference.get("formula")
        else:
            raise ValueError(f"结构参考项格式无效: InChIKey={inchikey!r}")
        enriched = dict(record)
        enriched["smiles"] = enriched.get("smiles") or smiles
        enriched["formula"] = enriched.get("formula") or reference_formula
        if not enriched.get("smiles"):
            raise ValueError(f"结构参考表没有 SMILES: InChIKey={inchikey!r}")
        return enriched

    def _open_annotations(self):
        if self.annotation_path.suffix.lower() == ".gz":
            return gzip.open(self.annotation_path, "rt", encoding="utf-8")
        return self.annotation_path.open("r", encoding="utf-8")

    def _iter_records(self, shard: bool):
        worker = torch.utils.data.get_worker_info()
        worker_count = worker.num_workers if worker is not None else 1
        worker_id = worker.id if worker is not None else 0
        if shard and self._rank_shard_paths is not None:
            shard_index = self.rank * self._shards_per_rank + worker_id
            if worker_id >= self._shards_per_rank:
                raise ValueError(
                    f"DataLoader worker 数超过注释分片配置: workers={worker_count}, "
                    f"shards_per_rank={self._shards_per_rank}"
                )
            shard_path = self._rank_shard_paths[shard_index]
            with gzip.open(shard_path, "rt", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"训练注释分片第 {line_number} 行无法解析: {shard_path}"
                        ) from exc
                    if row.get("original_record") and (
                        self.retain_unannotated or row.get("status") == "ok"
                    ):
                        row["original_record"] = self._add_reference_smiles(
                            row["original_record"]
                        )
                        yield row
            return
        shard_count = self.world_size * worker_count
        shard_index = self.rank * worker_count + worker_id
        if (self.annotation_path.suffix.lower() == ".json"
                or self.annotation_path.name.lower().endswith(".json.gz")):
            spectrum_index = 0
            for inchikey, molecule, spectrum in _iter_json_spectra(self.annotation_path):
                row = spectrum.get("annotation")
                if not isinstance(row, dict):
                    row = {}
                if not self.retain_unannotated and row.get("status") != "ok":
                    continue
                index = spectrum_index
                spectrum_index += 1
                if shard and index % shard_count != shard_index:
                    continue
                record = {
                    key: value for key, value in spectrum.items()
                    if key != "annotation"
                }
                record["smiles"] = record.get("smiles") or molecule.get("smiles")
                record["formula"] = record.get("formula") or molecule.get("formula")
                record["inchikey"] = record.get("inchikey") or molecule.get("inchikey") or inchikey
                record = self._add_reference_smiles(record)
                record["sample_id"] = record.get("sample_id") or record.get("spectrum_index")
                yield {**row, "original_record": record}
            return

        with self._open_annotations() as stream:
            for line_number, line in enumerate(stream):
                if not line.strip():
                    continue
                if shard and line_number % shard_count != shard_index:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"注释 JSONL 第 {line_number + 1} 行无法解析: {self.annotation_path}"
                    ) from exc
                if row.get("original_record") and (self.retain_unannotated or row.get("status") == "ok"):
                    yield row

    def _parent_graph(self, smiles: str, formula: str | None) -> tuple[np.ndarray, np.ndarray] | None:
        expected_counts = parse_formula_counts(formula or "")
        if expected_counts is None:
            raise ValueError(f"母体分子式缺失或无法解析: smiles={smiles!r}, formula={formula!r}")
        cached = self._graph_cache.get(smiles)
        if cached is not None:
            self._graph_cache.move_to_end(smiles)
            X, A, observed_formula = cached
            if not formula_counts_match(formula, observed_formula):
                raise ValueError(
                    f"母体 SMILES/分子式不一致: smiles={smiles!r}, "
                    f"record_formula={formula!r}, smiles_formula={observed_formula!r}"
                )
            return X, A
        mol = smiles_to_mol(smiles)
        if mol is None:
            return None
        observed_formula = molecule_formula(mol)
        if not formula_counts_match(formula, observed_formula):
            raise ValueError(
                f"母体 SMILES/分子式不一致: smiles={smiles!r}, "
                f"record_formula={formula!r}, smiles_formula={observed_formula!r}"
            )
        if any(atom_element_type(atom) not in self.atom_types for atom in mol.GetAtoms()):
            return None
        try:
            X, A = mol_to_graph(
                mol, self.atom_types, self.num_bond_types,
                kekulize_aromatic_bonds=self.kekulize_aromatic_bonds,
            )
        except ValueError:
            return None
        graph = (X.numpy().astype(np.float32), A.numpy().astype(np.float32), observed_formula)
        self._graph_cache[smiles] = graph
        while len(self._graph_cache) > 512:
            self._graph_cache.popitem(last=False)
        return graph[0], graph[1]

    def _mapping_groups(self, peak: dict[str, Any], num_atoms: int) -> list[list[list[int]]]:
        epoch = int(self._shared_epoch.item())

        def normalize(indices: Any) -> tuple[int, ...]:
            if not isinstance(indices, list):
                return ()
            valid = set()
            for value in indices:
                if isinstance(value, bool):
                    continue
                try:
                    numeric = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if not np.isfinite(numeric) or not numeric.is_integer():
                    continue
                index = int(numeric)
                if 0 <= index < num_atoms:
                    valid.add(index)
            return tuple(sorted(valid))

        groups: list[list[list[int]]] = []
        retained = []
        candidates = [c for c in (peak.get("candidates") or []) if isinstance(c, dict)]
        if self.shuffle:
            try:
                peak_seed = int(float(peak.get("mz", 0)) * 1000)
            except (TypeError, ValueError, OverflowError):
                peak_seed = 0
            random.Random(self.seed + epoch * 1000003 + peak_seed).shuffle(candidates)
        for candidate in candidates:
            if len(groups) >= self.max_candidates_per_peak:
                break
            raw_occurrences = [o for o in (candidate.get("candidate_occurrences") or []) if isinstance(o, dict)]
            if self.shuffle:
                random.Random(self.seed + epoch).shuffle(raw_occurrences)
            mappings: list[list[int]] = []
            seen: set[tuple[int, ...]] = set()
            for occurrence in raw_occurrences:
                normalized = normalize(occurrence.get("atom_indices_original_smiles"))
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                mappings.append(list(normalized))
                if len(mappings) >= self.max_mappings_per_candidate:
                    break
            if not mappings:
                normalized = normalize(candidate.get("atom_indices_original_smiles"))
                if normalized:
                    mappings.append(list(normalized))
            if mappings:
                groups.append(mappings)
                retained.append(candidate)
        peak["_retained_candidates"] = retained
        return groups

    def _to_sample(self, row: dict[str, Any]) -> dict[str, Any] | None:
        record = row.get("original_record") or {}
        if not isinstance(record, dict):
            return None
        inchikey = str(record.get("inchikey") or row.get("inchikey") or "")
        reference = self._reference_structures.get(inchikey)
        if isinstance(reference, str):
            reference_smiles, reference_formula = reference, ""
        elif isinstance(reference, dict):
            reference_smiles = reference.get("smiles")
            reference_formula = reference.get("formula") or ""
        else:
            reference_smiles, reference_formula = None, ""
        smiles = record.get("smiles") or row.get("smiles") or reference_smiles
        if not isinstance(smiles, str) or not smiles:
            return None
        formula = record.get("formula") or row.get("formula") or reference_formula
        graph = self._parent_graph(smiles, formula)
        if graph is None:
            return None
        X, A = graph
        raw_annotations = row.get("peak_annotations") or []
        peaks = [peak for peak in raw_annotations if isinstance(peak, dict)] if isinstance(raw_annotations, list) else []
        selected = [
            peak for peak in peaks
            if peak.get("status") != "excluded_by_max_peaks"
            and peak.get("mz") is not None
            and peak.get("normalized_intensity") is not None
        ]
        if not selected:
            for index, peak in enumerate(record.get("peaks") or record.get("S") or []):
                try:
                    mz, intensity = (peak["mz"], peak["intensity"]) if isinstance(peak, dict) else peak[:2]
                    selected.append({"mz": float(mz), "normalized_intensity": float(intensity), "peak_index": index})
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
        valid_peaks = []
        for peak in selected:
            try:
                mz = float(peak["mz"])
                intensity = float(peak["normalized_intensity"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if np.isfinite(mz) and mz > 0 and np.isfinite(intensity) and intensity > 0:
                peak["mz"], peak["normalized_intensity"] = mz, intensity
                valid_peaks.append(peak)
        selected = valid_peaks
        if not selected:
            return None
        # 与第一阶段和推理使用同一峰选择规则，并保持候选监督与峰顺序对齐。
        S_padded, kept_mask, kept_indices = select_peaks(
            [[peak["mz"], peak["normalized_intensity"]] for peak in selected],
            self.max_peaks,
        )
        selected = [selected[int(index)] for index in kept_indices[kept_mask]]
        S = S_padded[kept_mask]
        candidate_mappings = [self._mapping_groups(peak, X.shape[0]) for peak in selected]
        # 来源子图可由母体图和映射即时取得，无需按候选复制局部邻接矩阵。
        fragment_candidates = []
        for peak, groups in zip(selected, candidate_mappings):
            metadata = []
            for candidate_index, mappings in enumerate(groups):
                chosen = peak["_retained_candidates"][candidate_index]
                metadata.append({"formula": chosen.get("base_formula"),
                    "ion_formula": chosen.get("ion_formula"),
                    "candidate_role": chosen.get("candidate_role"),
                    "candidate_evidence_tier": chosen.get("candidate_evidence_tier"),
                    "evidence_tier_priority": chosen.get("evidence_tier_priority"),
                    "fragment_is_precursor_graph": chosen.get("fragment_is_precursor_graph"),
                    "mass_error_ppm": chosen.get("mass_error_ppm"),
                    "complete": chosen.get("candidate_occurrences_complete", False),
                    "topology_compatible": chosen.get("is_topology_compatible")})
            fragment_candidates.append(metadata)
        return {
            "X": X,
            "A": A,
            "S": S,
            "candidate_mappings": candidate_mappings,
            "fragment_candidates": fragment_candidates,
            "formula": formula,
            "sample_id": record.get("sample_id", row.get("spectrum_index")),
            "source_spectrum_id": record.get("id"),
            "inchikey": inchikey,
            # Training-only labels for auxiliary condition tasks and reliable
            # relation-target construction. They are not part of `conditions`.
            "supervision_metadata": {
                key: record.get(key) for key in (
                    "precursor_type", "precursor_mz", "collision_energy",
                    "instrument_type", "ion_mode",
                )
            },
        }

    def _iter_samples(self, shard: bool, shuffle: bool):
        records = self._iter_records(shard=shard)
        if shuffle:
            worker = torch.utils.data.get_worker_info()
            worker_id = worker.id if worker else 0
            epoch = int(self._shared_epoch.item())
            rng = random.Random(self.seed + epoch * 1_000_003 + self.rank * 97 + worker_id)
            buffer: list[dict[str, Any]] = []
            for record in records:
                buffer.append(record)
                if len(buffer) >= self.shuffle_buffer_size:
                    sample = self._to_sample(buffer.pop(rng.randrange(len(buffer))))
                    if sample is not None:
                        yield sample
            while buffer:
                sample = self._to_sample(buffer.pop(rng.randrange(len(buffer))))
                if sample is not None:
                    yield sample
            return
        for record in records:
            sample = self._to_sample(record)
            if sample is not None:
                yield sample

    def __iter__(self):
        yield from self._iter_samples(shard=True, shuffle=self.shuffle)

    def iter_all(self):
        """Iterate the whole split once, used to compute the training edge prior."""
        yield from self._iter_samples(shard=False, shuffle=False)

    def compute_edge_marginals(
        self, num_workers: int = 1, reference_path: str | Path | None = None
    ) -> torch.Tensor:
        raw_split_path = (
            self.annotation_path
            if reference_path is not None
            and (self.annotation_path.suffix.lower() == ".json"
                 or self.annotation_path.name.lower().endswith(".json.gz"))
            else None
        )
        cache_signature = self._edge_marginal_cache_signature(
            reference_path, split_path=raw_split_path
        )
        cache_path = (
            self._edge_marginal_cache_path(cache_signature)
            if self.edge_marginal_cache else None
        )
        if cache_path is not None and cache_path.is_file():
            try:
                payload = torch.load(cache_path, map_location="cpu")
                if not isinstance(payload, dict):
                    raise ValueError("缓存格式错误")
                marginals = torch.as_tensor(payload["marginals"], dtype=torch.float32)
                if (payload.get("signature") == cache_signature
                        and marginals.shape == (self.num_bond_types,)
                        and torch.isfinite(marginals).all()
                        and (marginals >= 0).all()
                        and marginals.sum() > 0):
                    print(f"复用键类别先验缓存: {cache_path}", flush=True)
                    return marginals / marginals.sum()
            except (OSError, RuntimeError, ValueError, EOFError, KeyError, TypeError):
                pass

        num_workers = int(num_workers)
        if num_workers < 1:
            raise ValueError("先验统计进程数必须至少为 1")
        if reference_path is not None:
            molecule_occurrences = self._collect_molecules_from_references(
                reference_path, split_path=raw_split_path
            )
        elif (self.annotation_path.suffix.lower() == ".json"
              or self.annotation_path.name.lower().endswith(".json.gz")):
            molecule_occurrences = self._collect_unique_molecules_from_split_json()
        else:
            molecule_occurrences = self._collect_valid_spectra_from_annotations()

        tasks = [
            (smiles, formula, occurrence_count)
            for (smiles, formula), occurrence_count in molecule_occurrences.items()
        ]
        _init_edge_marginal_worker(
            self.atom_types, self.num_bond_types,
            self.kekulize_aromatic_bonds,
        )
        if num_workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=get_context("spawn"),
                initializer=_init_edge_marginal_worker,
                initargs=(
                    self.atom_types, self.num_bond_types,
                    self.kekulize_aromatic_bonds,
                ),
            )
            graph_futures = [pool.submit(_count_molecule_edges, task) for task in tasks]
            graph_results = (future.result() for future in as_completed(graph_futures))
        else:
            pool = None
            graph_results = map(_count_molecule_edges, tasks)

        counts = np.zeros(self.num_bond_types, dtype=np.float64)
        total = 0
        try:
            for edge_counts, edge_total in tqdm(
                graph_results,
                total=len(tasks),
                desc=f"Counting parent graphs ({num_workers} process{'es' if num_workers != 1 else ''})",
                unit="molecule",
                dynamic_ncols=True,
            ):
                counts += edge_counts
                total += edge_total
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        if total == 0:
            source = reference_path or self.annotation_path
            raise ValueError(f"没有可用的训练分子: {source}")
        counts = np.maximum(counts / total, 1e-6)
        marginals = torch.tensor(counts / counts.sum(), dtype=torch.float32)
        self.save_edge_marginal_cache(
            marginals, source_path=reference_path, split_path=raw_split_path
        )
        return marginals

    def _collect_unique_molecules_from_split_json(self) -> dict[tuple[str, str], int]:
        """Build the parent-graph prior directly from split JSON, without annotations."""
        molecule_occurrences: dict[tuple[str, str], int] = {}
        seen_molecules: set[str | tuple[str, str]] = set()
        for inchikey, molecule, spectrum in tqdm(
            _iter_json_spectra(self.annotation_path),
            total=self._manifest_total_records or None,
            desc="Reading parent structures from split JSON",
            unit="spectrum",
            dynamic_ncols=True,
        ):
            smiles = spectrum.get("smiles") or molecule.get("smiles")
            formula = str(spectrum.get("formula") or molecule.get("formula") or "")
            key = str(spectrum.get("inchikey") or molecule.get("inchikey") or inchikey or "")
            if not isinstance(smiles, str) or not smiles:
                continue
            molecule_id: str | tuple[str, str] = key or (smiles, formula)
            if molecule_id in seen_molecules:
                continue
            seen_molecules.add(molecule_id)
            molecule_occurrences[(smiles, formula)] = 1
        return molecule_occurrences

    def _collect_molecules_from_references(
        self, reference_path: str | Path, split_path: str | Path | None = None
    ) -> dict[tuple[str, str], int]:
        with gzip.open(reference_path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        if isinstance(payload, dict) and payload.get("split") not in (None, "train"):
            raise ValueError(
                f"键类别先验只允许读取 train 参考表，收到 split={payload.get('split')!r}: "
                f"{reference_path}"
            )
        structures = payload.get("structures") if isinstance(payload, dict) else None
        if not isinstance(structures, dict):
            raise ValueError(f"训练参考表缺少 structures 映射: {reference_path}")
        selected_inchikeys = None
        if split_path is not None:
            selected_inchikeys = {
                str(inchikey)
                for inchikey, _, _ in _iter_json_spectra(Path(split_path))
            }
        molecule_counts: dict[tuple[str, str], int] = {}
        for structure in tqdm(
            (
                structure for inchikey, structure in structures.items()
                if selected_inchikeys is None or inchikey in selected_inchikeys
            ),
            total=(
                len(structures) if selected_inchikeys is None
                else sum(key in selected_inchikeys for key in structures)
            ),
            desc="Reading train reference SMILES",
            unit="molecule",
            dynamic_ncols=True,
        ):
            if isinstance(structure, str):
                smiles, formula = structure, ""
            elif isinstance(structure, dict):
                smiles = structure.get("smiles")
                formula = structure.get("formula") or ""
            else:
                continue
            if isinstance(smiles, str) and smiles:
                key = (smiles, str(formula))
                molecule_counts[key] = molecule_counts.get(key, 0) + 1
        return molecule_counts

    def _collect_valid_spectra_from_annotations(self) -> dict[tuple[str, str], int]:
        valid_spectrum_counts: dict[tuple[str, str], int] = {}
        for row in tqdm(
            self._iter_records(shard=False),
            total=self._manifest_total_records or None,
            desc="Scanning annotated spectra for bond prior",
            unit="spectrum",
            dynamic_ncols=True,
        ):
            record = row.get("original_record") or {}
            smiles = record.get("smiles") or row.get("smiles")
            formula = record.get("formula") or row.get("formula")
            if not isinstance(smiles, str) or not smiles:
                continue
            if _raw_spectrum_has_valid_peaks({
                "peaks": record.get("peaks") or record.get("S") or []
            }):
                key = (smiles, str(formula or ""))
                valid_spectrum_counts[key] = valid_spectrum_counts.get(key, 0) + 1
        return valid_spectrum_counts

    def save_edge_marginal_cache(
        self,
        marginals: torch.Tensor,
        source_path: str | Path | None = None,
        split_path: str | Path | None = None,
    ) -> None:
        """Persist a trusted checkpoint prior so later runs can reuse it."""
        if not self.edge_marginal_cache:
            return
        marginals = torch.as_tensor(marginals, dtype=torch.float32).detach().cpu()
        if (marginals.shape != (self.num_bond_types,)
                or not torch.isfinite(marginals).all()
                or (marginals < 0).any()
                or marginals.sum() <= 0):
            raise ValueError("键类别先验缓存要求有限、非负且和大于零的类别向量")
        marginals = marginals / marginals.sum()
        try:
            signature = self._edge_marginal_cache_signature(
                source_path, split_path=split_path
            )
            self._save_edge_marginal_cache(
                self._edge_marginal_cache_path(signature), marginals, signature
            )
        except OSError as exc:
            print(f"无法写入键类别先验缓存，将继续训练: {exc}", flush=True)

    def _edge_marginal_cache_signature(
        self,
        reference_path: str | Path | None = None,
        split_path: str | Path | None = None,
    ) -> dict[str, Any]:
        source = (
            Path(reference_path).resolve()
            if reference_path is not None
            else self.annotation_path.resolve()
        )
        source_stat = source.stat()
        signature = {
            "schema_version": 4,
            "source_kind": (
                "raw_split_train_references"
                if reference_path is not None and split_path is not None
                else "train_references" if reference_path is not None else "annotations"
            ),
            "source_path": str(source),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "atom_types": self.atom_types,
            "num_bond_types": self.num_bond_types,
            "kekulize_aromatic_bonds": self.kekulize_aromatic_bonds,
            "retain_unannotated": self.retain_unannotated if reference_path is None else None,
        }
        if split_path is not None:
            split = Path(split_path).resolve()
            split_stat = split.stat()
            signature["split_path"] = str(split)
            signature["split_size"] = split_stat.st_size
            signature["split_mtime_ns"] = split_stat.st_mtime_ns
        return signature

    def _edge_marginal_cache_path(self, signature: dict[str, Any] | None = None) -> Path:
        signature = signature or self._edge_marginal_cache_signature()
        signature = json.dumps(
            signature,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
        return self.annotation_path.with_name(
            f"{self.annotation_path.name}.edge_marginals_{digest}.pt"
        )

    def _save_edge_marginal_cache(
        self, path: Path, marginals: torch.Tensor, signature: dict[str, Any]
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        payload = {
            "signature": signature,
            "marginals": marginals.detach().cpu(),
        }
        try:
            with temporary.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            print(f"已保存键类别先验缓存: {path}", flush=True)
        finally:
            temporary.unlink(missing_ok=True)
