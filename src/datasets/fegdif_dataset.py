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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from queue import Empty, Full
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset
from tqdm.auto import tqdm

from src.datasets.condition_vocab import collate_formula_features
from src.datasets.annotation_shard_io import (
    iter_grouped_json_entries,
    parse_annotation_molecule_entry,
    write_annotation_shard_group,
)
from src.datasets.spectra_dataset import select_peaks
from src.analysis.rdkit_functions import (
    atom_element_type, formula_counts_match, mol_to_graph, molecule_formula,
    parse_formula_counts, smiles_to_mol,
)


_EDGE_MARGINAL_WORKER_ATOM_TYPES: tuple[str, ...] = ()
_EDGE_MARGINAL_WORKER_NUM_BOND_TYPES = 0


def _init_edge_marginal_worker(atom_types: list[str], num_bond_types: int) -> None:
    global _EDGE_MARGINAL_WORKER_ATOM_TYPES, _EDGE_MARGINAL_WORKER_NUM_BOND_TYPES
    _EDGE_MARGINAL_WORKER_ATOM_TYPES = tuple(atom_types)
    _EDGE_MARGINAL_WORKER_NUM_BOND_TYPES = int(num_bond_types)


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
            mol, list(_EDGE_MARGINAL_WORKER_ATOM_TYPES), _EDGE_MARGINAL_WORKER_NUM_BOND_TYPES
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


def _iter_json_spectra(path: Path, reader_workers: int = 1):
    """Stream spectra using parallel gzip decompression when the source is compressed."""
    compressed = path.name.lower().endswith(".json.gz")
    if compressed and reader_workers > 1:
        try:
            import rapidgzip
        except ImportError as exc:
            raise RuntimeError(
                "并行读取 .json.gz 需要 rapidgzip；请在训练环境运行 "
                "python -m pip install rapidgzip"
            ) from exc
        source_context = rapidgzip.open(path, parallelization=reader_workers)
    else:
        opener = gzip.open if compressed else open
        source_context = opener(path, "rb")
    scalar_events = {"string", "number", "boolean", "null"}
    with source_context as source:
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


def _iter_expanded_annotation_rows(
    path: Path, retain_unannotated: bool, reader_workers: int = 1
):
    """Yield the same flat records consumed by FEGDiffAnnotationDataset."""
    if path.suffix.lower() == ".json" or path.name.lower().endswith(".json.gz"):
        for inchikey, molecule, spectrum in _iter_json_spectra(path, reader_workers):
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


def _iter_parallel_grouped_annotation_rows(
    path: Path,
    retain_unannotated: bool,
    reader_workers: int,
    parser_workers: int,
):
    """Parallel-decompress and parse independent top-level molecule records."""
    compressed = path.name.lower().endswith(".json.gz")
    if compressed and reader_workers > 1:
        try:
            import rapidgzip
        except ImportError as exc:
            raise RuntimeError(
                "并行读取 .json.gz 需要 rapidgzip；请在训练环境运行 "
                "python -m pip install rapidgzip"
            ) from exc
        source_context = rapidgzip.open(str(path), parallelization=reader_workers)
    else:
        opener = gzip.open if compressed else open
        source_context = opener(path, "rb")

    pool = ProcessPoolExecutor(
        max_workers=parser_workers,
        mp_context=get_context("spawn"),
    )
    pending = set()
    max_pending = parser_workers * 2
    try:
        with source_context as source:
            for entry in iter_grouped_json_entries(source):
                pending.add(pool.submit(
                    parse_annotation_molecule_entry,
                    entry,
                    retain_unannotated,
                ))
                if len(pending) >= max_pending:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        yield from future.result()
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                yield from future.result()
    except BaseException:
        for future in pending:
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _available_cpu_count() -> int:
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return max(1, len(affinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def prepare_annotation_rank_shards(
    annotation_path: str | Path,
    num_shards: int,
    retain_unannotated: bool,
    description: str,
    log: bool = True,
    expected_records: int | None = None,
    writer_workers: int | None = None,
    reader_workers: int | None = None,
    parser_workers: int | None = None,
) -> tuple[Path, ...]:
    """Stream the source once and write independently readable shards in parallel."""
    num_shards = int(num_shards)
    if num_shards < 1:
        raise ValueError("训练注释分片数必须至少为 1")
    if expected_records is not None:
        expected_records = int(expected_records)
        if expected_records < 0:
            raise ValueError("训练注释预期记录数不能小于 0")
    cpu_count = _available_cpu_count()
    worker_budget = max(1, min(32, cpu_count - 1))
    if reader_workers is None:
        reader_workers = min(16, max(1, worker_budget // 2))
    reader_workers = max(1, int(reader_workers))
    if parser_workers is None:
        parser_workers = min(8, max(1, worker_budget // 3))
    parser_workers = max(1, int(parser_workers))
    if writer_workers is None:
        writer_workers = min(
            8,
            max(1, worker_budget - reader_workers - parser_workers),
            num_shards,
        )
    writer_workers = min(num_shards, max(1, int(writer_workers)))
    source = Path(annotation_path).resolve()
    source_stat = source.stat()
    signature = {
        "schema_version": 4,
        "source_path": str(source),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "num_shards": int(num_shards),
        "retain_unannotated": bool(retain_unannotated),
        "expected_records": expected_records,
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
        valid = valid and isinstance(manifest.get("record_count"), int)
        for path, record in zip(shard_paths, outputs):
            if not isinstance(record, dict):
                valid = False
                break
            valid = valid and path.is_file() and path.stat().st_size == record.get("size")
            valid = valid and isinstance(record.get("records"), int)
        if valid:
            valid = sum(record["records"] for record in outputs) == manifest["record_count"]
            if expected_records is not None:
                valid = valid and manifest["record_count"] == expected_records
        if valid:
            if log:
                print(f"复用训练注释分片缓存: {cache_dir}", flush=True)
            return shard_paths
    except (OSError, ValueError, TypeError, AttributeError):
        pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    temporary_paths = tuple(
        cache_dir / f".part-{index:05d}.{os.getpid()}.tmp.gz"
        for index in range(num_shards)
    )
    context = get_context("spawn")
    result_queue = context.Queue()
    input_queues = [context.Queue(maxsize=2) for _ in range(writer_workers)]
    shard_groups = [
        [(index, temporary_paths[index]) for index in range(num_shards)
         if index % writer_workers == worker_id]
        for worker_id in range(writer_workers)
    ]
    processes = [
        context.Process(
            target=write_annotation_shard_group,
            args=(input_queues[worker_id], result_queue, shard_groups[worker_id]),
            name=f"annotation-shard-writer-{worker_id}",
        )
        for worker_id in range(writer_workers)
    ]
    process_started = []
    completed_successfully = False

    def send(queue, item) -> None:
        while True:
            try:
                queue.put(item, timeout=1)
                return
            except Full:
                stopped = [process for process in process_started if process.exitcode is not None]
                if stopped:
                    details = ", ".join(
                        f"{process.name} (exit={process.exitcode})" for process in stopped
                    )
                    raise RuntimeError(f"注释分片写入进程提前退出: {details}")

    try:
        if log:
            compressed_source = source.name.lower().endswith(".json.gz")
            print(
                f"注释数据准备并行度：gzip解压线程="
                f"{reader_workers if compressed_source else 0}，"
                f"JSON对象解析进程={parser_workers}，"
                f"分片写入进程={writer_workers}",
                flush=True,
            )
        for process in processes:
            process.start()
            process_started.append(process)

        shard_record_counts = [0] * num_shards
        total_records = 0
        progress = tqdm(
            _iter_parallel_grouped_annotation_rows(
                source, retain_unannotated, reader_workers, parser_workers
            ) if source.suffix.lower() == ".json" or source.name.lower().endswith(".json.gz")
            else _iter_expanded_annotation_rows(source, retain_unannotated),
            desc=description,
            unit="spectrum",
            total=expected_records,
            dynamic_ncols=True,
            disable=not log,
        )
        try:
            for row in progress:
                shard_index = total_records % num_shards
                worker_id = shard_index % writer_workers
                send(input_queues[worker_id], (shard_index, row))
                shard_record_counts[shard_index] += 1
                total_records += 1
        finally:
            progress.close()

        if expected_records is not None and total_records != expected_records:
            raise ValueError(
                f"训练注释分片记录数与数据清单不一致: parsed={total_records}, "
                f"manifest={expected_records}; 请检查源注释 JSON 和 manifest 是否匹配"
            )
        for input_queue in input_queues:
            send(input_queue, None)
        writer_results = []
        while len(writer_results) < len(process_started):
            try:
                writer_results.append(result_queue.get(timeout=0.5))
            except Empty:
                if all(process.exitcode is not None for process in process_started):
                    break
        for process in process_started:
            process.join()
        failed = [process for process in process_started if process.exitcode != 0]
        if failed:
            details = ", ".join(f"{process.name} (exit={process.exitcode})" for process in failed)
            raise RuntimeError(f"注释分片写入进程失败: {details}")
        writer_errors = [result["error"] for result in writer_results if "error" in result]
        if writer_errors:
            raise RuntimeError("注释分片写入进程报告错误:\n" + "\n".join(writer_errors))
        written_counts = [0] * num_shards
        for result in writer_results:
            for index, count in result.get("counts", {}).items():
                written_counts[int(index)] = int(count)
        if written_counts != shard_record_counts:
            raise RuntimeError(
                "注释分片写入记录数校验失败: "
                f"queued={shard_record_counts}, written={written_counts}"
            )

        output_records = []
        for temporary, path, record_count in zip(
            temporary_paths, shard_paths, written_counts
        ):
            with temporary.open("rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            output_records.append({
                "name": path.name,
                "size": path.stat().st_size,
                "records": record_count,
            })

        manifest_temp = cache_dir / f".manifest.{os.getpid()}.tmp"
        try:
            with manifest_temp.open("w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "signature": signature,
                        "record_count": total_records,
                        "outputs": output_records,
                    },
                    stream,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(manifest_temp, manifest_path)
        finally:
            manifest_temp.unlink(missing_ok=True)
        completed_successfully = True
        if log:
            print(
                f"已生成训练注释分片缓存: {cache_dir} "
                f"(records={total_records}, writer_processes={writer_workers})",
                flush=True,
            )
        return shard_paths
    finally:
        for process in process_started:
            if process.is_alive():
                process.terminate()
            process.join()
        for input_queue in input_queues:
            if not completed_successfully:
                input_queue.cancel_join_thread()
            input_queue.close()
            if completed_successfully:
                input_queue.join_thread()
        result_queue.close()
        for path in temporary_paths:
            path.unlink(missing_ok=True)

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
    """Stream samples from grouped NIST20 JSON or JSONL annotation output.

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
    ):
        super().__init__()
        self.annotation_path = Path(annotation_path)
        if not self.annotation_path.is_file():
            raise FileNotFoundError(f"找不到碎片注释文件: {self.annotation_path}")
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
        self.epoch = 0
        self._shared_epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self._rank_shard_paths: tuple[Path, ...] | None = None
        self._shards_per_rank = 1
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError(f"无效的数据分片参数: rank={rank}, world_size={world_size}")
        self._graph_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, str]] = OrderedDict()
        self._num_records, self._manifest_total_records = self._read_manifest_counts()

    def _read_manifest_counts(self) -> tuple[int, int]:
        manifest_paths = (
            self.annotation_path.with_name(self.annotation_path.name + ".manifest.json"),
            self.annotation_path.parent / "manifest.json",
        )
        for manifest_path in manifest_paths:
            if not manifest_path.is_file():
                continue
            try:
                with manifest_path.open("r", encoding="utf-8") as stream:
                    manifest = json.load(stream)
                counts = manifest.get("counts", {}).get("spectra", {})
                successful = int(counts.get("ok", 0))
                total = sum(int(value) for value in counts.values())
                return successful, total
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
        self, paths: tuple[Path, ...], shards_per_rank: int
    ) -> None:
        expected = self.world_size * int(shards_per_rank)
        if shards_per_rank < 1 or len(paths) != expected:
            raise ValueError(
                f"注释分片数量不匹配: got={len(paths)}, expected={expected}"
            )
        self._rank_shard_paths = tuple(Path(path) for path in paths)
        self._shards_per_rank = int(shards_per_rank)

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
            X, A = mol_to_graph(mol, self.atom_types, self.num_bond_types)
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
        smiles = record.get("smiles") or row.get("smiles")
        if not isinstance(smiles, str) or not smiles:
            return None
        formula = record.get("formula") or row.get("formula")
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
        cache_signature = self._edge_marginal_cache_signature(reference_path)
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
        molecule_occurrences = (
            self._collect_molecules_from_references(reference_path)
            if reference_path is not None
            else self._collect_valid_spectra_from_annotations()
        )

        tasks = [
            (smiles, formula, occurrence_count)
            for (smiles, formula), occurrence_count in molecule_occurrences.items()
        ]
        _init_edge_marginal_worker(self.atom_types, self.num_bond_types)
        if num_workers > 1:
            pool = ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=get_context("spawn"),
                initializer=_init_edge_marginal_worker,
                initargs=(self.atom_types, self.num_bond_types),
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
        self.save_edge_marginal_cache(marginals, source_path=reference_path)
        return marginals

    def _collect_molecules_from_references(
        self, reference_path: str | Path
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
        molecule_counts: dict[tuple[str, str], int] = {}
        for structure in tqdm(
            structures.values(),
            total=len(structures),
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
        self, marginals: torch.Tensor, source_path: str | Path | None = None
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
            signature = self._edge_marginal_cache_signature(source_path)
            self._save_edge_marginal_cache(
                self._edge_marginal_cache_path(signature), marginals, signature
            )
        except OSError as exc:
            print(f"无法写入键类别先验缓存，将继续训练: {exc}", flush=True)

    def _edge_marginal_cache_signature(
        self, reference_path: str | Path | None = None
    ) -> dict[str, Any]:
        source = (
            Path(reference_path).resolve()
            if reference_path is not None
            else self.annotation_path.resolve()
        )
        source_stat = source.stat()
        return {
            "schema_version": 2,
            "source_kind": "train_references" if reference_path is not None else "annotations",
            "source_path": str(source),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "atom_types": self.atom_types,
            "num_bond_types": self.num_bond_types,
            "retain_unannotated": self.retain_unannotated if reference_path is None else None,
        }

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
