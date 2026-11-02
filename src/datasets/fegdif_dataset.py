"""有效分子—谱图样本加载：兼容稠密旧数据及流式稀疏候选注释。

默认保留有效但缺少注释的样本。真实候选、映射、来源子图和事件只供
监督；无候选峰不作为负例。母体无效或没有有效谱峰才跳过。
"""
from __future__ import annotations

import gzip
import json
import random
from collections import OrderedDict
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset

from src.datasets.abstract_dataset import AbstractDataset
from src.datasets.condition_vocab import SpectrumCondition
from src.analysis.rdkit_functions import mol_to_graph, smiles_to_mol


def _iter_json_object(path: Path):
    """Stream a top-level JSON object as key/value pairs without loading it whole."""
    decoder = json.JSONDecoder()
    chunk_size = 1024 * 1024
    opener = gzip.open if path.name.lower().endswith(".json.gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as source:
        buffer = source.read(chunk_size)
        position = 0
        eof = False

        def refill():
            nonlocal buffer, position, eof
            remainder = buffer[position:]
            chunk = source.read(chunk_size)
            buffer = remainder + chunk
            position = 0
            eof = not bool(chunk)

        def skip_space():
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer) or eof:
                    return
                refill()

        def decode_value():
            nonlocal position
            while True:
                try:
                    value, position = decoder.raw_decode(buffer, position)
                    return value
                except json.JSONDecodeError:
                    if eof:
                        raise
                    refill()

        skip_space()
        if position >= len(buffer) or buffer[position] != "{":
            raise ValueError(f"分组注释 JSON 顶层必须是对象: {path}")
        position += 1
        first = True
        while True:
            skip_space()
            if position >= len(buffer):
                raise ValueError(f"分组注释 JSON 对象没有闭合: {path}")
            if buffer[position] == "}":
                position += 1
                skip_space()
                if position < len(buffer):
                    raise ValueError(f"分组注释 JSON 结束符后存在多余内容: {path}")
                return
            if not first:
                if buffer[position] != ",":
                    raise ValueError(f"分组注释 JSON 分子键之间缺少逗号: {path}")
                position += 1
                skip_space()
            key = decode_value()
            if not isinstance(key, str):
                raise ValueError(f"分组注释 JSON 的分子键必须是字符串: {path}")
            skip_space()
            if position >= len(buffer) or buffer[position] != ":":
                raise ValueError(f"分组注释 JSON 的分子键后缺少冒号: {key}")
            position += 1
            skip_space()
            molecule = decode_value()
            if not isinstance(molecule, dict):
                raise ValueError(f"分组注释 JSON 的分子值必须是对象: {key}")
            yield key, molecule
            first = False
            if position > chunk_size:
                buffer = buffer[position:]
                position = 0


class FEGDiffDataset(AbstractDataset):
    """加载兼容旧版稠密标签 pickle/JSON 的样本。

    每个样本为 dict，至少包含：
    - X: (n, dx) 原子类型 One-hot
    - A: (n, n, de) 干净键邻接 One-hot
    - S: (K, 2) 质谱峰 (原始 m/z/Da, 归一化强度)
    - M_valid: (K,) 谱峰有效性掩码
    - M_co: (K, n, n) 真实成对共属张量 M*
    - B_cleave: (K, n, n) 真实边界断裂张量 B*
    - A_frag: (K, n, n, de) 碎片内部键型张量 A^(F_k)
    """

    @classmethod
    def from_pickle(cls, path: str) -> "FEGDiffDataset":
        with open(path, "rb") as f:
            samples = pickle.load(f)
        return cls(samples)

    @classmethod
    def from_json(cls, path: str) -> "FEGDiffDataset":
        import json

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = []
        for item in raw:
            samples.append(
                {
                    "X": np.asarray(item["X"], dtype=np.float32),
                    "A": np.asarray(item["A"], dtype=np.float32),
                    "S": np.asarray(item["S"], dtype=np.float32),
                    "M_valid": np.asarray(item["M_valid"], dtype=np.float32),
                    "M_co": np.asarray(item["M_co"], dtype=np.float32),
                    "B_cleave": np.asarray(item["B_cleave"], dtype=np.float32),
                    "A_frag": np.asarray(item["A_frag"], dtype=np.float32),
                }
            )
        return cls(samples)


class FEGDiffAnnotationDataset(IterableDataset):
    """Stream samples from grouped NIST20 JSON or JSONL annotation output.

    有效母体与谱图即可进入训练，注释状态仅用于可选旧筛选对照。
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
        self.epoch = 0
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError(f"无效的数据分片参数: rank={rank}, world_size={world_size}")
        self._graph_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._num_records = self._read_manifest_count()

    def _read_manifest_count(self) -> int:
        manifest_path = self.annotation_path.parent / "manifest.json"
        if not manifest_path.is_file():
            return 0
        try:
            with manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
            return int(manifest.get("counts", {}).get("spectra", {}).get("ok", 0))
        except (OSError, ValueError, TypeError):
            return 0

    def __len__(self) -> int:
        if self.retain_unannotated or self._num_records <= 0:
            raise TypeError("注释输出缺少可用的 manifest.json，无法报告数据集长度")
        return (self._num_records + self.world_size - 1) // self.world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _open_annotations(self):
        if self.annotation_path.suffix.lower() == ".gz":
            return gzip.open(self.annotation_path, "rt", encoding="utf-8")
        return self.annotation_path.open("r", encoding="utf-8")

    def _iter_records(self, shard: bool):
        if (self.annotation_path.suffix.lower() == ".json"
                or self.annotation_path.name.lower().endswith(".json.gz")):
            spectrum_index = 0
            for inchikey, molecule in _iter_json_object(self.annotation_path):
                for spectrum in molecule.get("spectra") or []:
                    if not isinstance(spectrum, dict):
                        continue
                    row = spectrum.get("annotation")
                    if not isinstance(row, dict):
                        row = {}
                    if not self.retain_unannotated and row.get("status") != "ok":
                        continue
                    index = spectrum_index
                    spectrum_index += 1
                    if shard and index % self.world_size != self.rank:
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
                if shard and line_number % self.world_size != self.rank:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"注释 JSONL 第 {line_number + 1} 行无法解析: {self.annotation_path}"
                    ) from exc
                if row.get("original_record") and (self.retain_unannotated or row.get("status") == "ok"):
                    yield row

    def _parent_graph(self, smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
        cached = self._graph_cache.get(smiles)
        if cached is not None:
            self._graph_cache.move_to_end(smiles)
            return cached
        mol = smiles_to_mol(smiles)
        if mol is None:
            return None
        if any(atom.GetSymbol() not in self.atom_types for atom in mol.GetAtoms()):
            return None
        X, A = mol_to_graph(mol, self.atom_types, self.num_bond_types)
        graph = (X.numpy().astype(np.float32), A.numpy().astype(np.float32))
        self._graph_cache[smiles] = graph
        while len(self._graph_cache) > 512:
            self._graph_cache.popitem(last=False)
        return graph

    def _mapping_groups(self, peak: dict[str, Any], num_atoms: int) -> list[list[list[int]]]:
        groups: list[list[list[int]]] = []
        retained = []
        candidates = list(peak.get("candidates") or [])
        if self.shuffle:
            random.Random(self.seed + self.epoch * 1000003 + int(float(peak.get("mz", 0)) * 1000)).shuffle(candidates)
        for candidate in candidates:
            if len(groups) >= self.max_candidates_per_peak:
                break
            raw_occurrences = list(candidate.get("candidate_occurrences") or [])
            if self.shuffle:
                random.Random(self.seed + self.epoch).shuffle(raw_occurrences)
            mappings: list[list[int]] = []
            seen: set[tuple[int, ...]] = set()
            for occurrence in raw_occurrences:
                indices = occurrence.get("atom_indices_original_smiles")
                if not isinstance(indices, list):
                    continue
                normalized = tuple(sorted({int(i) for i in indices if 0 <= int(i) < num_atoms}))
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                mappings.append(list(normalized))
                if len(mappings) >= self.max_mappings_per_candidate:
                    break
            if not mappings:
                indices = candidate.get("atom_indices_original_smiles")
                if isinstance(indices, list):
                    normalized = tuple(sorted({int(i) for i in indices if 0 <= int(i) < num_atoms}))
                    if normalized:
                        mappings.append(list(normalized))
            if mappings:
                groups.append(mappings)
                retained.append(candidate)
        peak["_retained_candidates"] = retained
        return groups

    def _to_sample(self, row: dict[str, Any]) -> dict[str, Any] | None:
        record = row.get("original_record") or {}
        smiles = record.get("smiles") or row.get("smiles")
        if not isinstance(smiles, str) or not smiles:
            return None
        graph = self._parent_graph(smiles)
        if graph is None:
            return None
        X, A = graph
        peaks = row.get("peak_annotations") or []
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
        selected = [p for p in selected if np.isfinite(float(p["mz"])) and float(p["mz"]) > 0
                    and np.isfinite(float(p["normalized_intensity"])) and float(p["normalized_intensity"]) > 0]
        selected.sort(key=lambda peak: (-float(peak["normalized_intensity"]), int(peak.get("peak_index", 0))))
        selected = selected[: self.max_peaks]
        if not selected:
            return None

        S = np.asarray(
            [[float(peak["mz"]), float(peak["normalized_intensity"])] for peak in selected],
            dtype=np.float32,
        )
        S[:, 1] /= max(float(S[:, 1].max()), 1e-8)
        candidate_mappings = [self._mapping_groups(peak, X.shape[0]) for peak in selected]
        # Keep graph/event metadata alongside mappings; match by occurrence sets,
        # never by a ranking position that can change during epoch rotation.
        fragment_candidates = []
        for peak, groups in zip(selected, candidate_mappings):
            metadata = []
            for candidate_index, mappings in enumerate(groups):
                chosen = peak["_retained_candidates"][candidate_index]
                graphs = []
                for mapping in mappings:
                    ids = np.asarray(mapping)
                    graphs.append({"atoms": X[ids].tolist(), "bonds": A[ids[:, None], ids[None, :]].tolist()})
                metadata.append({"graphs": graphs, "formula": chosen.get("ion_formula") or chosen.get("base_formula"),
                    "theoretical_mz": chosen.get("theoretical_mz"), "mass_error_ppm": chosen.get("mass_error_ppm"),
                    "event": chosen.get("chemical_event_type"), "graph_edits": chosen.get("graph_edits"),
                    "complete": chosen.get("candidate_occurrences_complete", False),
                    "topology_compatible": chosen.get("is_topology_compatible"),
                    "product_smiles": chosen.get("candidate_product_smiles")})
            fragment_candidates.append(metadata)
        M_valid = np.asarray([bool(groups) for groups in candidate_mappings], dtype=np.float32)
        return {
            "X": X,
            "A": A,
            "S": S,
            "M_valid": M_valid,
            "candidate_mappings": candidate_mappings,
            "fragment_candidates": fragment_candidates,
            "conditions": SpectrumCondition.from_record(record),
            "formula": record.get("formula"),
            "sample_id": record.get("sample_id", row.get("spectrum_index")),
        }

    def _iter_samples(self, shard: bool, shuffle: bool):
        records = self._iter_records(shard=shard)
        if shuffle:
            worker = torch.utils.data.get_worker_info()
            worker_id = worker.id if worker else 0
            rng = random.Random(self.seed + self.epoch * 1_000_003 + self.rank * 97 + worker_id)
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

    def compute_edge_marginals(self) -> torch.Tensor:
        counts = np.zeros(self.num_bond_types, dtype=np.float64)
        total = 0
        for sample in self.iter_all():
            edge_ids = sample["A"].argmax(axis=-1)
            upper = edge_ids[np.triu_indices(edge_ids.shape[0], k=1)]
            counts += np.bincount(upper, minlength=self.num_bond_types)
            total += len(upper)
        if total == 0:
            raise ValueError(f"没有可用的已标注分子: {self.annotation_path}")
        counts = np.maximum(counts / total, 1e-6)
        return torch.tensor(counts / counts.sum(), dtype=torch.float32)
