"""全局谱表征预训练数据集。

当前预训练入口使用 MoleculeBatchIterableDataset：按现有 split JSON 流式读取，
每个分子组包含其全部谱图；PretrainSpectraDataset 保留用于旧版平铺 JSONL 调用。
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, IterableDataset, Sampler
from tqdm import tqdm

from src.datasets.condition_vocab import (
    SpectrumCondition,
    collate_conditions,
)

# 尝试导入 RDKit 计算指纹
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


def compute_molecular_fingerprints(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """计算分子的 ECFP4 (2048-bit) 与 MACCS (166-bit) 二元指纹。

    :return: (fp_combined: (2214,), maccs: (166,))
    """
    if not HAS_RDKIT:
        raise RuntimeError("计算分子指纹需要 RDKit；请安装项目依赖后重新运行。")
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("无法为缺失或非字符串 SMILES 计算分子指纹。")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit 无法解析 SMILES，拒绝生成全零指纹：{smiles!r}")

    # 1. Morgan ECFP4 (半径 2, 2048 位)
    ecfp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    ecfp_arr = np.zeros((2048,), dtype=np.float32)
    for bit in ecfp.GetOnBits():
        ecfp_arr[bit] = 1.0

    # 2. MACCS (166 位，RDKit 生成 167 位，第 0 位为冗余)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros((166,), dtype=np.float32)
    for bit in maccs.GetOnBits():
        if 1 <= bit <= 166:
            maccs_arr[bit - 1] = 1.0

    combined = np.concatenate([ecfp_arr, maccs_arr], axis=0)
    return combined, maccs_arr


def _balance_molecule_indices_by_spectra(
    spectrum_counts: Sequence[int], world_size: int
) -> list[tuple[int, int]]:
    """Assign equal molecule counts per rank while balancing total spectra."""
    molecule_count = len(spectrum_counts)
    if world_size < 1 or molecule_count < world_size:
        raise ValueError("按谱图数平衡分片要求 molecule_count >= world_size >= 1。")

    base_count, remainder = divmod(molecule_count, world_size)
    capacities = [base_count + int(rank < remainder) for rank in range(world_size)]
    assigned_indices: list[list[int]] = [[] for _ in range(world_size)]
    assigned_spectra = [0] * world_size
    # Longest-processing-time-first reduces stragglers; index stabilizes ties.
    ordered_indices = sorted(range(molecule_count), key=lambda index: (-int(spectrum_counts[index]), index))
    for molecule_index in ordered_indices:
        candidates = [rank for rank in range(world_size) if len(assigned_indices[rank]) < capacities[rank]]
        rank = min(candidates, key=lambda item: (assigned_spectra[item], len(assigned_indices[item]), item))
        assigned_indices[rank].append(molecule_index)
        assigned_spectra[rank] += int(spectrum_counts[molecule_index])

    assignments: list[tuple[int, int] | None] = [None] * molecule_count
    for rank, indices in enumerate(assigned_indices):
        for local_position, molecule_index in enumerate(indices):
            assignments[molecule_index] = (rank, local_position)
    if any(assignment is None for assignment in assignments):
        raise RuntimeError("分子谱图负载平衡分片未能分配全部分子。")
    return [assignment for assignment in assignments if assignment is not None]


class PretrainSpectraDataset(Dataset):
    """Legacy flat-spectrum dataset; the current training entry uses molecule groups."""

    def __init__(
        self,
        spectra_records: list[dict[str, Any]],
        molecule_dict: dict[str, dict[str, Any]],
        max_peaks: int = 60,
        multi_view: bool = True,
        augment_single: bool = True,
    ):
        """
        :param spectra_records: 质谱记录列表 (来自 all_spectra.jsonl 或 subsets_energy_adduct)
        :param molecule_dict: inchikey -> {"smiles": ..., "exact_mass": ..., ...}
        :param max_peaks: 单张谱图保留的最大峰数
        :param multi_view: 是否开启同分子多能量双视角采样
        :param augment_single: 对单谱分子是否开启数据增强构造第二视角
        """
        self.max_peaks = max_peaks
        self.multi_view = multi_view
        self.augment_single = augment_single

        # 1. 过滤并缓存分子指纹
        self.molecule_dict = molecule_dict
        self.fp_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        # 2. 收集有效质谱记录与同分子多能量索引
        self.records: list[dict[str, Any]] = []
        self.mol_to_spectra: dict[str, list[dict[str, Any]]] = {}
        for rec in spectra_records:
            ikey = rec.get("inchikey")
            if not ikey or ikey not in self.molecule_dict:
                continue
            self.records.append(rec)
            if ikey not in self.mol_to_spectra:
                self.mol_to_spectra[ikey] = []
            self.mol_to_spectra[ikey].append(rec)

        # 有效分子唯一键列表
        self.unique_inchikeys = list(self.mol_to_spectra.keys())

        # 3. 预计算分子指纹缓存 (常驻内存，彻底消除训练期的 RDKit CPU 瓶颈)
        for ikey in self.unique_inchikeys:
            self._get_fingerprints(ikey)

    def __len__(self) -> int:
        return len(self.records)

    def get_adduct_id(self, idx: int) -> int:
        """获取指定索引质谱的加合离子类别 ID。"""
        rec = self.records[idx]
        c = SpectrumCondition.from_record(rec)
        return c.adduct_id

    def _process_peaks(
        self,
        peaks_raw: Sequence[Mapping[str, Any]] | Sequence[Sequence[float]],
        augment: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """处理单张谱图的峰列表：归一化、降序截断并补零。

        :return: (S, peak_mask)，形状分别为 (max_peaks, 2) 与 (max_peaks,)
        """
        parsed_peaks: list[tuple[float, float]] = []
        if peaks_raw and isinstance(peaks_raw[0], dict):
            for p in peaks_raw:
                try:
                    mz = float(p.get("mz", 0.0))
                    intensity = float(p.get("intensity", 0.0))
                    if mz > 0.0 and intensity > 0.0:
                        parsed_peaks.append((mz, intensity))
                except (ValueError, TypeError):
                    continue
        else:
            for p in peaks_raw:
                try:
                    mz = float(p[0])
                    intensity = float(p[1])
                    if mz > 0.0 and intensity > 0.0:
                        parsed_peaks.append((mz, intensity))
                except (IndexError, ValueError, TypeError):
                    continue

        if not parsed_peaks:
            return np.zeros((self.max_peaks, 2), dtype=np.float32), np.zeros(self.max_peaks, dtype=bool)

        arr = np.array(parsed_peaks, dtype=np.float32)
        mz = arr[:, 0]
        intensity = arr[:, 1]

        # 强度归一化到基峰 1.0
        max_i = intensity.max()
        if max_i > 0:
            intensity = intensity / max_i

        # 按强度降序排列
        sort_idx = np.argsort(-intensity)
        mz = mz[sort_idx]
        intensity = intensity[sort_idx]

        # 截断
        if len(mz) > self.max_peaks:
            mz = mz[:self.max_peaks]
            intensity = intensity[:self.max_peaks]

        K = len(mz)
        S = np.zeros((self.max_peaks, 2), dtype=np.float32)
        peak_mask = np.zeros(self.max_peaks, dtype=bool)

        S[:K, 0] = mz
        S[:K, 1] = intensity
        peak_mask[:K] = True
        return S, peak_mask

    def _get_fingerprints(self, inchikey: str) -> tuple[np.ndarray, np.ndarray]:
        if inchikey in self.fp_cache:
            return self.fp_cache[inchikey]

        smiles = self.molecule_dict[inchikey].get("smiles", "")
        combined, maccs = compute_molecular_fingerprints(smiles)
        self.fp_cache[inchikey] = (combined, maccs)
        return combined, maccs

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # 抽取第一视角 S1 (当前真实的质谱记录)
        spec1 = self.records[idx]
        inchikey = spec1["inchikey"]
        spectra_list = self.mol_to_spectra[inchikey]

        S1, mask1 = self._process_peaks(spec1.get("peaks", []))
        cond1 = SpectrumCondition.from_record(spec1)
        if cond1.exact_mass <= 0.0 and inchikey in self.molecule_dict:
            try:
                cond1.exact_mass = float(self.molecule_dict[inchikey].get("exact_mass", 0.0))
            except (ValueError, TypeError):
                pass

        # 抽取或构造第二视角 S2
        if self.multi_view:
            if len(spectra_list) > 1:
                # 优先挑选不同碰撞能量或不同加合的谱图作为正样本
                cands = [s for s in spectra_list if s is not spec1]
                spec2 = random.choice(cands)
                S2, mask2 = self._process_peaks(spec2.get("peaks", []))
                cond2 = SpectrumCondition.from_record(spec2)
                if cond2.exact_mass <= 0.0 and inchikey in self.molecule_dict:
                    try:
                        cond2.exact_mass = float(self.molecule_dict[inchikey].get("exact_mass", 0.0))
                    except (ValueError, TypeError):
                        pass
            else:
                # 单谱分子：施加数据增强生成扰动谱作为视角 2
                S2, mask2 = self._process_peaks(spec1.get("peaks", []), augment=self.augment_single)
                cond2 = cond1
        else:
            S2, mask2, cond2 = None, None, None

        # 获取分子真实化学结构指纹
        fp_combined, maccs = self._get_fingerprints(inchikey)
        smiles = self.molecule_dict[inchikey].get("smiles", "")

        return {
            "inchikey": inchikey,
            "smiles": smiles,
            "S1": S1,
            "peak_mask1": mask1,
            "condition1": cond1,
            "S2": S2,
            "peak_mask2": mask2,
            "condition2": cond2,
            "molecule_fp": fp_combined,
            "maccs_fp": maccs,
        }


def pretrain_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Legacy flat-spectrum collator."""
    S1 = torch.from_numpy(np.stack([item["S1"] for item in batch], axis=0))
    mask1 = torch.from_numpy(np.stack([item["peak_mask1"] for item in batch], axis=0))
    cond1_list = [item["condition1"] for item in batch]
    conditions1 = collate_conditions(cond1_list)

    molecule_fp = torch.from_numpy(np.stack([item["molecule_fp"] for item in batch], axis=0))
    maccs_fp = torch.from_numpy(np.stack([item["maccs_fp"] for item in batch], axis=0))

    out: dict[str, Any] = {
        "S1": S1,
        "peak_mask1": mask1,
        "conditions1": conditions1,
        "molecule_fp": molecule_fp,
        "maccs_fp": maccs_fp,
        "smiles": [item["smiles"] for item in batch],
        "inchikeys": [item["inchikey"] for item in batch],
    }

    if batch[0]["S2"] is not None:
        S2 = torch.from_numpy(np.stack([item["S2"] for item in batch], axis=0))
        mask2 = torch.from_numpy(np.stack([item["peak_mask2"] for item in batch], axis=0))
        cond2_list = [item["condition2"] for item in batch]
        conditions2 = collate_conditions(cond2_list)
        out.update(
            S2=S2,
            peak_mask2=mask2,
            conditions2=conditions2,
        )

    return out


def _process_spectrum_peaks(peaks_raw: Sequence[Any], max_peaks: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse and normalize a single spectrum without constructing a paired view."""
    parsed: list[tuple[float, float]] = []
    for peak in peaks_raw or []:
        try:
            if isinstance(peak, Mapping):
                mz, intensity = float(peak.get("mz", 0.0)), float(peak.get("intensity", 0.0))
            else:
                mz, intensity = float(peak[0]), float(peak[1])
            if mz > 0.0 and intensity > 0.0:
                parsed.append((mz, intensity))
        except (IndexError, TypeError, ValueError):
            continue

    spectrum = np.zeros((max_peaks, 2), dtype=np.float32)
    peak_mask = np.zeros(max_peaks, dtype=bool)
    if not parsed:
        return spectrum, peak_mask

    arr = np.asarray(parsed, dtype=np.float32)
    intensity = arr[:, 1] / max(float(arr[:, 1].max()), 1e-12)
    order = np.argsort(-intensity)[:max_peaks]
    count = len(order)
    spectrum[:count, 0] = arr[order, 0]
    spectrum[:count, 1] = intensity[order]
    peak_mask[:count] = True
    return spectrum, peak_mask


class MoleculeBatchIterableDataset(IterableDataset):
    """Stream molecule groups, retaining all spectra and optionally sharding by DDP rank."""

    def __init__(
        self,
        split_path: str,
        molecule_dict: dict[str, dict[str, Any]],
        num_molecules: int,
        max_peaks: int = 64,
        molecules_per_batch: int = 16,
        shuffle: bool = False,
        seed: int = 42,
        max_records: int | None = None,
        shuffle_buffer_size: int = 128,
        rank: int = 0,
        world_size: int = 1,
        progress_label: str | None = None,
    ):
        super().__init__()
        self.split_path = split_path
        self.molecule_dict = molecule_dict
        self.num_molecules = int(num_molecules)
        self.max_peaks = int(max_peaks)
        self.molecules_per_batch = max(1, int(molecules_per_batch))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.max_records = max_records
        self.shuffle_buffer_size = max(1, int(shuffle_buffer_size))
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.progress_label = progress_label
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError(f"无效的分布式数据分片参数：rank={self.rank}, world_size={self.world_size}")
        if self.world_size > 1 and self.num_molecules < self.world_size:
            raise ValueError(
                f"训练分子数 {self.num_molecules} 少于 DDP 进程数 {self.world_size}，无法为每个进程分配数据。"
            )
        self.molecules_per_rank = self.num_molecules // self.world_size
        self.distributed_drop_count = self.num_molecules % self.world_size
        self._fingerprint_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.rank_spectrum_counts: list[int] = []
        self._rank_assignment: list[tuple[int, int]] | None = None
        if self.world_size > 1:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                assignment_payload: list[Any] = [None]
                if self.rank == 0:
                    assignment_payload[0] = (
                        self._build_rank_assignment(),
                        self.rank_spectrum_counts,
                    )
                torch.distributed.broadcast_object_list(assignment_payload, src=0)
                self._rank_assignment, self.rank_spectrum_counts = assignment_payload[0]
            else:
                # Keep direct construction usable in isolated sampler tests.
                self._rank_assignment = self._build_rank_assignment()

    def _build_rank_assignment(self) -> list[tuple[int, int]]:
        """Pre-count valid groups once, then balance rank loads by spectrum count."""
        from data_processing.prepare_nist20 import iter_json_object

        spectrum_counts: list[int] = []
        seen_spectra = 0
        progress_desc = (
            f"DDP 分片预统计 {Path(self.split_path).name}"
            if self.rank == 0 else None
        )
        for inchikey, molecule in iter_json_object(
            Path(self.split_path), progress_desc=progress_desc, progress_position=0
        ):
            spectra = molecule.get("spectra") or []
            if self.max_records is not None:
                remaining = int(self.max_records) - seen_spectra
                if remaining <= 0:
                    break
                spectra = spectra[:remaining]
            seen_spectra += len(spectra)
            structure = self.molecule_dict.get(inchikey)
            if spectra and structure is not None and structure.get("smiles"):
                spectrum_counts.append(len(spectra))

        if len(spectrum_counts) != self.num_molecules:
            raise RuntimeError(
                f"分布式分片预统计与结构索引不一致：预期 {self.num_molecules} 个有效分子，"
                f"实际读取 {len(spectrum_counts)} 个。"
            )
        assignments = _balance_molecule_indices_by_spectra(spectrum_counts, self.world_size)
        self.rank_spectrum_counts = [0] * self.world_size
        for (assigned_rank, _), count in zip(assignments, spectrum_counts):
            self.rank_spectrum_counts[assigned_rank] += int(count)
        return assignments

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (self.molecules_per_rank + self.molecules_per_batch - 1) // self.molecules_per_batch

    def _iter_groups(self, dropped_local_positions: dict[int, int] | None = None):
        from data_processing.prepare_nist20 import iter_json_object

        seen_spectra = 0
        valid_molecule_index = 0
        dropped_local_positions = dropped_local_positions or {}
        progress_desc = (
            f"{self.progress_label} Epoch {self.epoch:02d}"
            if self.progress_label else None
        )
        for inchikey, molecule in iter_json_object(
            Path(self.split_path), progress_desc=progress_desc, progress_position=1
        ):
            spectra = molecule.get("spectra") or []
            if self.max_records is not None:
                remaining = int(self.max_records) - seen_spectra
                if remaining <= 0:
                    break
                spectra = spectra[:remaining]
            seen_spectra += len(spectra)
            if not spectra:
                continue

            structure = self.molecule_dict.get(inchikey)
            if structure is None or not structure.get("smiles"):
                continue

            current_molecule_index = valid_molecule_index
            valid_molecule_index += 1
            if self._rank_assignment is None:
                assigned_rank = current_molecule_index % self.world_size
                local_position = current_molecule_index // self.world_size
            else:
                assigned_rank, local_position = self._rank_assignment[current_molecule_index]
            if (
                assigned_rank in dropped_local_positions
                and dropped_local_positions[assigned_rank] == local_position
            ):
                continue
            if assigned_rank != self.rank:
                continue

            exact_mass = float(structure.get("exact_mass", 0.0) or 0.0)
            prepared_spectra = []
            for spectrum in spectra:
                record = dict(spectrum)
                record["inchikey"] = inchikey
                record["exact_mass"] = exact_mass
                S, mask = _process_spectrum_peaks(record.get("peaks", []), self.max_peaks)
                condition = SpectrumCondition.from_record(record)
                if condition.exact_mass <= 0.0:
                    condition.exact_mass = exact_mass
                prepared_spectra.append({"S": S, "peak_mask": mask, "condition": condition})
            if inchikey not in self._fingerprint_cache:
                fp, maccs = compute_molecular_fingerprints(str(structure["smiles"]))
                self._fingerprint_cache[inchikey] = (fp.astype(np.uint8), maccs.astype(np.uint8))
            fp, maccs = self._fingerprint_cache[inchikey]
            yield {
                "inchikey": inchikey,
                "smiles": str(structure["smiles"]),
                "exact_mass": exact_mass,
                "spectra": prepared_spectra,
                "molecule_fp": fp,
                "maccs_fp": maccs,
            }

        if valid_molecule_index != self.num_molecules:
            raise RuntimeError(
                f"数据分片计数与索引统计不一致：预期 {self.num_molecules} 个有效分子，"
                f"实际读取到 {valid_molecule_index} 个；请检查 max_records 与结构映射。"
            )

    def _shuffled_groups(self, dropped_local_positions: dict[int, int] | None = None):
        groups = iter(self._iter_groups(dropped_local_positions))
        if not self.shuffle:
            yield from groups
            return

        rng = random.Random(self.seed + self.epoch)
        buffer: list[dict[str, Any]] = []
        for _ in range(self.shuffle_buffer_size):
            try:
                buffer.append(next(groups))
            except StopIteration:
                break
        for group in groups:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = group
        rng.shuffle(buffer)
        yield from buffer

    def __iter__(self):
        batch: list[dict[str, Any]] = []
        dropped_local_positions: dict[int, int] = {}
        if self.distributed_drop_count:
            rng = random.Random(self.seed + self.epoch)
            extra_rank_count = self.distributed_drop_count
            extra_rank_size = self.molecules_per_rank + 1
            dropped_local_positions = {
                rank: rng.randrange(extra_rank_size)
                for rank in range(extra_rank_count)
            }
        for group in self._shuffled_groups(dropped_local_positions):
            batch.append(group)
            if len(batch) >= self.molecules_per_batch:
                yield pretrain_collate_molecule_groups(batch)
                batch = []
        if batch:
            yield pretrain_collate_molecule_groups(batch)


def pretrain_collate_molecule_groups(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Flatten spectra for the encoder while retaining unique molecule group ids."""
    spectra = [spectrum for group in groups for spectrum in group["spectra"]]
    spectrum_to_molecule = torch.tensor(
        [mol_index for mol_index, group in enumerate(groups) for _ in group["spectra"]],
        dtype=torch.long,
    )
    conditions = [spectrum["condition"] for spectrum in spectra]
    # S1 is a legacy batch key: it contains every spectrum from these molecule
    # groups. This active grouped path does not construct paired S1/S2 views.
    return {
        "S1": torch.from_numpy(np.stack([spectrum["S"] for spectrum in spectra])),
        "peak_mask1": torch.from_numpy(np.stack([spectrum["peak_mask"] for spectrum in spectra])),
        "conditions1": collate_conditions(conditions),
        "energy_signatures": [condition.energy_signature for condition in conditions],
        "spectrum_to_molecule": spectrum_to_molecule,
        "molecule_fp": torch.from_numpy(np.stack([group["molecule_fp"] for group in groups]).astype(np.float32)),
        "maccs_fp": torch.from_numpy(np.stack([group["maccs_fp"] for group in groups]).astype(np.float32)),
        "molecule_mass": torch.tensor([group["exact_mass"] for group in groups], dtype=torch.float32),
        "smiles": [group["smiles"] for group in groups],
        "inchikeys": [group["inchikey"] for group in groups],
        "spectrum_inchikeys": [group["inchikey"] for group in groups for _ in group["spectra"]],
        "group_sizes": [len(group["spectra"]) for group in groups],
    }


class AdductBatchSampler(Sampler[list[int]]):
    """Legacy flat-spectrum adduct sampler; not used by the grouped trainer.

    保证每个批次内包含若干个加合类别，且每个类别均有若干个样本实例 (如 16 类别 x 4 样本 = 64 批次大小)，
    为步骤 4 的同加合状态监督对比损失 (loss_adduct_supcon) 提供充足且稳定的同类别正样本对。
    """

    def __init__(
        self,
        dataset: PretrainSpectraDataset,
        batch_size: int = 64,
        samples_per_adduct: int = 4,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.samples_per_adduct = min(samples_per_adduct, batch_size)
        self.num_adducts_per_batch = max(1, batch_size // self.samples_per_adduct)
        self.actual_batch_size = self.num_adducts_per_batch * self.samples_per_adduct
        self.shuffle = shuffle
        self.drop_last = drop_last

        # 构建 adduct_id -> [sample_indices] 倒排索引
        self.adduct_to_indices: dict[int, list[int]] = {}
        for idx in range(len(dataset)):
            aid = dataset.get_adduct_id(idx)
            if aid not in self.adduct_to_indices:
                self.adduct_to_indices[aid] = []
            self.adduct_to_indices[aid].append(idx)

        # 优先保留样本数充足的加合类型
        self.valid_adducts = [
            aid for aid, indices in self.adduct_to_indices.items()
            if len(indices) >= 2
        ]
        if not self.valid_adducts:
            self.valid_adducts = list(self.adduct_to_indices.keys())

    def __iter__(self):
        adduct_pools = {aid: list(indices) for aid, indices in self.adduct_to_indices.items()}
        if self.shuffle:
            for aid in adduct_pools:
                random.shuffle(adduct_pools[aid])

        total_samples = len(self.dataset)
        num_batches = total_samples // self.actual_batch_size

        for _ in range(num_batches):
            batch_indices: list[int] = []
            if len(self.valid_adducts) >= self.num_adducts_per_batch:
                selected_adducts = random.sample(self.valid_adducts, self.num_adducts_per_batch)
            else:
                selected_adducts = random.choices(self.valid_adducts, k=self.num_adducts_per_batch)

            for aid in selected_adducts:
                pool = adduct_pools[aid]
                if len(pool) < self.samples_per_adduct:
                    pool = list(self.adduct_to_indices[aid])
                    random.shuffle(pool)
                    adduct_pools[aid] = pool

                for _ in range(self.samples_per_adduct):
                    if pool:
                        batch_indices.append(pool.pop())
                    else:
                        batch_indices.append(random.choice(self.adduct_to_indices[aid]))

            if self.shuffle:
                random.shuffle(batch_indices)
            yield batch_indices

    def __len__(self) -> int:
        return len(self.dataset) // self.actual_batch_size


# =============================================================================
# 高效数据加载工具函数 (Data Loading Helpers)
# =============================================================================

def load_molecule_index(path: str = "data/processed data/molecule_structures.jsonl") -> dict[str, dict[str, Any]]:
    """加载已解析的分子结构索引。"""
    molecules: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            ikey = item.get("inchikey")
            if ikey:
                molecules[ikey] = item
    return molecules


def load_spectra_from_subsets(
    data_root: str = "data/processed data",
    top_k_subsets: int = 50,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """从 subset_index.csv 中按谱图数量由高到低加载最核心的 Top-K 加合/能量子集。

    这是一种兼顾代表性与高效训练的最佳实践（例如前 50 个子集涵盖十余万张最具代表性的谱图）。
    """
    csv_path = os.path.join(data_root, "subset_index.csv")
    df = pd.read_csv(csv_path)

    # 排序取谱图最多的子集
    df_sorted = df.sort_values(by="spectrum_count", ascending=False)
    selected_subsets = df_sorted.head(top_k_subsets)

    records: list[dict[str, Any]] = []
    for _, row in selected_subsets.iterrows():
        rel_path = str(row["relative_path"]).replace("\\", "/")
        full_path = os.path.join(data_root, rel_path)
        if not os.path.exists(full_path):
            continue

        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                records.append(json.loads(line))
                if max_records and len(records) >= max_records:
                    return records
    return records


def load_spectra_from_file(
    file_path: str,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """直接从单个 .jsonl 文件 (如全量 all_spectra.jsonl) 加载谱图记录。"""
    records: list[dict[str, Any]] = []
    total_est = max_records if max_records else (1026712 if "all_spectra" in os.path.basename(file_path) else None)
    with open(file_path, "r", encoding="utf-8") as f:
        pbar = tqdm(f, total=total_est, desc=">> 读取并解析实验质谱", unit="条", mininterval=0.5)
        for line in pbar:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if max_records and len(records) >= max_records:
                break
        pbar.close()
    return records


def load_split_molecule_index(
    split_paths: Mapping[str, str],
    sdf_path: str,
    max_spectra_by_split: Mapping[str, int | None] | None = None,
    show_progress: bool = False,
    progress_position: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    """Recover canonical structures for the existing split JSON files via NIST SDF IDs."""
    from data_processing.prepare_nist20 import iter_json_object, recover_target_smiles

    nistno_to_key: dict[str, str] = {}
    id_to_key: dict[str, str] = {}
    ambiguous_ids: set[str] = set()
    split_stats: dict[str, dict[str, int]] = {}
    split_key_spectrum_counts: dict[str, dict[str, int]] = {}
    wanted_keys: set[str] = set()

    for split_name, split_path in split_paths.items():
        molecules = 0
        spectra_count = 0
        key_spectrum_counts: dict[str, int] = {}
        progress_desc = f"扫描 {split_name}.json" if show_progress else None
        for inchikey, molecule in iter_json_object(
            Path(split_path),
            progress_desc=progress_desc,
            progress_position=progress_position,
        ):
            molecule_spectra = molecule.get("spectra", [])
            limit = (max_spectra_by_split or {}).get(split_name)
            if limit is not None:
                remaining = int(limit) - spectra_count
                if remaining <= 0:
                    break
                molecule_spectra = molecule_spectra[:remaining]
            if not molecule_spectra:
                continue
            wanted_keys.add(inchikey)
            molecules += 1
            key_spectrum_counts[inchikey] = len(molecule_spectra)
            for spectrum in molecule_spectra:
                spectra_count += 1
                nistno = str(spectrum.get("nistno") or "").strip()
                spectrum_id = str(spectrum.get("id") or "").strip()
                if nistno:
                    previous = nistno_to_key.setdefault(nistno, inchikey)
                    if previous != inchikey:
                        raise ValueError(f"NISTNO 对应多个分子：{nistno}")
                if spectrum_id:
                    previous = id_to_key.get(spectrum_id)
                    if previous is None and spectrum_id not in ambiguous_ids:
                        id_to_key[spectrum_id] = inchikey
                    elif previous != inchikey:
                        id_to_key.pop(spectrum_id, None)
                        ambiguous_ids.add(spectrum_id)
        split_stats[split_name] = {"molecules": molecules, "spectra": spectra_count}
        split_key_spectrum_counts[split_name] = key_spectrum_counts

    split_key_sets = {
        name: set(key_counts)
        for name, key_counts in split_key_spectrum_counts.items()
    }
    split_names = list(split_key_sets)
    for left_index, left_name in enumerate(split_names):
        for right_name in split_names[left_index + 1:]:
            overlap = split_key_sets[left_name].intersection(split_key_sets[right_name])
            if overlap:
                examples = sorted(overlap)[:5]
                raise ValueError(
                    f"分子级数据划分存在 InChIKey 交叉：{left_name}/{right_name}，"
                    f"共 {len(overlap)} 个；示例={examples}。请先修复 split，避免数据泄漏。"
                )

    if not os.path.isfile(sdf_path):
        raise FileNotFoundError(f"找不到用于恢复 SMILES 的 NIST SDF：{sdf_path}")
    smiles_map, invalid_reasons = recover_target_smiles(
        Path(sdf_path),
        nistno_to_key,
        id_to_key,
        wanted_inchikeys=wanted_keys,
        progress_desc="扫描 NIST SDF 并恢复结构" if show_progress else None,
        progress_position=progress_position,
    )
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
    except ImportError as exc:
        raise RuntimeError("训练分子 Transformer 需要 RDKit 以从 NIST SDF 恢复分子结构。") from exc

    molecule_dict: dict[str, dict[str, Any]] = {}
    invalid_smiles_keys: set[str] = set()
    smiles_items = smiles_map.items()
    if show_progress:
        smiles_items = tqdm(
            smiles_items,
            total=len(smiles_map),
            desc="RDKit 校验并规范化 SMILES",
            unit="分子",
            position=progress_position,
            dynamic_ncols=True,
            leave=False,
        )
    for inchikey, smiles in smiles_items:
        if not isinstance(smiles, str) or not smiles.strip():
            invalid_smiles_keys.add(inchikey)
            continue
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            invalid_smiles_keys.add(inchikey)
            continue
        molecule_dict[inchikey] = {
            "inchikey": inchikey,
            "smiles": Chem.MolToSmiles(molecule, canonical=True),
            "exact_mass": float(Descriptors.ExactMolWt(molecule)),
            "structure_source": "NIST20 SDF",
        }

    for split_name, split_path in split_paths.items():
        valid_keys = set(split_key_spectrum_counts[split_name]).intersection(molecule_dict)
        invalid_keys = set(split_key_spectrum_counts[split_name]).intersection(invalid_smiles_keys)
        valid_molecules = len(valid_keys)
        valid_spectra = sum(split_key_spectrum_counts[split_name][key] for key in valid_keys)
        split_stats[split_name]["valid_molecules"] = valid_molecules
        split_stats[split_name]["valid_spectra"] = valid_spectra
        split_stats[split_name]["invalid_smiles"] = len(invalid_keys)
        split_stats[split_name]["missing_structures"] = (
            split_stats[split_name]["molecules"] - valid_molecules - len(invalid_keys)
        )

    missing_count = len(wanted_keys.difference(molecule_dict))
    if missing_count:
        examples = list(sorted(wanted_keys.difference(molecule_dict)))[:5]
        print(
            f"警告：{missing_count} 个划分分子无法从 SDF 恢复有效结构，将跳过；示例={examples}",
            flush=True,
        )
    if invalid_reasons:
        print(f"SDF 结构恢复未通过校验的分子数：{len(invalid_reasons)}", flush=True)
    if invalid_smiles_keys:
        examples = sorted(invalid_smiles_keys)[:5]
        print(
            f"RDKit 无法解析 {len(invalid_smiles_keys)} 个恢复出的 SMILES；这些分子已排除。示例={examples}",
            flush=True,
        )
    return molecule_dict, split_stats


def count_valid_molecule_groups(
    split_path: str,
    molecule_dict: Mapping[str, Mapping[str, Any]],
    max_records: int | None = None,
) -> int:
    """Count molecule groups that the streaming dataset will emit."""
    from data_processing.prepare_nist20 import iter_json_object

    group_count = 0
    seen_spectra = 0
    for inchikey, molecule in iter_json_object(Path(split_path)):
        if inchikey not in molecule_dict or not molecule_dict[inchikey].get("smiles"):
            continue
        spectra_count = len(molecule.get("spectra") or [])
        if max_records is not None:
            remaining = int(max_records) - seen_spectra
            if remaining <= 0:
                break
            spectra_count = min(spectra_count, remaining)
        if spectra_count:
            group_count += 1
            seen_spectra += spectra_count
        if max_records is not None and seen_spectra >= int(max_records):
            break
    return group_count
