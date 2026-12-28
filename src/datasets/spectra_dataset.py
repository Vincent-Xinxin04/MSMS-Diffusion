"""NIST20 原始 train/validation JSON 的谱图编码器数据管道。"""

from __future__ import annotations

import json
import mmap
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La "
    "Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi "
    "Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt "
    "Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
ELEMENT_INDEX = {element: i + 1 for i, element in enumerate(ELEMENTS)}
ELEMENT_INDEX["D"] = 119
FORMULA_DIM = 120
FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
GROUP_RE = re.compile(rb'(?m)^  "([^"\r\n]+)": \{')
FORMULA_LINE_RE = re.compile(rb'(?m)^    "formula": "([^"\r\n]+)"')
NCE_RE = re.compile(r"NCE\s*=\s*([\d.]+)\s*%", re.I)
EV_RE = re.compile(r"([\d.]+)\s*eV", re.I)
PRECURSOR_RE = re.compile(r"^\[(\d*)M[^\]]*\](\d*)([+-])$")


def encode_formula(formula: str) -> np.ndarray:
    """完整元素计数；不依赖 SDF/SMILES，也不截断罕见元素。"""
    parts = FORMULA_RE.findall(formula)
    if not parts or "".join(e + n for e, n in parts) != formula:
        raise ValueError(f"无法解析分子式: {formula!r}")
    result = np.zeros(FORMULA_DIM, np.float32)
    for element, count in parts:
        if element not in ELEMENT_INDEX:
            raise ValueError(f"未知元素: {element!r}")
        result[ELEMENT_INDEX[element]] += int(count or 1)
    return np.log1p(result)


def parse_energy(value: object) -> np.ndarray:
    """NCE、eV 和无单位数值分别编码，各自保留是否出现标记。"""
    result = np.zeros(6, np.float32)
    text = ("" if value is None else str(value)).strip()
    nce, ev = NCE_RE.search(text), EV_RE.search(text)
    if nce:
        result[0], result[3] = min(float(nce.group(1)) / 100, 2), 1
    if ev:
        result[1], result[4] = min(float(ev.group(1)) / 200, 2), 1
    if not nce and not ev:
        try:
            result[2], result[5] = min(float(text) / 200, 2), 1
        except ValueError:
            pass
    return result


def parse_precursor(record: dict) -> np.ndarray:
    """保留观测前体质量、可解析的电荷和分子数；不猜测碎片电荷。"""
    result = np.zeros(5, np.float32)
    try:
        mz = float(record.get("precursor_mz") or 0)
    except (TypeError, ValueError):
        mz = 0
    if np.isfinite(mz) and mz > 0:
        result[0], result[1] = mz / 1000, 1
    match = PRECURSOR_RE.fullmatch(str(record.get("precursor_type") or "").strip())
    if match:
        multiplier = int(match.group(1) or 1)
        charge = int(match.group(2) or 1) * (1 if match.group(3) == "+" else -1)
        result[2], result[3], result[4] = charge / 4, multiplier / 4, 1
    return result


def instrument_id(value: object) -> int:
    name = str(value or "").upper()
    if name == "HCD":
        return 1
    if "Q-TOF" in name or "QTOF" in name:
        return 2
    if "IT-FT" in name or "ION TRAP" in name:
        return 3
    return 0


def select_peaks(raw: list, max_peaks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """强度优先并覆盖质量区间；输出原始 peak_index 以便逐峰表示回溯。"""
    valid = []
    for index, peak in enumerate(raw):
        try:
            mz, intensity = float(peak[0]), float(peak[1])
        except (IndexError, TypeError, ValueError):
            continue
        if np.isfinite(mz) and np.isfinite(intensity) and mz > 0 and intensity > 0:
            valid.append((index, mz, intensity))
    values = np.zeros((max_peaks, 2), np.float32)
    mask = np.zeros(max_peaks, bool)
    indices = np.full(max_peaks, -1, np.int32)
    if not valid:
        return values, mask, indices
    valid.sort(key=lambda row: (-row[2], row[0]))
    if len(valid) > max_peaks:
        top_count = max(1, 3 * max_peaks // 4)
        remaining = sorted(valid[top_count:], key=lambda row: row[1])
        positions = np.linspace(0, len(remaining) - 1, max_peaks - top_count, dtype=int)
        chosen = valid[:top_count] + [remaining[i] for i in positions]
    else:
        chosen = valid
    chosen.sort(key=lambda row: (row[1], row[0]))
    maximum = valid[0][2]
    for slot, (source_index, mz, intensity) in enumerate(chosen):
        values[slot] = (mz, intensity / maximum)
        mask[slot] = True
        indices[slot] = source_index
    return values, mask, indices


def prepare_spectrum(record: dict, formula: str, max_peaks: int, formula_vector: np.ndarray | None = None) -> dict | None:
    if record.get("spectrum_type") not in (None, "MS2"):
        return None
    peaks, mask, indices = select_peaks(record.get("peaks") or [], max_peaks)
    if not mask.any():
        return None
    return {
        "peaks": peaks, "peak_mask": mask, "peak_index": indices,
        "formula": formula_vector if formula_vector is not None else encode_formula(formula),
        "formula_text": formula,
        "precursor": parse_precursor(record),
        "energy": parse_energy(record.get("collision_energy")),
        "instrument": instrument_id(record.get("instrument_type")),
        "ion_mode": {"P": 1, "N": 2}.get(str(record.get("ion_mode") or "").upper(), 0),
        "precursor_type": str(record.get("precursor_type") or ""),
        "instrument_type": str(record.get("instrument_type") or ""),
        "energy_text": str(record.get("collision_energy") or ""),
    }


@dataclass(frozen=True)
class GroupRef:
    inchikey: str
    formula: str
    start: int
    end: int


class RawSpectrumSplit:
    """对现有分子组 JSON 建轻量索引；读取时仅解析当前分子，避免加载 2 GB 文件。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        matches = list(GROUP_RE.finditer(self._map))
        last_end = self._map.rfind(b"\n}")
        if not matches or last_end < 0:
            self.close()
            raise ValueError(f"无效的 NIST20 分子组 JSON: {self.path}")
        self.refs = []
        for i, match in enumerate(matches):
            start = match.end() - 1
            end = matches[i + 1].start() if i + 1 < len(matches) else last_end
            found = FORMULA_LINE_RE.search(self._map, start, min(end, start + 8192))
            if found is None:
                self.close()
                raise ValueError(f"分子组缺少 formula: {match.group(1)!r}")
            self.refs.append(GroupRef(match.group(1).decode(), found.group(1).decode(), start, end))
        self.n_ms2 = sum(1 for _ in re.finditer(rb'"spectrum_type": "MS2"', self._map))
        self._prepared_cache: dict[tuple[int, int], list[dict]] = {}

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, index: int) -> dict:
        ref = self.refs[index]
        record = json.loads(self._map[ref.start:ref.end].rstrip(b",\r\n \t"))
        if record.get("inchikey") != ref.inchikey:
            raise ValueError(f"索引和记录不一致: {ref.inchikey}")
        return record

    def prepared_spectra(self, index: int, max_peaks: int, *, cache: bool) -> list[dict]:
        key = (index, max_peaks)
        if cache and key in self._prepared_cache:
            return self._prepared_cache[key]
        molecule = self[index]
        formula = molecule["formula"]
        vector = encode_formula(formula)
        spectra = [prepare_spectrum(row, formula, max_peaks, vector)
                   for row in molecule.get("spectra", [])]
        prepared = [row for row in spectra if row is not None]
        if cache:
            self._prepared_cache[key] = prepared
        return prepared

    def close(self) -> None:
        if hasattr(self, "_prepared_cache"):
            self._prepared_cache.clear()
        if hasattr(self, "_map") and not self._map.closed:
            self._map.close()
        if hasattr(self, "_file") and not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def formula_group_order(refs: list[GroupRef], seed: int, max_groups: int | None = None) -> list[int]:
    """同式异构体相邻入批，同时每个 epoch 打乱分子式及其成员。"""
    rng = random.Random(seed)
    grouped: dict[str, list[int]] = {}
    for index, ref in enumerate(refs):
        grouped.setdefault(ref.formula, []).append(index)
    formulas = list(grouped)
    rng.shuffle(formulas)
    order = []
    for formula in formulas:
        indices = grouped[formula]
        rng.shuffle(indices)
        order.extend(indices)
    return order if max_groups is None else order[:max_groups]


def pair_spectra(spectra: list[dict], rng: random.Random) -> list[tuple[int, int]]:
    """每张谱图至少出现一次，优先配对同前体/同仪器的不同能量谱。"""
    by_condition: dict[tuple[str, str, int], list[int]] = {}
    for index, item in enumerate(spectra):
        key = (item["precursor_type"], item["instrument_type"], item["ion_mode"])
        by_condition.setdefault(key, []).append(index)
    pairs, leftovers = [], []
    for indices in by_condition.values():
        rng.shuffle(indices)
        while len(indices) >= 2:
            first = indices.pop()
            distinct = next(
                (position for position, other in enumerate(indices)
                 if spectra[other]["energy_text"] != spectra[first]["energy_text"]),
                len(indices) - 1,
            )
            second = indices.pop(distinct)
            pairs.append((first, second))
        if indices:
            leftovers.append(indices.pop())
    rng.shuffle(leftovers)
    pairs.extend((leftovers[i], leftovers[i + 1]) for i in range(0, len(leftovers) - 1, 2))
    if len(leftovers) % 2:
        index = leftovers[-1]
        other = rng.choice([i for i in range(len(spectra)) if i != index]) if len(spectra) > 1 else index
        pairs.append((index, other))
    rng.shuffle(pairs)
    return pairs


def iter_spectrum_batches(
    split: RawSpectrumSplit, *, epoch: int, seed: int, molecules_per_batch: int,
    max_peaks: int, max_groups: int | None = None, cache_prepared: bool = False,
) -> Iterator[list[tuple[str, dict, dict, bool]]]:
    """分子轮转采样；每轮遍历所有有效 MS2，不同时装入一个分子的全部谱图。"""
    rng = random.Random(seed + 1009 * epoch)
    if max_groups is None:
        order = formula_group_order(split.refs, seed + 1009 * epoch)
    else:
        # 小规模运行的分子子集跨 epoch 固定，只改变子集内部顺序。
        selected = set(formula_group_order(split.refs, seed, max_groups))
        order = [index for index in formula_group_order(split.refs, seed + 1009 * epoch)
                 if index in selected]
    cursor = 0

    def next_group():
        nonlocal cursor
        while cursor < len(order):
            index = order[cursor]
            cursor += 1
            spectra = split.prepared_spectra(index, max_peaks, cache=cache_prepared)
            if spectra:
                return (split.refs[index].inchikey, spectra, pair_spectra(spectra, rng))
        return None

    active = []
    while len(active) < molecules_per_batch:
        group = next_group()
        if group is None:
            break
        active.append(group)
    while active:
        batch, replacement = [], []
        for key, spectra, pending in active:
            first, second = pending.pop()
            batch.append((key, spectra[first], spectra[second], first == second))
            if pending:
                replacement.append((key, spectra, pending))
            else:
                group = next_group()
                if group is not None:
                    replacement.append(group)
        yield batch
        active = replacement


def collate_spectrum_pairs(pairs: list[tuple[str, dict, dict, bool]]) -> dict:
    flat = [s for _, first, second, _ in pairs for s in (first, second)]
    return {
        "peaks": np.stack([s["peaks"] for s in flat]),
        "peak_mask": np.stack([s["peak_mask"] for s in flat]),
        "peak_index": np.stack([s["peak_index"] for s in flat]),
        "formula": np.stack([s["formula"] for s in flat]),
        "precursor": np.stack([s["precursor"] for s in flat]),
        "energy": np.stack([s["energy"] for s in flat]),
        "instrument": np.asarray([s["instrument"] for s in flat], dtype=np.int64),
        "ion_mode": np.asarray([s["ion_mode"] for s in flat], dtype=np.int64),
        "inchikeys": [key for key, _, _, _ in pairs],
        "formula_strings": [first["formula_text"] for _, first, _, _ in pairs],
        "duplicated": np.asarray([dup for _, _, _, dup in pairs], dtype=bool),
        "metadata": flat,
    }
