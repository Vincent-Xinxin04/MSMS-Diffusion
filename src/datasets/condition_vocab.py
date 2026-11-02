"""加合离子与碰撞能量标准化分类体系与数值工具。

包含：
1. Top-K 规范加合离子词表 (Canonical Adduct Vocabulary) 及电荷/极性映射
2. 碰撞能量 (Collision Energy) 连续归一化与离散分级 (Low/Mid/High)
3. 谱图条件元数据结构与 Tensor 转换器
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn

# =============================================================================
# 1. 加合离子分类体系 (Top Canonical Adducts)
# =============================================================================

# 从 NIST20 全量数据统计出的最常用规范加合离子列表（覆盖 >98% 的有效质谱谱图）
CANONICAL_ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+H-H2O]+",
    "[M+Na]+",
    "[2M+H]+",
    "[M+H+2i]+",
    "[2M-H]-",
    "[M+H-2H2O]+",
    "[M+H-NH3]+",
    "[M-H-CO2]-",
    "[M+2H]2+",
    "[M-H-H2O]-",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+CHO2]-",
    "[M-H+2i]-",
    "[M+H-CH2O2]+",
    "[M+H-C2H4O2]+",
    "[M+H-C4H8]+",
    "[M-2H]2-",
    "[M+H-3H2O]+",
    "[M+H-CH4O]+",
    "[M+H-C2H4]+",
    "[M+2Na-H]+",
    "[M+H-H2O+2i]+",
    "[M+H-C2H2O]+",
    "[M-H-CH3]-",
    "[M+H-CO]+",
    "[M+H-C3H6]+",
    "[M+H-C2H6O]+",
    "[M+H-CH3]+",
    "[M+H-HF]+",
    "[Cat]+",
    "[2M-H+2i]-",
    "[M+H-C6H10O5]+",
    "[M+K]+",
    "[M+CH3COO]-",
    "[2M+Na]+",
    "[M-H2O-H]-",
    "[M+HCOO]-",
    "[M+2H+2i]2+",
    "[3M+H]+",
    "[3M-H]-",
    "[M-2H+2i]2-",
    "[M+3H]3+",
    "[M-3H]3-",
    "[UNK]",  # 未知/长尾加合
]

ADDUCT2ID: dict[str, int] = {adduct: i for i, adduct in enumerate(CANONICAL_ADDUCTS)}
ID2ADDUCT: dict[int, str] = {i: adduct for i, adduct in enumerate(CANONICAL_ADDUCTS)}
UNK_ADDUCT_ID: int = ADDUCT2ID["[UNK]"]
NUM_ADDUCT_CLASSES: int = len(CANONICAL_ADDUCTS)

# 极性映射
ION_MODE_POS: int = 0
ION_MODE_NEG: int = 1
ION_MODE_UNK: int = 2


def parse_ion_mode(raw: Any) -> int:
    """解析正负离子极性 (0: positive, 1: negative, 2: unknown)。"""
    if raw is None:
        return ION_MODE_UNK
    s = str(raw).strip().lower()
    if s in {"positive", "pos", "p", "+", "1"}:
        return ION_MODE_POS
    if s in {"negative", "neg", "n", "-", "-1"}:
        return ION_MODE_NEG
    return ION_MODE_UNK


def map_adduct_to_id(precursor_type: str | None, ion_mode: int | None = None) -> int:
    """将前体加合离子字符串映射为类别 ID。"""
    if not precursor_type:
        return UNK_ADDUCT_ID
    cleaned = str(precursor_type).strip()
    if cleaned in ADDUCT2ID:
        return ADDUCT2ID[cleaned]
    # 尝试不区分大小写
    cleaned_lower = cleaned.lower()
    for ad, idx in ADDUCT2ID.items():
        if ad.lower() == cleaned_lower:
            return idx
    return UNK_ADDUCT_ID


# =============================================================================
# 2. 碰撞能量标准化体系 (Collision Energy Taxonomy)
# =============================================================================

# 能量模式 Flag
ENERGY_FLAG_EV: int = 0       # 绝对能量 (eV)
ENERGY_FLAG_NCE: int = 1      # 归一化碰撞能量 (NCE %)
ENERGY_FLAG_OTHER: int = 2    # 电压或其他模式

# 能量粗等级分类 (Coarse Energy Regime)
ENERGY_REGIME_LOW: int = 0    # 低能: <15 eV 或 <20% NCE (母峰强，轻度中性丢失)
ENERGY_REGIME_MID: int = 1    # 中能: 15~35 eV 或 20%~50% NCE (特征指纹区)
ENERGY_REGIME_HIGH: int = 2   # 高能: >35 eV 或 >50% NCE (深度骨架破碎)
NUM_ENERGY_REGIMES: int = 3

EV_REGEX = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*eV\b", re.I)
NCE_REGEX = re.compile(r"NCE\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%?", re.I)
NUMERIC_REGEX = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*$")
EV_NORMALIZATION_SCALE: float = 100.0
NCE_NORMALIZATION_SCALE: float = 130.0


def _extract_energy_values(
    energy_raw: Any = None,
    energy_ev: float | None = None,
    energy_nce: float | None = None,
    energy_group: str | None = None,
) -> tuple[float | None, float | None]:
    """Return validated raw eV and NCE values without clipping their identities."""
    def valid_number(value: Any) -> float | None:
        try:
            number = float(value)
        except (ValueError, TypeError):
            return None
        return number if np.isfinite(number) and number >= 0.0 else None

    ev_val = valid_number(energy_ev)
    nce_val = valid_number(energy_nce)
    text = f"{energy_group or ''} {energy_raw or ''}".strip()

    if ev_val is None and text:
        match = EV_REGEX.search(text)
        if match:
            ev_val = valid_number(match.group(1))
    if nce_val is None and text:
        match = NCE_REGEX.search(text)
        if match:
            nce_val = valid_number(match.group(1))

    # A bare numeric collision-energy value has historically meant eV.
    if ev_val is None and nce_val is None and text:
        match = NUMERIC_REGEX.search(text)
        if match:
            ev_val = valid_number(match.group(1))
    return ev_val, nce_val


def parse_energy(
    energy_raw: Any = None,
    energy_ev: float | None = None,
    energy_nce: float | None = None,
    energy_group: str | None = None,
) -> tuple[float, int, int]:
    """解析碰撞能量，输出标准化三元组。

    :return: (norm_val, regime, flag)
        - norm_val: 归一化连续能量 [0, 1]
        - regime: 离散等级 (0: Low, 1: Mid, 2: High)
        - flag: 模式标识 (0: eV, 1: NCE, 2: other)
    """
    ev_val, nce_val = _extract_energy_values(
        energy_raw=energy_raw,
        energy_ev=energy_ev,
        energy_nce=energy_nce,
        energy_group=energy_group,
    )

    if ev_val is not None:
        # A bounded monotonic transform preserves values above the typical range.
        norm_val = float(ev_val / (ev_val + EV_NORMALIZATION_SCALE))
        flag = ENERGY_FLAG_EV
        if ev_val < 15.0:
            regime = ENERGY_REGIME_LOW
        elif ev_val <= 35.0:
            regime = ENERGY_REGIME_MID
        else:
            regime = ENERGY_REGIME_HIGH
        return norm_val, regime, flag

    if nce_val is not None:
        # NCE can reach 130%; this transform keeps 100 and 130 distinct and
        # remains non-saturating for finite values above that range.
        norm_val = float(nce_val / (nce_val + NCE_NORMALIZATION_SCALE))
        flag = ENERGY_FLAG_NCE
        if nce_val < 20.0:
            regime = ENERGY_REGIME_LOW
        elif nce_val <= 50.0:
            regime = ENERGY_REGIME_MID
        else:
            regime = ENERGY_REGIME_HIGH
        return norm_val, regime, flag

    # 数值占位保持旧接口兼容；energy_valid=False 明确表示缺失，不能当真实 25 eV。
    return 0.25, ENERGY_REGIME_MID, ENERGY_FLAG_OTHER


# =============================================================================
# 3. 结构化谱图元数据与 Condition Tensor 构造
# =============================================================================

@dataclass
class SpectrumCondition:
    """单张谱图的条件元数据。"""
    adduct_id: int
    ion_mode: int
    energy_norm: float
    energy_regime: int
    energy_flag: int
    precursor_mz: float
    exact_mass: float
    energy_valid: bool = False
    energy_signature: str = "unknown"
    charge: int = 0
    formula_counts: tuple = ()

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "SpectrumCondition":
        """从 JSONL 或字典条目解析构建。"""
        ion_mode = parse_ion_mode(record.get("ion_mode"))
        adduct_id = map_adduct_to_id(record.get("precursor_type"), ion_mode)

        energy_norm, energy_regime, energy_flag = parse_energy(
            energy_raw=record.get("collision_energy_raw") or record.get("collision_energy"),
            energy_ev=record.get("collision_energy_ev"),
            energy_nce=record.get("collision_energy_nce"),
            energy_group=record.get("energy_group"),
        )

        # Keep the physical energy condition explicit. If both NCE and eV are
        # present, retain both in the grouping key rather than treating their
        # numeric values as interchangeable.
        ev_value, nce_value = _extract_energy_values(
            energy_raw=record.get("collision_energy_raw") or record.get("collision_energy"),
            energy_ev=record.get("collision_energy_ev"),
            energy_nce=record.get("collision_energy_nce"),
            energy_group=record.get("energy_group"),
        )
        if ev_value is not None and nce_value is not None:
            energy_signature = f"ev:{ev_value:.4f}|nce:{nce_value:.4f}"
        elif ev_value is not None:
            energy_signature = f"ev:{ev_value:.4f}"
        elif nce_value is not None:
            energy_signature = f"nce:{nce_value:.4f}"
        else:
            energy_signature = "unknown"

        try:
            precursor_mz = float(record.get("precursor_mz") or 0.0)
        except (ValueError, TypeError):
            precursor_mz = 0.0

        try:
            exact_mass = float(record.get("exact_mass") or record.get("mw") or 0.0)
        except (ValueError, TypeError):
            exact_mass = 0.0

        # Formula-derived mass is available at inference and never uses SMILES.
        from rdkit import Chem
        formula = str(record.get("formula") or "")
        parts = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
        counts = {}
        if "".join(element + number for element, number in parts) == formula:
            counts = {element: int(number or 1) for element, number in parts}
        try:
            exact_mass = sum(Chem.GetPeriodicTable().GetMostCommonIsotopeMass(e) * n for e, n in counts.items())
        except RuntimeError:
            exact_mass = 0.0
        adduct = str(record.get("precursor_type") or record.get("adduct") or "")
        charge_match = re.search(r"(\d*)([+-])$", adduct)
        inferred_charge = (int(charge_match.group(1) or 1) * (1 if charge_match.group(2) == '+' else -1)) if charge_match else 0
        try:
            charge = int(record.get("charge") or inferred_charge)
        except (TypeError, ValueError):
            charge = 0
        adduct_id = map_adduct_to_id(adduct, ion_mode)
        return cls(
            charge=charge,
            formula_counts=tuple(counts.get(e, 0) for e in ('C','N','O','S','P','F','Cl','Br','H')),
            adduct_id=adduct_id,
            ion_mode=ion_mode,
            energy_norm=energy_norm,
            energy_regime=energy_regime,
            energy_flag=energy_flag,
            precursor_mz=precursor_mz,
            exact_mass=exact_mass,
            energy_valid=energy_flag != ENERGY_FLAG_OTHER,
            energy_signature=energy_signature,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "adduct_id": self.adduct_id,
            "ion_mode": self.ion_mode,
            "energy_norm": self.energy_norm,
            "energy_regime": self.energy_regime,
            "energy_flag": self.energy_flag,
            "precursor_mz": self.precursor_mz,
            "exact_mass": self.exact_mass,
            "energy_valid": self.energy_valid,
            "energy_signature": self.energy_signature,
        }


def collate_conditions(conditions: list[SpectrumCondition], device: torch.device | None = None) -> dict[str, torch.Tensor]:
    """将一组 SpectrumCondition 批次整理为 PyTorch 张量字典。"""
    adduct_ids = torch.tensor([c.adduct_id for c in conditions], dtype=torch.long)
    ion_modes = torch.tensor([c.ion_mode for c in conditions], dtype=torch.long)
    energy_norms = torch.tensor([c.energy_norm for c in conditions], dtype=torch.float32)
    energy_regimes = torch.tensor([c.energy_regime for c in conditions], dtype=torch.long)
    energy_flags = torch.tensor([c.energy_flag for c in conditions], dtype=torch.long)
    precursor_mzs = torch.tensor([c.precursor_mz for c in conditions], dtype=torch.float32)
    exact_masses = torch.tensor([c.exact_mass for c in conditions], dtype=torch.float32)
    energy_valid = torch.tensor([c.energy_valid for c in conditions], dtype=torch.bool)

    # 组合连续能量特征向量：[energy_norm, is_ev, is_nce, is_other] (4维)
    is_ev = (energy_flags == ENERGY_FLAG_EV).float().unsqueeze(-1)
    is_nce = (energy_flags == ENERGY_FLAG_NCE).float().unsqueeze(-1)
    is_other = (energy_flags == ENERGY_FLAG_OTHER).float().unsqueeze(-1)
    energy_feat = torch.cat([energy_norms.unsqueeze(-1), is_ev, is_nce, is_other], dim=-1)

    batch = {
        "charge": torch.tensor([c.charge for c in conditions], dtype=torch.float32),
        "formula_counts": torch.tensor([c.formula_counts or (0,) * 9 for c in conditions], dtype=torch.float32),
        "adduct_id": adduct_ids,
        "ion_mode": ion_modes,
        "energy_norm": energy_norms,
        "energy_regime": energy_regimes,
        "energy_flag": energy_flags,
        "energy_feat": energy_feat,
        "precursor_mz": precursor_mzs,
        "exact_mass": exact_masses,
        "energy_valid": energy_valid,
    }

    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch
