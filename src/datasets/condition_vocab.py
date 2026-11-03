"""Formula-only model features and training-only experimental label vocabulary."""
from __future__ import annotations

import re

import torch


# Experimental adduct labels are used by an auxiliary training head only.
CANONICAL_ADDUCTS = [
    "[M+H]+", "[M-H]-", "[M+H-H2O]+", "[M+Na]+", "[2M+H]+",
    "[M+H+2i]+", "[2M-H]-", "[M+H-2H2O]+", "[M+H-NH3]+", "[M-H-CO2]-",
    "[M+2H]2+", "[M-H-H2O]-", "[M+NH4]+", "[M+Cl]-", "[M+CHO2]-",
    "[M-H+2i]-", "[M+H-CH2O2]+", "[M+H-C2H4O2]+", "[M+H-C4H8]+", "[M-2H]2-",
    "[M+H-3H2O]+", "[M+H-CH4O]+", "[M+H-C2H4]+", "[M+2Na-H]+", "[M+H-H2O+2i]+",
    "[M+H-C2H2O]+", "[M-H-CH3]-", "[M+H-CO]+", "[M+H-C3H6]+", "[M+H-C2H6O]+",
    "[M+H-CH3]+", "[M+H-HF]+", "[Cat]+", "[2M-H+2i]-", "[M+H-C6H10O5]+",
    "[M+K]+", "[M+CH3COO]-", "[2M+Na]+", "[M-H2O-H]-", "[M+HCOO]-",
    "[M+2H+2i]2+", "[3M+H]+", "[3M-H]-", "[M-2H+2i]2-", "[M+3H]3+", "[M-3H]3-",
    "[UNK]",
]
ADDUCT2ID = {value: index for index, value in enumerate(CANONICAL_ADDUCTS)}
UNK_ADDUCT_ID = ADDUCT2ID["[UNK]"]
NUM_ADDUCT_CLASSES = len(CANONICAL_ADDUCTS)

FORMULA_PATTERN = re.compile(r"([A-Z][a-z]?)(\d*)")
# Element vocabulary covers every element observed in the local NIST20
# train/validation/test formula splits. D is an explicit deuterium atom; ordinary
# hydrogen remains implicit in the generated molecular graph.
FORMULA_ATOM_TYPES = (
    "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se",
    "As", "Ag", "Au", "Co", "Cu", "Fe", "Pt", "Sn", "V", "D",
)
FORMULA_ELEMENTS = FORMULA_ATOM_TYPES + ("H",)
ATOMIC_NUMBERS = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14,
    "P": 15, "S": 16, "Cl": 17, "V": 23, "Fe": 26, "Co": 27,
    "Cu": 29, "As": 33, "Se": 34, "Br": 35, "Ag": 47, "Sn": 50,
    "I": 53, "Pt": 78, "Au": 79,
}
FORMULA_INDEX = dict(ATOMIC_NUMBERS)
FORMULA_INDEX["D"] = 119
FORMULA_DIM = 120


def formula_features(formula: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 120-bin log-count token and supported element-count vector."""
    parts = FORMULA_PATTERN.findall(str(formula))
    if not parts or "".join(element + count for element, count in parts) != str(formula):
        raise ValueError(f"无法解析分子式: {formula!r}")
    counts: dict[str, int] = {}
    for element, raw_count in parts:
        if element not in FORMULA_INDEX:
            raise ValueError(f"分子式包含不支持的元素: {element!r}")
        count = int(raw_count or 1)
        if count < 0 or count > 10000:
            raise ValueError(f"分子式计数超出支持范围: {formula!r}")
        counts[element] = counts.get(element, 0) + count

    raw = torch.zeros(FORMULA_DIM, dtype=torch.float32)
    for element, index in FORMULA_INDEX.items():
        raw[index] = torch.log1p(torch.tensor(float(counts.get(element, 0))))
    counts_vector = torch.tensor(
        [counts.get(element, 0) for element in FORMULA_ELEMENTS], dtype=torch.float32
    )
    return raw, counts_vector


def collate_formula_features(
    formulas: list[str], device: torch.device | None = None
) -> dict[str, torch.Tensor]:
    """Build only formula-derived tensors; no experimental field enters the model."""
    features = [formula_features(formula) for formula in formulas]
    batch = {
        "raw_formula": torch.stack([item[0] for item in features]),
        "formula_counts": torch.stack([item[1] for item in features]),
    }
    if device is not None:
        batch = {key: value.to(device) for key, value in batch.items()}
    return batch
