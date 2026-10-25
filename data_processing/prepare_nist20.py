#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterator, TextIO

try:
    from tqdm import tqdm
except ImportError as exc:
    raise SystemExit(
        "缺少 tqdm。请先运行：pip install tqdm"
    ) from exc

try:
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import inchi
except ImportError as exc:
    raise SystemExit(
        "缺少 RDKit。推荐运行：conda install -c conda-forge rdkit"
    ) from exc


# =============================================================================
# 默认路径
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MSP = str(
    PROJECT_ROOT / "data" / "raw data" / "NIST20 Data" / "hr_msms_nist.MSP"
)

DEFAULT_STRUCTURE_ROOT = str(
    PROJECT_ROOT / "data" / "raw data" / "NIST20 Data"
)

DEFAULT_OUTPUT = str(PROJECT_ROOT / "data" / "processed data")

MAX_OPEN_SUBSET_FILES = 64
ASSUME_BARE_NUMERIC_COLLISION_ENERGY_IS_EV = True

STRUCTURE_SUFFIXES = {".mol", ".sdf", ".sd", ".mol2"}

RDLogger.DisableLog("rdApp.warning")



# =============================================================================
# MSP 正则
# =============================================================================

HEADER_RE = re.compile(r"^\s*([^:]+?)\s*:\s*(.*)\s*$")

PEAK_RE = re.compile(
    r'^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s+'
    r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*(.*)$'
)

NCE_RE = re.compile(
    r"\bNCE\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%?",
    re.I,
)

EV_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*eV\b",
    re.I,
)

VOLT_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*V\b",
    re.I,
)

BARE_NUMERIC_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*$"
)

PPM_RE = re.compile(
    r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*ppm\b",
    re.I,
)

SUPPORT_RE = re.compile(
    r"\b(\d+)\s*/\s*(\d+)\s*$"
)

NREPS_RE = re.compile(
    r"\bNreps\s*=\s*(\d+)\s*/\s*(\d+)",
    re.I,
)

MZDIFF_RE = re.compile(
    r"\bMz_diff\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*ppm",
    re.I,
)

SMILES_TEXT_RE = re.compile(
    r"(?:^|[;|]\s*)"
    r"(?:SMILES|Canonical_SMILES|CanonicalSMILES|IsomericSMILES)"
    r"\s*[:=]\s*([^;|]+)",
    re.I,
)

SMILES_KEYS = {
    "smiles",
    "canonical_smiles",
    "canonicalsmiles",
    "isomeric_smiles",
    "isomericsmiles",
    "structure_smiles",
}

ALIASES = {
    "name": "name",
    "notes": "notes",
    "ion_mode": "ion_mode",
    "instrument": "instrument",
    "instrument_type": "instrument_type",
    "ionization": "ionization",
    "collision_energy": "collision_energy",
    "collision_gas": "collision_gas",
    "sample_inlet": "sample_inlet",
    "spectrum_type": "spectrum_type",
    "precursor_type": "precursor_type",
    "precursormz": "precursor_mz",
    "precursor_mz": "precursor_mz",
    "inchikey": "inchikey",
    "formula": "formula",
    "mw": "mw",
    "exactmass": "exact_mass",
    "exact_mass": "exact_mass",
    "cas#": "cas",
    "cas": "cas",
    "nist#": "nist_id",
    "nist": "nist_id",
    "db#": "db_id",
    "db": "db_id",
    "comments": "comments",
}


# =============================================================================
# 基础函数
# =============================================================================

def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except Exception:
        return None


def safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(float(str(value).strip()))
    except Exception:
        return None


def normalize_key(key: str) -> str:
    return re.sub(r"\s+", "_", key.strip().lower())


def normalize_ion_mode(value: str | None) -> str | None:
    if not value:
        return None
    s = str(value).strip().lower()
    if s in {"p", "pos", "positive", "+"}:
        return "positive"
    if s in {"n", "neg", "negative", "-"}:
        return "negative"
    return str(value).strip()


def fmt_number(value: float | int | None) -> str:
    if value is None:
        return "NA"
    f = float(value)
    if f.is_integer():
        return str(int(f))
    return f"{f:.8g}".rstrip("0").rstrip(".")


def windows_safe_component(text: str, fallback: str) -> str:
    """
    尽量保留 [M+H]+ 这类化学写法。
    Windows 只禁止：< > : " / \\ | ? *
    """
    text = str(text or "").strip()
    if not text:
        return fallback
    text = re.sub(r'[<>:"/\\|?*]', "_", text)
    text = text.rstrip(". ")
    return text or fallback


def canonical_smiles(mol: Chem.Mol) -> str | None:
    try:
        return Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception:
        return None


def valid_inchikey_text(value: str | None) -> bool:
    if not value:
        return False

    value = str(value).strip().upper()

    return bool(
        re.fullmatch(
            r"[A-Z]{14}-[A-Z]{10}-[A-Z]",
            value,
        )
    )


def get_embedded_inchikey(
    mol: Chem.Mol,
) -> tuple[str | None, str | None]:
    """
    优先读取 SDF/MOL 自带的 InChIKey。
    返回：
        (inchikey, property_name)
    """
    candidate_fields = [
        "INCHIKEY",
        "InChIKey",
        "InchiKey",
        "inchikey",
        "INCHI_KEY",
        "InChI_Key",
        "PUBCHEM_IUPAC_INCHIKEY",
        "PUBCHEM_IUPAC_INCHI_KEY",
    ]

    for field in candidate_fields:
        try:
            if mol.HasProp(field):
                value = mol.GetProp(field).strip()

                if valid_inchikey_text(value):
                    return (
                        value.upper(),
                        field,
                    )
        except Exception:
            continue

    # 再检查未知大小写/下划线形式的 property 名。
    try:
        for field in mol.GetPropNames():
            normalized = re.sub(
                r"[^a-z0-9]",
                "",
                str(field).lower(),
            )

            if normalized != "inchikey":
                continue

            value = mol.GetProp(
                field
            ).strip()

            if valid_inchikey_text(value):
                return (
                    value.upper(),
                    str(field),
                )
    except Exception:
        pass

    return None, None


def safe_generate_inchikey(
    mol: Chem.Mol,
) -> tuple[
    str | None,
    str | None,
    str | None,
]:
    """
    稳健生成 InChIKey。

    返回：
        inchikey,
        inchi_text,
        error_code

    InChI 相关的 RDKit C++ 输出会被局部屏蔽。
    如果失败，则通过 error_code 显式返回，上层会写入
    invalid_structure_inchi.jsonl。
    """
    try:
        with rdBase.BlockLogs():
            inchi_text = inchi.MolToInchi(
                mol
            )
    except Exception as exc:
        return (
            None,
            None,
            (
                "mol_to_inchi_exception:"
                f"{type(exc).__name__}:{exc}"
            ),
        )

    if not inchi_text:
        return (
            None,
            None,
            "empty_inchi",
        )

    if not str(inchi_text).startswith(
        "InChI="
    ):
        return (
            None,
            str(inchi_text),
            "invalid_inchi_prefix",
        )

    try:
        with rdBase.BlockLogs():
            key = inchi.InchiToInchiKey(
                str(inchi_text)
            )
    except Exception as exc:
        return (
            None,
            str(inchi_text),
            (
                "inchi_to_inchikey_exception:"
                f"{type(exc).__name__}:{exc}"
            ),
        )

    if not valid_inchikey_text(key):
        return (
            None,
            str(inchi_text),
            "invalid_or_empty_inchikey",
        )

    return (
        str(key).strip().upper(),
        str(inchi_text),
        None,
    )


# =============================================================================
# Collision energy
# =============================================================================

def parse_collision_energy(raw: str | None) -> dict[str, Any]:
    out = {
        "collision_energy_raw": raw,
        "collision_energy_nce": None,
        "collision_energy_ev": None,
        "collision_voltage_v": None,
        "collision_energy_ev_assumed": False,
    }

    if raw is None or not str(raw).strip():
        return out

    text = str(raw).strip()

    m = NCE_RE.search(text)
    if m:
        out["collision_energy_nce"] = safe_float(m.group(1))

    m = EV_RE.search(text)
    if m:
        out["collision_energy_ev"] = safe_float(m.group(1))

    text_without_ev = EV_RE.sub("", text)
    m = VOLT_RE.search(text_without_ev)
    if m:
        out["collision_voltage_v"] = safe_float(m.group(1))

    m = BARE_NUMERIC_RE.fullmatch(text)
    if (
        m
        and out["collision_energy_ev"] is None
        and ASSUME_BARE_NUMERIC_COLLISION_ENERGY_IS_EV
    ):
        out["collision_energy_ev"] = safe_float(m.group(1))
        out["collision_energy_ev_assumed"] = True

    return out


def energy_file_name(record: dict[str, Any]) -> str:
    ev = record.get("collision_energy_ev")
    if ev is not None:
        return f"{fmt_number(ev)}eV.jsonl"

    nce = record.get("collision_energy_nce")
    if nce is not None:
        return f"NCE={fmt_number(nce)}%.jsonl"

    volt = record.get("collision_voltage_v")
    if volt is not None:
        return f"{fmt_number(volt)}V.jsonl"

    raw = record.get("collision_energy_raw")
    if raw:
        return windows_safe_component(
            str(raw),
            "UNKNOWN_ENERGY",
        ) + ".jsonl"

    return "UNKNOWN_ENERGY.jsonl"


def energy_group_label(record: dict[str, Any]) -> str:
    return energy_file_name(record).removesuffix(".jsonl")


# =============================================================================
# Peak annotation
# =============================================================================

def parse_peak_annotation(raw: str | None) -> dict[str, Any]:
    result = {
        "annotation_raw": raw or None,
        "fragment_formula": None,
        "neutral_loss_formula": None,
        "mass_error_ppm": None,
        "replicate_support": None,
        "replicate_total": None,
        "is_precursor_annotation": False,
    }

    if not raw:
        return result

    text = raw.strip().strip('"').strip()

    m = SUPPORT_RE.search(text)
    if m:
        result["replicate_support"] = safe_int(m.group(1))
        result["replicate_total"] = safe_int(m.group(2))

    m = PPM_RE.search(text)
    if m:
        result["mass_error_ppm"] = safe_float(m.group(1))

    left = text.split("/", 1)[0].strip()

    if left.lower() == "p":
        result["is_precursor_annotation"] = True

    elif "=p" in left:
        fragment, rhs = left.split("=p", 1)

        fragment = fragment.strip()
        if fragment and fragment != "?":
            result["fragment_formula"] = fragment

        rhs = rhs.strip()
        if rhs.startswith("-"):
            loss = rhs[1:].strip()
            if loss and loss != "?":
                result["neutral_loss_formula"] = loss

        result["is_precursor_annotation"] = True

    return result


def parse_peak_line(line: str) -> dict[str, Any]:
    m = PEAK_RE.match(line.rstrip("\r\n"))

    if not m:
        return {
            "mz": None,
            "mz_raw": None,
            "intensity": None,
            "raw": line.rstrip("\r\n"),
        }

    result = {
        "mz": safe_float(m.group(1)),
        # Preserve the source token so later annotation can distinguish a
        # rounded peak (for example 45.9600) from a JSON float with no
        # reliable display-precision metadata.
        "mz_raw": m.group(1),
        "intensity": safe_float(m.group(2)),
    }
    result.update(
        parse_peak_annotation(
            m.group(3).strip() or None
        )
    )
    return result


# =============================================================================
# MSP parser
# =============================================================================

def extract_embedded_smiles(
    headers: dict[str, Any],
) -> str | None:
    for key, value in headers.items():
        if normalize_key(key) in SMILES_KEYS:
            candidate = str(value).strip()
            if candidate:
                return candidate

    for key in ("Notes", "Comments", "notes", "comments"):
        value = headers.get(key)
        if value:
            m = SMILES_TEXT_RE.search(str(value))
            if m:
                return m.group(1).strip()

    return None


def finalize_record(
    headers: OrderedDict[str, Any],
    peaks: list[dict[str, Any]],
    index: int,
) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    extra: dict[str, Any] = {}

    for key, value in headers.items():
        alias = ALIASES.get(
            normalize_key(key)
        )
        if alias:
            normalized[alias] = value
        else:
            extra[key] = value

    normalized["precursor_mz"] = safe_float(
        normalized.get("precursor_mz")
    )
    normalized["mw"] = safe_float(
        normalized.get("mw")
    )
    normalized["exact_mass"] = safe_float(
        normalized.get("exact_mass")
    )
    normalized["ion_mode"] = normalize_ion_mode(
        normalized.get("ion_mode")
    )
    normalized.update(
        parse_collision_energy(
            normalized.get("collision_energy")
        )
    )

    notes = str(
        normalized.get("notes") or ""
    )
    nreps = NREPS_RE.search(notes)
    mz_diff = MZDIFF_RE.search(notes)

    return {
        "spectrum_index": index,
        **normalized,
        "smiles": extract_embedded_smiles(
            dict(headers)
        ),
        "structure_match_type": None,
        "consensus_spectrum": (
            "consensus spectrum" in notes.lower()
        ),
        "n_replicates": (
            safe_int(nreps.group(1))
            if nreps
            else None
        ),
        "n_replicates_total": (
            safe_int(nreps.group(2))
            if nreps
            else None
        ),
        "mz_diff_ppm": (
            safe_float(mz_diff.group(1))
            if mz_diff
            else None
        ),
        "num_peaks": len(peaks),
        "peaks": peaks,
        "energy_group": None,
        "extra_metadata": extra,
    }


def iter_msp_records(
    path: Path,
    max_records: int | None = None,
) -> Iterator[dict[str, Any]]:
    file_size = path.stat().st_size

    with path.open("rb") as f, tqdm(
        total=file_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc="[2/2] Parse MSP",
        dynamic_ncols=True,
        mininterval=0.25,
    ) as pbar:

        headers: OrderedDict[str, Any] = OrderedDict()
        peaks: list[dict[str, Any]] = []
        expected_peaks: int | None = None
        reading_peaks = False
        index = 0
        last_pos = 0

        def update_progress(
            record: dict[str, Any],
        ) -> None:
            nonlocal last_pos
            pos = f.tell()
            pbar.update(max(0, pos - last_pos))
            last_pos = pos
            pbar.set_postfix_str(
                (
                    f"{index:,} spectra | "
                    f"{record.get('precursor_type') or 'NA'} | "
                    f"{energy_group_label(record)}"
                ),
                refresh=False,
            )

        def emit() -> dict[str, Any]:
            nonlocal index
            index += 1
            rec = finalize_record(
                headers,
                peaks,
                index,
            )
            rec["energy_group"] = (
                energy_group_label(rec)
            )
            update_progress(rec)
            return rec

        while True:
            raw_line = f.readline()

            if not raw_line:
                if headers or peaks:
                    yield emit()
                return

            line = raw_line.decode(
                "utf-8",
                errors="replace",
            )
            stripped = line.strip()

            if reading_peaks:
                if not stripped:
                    if headers or peaks:
                        yield emit()

                        if (
                            max_records is not None
                            and index >= max_records
                        ):
                            return

                    headers = OrderedDict()
                    peaks = []
                    expected_peaks = None
                    reading_peaks = False
                    continue

                if (
                    expected_peaks is not None
                    and len(peaks) >= expected_peaks
                ):
                    possible_header = HEADER_RE.match(
                        line
                    )

                    if possible_header:
                        yield emit()

                        if (
                            max_records is not None
                            and index >= max_records
                        ):
                            return

                        headers = OrderedDict()
                        peaks = []
                        expected_peaks = None
                        reading_peaks = False

                    else:
                        peaks.append(
                            parse_peak_line(line)
                        )
                        continue

                else:
                    peaks.append(
                        parse_peak_line(line)
                    )
                    continue

            if not stripped:
                continue

            m = HEADER_RE.match(line)

            if not m:
                headers.setdefault(
                    "_unparsed_lines",
                    [],
                ).append(stripped)
                continue

            key = m.group(1).strip()
            value = m.group(2).strip()

            if key.lower() == "num peaks":
                expected_peaks = safe_int(value)
                reading_peaks = True
                continue

            if key in headers:
                old = headers[key]
                if isinstance(old, list):
                    old.append(value)
                else:
                    headers[key] = [
                        old,
                        value,
                    ]
            else:
                headers[key] = value


# =============================================================================
# 本地结构索引
# =============================================================================

def iter_structure_files(
    root: Path,
    output_root: Path,
) -> list[Path]:
    files: list[Path] = []

    output_resolved = (
        output_root.resolve()
        if output_root.exists()
        else output_root
    )

    for current_root, dirs, names in os.walk(root):
        current = Path(current_root)

        # 不扫描输出 data 目录。
        kept_dirs = []
        for d in dirs:
            candidate = current / d
            try:
                if candidate.resolve() == output_resolved:
                    continue
            except Exception:
                pass
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for name in names:
            path = current / name
            if path.suffix.lower() in STRUCTURE_SUFFIXES:
                files.append(path)

    return files


def iter_molecules_from_file(
    path: Path,
) -> Iterator[
    tuple[
        Chem.Mol | None,
        str,
        dict[str, Any] | None,
        int,
    ]
]:
    """
    返回：
        mol,
        source,
        error_info,
        current_bytes

    正常：
        (mol, source, None, current_bytes)

    失败：
        (None, source, error_info, current_bytes)

    RDKit 的读取日志在这里局部屏蔽。
    真正失败的记录会通过 error_info 返回。
    """
    suffix = path.suffix.lower()

    if suffix in {
        ".sdf",
        ".sd",
    }:
        try:
            with path.open("rb") as f, rdBase.BlockLogs():
                supplier = Chem.ForwardSDMolSupplier(
                    f,
                    removeHs=False,
                    sanitize=True,
                )

                for idx, mol in enumerate(
                    supplier,
                    start=1,
                ):
                    source = (
                        f"{path}#{idx}"
                    )
                    pos = f.tell()

                    if mol is None:
                        yield (
                            None,
                            source,
                            {
                                "error_stage": "structure_read",
                                "error_code": "rdkit_sdf_record_none",
                                "file_type": suffix,
                                "record_index": idx,
                            },
                            pos,
                        )
                        continue

                    yield (
                        mol,
                        source,
                        None,
                        pos,
                    )

        except Exception as exc:
            yield (
                None,
                str(path),
                {
                    "error_stage": "structure_read",
                    "error_code": "sdf_supplier_exception",
                    "file_type": suffix,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                },
                path.stat().st_size,
            )

    elif suffix == ".mol":
        file_sz = path.stat().st_size
        try:
            with rdBase.BlockLogs():
                mol = Chem.MolFromMolFile(
                    str(path),
                    removeHs=False,
                    sanitize=True,
                )

            if mol is None:
                yield (
                    None,
                    str(path),
                    {
                        "error_stage": "structure_read",
                        "error_code": "rdkit_mol_none",
                        "file_type": suffix,
                    },
                    file_sz,
                )
            else:
                yield (
                    mol,
                    str(path),
                    None,
                    file_sz,
                )

        except Exception as exc:
            yield (
                None,
                str(path),
                {
                    "error_stage": "structure_read",
                    "error_code": "mol_read_exception",
                    "file_type": suffix,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                },
                file_sz,
            )

    elif suffix == ".mol2":
        file_sz = path.stat().st_size
        try:
            with rdBase.BlockLogs():
                mol = Chem.MolFromMol2File(
                    str(path),
                    removeHs=False,
                    sanitize=True,
                )

            if mol is None:
                yield (
                    None,
                    str(path),
                    {
                        "error_stage": "structure_read",
                        "error_code": "rdkit_mol2_none",
                        "file_type": suffix,
                    },
                    file_sz,
                )
            else:
                yield (
                    mol,
                    str(path),
                    None,
                    file_sz,
                )

        except Exception as exc:
            yield (
                None,
                str(path),
                {
                    "error_stage": "structure_read",
                    "error_code": "mol2_read_exception",
                    "file_type": suffix,
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                },
                file_sz,
            )


def build_structure_index(
    structure_root: Path,
    output_root: Path,
    index_path: Path,
) -> None:
    files = iter_structure_files(
        structure_root,
        output_root,
    )

    if not files:
        raise RuntimeError(
            "\n没有在本地结构目录中找到 .mol/.sdf/.sd/.mol2 文件。\n"
            f"当前扫描目录：{structure_root}\n"
            "请通过 --structure-root 指定正确目录。"
        )

    error_path = (
        output_root
        / "invalid_structure_inchi.jsonl"
    )

    valid = 0
    duplicate = 0
    invalid_structure = 0
    invalid_smiles = 0
    invalid_inchi = 0
    embedded_inchikey_used = 0
    generated_inchikey_used = 0

    seen_keys: set[str] = set()

    index_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_bytes = sum(p.stat().st_size for p in files)

    tmp_index_path = index_path.with_suffix(".jsonl.tmp")
    tmp_error_path = error_path.with_suffix(".jsonl.tmp")

    if tmp_index_path.exists():
        tmp_index_path.unlink()
    if tmp_error_path.exists():
        tmp_error_path.unlink()

    with (
        tmp_index_path.open(
            "w",
            encoding="utf-8",
        ) as out,
        tmp_error_path.open(
            "w",
            encoding="utf-8",
        ) as error_out,
        tqdm(
            total=total_bytes,
            desc="[1/2] Index local structures",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            dynamic_ncols=True,
            mininterval=0.25,
        ) as pbar,
    ):
        total_mols = 0
        for path in files:
            file_size = path.stat().st_size
            last_file_pos = 0

            for (
                mol,
                source,
                read_error,
                cur_pos,
            ) in iter_molecules_from_file(
                path
            ):
                total_mols += 1
                if cur_pos > last_file_pos:
                    pbar.update(cur_pos - last_file_pos)
                    last_file_pos = cur_pos

                pbar.set_postfix_str(
                    f"{total_mols:,} mols | {valid:,} valid | {invalid_structure:,} skipped",
                    refresh=False,
                )
                # ---------------------------------------------------------
                # 1. 结构文件读取失败
                # ---------------------------------------------------------
                if read_error is not None:
                    invalid_structure += 1

                    error_out.write(
                        json.dumps(
                            {
                                "source": source,
                                **read_error,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue

                if mol is None:
                    invalid_structure += 1

                    error_out.write(
                        json.dumps(
                            {
                                "source": source,
                                "error_stage": "structure_read",
                                "error_code": "mol_is_none",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue

                # ---------------------------------------------------------
                # 2. Canonical isomeric SMILES
                # ---------------------------------------------------------
                smiles_exception = None

                try:
                    with rdBase.BlockLogs():
                        smiles = canonical_smiles(
                            mol
                        )
                except Exception as exc:
                    smiles = None
                    smiles_exception = exc

                if not smiles:
                    invalid_smiles += 1

                    row = {
                        "source": source,
                        "error_stage": "smiles",
                        "error_code": "canonical_smiles_failed",
                    }

                    if smiles_exception is not None:
                        row[
                            "exception_type"
                        ] = type(
                            smiles_exception
                        ).__name__

                        row[
                            "exception"
                        ] = str(
                            smiles_exception
                        )

                    try:
                        row[
                            "num_atoms"
                        ] = mol.GetNumAtoms()
                        row[
                            "num_bonds"
                        ] = mol.GetNumBonds()
                    except Exception:
                        pass

                    error_out.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue

                # ---------------------------------------------------------
                # 3. InChIKey：
                #    优先 SDF 自带字段，缺失时才由 RDKit 生成
                # ---------------------------------------------------------
                (
                    embedded_key,
                    embedded_field,
                ) = get_embedded_inchikey(
                    mol
                )

                inchi_text = None
                inchi_error = None

                if embedded_key:
                    key = embedded_key
                    key_source = (
                        f"embedded:{embedded_field}"
                    )
                    embedded_inchikey_used += 1

                else:
                    (
                        key,
                        inchi_text,
                        inchi_error,
                    ) = safe_generate_inchikey(
                        mol
                    )

                    if key:
                        key_source = (
                            "rdkit_generated"
                        )
                        generated_inchikey_used += 1
                    else:
                        key_source = None

                # ---------------------------------------------------------
                # 4. InChI/InChIKey 真正失败：
                #    不刷终端，写入 invalid_structure_inchi.jsonl
                # ---------------------------------------------------------
                if not key:
                    invalid_inchi += 1

                    row = {
                        "source": source,
                        "error_stage": "inchi",
                        "error_code": (
                            inchi_error
                            or "inchikey_generation_failed"
                        ),
                        "smiles": smiles,
                    }

                    if inchi_text:
                        row[
                            "inchi"
                        ] = str(
                            inchi_text
                        )[:1000]

                    try:
                        row[
                            "num_atoms"
                        ] = mol.GetNumAtoms()
                        row[
                            "num_bonds"
                        ] = mol.GetNumBonds()
                    except Exception:
                        pass

                    # 尽量保留 SDF 内可用于追踪的基本属性。
                    for prop in [
                        "_Name",
                        "ID",
                        "NAME",
                        "Name",
                        "NIST#",
                        "DB#",
                    ]:
                        try:
                            if mol.HasProp(prop):
                                row[
                                    f"sdf_{prop}"
                                ] = mol.GetProp(
                                    prop
                                )
                        except Exception:
                            pass

                    error_out.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue

                # ---------------------------------------------------------
                # 5. 去重并写入结构索引
                # ---------------------------------------------------------
                if key in seen_keys:
                    duplicate += 1
                    continue

                seen_keys.add(key)
                valid += 1

                out.write(
                    json.dumps(
                        {
                            "inchikey": key,
                            "connectivity_key": key[:14],
                            "smiles": smiles,
                            "source": source,
                            "inchikey_source": key_source,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    if error_path.exists():
        error_path.unlink()
    if index_path.exists():
        index_path.unlink()
    tmp_error_path.replace(error_path)
    tmp_index_path.replace(index_path)

    print()
    print("Local structure index:")
    print(
        f"  valid unique structures : {valid:,}"
    )
    print(
        f"  embedded InChIKey used  : {embedded_inchikey_used:,}"
    )
    print(
        f"  generated InChIKey used : {generated_inchikey_used:,}"
    )
    print(
        f"  duplicate InChIKeys     : {duplicate:,}"
    )
    print(
        f"  invalid structures      : {invalid_structure:,}"
    )
    print(
        f"  invalid SMILES          : {invalid_smiles:,}"
    )
    print(
        f"  invalid InChI/InChIKey  : {invalid_inchi:,}"
    )
    print(
        f"  error log               : {error_path}"
    )


def load_structure_index(
    index_path: Path,
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, str],
]:
    exact: dict[str, str] = {}
    source_by_key: dict[str, str] = {}
    connectivity_sets: dict[str, set[str]] = defaultdict(set)

    with index_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as f:
        for line in tqdm(
            f,
            desc="Load structure index",
            unit="structure",
            dynamic_ncols=True,
        ):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except Exception:
                continue

            key = str(
                row.get("inchikey") or ""
            ).strip()

            smiles = str(
                row.get("smiles") or ""
            ).strip()

            if not key or not smiles:
                continue

            exact[key] = smiles
            source_by_key[key] = str(
                row.get("source") or ""
            )

            connectivity_sets[key[:14]].add(
                smiles
            )

    unique_connectivity: dict[str, str] = {}

    for block, smiles_set in connectivity_sets.items():
        if len(smiles_set) == 1:
            unique_connectivity[block] = next(
                iter(smiles_set)
            )

    return (
        exact,
        unique_connectivity,
        source_by_key,
    )


# =============================================================================
# 文件 writer pool
# =============================================================================

class WriterPool:

    def __init__(
        self,
        max_open: int = MAX_OPEN_SUBSET_FILES,
    ):
        self.max_open = max_open
        self.handles: OrderedDict[
            Path,
            TextIO,
        ] = OrderedDict()

    def write_json(
        self,
        path: Path,
        obj: dict[str, Any],
    ) -> None:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        handle = self.handles.pop(
            path,
            None,
        )

        if handle is None:
            if len(self.handles) >= self.max_open:
                _, old = self.handles.popitem(
                    last=False
                )
                old.close()

            handle = path.open(
                "a",
                encoding="utf-8",
            )

        self.handles[path] = handle

        handle.write(
            json.dumps(
                obj,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc,
        tb,
    ):
        self.close()


# =============================================================================
# 结构匹配
# =============================================================================

def attach_local_structure(
    record: dict[str, Any],
    exact_index: dict[str, str],
    connectivity_index: dict[str, str],
) -> tuple[str | None, str]:
    embedded = record.get("smiles")

    if embedded:
        try:
            mol = Chem.MolFromSmiles(
                str(embedded)
            )
            if mol is not None:
                smiles = canonical_smiles(mol)
                if smiles:
                    return smiles, "embedded_msp"
        except Exception:
            pass

    key = str(
        record.get("inchikey") or ""
    ).strip()

    if key and key in exact_index:
        return (
            exact_index[key],
            "local_exact_inchikey",
        )

    if key:
        block = key[:14]
        if block in connectivity_index:
            return (
                connectivity_index[block],
                "local_unique_connectivity",
            )

    return None, "unresolved"


# =============================================================================
# 主程序
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "NIST20 MSP + local MOL/SDF -> "
            "all_spectra.jsonl + energy/adduct subsets + unique SMILES"
        )
    )

    parser.add_argument(
        "--input",
        default=DEFAULT_MSP,
        help="NIST20 MSP file",
    )

    parser.add_argument(
        "--structure-root",
        default=DEFAULT_STRUCTURE_ROOT,
        help="递归扫描本地 MOL/SDF/MOL2 的目录",
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="所有生成文件的统一输出目录",
    )

    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="0=全部；测试时可设置1000",
    )

    parser.add_argument(
        "--rebuild-structure-index",
        action="store_true",
        help="忽略已有 structure_index.jsonl，重新扫描本地结构",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    structure_root = Path(args.structure_root)
    output_root = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(
            f"MSP文件不存在：{input_path}"
        )

    if not structure_root.exists():
        raise FileNotFoundError(
            f"本地结构目录不存在：{structure_root}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    structure_index_path = (
        output_root / "structure_index.jsonl"
    )

    if (
        args.rebuild_structure_index
        or not structure_index_path.exists()
    ):
        build_structure_index(
            structure_root=structure_root,
            output_root=output_root,
            index_path=structure_index_path,
        )
    else:
        print(
            f"Reuse local structure index: "
            f"{structure_index_path}"
        )

    (
        exact_index,
        connectivity_index,
        _source_by_key,
    ) = load_structure_index(
        structure_index_path
    )

    print(
        f"Exact local InChIKeys: {len(exact_index):,}"
    )
    print(
        "Unique connectivity fallbacks: "
        f"{len(connectivity_index):,}"
    )

    all_spectra_path = (
        output_root / "all_spectra.jsonl"
    )

    all_smiles_path = (
        output_root / "all_smiles.json"
    )

    molecule_structures_path = (
        output_root / "molecule_structures.jsonl"
    )

    unresolved_path = (
        output_root / "unresolved_molecules.jsonl"
    )

    unresolved_keys_path = (
        output_root / "unresolved_inchikeys.json"
    )

    subset_root = (
        output_root / "subsets_energy_adduct"
    )

    subset_index_path = (
        output_root / "subset_index.csv"
    )

    summary_path = (
        output_root / "prepare_summary.json"
    )

    # 全量/测试重新运行时清理本次派生文件；
    # structure_index.jsonl 保留。
    for path in [
        all_spectra_path,
        all_smiles_path,
        molecule_structures_path,
        unresolved_path,
        unresolved_keys_path,
        subset_index_path,
        summary_path,
    ]:
        if path.exists():
            path.unlink()

    if subset_root.exists():
        shutil.rmtree(
            subset_root
        )

    subset_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    max_records = (
        None
        if args.max_records <= 0
        else args.max_records
    )

    subset_counts: Counter[
        tuple[str, str]
    ] = Counter()

    match_counts: Counter[str] = Counter()

    unique_smiles: set[str] = set()

    molecule_rows: dict[
        str,
        dict[str, Any],
    ] = {}

    unresolved_rows: dict[
        str,
        dict[str, Any],
    ] = {}

    total = 0
    total_peaks = 0

    with (
        all_spectra_path.open(
            "w",
            encoding="utf-8",
        ) as all_out,
        WriterPool() as subset_pool,
    ):
        for record in iter_msp_records(
            input_path,
            max_records=max_records,
        ):
            total += 1
            total_peaks += int(
                record.get("num_peaks") or 0
            )

            smiles, match_type = (
                attach_local_structure(
                    record,
                    exact_index,
                    connectivity_index,
                )
            )

            record["smiles"] = smiles
            record["structure_match_type"] = (
                match_type
            )

            match_counts[match_type] += 1

            if smiles:
                unique_smiles.add(smiles)

            precursor_type = str(
                record.get("precursor_type")
                or "UNKNOWN_ADDUCT"
            ).strip()

            adduct_folder = windows_safe_component(
                precursor_type,
                "UNKNOWN_ADDUCT",
            )

            energy_group = energy_group_label(
                record
            )
            record["energy_group"] = (
                energy_group
            )

            subset_path = (
                subset_root
                / adduct_folder
                / energy_file_name(record)
            )

            subset_pool.write_json(
                subset_path,
                record,
            )

            subset_counts[
                (
                    precursor_type,
                    energy_group,
                )
            ] += 1

            all_out.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

            key = str(
                record.get("inchikey") or ""
            ).strip()

            molecule_identity = (
                key
                or f"NO_INCHIKEY::{record.get('name') or ''}::{record.get('formula') or ''}"
            )

            if (
                smiles
                and molecule_identity
                not in molecule_rows
            ):
                molecule_rows[
                    molecule_identity
                ] = {
                    "inchikey": key or None,
                    "smiles": smiles,
                    "name": record.get("name"),
                    "formula": record.get("formula"),
                    "exact_mass": record.get(
                        "exact_mass"
                    ),
                    "structure_match_type": (
                        match_type
                    ),
                }

            if (
                not smiles
                and molecule_identity
                not in unresolved_rows
            ):
                unresolved_rows[
                    molecule_identity
                ] = {
                    "inchikey": key or None,
                    "name": record.get("name"),
                    "formula": record.get("formula"),
                    "nist_id": record.get(
                        "nist_id"
                    ),
                    "db_id": record.get(
                        "db_id"
                    ),
                }

    # 唯一 SMILES，只包含字符串。
    with all_smiles_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            sorted(unique_smiles),
            f,
            ensure_ascii=False,
            indent=2,
        )

    with molecule_structures_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        for row in molecule_rows.values():
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    with unresolved_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        for row in unresolved_rows.values():
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    unresolved_keys = sorted(
        {
            row["inchikey"]
            for row in unresolved_rows.values()
            if row.get("inchikey")
        }
    )

    with unresolved_keys_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            unresolved_keys,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with subset_index_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "precursor_type",
                "energy_group",
                "spectrum_count",
                "relative_path",
            ]
        )

        for (
            precursor_type,
            energy_group,
        ), count in sorted(
            subset_counts.items(),
            key=lambda x: (
                -x[1],
                x[0][0],
                x[0][1],
            ),
        ):
            relative = (
                Path("subsets_energy_adduct")
                / windows_safe_component(
                    precursor_type,
                    "UNKNOWN_ADDUCT",
                )
                / f"{energy_group}.jsonl"
            )

            writer.writerow(
                [
                    precursor_type,
                    energy_group,
                    count,
                    str(relative),
                ]
            )

    summary = {
        "input_msp": str(input_path),
        "structure_root": str(
            structure_root
        ),
        "output_root": str(
            output_root
        ),
        "total_spectra": total,
        "total_peaks": total_peaks,
        "local_structure_index_size": len(
            exact_index
        ),
        "unique_smiles_used_by_msp": len(
            unique_smiles
        ),
        "unique_resolved_molecules": len(
            molecule_rows
        ),
        "unique_unresolved_molecules": len(
            unresolved_rows
        ),
        "structure_match_counts": dict(
            match_counts
        ),
        "number_of_energy_adduct_subsets": len(
            subset_counts
        ),
        "assume_bare_numeric_collision_energy_is_ev": (
            ASSUME_BARE_NUMERIC_COLLISION_ENERGY_IS_EV
        ),
        "files": {
            "all_spectra": str(
                all_spectra_path
            ),
            "all_smiles": str(
                all_smiles_path
            ),
            "molecule_structures": str(
                molecule_structures_path
            ),
            "structure_index": str(
                structure_index_path
            ),
            "invalid_structure_inchi": str(
                output_root
                / "invalid_structure_inchi.jsonl"
            ),
            "unresolved_molecules": str(
                unresolved_path
            ),
            "subset_index": str(
                subset_index_path
            ),
        },
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 88)
    print(
        f"Finished: {total:,} spectra"
    )
    print(
        f"Unique SMILES: {len(unique_smiles):,}"
    )
    print(
        f"Resolved molecules: {len(molecule_rows):,}"
    )
    print(
        f"Unresolved molecules: {len(unresolved_rows):,}"
    )
    print(
        f"Subsets: {len(subset_counts):,}"
    )
    print(
        f"Output: {output_root}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
