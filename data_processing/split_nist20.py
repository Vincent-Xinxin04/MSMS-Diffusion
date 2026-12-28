#!/usr/bin/env python3
"""将 NIST20 MSP 按分子划分为三个 JSON，并单独记录无效谱图。

有效记录必须有 InChIKey；同一 InChIKey 的全部谱图会进入同一个数据集。
默认按 8:1:1 划分，固定随机种子为 42。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Iterator


ROOT = Path(__file__).resolve().parents[1]
MSP_PATH = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.MSP"
OUTPUT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
SPLITS = ("train", "validation", "test")
OUTPUT_FILES = tuple(f"{split}.json" for split in SPLITS) + ("invalid.json",)


def number(value: str) -> int | float | str | None:
    """数值字段转成 JSON 数字；非数值字段保留原文。"""
    try:
        result = float(value)
    except ValueError:
        return value
    if not math.isfinite(result):
        return None
    return int(result) if result.is_integer() else result


def iter_msp(
    path: Path,
) -> Iterator[tuple[int, dict[str, str], list[list[float | None]]]]:
    """流式读取 MSP，避免一次性把百万条谱图载入内存。"""
    fields: dict[str, str] = {}
    peaks: list[list[float | None]] = []
    remaining: int | None = None
    record_index = 0

    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line_number, line in enumerate(source, start=1):
            stripped = line.strip()
            if remaining is not None:
                if not stripped:
                    continue
                columns = stripped.split()
                if len(columns) < 2:
                    raise ValueError(f"MSP 第 {line_number} 行峰数据格式错误：{stripped!r}")
                try:
                    mz, intensity = float(columns[0]), float(columns[1])
                    peaks.append([
                        mz if math.isfinite(mz) else None,
                        intensity if math.isfinite(intensity) else None,
                    ])
                except ValueError as exc:
                    raise ValueError(f"MSP 第 {line_number} 行峰数据不是数字：{stripped!r}") from exc
                remaining -= 1
                if remaining == 0:
                    record_index += 1
                    yield record_index, fields, peaks
                    fields, peaks, remaining = {}, [], None
                continue

            if not stripped or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key, value = key.strip().lower(), value.strip()
            if key == "num peaks":
                try:
                    remaining = int(value)
                except ValueError as exc:
                    raise ValueError(f"MSP 第 {line_number} 行 Num peaks 无效：{value!r}") from exc
                if remaining < 0:
                    raise ValueError(f"MSP 第 {line_number} 行 Num peaks 小于零")
                if remaining == 0:
                    record_index += 1
                    yield record_index, fields, peaks
                    fields, peaks, remaining = {}, [], None
            else:
                fields[key] = value

    if remaining is not None:
        raise ValueError(f"MSP 文件结束时仍缺少 {remaining} 个峰数据")
    if fields:
        raise ValueError("MSP 文件末尾有一条记录缺少 Num peaks 字段")


def make_spectrum(
    index: int, fields: dict[str, str], peaks: list[list[float | None]]
) -> dict:
    spectrum = {
        "id": fields.get("id") or index,
        "nistno": fields.get("nistno") or None,
        "precursor_type": fields.get("precursor_type") or None,
        "precursor_mz": number(fields["precursormz"]) if fields.get("precursormz") else None,
        "collision_energy": number(fields["collision_energy"])
        if fields.get("collision_energy")
        else None,
        "spectrum_type": fields.get("spectrum_type") or None,
        "instrument_type": fields.get("instrument_type") or None,
        "ion_mode": fields.get("ion_mode") or None,
        "peaks": peaks,
    }
    return {key: value for key, value in spectrum.items() if value is not None}


def split_counts(total: int) -> dict[str, int]:
    train = total * 8 // 10
    validation = total // 10
    return {"train": train, "validation": validation, "test": total - train - validation}


def write_split_json(db: sqlite3.Connection, output_dir: Path) -> dict[str, tuple[int, int]]:
    """按分子逐条写 JSON；不会把完整数据集放进内存。"""
    stats: dict[str, tuple[int, int]] = {}
    for split in SPLITS:
        path = output_dir / f"{split}.json.tmp"
        molecule_count = spectrum_count = 0
        with path.open("w", encoding="utf-8", newline="\n") as out:
            out.write("{\n")
            first_molecule = True
            molecules = db.execute(
                "SELECT inchikey, name, formula FROM molecules WHERE split = ? ORDER BY inchikey",
                (split,),
            )
            for inchikey, name, formula in molecules:
                if not first_molecule:
                    out.write(",\n")
                first_molecule = False
                molecule = {
                    "inchikey": inchikey,
                    "name": name,
                    "formula": formula,
                    "spectra": [],
                }
                for (spectrum_json,) in db.execute(
                    "SELECT spectrum_json FROM spectra WHERE inchikey = ? ORDER BY spectrum_index",
                    (inchikey,),
                ):
                    molecule["spectra"].append(json.loads(spectrum_json))
                    spectrum_count += 1
                formatted = json.dumps(molecule, ensure_ascii=False, indent=2)
                out.write("  " + json.dumps(inchikey, ensure_ascii=False) + ": ")
                out.write(formatted.replace("\n", "\n  "))
                molecule_count += 1
            out.write("\n}\n")
        stats[split] = (molecule_count, spectrum_count)
    return stats


def main(msp_path: Path = MSP_PATH, output_dir: Path = OUTPUT_DIR) -> int:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"输出路径不是目录：{output_dir}")
        missing_outputs = [
            name for name in OUTPUT_FILES if not (output_dir / name).is_file()
        ]
        if not missing_outputs:
            print(f"划分结果已存在，跳过生成：{output_dir}", flush=True)
            return 0
        raise FileExistsError(
            f"输出目录已存在但结果不完整：{output_dir}；缺少 {missing_outputs}。"
            "请先检查或移走该目录，再重新运行。"
        )

    if not msp_path.is_file():
        raise FileNotFoundError(f"找不到 MSP 文件：{msp_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    db_path = output_dir / "working.sqlite3"
    db: sqlite3.Connection | None = sqlite3.connect(db_path)
    invalid_records: list[dict] = []
    total_spectra = valid_spectra = 0
    try:
        db.execute("PRAGMA journal_mode = OFF")
        db.execute("PRAGMA synchronous = OFF")
        db.execute("PRAGMA temp_store = FILE")
        db.executescript(
            """
            CREATE TABLE spectra (
                spectrum_index INTEGER PRIMARY KEY,
                inchikey TEXT NOT NULL,
                name TEXT,
                formula TEXT,
                spectrum_json TEXT NOT NULL
            );
            CREATE TABLE molecules (
                inchikey TEXT PRIMARY KEY,
                name TEXT,
                formula TEXT,
                split TEXT
            );
            """
        )

        print("正在读取 MSP 并筛选有 InChIKey 的谱图……", flush=True)
        pending: list[tuple[int, str, str]] = []
        for index, fields, peaks in iter_msp(msp_path):
            total_spectra += 1
            inchikey = fields.get("inchikey", "").strip().upper()
            if not inchikey:
                invalid_records.append(
                    {
                        "status": "invalid",
                        "reason": "missing_inchikey",
                        "id": fields.get("id") or index,
                        "nistno": fields.get("nistno") or None,
                        "name": fields.get("name") or None,
                        "formula": fields.get("formula") or None,
                    }
                )
                continue
            spectrum = make_spectrum(index, fields, peaks)
            pending.append(
                (
                    index,
                    inchikey,
                    fields.get("name", ""),
                    fields.get("formula", ""),
                    json.dumps(spectrum, ensure_ascii=False, separators=(",", ":")),
                )
            )
            valid_spectra += 1
            if len(pending) >= 5_000:
                db.executemany("INSERT INTO spectra VALUES (?, ?, ?, ?, ?)", pending)
                db.commit()
                pending.clear()
            if index % 100_000 == 0:
                print(f"  已读取 {index:,} 条谱图", flush=True)
        if pending:
            db.executemany("INSERT INTO spectra VALUES (?, ?, ?, ?, ?)", pending)
            db.commit()

        db.execute(
            "INSERT INTO molecules (inchikey, name, formula) "
            "SELECT s.inchikey, s.name, s.formula FROM spectra AS s "
            "JOIN (SELECT inchikey, MIN(spectrum_index) AS first_index FROM spectra "
            "GROUP BY inchikey) AS first_spectrum "
            "ON s.inchikey = first_spectrum.inchikey "
            "AND s.spectrum_index = first_spectrum.first_index"
        )
        inchikeys = [row[0] for row in db.execute("SELECT inchikey FROM molecules")]
        inchikeys.sort(key=lambda key: hashlib.sha256(b"42\0" + key.encode("utf-8")).digest())
        counts = split_counts(len(inchikeys))
        start = 0
        for split in SPLITS:
            end = start + counts[split]
            db.executemany(
                "UPDATE molecules SET split = ? WHERE inchikey = ?",
                ((split, key) for key in inchikeys[start:end]),
            )
            start = end
        db.execute("CREATE INDEX spectra_inchikey_index ON spectra (inchikey, spectrum_index)")
        db.commit()

        stats = write_split_json(db, output_dir)
        invalid_tmp = output_dir / "invalid.json.tmp"
        with invalid_tmp.open("w", encoding="utf-8", newline="\n") as out:
            json.dump(
                {
                    "status": "invalid",
                    "reason": "MSP record has no InChIKey; excluded from train/validation/test",
                    "count": len(invalid_records),
                    "records": invalid_records,
                },
                out,
                ensure_ascii=False,
                indent=2,
            )
            out.write("\n")

        db.close()
        db = None
        db_path.unlink(missing_ok=True)
        for name in (*SPLITS, "invalid"):
            (output_dir / f"{name}.json.tmp").replace(output_dir / f"{name}.json")

        print("\n生成完成：", flush=True)
        print(f"  MSP 谱图总数：{total_spectra:,}", flush=True)
        print(f"  有效谱图数：{valid_spectra:,}", flush=True)
        print(f"  无效记录数：{len(invalid_records):,}（缺少 InChIKey）", flush=True)
        print(f"  有效分子数：{len(inchikeys):,}", flush=True)
        for split in SPLITS:
            molecule_count, spectrum_count = stats[split]
            print(
                f"  {split}.json：{molecule_count:,} 个分子，{spectrum_count:,} 条谱图",
                flush=True,
            )
        print(f"  invalid.json：{len(invalid_records):,} 条无效记录", flush=True)
        print(f"输出目录：{output_dir}", flush=True)
        return 0
    finally:
        if db is not None:
            db.close()
        db_path.unlink(missing_ok=True)
        for name in (*SPLITS, "invalid"):
            (output_dir / f"{name}.json.tmp").unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--msp", type=Path, default=MSP_PATH, help="输入 NIST MSP 文件")
        parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="split 输出目录")
        arguments = parser.parse_args()
        raise SystemExit(main(arguments.msp, arguments.output_dir))
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise
