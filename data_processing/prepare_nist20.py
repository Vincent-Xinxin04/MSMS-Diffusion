#!/usr/bin/env python3
"""准备 NIST20 MS/MS 数据及分子结构解析所需的派生输入。

默认模式生成不含目标结构的测试输入与独立真值；使用
--export-annotation-inputs 时，为训练监督生成包含目标 SMILES 的注释器输入。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterator


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
DEFAULT_TEST = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42" / "test.json"
DEFAULT_SDF = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
DEFAULT_OUTPUT = ROOT / "data" / "Processed data" / "NIST20_reproduction"
SDF_PROPERTY = re.compile(rb"^\s*>\s*<([^>]+)>")
CHUNK_SIZE = 1024 * 1024


def iter_json_object(
    path: Path,
    progress_desc: str | None = None,
    progress_position: int = 0,
) -> Iterator[tuple[str, dict]]:
    """Stream a JSON object; optionally show bytes read for large data files."""
    progress = None
    if progress_desc:
        from tqdm import tqdm

        progress = tqdm(
            total=path.stat().st_size,
            desc=progress_desc,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            position=progress_position,
            dynamic_ncols=True,
            leave=False,
            mininterval=0.5,
        )

    try:
        decoder = json.JSONDecoder()
        with path.open("r", encoding="utf-8", newline="") as source:
            def read_chunk() -> str:
                chunk = source.read(CHUNK_SIZE)
                if progress is not None and chunk:
                    progress.update(len(chunk.encode("utf-8")))
                return chunk

            buffer = read_chunk()
            position = 0
            eof = False

            def refill() -> None:
                nonlocal buffer, position, eof
                buffer = buffer[position:] + read_chunk()
                position = 0
                eof = not bool(buffer)

            def skip_space() -> None:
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
                raise ValueError(f"测试集顶层必须是 JSON 对象：{path}")
            position += 1
            first = True

            while True:
                skip_space()
                if position >= len(buffer):
                    raise ValueError(f"JSON 对象没有闭合：{path}")
                if buffer[position] == "}":
                    position += 1
                    skip_space()
                    if position < len(buffer):
                        raise ValueError(f"JSON 结束符后存在多余内容：{path}")
                    return
                if not first:
                    if buffer[position] != ",":
                        raise ValueError(f"JSON 对象的键之间缺少逗号：{path}")
                    position += 1
                    skip_space()

                inchikey = decode_value()
                if not isinstance(inchikey, str):
                    raise ValueError("测试集分子键不是字符串 InChIKey")
                skip_space()
                if position >= len(buffer) or buffer[position] != ":":
                    raise ValueError(f"InChIKey 后缺少冒号：{inchikey}")
                position += 1
                skip_space()
                molecule = decode_value()
                if not isinstance(molecule, dict):
                    raise ValueError(f"分子值不是 JSON 对象：{inchikey}")
                yield inchikey, molecule
                first = False
                if position > CHUNK_SIZE:
                    buffer = buffer[position:]
                    position = 0
    finally:
        if progress is not None:
            progress.close()


def iter_sdf_records(
    path: Path,
    progress_desc: str | None = None,
    progress_position: int = 0,
) -> Iterator[bytes]:
    progress = None
    if progress_desc:
        from tqdm import tqdm

        progress = tqdm(
            total=path.stat().st_size,
            desc=progress_desc,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            position=progress_position,
            dynamic_ncols=True,
            leave=False,
            mininterval=0.5,
        )

    try:
        record = bytearray()
        with path.open("rb") as source:
            for line in source:
                if progress is not None:
                    progress.update(len(line))
                record.extend(line)
                if line.strip() == b"$$$$":
                    yield bytes(record)
                    record.clear()
        if record.strip():
            yield bytes(record)
    finally:
        if progress is not None:
            progress.close()


def parse_sdf_record(record: bytes) -> tuple[dict[str, str], str]:
    lines = record.splitlines()
    properties: dict[str, str] = {}
    index = 0
    while index < len(lines):
        match = SDF_PROPERTY.match(lines[index])
        if not match:
            index += 1
            continue
        field = match.group(1).decode("utf-8", errors="replace").strip().upper()
        index += 1
        values: list[str] = []
        while index < len(lines) and lines[index].strip():
            values.append(lines[index].decode("utf-8", errors="replace").strip())
            index += 1
        properties[field] = "\n".join(values)
        index += 1

    mol_block: list[bytes] = []
    for line in record.splitlines(keepends=True):
        mol_block.append(line)
        if line.strip() == b"M  END":
            break
    return properties, b"".join(mol_block).decode("utf-8", errors="replace")


def collect_targets(test_path: Path) -> tuple[dict[str, str], dict[str, str], int]:
    nistno_to_key: dict[str, str] = {}
    id_to_key: dict[str, str] = {}
    ambiguous_ids: set[str] = set()
    samples = 0
    for inchikey, molecule in iter_json_object(test_path):
        for spectrum in molecule.get("spectra", []):
            samples += 1
            nistno = str(spectrum.get("nistno") or "").strip()
            spectrum_id = str(spectrum.get("id") or "").strip()
            if nistno:
                previous = nistno_to_key.setdefault(nistno, inchikey)
                if previous != inchikey:
                    raise ValueError(f"NISTNO 对应多个目标分子：{nistno}")
            if spectrum_id:
                previous = id_to_key.get(spectrum_id)
                if previous is None and spectrum_id not in ambiguous_ids:
                    id_to_key[spectrum_id] = inchikey
                elif previous != inchikey:
                    id_to_key.pop(spectrum_id, None)
                    ambiguous_ids.add(spectrum_id)
    return nistno_to_key, id_to_key, samples


def collect_split_targets(
    split_paths: dict[str, Path],
) -> tuple[dict[str, str], dict[str, str], set[str], dict[str, int]]:
    """Collect unambiguous SDF keys from the existing molecule-grouped splits."""
    nistno_to_key: dict[str, str] = {}
    id_to_key: dict[str, str] = {}
    ambiguous_ids: set[str] = set()
    wanted_keys: set[str] = set()
    counts: dict[str, int] = {}
    for split_name, split_path in split_paths.items():
        count = 0
        for inchikey, molecule in iter_json_object(split_path):
            wanted_keys.add(inchikey)
            for spectrum in molecule.get("spectra", []):
                count += 1
                nistno = str(spectrum.get("nistno") or "").strip()
                spectrum_id = str(spectrum.get("id") or "").strip()
                if nistno:
                    previous = nistno_to_key.setdefault(nistno, inchikey)
                    if previous != inchikey:
                        raise ValueError(f"NISTNO 对应多个目标分子：{nistno}")
                if spectrum_id:
                    previous = id_to_key.get(spectrum_id)
                    if previous is None and spectrum_id not in ambiguous_ids:
                        id_to_key[spectrum_id] = inchikey
                    elif previous != inchikey:
                        id_to_key.pop(spectrum_id, None)
                        ambiguous_ids.add(spectrum_id)
        counts[split_name] = count
    return nistno_to_key, id_to_key, wanted_keys, counts


def _annotation_peak(peak: object) -> dict[str, object]:
    if isinstance(peak, dict):
        mz, intensity = peak.get("mz"), peak.get("intensity")
        raw_mz = peak.get("mz_raw")
    elif isinstance(peak, (list, tuple)) and len(peak) >= 2:
        mz, intensity = peak[0], peak[1]
        raw_mz = None
    else:
        return {"invalid_peak": peak}
    try:
        mz_value = float(mz)
        intensity_value = float(intensity)
    except (TypeError, ValueError, OverflowError):
        return {"invalid_peak": peak}
    result: dict[str, object] = {"mz": mz_value, "intensity": intensity_value}
    if isinstance(raw_mz, str):
        result["mz_raw"] = raw_mz
    return result


def write_annotation_inputs(
    split_name: str,
    split_path: Path,
    output_dir: Path,
    smiles_map: dict[str, str],
    overwrite: bool = False,
) -> tuple[int, int]:
    """Flatten one NIST split for the fragment annotator, retaining target SMILES."""
    output_dir.mkdir(parents=True, exist_ok=True)
    allowed = {"spectra.jsonl", "smiles.json", "manifest.json"}
    existing = {path.name for path in output_dir.iterdir()}
    if existing and (not overwrite or not existing <= allowed):
        raise FileExistsError(
            f"输出目录非空或含有非派生文件：{output_dir}；可用 --overwrite 重建派生文件"
        )
    spectra_tmp = output_dir / "spectra.jsonl.tmp"
    smiles_tmp = output_dir / "smiles.json.tmp"
    manifest_tmp = output_dir / "manifest.json.tmp"
    smiles_order: list[str] = []
    seen_smiles: set[str] = set()
    written = 0
    skipped = 0
    try:
        with spectra_tmp.open("w", encoding="utf-8", newline="\n") as stream:
            for inchikey, molecule in iter_json_object(split_path):
                smiles = smiles_map.get(inchikey)
                if not smiles:
                    skipped += len(molecule.get("spectra", []))
                    continue
                if smiles not in seen_smiles:
                    seen_smiles.add(smiles)
                    smiles_order.append(smiles)
                for spectrum in molecule.get("spectra", []):
                    written += 1
                    record = dict(spectrum)
                    record.update(
                        sample_id=f"{split_name}-{written:08d}",
                        spectrum_index=written,
                        molecule_key=inchikey,
                        formula=molecule.get("formula"),
                        smiles=smiles,
                        peaks=[_annotation_peak(peak) for peak in (spectrum.get("peaks") or [])],
                    )
                    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        smiles_tmp.write_text(
            json.dumps(smiles_order, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        manifest_tmp.write_text(
            json.dumps(
                {
                    "split": split_name,
                    "source": str(split_path.resolve()),
                    "spectra_written": written,
                    "spectra_without_structure": skipped,
                    "unique_smiles": len(smiles_order),
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        spectra_tmp.replace(output_dir / "spectra.jsonl")
        smiles_tmp.replace(output_dir / "smiles.json")
        manifest_tmp.replace(output_dir / "manifest.json")
    except Exception:
        spectra_tmp.unlink(missing_ok=True)
        smiles_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
        raise
    return written, skipped


def recover_target_smiles(
    sdf_path: Path,
    nistno_to_key: dict[str, str],
    id_to_key: dict[str, str],
    wanted_inchikeys: set[str] | None = None,
    progress_desc: str | None = None,
    progress_position: int = 0,
) -> tuple[dict[str, str], dict[str, str]]:
    try:
        from rdkit import Chem, RDLogger
    except ImportError as exc:
        raise RuntimeError("准备真值结构需要 RDKit；请在含 RDKit 的环境中运行此脚本。") from exc

    RDLogger.DisableLog("rdApp.*")
    smiles_map: dict[str, str] = {}
    invalid_reasons: dict[str, str] = {}
    wanted_nistnos = set(nistno_to_key)
    wanted_ids = set(id_to_key)
    wanted_keys = set(nistno_to_key.values()) | set(id_to_key.values()) | set(wanted_inchikeys or ())

    for index, record in enumerate(
        iter_sdf_records(
            sdf_path,
            progress_desc=progress_desc,
            progress_position=progress_position,
        ),
        start=1,
    ):
        properties, mol_block = parse_sdf_record(record)
        nistno = properties.get("NISTNO", "").strip()
        spectrum_id = properties.get("ID", "").strip()
        property_inchikey = properties.get("INCHIKEY", "").strip().upper()
        direct_key_match = property_inchikey in wanted_keys
        if nistno in wanted_nistnos or spectrum_id in wanted_ids or direct_key_match:
            expected_keys = {
                key
                for key in (nistno_to_key.get(nistno), id_to_key.get(spectrum_id))
                if key
            }
            if direct_key_match:
                expected_keys.add(property_inchikey)
            if len(expected_keys) > 1:
                raise ValueError(
                    f"SDF 的 NISTNO 和 ID 指向不同测试分子：{sorted(expected_keys)}"
                )
            expected_key = next(iter(expected_keys))
            if expected_key in smiles_map:
                continue
            molecule = Chem.MolFromMolBlock(
                mol_block, sanitize=True, removeHs=False, strictParsing=False
            )
            if molecule is None or molecule.GetNumAtoms() == 0:
                invalid_reasons.setdefault(expected_key, "non_molecular_sdf_record")
                continue
            # Diffusion nodes represent heavy atoms only. Canonicalize the
            # annotation source after removing explicit SDF hydrogen atoms so
            # fragment atom indices match the generated graph slot indices.
            molecule = Chem.RemoveHs(molecule)
            actual_key = Chem.MolToInchiKey(molecule).upper()
            if actual_key != expected_key:
                # MSP may omit stereochemistry while the paired SDF encodes it.
                # Accept only when removing SDF stereo yields the exact MSP key.
                molecule_no_stereo = Chem.Mol(molecule)
                Chem.RemoveStereochemistry(molecule_no_stereo)
                no_stereo_key = Chem.MolToInchiKey(molecule_no_stereo).upper()
                if no_stereo_key != expected_key:
                    invalid_reasons.setdefault(expected_key, "sdf_inchikey_mismatch")
                    continue
                molecule = molecule_no_stereo
            smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
            if not smiles:
                invalid_reasons.setdefault(expected_key, "empty_sdf_smiles")
                continue
            roundtrip_mol = Chem.MolFromSmiles(smiles)
            roundtrip_key = (
                Chem.MolToInchiKey(roundtrip_mol).upper()
                if roundtrip_mol is not None else ""
            )
            if roundtrip_key != expected_key:
                invalid_reasons.setdefault(expected_key, "sdf_smiles_roundtrip_mismatch")
                continue
            smiles_map[expected_key] = smiles
            invalid_reasons.pop(expected_key, None)

        if index % 100_000 == 0 and progress_desc is None:
            print(f"  SDF 已扫描 {index:,} 条结构记录", flush=True)
        if len(smiles_map) == len(wanted_keys):
            break
    for key in wanted_keys.difference(smiles_map):
        invalid_reasons.setdefault(key, "missing_sdf_structure")
    return smiles_map, invalid_reasons


def write_jsonl_pair(
    test_path: Path,
    output_dir: Path,
    smiles_map: dict[str, str],
    invalid_reasons: dict[str, str],
    expected_samples: int,
) -> tuple[int, int]:
    input_tmp = output_dir / "model_input.jsonl.tmp"
    truth_tmp = output_dir / "ground_truth.jsonl.tmp"
    invalid_tmp = output_dir / "invalid.json.tmp"
    count = 0
    valid_count = 0
    invalid_molecules: dict[str, dict] = {}
    try:
        with input_tmp.open("w", encoding="utf-8", newline="\n") as model_out, truth_tmp.open(
            "w", encoding="utf-8", newline="\n"
        ) as truth_out:
            for inchikey, molecule in iter_json_object(test_path):
                formula = molecule.get("formula")
                for spectrum in molecule.get("spectra", []):
                    count += 1
                    sample_id = f"NIST20-{count:07d}"
                    structure = smiles_map.get(inchikey)
                    if structure is None:
                        entry = invalid_molecules.setdefault(inchikey, {
                            "reason": invalid_reasons.get(inchikey, "missing_sdf_structure"),
                            "spectrum_count": 0,
                            "example_sample_ids": [],
                        })
                        entry["spectrum_count"] += 1
                        if len(entry["example_sample_ids"]) < 5:
                            entry["example_sample_ids"].append(sample_id)
                        continue
                    valid_count += 1

                    model_record = {
                        "sample_id": sample_id,
                        "formula": formula,
                        "precursor_mz": spectrum.get("precursor_mz"),
                        "precursor_type": spectrum.get("precursor_type"),
                        "collision_energy": spectrum.get("collision_energy"),
                        "spectrum_type": spectrum.get("spectrum_type"),
                        "instrument_type": spectrum.get("instrument_type"),
                        "ion_mode": spectrum.get("ion_mode"),
                        "peaks": spectrum.get("peaks", []),
                    }
                    truth_record = {
                        "sample_id": sample_id,
                        "target_inchikey": inchikey,
                        "target_smiles": structure,
                        "target_formula": formula,
                    }
                    model_out.write(json.dumps(model_record, ensure_ascii=False) + "\n")
                    truth_out.write(json.dumps(truth_record, ensure_ascii=False) + "\n")
                    if count % 20_000 == 0:
                        print(f"  已整理 {count:,}/{expected_samples:,} 条测试谱图", flush=True)

        if count != expected_samples:
            raise ValueError(f"导出谱图数不一致：期望 {expected_samples:,}，实际 {count:,}")
        invalid_tmp.write_text(
            json.dumps({
                "status": "invalid",
                "reason": "无法从 SDF 获得与测试 InChIKey 一致的可解析分子结构",
                "molecule_count": len(invalid_molecules),
                "spectrum_count": count - valid_count,
                "molecules": invalid_molecules,
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        input_tmp.replace(output_dir / "model_input.jsonl")
        truth_tmp.replace(output_dir / "ground_truth.jsonl")
        invalid_tmp.replace(output_dir / "invalid.json")
    except Exception:
        input_tmp.unlink(missing_ok=True)
        truth_tmp.unlink(missing_ok=True)
        invalid_tmp.unlink(missing_ok=True)
        raise
    return valid_count, count - valid_count


def main() -> int:
    parser = argparse.ArgumentParser(description="准备 NIST20 评测输入或碎片注释训练输入")
    parser.add_argument("--test-json", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--export-annotation-inputs",
        action="store_true",
        help="将 train/validation/test 分子级 JSON 展平为 Icicle 碎片注释器输入",
    )
    parser.add_argument("--train-json", type=Path, default=DEFAULT_SPLIT_DIR / "train.json")
    parser.add_argument("--validation-json", type=Path, default=DEFAULT_SPLIT_DIR / "validation.json")
    parser.add_argument("--test-split-json", type=Path, default=DEFAULT_SPLIT_DIR / "test.json")
    parser.add_argument("--overwrite", action="store_true",
                        help="重新生成已有的派生文件；原始数据划分不受影响")
    args = parser.parse_args()

    if args.export_annotation_inputs:
        split_paths = {
            "train": args.train_json,
            "validation": args.validation_json,
            "test": args.test_split_json,
        }
        missing = [path for path in split_paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"找不到数据划分文件: {missing}")
        if not args.sdf.is_file():
            raise FileNotFoundError(f"找不到 NIST20 SDF：{args.sdf}")
        nistno_to_key, id_to_key, wanted_keys, counts = collect_split_targets(split_paths)
        print(
            "正在从 NIST SDF 恢复 train/validation/test 目标结构 "
            f"（{len(wanted_keys):,} 个分子，{sum(counts.values()):,} 条谱图）……",
            flush=True,
        )
        smiles_map, invalid_reasons = recover_target_smiles(
            args.sdf, nistno_to_key, id_to_key, wanted_inchikeys=wanted_keys
        )
        if invalid_reasons:
            print(f"无法恢复目标结构的分子数：{len(invalid_reasons):,}", flush=True)
        for split_name, split_path in split_paths.items():
            written, skipped = write_annotation_inputs(
                split_name,
                split_path,
                args.output_dir / split_name,
                smiles_map,
                overwrite=args.overwrite,
            )
            print(
                f"{split_name}: 写入 {written:,} 条谱图，跳过 {skipped:,} 条无结构谱图",
                flush=True,
            )
        return 0

    if not args.test_json.is_file():
        raise FileNotFoundError(f"找不到测试集 JSON：{args.test_json}")
    if not args.sdf.is_file():
        raise FileNotFoundError(f"找不到 NIST20 SDF：{args.sdf}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing = {path.name for path in args.output_dir.iterdir()}
    allowed = {"model_input.jsonl", "ground_truth.jsonl", "invalid.json"}
    if existing and (not args.overwrite or not existing <= allowed):
        raise FileExistsError(
            f"输出目录非空或含有非派生文件：{args.output_dir}；"
            "如仅有三份派生文件，可用 --overwrite 重建"
        )

    nistno_to_key, id_to_key, sample_count = collect_targets(args.test_json)
    print(f"测试集包含 {sample_count:,} 条谱图，正在从 SDF 关联目标结构……", flush=True)
    smiles_map, invalid_reasons = recover_target_smiles(args.sdf, nistno_to_key, id_to_key)
    valid_count, invalid_count = write_jsonl_pair(
        args.test_json, args.output_dir, smiles_map, invalid_reasons, sample_count
    )
    print(
        f"已写入模型输入/真值：{valid_count:,} 条；"
        f"无有效真值的谱图写入 invalid.json：{invalid_count:,} 条",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise
