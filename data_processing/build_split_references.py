"""从 NIST SDF 为固定 train/validation/test 划分生成一次性结构参考表。

输出按 InChIKey 索引 canonical isomeric SMILES。训练参考表用于估计全局键类别
先验；validation/test 参考表仅供生成后的评估。SDF 仅在运行本脚本时扫描一次。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from tqdm.auto import tqdm

from src.datasets.fegdif_dataset import _iter_json_object


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
DEFAULT_SDF = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
SPLITS = ("train", "validation", "test")
PROPERTY_PATTERN = re.compile(rb"^\s*>\s*<([^>]+)>")


def iter_sdf_records(path: Path):
    """逐条读取 SDF，避免把数 GB 的原始文件载入内存。"""
    record = bytearray()
    with path.open("rb") as source:
        for line in source:
            record.extend(line)
            if line.strip() == b"$$$$":
                yield bytes(record)
                record.clear()
    if record.strip():
        yield bytes(record)


def parse_sdf_record(record: bytes) -> tuple[dict[str, str], str]:
    lines = record.splitlines()
    properties: dict[str, str] = {}
    index = 0
    while index < len(lines):
        match = PROPERTY_PATTERN.match(lines[index])
        if not match:
            index += 1
            continue
        name = match.group(1).decode("utf-8", errors="replace").strip().upper()
        index += 1
        values = []
        while index < len(lines) and lines[index].strip():
            values.append(lines[index].decode("utf-8", errors="replace").strip())
            index += 1
        properties[name] = "\n".join(values)
        index += 1

    mol_lines = []
    for line in record.splitlines(keepends=True):
        mol_lines.append(line)
        if line.strip() == b"M  END":
            break
    mol_block = b"".join(mol_lines).decode("utf-8", errors="replace")
    return properties, mol_block


def collect_split_keys(split_dir: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    keys_by_split: dict[str, set[str]] = {}
    key_to_split: dict[str, str] = {}
    for split in SPLITS:
        split_path = split_dir / f"{split}.json"
        if not split_path.is_file():
            raise FileNotFoundError(f"找不到 split 文件：{split_path}")
        keys = set()
        for key, molecule in tqdm(
            _iter_json_object(split_path), desc=f"读取 {split} 分子键", unit="molecule"
        ):
            inchikey = str(molecule.get("inchikey") or key).strip().upper()
            top_key = str(key).strip().upper()
            if not inchikey:
                raise ValueError(f"{split_path} 中发现空 InChIKey")
            if top_key and top_key != inchikey:
                raise ValueError(
                    f"{split_path} 顶层键与 molecule.inchikey 不一致：{top_key} != {inchikey}"
                )
            keys.add(inchikey)
        keys_by_split[split] = keys
        for inchikey in keys:
            previous = key_to_split.setdefault(inchikey, split)
            if previous != split:
                raise ValueError(f"分子泄漏：InChIKey {inchikey} 同时出现在 {previous}/{split}")
        print(f"{split}: {len(keys):,} 个分子", flush=True)
    return keys_by_split, key_to_split


def recover_structures(sdf_path: Path, key_to_split: dict[str, str]):
    structures = {split: {} for split in SPLITS}
    errors: dict[str, str] = {}
    if not key_to_split:
        return structures, errors

    RDLogger.DisableLog("rdApp.error")
    records = tqdm(iter_sdf_records(sdf_path), desc="扫描 NIST SDF", unit="record")
    for index, record in enumerate(records, start=1):
        properties, mol_block = parse_sdf_record(record)
        inchikey = properties.get("INCHIKEY", "").strip().upper()
        split = key_to_split.get(inchikey)
        if split is None or inchikey in structures[split]:
            continue
        try:
            mol = Chem.MolFromMolBlock(
                mol_block, sanitize=True, removeHs=False, strictParsing=False
            )
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError("SDF 记录没有可解析分子")
            mol = Chem.RemoveHs(mol)
            observed_key = Chem.MolToInchiKey(mol).upper()
            if observed_key != inchikey:
                mol_without_stereo = Chem.Mol(mol)
                Chem.RemoveStereochemistry(mol_without_stereo)
                if Chem.MolToInchiKey(mol_without_stereo).upper() != inchikey:
                    raise ValueError("SDF 分子结构与 InChIKey 不一致")
                mol = mol_without_stereo
            smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            roundtrip = Chem.MolFromSmiles(smiles) if smiles else None
            if roundtrip is None or Chem.MolToInchiKey(roundtrip).upper() != inchikey:
                raise ValueError("canonical SMILES 往返校验失败")
            structures[split][inchikey] = {
                "smiles": smiles,
                "formula": rdMolDescriptors.CalcMolFormula(mol),
            }
            errors.pop(inchikey, None)
        except Exception as exc:
            errors.setdefault(inchikey, f"{type(exc).__name__}: {exc}")

        if index % 100_000 == 0:
            records.set_postfix(
                recovered=sum(len(values) for values in structures.values()),
                target=len(key_to_split),
            )
        recovered_count = sum(len(values) for values in structures.values())
        if recovered_count == len(key_to_split):
            break

    for inchikey in key_to_split:
        recovered = any(inchikey in structures[split] for split in SPLITS)
        if not recovered:
            errors.setdefault(inchikey, "SDF 中没有找到可用的对应结构")
    return structures, errors


def write_gzip_json(path: Path, value: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"输出已存在：{path}；若确认重建请传入 --overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            stream.write("\n")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(path)
        if os.name != "nt":
            try:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="为固定的 NIST20 train/validation/test split 生成 InChIKey→真实结构答案表。"
    )
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已经生成的答案表")
    args = parser.parse_args()
    output_dir = args.output_dir or args.split_dir / "references"
    if not args.sdf.is_file():
        raise FileNotFoundError(f"找不到 NIST SDF：{args.sdf}")
    expected_outputs = [
        output_dir / f"{split}_references.json.gz" for split in SPLITS
    ] + [output_dir / "manifest.json.gz"]
    existing_outputs = [path for path in expected_outputs if path.exists()]
    if existing_outputs and not args.overwrite:
        raise FileExistsError(
            "答案表已存在，避免重复扫描 SDF 已停止："
            f"{existing_outputs[0]}；确认重建时请传入 --overwrite"
        )

    keys_by_split, key_to_split = collect_split_keys(args.split_dir)
    print(f"目标分子总数：{len(key_to_split):,}；开始扫描 SDF。", flush=True)
    structures, errors = recover_structures(args.sdf, key_to_split)

    manifest = {
        "schema_version": 1,
        "source_sdf": str(args.sdf),
        "source_split_dir": str(args.split_dir),
        "lookup_key": "InChIKey",
        "reference_field": "canonical_isomeric_smiles",
        "splits": {},
    }
    for split in SPLITS:
        found = structures[split]
        missing = sorted(keys_by_split[split].difference(found))
        output_path = output_dir / f"{split}_references.json.gz"
        payload = {
            "schema_version": 1,
            "split": split,
            "lookup_key": "InChIKey",
            "structures": found,
            "missing_inchikeys": missing,
            "errors": {key: errors[key] for key in missing if key in errors},
        }
        write_gzip_json(output_path, payload, args.overwrite)
        manifest["splits"][split] = {
            "source_molecule_count": len(keys_by_split[split]),
            "recovered_structure_count": len(found),
            "missing_structure_count": len(missing),
            "reference_file": output_path.name,
        }
        print(
            f"{split}: 已恢复 {len(found):,}/{len(keys_by_split[split]):,}；"
            f"缺失 {len(missing):,}；保存到 {output_path}",
            flush=True,
        )

    write_gzip_json(output_dir / "manifest.json.gz", manifest, args.overwrite)
    print(f"答案表生成完成：{output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr, flush=True)
        raise
