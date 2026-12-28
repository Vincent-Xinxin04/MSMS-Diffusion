"""Prepare molecule-level NIST20 data at a requested sampling fraction.

The original files are read only. Validation and test answers are copied to
separate reference files; they are never included in training inputs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
NIST20_FULL_DATASET_DIR = ROOT / "data" / "Processed data" / "NIST20_full_dataset"
RAW_DATA_DIRNAME = "raw_data"
ANNOTATION_DATA_DIRNAME = "annotation_data"
SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
ANNOTATION_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42_annotation_chem"
ELEMENT_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def file_state(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def prepared_file(data_dir: Path, filename: str) -> Path:
    """Resolve a prepared dataset file in the organized or legacy flat layout."""
    data_dir = Path(data_dir)
    if filename.endswith("_annotation.jsonl.gz") or filename.endswith("_references.json.gz"):
        subdir = ANNOTATION_DATA_DIRNAME
    else:
        subdir = RAW_DATA_DIRNAME
    organized = data_dir / subdir / filename
    legacy = data_dir / filename
    if (data_dir / RAW_DATA_DIRNAME).is_dir() or (data_dir / ANNOTATION_DATA_DIRNAME).is_dir():
        return organized
    if legacy.is_file():
        return legacy
    return organized


def stable_hash(seed: int, *parts: object) -> str:
    return hashlib.sha256((str(seed) + "|" + "|".join(map(str, parts))).encode()).hexdigest()


def spectrum_key(spectrum: dict) -> str:
    """Use source spectrum ID, with a content fallback shared by raw/annotation."""
    for name in ("id", "spectrum_index", "sample_id"):
        value = spectrum.get(name)
        if value is not None and str(value):
            return f"{name}:{value}"
    fields = {key: spectrum.get(key) for key in (
        "peaks", "precursor_type", "collision_energy", "instrument_type", "ion_mode"
    )}
    return "content:" + hashlib.sha256(
        json.dumps(fields, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def iter_annotation_rows(path: Path):
    """Reuse a complete, source-validated JSONL annotation cache when available."""
    path = Path(path).resolve()
    stat = path.stat()
    expected = {
        "schema_version": 1,
        "source_path": str(path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "retain_unannotated": True,
    }
    cache_root = path.parent / ".training_shards"
    valid_caches = []
    for manifest_path in cache_root.glob(f"{path.name}.*/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            signature = manifest.get("signature", {})
            if any(signature.get(key) != value for key, value in expected.items()):
                continue
            outputs = manifest.get("outputs", [])
            if not outputs or int(signature.get("num_shards", 0)) != len(outputs):
                continue
            expected_count = manifest.get("record_count", manifest.get("estimated_record_count"))
            shard_paths = []
            for output in outputs:
                shard_path = manifest_path.parent / output["name"]
                if not shard_path.is_file() or shard_path.stat().st_size != output.get("size"):
                    break
                shard_paths.append(shard_path)
            if len(shard_paths) == len(outputs):
                valid_caches.append((len(shard_paths), manifest_path.parent, shard_paths, expected_count))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue

    if valid_caches:
        _, cache_dir, shard_paths, expected_count = min(valid_caches, key=lambda item: item[0])
        print(f"复用已验证的注释分片缓存: {cache_dir}", flush=True)
        row_count = 0
        for shard_path in shard_paths:
            with gzip.open(shard_path, "rt", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"注释缓存 JSONL 第 {line_number} 行无法解析: {shard_path}") from exc
                    if row.get("original_record"):
                        row_count += 1
                        yield row
        if expected_count is not None and row_count != int(expected_count):
            raise ValueError(f"注释缓存记录数不匹配: {row_count}/{expected_count}；{cache_dir}")
        return

    from src.datasets.fegdif_dataset import _iter_expanded_annotation_rows
    yield from _iter_expanded_annotation_rows(path, retain_unannotated=True)


def valid_spectrum(spectrum: dict) -> bool:
    if spectrum.get("spectrum_type") not in (None, "MS2"):
        return False
    for peak in spectrum.get("peaks") or []:
        try:
            mz, intensity = ((peak["mz"], peak["intensity"])
                             if isinstance(peak, dict) else peak[:2])
            if math.isfinite(float(mz)) and float(mz) > 0 and math.isfinite(float(intensity)) and float(intensity) > 0:
                return True
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            continue
    return False


def stratum(molecule: dict, spectra: list[dict]) -> str:
    counts = ELEMENT_RE.findall(str(molecule.get("formula") or ""))
    heavy = sum(int(number or 1) for element, number in counts if element not in ("H", "D"))
    size = "small" if heavy <= 15 else "medium" if heavy <= 25 else "large"
    modes = {str(row.get("ion_mode") or "").upper() for row in spectra}
    mode = next(iter(modes)) if len(modes) == 1 else "mixed"
    abundance = "one" if len(spectra) == 1 else "few" if len(spectra) <= 4 else "many"
    return f"{size}|{mode}|{abundance}"


def select_molecules(groups: list[tuple[str, str]], fraction: float, seed: int) -> set[str]:
    """Select exactly round(n*fraction), approximately preserving coarse strata."""
    strata: dict[str, list[str]] = defaultdict(list)
    for key, label in groups:
        strata[label].append(key)
    goal = round(len(groups) * fraction)
    allocations = {label: int(len(keys) * fraction) for label, keys in strata.items()}
    remaining = goal - sum(allocations.values())
    remainder_order = sorted(strata, key=lambda label: (
        -(len(strata[label]) * fraction - allocations[label]), stable_hash(seed, label)
    ))
    for label in remainder_order[:remaining]:
        allocations[label] += 1
    selected = set()
    for label, keys in strata.items():
        selected.update(sorted(keys, key=lambda key: stable_hash(seed, key))[:allocations[label]])
    if len(selected) != goal:
        raise AssertionError("分层抽样未得到预期分子数")
    return selected


def remove_cross_split_connectivity(
    groups_by_split: dict[str, list[tuple[str, str]]]
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[str]]]:
    """Keep train first, then validation, then test; never move a molecule."""
    seen: set[str] = set()
    cleaned: dict[str, list[tuple[str, str]]] = {}
    excluded: dict[str, list[str]] = {}
    for split in ("train", "validation", "test"):
        groups = groups_by_split[split]
        kept = [(key, label) for key, label in groups if key.split("-")[0] not in seen]
        cleaned[split] = kept
        excluded[split] = sorted(key for key, _ in groups if key.split("-")[0] in seen)
        seen.update(key.split("-")[0] for key, _ in kept)
    return cleaned, excluded


def select_spectra(key: str, spectra: list[dict], limit: int, seed: int) -> list[dict]:
    """Choose different acquisition conditions first, then stable-random fill."""
    ordered = sorted(spectra, key=lambda row: stable_hash(seed, key, spectrum_key(row)))
    result, used_conditions = [], set()
    for row in ordered:
        condition = tuple(str(row.get(field) or "") for field in (
            "precursor_type", "collision_energy", "instrument_type", "ion_mode"
        ))
        if condition not in used_conditions:
            result.append(row)
            used_conditions.add(condition)
            if len(result) == limit:
                return result
    chosen = {spectrum_key(row) for row in result}
    result.extend(row for row in ordered if spectrum_key(row) not in chosen)
    return result[:limit]


def iter_groups(path: Path):
    import ijson
    with path.open("rb") as source:
        yield from ijson.kvitems(source, "", use_float=True)


def write_grouped(path: Path, rows) -> int:
    """Keep the indentation required by RawSpectrumSplit's mmap index."""
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("{\n")
        for key, molecule in rows:
            if count:
                stream.write(",\n")
            encoded = json.dumps(molecule, ensure_ascii=False, indent=2)
            stream.write("  " + json.dumps(key, ensure_ascii=False) + ": " + encoded.replace("\n", "\n  "))
            count += 1
        stream.write("\n}\n")
    return count


def ensure_encoder_validation_view(output: Path, manifest: dict, seed: int) -> Path:
    """Make a paired validation view without re-reading the large annotations."""
    target = prepared_file(output, "encoder_validation.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return target
    chosen_keys = set(manifest["selected_inchikeys"]["validation"])
    source = SPLIT_DIR / "validation.json"
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    paired_groups = 0
    try:
        def rows():
            nonlocal paired_groups
            for key, molecule in tqdm(iter_groups(source), desc="准备编码器配对验证谱图", unit="molecule"):
                if key not in chosen_keys:
                    continue
                usable = [row for row in molecule.get("spectra", []) if valid_spectrum(row)]
                selected = select_spectra(key, usable, 2, seed)
                paired_groups += len(selected) >= 2
                yield key, {**molecule, "spectra": selected}
        written = write_grouped(temporary, rows())
        if written != len(chosen_keys) or paired_groups < 2:
            raise ValueError(f"编码器验证谱图不足：选中分子 {written}/{len(chosen_keys)}，"
                             f"有两张谱图的分子 {paired_groups}（至少需要 2）")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"编码器配对验证视图: {paired_groups} 个分子各有至少两张 MS2；{target}", flush=True)
    return target


def read_references(path: Path) -> dict[str, object]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    structures = payload.get("structures", payload)
    if not isinstance(structures, dict):
        raise ValueError(f"无效参考结构文件: {path}")
    return structures


def prepare(
    output: Path,
    fraction: float,
    seed: int,
    train_spectra: int = 4,
    annotation_dir: Path | None = None,
    supplemental_annotation_dirs: list[Path] | None = None,
) -> dict:
    if not 0 < fraction <= 1 or train_spectra < 1:
        raise ValueError("fraction 必须在 (0,1]；train_spectra 必须大于 0")
    output.mkdir(parents=True, exist_ok=True)
    inputs = {split: SPLIT_DIR / f"{split}.json" for split in ("train", "validation", "test")}
    references = {split: SPLIT_DIR / "references" / f"{split}_references.json.gz" for split in inputs}
    annotation_roots = [Path(annotation_dir or ANNOTATION_DIR).expanduser().resolve()]
    annotation_roots.extend(Path(path).expanduser().resolve() for path in (supplemental_annotation_dirs or []))
    annotations = {
        split: [root / f"{split}_annotation.json.gz" for root in annotation_roots]
        for split in ("train", "validation")
    }
    annotation_paths = [path for paths in annotations.values() for path in paths]
    for path in (*inputs.values(), *references.values(), *annotation_paths):
        if not path.is_file():
            raise FileNotFoundError(f"实验输入不存在: {path}")
    signature = {"protocol_version": 2, "fraction": fraction, "seed": seed, "train_spectra": train_spectra,
                 "inputs": {str(path): file_state(path) for path in (*inputs.values(), *references.values(), *annotation_paths)}}
    manifest_path = output / "manifest.json"
    structured_layout = True
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("signature") != signature:
            raise ValueError(f"已有子集的源文件或参数不同，请使用新的 --run-dir：{output.parent}")
        structured_layout = previous.get("data_layout") == "raw_data+annotation_data"
        names = [f"{split}.json" for split in inputs]
        names += [f"{split}_inputs.jsonl.gz" for split in inputs]
        names += [f"{split}_references.json.gz" for split in inputs]
        names += [f"{split}_annotation.jsonl.gz" for split in annotations]
        expected = [prepared_file(output, name) for name in names]
        if all(path.is_file() for path in expected):
            print(f"复用固定实验子集: {output}", flush=True)
            ensure_encoder_validation_view(output, previous, seed)
            return previous

    if structured_layout:
        (output / RAW_DATA_DIRNAME).mkdir(parents=True, exist_ok=True)
        (output / ANNOTATION_DATA_DIRNAME).mkdir(parents=True, exist_ok=True)

    source_references = {split: read_references(path) for split, path in references.items()}
    groups_by_split: dict[str, list[tuple[str, str]]] = {}
    for split, path in inputs.items():
        groups = []
        for key, molecule in tqdm(iter_groups(path), desc=f"扫描 {split} 分子组", unit="molecule"):
            usable = [row for row in molecule.get("spectra", []) if valid_spectrum(row)]
            if usable and key in source_references[split]:
                groups.append((key, stratum(molecule, usable)))
        groups_by_split[split] = groups
    cleaned_groups, excluded_overlap = remove_cross_split_connectivity(groups_by_split)
    selected_keys: dict[str, set[str]] = {}
    counts: dict[str, dict] = {}
    for split, groups in cleaned_groups.items():
        selected_keys[split] = select_molecules(groups, fraction, seed)
        full_strata = Counter(label for _, label in groups)
        chosen_strata = Counter(label for key, label in groups if key in selected_keys[split])
        counts[split] = {"source_eligible_molecules": len(groups_by_split[split]),
                         "excluded_cross_split_connectivity": len(excluded_overlap[split]),
                         "eligible_molecules": len(groups), "selected_molecules": len(selected_keys[split]),
                         "strata_full": dict(sorted(full_strata.items())),
                         "strata_selected": dict(sorted(chosen_strata.items()))}
        print(f"{split}: 排除跨集合重复连接结构 {len(excluded_overlap[split])} 个；"
              f"选中 {len(selected_keys[split])}/{len(groups)} 个分子", flush=True)

    selected_spectra: dict[str, dict[str, set[str]]] = {}
    for split, path in inputs.items():
        selected_spectra[split] = {}
        limit = train_spectra if split == "train" else 1
        inference_file = prepared_file(output, f"{split}_inputs.jsonl.gz")
        with gzip.open(inference_file, "wt", encoding="utf-8") as inference:
            def chosen_rows():
                for key, molecule in tqdm(iter_groups(path), desc=f"写入 {split} 固定子集", unit="molecule"):
                    if key not in selected_keys[split]:
                        continue
                    usable = [row for row in molecule.get("spectra", []) if valid_spectrum(row)]
                    chosen = select_spectra(key, usable, limit, seed)
                    ids = [spectrum_key(row) for row in chosen]
                    if len(set(ids)) != len(ids):
                        raise ValueError(f"同一分子出现重复谱图标识: {split}/{key}")
                    selected_spectra[split][key] = set(ids)
                    for row in chosen:
                        inference.write(json.dumps({**row, "inchikey": key,
                            "formula": molecule["formula"]}, ensure_ascii=False) + "\n")
                    yield key, {**molecule, "spectra": chosen}
            written = write_grouped(prepared_file(output, f"{split}.json"), chosen_rows())
        if written != len(selected_keys[split]):
            raise ValueError(f"{split} 原始文件二次扫描的分子数发生变化")
        counts[split]["selected_spectra"] = sum(map(len, selected_spectra[split].values()))
        source_refs = source_references[split]
        missing_refs = selected_keys[split] - set(source_refs)
        if missing_refs:
            raise ValueError(f"{split} 缺少 {len(missing_refs)} 个参考结构，例如 {next(iter(missing_refs))}")
        with gzip.open(prepared_file(output, f"{split}_references.json.gz"), "wt", encoding="utf-8") as stream:
            json.dump({"structures": {key: source_refs[key] for key in sorted(selected_keys[split])}}, stream, ensure_ascii=False)

    for split, paths in annotations.items():
        seen: dict[str, set[str]] = defaultdict(set)
        annotation_status_counts: Counter[str] = Counter()
        count = 0
        with gzip.open(prepared_file(output, f"{split}_annotation.jsonl.gz"), "wt", encoding="utf-8") as stream:
            for path in paths:
                for row in tqdm(iter_annotation_rows(path),
                                desc=f"对齐 {split} 注释 {path.parent.name}", unit="spectrum"):
                    record = row.get("original_record") or {}
                    key = str(record.get("inchikey") or "")
                    if key not in selected_spectra[split]:
                        continue
                    spectrum_id = spectrum_key(record)
                    if spectrum_id not in selected_spectra[split][key]:
                        continue
                    if spectrum_id in seen[key]:
                        raise ValueError(f"注释中出现重复谱图: {split}/{key}/{spectrum_id}")
                    seen[key].add(spectrum_id)
                    annotation_status_counts[str(row.get("status") or "missing_status")] += 1
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    count += 1
        expected = sum(map(len, selected_spectra[split].values()))
        if count != expected:
            examples = [(key, sorted(ids - seen[key])[:2]) for key, ids in selected_spectra[split].items() if ids - seen[key]]
            raise ValueError(f"{split} 注释/原始谱图标识不匹配: {count}/{expected}；样例 {examples[:3]}")
        counts[split]["annotation_spectra"] = count
        counts[split]["annotation_status_counts"] = dict(sorted(annotation_status_counts.items()))
    manifest = {"protocol": "fixed_molecule_stratified_subset_v3", "data_layout": "raw_data+annotation_data",
                "signature": signature,
                "counts": counts, "selected_inchikeys": {split: sorted(keys) for split, keys in selected_keys.items()},
                "excluded_cross_split_inchikeys": excluded_overlap,
                "test_policy": "prepared_only_until_explicit_final_evaluation"}
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    ensure_encoder_validation_view(output, manifest, seed)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=NIST20_FULL_DATASET_DIR)
    parser.add_argument("--annotation-dir", type=Path, default=ANNOTATION_DIR)
    parser.add_argument("--supplemental-annotation-dir", type=Path, action="append", default=[])
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-spectra-per-molecule", type=int, default=4)
    args = parser.parse_args()
    manifest = prepare(
        args.output_dir,
        args.fraction,
        args.seed,
        args.train_spectra_per_molecule,
        args.annotation_dir,
        args.supplemental_annotation_dir,
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
