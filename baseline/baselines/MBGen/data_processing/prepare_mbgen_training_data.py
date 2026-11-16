#!/usr/bin/env python3
"""Prepare MBGen's two training stages from the NIST20 train/validation split.

Only NIST20 train molecules are used for FP2Mol decoder pretraining. The
conditional spectrum model sees NIST20 train and validation spectra; the NIST20
test split is intentionally never read by this script.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any


MBGEN_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MBGEN_ROOT.parents[1]
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
DEFAULT_SDF = REPO_ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
DEFAULT_DATA_DIR = Path(os.environ.get("MBGEN_DATA_DIR", MBGEN_ROOT / "data"))
PREP_VERSION = 2
ATOM_TYPES = {"C", "O", "P", "N", "S", "Cl", "F", "H"}
FORMULA_RE = re.compile(r"([A-Z][a-z]*)([0-9]*)")


def _load_nist_preparation_module():
    module_path = REPO_ROOT / "src" / "data_processing" / "prepare_nist20.py"
    spec = importlib.util.spec_from_file_location("root_prepare_nist20", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 NIST20 解析器：{module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_signature(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def available_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def collect_nistno_targets(
    split_paths: list[Path], nist_prep
) -> tuple[dict[str, str], set[str], dict[str, int]]:
    """Map spectrum NISTNO to its split molecule key using bounded JSON reads."""
    nistno_to_key: dict[str, str] = {}
    molecule_keys: set[str] = set()
    spectrum_counts: dict[str, int] = {}
    for split_path in split_paths:
        split_name = split_path.stem
        spectrum_counts[split_name] = 0
        for inchikey, molecule in nist_prep.iter_json_object(
            split_path, progress_desc=f"扫描 NIST20 {split_name} 样本"
        ):
            inchikey = inchikey.upper()
            molecule_keys.add(inchikey)
            for spectrum in molecule.get("spectra", []):
                spectrum_counts[split_name] += 1
                nistno = str(spectrum.get("nistno") or "").strip()
                if not nistno:
                    continue
                previous = nistno_to_key.setdefault(nistno, inchikey)
                if previous != inchikey:
                    raise ValueError(f"NISTNO 对应多个 NIST20 分子：{nistno}")
    return nistno_to_key, molecule_keys, spectrum_counts


_SPECTRUM_WORKER: dict[str, Any] = {}


def initialize_spectrum_worker(nist_root: str) -> None:
    """Load CPU chemistry dependencies once in each worker process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from rdkit import Chem, RDLogger
    import numpy as np
    from src.mist.utils.chem_utils import ION_LST, ion_remap
    from src.mist.utils.spectra_utils import get_output_dict, process_spec_file

    RDLogger.DisableLog("rdApp.*")
    _SPECTRUM_WORKER.update(
        Chem=Chem,
        np=np,
        ION_LST=set(ION_LST),
        ion_remap=dict(ion_remap),
        get_output_dict=get_output_dict,
        process_spec_file=process_spec_file,
        nist_root=Path(nist_root),
    )


def process_spectrum_group(
    task: tuple[Any, ...],
) -> tuple[str, int, dict[str, int], list[dict[str, str]]]:
    """Convert one molecule's spectra; workers write their uniquely named files."""
    (
        split_name, split_value, inchikey, formula, smiles, fp2mol_supported,
        first_counter, spectra,
    ) = task
    Chem = _SPECTRUM_WORKER["Chem"]
    np = _SPECTRUM_WORKER["np"]
    ion_remap = _SPECTRUM_WORKER["ion_remap"]
    ion_list = _SPECTRUM_WORKER["ION_LST"]
    nist_root = _SPECTRUM_WORKER["nist_root"]
    filtered: dict[str, int] = {}
    rows: list[dict[str, str]] = []

    reason = None
    molecule = None
    if not smiles:
        reason = "missing_structure"
    elif not fp2mol_supported:
        reason = "unsupported_molecule"
    elif not supported_formula(formula):
        reason = "unsupported_atom_type"
    else:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or any(atom.GetSymbol() not in ATOM_TYPES for atom in molecule.GetAtoms()):
            reason = "unsupported_atom_type"

    for offset, spectrum in enumerate(spectra):
        if reason is not None:
            filtered[reason] = filtered.get(reason, 0) + 1
            continue

        ionization = str(spectrum.get("precursor_type") or "").replace(" ", "")
        ionization = ion_remap.get(ionization, ionization)
        if ionization not in ion_list:
            filtered["unsupported_adduct"] = filtered.get("unsupported_adduct", 0) + 1
            continue

        peaks = spectrum.get("peaks") or []
        if not peaks:
            filtered["empty_spectrum"] = filtered.get("empty_spectrum", 0) + 1
            continue
        try:
            precursor_mz = float(spectrum.get("precursor_mz"))
            peak_array = np.asarray(peaks, dtype=np.float64)
            if (
                not np.isfinite(precursor_mz)
                or peak_array.ndim != 2
                or peak_array.shape[1] < 2
                or not np.isfinite(peak_array[:, :2]).all()
            ):
                raise ValueError("invalid spectrum")
        except (TypeError, ValueError):
            filtered["invalid_spectrum"] = filtered.get("invalid_spectrum", 0) + 1
            continue

        counter = first_counter + offset
        sample_id = f"NIST20-{split_name.upper()}-{counter:09d}"
        spec_path = nist_root / "spec_files" / f"{sample_id}.ms"
        subform_path = nist_root / "subformulae" / "default_subformulae" / f"{sample_id}.json"
        if not (spec_path.is_file() and subform_path.is_file()):
            try:
                processed = _SPECTRUM_WORKER["process_spec_file"](
                    {"parentmass": precursor_mz}, [("ms2", peak_array[:, :2])],
                    precision=4, max_inten=0.001, max_peaks=60,
                )
                subforms = _SPECTRUM_WORKER["get_output_dict"](
                    sample_id, processed, formula, "ppm", 15, ionization
                )
            except Exception:
                filtered["subformula_error"] = filtered.get("subformula_error", 0) + 1
                continue

            spec_lines = [
                f">compound {sample_id}",
                f">formula {formula}",
                f">parentmass {precursor_mz:.8f}",
                f">ionization {ionization}",
                f">InChiKey {inchikey}",
                f"#smiles {smiles}",
                f"#instrumentation {spectrum.get('instrument_type') or 'Unknown'}",
                "",
                ">ms2peaks",
            ]
            spec_lines.extend(
                f"{float(mz):.8f} {float(intensity):.8g}"
                for mz, intensity in peak_array[:, :2]
            )
            write_atomic(spec_path, "\n".join(spec_lines) + "\n")
            write_atomic(
                subform_path,
                json.dumps(subforms, ensure_ascii=False, separators=(",", ":")) + "\n",
            )

        rows.append({
            "dataset": "NIST20",
            "spec": sample_id,
            "ionization": ionization,
            "formula": formula,
            "smiles": smiles,
            "inchikey": inchikey,
            "instrument": str(spectrum.get("instrument_type") or "Unknown"),
        })
    return split_name, len(spectra), filtered, rows


def iter_spectrum_groups(
    split_paths: list[Path],
    nist_prep,
    smiles_by_key: dict[str, str],
    fp2mol_keys: dict[str, set[str]],
    limit: int,
):
    """Yield bounded per-molecule work items with stable spectrum IDs."""
    for split_path in split_paths:
        split_name = split_path.stem
        split_value = "train" if split_name == "train" else "val"
        counter = 0
        for inchikey, molecule in nist_prep.iter_json_object(split_path):
            spectra = molecule.get("spectra", []) or []
            if limit and counter >= limit:
                break
            selected = spectra[: max(0, limit - counter)] if limit else spectra
            if not selected:
                continue
            first_counter = counter + 1
            counter += len(selected)
            inchikey = inchikey.upper()
            yield (
                split_name,
                split_value,
                inchikey,
                str(molecule.get("formula") or ""),
                smiles_by_key.get(inchikey),
                inchikey in fp2mol_keys[split_name],
                first_counter,
                selected,
            )


def iter_spectrum_results(tasks, workers: int, nist_root: Path):
    if workers == 1:
        initialize_spectrum_worker(str(nist_root))
        yield from map(process_spectrum_group, tasks)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_spectrum_worker,
        initargs=(str(nist_root),),
    ) as executor:
        task_iter = iter(tasks)
        pending = deque()
        max_pending = workers * 4
        for _ in range(max_pending):
            try:
                pending.append(executor.submit(process_spectrum_group, next(task_iter)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft().result()
            try:
                pending.append(executor.submit(process_spectrum_group, next(task_iter)))
            except StopIteration:
                pass


def recover_split_smiles(sdf_path: Path, nistno_to_key: dict[str, str], wanted_keys: set[str], nist_prep, Chem):
    """Read only train/validation structures from SDF and verify their keys."""
    smiles_by_key: dict[str, str] = {}
    for record in nist_prep.iter_sdf_records(sdf_path, progress_desc="读取 NIST20 train/validation 分子结构"):
        properties, mol_block = nist_prep.parse_sdf_record(record)
        nistno = properties.get("NISTNO", "").strip()
        expected_key = nistno_to_key.get(nistno)
        if expected_key is None or expected_key not in wanted_keys or expected_key in smiles_by_key:
            continue

        molecule = Chem.MolFromMolBlock(mol_block, sanitize=True, removeHs=False, strictParsing=False)
        if molecule is None or molecule.GetNumAtoms() == 0:
            continue
        actual_key = Chem.MolToInchiKey(molecule).upper()
        if actual_key != expected_key:
            molecule_no_stereo = Chem.Mol(molecule)
            Chem.RemoveStereochemistry(molecule_no_stereo)
            if Chem.MolToInchiKey(molecule_no_stereo).upper() != expected_key:
                continue
            molecule = molecule_no_stereo
        smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        if smiles:
            smiles_by_key[expected_key] = smiles

    missing = wanted_keys.difference(smiles_by_key)
    if missing:
        print(f"警告：NIST20 train/validation 有 {len(missing):,} 个分子未能从 SDF 恢复结构。", flush=True)
    return smiles_by_key


def fp2mol_inchi(smiles: str, Chem, Descriptors) -> str | None:
    """Apply the official FP2Mol neutral, connected, supported-element filter."""
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        smiles = Chem.MolToSmiles(molecule, isomericSmiles=False)
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or "." in smiles or Descriptors.MolWt(molecule) >= 1500:
            return None
        if any(atom.GetFormalCharge() != 0 or atom.GetSymbol() not in ATOM_TYPES for atom in molecule.GetAtoms()):
            return None
        return Chem.MolToInchi(molecule)
    except Exception:
        return None


def supported_formula(formula: str) -> bool:
    parts = FORMULA_RE.findall(formula or "")
    return bool(parts) and "".join(element + count for element, count in parts) == formula and all(
        element in ATOM_TYPES for element, _ in parts
    )


def write_atomic(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        output.write(content)
    os.replace(temporary, path)


def clear_generated_nist20(data_dir: Path) -> None:
    """Remove only MBGen-derived NIST20 caches after source/version changes."""
    nist_root = (data_dir / "nist20").resolve()
    fp_root = (data_dir / "fp2mol" / "nist20").resolve()
    data_root = data_dir.resolve()
    for target in (nist_root, fp_root):
        if data_root not in target.parents:
            raise RuntimeError(f"拒绝清理数据根目录以外的路径：{target}")
    for target in (nist_root, fp_root):
        if target.exists():
            shutil.rmtree(target)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    split_paths = [args.split_dir / "train.json", args.split_dir / "validation.json"]
    for path in (*split_paths, args.sdf):
        if not path.is_file():
            raise FileNotFoundError(f"缺少 NIST20 训练数据源：{path}")

    data_dir = args.data_dir.resolve()
    nist_root = data_dir / "nist20"
    fp_raw_dir = data_dir / "fp2mol" / "nist20" / "preprocessed"
    marker_path = nist_root / "prepare_manifest.json"
    sources = {str(path.resolve()): file_signature(path) for path in (*split_paths, args.sdf)}
    expected = {"version": PREP_VERSION, "sources": sources}
    try:
        previous = json.loads(marker_path.read_text(encoding="utf-8"))
        complete_files = (
            nist_root / "labels.tsv",
            nist_root / "split.tsv",
            fp_raw_dir / "nist20_train.csv",
            fp_raw_dir / "nist20_val.csv",
        )
        same_limit = previous.get("limit_per_split") == (args.limit or None)
        if (
            previous.get("status") == "completed"
            and previous.get("version") == expected["version"]
            and previous.get("sources") == sources
            and same_limit
            and all(path.is_file() for path in complete_files)
            and (data_dir / "fp2mol" / "nist20" / "stats").is_dir()
            and any((nist_root / "spec_files").glob("*.ms"))
        ):
            print("MBGen NIST20 train/validation 数据已完整准备，跳过转换。", flush=True)
            return previous
    except (OSError, ValueError, TypeError):
        previous = {}

    in_progress = previous.get("status") == "preparing" and previous.get("version") == expected["version"] and previous.get("sources") == sources
    fp_dataset_root = data_dir / "fp2mol" / "nist20"
    if not in_progress:
        clear_generated_nist20(data_dir)
        nist_root.mkdir(parents=True, exist_ok=True)
        (nist_root / "spec_files").mkdir(parents=True, exist_ok=True)
        (nist_root / "subformulae" / "default_subformulae").mkdir(parents=True, exist_ok=True)
        fp_raw_dir.mkdir(parents=True, exist_ok=True)
        (fp_dataset_root / "stats").mkdir(parents=True, exist_ok=True)
    else:
        nist_root.mkdir(parents=True, exist_ok=True)
        (nist_root / "spec_files").mkdir(parents=True, exist_ok=True)
        (nist_root / "subformulae" / "default_subformulae").mkdir(parents=True, exist_ok=True)
        fp_raw_dir.mkdir(parents=True, exist_ok=True)
        (fp_dataset_root / "stats").mkdir(parents=True, exist_ok=True)

    marker = {**expected, "status": "preparing"}
    write_atomic(marker_path, json.dumps(marker, ensure_ascii=False, indent=2) + "\n")

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
        import numpy as np
        from tqdm import tqdm
    except Exception as exc:
        raise RuntimeError("MBGen NIST20 数据转换需要 MBGen 环境中的 RDKit、NumPy 和 MIST 工具。") from exc

    RDLogger.DisableLog("rdApp.*")
    nist_prep = _load_nist_preparation_module()
    nistno_to_key, molecule_keys, source_spectrum_counts = collect_nistno_targets(split_paths, nist_prep)
    smiles_cache_path = nist_root / "train_validation_smiles.json"
    try:
        cache = json.loads(smiles_cache_path.read_text(encoding="utf-8"))
        smiles_by_key = cache.get("smiles", {}) if cache.get("sources") == sources else {}
    except (OSError, ValueError, TypeError):
        smiles_by_key = {}
    if not smiles_by_key:
        smiles_by_key = recover_split_smiles(args.sdf, nistno_to_key, molecule_keys, nist_prep, Chem)
        write_atomic(smiles_cache_path, json.dumps({"sources": sources, "smiles": smiles_by_key}, ensure_ascii=False, separators=(",", ":")) + "\n")

    fp_counts = {}
    fp2mol_keys: dict[str, set[str]] = {}
    for split_name, output_name in (("train", "nist20_train.csv"), ("validation", "nist20_val.csv")):
        split_path = args.split_dir / f"{split_name}.json"
        inchis: set[str] = set()
        supported_keys: set[str] = set()
        for inchikey, _ in nist_prep.iter_json_object(split_path, progress_desc=f"整理 FP2Mol {split_name} 分子"):
            smiles = smiles_by_key.get(inchikey.upper())
            if smiles:
                inchi = fp2mol_inchi(smiles, Chem, Descriptors)
                if inchi:
                    inchis.add(inchi)
                    supported_keys.add(inchikey.upper())
        target = fp_raw_dir / output_name
        temporary = target.with_name(target.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("inchi",))
            writer.writerows((inchi,) for inchi in sorted(inchis))
        os.replace(temporary, target)
        fp_counts[split_name] = len(inchis)
        fp2mol_keys[split_name] = supported_keys

    labels_tmp = nist_root / "labels.tsv.tmp"
    split_tmp = nist_root / "split.tsv.tmp"
    filtered: dict[str, int] = {}
    spectrum_counts = {"train": 0, "validation": 0}
    with labels_tmp.open("w", encoding="utf-8", newline="") as labels_file, split_tmp.open(
        "w", encoding="utf-8", newline=""
    ) as split_file:
        label_writer = csv.DictWriter(
            labels_file,
            fieldnames=("dataset", "spec", "ionization", "formula", "smiles", "inchikey", "instrument"),
            delimiter="\t",
        )
        split_writer = csv.DictWriter(split_file, fieldnames=("name", "split"), delimiter="\t")
        label_writer.writeheader()
        split_writer.writeheader()

        total_spectra = sum(
            min(count, args.limit) if args.limit else count
            for count in source_spectrum_counts.values()
        )
        progress = tqdm(total=total_spectra, desc="准备 MBGen NIST20 train/validation", unit="谱图", dynamic_ncols=True)
        try:
            tasks = iter_spectrum_groups(
                split_paths, nist_prep, smiles_by_key, fp2mol_keys, args.limit
            )
            for split_name, processed_count, rejected, rows in iter_spectrum_results(
                tasks, args.workers, nist_root
            ):
                progress.update(processed_count)
                for reason, count in rejected.items():
                    filtered[reason] = filtered.get(reason, 0) + count
                for row in rows:
                    label_writer.writerow(row)
                    split_value = "train" if split_name == "train" else "val"
                    split_writer.writerow({"name": row["spec"], "split": split_value})
                    spectrum_counts[split_name] += 1
        finally:
            progress.close()

    os.replace(labels_tmp, nist_root / "labels.tsv")
    os.replace(split_tmp, nist_root / "split.tsv")
    if not spectrum_counts["train"] or not spectrum_counts["validation"]:
        raise RuntimeError(f"NIST20 train/validation 可用谱图为空：{spectrum_counts}；筛除统计：{filtered}")

    result = {
        **expected,
        "status": "completed",
        "training_dataset": "NIST20",
        "decoder_pretraining_dataset": "NIST20 train molecules only",
        "fp2mol_unique_molecules": fp_counts,
        "spectrum_counts": spectrum_counts,
        "filtered_spectra": filtered,
        "limit_per_split": args.limit or None,
        "preparation_workers": args.workers,
    }
    write_atomic(marker_path, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        "MBGen NIST20 数据准备完成："
        f"FP2Mol train/val 分子 {fp_counts['train']:,}/{fp_counts['validation']:,}；"
        f"Spec2Mol train/val 谱图 {spectrum_counts['train']:,}/{spectrum_counts['validation']:,}。",
        flush=True,
    )
    if filtered:
        print("筛除谱图：" + ", ".join(f"{key}={value:,}" for key, value in sorted(filtered.items())), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="从 NIST20 train/validation 生成 MBGen 训练数据")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--limit", type=int, default=0, help="每个 split 仅准备前 N 条谱图，用于 smoke check")
    default_workers = min(8, available_cpu_count())
    worker_override = os.environ.get("MBGEN_PREP_WORKERS")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(worker_override) if worker_override else default_workers,
        help=f"谱图转换进程数（默认 {default_workers}；也可用 MBGEN_PREP_WORKERS 设置）",
    )
    args = parser.parse_args()
    if args.limit < 0:
        raise ValueError("--limit 不能小于零")
    if args.workers < 1:
        raise ValueError("--workers 必须至少为 1")
    prepare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
