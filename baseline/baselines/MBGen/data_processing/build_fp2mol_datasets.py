import random
import os
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import Descriptors

random.seed(42)

DATA_DIR = Path(
    os.environ.get("MBGEN_DATA_DIR", Path(__file__).resolve().parents[1] / "data")
)
CACHE_DIR = DATA_DIR / "fp2mol" / ".preprocess_cache"
CACHE_VERSION = 1


def data_path(relative_path):
    return str(DATA_DIR / relative_path)


def source_signature(paths):
    signature = {}
    for source in paths:
        path = Path(source).resolve()
        stat = path.stat()
        signature[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return signature


def load_preprocess_cache(name, sources):
    path = CACHE_DIR / f"{name}.json"
    expected_sources = source_signature(sources)
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(cached, dict)
        or cached.get("version") != CACHE_VERSION
        or cached.get("sources") != expected_sources
        or not isinstance(cached.get("data"), dict)
    ):
        return None
    print(f"复用 {name} 已完成的清洗缓存。", flush=True)
    return cached["data"]


def save_preprocess_cache(name, sources, data):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.json"
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(
            {
                "version": CACHE_VERSION,
                "sources": source_signature(sources),
                "data": data,
            },
            target,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def load_or_cache_smiles(name, sources, loader):
    cached = load_preprocess_cache(f"{name}_smiles", sources)
    if (
        cached is not None
        and isinstance(cached.get("smiles"), list)
        and all(isinstance(value, str) for value in cached["smiles"])
    ):
        return cached["smiles"]
    smiles = sorted({value for value in loader() if isinstance(value, str) and value})
    save_preprocess_cache(f"{name}_smiles", sources, {"smiles": smiles})
    return smiles


def clean_smiles_with_resume(name, sources, smiles, description, batch_size=5000):
    """Clean a large SMILES collection, checkpointing progress every batch."""
    expected_sources = source_signature(sources)
    progress_path = CACHE_DIR / f"{name}.progress.jsonl"
    progress_meta_path = CACHE_DIR / f"{name}.progress.json"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    processed_count = 0
    byte_offset = 0
    try:
        metadata = json.loads(progress_meta_path.read_text(encoding="utf-8"))
        valid = (
            isinstance(metadata, dict)
            and metadata.get("version") == CACHE_VERSION
            and metadata.get("sources") == expected_sources
            and metadata.get("item_count") == len(smiles)
            and isinstance(metadata.get("processed_count"), int)
            and isinstance(metadata.get("byte_offset"), int)
            and 0 <= metadata["processed_count"] <= len(smiles)
            and 0 <= metadata["byte_offset"] <= progress_path.stat().st_size
        )
        if valid:
            processed_count = metadata["processed_count"]
            byte_offset = metadata["byte_offset"]
    except (OSError, ValueError, TypeError):
        valid = False

    if valid:
        with progress_path.open("r+b") as progress_file:
            progress_file.truncate(byte_offset)
        print(
            f"从已保存进度继续 {description}：{processed_count:,}/{len(smiles):,}",
            flush=True,
        )
    else:
        processed_count = 0
        byte_offset = 0
        with progress_path.open("wb"):
            pass

    for start in tqdm(
        range(processed_count, len(smiles), batch_size),
        desc=description,
        initial=processed_count // batch_size,
        total=(len(smiles) + batch_size - 1) // batch_size,
        leave=False,
    ):
        end = min(start + batch_size, len(smiles))
        cleaned_inchis = []
        for smi in smiles[start:end]:
            try:
                mol = Chem.MolFromSmiles(smi)
                smi = Chem.MolToSmiles(mol, isomericSmiles=False)
                mol = Chem.MolFromSmiles(smi)
                if filter_with_atom_types(mol):
                    cleaned_inchis.append(Chem.MolToInchi(mol))
            except Exception:
                pass

        with progress_path.open("ab") as progress_file:
            for inchi in cleaned_inchis:
                progress_file.write((json.dumps(inchi) + "\n").encode("utf-8"))
            progress_file.flush()
            os.fsync(progress_file.fileno())
            byte_offset = progress_file.tell()

        processed_count = end
        temporary_meta = progress_meta_path.with_name(progress_meta_path.name + ".tmp")
        temporary_meta.write_text(
            json.dumps(
                {
                    "version": CACHE_VERSION,
                    "sources": expected_sources,
                    "item_count": len(smiles),
                    "processed_count": processed_count,
                    "byte_offset": byte_offset,
                },
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_meta, progress_meta_path)

    inchi_set = set()
    with progress_path.open("r", encoding="utf-8") as progress_file:
        for line in progress_file:
            if line.strip():
                inchi_set.add(json.loads(line))
    result = {"inchis": sorted(inchi_set)}
    save_preprocess_cache(name, sources, result)
    progress_path.unlink(missing_ok=True)
    progress_meta_path.unlink(missing_ok=True)
    return result


def write_inchi_csv(frame, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, target)

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)

def read_from_sdf(path):
    res = []
    app = False
    with open(path, 'r') as f:
        for line in tqdm(f.readlines(), desc='Loading SDF structures', leave=False):
            if app:
                res.append(line.strip())
                app = False
            if line.startswith('> <SMILES>'):
                app = True

    return res

def filter(mol):
    try:
        smi = Chem.MolToSmiles(mol, isomericSmiles=False) # remove stereochemistry information
        mol = Chem.MolFromSmiles(smi)

        if "." in smi:
            return False
        
        if Descriptors.MolWt(mol) >= 1500:
            return False
        
        for atom in mol.GetAtoms():
            if atom.GetFormalCharge() != 0:
                return False
    except:
        return False
    
    return True

FILTER_ATOMS = {'C', 'N', 'S', 'O', 'F', 'Cl', 'H', 'P'}

def filter_with_atom_types(mol):
    try:
        smi = Chem.MolToSmiles(mol, isomericSmiles=False) # remove stereochemistry information
        mol = Chem.MolFromSmiles(smi)

        if "." in smi:
            return False
        
        if Descriptors.MolWt(mol) >= 1500:
            return False
        
        for atom in mol.GetAtoms():
            if atom.GetFormalCharge() != 0:
                return False
            if atom.GetSymbol() not in FILTER_ATOMS:
                return False
    except:
        return False
    
    return True

########## CANOPUS DATASET ##########

canopus_sources = [
    data_path("canopus/splits/canopus_hplus_100_0.tsv"),
    data_path("canopus/labels.tsv"),
]
canopus_cache = load_preprocess_cache("canopus", canopus_sources)
if canopus_cache is None:
    canopus_split = pd.read_csv(canopus_sources[0], sep='\t')
    canopus_labels = pd.read_csv(canopus_sources[1], sep='\t')
    canopus_labels["name"] = canopus_labels["spec"]
    canopus_labels = canopus_labels[["name", "smiles"]].reset_index(drop=True)
    canopus_labels = canopus_labels.merge(canopus_split, on="name")

    canopus_train_inchis = []
    canopus_test_inchis = []
    canopus_val_inchis = []
    for i in tqdm(range(len(canopus_labels)), desc="Converting CANOPUS SMILES to InChI", leave=False):
        mol = Chem.MolFromSmiles(canopus_labels.loc[i, "smiles"])
        smi = Chem.MolToSmiles(mol, isomericSmiles=False) # remove stereochemistry information
        mol = Chem.MolFromSmiles(smi)
        inchi = Chem.MolToInchi(mol)

        if canopus_labels.loc[i, "split"] == "train":
            if filter(mol):
                canopus_train_inchis.append(inchi)
        elif canopus_labels.loc[i, "split"] == "test":
            canopus_test_inchis.append(inchi)
        elif canopus_labels.loc[i, "split"] == "val":
            canopus_val_inchis.append(inchi)
    canopus_cache = {
        "train": canopus_train_inchis,
        "test": canopus_test_inchis,
        "val": canopus_val_inchis,
    }
    save_preprocess_cache("canopus", canopus_sources, canopus_cache)
else:
    canopus_train_inchis = canopus_cache["train"]
    canopus_test_inchis = canopus_cache["test"]
    canopus_val_inchis = canopus_cache["val"]

canopus_train_df = pd.DataFrame(set(canopus_train_inchis), columns=["inchi"])
write_inchi_csv(canopus_train_df, data_path("fp2mol/canopus/preprocessed/canopus_train.csv"))

canopus_test_df = pd.DataFrame(canopus_test_inchis, columns=["inchi"])
write_inchi_csv(canopus_test_df, data_path("fp2mol/canopus/preprocessed/canopus_test.csv"))

canopus_val_df = pd.DataFrame(canopus_val_inchis, columns=["inchi"])
write_inchi_csv(canopus_val_df, data_path("fp2mol/canopus/preprocessed/canopus_val.csv"))

excluded_inchis = set(canopus_test_inchis + canopus_val_inchis)

########## MSG DATASET ##########

msg_sources = [data_path("msg/split.tsv"), data_path("msg/labels.tsv")]
msg_cache = load_preprocess_cache("msg", msg_sources)
if msg_cache is None:
    msg_split = pd.read_csv(msg_sources[0], sep='\t')
    msg_labels = pd.read_csv(msg_sources[1], sep='\t')
    msg_labels["name"] = msg_labels["spec"]
    msg_labels = msg_labels[["name", "smiles"]].reset_index(drop=True)
    msg_labels = msg_labels.merge(msg_split, on="name")

    msg_train_inchis = []
    msg_test_inchis = []
    msg_val_inchis = []
    for i in tqdm(range(len(msg_labels)), desc="Converting MSG SMILES to InChI", leave=False):
        mol = Chem.MolFromSmiles(msg_labels.loc[i, "smiles"])
        smi = Chem.MolToSmiles(mol, isomericSmiles=False) # remove stereochemistry information
        mol = Chem.MolFromSmiles(smi)
        inchi = Chem.MolToInchi(mol)

        if msg_labels.loc[i, "split"] == "train":
            if filter(mol):
                msg_train_inchis.append(inchi)
        elif msg_labels.loc[i, "split"] == "test":
            msg_test_inchis.append(inchi)
        elif msg_labels.loc[i, "split"] == "val":
            msg_val_inchis.append(inchi)
    msg_cache = {
        "train": msg_train_inchis,
        "test": msg_test_inchis,
        "val": msg_val_inchis,
    }
    save_preprocess_cache("msg", msg_sources, msg_cache)
else:
    msg_train_inchis = msg_cache["train"]
    msg_test_inchis = msg_cache["test"]
    msg_val_inchis = msg_cache["val"]

msg_train_df = pd.DataFrame(set(msg_train_inchis), columns=["inchi"])
write_inchi_csv(msg_train_df, data_path("fp2mol/msg/preprocessed/msg_train.csv"))

msg_test_df = pd.DataFrame(msg_test_inchis, columns=["inchi"])
write_inchi_csv(msg_test_df, data_path("fp2mol/msg/preprocessed/msg_test.csv"))

msg_val_df = pd.DataFrame(msg_val_inchis, columns=["inchi"])
write_inchi_csv(msg_val_df, data_path("fp2mol/msg/preprocessed/msg_val.csv"))

excluded_inchis.update(msg_test_inchis + msg_val_inchis)

########## HMDB DATASET ##########

hmdb_sources = [data_path("fp2mol/raw/structures.sdf")]
hmdb_cache = load_preprocess_cache("hmdb", hmdb_sources)
if hmdb_cache is None:
    hmdb_smiles = load_or_cache_smiles(
        "hmdb", hmdb_sources, lambda: read_from_sdf(hmdb_sources[0])
    )
    hmdb_cache = clean_smiles_with_resume(
        "hmdb", hmdb_sources, hmdb_smiles, "Cleaning HMDB structures"
    )
hmdb_inchis = list(hmdb_cache["inchis"])

random.shuffle(hmdb_inchis)

hmdb_train_inchis = hmdb_inchis[:int(0.95 * len(hmdb_inchis))]
hmdb_val_inchis = hmdb_inchis[int(0.95 * len(hmdb_inchis)):]

hmdb_train_inchis = [inchi for inchi in hmdb_train_inchis if inchi not in excluded_inchis]

hmdb_train_df = pd.DataFrame(hmdb_train_inchis, columns=["inchi"])
write_inchi_csv(hmdb_train_df, data_path("fp2mol/hmdb/preprocessed/hmdb_train.csv"))

hmdb_val_df = pd.DataFrame(hmdb_val_inchis, columns=["inchi"])
write_inchi_csv(hmdb_val_df, data_path("fp2mol/hmdb/preprocessed/hmdb_val.csv"))

########## DSSTox DATASET ##########

dss_sources = [data_path(f"fp2mol/raw/DSSToxDump{i}.xlsx") for i in range(1, 14)]
dss_cache = load_preprocess_cache("dsstox", dss_sources)
if dss_cache is None:
    def load_dss_smiles():
        values = set()
        for source_path in tqdm(dss_sources, desc='Loading DSSTox structures', leave=False):
            df = pd.read_excel(source_path)
            values.update(df[df['SMILES'].notnull()]['SMILES'])
        return values

    dss_smiles = load_or_cache_smiles("dsstox", dss_sources, load_dss_smiles)
    dss_cache = clean_smiles_with_resume(
        "dsstox", dss_sources, dss_smiles, "Cleaning DSSTox structures"
    )
dss_inchis = list(dss_cache["inchis"])

random.shuffle(dss_inchis)

dss_train_inchis = dss_inchis[:int(0.95 * len(dss_inchis))]
dss_val_inchis = dss_inchis[int(0.95 * len(dss_inchis)):]

dss_train_inchis = [inchi for inchi in dss_train_inchis if inchi not in excluded_inchis]

dss_train_df = pd.DataFrame(dss_train_inchis, columns=["inchi"])
write_inchi_csv(dss_train_df, data_path("fp2mol/dss/preprocessed/dss_train.csv"))

dss_val_df = pd.DataFrame(dss_val_inchis, columns=["inchi"])
write_inchi_csv(dss_val_df, data_path("fp2mol/dss/preprocessed/dss_val.csv"))

########## COCONUT DATASET ##########

coconut_sources = [data_path("fp2mol/raw/coconut_csv-03-2025.csv")]
coconut_cache = load_preprocess_cache("coconut", coconut_sources)
if coconut_cache is None:
    coconut_smiles = load_or_cache_smiles(
        "coconut", coconut_sources,
        lambda: pd.read_csv(coconut_sources[0])["canonical_smiles"].tolist(),
    )
    coconut_cache = clean_smiles_with_resume(
        "coconut", coconut_sources, coconut_smiles, "Cleaning COCONUT structures"
    )

coconut_inchis = list(coconut_cache["inchis"])
random.shuffle(coconut_inchis)

coconut_train_inchis = coconut_inchis[:int(0.95 * len(coconut_inchis))]
coconut_val_inchis = coconut_inchis[int(0.95 * len(coconut_inchis)):]

coconut_train_inchis = [inchi for inchi in coconut_train_inchis if inchi not in excluded_inchis]

coconut_train_df = pd.DataFrame(coconut_train_inchis, columns=["inchi"])
write_inchi_csv(coconut_train_df, data_path("fp2mol/coconut/preprocessed/coconut_train.csv"))

coconut_val_df = pd.DataFrame(coconut_val_inchis, columns=["inchi"])
write_inchi_csv(coconut_val_df, data_path("fp2mol/coconut/preprocessed/coconut_val.csv"))


########## MOSES DATASET ##########

moses_sources = [data_path("fp2mol/raw/moses.csv")]
moses_cache = load_preprocess_cache("moses", moses_sources)
if moses_cache is None:
    moses_smiles = load_or_cache_smiles(
        "moses", moses_sources,
        lambda: pd.read_csv(moses_sources[0])["SMILES"].tolist(),
    )
    moses_cache = clean_smiles_with_resume(
        "moses", moses_sources, moses_smiles, "Cleaning MOSES structures"
    )

moses_inchis = list(moses_cache["inchis"])
random.shuffle(moses_inchis)

moses_train_inchis = moses_inchis[:int(0.95 * len(moses_inchis))]
moses_val_inchis = moses_inchis[int(0.95 * len(moses_inchis)):]

moses_train_inchis = [inchi for inchi in moses_train_inchis if inchi not in excluded_inchis]

moses_train_df = pd.DataFrame(moses_train_inchis, columns=["inchi"])
write_inchi_csv(moses_train_df, data_path("fp2mol/moses/preprocessed/moses_train.csv"))

moses_val_df = pd.DataFrame(moses_val_inchis, columns=["inchi"])
write_inchi_csv(moses_val_df, data_path("fp2mol/moses/preprocessed/moses_val.csv"))

########## COMBINED DATASET ##########

combined_inchis = hmdb_inchis + dss_inchis + coconut_inchis + moses_inchis
combined_inchis = list(set(combined_inchis))
random.shuffle(combined_inchis)

combined_train_inchis = combined_inchis[:int(0.95 * len(combined_inchis))]
combined_val_inchis = combined_inchis[int(0.95 * len(combined_inchis)):]
combined_train_inchis = [inchi for inchi in combined_train_inchis if inchi not in excluded_inchis]

combined_train_df = pd.DataFrame(combined_train_inchis, columns=["inchi"])
write_inchi_csv(combined_train_df, data_path("fp2mol/combined/preprocessed/combined_train.csv"))

combined_val_df = pd.DataFrame(combined_val_inchis, columns=["inchi"])
write_inchi_csv(combined_val_df, data_path("fp2mol/combined/preprocessed/combined_val.csv"))
