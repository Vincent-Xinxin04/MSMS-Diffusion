#!/usr/bin/env python3
"""NIST20 train and inference adapter for MS2Mol (Butler et al., 2023 ChemRxiv).

Follows published paper hyperparameters: BART-base (6+6, d=768, 12h),
BPE SMILES tokenizer, 0.1 Da intensity-sorted peak + precursor tokenization,
Adam lr=5e-5, effective batch_size=512 (via grad accumulation), 20 epochs,
and beam search (num_beams=25) decoding.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
MS2MOL_DIR = ROOT / "baselines" / "MS2Mol"
sys.path.insert(0, str(MS2MOL_DIR))

from ms2mol_model import MS2MolTransformer, SimpleBPETokenizer, tokenize_spectrum_ms2mol  # type: ignore

DATA_ROOT = Path(os.environ.get("MSMS_DATA_ROOT", ROOT / "data"))
DEFAULT_SPLIT_DIR = DATA_ROOT / "Processed data" / "NIST20_third_subset" / "raw_data"
DEFAULT_INPUT = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
DEFAULT_OUTPUT = DATA_ROOT / "Results" / "NIST20_baselines" / "predictions" / "ms2mol" / "ms2mol.jsonl"
DEFAULT_RUN_DIR = DATA_ROOT / "Results" / "NIST20_baselines" / "MS2Mol"


def _load_smiles_map(split_path: Path) -> dict[str, str]:
    ref_path = split_path.parent.parent / "annotation_data" / f"{split_path.stem}_references.json.gz"
    if not ref_path.exists():
        return {}
    with gzip.open(ref_path, "rt", encoding="utf-8") as fh:
        refs = json.load(fh)
    structs = refs.get("structures", {})
    return {ik: str(info.get("smiles", "")) for ik, info in structs.items() if isinstance(info, dict) and info.get("smiles")}


def _read_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    smiles_map = _load_smiles_map(path)
    records: list[dict] = []
    for mol_key, mol in data.items():
        if not isinstance(mol, dict):
            continue
        ik = str(mol.get("inchikey") or mol_key)
        mol_smi = mol.get("smiles") or smiles_map.get(ik) or ""
        spectra = mol.get("spectra")
        if isinstance(spectra, list):
            for sp in spectra:
                if not isinstance(sp, dict):
                    continue
                records.append({
                    "sample_id": str(sp.get("id") or sp.get("nistno") or mol_key),
                    "inchikey": ik,
                    "smiles": sp.get("smiles") or mol_smi,
                    "formula": mol.get("formula"),
                    "precursor_mz": sp.get("precursor_mz"),
                    "precursor_type": sp.get("precursor_type"),
                    "collision_energy": sp.get("collision_energy"),
                    "ion_mode": sp.get("ion_mode"),
                    "peaks": sp.get("peaks") or [],
                })
        else:
            rec = dict(mol)
            rec.setdefault("sample_id", str(mol_key))
            rec.setdefault("inchikey", ik)
            if not rec.get("smiles") and mol_smi:
                rec["smiles"] = mol_smi
            records.append(rec)
    return records


def _canonical_smiles(smi: str | None) -> str | None:
    if not isinstance(smi, str) or not smi.strip():
        return None
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m, canonical=True) if m is not None else None


class NIST20MS2MolDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer: SimpleBPETokenizer, max_peaks: int = 128, max_len: int = 128):
        self.samples = []
        for r in records:
            can = _canonical_smiles(r.get("smiles"))
            if not can:
                continue
            prec = float(r.get("precursor_mz") or r.get("precursor_mass") or 0.0)
            peaks = r.get("peaks") or r.get("spectrum") or []
            src = tokenize_spectrum_ms2mol(prec, peaks, max_peaks=max_peaks)
            tgt = tokenizer.encode(can, max_len=max_len)
            self.samples.append((src, tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def _collate(batch):
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    src = torch.zeros((len(batch), max_s), dtype=torch.long)
    tgt = torch.zeros((len(batch), max_t), dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return src, tgt


def train_ms2mol(args) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_records = _read_records(args.split_dir / "train.json")
    val_records = _read_records(args.split_dir / "validation.json")

    train_smiles = [_canonical_smiles(r.get("smiles")) for r in train_records]
    train_smiles = [s for s in train_smiles if s]
    tokenizer = SimpleBPETokenizer().fit(train_smiles, vocab_size=args.vocab_size)

    train_ds = NIST20MS2MolDataset(train_records, tokenizer, max_peaks=args.max_peaks, max_len=args.max_len)
    val_ds = NIST20MS2MolDataset(val_records, tokenizer, max_peaks=args.max_peaks, max_len=args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=_collate, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=_collate, pin_memory=True)

    model = MS2MolTransformer(
        tgt_vocab_size=len(tokenizer.vocab),
        max_src_len=args.max_peaks + 8,
        max_tgt_len=args.max_len + 4,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    grad_accum = max(1, args.effective_batch_size // max(args.batch_size, 1))

    run_dir = Path(args.run_dir) / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "ms2mol_best.pt"
    best_val = float("inf")

    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        tr_loss = 0.0
        for step, (src, tgt) in enumerate(train_loader, 1):
            src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(src, tgt[:, :-1])
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)) / grad_accum
            loss.backward()
            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            tr_loss += loss.item() * grad_accum * src.size(0)
        tr_loss /= max(len(train_ds), 1)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(src, tgt[:, :-1])
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
                va_loss += loss.item() * src.size(0)
        va_loss /= max(len(val_ds), 1)
        print(f"[MS2Mol ep {ep}/{args.epochs}] train_ce={tr_loss:.4f} val_ce={va_loss:.4f}", flush=True)
        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                "model": model.state_dict(),
                "tokenizer": tokenizer.state_dict(),
                "max_peaks": args.max_peaks,
                "max_len": args.max_len,
                "epoch": ep,
                "val_ce": va_loss,
            }, best_ckpt)

    return best_ckpt


@torch.no_grad()
def infer_ms2mol(args, ckpt_path: Path) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tokenizer = SimpleBPETokenizer.from_state_dict(payload["tokenizer"])
    model = MS2MolTransformer(
        tgt_vocab_size=len(tokenizer.vocab),
        max_src_len=int(payload.get("max_peaks", 128)) + 8,
        max_tgt_len=int(payload.get("max_len", 128)) + 4,
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    records = _read_records(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_beams = max(args.num_beams, args.top_k)

    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(records):
            t0 = time.perf_counter()
            prec = float(row.get("precursor_mz") or row.get("precursor_mass") or 0.0)
            peaks = row.get("peaks") or row.get("spectrum") or []
            src_ids = tokenize_spectrum_ms2mol(prec, peaks, max_peaks=int(payload.get("max_peaks", 128)))
            src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
            beam_seqs = model.beam_search(
                src_tensor,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
                num_beams=num_beams,
                max_len=int(payload.get("max_len", 128)),
            )
            seen = set()
            cands = []
            for seq in beam_seqs:
                can = _canonical_smiles(tokenizer.decode(seq))
                if can and can not in seen:
                    seen.add(can)
                    cands.append(can)
                    if len(cands) >= args.top_k:
                        break
            rec = {
                "sample_id": row.get("sample_id", idx),
                "target_inchikey": row.get("inchikey", ""),
                "predictions": cands[: args.top_k],
                "inference_seconds": time.perf_counter() - t0,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
                print(f"[MS2Mol infer] {idx + 1}/{len(records)} done", flush=True)


def main():
    parser = argparse.ArgumentParser(description="MS2Mol (2023 ChemRxiv) NIST20 train/infer adapter")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--effective-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--max-peaks", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=25)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt = args.checkpoint
    if args.train:
        ckpt = train_ms2mol(args)
    if args.infer:
        if ckpt is None:
            ckpt = Path(args.run_dir) / f"seed_{args.seed}" / "ms2mol_best.pt"
        infer_ms2mol(args, ckpt)


if __name__ == "__main__":
    main()
