#!/usr/bin/env python3
"""NIST20 train and inference adapter for official KavrakiLab/Spec2Mol (2023 Comm Chem).

Wraps the official 4-channel 1D-CNN spectra encoder (`spectra_encoder_model.py`)
and official pre-trained MOSES SMILES decoder (`decoder/models/model.pt`).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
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
SPEC2MOL_DIR = ROOT / "baselines" / "Spec2Mol"
DECODER_DIR = SPEC2MOL_DIR / "decoder"
DATA_ROOT = Path(os.environ.get("MSMS_DATA_ROOT", ROOT / "data"))
DEFAULT_SPLIT_DIR = DATA_ROOT / "Processed data" / "NIST20_third_subset" / "raw_data"
DEFAULT_INPUT = DATA_ROOT / "Processed data" / "NIST20_reproduction" / "model_input.jsonl"
DEFAULT_OUTPUT = DATA_ROOT / "Results" / "NIST20_baselines" / "predictions" / "spec2mol" / "spec2mol.jsonl"
DEFAULT_RUN_DIR = DATA_ROOT / "Results" / "NIST20_baselines" / "Spec2Mol"

MIN_MASS = 50.0
MAX_MASS = 499.97
RESOLUTION = 2  # 0.01 Da bins -> 44,998 bins per channel (official Spec2Mol paper setting)


def _load_official_modules():
    for p in (str(SPEC2MOL_DIR), str(DECODER_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from spectra_encoder_model import Net1D  # type: ignore
    from moses.models_storage import ModelsStorage  # type: ignore
    return Net1D, ModelsStorage


def _load_official_decoder(device: torch.device):
    _, ModelsStorage = _load_official_modules()
    models_dir = DECODER_DIR / "models"
    config = torch.load(models_dir / "config.nb", map_location="cpu", weights_only=False)
    vocab = torch.load(models_dir / "vocab.nb", map_location="cpu", weights_only=False)
    state = torch.load(models_dir / "model.pt", map_location="cpu", weights_only=False)
    model_name = getattr(config, "model", "translation")
    if model_name == "trans":
        model_name = "translation"
    model_cls = ModelsStorage().get_model_class(model_name)
    decoder = model_cls(vocab, config)
    decoder.load_state_dict(state)
    decoder = decoder.to(device).eval()
    return decoder, vocab


def _parse_collision_energy(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return None
    m_ev = re.search(r"(\d+(?:\.\d+)?)\s*ev", s, flags=re.IGNORECASE)
    if m_ev:
        return float(m_ev.group(1))
    m_num = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m_num.group(1)) if m_num else None


def spectrum_to_4ch_vector(
    peaks: list,
    ion_mode: str = "positive",
    collision_energy=None,
) -> np.ndarray:
    """Encode a single MS/MS spectrum into Spec2Mol's 4-channel binned tensor.

    Channels: [0]=[M+H]+ low, [1]=[M+H]+ high, [2]=[M-H]- low, [3]=[M-H]- high.
    """
    scale = 10 ** RESOLUTION
    n_bins = int(round((MAX_MASS - MIN_MASS) * scale)) + 1
    arr = np.zeros((4, n_bins), dtype=np.float32)

    mode_str = str(ion_mode or "").strip().lower()
    is_neg = mode_str in ("n", "neg", "negative", "-") or mode_str.startswith(("neg", "-")) or mode_str.endswith("]-")
    ce_val = _parse_collision_energy(collision_energy)
    is_high = ce_val is not None and ce_val > 60.0
    ch = (2 if is_neg else 0) + (1 if is_high else 0)

    max_int = 0.0
    parsed = []
    for p in peaks or []:
        if isinstance(p, dict):
            mz = float(p.get("mz", 0.0))
            inten = float(p.get("intensity", 0.0))
        else:
            mz, inten = float(p[0]), float(p[1])
        if MIN_MASS <= mz <= MAX_MASS and inten > 0:
            parsed.append((mz, inten))
            if inten > max_int:
                max_int = inten
    if max_int > 0:
        for mz, inten in parsed:
            idx = int(round((mz - MIN_MASS) * scale))
            if 0 <= idx < n_bins:
                arr[ch, idx] = max(arr[ch, idx], inten / max_int)
    return arr


def _load_smiles_map(split_path: Path) -> dict[str, str]:
    ref_path = split_path.parent.parent / "annotation_data" / f"{split_path.stem}_references.json.gz"
    if not ref_path.exists():
        return {}
    with gzip.open(ref_path, "rt", encoding="utf-8") as fh:
        refs = json.load(fh)
    structs = refs.get("structures", {})
    return {ik: str(info.get("smiles", "")) for ik, info in structs.items() if isinstance(info, dict) and info.get("smiles")}


def _read_split_records(path: Path) -> list[dict]:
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


class NIST20Spec2MolDataset(Dataset):
    def __init__(self, records: list[dict], embeddings: dict[str, np.ndarray]):
        self.items = [r for r in records if r.get("smiles") in embeddings]
        self.embeddings = embeddings

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rec = self.items[idx]
        peaks = rec.get("peaks") or rec.get("spectrum") or []
        ion_mode = rec.get("ion_mode") or rec.get("precursor_type") or "positive"
        ce = rec.get("collision_energy")
        vec = spectrum_to_4ch_vector(peaks, ion_mode=str(ion_mode), collision_energy=ce)
        emb = self.embeddings[rec["smiles"]]
        return torch.from_numpy(vec), torch.from_numpy(emb)


@torch.no_grad()
def _encode_smiles_with_official_decoder(
    decoder, smiles_list: list[str], device: torch.device, batch_size: int = 128
) -> dict[str, np.ndarray]:
    unique_smiles = sorted(set(s for s in smiles_list if isinstance(s, str) and s.strip()))
    out: dict[str, np.ndarray] = {}
    use_tanh = bool(getattr(decoder, "use_tanh", False))
    for start in range(0, len(unique_smiles), batch_size):
        batch = unique_smiles[start : start + batch_size]
        valid_pairs = []
        for s in batch:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            try:
                t = decoder.string2tensor(s, device=device)
                if t.numel() >= 2:
                    valid_pairs.append((s, t))
            except Exception:
                continue
        if not valid_pairs:
            continue
        # pack_sequence in official TranslationModel requires descending length order
        valid_pairs.sort(key=lambda pair: pair[1].numel(), reverse=True)
        tensors = [pair[1] for pair in valid_pairs]
        enc_out = decoder.forward_encoder(tensors)
        mu = enc_out[0] if isinstance(enc_out, tuple) else enc_out
        if not use_tanh:
            mu = torch.tanh(mu)
        mu_np = mu.detach().cpu().numpy().astype(np.float32)
        for (s, _), vec in zip(valid_pairs, mu_np):
            out[s] = vec
    print(f"[Spec2Mol] Encoded {len(out)}/{len(unique_smiles)} unique SMILES via official decoder", flush=True)
    return out


@torch.no_grad()
def _sample_decoder_compat(decoder, z: torch.Tensor, max_len: int = 100, temp: float = 2.0) -> list[str]:
    """PyTorch 2.x-safe batched sampling from official TranslationModel."""
    z = z.to(decoder.device)
    n_batch = z.size(0)
    z_0 = z.unsqueeze(1)
    h = decoder.decoder_lat(z)
    h = h.unsqueeze(0).repeat(decoder.decoder_rnn.num_layers, 1, 1)
    w = torch.full((n_batch,), decoder.bos, dtype=torch.long, device=decoder.device)
    x = torch.full((n_batch, max_len), decoder.pad, dtype=torch.long, device=decoder.device)
    x[:, 0] = decoder.bos
    end_pads = torch.full((n_batch,), max_len, dtype=torch.long, device=decoder.device)
    eos_mask = torch.zeros(n_batch, dtype=torch.bool, device=decoder.device)

    for i in range(1, max_len):
        x_emb = decoder.x_emb(w).unsqueeze(1)
        x_input = torch.cat([x_emb, z_0], dim=-1)
        o, h = decoder.decoder_rnn(x_input, h)
        y = decoder.decoder_fc(o.squeeze(1))
        probs = torch.softmax(y / max(temp, 1e-5), dim=-1)
        w = torch.multinomial(probs, 1)[:, 0]
        active = ~eos_mask
        x[active, i] = w[active]
        newly_eos = active & (w == decoder.eos)
        end_pads[newly_eos] = i + 1
        eos_mask = eos_mask | newly_eos
        if bool(eos_mask.all()):
            break

    return [decoder.tensor2string(x[i, : end_pads[i]]) for i in range(n_batch)]


def train_spec2mol(args) -> Path:
    Net1D, _ = _load_official_modules()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    decoder, _ = _load_official_decoder(device)
    train_records = _read_split_records(args.split_dir / "train.json")
    val_records = _read_split_records(args.split_dir / "validation.json")
    all_smiles = [r.get("smiles", "") for r in train_records + val_records]
    embeddings = _encode_smiles_with_official_decoder(decoder, all_smiles, device)

    train_ds = NIST20Spec2MolDataset(train_records, embeddings)
    val_ds = NIST20Spec2MolDataset(val_records, embeddings)
    print(f"[Spec2Mol] train_ds={len(train_ds)} val_ds={len(val_ds)}", flush=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    n_bins = int(round((MAX_MASS - MIN_MASS) * (10 ** RESOLUTION))) + 1
    model = Net1D(n_bins).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
    criterion = nn.MSELoss()

    run_dir = Path(args.run_dir) / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "spectra_encoder_best.pt"
    best_val = float("inf")

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
        scheduler.step()
        tr_loss /= max(len(train_ds), 1)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                va_loss += criterion(model(x), y).item() * x.size(0)
        va_loss /= max(len(val_ds), 1)
        print(f"[Spec2Mol ep {ep}/{args.epochs}] train_mse={tr_loss:.6f} val_mse={va_loss:.6f}", flush=True)
        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), best_ckpt)

    return best_ckpt


@torch.no_grad()
def infer_spec2mol(args, ckpt_path: Path) -> None:
    Net1D, _ = _load_official_modules()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_bins = int(round((MAX_MASS - MIN_MASS) * (10 ** RESOLUTION))) + 1
    encoder = Net1D(n_bins).to(device)
    encoder.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    encoder.eval()
    decoder, _ = _load_official_decoder(device)

    records = _read_split_records(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_draws = max(args.top_k * 5, 50)

    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(records):
            t0 = time.perf_counter()
            peaks = row.get("peaks") or row.get("spectrum") or []
            vec = spectrum_to_4ch_vector(
                peaks,
                ion_mode=str(row.get("ion_mode") or row.get("precursor_type") or "positive"),
                collision_energy=row.get("collision_energy"),
            )
            z = encoder(torch.from_numpy(vec).unsqueeze(0).to(device))
            z_rep = z.repeat(n_draws, 1)
            raw_smiles = _sample_decoder_compat(decoder, z_rep, max_len=100, temp=args.decode_temp)
            seen = set()
            cands = []
            for smi in raw_smiles:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    can = Chem.MolToSmiles(m, canonical=True)
                    if can not in seen:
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
                print(f"[Spec2Mol infer] {idx + 1}/{len(records)} done", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Official KavrakiLab/Spec2Mol NIST20 adapter")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--decode-temp", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt = args.checkpoint
    if args.train:
        ckpt = train_spec2mol(args)
    if args.infer:
        if ckpt is None:
            ckpt = Path(args.run_dir) / f"seed_{args.seed}" / "spectra_encoder_best.pt"
        infer_spec2mol(args, ckpt)


if __name__ == "__main__":
    main()
