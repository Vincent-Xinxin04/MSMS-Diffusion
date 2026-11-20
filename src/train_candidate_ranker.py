"""Train a spectrum-to-molecule retrieval ranker and rerank a saved candidate pool.

Training uses only the training annotation split.  Test references are read only
after ranking, by the shared evaluator, and never enter optimization.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from torch import nn
from torch.nn import functional as F

from src.datasets.spectra_dataset import encode_formula, select_peaks


MASS_BINS = 2048
MASS_BIN_WIDTH = 0.5
FP_BITS = 2048
EMBED_DIM = 256


def _canonical_smiles(smiles: object) -> str | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True)


def _inchikey(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return ""
    return Chem.MolToInchiKey(molecule)


def _spectrum_features(record: dict, formula: str) -> np.ndarray | None:
    selected, mask, _ = select_peaks(record.get("peaks") or [], 64)
    if not mask.any():
        return None
    binned = np.zeros(MASS_BINS, dtype=np.float32)
    for mz, intensity in selected[mask]:
        index = int(float(mz) / MASS_BIN_WIDTH)
        if 0 <= index < MASS_BINS:
            binned[index] += float(intensity)
    maximum = float(binned.max())
    if maximum > 0:
        binned = np.log1p(binned / maximum * 100.0).astype(np.float32)
    try:
        formula_vector = encode_formula(formula)
    except ValueError:
        return None
    return np.concatenate((binned, formula_vector)).astype(np.float32, copy=False)


def _fingerprint(smiles: str, generator) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid canonical SMILES: {smiles}")
    bit_vector = generator.GetFingerprint(mol)
    result = np.zeros(FP_BITS, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bit_vector, result)
    return result


class RetrievalRanker(nn.Module):
    def __init__(self, spectrum_dim: int, fingerprint_dim: int = FP_BITS):
        super().__init__()
        self.spectrum_encoder = nn.Sequential(
            nn.Linear(spectrum_dim, 1024), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(1024, EMBED_DIM), nn.LayerNorm(EMBED_DIM),
        )
        self.molecule_encoder = nn.Sequential(
            nn.Linear(fingerprint_dim, 1024), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(1024, EMBED_DIM), nn.LayerNorm(EMBED_DIM),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, spectra: torch.Tensor, fingerprints: torch.Tensor) -> torch.Tensor:
        spectrum_embedding = F.normalize(self.spectrum_encoder(spectra.float()), dim=-1)
        molecule_embedding = F.normalize(self.molecule_encoder(fingerprints.float()), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return torch.einsum("bd,bnd->bn", spectrum_embedding, molecule_embedding) * scale


def _read_training(path: Path, seed: int):
    """Read spectra and collect the training-only same-formula structure bank."""
    opener = gzip.open if path.name.endswith(".gz") else open
    spectra, formulas = [], []
    smiles_by_formula: dict[str, set[str]] = defaultdict(set)
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            record = row.get("original_record") or {}
            formula = str(record.get("formula") or "")
            smiles = _canonical_smiles(record.get("smiles"))
            if not formula or smiles is None:
                continue
            try:
                encode_formula(formula)
            except ValueError:
                continue
            smiles_by_formula[formula].add(smiles)
            features = _spectrum_features(record, formula)
            if features is not None:
                spectra.append(features)
                formulas.append((formula, smiles))
    if not spectra:
        raise ValueError(f"No usable training spectra in {path}")
    rng = random.Random(seed)
    identity = {smiles: _inchikey(smiles)
                for structures in smiles_by_formula.values() for smiles in structures}
    usable = [i for i, (formula, positive) in enumerate(formulas)
              if any(identity[candidate] != identity[positive]
                     for candidate in smiles_by_formula[formula])]
    if len(usable) < 2:
        raise ValueError("Training split has too few same-formula negatives")
    return np.stack(spectra), formulas, smiles_by_formula, usable, rng


def _load_candidate_rows(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No results array in candidate file: {path}")
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[int(row["input_index"])].append(row)
    indices = sorted(grouped)
    if indices != list(range(len(indices))):
        raise ValueError("Candidate input_index values must be contiguous from zero")
    for index in indices:
        grouped[index].sort(key=lambda row: int(row["candidate_index"]))
        if [int(row["candidate_index"]) for row in grouped[index]] != list(range(len(grouped[index]))):
            raise ValueError(f"Candidate ranks are incomplete for input_index={index}")
    return payload, grouped


def _load_test_inputs(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    records = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records


def _train(args) -> tuple[RetrievalRanker, dict[str, np.ndarray], dict]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    spectra, labels, molecule_bank, usable_indices, rng = _read_training(args.train_annotations, args.seed)
    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    fingerprints = {
        smiles: _fingerprint(smiles, fingerprint_generator)
        for structures in molecule_bank.values() for smiles in structures
    }
    formula_candidates = {
        formula: np.stack([fingerprints[smiles] for smiles in sorted(structures)])
        for formula, structures in molecule_bank.items() if len(structures) > 1
    }
    model = RetrievalRanker(spectra.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    spectra_tensor = torch.from_numpy(spectra)
    model.train()
    steps = 0
    for epoch in range(args.epochs):
        rng.shuffle(usable_indices)
        total_loss = 0.0
        batches = 0
        for start in range(0, len(usable_indices), args.batch_size):
            indices = usable_indices[start:start + args.batch_size]
            batch_spectra = spectra_tensor[indices].to(device)
            candidate_sets, kept = [], []
            for batch_position, dataset_index in enumerate(indices):
                formula, positive = labels[dataset_index]
                pool = formula_candidates[formula]
                pool_smiles = sorted(molecule_bank[formula])
                positive_key = _inchikey(positive)
                negative_indices = [i for i, value in enumerate(pool_smiles)
                                    if _inchikey(value) != positive_key]
                if not negative_indices:
                    continue
                chosen = rng.choices(negative_indices, k=args.negatives)
                positive_fp = fingerprints[positive]
                candidate_sets.append(np.stack([positive_fp] + [pool[i] for i in chosen]))
                kept.append(batch_position)
            if not kept:
                continue
            candidate_tensor = torch.from_numpy(np.stack(candidate_sets)).to(device)
            logits = model(batch_spectra[kept], candidate_tensor)
            loss = F.cross_entropy(logits, torch.zeros(len(kept), dtype=torch.long, device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
            steps += 1
        print(f"epoch={epoch + 1}/{args.epochs} loss={total_loss / max(batches, 1):.5f} batches={batches}", flush=True)
    model.eval()
    stats = {
        "train_spectra": len(spectra), "usable_spectra": len(usable_indices),
        "same_formula_groups": len(formula_candidates), "unique_train_molecules": len(fingerprints),
        "epochs": args.epochs, "batch_size": args.batch_size, "negatives_per_positive": args.negatives,
        "optimizer": "AdamW", "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "seed": args.seed, "steps": steps,
        "spectrum_features": "64-peak selection; 0.5-Da log-intensity bins plus 120-d formula vector",
        "candidate_features": f"RDKit Morgan radius 2, {FP_BITS} bits",
    }
    return model, fingerprints, stats


@torch.inference_mode()
def _rerank(model, fingerprints: dict[str, np.ndarray], candidates, inputs, args):
    device = torch.device(args.device)
    fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    known = dict(fingerprints)
    for group in candidates.values():
        for row in group:
            canonical = _canonical_smiles(row.get("smiles"))
            if canonical and canonical not in known:
                known[canonical] = _fingerprint(canonical, fingerprint_generator)
    output_groups, inference_seconds, invalid = [], [], 0
    for input_index, record in enumerate(inputs):
        sample_started = time.perf_counter()
        group = candidates[input_index]
        formula = str(record.get("formula") or group[0].get("formula") or "")
        spec = _spectrum_features(record, formula)
        if spec is None:
            raise ValueError(f"Cannot encode test input {input_index}")
        rows, fps = [], []
        for row in group:
            canonical = _canonical_smiles(row.get("smiles"))
            if canonical is None:
                invalid += 1
                continue
            rows.append(row)
            fps.append(known[canonical])
        if not rows:
            output_groups.append([])
            inference_seconds.append(time.perf_counter() - sample_started)
            continue
        spectrum_tensor = torch.from_numpy(spec).to(device).unsqueeze(0)
        fp_tensor = torch.from_numpy(np.stack(fps)).to(device).unsqueeze(0)
        # Score the full candidate list in bounded chunks to cap GPU memory.
        spec_embedding = F.normalize(model.spectrum_encoder(spectrum_tensor.float()), dim=-1)
        molecule_parts = []
        for start in range(0, len(rows), args.score_batch_size):
            chunk = fp_tensor[:, start:start + args.score_batch_size].squeeze(0).float()
            molecule_parts.append(F.normalize(model.molecule_encoder(chunk), dim=-1))
        molecule_embedding = torch.cat(molecule_parts, dim=0)
        scores = (molecule_embedding @ spec_embedding[0]) * model.logit_scale.exp().clamp(max=100.0)
        order = torch.argsort(scores, descending=True).cpu().tolist()
        inference_seconds.append(time.perf_counter() - sample_started)
        output_groups.append([
            {**rows[position], "ranker_score": float(scores[position].cpu()),
             "ranker_original_candidate_index": int(rows[position].get("candidate_index", position))}
            for position in order
        ])
    return output_groups, inference_seconds, invalid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--test-inputs", type=Path, required=True)
    parser.add_argument("--test-candidates", type=Path, required=True)
    parser.add_argument("--comparison-input", type=Path, required=True,
                        help="已有统一基线评测目录中的 model_input.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ranker-checkpoint", type=Path, default=None,
                        help="从已训练权重只重算候选排序，不重新训练")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--negatives", type=int, default=32)
    parser.add_argument("--score-batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()
    for path in (args.train_annotations, args.test_inputs, args.test_candidates, args.comparison_input):
        if not path.is_file():
            parser.error(f"Missing input file: {path}")
    if args.epochs < 1 or args.batch_size < 1 or args.negatives < 1:
        parser.error("epochs, batch-size, and negatives must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload, candidate_groups = _load_candidate_rows(args.test_candidates)
    inputs = _load_test_inputs(args.test_inputs)
    comparison_rows = [json.loads(line) for line in args.comparison_input.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(inputs) != len(candidate_groups) or len(comparison_rows) != len(inputs):
        raise ValueError("Test inputs, saved candidate groups, and comparison inputs have different lengths")
    for index, (record, group, comparison) in enumerate(zip(inputs, candidate_groups.values(), comparison_rows)):
        formula = str(record.get("formula") or "")
        if not group or any(str(row.get("formula")) != formula for row in group):
            raise ValueError(f"Formula/candidate mismatch at test input {index}")
        if comparison.get("sample_id") is None:
            raise ValueError(f"Missing comparison sample_id at test input {index}")
    if args.ranker_checkpoint is None:
        model, train_fingerprints, training_stats = _train(args)
    else:
        checkpoint = torch.load(args.ranker_checkpoint, map_location="cpu", weights_only=False)
        training_stats = checkpoint["training"]
        model = RetrievalRanker(MASS_BINS + len(encode_formula("C"))).to(args.device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        train_fingerprints = {}
    reranked_groups, inference_seconds, invalid_candidates = _rerank(
        model, train_fingerprints, candidate_groups, inputs, args
    )
    checkpoint_path = args.output_dir / "ranker.pt"
    if args.ranker_checkpoint is None:
        torch.save({"state_dict": model.cpu().state_dict(), "training": training_stats,
                    "source_candidate_file": str(args.test_candidates)}, checkpoint_path)
    else:
        checkpoint_path = args.ranker_checkpoint
    prediction_path = args.output_dir / "predictions_top10.jsonl"
    full_path = args.output_dir / "reranked_candidates.json"
    with prediction_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, group in enumerate(reranked_groups):
            stream.write(json.dumps({
                "sample_id": comparison_rows[index]["sample_id"],
                "candidates": [{"smiles": row["smiles"]} for row in group[:10]],
                "inference_seconds": inference_seconds[index],
            }, ensure_ascii=False) + "\n")
    for index, group in enumerate(reranked_groups):
        for rank, row in enumerate(group):
            row["candidate_index"] = rank
            row["input_index"] = index
            row.pop("reference", None)
    output = {
        "task": "training_split_spectrum_candidate_retrieval_reranking",
        "training": training_stats,
        "test": {"spectra": len(inputs), "candidate_count": sum(map(len, reranked_groups)),
                 "invalid_candidates_skipped": invalid_candidates,
                 "candidate_pool_source": str(args.test_candidates),
                 "prediction_file": str(prediction_path),
                 "checkpoint": str(checkpoint_path)},
        "results": [row for group in reranked_groups for row in group],
        "evaluation": "run the shared baseline evaluator on predictions_top10.jsonl",
    }
    full_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"training": training_stats, "test_spectra": len(inputs),
                      "predictions": str(prediction_path), "output": str(full_path),
                      "ranker_checkpoint": str(checkpoint_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
