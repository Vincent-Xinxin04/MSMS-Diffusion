"""Paper-faithful PyTorch implementation of MS2Mol (Butler et al., 2023 ChemRxiv).

Architecture follows the published MS2Mol specification:
- Encoder-Decoder Transformer matching `facebook/bart-base` (6 encoder layers,
  6 decoder layers, d_model=768, 12 heads, ffn_dim=3072, GELU, dropout=0.1).
- Input representation: high-resolution precursor m/z + top-K fragment m/z peaks
  sorted by descending intensity, quantized at 0.1 Da resolution into discrete
  tokens with explicit <PRECURSOR> and intensity-rank positional embeddings.
- Output representation: Byte-Pair Encoding (BPE) subword vocabulary over
  canonical SMILES trained strictly on the training split.
- Decoding: Beam search (default num_beams=25) returning top-K valid canonical
  SMILES.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


SPECIAL_TOKENS = ("<PAD>", "<BOS>", "<EOS>", "<UNK>", "<PREC>")


class SimpleBPETokenizer:
    """Lightweight self-contained BPE tokenizer for canonical SMILES."""

    def __init__(self, vocab: list[str] | None = None, merges: list[tuple[str, str]] | None = None):
        self.vocab: list[str] = list(vocab) if vocab else list(SPECIAL_TOKENS)
        self.merges: list[tuple[str, str]] = list(merges) if merges else []
        self.token_to_id: dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token: dict[int, str] = {i: t for i, t in enumerate(self.vocab)}

    @property
    def pad_id(self) -> int: return 0
    @property
    def bos_id(self) -> int: return 1
    @property
    def eos_id(self) -> int: return 2
    @property
    def unk_id(self) -> int: return 3

    def fit(self, smiles_list: list[str], vocab_size: int = 1024) -> "SimpleBPETokenizer":
        words: Counter[tuple[str, ...]] = Counter()
        chars: set[str] = set()
        for smi in smiles_list:
            if not smi:
                continue
            chars.update(smi)
            words[tuple(smi)] += 1

        self.vocab = list(SPECIAL_TOKENS) + sorted(chars)
        self.merges = []

        while len(self.vocab) < vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for w, freq in words.items():
                for a, b in zip(w, w[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            merged = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            if merged not in self.vocab:
                self.vocab.append(merged)
            new_words: Counter[tuple[str, ...]] = Counter()
            for w, freq in words.items():
                out = []
                i = 0
                while i < len(w):
                    if i + 1 < len(w) and w[i] == best_pair[0] and w[i + 1] == best_pair[1]:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                new_words[tuple(out)] += freq
            words = new_words

        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = {i: t for i, t in enumerate(self.vocab)}
        return self

    def encode(self, smiles: str, max_len: int = 128) -> list[int]:
        tokens = list(smiles)
        for a, b in self.merges:
            merged = a + b
            i = 0
            new_tokens = []
            while i < len(tokens):
                if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        ids = [self.bos_id] + [self.token_to_id.get(t, self.unk_id) for t in tokens[: max_len - 2]] + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        pieces = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            pieces.append(self.id_to_token.get(int(idx), ""))
        return "".join(pieces)

    def state_dict(self) -> dict:
        return {"vocab": self.vocab, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_state_dict(cls, d: dict) -> "SimpleBPETokenizer":
        return cls(vocab=d["vocab"], merges=[tuple(m) for m in d["merges"]])


def tokenize_spectrum_ms2mol(
    precursor_mz: float,
    peaks: list,
    *,
    max_peaks: int = 128,
    max_mz: float = 1000.0,
    bin_width: float = 0.1,
) -> list[int]:
    """Quantize precursor + intensity-sorted fragment peaks at 0.1 Da resolution.

    Token IDs: 0=PAD, 1=BOS, 2=EOS, 3=UNK, 4=PREC, 5..N = m/z bins [0, max_mz].
    """
    max_bin = int(round(max_mz / bin_width))
    def _mz_to_id(mz: float) -> int:
        b = int(round(max(0.0, min(float(mz), max_mz)) / bin_width))
        return 5 + min(b, max_bin)

    parsed = []
    for p in peaks or []:
        if isinstance(p, dict):
            mz, inten = float(p.get("mz", 0.0)), float(p.get("intensity", 0.0))
        else:
            mz, inten = float(p[0]), float(p[1])
        if 0.0 < mz <= max_mz and inten > 0.0:
            parsed.append((mz, inten))
    parsed.sort(key=lambda x: x[1], reverse=True)
    parsed = parsed[:max_peaks]

    tokens = [4, _mz_to_id(precursor_mz)]  # <PREC>, precursor_mz_bin
    for mz, _ in parsed:
        tokens.append(_mz_to_id(mz))
    return tokens


class MS2MolTransformer(nn.Module):
    """BART-base style Encoder-Decoder Transformer for MS2Mol (Butler et al., 2023)."""

    def __init__(
        self,
        src_vocab_size: int = 10010,
        tgt_vocab_size: int = 1024,
        d_model: int = 768,
        nhead: int = 12,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 3072,
        dropout: float = 0.1,
        max_src_len: int = 160,
        max_tgt_len: int = 160,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.src_pos = nn.Embedding(max_src_len, d_model)
        self.tgt_pos = nn.Embedding(max_tgt_len, d_model)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.lm_head = nn.Linear(d_model, tgt_vocab_size)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S = src_ids.shape
        pos = torch.arange(S, device=src_ids.device).unsqueeze(0).expand(B, S)
        src_pad = src_ids == 0
        x = self.src_embed(src_ids) * math.sqrt(self.d_model) + self.src_pos(pos)
        memory = self.transformer.encoder(x, src_key_padding_mask=src_pad)
        return memory, src_pad

    def decode_step(
        self, tgt_ids: torch.Tensor, memory: torch.Tensor, src_pad: torch.Tensor
    ) -> torch.Tensor:
        B, T = tgt_ids.shape
        pos = torch.arange(T, device=tgt_ids.device).unsqueeze(0).expand(B, T)
        tgt_pad = tgt_ids == 0
        causal = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_ids.device).bool()
        y = self.tgt_embed(tgt_ids) * math.sqrt(self.d_model) + self.tgt_pos(pos)
        out = self.transformer.decoder(
            y, memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.lm_head(out)

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        memory, src_pad = self.encode(src_ids)
        return self.decode_step(tgt_in_ids, memory, src_pad)

    @torch.no_grad()
    def beam_search(
        self,
        src_ids: torch.Tensor,
        bos_id: int = 1,
        eos_id: int = 2,
        num_beams: int = 25,
        max_len: int = 128,
    ) -> list[list[int]]:
        """Standard length-normalized beam search for a single spectrum (batch=1)."""
        device = src_ids.device
        memory, src_pad = self.encode(src_ids)
        memory = memory.expand(num_beams, -1, -1)
        src_pad = src_pad.expand(num_beams, -1)

        seqs = torch.full((num_beams, 1), bos_id, dtype=torch.long, device=device)
        scores = torch.full((num_beams,), -1e9, device=device)
        scores[0] = 0.0
        finished: list[tuple[float, list[int]]] = []

        for step in range(1, max_len):
            logits = self.decode_step(seqs, memory, src_pad)[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            vocab_size = log_probs.size(-1)
            cand_scores = scores.unsqueeze(-1) + log_probs  # (B, V)
            flat_scores, flat_idx = cand_scores.view(-1).topk(num_beams * 2)
            beam_idx = flat_idx // vocab_size
            tok_idx = flat_idx % vocab_size

            next_seqs = []
            next_scores = []
            for sc, bi, ti in zip(flat_scores.tolist(), beam_idx.tolist(), tok_idx.tolist()):
                seq = seqs[bi].tolist() + [ti]
                if ti == eos_id:
                    finished.append((sc / max(len(seq), 1), seq))
                else:
                    next_seqs.append(seq)
                    next_scores.append(sc)
                if len(next_seqs) == num_beams:
                    break
            if not next_seqs:
                break
            seqs = torch.tensor(next_seqs, dtype=torch.long, device=device)
            scores = torch.tensor(next_scores, dtype=torch.float32, device=device)

        for sc, seq in zip(scores.tolist(), seqs.tolist()):
            finished.append((sc / max(len(seq), 1), seq))
        finished.sort(key=lambda x: x[0], reverse=True)
        return [seq for _, seq in finished]
