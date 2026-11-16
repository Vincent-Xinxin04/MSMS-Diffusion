"""MolForge-style set-to-SMILES Transformer for active Morgan fingerprint bits."""

from __future__ import annotations


def build_model(torch, *, vocab_size: int, fingerprint_bits: int = 4096):
    from torch import nn

    width = 256
    padding_bit = fingerprint_bits
    empty_bit = fingerprint_bits + 1

    class MolForgeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.padding_bit = padding_bit
            self.empty_bit = empty_bit
            self.bit_embedding = nn.Embedding(fingerprint_bits + 2, width, padding_idx=padding_bit)
            self.source_positions = nn.Embedding(fingerprint_bits + 1, width)
            self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=0)
            self.target_positions = nn.Embedding(512, width)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=width, nhead=8, dim_feedforward=1024,
                dropout=0.1, batch_first=True, norm_first=True,
            )
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=width, nhead=8, dim_feedforward=1024,
                dropout=0.1, batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
            self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=4)
            self.output = nn.Linear(width, vocab_size)

        def encode_bits(self, bit_ids):
            positions = torch.arange(bit_ids.shape[1], device=bit_ids.device).unsqueeze(0)
            padding_mask = bit_ids.eq(self.padding_bit)
            source = self.bit_embedding(bit_ids) + self.source_positions(positions)
            memory = self.encoder(source, src_key_padding_mask=padding_mask)
            return memory, padding_mask

        def decode(self, memory, source_padding_mask, tokens):
            positions = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
            target = self.token_embedding(tokens) + self.target_positions(positions)
            length = tokens.shape[1]
            causal = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1
            )
            decoded = self.decoder(
                target, memory, tgt_mask=causal,
                memory_key_padding_mask=source_padding_mask,
            )
            return self.output(decoded)

        def forward(self, bit_ids, tokens):
            memory, source_padding_mask = self.encode_bits(bit_ids)
            return self.decode(memory, source_padding_mask, tokens[:, :-1])

        def decode_step(self, memory, source_padding_mask, prefix):
            logits = self.decode(memory, source_padding_mask, prefix)
            return logits[:, -1]

    return MolForgeModel()
