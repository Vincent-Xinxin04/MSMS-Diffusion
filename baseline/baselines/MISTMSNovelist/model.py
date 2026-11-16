"""Formula-guided 4096-bit fingerprint-to-SMILES LSTM (MSNovelist variant)."""

from __future__ import annotations


def build_model(torch, *, vocab_size: int, fingerprint_bits: int = 4096, formula_size: int = 16):
    from torch import nn

    class MSNovelistModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fingerprint_encoder = nn.Sequential(
                nn.Linear(fingerprint_bits, 1024), nn.ReLU(), nn.Dropout(0.15),
                nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 256), nn.Tanh(),
            )
            self.formula_encoder = nn.Sequential(
                nn.Linear(formula_size, 128), nn.ReLU(), nn.Linear(128, 128), nn.Tanh(),
            )
            self.condition = nn.Sequential(nn.Linear(384, 256), nn.Tanh())
            self.token_embedding = nn.Embedding(vocab_size, 256, padding_idx=0)
            self.decoder = nn.LSTM(256, 512, num_layers=2, batch_first=True, dropout=0.1)
            self.initial_hidden = nn.Linear(256, 1024)
            self.initial_cell = nn.Linear(256, 1024)
            self.output = nn.Linear(512, vocab_size)

        def encode(self, fingerprint, formula):
            fp = self.fingerprint_encoder(fingerprint.float())
            form = self.formula_encoder(formula.float())
            return self.condition(torch.cat((fp, form), dim=-1))

        def initial_state(self, context):
            hidden = self.initial_hidden(context).view(-1, 2, 512).transpose(0, 1).contiguous()
            cell = self.initial_cell(context).view(-1, 2, 512).transpose(0, 1).contiguous()
            return hidden, cell

        def forward(self, fingerprint, formula, tokens):
            context = self.encode(fingerprint, formula)
            embedded = self.token_embedding(tokens[:, :-1])
            decoded, _ = self.decoder(embedded, self.initial_state(context))
            return self.output(decoded)

        def decode_step(self, token, state):
            decoded, next_state = self.decoder(self.token_embedding(token), state)
            return self.output(decoded[:, -1]), next_state

    return MSNovelistModel()
