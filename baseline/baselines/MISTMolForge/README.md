# MIST + MolForge

Unified adapter: `src/reproduction/mist_molforge.py`.

MIST's Morgan probabilities are thresholded at `0.5`; the decoder receives
the indices of active bits. MolForge is implemented as an autoregressive
Transformer encoder-decoder over bit indices and SMILES tokens. Inference uses
beam width 10, following the paper.

Decoder training uses only molecules recovered from the NIST20 `train.json`
split. The paper trained for 6 epochs at learning rate `5e-4` and batch size
128 on the approximately 2.8 million compound Combined DiffMS corpus. This
project keeps the reported learning rate and batch size but uses up to 100
epochs on the much smaller NIST20 train split, with early stopping after 10
validation epochs without improvement. `validation.json` is used only for
checkpoint selection. The SDF scan retains only train/validation InChIKeys, so
test structures do not enter features, loss, or checkpoint selection. The
reported external-corpus results therefore do not transfer directly to this
NIST20-only decoder.

The existing NIST20 molecule-level splits are reused. SDF-matched structures
and Morgan fingerprints are cached under
`data/Results/NIST20_baselines/training/mist_decoder_data/`. Training saves an
atomic `last.ckpt` after every completed epoch, including optimizer and RNG
state; rerunning the same command resumes from that epoch. `best.pt` is the
validation-selected inference checkpoint. Use `--train --force-retrain` with
the unified runner only when you intentionally want to start over.

Run from the repository root:

```bash
python -X utf8 src/reproduction/run_reproduction.py --model "MIST+MolForge" --all --seeds 42
```

Paper: [MIST + MolForge](https://arxiv.org/abs/2508.04180),
[MolForge](https://doi.org/10.1186/s13321-023-00693-0).
