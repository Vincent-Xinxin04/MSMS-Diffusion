# MIST + MSNovelist

Unified adapter: `src/reproduction/mist_msnovelist.py`.

This adaptation replaces CSI:FingerID with MIST's 4096-bit Morgan fingerprint
probabilities and retains a formula-guided LSTM fingerprint-to-SMILES decoder.
The LSTM is trained with teacher-forced token cross-entropy. At inference,
formula features condition the decoder; beam width 100 generates candidates,
which are canonicalized, filtered to the supplied molecular formula, and
ranked by cumulative log likelihood.

Inference decodes up to 128 spectra together on the selected GPU and appends
each completed batch to a resumable partial JSONL file. Restarting after an
interruption validates and reuses that prefix before continuing. A per-output
process lock prevents duplicate runs from decoding into the same prediction.
Set `MIST_INFERENCE_BATCH_SIZE` to adjust the batch size; the saved prefix can
be resumed with a different batch size.

Training runs for up to 300 epochs and stops after 20 validation epochs without
improvement; the best validation checkpoint is used for inference.

Training uses only structures recovered from the NIST20 `train.json` split.
`validation.json` selects the checkpoint. The SDF scan retains only
train/validation InChIKeys, so test structures do not enter training features,
loss, or checkpoint selection. This avoids using the original CSI:FingerID
checkpoint, which expects a different fingerprint vocabulary.

The existing NIST20 molecule-level splits are reused. SDF-matched structures
and Morgan fingerprints are cached under
`data/Results/NIST20_baselines/training/mist_decoder_data/`. Training saves an
atomic `last.ckpt` after every completed epoch, including optimizer and RNG
state; rerunning the same command resumes from that epoch. `best.pt` is the
validation-selected inference checkpoint. Use `--train --force-retrain` with
the unified runner only when you intentionally want to start over.

Run from the repository root:

```bash
python -X utf8 src/reproduction/run_reproduction.py --model "MIST+MSNovelist" --all --seeds 42
```

Paper: [DiffMS baseline description](https://arxiv.org/abs/2502.09571),
[MSNovelist](https://doi.org/10.1038/s41592-022-01486-3),
[MIST](https://doi.org/10.1038/s42256-023-00708-3).
