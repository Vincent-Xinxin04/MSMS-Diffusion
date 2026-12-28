# MIST + Neuraldecipher

Unified adapter: `src/reproduction/mist_neuraldecipher.py`.

The pipeline uses MIST's 4096-bit Morgan probabilities, a feed-forward
regressor trained to map Morgan fingerprints to 512-dimensional CDDD vectors,
and the pretrained CDDD LSTM decoder to reconstruct SMILES. The regressor uses
the Neuraldecipher log-cosh objective, Adam, learning rate `1e-4`, weight decay
`5e-4`, batch size 256, and at most 500 epochs. Validation loss selects the
checkpoint; early stopping patience is 50 epochs. CDDD is loaded from
`jax-cddd` when available, with the original `cddd` API as a fallback.

All task-specific regressor training uses molecules recovered from the NIST20
`train.json` split. `validation.json` selects the checkpoint. The SDF scan
retains only train/validation InChIKeys; test structures do not enter feature
construction, loss calculation, or checkpoint selection. MIST and the CDDD
encoder/decoder are pretrained components; their weights are not retrained here.

Run from the repository root:

```bash
python -X utf8 src/reproduction/run_reproduction.py --model "MIST+Neuraldecipher" --all --seeds 42
```

The server launcher installs the pinned `jax-cddd` inference port and caches
its pretrained weights in the `frigid` environment before starting training.
The existing NIST20 molecule-level splits are reused. SDF-matched structures,
Morgan fingerprints, and CDDD embeddings are cached under
`data/Results/NIST20_baselines/training/mist_decoder_data/`. Training saves an
atomic `last.ckpt` after every completed epoch, including optimizer,
scheduler, and RNG state; rerunning the same command resumes from that epoch.
`best.pt` remains the validation-selected inference checkpoint. Use
`--train --force-retrain` with the unified runner only when you intentionally
want to start over.

Paper: [DiffMS baseline description](https://arxiv.org/abs/2502.09571),
[Neuraldecipher](https://doi.org/10.1039/D0SC03115A),
[CDDD](https://doi.org/10.1039/C8SC04175J).
