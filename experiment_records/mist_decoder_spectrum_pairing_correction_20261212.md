# MIST decoder spectrum/target pairing correction (2026-12-12)

## Status

The corrected pipeline has not completed model training, MIST feature export, prediction, or test evaluation. An initial isolated pilot launch exited during preflight before feature export or GPU use because its default third-subset path incorrectly pointed under `baseline/data/`; the path was corrected to the project-level `data/` directory. The initial attempt and its output remain preserved under `checkpoints/baselines/MIST-MolForge/NIST20-third/paired-spectrum-pilot-20261212/`. The historical MIST scores remain historical snapshots and are not results from the corrected pipeline.

## Dataflow audit

The previous `mist_decoder_adapter.py` training path selected InChIKeys from an SDF, computed Morgan fingerprints from the target structures, and trained the decoder on those structure fingerprints. At inference, however, its input was the official MIST encoder's fingerprint probabilities generated from spectra. Thus the decoder's training input distribution did not match inference, and the path did not train the spectrum-to-structure mapping it claimed to reproduce.

Read-only audit of the existing third-subset files on the server found:

- Train: 28,842 spectra, 28,842 unique spectrum IDs, and 7,265 distinct reference InChIKeys.
- Validation: 876 spectra, 876 unique spectrum IDs, and 876 distinct reference InChIKeys.
- Every spectrum InChIKey matched a structure in that split's reference file; train/validation structure intersection was zero; spectrum IDs did not overlap.
- The train inputs contained 218 formula strings and validation contained 7 whose only difference from the reference formula was a terminal charge symbol. The correction normalizes terminal charge notation for this pairing check while retaining the spectrum formula for formula conditioning.
- Multiple train spectra for one InChIKey are retained as separate paired examples. Test inputs/references are not read during training or checkpoint selection.

## Local implementation prepared

- Pair each train/validation spectrum row with its split reference SMILES through InChIKey.
- Export the frozen official MIST encoder's 4096-dimensional spectrum fingerprint probabilities separately for the two splits; verify sample IDs and row order before decoder training.
- Train MolForge/MSNovelist on spectrum-side MIST features and paired target SMILES. MolForge applies the same `>=0.5` probability threshold in training and inference. Train Neuraldecipher on MIST features and paired target CDDD embeddings.
- Use only train pairs for vocabulary/model fitting; use validation pairs for loss-based checkpoint selection.
- Write the pairing manifest and derived-cache SHA256 values under the experiment cache, record source hashes and official MIST checkpoint SHA256 in the checkpoint configuration, and report MIST unsupported/failed spectra instead of silently dropping them.
- Increment the adapter version so an incompatible structure-only checkpoint cannot be resumed as a paired-spectrum run.

## Next gate

After the path correction is pushed and pulled, recheck that all four configured third-subset files resolve under the project-level `data/` directory. If so, run a 3-epoch MolForge pipeline pilot using the first 1,024 train spectra and first 128 validation spectra, batch size 64, seed 42, and patience 3. It uses the existing `frigid` environment with `PYTHONNOUSERSITE=1` and both available GPUs. Stop before training if the runtime probe attempts environment creation, if spectrum/label/MIST feature IDs disagree, or if loss is non-finite. Use a fresh output directory so the failed attempt remains untouched; do not touch the 885-spectrum test set. Proceed to the full third-subset train and validation-selected checkpoint only if the paired pipeline is verified and validation loss improves over initialization without divergence. No MCES is run.

## Reproduction and recovery

The failed preflight PID is terminal; no resume is needed for it. Its recorded command is retained with the failed output. Before another launch, record the corrected commit, output/cache directories, GPU IDs, and a detached `nohup` command without creating a `logs/` directory. `last.ckpt` is the epoch-boundary resume point; re-run the identical command to continue. A fresh experiment directory must be used for the corrected dataflow.
