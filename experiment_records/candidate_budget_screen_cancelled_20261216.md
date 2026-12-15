# Candidate-budget screen cancelled (2026-12-16)

The proposed 200-candidate validation screen was stopped at the user's direction to keep the budget fixed at 100 candidates per spectrum. The two sampling processes were terminated cleanly. No inference processes from this screen remain active.

Partial progress at cancellation was 40/64 spectra for seed 43 and 37/64 for seed 44. These incomplete outputs are preserved under `checkpoints/decoders/fragments/stage2proj/03stage3/candidate_budget_200cand_20261215/` for provenance only. They are not a completed evaluation and must not be used to compare candidate-pool or Top-k performance.

The experiment launcher was removed from the active repository so it cannot be started accidentally. Future validation runs should use 100 candidates per spectrum unless the user changes this constraint.
