# E7 FT-RCL

One config, four modes, full `reworked_subset` (no data fraction). Checkpoint selection is development macro-F1. Seeds match the reworked notebooks: seed1=42, seed2=1337, seed3=2024.

Train every mode and seed, then write the mean and variance table:

```bash
python scripts/run_e7_reworked_seeds.py
```

One mode and one seed:

```bash
python -m src.training.train \
  --config configs/proposed/e7_ft_rcl_atadd_v1.yaml \
  --mode M3 \
  --seed 42 \
  --experiment-id E7_M3_reworked_seed1 \
  --eval-splits dev,eval
```

Smoke (one epoch, 32 clips):

```bash
python -m src.training.train \
  --config configs/proposed/e7_ft_rcl_atadd_v1.yaml \
  --mode M3 \
  --experiment-id E7_M3_smoke \
  --epochs 1 \
  --max-samples 32
```

## Stage 1 fixes

`configs/proposed/e7_ft_rcl_stage1.yaml` changes the following. The v1 config and its defaults are unchanged, so the published runs are still described by it.

| Setting | v1 | Stage 1 |
| --- | --- | --- |
| Degraded loss weight (`beta`) | 0.5 | 1.0 |
| Gate (`gate_scope`) | batch average | per clip |
| Type weights | music 0.3, sound 0.5 | all 1.0 |
| Clean view in coherence (`detach_clean`) | moves too | fixed target |
| Degradations | three-stage curriculum | all from epoch 1 |
| Checkpoint score | clean dev Macro-F1 | mean of clean and degraded dev type-averaged AUROC |

Each epoch of `training_history.csv` also records every loss term (`train_coherence`, `train_l_pc`, and so on).

Train M1, the no-coherence control and M3 for one seed, scored on development data only:

```bash
python scripts/run_stage1_screen.py
```

Coherence-strength sweep:

```bash
python scripts/run_stage1_screen.py --runs m3_gamma_x3 m3_gamma_x10 m3_beta_0.5
```
