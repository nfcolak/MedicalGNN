# Model parts

Which parts of CEI-GNN matter for accuracy? Each arm removes or replaces one part of the final model and is trained
from scratch with the final protocol (`fair_v10t`: 40 epochs, checkpoint chosen on validation, test scored once) and
the final CEI-GNN recipe. K = 20.

## Arms

| Arm | What changes |
|---|---|
| `a1_full` | nothing (the final CEI-GNN; seeds 42 and 3407 added to the three final seeds) |
| `a2_mlp` | the five block totals are combined by an MLP instead of summed |
| `a3_noabsence` | no absence (missing-test) evidence |
| `a4_nopair` | no within-visit pair evidence |
| `a4b_nopair_noedge` | no pair and no edge evidence |
| `a5_nomp` | no message passing |
| `a5b_nomp_matched` | no message passing, deeper encoder with the same number of parameters |
| `a6_pool` | plain GNN: same encoder and message passing, pooled MLP head, no evidence ledger (tuned with its own 12-trial search) |

## Results (test macro-F1, change vs `a1_full`, 95% CI over seeds and patients)

Canonical split, seeds 7, 42, 1234, 2025, 3407:

| Arm | Test macro-F1 | Change [95% CI] |
|---|---|---|
| `a1_full` | 0.689 | |
| `a2_mlp` | 0.688 | -0.001 [-0.008, +0.006] |
| `a3_noabsence` | 0.686 | -0.003 [-0.007, +0.002] |
| `a4_nopair` | 0.692 | +0.003 [-0.003, +0.009] |
| `a4b_nopair_noedge` | 0.686 | -0.003 [-0.011, +0.006] |
| `a5_nomp` | 0.689 | 0.000 [-0.007, +0.006] |
| `a5b_nomp_matched` | 0.684 | -0.005 [-0.012, +0.002] |
| `a6_pool` | 0.683 | -0.006 [-0.014, +0.002] |

Two further patient splits (`r1`, `r2`, built from the raw data with other split seeds), combined:

| Arm | Change [95% CI] |
|---|---|
| `a5_nomp` | -0.002 [-0.007, +0.003] |
| `a5b_nomp_matched` | -0.011 [-0.016, -0.005] |
| `a6_pool` | -0.008 [-0.014, -0.002] |

The evidence ledger costs no accuracy (a plain GNN head is not better, and on the further splits slightly worse); the
pair, edge and absence blocks do not change accuracy; message passing helps a little once capacity is held equal.

## Files

| File | What it does |
|---|---|
| `run.py` | trains the arms (`--plan` prints the runs; `--execute` trains) |
| `analyze.py` | every arm vs `a1_full`, matched seeds, two-level bootstrap |
| `arms_vs_ref.py` | the shared arms-vs-reference statistics (also used by `comparison/nasim/` and `training_recipe/`) |
| `split_pipeline.sh` | builds the inputs of a further patient split from the raw data |
| `split_run.py` | trains `a1_full`, `a5_nomp`, `a5b_nomp_matched`, `a6_pool` on a further split |
| `split_analyze.py` | arms vs Full per split and combined over splits |
| `results/components_k20/` | tables of the component ablation (`summary.md`: overview, per seed, both folds) |
| `results/split_replication_k20/` | tables of the split replication (`summary.md`) |

## Reproduce (repo root)

```
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.model_parts.run --plan
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.model_parts.run --execute
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.model_parts.analyze \
    --runs comparison/standardized/clinical_runs_fair_v10t_ablation_<date>/top20 \
    --final comparison/standardized/clinical_runs_fair_v10t_20261011/top20 --out <new dir>

MIMIC_RAW_DIR=... bash ablations/model_parts/split_pipeline.sh all 1        # EXECUTE=1 to run; split r1
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.model_parts.split_run --splits r1,r2 --execute
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.model_parts.split_analyze \
    --split r1=<runs>/r1/top20 --split r2=<runs>/r2/top20 --out <new dir>
```
