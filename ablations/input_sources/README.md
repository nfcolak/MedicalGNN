# Input sources

Which inputs does the trained model use? One input source is removed from every graph of the test fold before it is
encoded, and the stored final models score it again. Inference only: nothing is retrained or refitted. Seeds 1234,
2025, 7; CEI-GNN and the two strongest baselines at each K (chosen on validation).

| Removed source | What is removed |
|---|---|
| triage | chief complaints, vital signs and triage acuity (index and earlier visits) |
| labs | laboratory measurements and analytes (index and earlier visits) |
| history | everything that belongs only to earlier visits |

## Results (CEI-GNN, drop in test macro-F1)

| Removed source | K = 10 | K = 20 | K = 30 |
|---|---|---|---|
| triage | 0.288 | 0.301 | 0.320 |
| labs | 0.067 | 0.087 | 0.077 |
| history | 0.005 | 0.004 | 0.005 |

The prediction rests mostly on triage, then on the laboratory results; earlier visits add almost nothing. The
baselines show the same order (`results/masking_summary.md`). CEI-GNN reads an absence block (tests not done), so
removing the laboratory results also changes its absence evidence.

## Files

| File | What it does |
|---|---|
| `masking.py` | removes one source per graph, scores the stored models (without `--execute` it prints the plan) |
| `results/masking_summary.md` | all methods, masks and K, with the CEI-minus-baseline differences and intervals |
| `results/masking.csv`, `results/summary.json` | the same numbers as tables |
| `results/parity.json` | check that the unmasked predictions equal the stored test predictions (27 of 27 runs) |
| `results/mask_stats.json` | how many nodes each mask removes |

## Reproduce (repo root)

```
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.input_sources.masking \
    --runs comparison/standardized/clinical_runs_fair_v10t_20261011 \
    --artifact comparison/standardized/event_inputs/clinical_graph_L4_plus60_v5c_20261009 \
    --targets comparison/standardized/event_inputs/targets_primary_v4_v5plus60_v5_test_20261011/targets.csv \
    --out <new dir> --execute
```
