# Explanation checks

Three extra checks of CEI-GNN's evidence ledger, run after the test results were known. They use the frozen final
checkpoints and the same 500 test patients per K as the main explanation results (634 / 672 / 671 visits at
K = 10 / 20 / 30), seeds 1234, 2025, 7; nothing is trained, tuned or selected. Every run first reproduces its stored
test predictions (27 of 27 runs passed). Means weight patients equally; intervals come from a patient bootstrap with the
seeds fixed (2,000 resamples).

| Check | Question |
|---|---|
| Node-kind reference | Is the ledger better than a fixed ranking that deletes complaints first, then vital signs, measurements and prior diagnoses? (all three models) |
| Sign | Does deleting a positive entry lower the predicted-class probability, and deleting a negative entry raise it? (CEI-GNN) |
| Absence terms | Does switching off an absence (missing-test) term change the prediction as much as its ledger entry says? (CEI-GNN) |

## Results

| Check | K = 10 | K = 20 | K = 30 |
|---|---|---|---|
| Node-kind ranking minus random: CEI-GNN / GSAT / ProtGNN | 0.165 / 0.169 / 0.150 | 0.176 / 0.178 / 0.163 | 0.178 / 0.179 / 0.152 |
| Ledger minus node-kind ranking [95% CI] | 0.107 [0.096, 0.118] | 0.098 [0.088, 0.109] | 0.097 [0.086, 0.108] |
| Top positive entry deleted: probability falls (share of visits) | 95% | 97% | 99% |
| Top negative entry deleted: probability rises (share of visits) | 90% | 93% | 92% |
| All absence terms off: probability change | 0.003 | 0.004 | 0.003 |
| Largest absence term off minus a random one | -0.000 | -0.002 | -0.002 |
| Spearman: absence entry size vs logit change | 0.78 | 0.76 | 0.76 |

- The ledger beats the node-kind ranking by about 0.10 at every K, so it is more than "delete the triage findings first".
- The signs of the ledger entries agree with the effect of deletion.
- The absence terms carry very little weight. Their sizes follow the effect of switching them off (Spearman 0.76-0.78).
  The row "largest absence term off minus a random one" mixes signs: the largest entry is negative in most visits, so
  positive and negative effects cancel. Split by the sign of the largest entry (`absence_by_sign.py`, after the test
  results), switching it off moves the probability in the direction of its sign in 96-98% (positive entry: the
  probability falls) and 98-99% (negative entry: it rises) of the visits, with small effects (below 0.007 on average).
  This supports the direction of the entries, not that absence terms matter for the prediction.

## Files

| File | What it does |
|---|---|
| `extra_controls.py` | runs the three checks (`--plan`, `--smoke-run`, `--full-run`, `--summarize`) |
| `results/summary.md` | every metric per method and K: mean, seed SD, patient interval, eligible visits |
| `results/summary.json` | the same numbers |
| `absence_by_sign.py` | splits the absence check by the sign of the largest entry, from the per-visit records of the full run |
| `results/absence_by_sign.{md,json}` | that split per K: share in the expected direction with patient interval, per seed, mean drops |

## Reproduce (repo root)

```
EXTRA_CONTROLS_ARTIFACT=<trained graph artifact> env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 \
    python3 -m ablations.explanation_checks.extra_controls \
    --runs comparison/standardized/clinical_runs_fair_v10t_20261011 \
    --ks 10,20,30 --methods cei_mp2,gsat,protgnn --seeds 1234,2025,7 \
    --out comparison/standardized/extra_controls_<date> --full-run --jobs 8
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.explanation_checks.extra_controls \
    --summarize comparison/standardized/extra_controls_<date> --summary-out comparison/standardized/extra_controls_summary_<date>
```

Sign split of the absence check (reads the per-visit records written by `--full-run`):

```
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.explanation_checks.absence_by_sign \
    --runs comparison/standardized/extra_controls_<date> --out ablations/explanation_checks/results
```

`EXTRA_CONTROLS_ARTIFACT` points at the graph the final runs were trained on (rebuilt with `analysis/trained_artifact.py`);
every recorded SHA-256 is still checked. The full run took about 20 hours on 8 CPU workers.
