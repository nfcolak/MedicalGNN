# CEI-GNN minus each baseline, test macro-F1, family of 12 comparisons

Two-level bootstrap (patients, then seeds), B = 20,000, one random stream with all five methods; Bonferroni interval at level 1 - 0.05/12 (four baselines x three K). Family and B were set after the test results were known. Produced by `python3 -m comparison.s6_stats.family12`.

| K | baseline | CEI-GNN | baseline | difference | 95% interval | Bonferroni (12) | P(diff > 0) |
|---|---|---|---|---|---|---|---|
| 10 | GraphCare | 0.7612 | 0.7629 | -0.0017 | [-0.0144, +0.0110] | [-0.0203, +0.0169] | 0.397 |
| 10 | GSAT | 0.7612 | 0.7509 | +0.0103 | [-0.0021, +0.0231] | [-0.0077, +0.0292] | 0.947 |
| 10 | ProtGNN | 0.7612 | 0.7510 | +0.0102 | [-0.0029, +0.0239] | [-0.0094, +0.0305] | 0.934 |
| 10 | XGBoost | 0.7612 | 0.7635 | -0.0023 | [-0.0154, +0.0108] | [-0.0211, +0.0169] | 0.366 |
| 20 | GraphCare | 0.6894 | 0.6714 | +0.0180 | [+0.0076, +0.0284] | [+0.0023, +0.0338] | 0.999 |
| 20 | GSAT | 0.6894 | 0.6692 | +0.0202 | [+0.0092, +0.0307] | [+0.0029, +0.0358] | 1.000 |
| 20 | ProtGNN | 0.6894 | 0.6655 | +0.0239 | [+0.0139, +0.0341] | [+0.0092, +0.0392] | 1.000 |
| 20 | XGBoost | 0.6894 | 0.6940 | -0.0046 | [-0.0177, +0.0088] | [-0.0234, +0.0153] | 0.251 |
| 30 | GraphCare | 0.5781 | 0.5467 | +0.0314 | [+0.0189, +0.0443] | [+0.0126, +0.0500] | 1.000 |
| 30 | GSAT | 0.5781 | 0.5570 | +0.0212 | [+0.0061, +0.0374] | [-0.0004, +0.0454] | 0.998 |
| 30 | ProtGNN | 0.5781 | 0.5567 | +0.0215 | [+0.0088, +0.0343] | [+0.0030, +0.0404] | 1.000 |
| 30 | XGBoost | 0.5781 | 0.5645 | +0.0137 | [-0.0019, +0.0297] | [-0.0089, +0.0373] | 0.958 |

Recipe control, K = 20 (CEI-GNN trained with the baselines' recipe, macro-F1 0.6816; not part of the family):

| baseline | difference | 95% interval | ahead in same-seed pairs |
|---|---|---|---|
| GraphCare | +0.0103 | [-0.0011, +0.0216] | 3/3 |
| GSAT | +0.0124 | [+0.0013, +0.0233] | 3/3 |
| ProtGNN | +0.0161 | [+0.0057, +0.0266] | 3/3 |
| XGBoost | -0.0123 | [-0.0259, +0.0017] | 0/3 |
