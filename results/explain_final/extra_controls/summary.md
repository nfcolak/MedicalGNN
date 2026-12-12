# Extra faithfulness controls

These post-hoc robustness checks were motivated after the test results were seen. Visits are averaged within patient before taking each fixed seed's mean. The 95% percentile intervals resample patients jointly across the three seeds, preserving within-visit contrasts. Undefined metrics are omitted from their own denominators.

## cei_mp2 at K = 10

Test fold, 500 patients, 634 visits. Seeds [7, 1234, 2025]. Kept class indices [6, 9, 12, 13, 14, 19, 20, 21, 25, 26].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.16494 | 0.01038 | [0.15314, 0.17640] | [634, 634, 634] |
| builtin_minus_random | 0.27183 | 0.01599 | [0.26090, 0.28253] | [634, 634, 634] |
| ledger_minus_rule | 0.10689 | 0.00576 | [0.09620, 0.11794] | [634, 634, 634] |
| pos_top1_expected_direction | 0.95317 | 0.00617 | [0.94067, 0.96556] | [634, 634, 634] |
| drop_pos_minus_random_k1 | 0.33581 | 0.02018 | [0.31735, 0.35493] | [634, 634, 634] |
| drop_pos_minus_random_k2 | 0.42265 | 0.02500 | [0.40444, 0.44191] | [634, 634, 634] |
| drop_pos_minus_random_k3 | 0.45501 | 0.02741 | [0.43704, 0.47339] | [634, 633, 632] |
| drop_pos_minus_random_k4 | 0.46733 | 0.02263 | [0.44896, 0.48583] | [632, 628, 631] |
| drop_pos_minus_random_k5 | 0.47002 | 0.01970 | [0.45192, 0.48803] | [630, 627, 625] |
| neg_top1_expected_direction | 0.90202 | 0.01492 | [0.88682, 0.91647] | [599, 568, 619] |
| drop_neg_minus_random_k1 | -0.04261 | 0.00261 | [-0.04675, -0.03859] | [599, 568, 619] |
| drop_neg_minus_random_k2 | -0.06694 | 0.00353 | [-0.07219, -0.06199] | [554, 523, 597] |
| drop_neg_minus_random_k3 | -0.08600 | 0.00318 | [-0.09220, -0.08012] | [512, 492, 575] |
| drop_neg_minus_random_k4 | -0.10493 | 0.00281 | [-0.11204, -0.09829] | [467, 473, 551] |
| drop_neg_minus_random_k5 | -0.12205 | 0.00322 | [-0.12971, -0.11473] | [432, 452, 530] |
| absence_count | 75.90973 | 0.00000 | [75.04138, 76.80907] | [634, 634, 634] |
| absence_drop_top | -0.00025 | 0.00018 | [-0.00069, 0.00019] | [634, 634, 634] |
| absence_drop_random | 0.00000 | 0.00001 | [-0.00002, 0.00002] | [634, 634, 634] |
| absence_drop_all | 0.00251 | 0.00128 | [0.00115, 0.00384] | [634, 634, 634] |
| absence_spearman | 0.78182 | 0.02254 | [0.76371, 0.79864] | [634, 634, 634] |
| absence_mean_abs_entry | 0.00266 | 0.00045 | [0.00257, 0.00275] | [634, 634, 634] |
| absence_top_minus_random | -0.00025 | 0.00019 | [-0.00068, 0.00019] | [634, 634, 634] |

## gsat at K = 10

Test fold, 500 patients, 634 visits. Seeds [7, 1234, 2025]. Kept class indices [6, 9, 12, 13, 14, 19, 20, 21, 25, 26].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.16929 | 0.00295 | [0.15434, 0.18310] | [634, 634, 634] |

## protgnn at K = 10

Test fold, 500 patients, 634 visits. Seeds [7, 1234, 2025]. Kept class indices [6, 9, 12, 13, 14, 19, 20, 21, 25, 26].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.14950 | 0.00693 | [0.13483, 0.16365] | [634, 634, 634] |

## cei_mp2 at K = 20

Test fold, 500 patients, 672 visits. Seeds [7, 1234, 2025]. Kept class indices [0, 1, 3, 4, 6, 9, 11, 12, 13, 14, 15, 19, 20, 21, 23, 24, 25, 26, 27, 29].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.17575 | 0.00250 | [0.16284, 0.18767] | [672, 672, 672] |
| builtin_minus_random | 0.27371 | 0.00606 | [0.26309, 0.28426] | [672, 672, 672] |
| ledger_minus_rule | 0.09795 | 0.00826 | [0.08767, 0.10876] | [672, 672, 672] |
| pos_top1_expected_direction | 0.96926 | 0.00977 | [0.95884, 0.97856] | [672, 672, 672] |
| drop_pos_minus_random_k1 | 0.36379 | 0.00750 | [0.34490, 0.38426] | [672, 672, 672] |
| drop_pos_minus_random_k2 | 0.45029 | 0.01518 | [0.43143, 0.46968] | [672, 672, 672] |
| drop_pos_minus_random_k3 | 0.47381 | 0.01831 | [0.45559, 0.49229] | [672, 670, 672] |
| drop_pos_minus_random_k4 | 0.47994 | 0.01639 | [0.46209, 0.49801] | [672, 665, 672] |
| drop_pos_minus_random_k5 | 0.47860 | 0.01316 | [0.46092, 0.49625] | [670, 663, 670] |
| neg_top1_expected_direction | 0.93407 | 0.01973 | [0.92112, 0.94617] | [655, 647, 665] |
| drop_neg_minus_random_k1 | -0.05432 | 0.00194 | [-0.05853, -0.05000] | [655, 647, 665] |
| drop_neg_minus_random_k2 | -0.08498 | 0.00382 | [-0.09115, -0.07883] | [622, 623, 652] |
| drop_neg_minus_random_k3 | -0.10957 | 0.00533 | [-0.11703, -0.10230] | [600, 599, 632] |
| drop_neg_minus_random_k4 | -0.13007 | 0.00667 | [-0.13823, -0.12225] | [573, 580, 607] |
| drop_neg_minus_random_k5 | -0.14601 | 0.00855 | [-0.15432, -0.13797] | [545, 550, 581] |
| absence_count | 88.51917 | 0.00000 | [87.69140, 89.33900] | [672, 672, 672] |
| absence_drop_top | -0.00210 | 0.00089 | [-0.00268, -0.00154] | [672, 672, 672] |
| absence_drop_random | 0.00001 | 0.00001 | [-0.00002, 0.00003] | [672, 672, 672] |
| absence_drop_all | 0.00378 | 0.00126 | [0.00190, 0.00592] | [672, 672, 672] |
| absence_spearman | 0.76441 | 0.00962 | [0.74658, 0.78188] | [672, 672, 672] |
| absence_mean_abs_entry | 0.00336 | 0.00034 | [0.00327, 0.00345] | [672, 672, 672] |
| absence_top_minus_random | -0.00211 | 0.00089 | [-0.00269, -0.00154] | [672, 672, 672] |

## gsat at K = 20

Test fold, 500 patients, 672 visits. Seeds [7, 1234, 2025]. Kept class indices [0, 1, 3, 4, 6, 9, 11, 12, 13, 14, 15, 19, 20, 21, 23, 24, 25, 26, 27, 29].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.17816 | 0.00394 | [0.16298, 0.19357] | [672, 672, 672] |

## protgnn at K = 20

Test fold, 500 patients, 672 visits. Seeds [7, 1234, 2025]. Kept class indices [0, 1, 3, 4, 6, 9, 11, 12, 13, 14, 15, 19, 20, 21, 23, 24, 25, 26, 27, 29].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.16322 | 0.00895 | [0.14947, 0.17677] | [672, 672, 672] |

## cei_mp2 at K = 30

Test fold, 500 patients, 671 visits. Seeds [7, 1234, 2025]. Kept class indices [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.17783 | 0.00454 | [0.16587, 0.19023] | [671, 671, 671] |
| builtin_minus_random | 0.27471 | 0.01072 | [0.26347, 0.28558] | [671, 671, 671] |
| ledger_minus_rule | 0.09688 | 0.00878 | [0.08563, 0.10839] | [671, 671, 671] |
| pos_top1_expected_direction | 0.98522 | 0.00575 | [0.97811, 0.99167] | [671, 671, 671] |
| drop_pos_minus_random_k1 | 0.36652 | 0.01494 | [0.34787, 0.38555] | [671, 671, 671] |
| drop_pos_minus_random_k2 | 0.45000 | 0.01332 | [0.43069, 0.46950] | [668, 670, 671] |
| drop_pos_minus_random_k3 | 0.47722 | 0.01426 | [0.45735, 0.49732] | [667, 670, 670] |
| drop_pos_minus_random_k4 | 0.47989 | 0.01349 | [0.45957, 0.49908] | [667, 667, 670] |
| drop_pos_minus_random_k5 | 0.47699 | 0.01378 | [0.45682, 0.49638] | [665, 665, 668] |
| neg_top1_expected_direction | 0.92483 | 0.00344 | [0.91160, 0.93779] | [665, 660, 654] |
| drop_neg_minus_random_k1 | -0.04843 | 0.00388 | [-0.05264, -0.04423] | [665, 660, 654] |
| drop_neg_minus_random_k2 | -0.07858 | 0.00617 | [-0.08411, -0.07349] | [649, 631, 611] |
| drop_neg_minus_random_k3 | -0.10326 | 0.00749 | [-0.10970, -0.09733] | [630, 610, 567] |
| drop_neg_minus_random_k4 | -0.12431 | 0.00829 | [-0.13165, -0.11768] | [608, 575, 533] |
| drop_neg_minus_random_k5 | -0.14278 | 0.00846 | [-0.15069, -0.13539] | [591, 544, 496] |
| absence_count | 89.46233 | 0.00000 | [88.58599, 90.32673] | [671, 671, 671] |
| absence_drop_top | -0.00185 | 0.00031 | [-0.00243, -0.00129] | [671, 671, 671] |
| absence_drop_random | 0.00000 | 0.00001 | [-0.00002, 0.00003] | [671, 671, 671] |
| absence_drop_all | 0.00342 | 0.00135 | [0.00156, 0.00523] | [671, 671, 671] |
| absence_spearman | 0.76345 | 0.01685 | [0.74740, 0.78059] | [671, 671, 671] |
| absence_mean_abs_entry | 0.00301 | 0.00012 | [0.00292, 0.00312] | [671, 671, 671] |
| absence_top_minus_random | -0.00186 | 0.00030 | [-0.00244, -0.00130] | [671, 671, 671] |

## gsat at K = 30

Test fold, 500 patients, 671 visits. Seeds [7, 1234, 2025]. Kept class indices [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.17943 | 0.00367 | [0.16504, 0.19363] | [671, 671, 671] |

## protgnn at K = 30

Test fold, 500 patients, 671 visits. Seeds [7, 1234, 2025]. Kept class indices [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29].

| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |
|---|---:|---:|---:|---|
| rule_minus_random | 0.15208 | 0.00326 | [0.13926, 0.16501] | [671, 671, 671] |
