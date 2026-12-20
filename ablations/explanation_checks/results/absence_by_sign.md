# Absence check split by the sign of the largest entry (CEI-GNN)

Share of visits in which switching off the largest absence entry moves the predicted-class probability in the direction of its sign (positive entry: p_c falls; negative entry: p_c rises). Patients weighted equally, 95% patient-bootstrap intervals (2,000 resamples), seeds 1234, 2025, 7 pooled. Analysis made after the test results were known. Produced by `python3 -m ablations.explanation_checks.absence_by_sign`.

| K | largest entry | visit-runs (patients) | expected direction [95% CI] | per seed | mean signed drop of p_c | mean absolute drop |
|---|---|---|---|---|---|---|
| 10 | positive (p_c falls) | 916 (321) | 98.0% [96.7, 99.1] | 98.6% / 97.2% / 98.4% | +0.0045 | 0.0046 |
| 10 | negative (p_c rises) | 986 (339) | 98.3% [97.0, 99.2] | 99.1% / 99.0% / 96.2% | -0.0047 | 0.0048 |
| 20 | positive (p_c falls) | 808 (309) | 96.5% [94.9, 97.9] | 96.8% / 94.4% / 96.9% | +0.0048 | 0.0056 |
| 20 | negative (p_c rises) | 1,208 (391) | 99.3% [98.8, 99.8] | 98.6% / 99.8% / 99.5% | -0.0067 | 0.0069 |
| 30 | positive (p_c falls) | 823 (320) | 97.2% [95.7, 98.5] | 97.7% / 96.9% / 97.4% | +0.0050 | 0.0055 |
| 30 | negative (p_c rises) | 1,190 (411) | 99.3% [98.7, 99.7] | 99.8% / 99.5% / 98.1% | -0.0060 | 0.0066 |

What this supports: the sign of the largest absence entry agrees with the direction of the effect of switching it off. It does not show that absence terms matter for the prediction (the effects are small) or that the largest entry is the most influential term. Switching a gate off also removes the term's share of the class-wise denominator, so it is not a pure removal of one entry.
