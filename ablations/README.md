# Ablation studies

Every ablation of CEI-GNN, with its code and its results, in one folder. This page gives the main numbers in plain
terms; each study folder has its own README with the commands and the full tables.

```
ablations/
├── model_parts/          which parts of CEI-GNN matter (component ablation, K = 20, and its replication on two further splits)
├── training_recipe/      label smoothing, weight decay and DropEdge removed: accuracy and explanation scores
├── input_sources/        triage, laboratory results or earlier visits removed at inference
└── explanation_checks/   three extra checks of the evidence ledger (node-kind reference, sign, absence terms)
```

Each study folder holds the code (`*.py`), a `README.md` and a `results/` folder with aggregate tables only. Trained runs
and per-visit outputs are never committed (MIMIC-IV data use agreement); the code writes them under
`comparison/standardized/`.

All numbers are on the test fold. Decisions (checkpoint, hyperparameters, which arms to run) were made on the
validation fold, and none of these runs was used to choose or change the reported CEI-GNN. Intervals are 95% bootstrap
intervals over seeds and then patients (2,000 resamples). "No measurable effect" means the interval includes zero.

## 1. Which parts of CEI-GNN matter for accuracy?

K = 20, five seeds (7, 42, 1234, 2025, 3407), 4,174 test visits. Each row removes or replaces one part of the full
model and is trained from scratch with the same protocol. Details: `model_parts/`.

| Model | Test macro-F1 | Change vs full model [95% CI] | Effect |
|---|---|---|---|
| Full CEI-GNN | 0.689 | | |
| Block totals combined by an MLP instead of summed | 0.688 | -0.001 [-0.008, +0.006] | none measurable |
| Plain GNN: same encoder and message passing, pooled MLP head, no evidence ledger | 0.683 | -0.006 [-0.014, +0.002] | none measurable |
| No absence (missing-test) evidence | 0.686 | -0.003 [-0.007, +0.002] | none measurable |
| No pair evidence | 0.692 | +0.003 [-0.003, +0.009] | none measurable |
| No pair and no edge evidence | 0.686 | -0.003 [-0.011, +0.006] | none measurable |
| No message passing | 0.689 | 0.000 [-0.007, +0.006] | none measurable |
| No message passing, deeper encoder with the same number of parameters | 0.684 | -0.005 [-0.012, +0.002] | none measurable |

Three of these arms were repeated on two further patient splits (same seeds; `model_parts/`):

| Model | Change vs full model, two further splits [95% CI] | Effect |
|---|---|---|
| Plain GNN with pooled MLP head | -0.008 [-0.014, -0.002] | lower than the full model |
| No message passing | -0.002 [-0.007, +0.003] | none measurable |
| No message passing, same number of parameters | -0.011 [-0.016, -0.005] | lower than the full model |

In short:

- The additive evidence ledger costs no accuracy. A plain GNN with the same encoder is not better; on the two further
  splits it is slightly worse.
- The pair, edge and absence blocks do not change accuracy. They change what the explanation shows, not the score.
- Message passing helps a little once the number of parameters is held equal.

## 2. Does the training recipe matter?

CEI-GNN is trained with label smoothing 0.1, DropEdge 0.2 and weight decay 0.01 on its weight matrices; the baselines
use none of the three. Each variant below removes one or more of them and is retrained with the same protocol.

### Accuracy (K = 20, seeds 1234, 2025, 7; `training_recipe/`)

| Model | Test macro-F1 | Change vs final model [95% CI] |
|---|---|---|
| Final CEI-GNN | 0.689 | |
| Weight decay removed | 0.690 | +0.000 [-0.005, +0.006] |
| DropEdge removed | 0.690 | +0.001 [-0.008, +0.010] |
| Label smoothing removed | 0.680 | -0.009 [-0.017, -0.001] |
| Label smoothing and weight decay removed | 0.679 | -0.010 [-0.018, -0.003] |
| All three removed (the baselines' recipe) | 0.682 | -0.008 [-0.016, +0.001] |

Weight decay and DropEdge change nothing. Without label smoothing, test macro-F1 is about 0.009 lower at K = 20; on the
validation fold the change is not measurable (-0.003 [-0.011, +0.005]). With the baselines' recipe, CEI-GNN stays
ahead of GSAT and ProtGNN in every seed.

### Explanation scores (K = 10, 20, 30; `training_recipe/`)

Ledger score = how much more the predicted-class probability drops when the ledger's top evidence is deleted than when
random evidence of the same size is deleted (higher is better). Confidence = mean predicted-class probability on the test
fold. These variants were trained and explained after the final explanation results were seen.

| Model | Ledger, K = 10 | K = 20 | K = 30 | Confidence, K = 20 | Macro-F1, K = 10 / 20 / 30 |
|---|---|---|---|---|---|
| Final CEI-GNN | 0.270 | 0.275 | 0.275 | 0.65 | 0.761 / 0.689 / 0.578 |
| Weight decay removed | 0.273 | 0.277 | 0.277 | 0.65 | 0.763 / 0.690 / 0.573 |
| DropEdge removed | 0.257 | 0.276 | 0.276 | 0.65 | 0.764 / 0.690 / 0.573 |
| Label smoothing removed | 0.328 | 0.324 | 0.319 | 0.73 | 0.764 / 0.680 / 0.570 |
| Label smoothing and weight decay removed | 0.330 | 0.327 | 0.321 | 0.73 | 0.763 / 0.679 / 0.573 |
| All three removed | 0.320 | 0.323 | 0.319 | 0.73 | 0.763 / 0.682 / 0.566 |
| GSAT attention (for comparison) | 0.305 | 0.289 | 0.283 | 0.70 | 0.751 / 0.669 / 0.557 |

Label smoothing makes the model less confident, and a less confident model loses less probability when evidence is
deleted, so every explanation score is lower with it (Integrated Gradients too). Without label smoothing the ledger
scores above GSAT's attention at every K. The gap between GSAT and CEI-GNN in the final explanation table is therefore
mostly a difference in confidence, not in the explanations. DropEdge makes the model depend less on the relations:
removing every edge changes 26-33% of the final model's predictions, against 46-64% without DropEdge.

## 3. Which inputs does CEI-GNN use?

One input source is removed from every test visit at inference time, using the trained final models (no retraining;
seeds 1234, 2025, 7; `input_sources/`).

| Removed source | Macro-F1 drop, K = 10 | K = 20 | K = 30 |
|---|---|---|---|
| Triage (complaints, vital signs, acuity) | 0.288 | 0.301 | 0.320 |
| Laboratory results | 0.067 | 0.087 | 0.077 |
| Earlier visits | 0.005 | 0.004 | 0.005 |

The prediction rests mostly on triage, then on the laboratory results; earlier visits add almost nothing. The baselines
show the same order.

## 4. Extra checks of the explanation

Three checks of the evidence ledger, run after the test results were known on the same 500 test patients per K and the
same final checkpoints (nothing trained or selected; patients weighted equally; `explanation_checks/`).

| Check | K = 10 | K = 20 | K = 30 |
|---|---|---|---|
| Fixed ranking by node kind (complaints, vital signs, measurements, prior diagnoses) minus random, CEI-GNN | 0.165 | 0.176 | 0.178 |
| Ledger minus this ranking [95% CI] | 0.107 [0.096, 0.118] | 0.098 [0.088, 0.109] | 0.097 [0.086, 0.108] |
| Deleting the top positive entry lowers the probability (share of visits) | 95% | 97% | 99% |
| Deleting the top negative entry raises the probability (share of visits) | 90% | 93% | 92% |
| Switching off all absence terms: probability change | 0.003 | 0.004 | 0.003 |
| Switching off the largest absence term minus a random one | -0.000 | -0.002 | -0.002 |

- The ledger is more than "delete the triage findings first": it beats that ranking by about 0.10 at every K.
- The signs of the ledger entries agree with the effect of deletion.
- The absence terms carry very little weight. Split by the sign of the largest entry (after the test results), switching
  it off moves the probability in the direction of its sign in 96-98% (positive) and 98-99% (negative) of the visits;
  the unsplit comparison with a random term mixes signs that cancel (`explanation_checks/results/absence_by_sign.md`).
