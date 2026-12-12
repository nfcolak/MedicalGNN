# Training recipe

CEI-GNN is trained with label smoothing 0.1, DropEdge 0.2 and decoupled weight decay 0.01 on its weight matrices; GSAT,
GraphCare and ProtGNN use none of the three. Each variant removes one or more of them and is retrained with the final
protocol. Everything else is the final CEI-GNN command (`comparison/final/run.py`).

## Variants

| Variant | Label smoothing | Weight decay | DropEdge |
|---|---|---|---|
| final CEI-GNN | 0.1 | 0.01 (decoupled) | 0.2 |
| `R4_wd` (weight decay removed) | 0.1 | 1.03e-6 | 0.2 |
| `R5_de0` (DropEdge removed) | 0.1 | 0.01 | 0 |
| `R1_ls0` (label smoothing removed) | 0 | 0.01 | 0.2 |
| `R2_ls0_wd` (label smoothing and weight decay removed) | 0 | 1.03e-6 | 0.2 |
| `R3_ls0_wd_de0` (all three removed: the baselines' recipe) | 0 | 1.03e-6 | 0 |

## Accuracy (K = 20, seeds 1234, 2025, 7)

| Variant | Test macro-F1 | Change vs final [95% CI] |
|---|---|---|
| final CEI-GNN | 0.689 | |
| `R4_wd` | 0.690 | +0.000 [-0.005, +0.006] |
| `R5_de0` | 0.690 | +0.001 [-0.008, +0.010] |
| `R1_ls0` | 0.680 | -0.009 [-0.017, -0.001] |
| `R2_ls0_wd` | 0.679 | -0.010 [-0.018, -0.003] |
| `R3_ls0_wd_de0` | 0.682 | -0.008 [-0.016, +0.001] |

Weight decay and DropEdge change nothing. Without label smoothing test macro-F1 is about 0.009 lower; on the validation
fold the change is not measurable. With the baselines' recipe (`R3`), CEI-GNN stays ahead of GSAT, GraphCare and
ProtGNN in every seed (`results/baseline_fidelity_k20/cross_method.md`).

## Explanation scores (K = 10, 20, 30; trained and explained after the final explanation results were seen)

Ledger score = deletion score of the evidence ledger minus random deletion of the same size (higher is better);
confidence = mean predicted-class probability on the test fold.

| Variant | Ledger, K = 10 / 20 / 30 | Confidence, K = 20 | Macro-F1, K = 10 / 20 / 30 |
|---|---|---|---|
| final CEI-GNN | 0.270 / 0.275 / 0.275 | 0.65 | 0.761 / 0.689 / 0.578 |
| weight decay removed | 0.273 / 0.277 / 0.277 | 0.65 | 0.763 / 0.690 / 0.573 |
| DropEdge removed | 0.257 / 0.276 / 0.276 | 0.65 | 0.764 / 0.690 / 0.573 |
| label smoothing removed | 0.328 / 0.324 / 0.319 | 0.73 | 0.764 / 0.680 / 0.570 |
| label smoothing and weight decay removed | 0.330 / 0.327 / 0.321 | 0.73 | 0.763 / 0.679 / 0.573 |
| all three removed | 0.320 / 0.323 / 0.319 | 0.73 | 0.763 / 0.682 / 0.566 |
| GSAT attention (for comparison) | 0.305 / 0.289 / 0.283 | 0.70 | 0.751 / 0.669 / 0.557 |

Label smoothing lowers the model's confidence, and with it every explanation score (Integrated Gradients and
GradExplainer too). Without label smoothing the ledger scores above GSAT's attention at every K. DropEdge makes the
model depend less on the relations: removing every edge changes 26-33% of the final model's predictions and 46-64%
without DropEdge.

## Files

| File | What it does |
|---|---|
| `recipe_control.py` | trains the variants (`--plan` prints the jobs; `--jobs-json` lists them with full commands) |
| `recipe_tables.py` | puts the final runs and the variants into one table (performance and every explanation score) |
| `results/accuracy_k20/` | accuracy of every variant vs the final model (`summary.md`) |
| `results/explanation_scores/` | `comparison.md`: all variants side by side at each K; `<variant>/`: the full explanation reports of each variant |

## Reproduce (repo root)

```
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 ablations/training_recipe/recipe_control.py --plan
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.model_parts.arms_vs_ref \
    --ref final=comparison/standardized/clinical_runs_fair_v10t_20261011/top20 \
    --arm R1=comparison/standardized/clinical_runs_nasim_s2_<date>/R1_ls0/top20 [--arm ...] \
    --method cei_mp2 --out <new dir>
```

The explanations of the variants use the same driver as the final runs (`comparison/explain/run.py`, then
`comparison/explain/summarize.py`); `recipe_tables.py` builds the comparison table from those summaries.
