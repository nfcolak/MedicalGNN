"""Accuracy differences for the paper: CEI-GNN minus each of four baselines, one family of 12 comparisons.

Two-level bootstrap of `comparison/s6_stats/stats.py` (patients with replacement, shared by all runs of a K; then
the three seeds of every method resampled with replacement) on the stored test predictions of the 45 final runs:
CEI-GNN, GraphCare, GSAT and ProtGNN (`clinical_runs_fair_v10t_20261011`) and XGBoost
(`clinical_runs_xgboost_20261217`), K = 10, 20, 30, seeds 1234, 2025, 7.

Fixed before the run: one random stream with all five methods (stats.py order: CEI-GNN first, then the baselines
alphabetically), stats.py's random seeds (patients 2026, seed picks 7777 + K), B = 20,000 and the family of 12
comparisons (four baselines x three K) for the Bonferroni interval at level 1 - 0.05/12. Both the family and B were
set after the test results were known; with 2,000 resamples the 0.05/12 tail rests on about four resamples, so the
corrected bounds moved with the random stream.

Step 1 (parity): with B = 2,000 and the four graph methods the script must reproduce the stored test-fold values of
`results/s6_stats/uncertainty.csv` (95% two-level and Bonferroni m = 9 bounds); otherwise it stops.
Step 2: B = 20,000, five methods, 12 comparisons.
Step 3: the recipe control (K = 20, CEI-GNN trained with the baselines' recipe, runs `clinical_runs_nasim_s2_20261012/
R3_ls0_wd_de0`) against the four baselines, same patient draw, own seed picks (8888 + K); not part of the family.

Nothing is trained or tuned; the script only reads stored predictions. Run from the repository root:
    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m comparison.s6_stats.family12 [--out results/s6_stats/family12]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

STD = Path('comparison/standardized')
RUNS = {'gnn': STD / 'clinical_runs_fair_v10t_20261011', 'xgboost': STD / 'clinical_runs_xgboost_20261217',
        'cei_r3': STD / 'clinical_runs_nasim_s2_20261012' / 'R3_ls0_wd_de0'}
KS = (10, 20, 30)
SEEDS = (1234, 2025, 7)
CEI = 'cei_mp2'
ORDER5 = ('cei_mp2', 'graphcare', 'gsat', 'protgnn', 'xgboost')
ORDER4 = ORDER5[:4]
NAME = {'cei_mp2': 'CEI-GNN', 'graphcare': 'GraphCare', 'gsat': 'GSAT', 'protgnn': 'ProtGNN', 'xgboost': 'XGBoost',
        'cei_r3': "CEI-GNN, baselines' recipe"}
B_MAIN, B_PARITY = 20_000, 2_000
PATIENT_RNG, PICK_BASE, RECIPE_PICK_BASE = 2026, 7777, 8888
FAMILY = 12
CHUNK = 500


def run_dir(method, K, seed):
    if method == 'xgboost':
        return RUNS['xgboost'] / f'top{K}' / f'xgboost_seed{seed}'
    if method == 'cei_r3':
        return RUNS['cei_r3'] / f'top{K}' / f'cei_mp2_seed{seed}'
    return RUNS['gnn'] / f'top{K}' / f'{method}_seed{seed}'


def load_aligned(K, methods):
    """Predictions of every run aligned by sample_id to the first run (stats.py `align`)."""
    ref, preds = None, {}
    for m in methods:
        for s in SEEDS:
            z = np.load(run_dir(m, K, s) / 'test.npz')
            proba, y, subj, ids = z['proba'], z['y'].astype(np.int64), z['subjects'], z['sample_ids']
            if ref is None:
                ref = (y, subj, ids)
            if not np.array_equal(ids, ref[2]):
                order = {v: i for i, v in enumerate(ref[2])}
                if set(order) != set(ids.tolist()):
                    raise SystemExit(f'K={K} {m} seed {s}: different test rows')
                idx = np.argsort([order[v] for v in ids])
                proba, y, subj = proba[idx], y[idx], subj[idx]
            if not (np.array_equal(y, ref[0]) and np.array_equal(subj, ref[1])):
                raise SystemExit(f'K={K} {m} seed {s}: labels or patients disagree after alignment')
            preds[(m, s)] = proba.argmax(1).astype(np.int64)
    _, inv = np.unique(ref[1], return_inverse=True)
    return ref[0], inv, int(inv.max()) + 1, preds


def macro_f1_from_conf(conf):
    tp = np.diagonal(conf, axis1=-2, axis2=-1).astype(np.float64)
    den = 2 * tp + (conf.sum(axis=-2) - tp) + (conf.sum(axis=-1) - tp)
    return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean(axis=-1)


def macro_f1(y, pred, K):
    return float(macro_f1_from_conf(np.bincount(y * K + pred, minlength=K * K).reshape(K, K)))


def patient_bootstrap(y, inv, S, preds, K, n_boot, seed):
    """Per-run macro-F1 under a shared patient resample (drawn in chunks; same numbers as one call)."""
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in preds}
    idx = {k: y * K + p for k, p in preds.items()}
    for a in range(0, n_boot, CHUNK):
        b = min(n_boot, a + CHUNK)
        draws = rng.integers(0, S, size=(b - a, S))
        w = np.stack([np.bincount(d, minlength=S) for d in draws])[:, inv].astype(np.float64)
        for k in preds:
            conf = np.stack([np.bincount(idx[k], weights=row, minlength=K * K) for row in w])
            out[k][a:b] = macro_f1_from_conf(conf.reshape(b - a, K, K))
    return out


def two_level(per_run, order, K, n_boot, base):
    pick = np.random.default_rng(base + K).integers(0, len(SEEDS), size=(n_boot, len(order), len(SEEDS)))
    out = {}
    for i, m in enumerate(order):
        arr = np.stack([per_run[(m, s)] for s in SEEDS], axis=1)
        out[m] = np.take_along_axis(arr, pick[:, i, :], axis=1).mean(axis=1)
    return out


def interval(d, alpha):
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def mean_f1(y, preds, K, m):
    return float(np.mean([macro_f1(y, preds[(m, s)], K) for s in SEEDS]))


def parity(data):
    stored = {}
    with open('results/s6_stats/uncertainty.csv') as f:
        for r in csv.DictReader(f):
            if r['fold'] == 'test' and r['baseline'] in ORDER4:
                stored[(int(r['K']), r['baseline'])] = r
    worst = 0.0
    for K in KS:
        y, inv, S, preds = data[K]
        prb = patient_bootstrap(y, inv, S, {k: v for k, v in preds.items() if k[0] in ORDER4}, K, B_PARITY,
                                PATIENT_RNG)
        t = two_level(prb, ORDER4, K, B_PARITY, PICK_BASE)
        for b in ORDER4[1:]:
            d = t[CEI] - t[b]
            mine = interval(d, 0.05) + interval(d, 0.05 / 9)
            ref = [float(stored[(K, b)][c]) for c in ('two_level_lo', 'two_level_hi', 'bonferroni_lo', 'bonferroni_hi')]
            worst = max(worst, max(abs(a - c) for a, c in zip(mine, ref)))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/s6_stats/family12')
    out = Path(ap.parse_args().out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty; choose a new path')
    data = {K: load_aligned(K, ORDER5) for K in KS}

    worst = parity(data)
    print(f'parity with results/s6_stats/uncertainty.csv (B = {B_PARITY}, four methods): max abs diff {worst:.1e}')
    if worst > 5.5e-7:
        raise SystemExit('parity failed; nothing written')

    rows, prb20 = [], None
    r3 = {k: v for k, v in load_aligned(20, ('cei_mp2', 'cei_r3'))[3].items() if k[0] == 'cei_r3'}
    for K in KS:
        y, inv, S, preds = data[K]
        use = dict(preds)
        if K == 20:
            use.update(r3)
        prb = patient_bootstrap(y, inv, S, use, K, B_MAIN, PATIENT_RNG)
        if K == 20:
            prb20 = prb
        t = two_level(prb, ORDER5, K, B_MAIN, PICK_BASE)
        for b in ORDER5[1:]:
            d = t[CEI] - t[b]
            lo, hi = interval(d, 0.05)
            blo, bhi = interval(d, 0.05 / FAMILY)
            rows.append({'K': K, 'baseline': b, 'macro_f1_cei': mean_f1(y, preds, K, CEI),
                         'macro_f1_baseline': mean_f1(y, preds, K, b),
                         'delta': mean_f1(y, preds, K, CEI) - mean_f1(y, preds, K, b),
                         'ci95_lo': lo, 'ci95_hi': hi, 'bonferroni12_lo': blo, 'bonferroni12_hi': bhi,
                         'p_delta_gt_0': float((d > 0).mean()), 'test_rows': len(y), 'test_patients': S})

    y, inv, S, preds = data[20]
    t = two_level(prb20, ('cei_r3',) + ORDER5[1:], 20, B_MAIN, RECIPE_PICK_BASE)
    r3_seed = {s: macro_f1(y, r3[('cei_r3', s)], 20) for s in SEEDS}
    recipe = {'K': 20, 'B': B_MAIN, 'macro_f1_per_seed': {str(s): v for s, v in r3_seed.items()},
              'macro_f1_mean': float(np.mean(list(r3_seed.values()))), 'pairs': {}}
    for b in ORDER5[1:]:
        lo, hi = interval(t['cei_r3'] - t[b], 0.05)
        base = {s: macro_f1(y, preds[(b, s)], 20) for s in SEEDS}
        recipe['pairs'][b] = {'delta': recipe['macro_f1_mean'] - float(np.mean(list(base.values()))),
                              'ci95_lo': lo, 'ci95_hi': hi,
                              'ahead_in_same_seed': int(sum(r3_seed[s] > base[s] for s in SEEDS))}

    out.mkdir(parents=True)
    with (out / 'uncertainty_family12.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: f'{v:.6f}' if isinstance(v, float) else v for k, v in r.items()})
    (out / 'recipe_control_k20.json').write_text(json.dumps(recipe, indent=1) + '\n')
    md = ['# CEI-GNN minus each baseline, test macro-F1, family of 12 comparisons', '',
          f'Two-level bootstrap (patients, then seeds), B = {B_MAIN:,}, one random stream with all five methods; '
          'Bonferroni interval at level 1 - 0.05/12 (four baselines x three K). Family and B were set after the test '
          'results were known. Produced by `python3 -m comparison.s6_stats.family12`.', '',
          '| K | baseline | CEI-GNN | baseline | difference | 95% interval | Bonferroni (12) | P(diff > 0) |',
          '|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['K']} | {NAME[r['baseline']]} | {r['macro_f1_cei']:.4f} | {r['macro_f1_baseline']:.4f} | "
                  f"{r['delta']:+.4f} | [{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] | "
                  f"[{r['bonferroni12_lo']:+.4f}, {r['bonferroni12_hi']:+.4f}] | {r['p_delta_gt_0']:.3f} |")
    md += ['', "Recipe control, K = 20 (CEI-GNN trained with the baselines' recipe, macro-F1 "
           f"{recipe['macro_f1_mean']:.4f}; not part of the family):", '',
           '| baseline | difference | 95% interval | ahead in same-seed pairs |', '|---|---|---|---|']
    for b, p in recipe['pairs'].items():
        md.append(f"| {NAME[b]} | {p['delta']:+.4f} | [{p['ci95_lo']:+.4f}, {p['ci95_hi']:+.4f}] | "
                  f"{p['ahead_in_same_seed']}/3 |")
    (out / 'uncertainty_family12.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
