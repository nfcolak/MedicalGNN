"""XGBoost baseline against the frozen graph runs: test macro-F1 intervals with the s6_stats method.

Reuses comparison/s6_stats/stats.py unchanged (loading, sample-id alignment, parity check against result.json,
patient-only bootstrap B=1000 rng 2026 with one subject draw shared by all runs of a K, two-level seed x patient
bootstrap B=2000 with seed picks from default_rng(7777 + K)). Nothing is trained; outputs hold no ids.

    python3 -m comparison.xgb_baseline.compare --out <new dir>

Pairs: CEI-GNN mp2 - XGBoost, and XGBoost - each graph baseline (GraphCare-style, GSAT, ProtGNN). Bonferroni
intervals are given for two families: the paper's CEI comparisons before XGBoost (GSAT, ProtGNN x 3 K = 6) and after
adding XGBoost (9), so the effect of the larger family on the existing corrected bounds is visible.
Decisions use validation; reported results are on test.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from comparison.s6_stats import stats as s6

REPO = Path(__file__).resolve().parents[2]
STD = REPO / 'comparison/standardized'
GRAPH_RUNS = STD / 'clinical_runs_fair_v10t_20261011'
XGB_RUNS = STD / 'clinical_runs_xgboost_20261217'
METHODS = ('cei_mp2', 'graphcare', 'gsat', 'protgnn', 'xgboost')
PAPER_BASELINES = ('gsat', 'protgnn')          # CEI comparisons in the AIME draft (GraphCare removed there)
B_PATIENT, B_TWO = s6.N_PATIENT_BOOT, s6.N_TWO_LEVEL_BOOT


def link_runs(tmp):
    """One runs tree <tmp>/top<K>/<method>_seed<S> -> stored run folders (read-only symlinks)."""
    for K in s6.KS:
        (tmp / f'top{K}').mkdir(parents=True)
        for m in METHODS:
            base = XGB_RUNS if m == 'xgboost' else GRAPH_RUNS
            for s in s6.SEEDS:
                src = base / f'top{K}' / f'{m}_seed{s}'
                if not src.is_dir():
                    raise SystemExit(f'missing run {src.relative_to(REPO)}')
                os.symlink(src, tmp / f'top{K}' / f'{m}_seed{s}')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='comparison.xgb_baseline.compare')
    ap.add_argument('--out', required=True, help='new output directory')
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; choose a new path')
    seeds = list(s6.SEEDS)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        link_runs(tmp)
        data = s6.load_all(tmp, list(METHODS), s6.KS, seeds)
    rows, bad = s6.parity_check(data, list(METHODS), seeds)
    if bad:
        raise SystemExit(f'parity failed for {len(bad)} run/fold checks')
    parity = max(max(r['macro_f1_abs_diff'], r['accuracy_abs_diff']) for r in rows)
    print(f'parity: {len(rows)} run/fold checks, max diff {parity:.2e}', flush=True)

    pairs = [('cei_mp2', 'xgboost')] + [('xgboost', b) for b in ('graphcare', 'gsat', 'protgnn')] + \
            [('cei_mp2', b) for b in PAPER_BASELINES]
    summary, intervals = [], []
    for K in s6.KS:
        for fold in s6.FOLDS:
            fd = data[K]['folds'][fold]
            met = lambda m, s: data[K]['metrics'][(fold, m, s)]
            for m in METHODS:
                f1m, f1s = s6.mean_sd([met(m, s)['macro_f1'] for s in seeds])
                summary.append({'K': K, 'fold': fold, 'method': m, 'macro_f1_mean': f1m, 'macro_f1_sd': f1s,
                                'accuracy_mean': s6.mean_sd([met(m, s)['accuracy'] for s in seeds])[0],
                                'per_seed': [met(m, s)['macro_f1'] for s in seeds],
                                'rows': fd['N'], 'patients': fd['S']})
            keys = [(m, s) for m in METHODS for s in seeds]
            order = list(METHODS)
            prb = s6.patient_bootstrap(fd, K, keys, B_PATIENT, s6.PATIENT_RNG)
            meanboot = {m: np.mean([prb[(m, s)] for s in seeds], axis=0) for m in order}
            prb2 = s6.patient_bootstrap(fd, K, keys, B_TWO, s6.PATIENT_RNG)
            two = s6.two_level(prb2, order, seeds, K, B_TWO)
            point = {m: float(np.mean([met(m, s)['macro_f1'] for s in seeds])) for m in order}
            for a_, b_ in pairs:
                d_po, d_tl = meanboot[a_] - meanboot[b_], two[a_] - two[b_]
                row = {'K': K, 'fold': fold, 'a': a_, 'b': b_, 'delta': point[a_] - point[b_],
                       'patient_only_ci95': s6.interval(d_po, 0.05),
                       'patient_only_p_delta_gt_0': float((d_po > 0).mean()),
                       'two_level_ci95': s6.interval(d_tl, 0.05),
                       'two_level_p_delta_gt_0': float((d_tl > 0).mean())}
                if a_ == 'cei_mp2':
                    row['bonferroni_m6'] = s6.interval(d_tl, 0.05 / 6)
                    row['bonferroni_m9'] = s6.interval(d_tl, 0.05 / 9)
                intervals.append(row)
    out.mkdir(parents=True)
    doc = {'note': s6.RULE_NOTE, 'parity_max_abs_diff': parity, 'parity_checks': len(rows),
           'bootstrap': {'patient_only': {'B': B_PATIENT, 'rng': s6.PATIENT_RNG},
                         'two_level': {'B': B_TWO, 'seed_pick_rng': f'{s6.TWO_LEVEL_RNG_BASE} + K'}},
           'summary': summary, 'intervals': intervals}
    (out / 'xgboost_compare.json').write_text(json.dumps(s6.json_clean(doc), indent=1) + '\n')
    lines = ['# XGBoost baseline vs graph methods (test = reported, validation = decision fold)\n']
    for K in s6.KS:
        fd = data[K]['folds']['test']
        lines.append(f"\n## K={K} (test: {fd['N']} rows, {fd['S']} patients, seeds {', '.join(map(str, seeds))})\n")
        lines.append(s6.md_table(['method', 'test macro-F1 mean', 'SD', 'validation macro-F1 mean'],
                                 [[m, r['macro_f1_mean'], r['macro_f1_sd'],
                                   next(v['macro_f1_mean'] for v in summary
                                        if v['K'] == K and v['fold'] == 'validation' and v['method'] == m)]
                                  for m in METHODS for r in summary
                                  if r['K'] == K and r['fold'] == 'test' and r['method'] == m]))
        rows_md = []
        for r in intervals:
            if r['K'] != K or r['fold'] != 'test':
                continue
            po, tl = r['patient_only_ci95'], r['two_level_ci95']
            bf6 = r.get('bonferroni_m6'); bf9 = r.get('bonferroni_m9')
            rows_md.append([f"{r['a']} - {r['b']}", f"{r['delta']:+.4f}", f'[{po[0]:+.4f}, {po[1]:+.4f}]',
                            f'[{tl[0]:+.4f}, {tl[1]:+.4f}]', f"{r['two_level_p_delta_gt_0']:.3f}",
                            f'[{bf6[0]:+.4f}, {bf6[1]:+.4f}]' if bf6 else '-',
                            f'[{bf9[0]:+.4f}, {bf9[1]:+.4f}]' if bf9 else '-'])
        lines.append('\n' + s6.md_table(['pair (a - b)', 'delta', 'patient-only 95%', 'two-level 95%',
                                         'P(d>0) two-level', 'Bonferroni m=6', 'Bonferroni m=9'], rows_md))
    (out / 'xgboost_compare.md').write_text(''.join(lines))
    print(''.join(lines))


if __name__ == '__main__':
    main()
