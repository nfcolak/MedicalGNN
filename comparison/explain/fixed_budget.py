"""Deletion at fixed budgets: the ledger against GSAT's attention, and the two same-model comparisons.

Reads the stored `matched_budget` block of `results/explain_final/fair_report/k<K>/fair_report.json`, metric
`plus_minus_random` (drop of the predicted-class probability when the k top-ranked evidence nodes are deleted, minus
the drop for k random nodes; patients weighted equally, 95% patient-bootstrap interval, seeds fixed), k = 1, 2, 3, 5,
10. The per-visit records of the final explanation runs are not part of the repository, so no paired interval per
budget can be computed: an explanation is called higher only where the two stored intervals do not overlap (checked
in both directions, 15 cells per comparison). Comparison made after the test results were known.

Run from the repository root:
    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m comparison.explain.fixed_budget [--out results/explain_final/fixed_budget]
"""
import argparse
import json
from pathlib import Path

KS = (10, 20, 30)
BUDGETS = (1, 2, 3, 5, 10)
COMPARISONS = (
    ('ledger_vs_gsat_attention', 'Ledger (CEI-GNN) vs GSAT attention (across models)',
     ('cei_mp2', 'builtin'), ('gsat', 'builtin')),
    ('ledger_vs_ig_on_cei', 'Ledger vs Integrated Gradients on CEI-GNN (same model)',
     ('cei_mp2', 'builtin'), ('cei_mp2', 'IntegratedGradExplainer')),
    ('ig_on_gsat_vs_gsat_attention', 'Integrated Gradients on GSAT vs GSAT attention (same model)',
     ('gsat', 'IntegratedGradExplainer'), ('gsat', 'builtin')),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/explain_final/fixed_budget')
    out = Path(ap.parse_args().out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty; choose a new path')
    stored = {K: json.loads(Path(f'results/explain_final/fair_report/k{K}/fair_report.json').read_text())
              ['matched_budget'] for K in KS}

    def get(K, method, source, k):
        return stored[K][f'top{K}/{method}|{source}|k{k}']['plus_minus_random']

    result = {}
    md = ['# Deletion at fixed budgets (k = 1, 2, 3, 5, 10)', '',
          'Deletion minus random deletion of the same size, patients weighted equally, stored 95% patient-bootstrap '
          'intervals (seeds fixed). "Higher" only where the two intervals do not overlap. Comparison made after the '
          'test results were known. Produced by `python3 -m comparison.explain.fixed_budget` from '
          '`fair_report/k*/fair_report.json`.']
    for key, title, first, second in COMPARISONS:
        cells, counts = [], {'first higher': 0, 'second higher': 0, 'overlap': 0, 'first mean higher': 0}
        md += ['', f'## {title}', '', '| K | k | first | second | difference | verdict |', '|---|---|---|---|---|---|']
        for K in KS:
            for k in BUDGETS:
                a, b = get(K, *first, k), get(K, *second, k)
                v = ('first higher' if a['ci'][0] > b['ci'][1] else
                     'second higher' if b['ci'][0] > a['ci'][1] else 'overlap')
                counts[v] += 1
                counts['first mean higher'] += a['mean'] > b['mean']
                cells.append({'K': K, 'k': k, 'first': a, 'second': b, 'verdict': v})
                md.append(f"| {K} | {k} | {a['mean']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] | "
                          f"{b['mean']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] | {a['mean'] - b['mean']:+.3f} | {v} |")
        md.append(f"\nFirst higher (no overlap): {counts['first higher']} of 15 cells; second higher: "
                  f"{counts['second higher']}; first has the higher mean in {counts['first mean higher']} of 15.")
        result[key] = {'title': title, 'counts': counts, 'cells': cells}
    out.mkdir(parents=True)
    (out / 'fixed_budget.json').write_text(json.dumps(result, indent=1) + '\n')
    (out / 'fixed_budget.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
