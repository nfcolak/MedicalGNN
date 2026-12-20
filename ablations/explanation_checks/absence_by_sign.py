"""Absence-term check split by the sign of the largest absence entry (CEI-GNN, after the test results).

The stored absence check (`extra_controls.py`, `absence_controls`) switches off the largest absence entry of the
predicted class by absolute value and compares the drop of the predicted-class probability p_c with the mean drop of
up to 20 random absence terms. Both quantities are signed, so positive and negative entries cancel in the mean. This
script splits the visits by the sign of the largest entry and asks whether p_c moves in the direction of that sign:
falls when a positive entry is switched off, rises when a negative one is.

Input: the per-visit records of the full extra-controls run (CEI-GNN, seeds 1234, 2025, 7, 500 test patients per K;
not part of the repository because they hold individual-level data). Nothing is rerun and no model is loaded.
Patients are weighted equally (mean over a patient's visit-runs of all seeds first); 95% percentile intervals from a
patient bootstrap with 2,000 resamples (random seed 20261219).

Run from the repository root:
    env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 -m ablations.explanation_checks.absence_by_sign \
        --runs comparison/standardized/extra_controls_full_20261210 --out ablations/explanation_checks/results
"""
import argparse
import json
from pathlib import Path

import numpy as np

KS = (10, 20, 30)
SEEDS = (1234, 2025, 7)
RESAMPLES = 2000


def patient_means(values, patients):
    groups = {}
    for v, p in zip(values, patients):
        groups.setdefault(p, []).append(v)
    return np.array([np.mean(g) for g in groups.values()])


def bootstrap(per_patient, rng):
    picks = rng.integers(0, len(per_patient), size=(RESAMPLES, len(per_patient)))
    return [float(x) for x in np.percentile(per_patient[picks].mean(1), [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='comparison/standardized/extra_controls_full_20261210')
    ap.add_argument('--out', default='ablations/explanation_checks/results')
    args = ap.parse_args()
    rng = np.random.default_rng(20261219)
    result, md = {}, [
        '# Absence check split by the sign of the largest entry (CEI-GNN)', '',
        'Share of visits in which switching off the largest absence entry moves the predicted-class probability in the '
        'direction of its sign (positive entry: p_c falls; negative entry: p_c rises). Patients weighted equally, 95% '
        'patient-bootstrap intervals (2,000 resamples), seeds 1234, 2025, 7 pooled. Analysis made after the test '
        'results were known. Produced by `python3 -m ablations.explanation_checks.absence_by_sign`.', '',
        '| K | largest entry | visit-runs (patients) | expected direction [95% CI] | per seed | mean signed drop of p_c '
        '| mean absolute drop |', '|---|---|---|---|---|---|---|']
    for K in KS:
        rows = []
        for s in SEEDS:
            for line in (Path(args.runs) / f'top{K}' / f'cei_mp2_seed{s}' / 'visits.jsonl').open():
                r = json.loads(line)
                a = r['absence']
                if a['entries_by_magnitude'] and a['drop_top'] is not None:
                    rows.append((s, r['patient_index'], a['entries_by_magnitude'][0], a['drop_top']))
        data = np.array(rows, dtype=float)
        result[K] = {}
        for sign, name, verb in ((1, 'positive', 'falls'), (-1, 'negative', 'rises')):
            c = data[np.sign(data[:, 2]) == sign]
            hit = (c[:, 3] * sign) > 0
            share = patient_means(hit.astype(float), c[:, 1])
            drop = patient_means(c[:, 3], c[:, 1])
            per_seed = [float(hit[c[:, 0] == s].mean()) for s in SEEDS]
            lo, hi = bootstrap(share, rng)
            result[K][name] = {'visit_runs': int(len(c)), 'patients': int(len(share)),
                               'expected_direction_share': float(share.mean()), 'ci95': [lo, hi],
                               'per_seed_visit_share': dict(zip(map(str, SEEDS), per_seed)),
                               'mean_signed_drop': float(drop.mean()), 'mean_abs_drop': float(np.abs(c[:, 3]).mean())}
            md.append(f'| {K} | {name} (p_c {verb}) | {len(c):,} ({len(share)}) | {100 * share.mean():.1f}% '
                      f'[{100 * lo:.1f}, {100 * hi:.1f}] | ' + ' / '.join(f'{100 * v:.1f}%' for v in per_seed)
                      + f' | {drop.mean():+.4f} | {np.abs(c[:, 3]).mean():.4f} |')
    md += ['', 'What this supports: the sign of the largest absence entry agrees with the direction of the effect of '
           'switching it off. It does not show that absence terms matter for the prediction (the effects are small) '
           'or that the largest entry is the most influential term. Switching a gate off also removes the term\'s '
           'share of the class-wise denominator, so it is not a pure removal of one entry.']
    out = Path(args.out)
    (out / 'absence_by_sign.json').write_text(json.dumps(result, indent=1) + '\n')
    (out / 'absence_by_sign.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
