"""XGBoost baseline under fair_v10t: build features, tune on dev, final K x seed runs with one test read.

Same task as the graph methods: graph `clinical_graph_L4_plus60_v5c_20261009` (60-minute cut-off),
targets `targets_primary_v4_v5plus60_v5_test_20261011`, canonical patient split, top-K TRAIN labels,
sqrt-inverse class weights, seeds 1234/2025/7. Features: `comparison.xgb_baseline.features`.

Steps (each real step needs the user's approval and `--execute`; without it nothing is decoded or trained):
    python3 -m comparison.xgb_baseline.run plan                  counts and paths only (no graph decoding)
    python3 -m comparison.xgb_baseline.run build --execute       decode TRAIN+VALIDATION graphs, fit the feature layout
                                                                 on TRAIN per setting, save sparse matrices
    python3 -m comparison.xgb_baseline.run hpo --execute         Optuna TPE, 12 trials, seed 2026, trial 0 = defaults
    python3 -m comparison.xgb_baseline.run final --execute       K x seed runs, round selection on validation,
                                                                 test decoded and scored once per run

Tuning mirrors comparison/final/hpo.py: K=17, the 10k TRAIN sample (seed 1234) with its patient-disjoint
5,000-row dev split; validation and test are never read. Objective = best mean dev macro-F1 over 5 consecutive
checkpoints (a checkpoint every 10 rounds), the analogue of the graph HPO's mean over epochs 16-20.
Final runs mirror core.train fair_v10t: train = every TRAIN row of the K classes, the boosting round is selected
on validation macro-F1 (checkpoint every 10 rounds, first maximum wins), the test fold is decoded only in `final`
and scored exactly once at the selected round. Tuned values are the same for every K, as for the graph methods.
Outputs (git-ignored): comparison/standardized/clinical_runs_xgboost_<date>/ and hpo_xgboost_<date>/.
Run from the repo root with `env -u PYTHONPATH /usr/bin/python3`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from core.contracts import (VISIT_MEMBERSHIP_FILENAME, code_source_hashes, iter_graphs_with_membership,
                            sample_ids_sha256, validate_artifact_manifest, verify_graph_file,
                            verify_target_binding, verify_visit_membership_file)
from core.schema import sha256
from data.s5_filter_split.selection import resolve_train_dev_ids, select_top_labels

from .features import FEATURE_VERSION, Featurizer, flatten_graph

REPO = Path(__file__).resolve().parents[2]
DATE = '20261217'
GRAPH = 'clinical_graph_L4_plus60_v5c_20261009'
TARGETS = 'targets_primary_v4_v5plus60_v5_test_20261011/targets.csv'
CANONICAL = 'comparison/canonical_split.json'
PROTOCOL = 'fair_v10t'
FINAL_KS = (10, 20, 30)
SEEDS = (1234, 2025, 7)
HPO = dict(k=17, train_limit=10000, dev_limit=5000, sample_seed=1234, seed=1234, trials=12, sampler_seed=2026,
           startup_trials=5)
CHECK_EVERY = 10          # rounds between checkpoints (one checkpoint ~ one graph-method epoch)
MAX_ROUNDS = 2000
PATIENCE_CHECKS = 30      # stop after 30 checkpoints (300 rounds) without a new best macro-F1
PLATEAU_CHECKS = 5
HPO_THREADS = 16
FINAL_WORKERS, FINAL_THREADS = 3, 6
DEFAULT_PARAMS = dict(eta=0.1, max_depth=6, min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8,
                      reg_lambda=1.0)
FIXED_PARAMS = dict(objective='multi:softprob', tree_method='hist', max_bin=256, eval_metric='mlogloss')


class Paths:
    def __init__(self, root, date):
        std = Path(root) / 'comparison/standardized'
        self.graph = std / 'event_inputs' / GRAPH
        self.targets = std / 'event_inputs' / TARGETS
        self.runs = std / f'clinical_runs_xgboost_{date}'
        self.features = self.runs / 'features'
        self.hpo = std / f'hpo_xgboost_{date}'


# ---------------------------------------------------------------- task definition (no graph decoding)

def load_task(P):
    """Verified artifact + targets; returns (manifest, labels, all targets, target binding sha)."""
    from core.train import NUM_CLASSES, load_targets
    manifest = json.loads((P.graph / 'manifest.json').read_text())
    validate_artifact_manifest(manifest)
    labels = json.loads((REPO / CANONICAL).read_text())['classes']
    if len(labels) != NUM_CLASSES:
        raise ValueError('Canonical class order has an unexpected length')
    binding_sha = verify_target_binding(manifest, P.targets, labels)
    policy = json.loads((P.targets.parent / 'binding_manifest.json').read_text()).get('label_policy_version')
    if policy not in ('primary_dx_v3', 'primary_dx_v4'):
        raise ValueError(f'{PROTOCOL} needs primary_dx_v3/v4 targets, got {policy!r}')
    return manifest, labels, load_targets(P.targets), binding_sha


def settings(targets):
    """name -> dict(k, kept, targets (K-filtered, remapped), ids per fold). Mirrors core.train."""
    out = {}
    for k in (HPO['k'],) + FINAL_KS:
        filtered, kept, dropped = select_top_labels(targets, k)
        if k == HPO['k']:
            train, dev = resolve_train_dev_ids(filtered, HPO['train_limit'], HPO['dev_limit'], HPO['sample_seed'])
            folds = {'train': train, 'dev': set(dev)}
            name = f'hpo_k{k}'
        else:
            train, _ = resolve_train_dev_ids(filtered, None, None, None)
            folds = {'train': train, 'validation': {s for s, e in filtered.items() if e[1] == 'validation'}}
            name = f'k{k}'
        out[name] = dict(k=k, kept=kept, dropped=dropped, targets=filtered, folds=folds)
    widest = set(out[f'k{max(FINAL_KS)}']['kept'])
    for name, s in out.items():
        if not set(s['kept']) <= widest:
            raise ValueError(f'{name} classes are not a subset of the K={max(FINAL_KS)} classes')
    return out


def test_ids(setting):
    return {s for s, e in setting['targets'].items() if e[1] == 'test'}


# ---------------------------------------------------------------- graph decoding

def decode(P, wanted):
    """Flat records (graph-file order) for `wanted` sample ids; other lines are not JSON-decoded."""
    rows = {}
    for graph, _ in iter_graphs_with_membership(P.graph / 'graphs.jsonl', P.graph / VISIT_MEMBERSHIP_FILENAME,
                                                wanted_ids=wanted):
        rows[graph['sample_id']] = flatten_graph(graph)
    missing = set(wanted) - set(rows)
    if missing:
        raise ValueError(f'{len(missing)} labelled rows are absent from the artifact')
    return rows


def save_fold(folder, fold, X, setting, ids):
    y = np.array([setting['targets'][s][0] for s in ids], dtype=np.int64)
    subjects = np.array([setting['targets'][s][2] for s in ids])
    sp.save_npz(folder / f'{fold}_X.npz', X, compressed=True)
    np.savez_compressed(folder / f'{fold}_meta.npz', y=y, subjects=subjects, sample_ids=np.array(ids))


def load_fold(folder, fold):
    meta = np.load(folder / f'{fold}_meta.npz')
    return sp.load_npz(folder / f'{fold}_X.npz').tocsr(), meta['y'], meta['subjects'], meta['sample_ids']


def build(P, manifest, task, binding_sha):
    if P.features.exists():
        raise FileExistsError(f'{P.features} exists; choose a new --date')
    t0 = time.time()
    verify_graph_file(P.graph, manifest)
    verify_visit_membership_file(P.graph, manifest)
    wanted = set().union(*(ids for s in task.values() for ids in s['folds'].values()))
    print(f'decoding {len(wanted)} TRAIN/VALIDATION graphs (test fold not read)', flush=True)
    rows = decode(P, wanted)
    order = list(rows)   # graph-file order, as core.train
    print(f'decoded in {time.time() - t0:.0f}s', flush=True)
    P.features.mkdir(parents=True, mode=0o700)
    summary = {}
    for name, s in task.items():
        folder = P.features / name
        folder.mkdir()
        train_ids = [i for i in order if i in s['folds']['train']]
        feat = Featurizer.fit([rows[i] for i in train_ids])
        (folder / 'featurizer.json').write_text(json.dumps(feat.state) + '\n')
        counts = {}
        for fold, ids in s['folds'].items():
            ids = [i for i in order if i in ids]
            X = feat.transform([rows[i] for i in ids])
            save_fold(folder, fold, X, s, ids)
            counts[fold] = {'rows': len(ids), 'nonzero_per_row': round(X.nnz / max(1, len(ids)), 1),
                            'sample_ids_sha256': sample_ids_sha256(ids)}
        summary[name] = {'k': s['k'], 'columns': len(feat.columns), 'folds': counts}
        print(name, json.dumps(summary[name]), flush=True)
    (P.features / 'build.json').write_text(json.dumps({
        'feature_version': FEATURE_VERSION, 'graphs_sha256': manifest['graphs_sha256'],
        'target_binding_sha256': binding_sha, 'settings': summary, 'seconds': round(time.time() - t0, 1),
        'source_code': code_source_hashes()}, indent=1, sort_keys=True) + '\n')


# ---------------------------------------------------------------- training

def class_weight_vector(y, k):
    from core.train import class_weights
    return class_weights(y, 'sqrt_inverse', k)


def fit_select(params, Xtr, ytr, Xsel, ysel, k, seed, threads):
    """Boost up to MAX_ROUNDS; macro-F1 on the selection fold every CHECK_EVERY rounds.

    Returns (booster, history, best) where best = first checkpoint with the maximum macro-F1.
    """
    import xgboost as xgb
    from core.train import metrics
    w = class_weight_vector(ytr, k)[ytr]
    dtr = xgb.DMatrix(Xtr, label=ytr, weight=w, missing=np.nan)
    dsel = xgb.DMatrix(Xsel, missing=np.nan)
    full = dict(FIXED_PARAMS, **params, num_class=k, seed=seed, nthread=threads)
    state = {'history': [], 'best': None, 'since': 0}

    class Checkpoints(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            rounds = epoch + 1
            if rounds % CHECK_EVERY:
                return False
            proba = model.predict(dsel, iteration_range=(0, rounds))
            m = metrics(ysel, proba, k)
            state['history'].append({'round': rounds, 'macro_f1': m['macro_f1'], 'accuracy': m['accuracy']})
            if state['best'] is None or m['macro_f1'] > state['best']['metrics']['macro_f1']:
                state['best'], state['since'] = {'round': rounds, 'metrics': m, 'proba': proba}, 0
            else:
                state['since'] += 1
            return state['since'] >= PATIENCE_CHECKS   # True stops boosting

    booster = xgb.train(full, dtr, num_boost_round=MAX_ROUNDS, callbacks=[Checkpoints()], verbose_eval=False)
    if state['best'] is None:
        raise RuntimeError('No checkpoint was scored')
    return booster, state['history'], state['best']


def plateau(history):
    f = [h['macro_f1'] for h in history]
    if len(f) < PLATEAU_CHECKS:
        return float(np.mean(f))
    return max(float(np.mean(f[i:i + PLATEAU_CHECKS])) for i in range(len(f) - PLATEAU_CHECKS + 1))


def space(trial):
    return dict(eta=trial.suggest_float('eta', 0.02, 0.3, log=True),
                max_depth=trial.suggest_int('max_depth', 3, 10),
                min_child_weight=trial.suggest_float('min_child_weight', 1.0, 20.0, log=True),
                subsample=trial.suggest_float('subsample', 0.5, 1.0),
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
                reg_lambda=trial.suggest_float('reg_lambda', 0.1, 20.0, log=True))


def hpo(P, n_trials):
    import optuna
    folder = P.features / f"hpo_k{HPO['k']}"
    if not (folder / 'dev_X.npz').exists():
        raise FileNotFoundError(f'{folder}: run `build --execute` first')
    Xtr, ytr, _, _ = load_fold(folder, 'train')
    Xdev, ydev, _, _ = load_fold(folder, 'dev')
    P.hpo.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        t0 = time.time()
        _, history, best = fit_select(space(trial), Xtr, ytr, Xdev, ydev, HPO['k'], HPO['seed'], HPO_THREADS)
        trial.set_user_attr('best_dev', best['metrics']['macro_f1'])
        trial.set_user_attr('best_round', best['round'])
        trial.set_user_attr('rounds_run', history[-1]['round'])
        trial.set_user_attr('minutes', round((time.time() - t0) / 60, 1))
        print(json.dumps({'trial': trial.number, **trial.params, **trial.user_attrs, 'plateau': plateau(history)}),
              flush=True)
        return plateau(history)

    study = optuna.create_study(study_name='hpo_xgboost', direction='maximize',
                                storage=f'sqlite:///{P.hpo}/study.db', load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=HPO['sampler_seed'],
                                                                   n_startup_trials=HPO['startup_trials']))
    if not study.trials:
        study.enqueue_trial(DEFAULT_PARAMS)
    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(0, n_trials - done))
    rows = [dict(n=t.number, state=t.state.name, plateau=t.value, **t.user_attrs, **t.params) for t in study.trials]
    (P.hpo / 'trials.json').write_text(json.dumps(rows, indent=1) + '\n')
    best, t0 = study.best_trial, study.trials[0]
    (P.hpo / 'best.json').write_text(json.dumps(dict(
        params=best.params, plateau=best.value, trial=best.number, **best.user_attrs,
        default_plateau=t0.value, default_best_dev=t0.user_attrs.get('best_dev'),
        finished_trials=len([t for t in study.trials if t.state.is_finished()]), setup=HPO,
        check_every=CHECK_EVERY, max_rounds=MAX_ROUNDS, patience_checks=PATIENCE_CHECKS,
        plateau_checks=PLATEAU_CHECKS), indent=1) + '\n')
    print('BEST', best.number, best.value, best.params, flush=True)


def final(P, manifest, task, labels, binding_sha, ks, seeds):
    import xgboost as xgb
    from core.train import metrics, patient_equal_metrics, per_class_table
    best_hpo = json.loads((P.hpo / 'best.json').read_text())
    if best_hpo.get('finished_trials') != HPO['trials']:
        raise ValueError(f"HPO finished {best_hpo.get('finished_trials')} trials, expected {HPO['trials']}")
    params = best_hpo['params']
    verify_graph_file(P.graph, manifest)
    verify_visit_membership_file(P.graph, manifest)
    jobs = [(k, seed) for k in sorted(ks, reverse=True) for seed in seeds]
    todo = [(k, s) for k, s in jobs if not (P.runs / f'top{k}' / f'xgboost_seed{s}' / 'result.json').exists()]
    if not todo:
        print('all runs exist', flush=True)
        return
    # The only place the test fold is decoded: once, after tuning, for the final runs.
    wanted = set().union(*(test_ids(task[f'k{k}']) for k, _ in todo))
    print(f'decoding {len(wanted)} TEST graphs for {len(todo)} final runs', flush=True)
    test_rows = decode(P, wanted)
    order = list(test_rows)
    sources = code_source_hashes()

    def one(job):
        k, seed = job
        s = task[f'k{k}']
        folder = P.features / f'k{k}'
        out = P.runs / f'top{k}' / f'xgboost_seed{seed}'
        if out.exists():
            out.rename(out.with_name(out.name + f'_failed_{int(time.time())}'))
        out.mkdir(parents=True, mode=0o700)
        t0 = time.time()
        feat = Featurizer(json.loads((folder / 'featurizer.json').read_text()))
        Xtr, ytr, _, tr_ids = load_fold(folder, 'train')
        Xva, yva, sva, va_ids = load_fold(folder, 'validation')
        wanted_test = test_ids(s)
        te_ids = [i for i in order if i in wanted_test]
        Xte = feat.transform([test_rows[i] for i in te_ids])
        yte = np.array([s['targets'][i][0] for i in te_ids], dtype=np.int64)
        ste = np.array([s['targets'][i][2] for i in te_ids])
        booster, history, best = fit_select(params, Xtr, ytr, Xva, yva, k, seed, FINAL_THREADS)
        proba_te = booster.predict(xgb.DMatrix(Xte, missing=np.nan), iteration_range=(0, best['round']))
        booster.save_model(out / 'model.ubj')
        for fold, proba, y, subj, ids in (('validation', best['proba'], yva, sva, va_ids),
                                          ('test', proba_te, yte, ste, np.array(te_ids))):
            np.savez_compressed(out / f'{fold}.npz', proba=proba, y=y, subjects=subj, sample_ids=ids)
        digest = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        lab = [labels[c] for c in s['kept']]
        binding = {
            'method': 'xgboost', 'protocol': PROTOCOL, 'protocol_overrides': [], 'top_k_labels': k,
            'num_classes': k, 'kept_label_indices': s['kept'], 'label_order': lab, 'dropped_rows': s['dropped'],
            'seed': seed, 'params': dict(FIXED_PARAMS, **params), 'hpo': str(P.hpo / 'best.json'),
            'check_every_rounds': CHECK_EVERY, 'max_rounds': MAX_ROUNDS, 'patience_checks': PATIENCE_CHECKS,
            'threads': FINAL_THREADS, 'weights': 'sqrt_inverse',
            'class_weight_values': [round(float(v), 6) for v in class_weight_vector(ytr, k)],
            'counts': {'train': int(len(ytr)), 'validation': int(len(yva)), 'test': int(len(yte))},
            'split_sample_ids_sha256': {'train': sample_ids_sha256(list(tr_ids)),
                                        'validation': sample_ids_sha256(list(va_ids)),
                                        'test': sample_ids_sha256(te_ids)},
            'feature_version': FEATURE_VERSION, 'feature_columns': len(feat.columns),
            'graphs_sha256': manifest['graphs_sha256'], 'target_binding_sha256': binding_sha,
            'targets_sha256': sha256(P.targets), 'xgboost': xgb.__version__, 'python': platform.python_version(),
            'source_code': sources, 'selection_fold': 'validation', 'test_evaluated': True,
            'selected_validation': {'round': best['round'], 'metric': 'macro_f1',
                                    'metric_value': best['metrics']['macro_f1'],
                                    'prediction_sha256': digest(best['proba'])},
            'selected_test': {'round': best['round'], 'prediction_sha256': digest(proba_te)},
        }
        (out / 'binding.json').write_text(json.dumps(binding, indent=2, sort_keys=True) + '\n')
        result = {
            'status': 'completed', 'binding': binding, 'selected_round': best['round'],
            'metrics': best['metrics'], 'per_class': per_class_table(yva, best['proba'], lab, k),
            'patient_equal': patient_equal_metrics(yva, best['proba'], sva, k),
            'test': {**metrics(yte, proba_te, k), 'n': int(len(yte))},
            'test_per_class': per_class_table(yte, proba_te, lab, k),
            'test_patient_equal': patient_equal_metrics(yte, proba_te, ste, k),
            'test_evaluations': 1, 'selection_fold': 'validation', 'history': history,
            'best_round_is_last': best['round'] == history[-1]['round'],
            'total_seconds': round(time.time() - t0, 1),
            'caveats': ['Validation reused for round selection; this is a selection score, not a held-out result.',
                        'Test fold scored exactly once at the validation-selected round.',
                        'Tabular baseline: same graph nodes flattened; graph structure (edges) not used except '
                        'the prior-diagnosis edge payload.'],
        }
        (out / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        line = (f"DONE top{k} seed{seed} round {best['round']} val {best['metrics']['macro_f1']:.4f} "
                f"test {result['test']['macro_f1']:.4f} {result['total_seconds'] / 60:.1f} min")
        with open(P.runs / 'progress.txt', 'a') as f:
            f.write(time.strftime('%F %T ') + line + '\n')
        print(line, flush=True)

    with ThreadPoolExecutor(FINAL_WORKERS) as ex:
        list(ex.map(one, todo))


# ---------------------------------------------------------------- plan

def plan(P, task):
    import xgboost as xgb
    print(f'xgboost {xgb.__version__}, python {platform.python_version()}, cpus {os.cpu_count()}')
    print(f'graph   {P.graph} ({"ok" if (P.graph / "graphs.jsonl").is_file() else "MISSING"})')
    print(f'targets {P.targets}')
    for name, s in task.items():
        folds = {f: len(ids) for f, ids in s['folds'].items()}
        folds['test (final only)' if name != f"hpo_k{HPO['k']}" else 'test'] = (
            len(test_ids(s)) if name != f"hpo_k{HPO['k']}" else 'never read')
        print(f"{name:8s} K={s['k']:2d} classes {len(s['kept'])} rows {folds}")
    print(f'features -> {P.features} ({"EXISTS" if P.features.exists() else "new"})')
    print(f"hpo      -> {P.hpo} ({'best.json present' if (P.hpo / 'best.json').exists() else 'not run'}); "
          f"{HPO['trials']} trials, TPE seed {HPO['sampler_seed']}, trial 0 = {DEFAULT_PARAMS}, {HPO_THREADS} threads")
    print(f'final    -> {P.runs}/top<K>/xgboost_seed<s>; K {FINAL_KS} x seeds {SEEDS}; '
          f'{FINAL_WORKERS} parallel x {FINAL_THREADS} threads')
    print(f'rounds: checkpoint every {CHECK_EVERY}, max {MAX_ROUNDS}, stop after {PATIENCE_CHECKS} checkpoints '
          'without gain; selection = first max macro-F1 (dev in HPO, validation in final)')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='comparison.xgb_baseline.run', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=('plan', 'build', 'hpo', 'final'))
    ap.add_argument('--execute', action='store_true', help='required for build/hpo/final (real data work)')
    ap.add_argument('--root', default=os.environ.get('MEDGNN_DATA_ROOT', str(REPO)))
    ap.add_argument('--date', default=DATE)
    ap.add_argument('--ks', default=','.join(map(str, FINAL_KS)))
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    a = ap.parse_args(argv)
    P = Paths(a.root, a.date)
    manifest, labels, targets, binding_sha = load_task(P)
    task = settings(targets)
    if a.step == 'plan' or not a.execute:
        plan(P, task)
        if a.step != 'plan':
            print(f'\n`{a.step}` not executed: add --execute (real data work, needs the user\'s approval)')
        return
    if a.step == 'build':
        build(P, manifest, task, binding_sha)
    elif a.step == 'hpo':
        hpo(P, HPO['trials'])
    else:
        ks = tuple(int(k) for k in a.ks.split(','))
        if not set(ks) <= set(FINAL_KS):
            sys.exit(f'--ks must be a subset of {FINAL_KS}')
        final(P, manifest, task, labels, binding_sha, ks, tuple(int(s) for s in a.seeds.split(',')))


if __name__ == '__main__':
    main()
