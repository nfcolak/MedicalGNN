"""Flat (tabular) view of the clinical decision-point graphs for the XGBoost baseline.

The baseline sees the same information as the graph methods, minus the graph structure:
every node of the 60-minute cut-off graph is read, and nothing outside the graph is added.

* Token identities are `core.tensorize.node_token` (kind, token and unit for value-bearing
  nodes), and the kept vocabulary is `core.tensorize.Vocabulary.fit` with the same minimum
  count (20) on TRAIN graphs only, exactly as the graph preprocessing. Rarer tokens are
  counted per node kind instead of getting their own columns.
* Context: patient age and index-visit acuity (raw numbers), gender, race and arrival
  transport as one-hot columns whose categories come from TRAIN patients only.
* Complaints: one presence column per kept complaint token.
* Laboratory results and vitals (value-bearing nodes): per kept identity the number of
  results, first/last/min/max value (ordered by `time_hours`), counts of low and high
  threshold levels, the last level (-1 low, 0 normal, +1 high), and the time and
  availability of the last result. Numbers stay raw: trees do not need scaling.
* Knowledge nodes (knowledge layer incl. threshold states): one count column per kept token.
* Earlier-visit diagnoses: per kept token presence, prior encounters and hours since last seen
  (from the `has_prior_diagnosis` edge payload).
* Node counts per kind.

Absent entries are missing values for XGBoost (sparse CSR). Identifiers, raw coverage
fields and targets are never feature columns. Fitting reads TRAIN records only.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

from core import NODE_KINDS
from core.tensorize import (CONTEXT_CATEGORICAL, CONTEXT_NUMERIC, Vocabulary, category_value,
                            context_number, finite_number, node_token)

FEATURE_VERSION = 'xgb_flat_v1'
TOKEN_MIN_COUNT = 20   # = core.train --token-min-count default used by every final run
VALUE_KINDS = ('measurement', 'vital')
LEVEL_CODE = {'low': -1.0, 'normal': 0.0, 'high': 1.0}
VALUE_STATS = ('n', 'first', 'last', 'min', 'max', 'n_low', 'n_high', 'last_level',
               'last_time_hours', 'last_available_hours')
DX_STATS = ('present', 'prior_encounters', 'last_seen_hours')
UNK_KINDS = ('complaint', 'value', 'knowledge', 'diagnosis')


def flatten_graph(graph):
    """Compact per-visit record of one graph (raw numbers, no fitted state)."""
    nodes = graph['nodes']
    by_id = {n['id']: n for n in nodes}
    rec = {'kind_counts': Counter(n['kind'] for n in nodes),
           'tokens': Counter(node_token(n) for n in nodes),
           'context_numeric': {}, 'context_categorical': {},
           'complaint': set(), 'knowledge': Counter(),
           'values': defaultdict(list), 'diagnosis': {}}
    for n in nodes:
        kind = n['kind']
        for field in CONTEXT_NUMERIC:
            value = finite_number(context_number(n, field))
            if value is not None:
                rec['context_numeric'][field] = value
        if kind == 'patient':
            for field in CONTEXT_CATEGORICAL:
                rec['context_categorical'][field] = category_value(n.get(field))
        elif kind == 'complaint':
            rec['complaint'].add(node_token(n))
        elif kind == 'knowledge':
            rec['knowledge'][node_token(n)] += 1
        elif kind in VALUE_KINDS:
            rec['values'][node_token(n)].append((
                finite_number(n.get('time_hours')), finite_number(n.get('value')),
                n.get('level'), finite_number(n.get('available_hours'))))
        elif kind == 'diagnosis':
            rec['diagnosis'].setdefault(node_token(n), {'prior_encounters': None,
                                                        'last_seen_hours': None})
    for e in graph['edges']:
        if e['relation'] != 'has_prior_diagnosis':
            continue
        entry = rec['diagnosis'].get(node_token(by_id[e['target']]))
        if entry is None:
            continue
        prior, seen = finite_number(e.get('prior_encounters')), finite_number(e.get('last_seen_hours'))
        if prior is not None:
            entry['prior_encounters'] = max(prior, entry['prior_encounters'] or 0.0)
        if seen is not None:
            entry['last_seen_hours'] = (seen if entry['last_seen_hours'] is None
                                        else min(seen, entry['last_seen_hours']))
    rec['values'] = dict(rec['values'])
    return rec


def value_stats(observations):
    """The VALUE_STATS of one identity's results, ordered by time (untimed results last)."""
    obs = sorted(observations, key=lambda o: (o[0] is None, o[0] if o[0] is not None else 0.0))
    values = [o[1] for o in obs if o[1] is not None]
    levels = [o[2] for o in obs if o[2] in LEVEL_CODE]
    last = obs[-1]
    stats = {'n': float(len(obs)),
             'n_low': float(sum(1 for lv in levels if lv == 'low')),
             'n_high': float(sum(1 for lv in levels if lv == 'high'))}
    if values:
        stats.update(first=values[0], last=values[-1], min=min(values), max=max(values))
    if levels:
        stats['last_level'] = LEVEL_CODE[levels[-1]]
    if last[0] is not None:
        stats['last_time_hours'] = last[0]
    if last[3] is not None:
        stats['last_available_hours'] = last[3]
    return stats


class Featurizer:
    """TRAIN-fitted column layout; `transform` returns float32 CSR (absent = missing)."""

    def __init__(self, state):
        if state.get('feature_version') != FEATURE_VERSION:
            raise ValueError('Incompatible XGBoost feature state')
        self.state = state
        self.columns = state['columns']
        self.index = {c: i for i, c in enumerate(self.columns)}
        self.vocab = set(state['vocabulary'])

    @classmethod
    def fit(cls, train_records, token_min_count=TOKEN_MIN_COUNT):
        if not train_records:
            raise ValueError('No TRAIN records to fit the feature layout on')
        tokens = Counter()
        for rec in train_records:
            tokens.update(rec['tokens'])
        vocab = Vocabulary.fit(tokens, token_min_count)
        kept = set(vocab.tokens)
        categories = {f: set() for f in CONTEXT_CATEGORICAL}
        complaint, knowledge, values, dx = set(), set(), set(), set()
        for rec in train_records:
            for f, v in rec['context_categorical'].items():
                if v is not None:
                    categories[f].add(v)
            complaint.update(t for t in rec['complaint'] if t in kept)
            knowledge.update(t for t in rec['knowledge'] if t in kept)
            values.update(t for t in rec['values'] if t in kept)
            dx.update(t for t in rec['diagnosis'] if t in kept)
        categories = {f: sorted(v) for f, v in categories.items()}
        columns = [f'ctx.{f}' for f in CONTEXT_NUMERIC]
        for f in CONTEXT_CATEGORICAL:
            columns += [f'ctx.{f}=<unknown>'] + [f'ctx.{f}={v}' for v in categories[f]]
        columns += [f'count.{k}' for k in NODE_KINDS] + [f'unk.{k}' for k in UNK_KINDS]
        columns += [f'cc|{t}' for t in sorted(complaint)]
        columns += [f'kn|{t}' for t in sorted(knowledge)]
        columns += [f'val|{t}|{s}' for t in sorted(values) for s in VALUE_STATS]
        columns += [f'dx|{t}|{s}' for t in sorted(dx) for s in DX_STATS]
        return cls({'feature_version': FEATURE_VERSION, 'token_min_count': token_min_count,
                    'vocabulary': vocab.tokens, 'context_categories': categories,
                    'columns': columns, 'fit_rows': len(train_records)})

    def _row(self, rec):
        cells, unk = {}, Counter()
        for f, v in rec['context_numeric'].items():
            cells[f'ctx.{f}'] = v
        for f in CONTEXT_CATEGORICAL:
            v = rec['context_categorical'].get(f)
            if v is None:
                continue   # missing category stays missing
            name = f'ctx.{f}={v}'
            cells[name if name in self.index else f'ctx.{f}=<unknown>'] = 1.0
        for k, c in rec['kind_counts'].items():
            cells[f'count.{k}'] = float(c)
        for t in rec['complaint']:
            if f'cc|{t}' in self.index:
                cells[f'cc|{t}'] = 1.0
            else:
                unk['complaint'] += 1
        for t, c in rec['knowledge'].items():
            if f'kn|{t}' in self.index:
                cells[f'kn|{t}'] = float(c)
            else:
                unk['knowledge'] += c
        for t, obs in rec['values'].items():
            if f'val|{t}|n' not in self.index:
                unk['value'] += len(obs)
                continue
            for s, v in value_stats(obs).items():
                cells[f'val|{t}|{s}'] = v
        for t, entry in rec['diagnosis'].items():
            if f'dx|{t}|present' not in self.index:
                unk['diagnosis'] += 1
                continue
            cells[f'dx|{t}|present'] = 1.0
            for s in ('prior_encounters', 'last_seen_hours'):
                if entry[s] is not None:
                    cells[f'dx|{t}|{s}'] = entry[s]
        for k, c in unk.items():
            cells[f'unk.{k}'] = float(c)
        return {self.index[c]: v for c, v in cells.items()
                if c in self.index and v is not None and math.isfinite(v)}

    def transform(self, records):
        indptr, indices, data = [0], [], []
        for rec in records:
            row = self._row(rec)
            cols = sorted(row)
            indices.extend(cols)
            data.extend(row[c] for c in cols)
            indptr.append(len(indices))
        return sp.csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int64),
                              np.asarray(indptr, dtype=np.int64)),
                             shape=(len(records), len(self.columns)))
