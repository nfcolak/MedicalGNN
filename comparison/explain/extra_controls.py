"""Post-hoc faithfulness controls on the frozen fair_v10t test cohort."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import torch
from scipy.stats import spearmanr

from comparison.explain.summarize import source_metrics
from core import NODE_KINDS
from core.explain import fidelity_v2 as fv2, runner
from core.paths import REPO_ROOT
from core.schema import sha256

STD = REPO_ROOT / "comparison/standardized"
RUNS = STD / "clinical_runs_fair_v10t_20261011"
METHODS = ("cei_mp2", "gsat", "protgnn")
SEEDS = (1234, 2025, 7)
VISITS = {10: 634, 20: 672, 30: 671}
WEIGHTS = {"complaint": 4, "vital": 3, "measurement": 2, "diagnosis": 1}
HEADLINE = "deletion_mean_change_vs_random"
SAMPLE_SEED = 1234
BOOTSTRAPS = 2000


def local_input(recorded):
    """Relocate only the I/O path. The runner still checks every recorded digest."""
    suffix = Path(recorded).parts
    start = suffix.index("event_inputs")
    path = (STD / Path(*suffix[start:])).resolve()
    if not path.is_relative_to(STD):
        raise ValueError("input outside the local data directory")
    return str(path)


def bind_local_paths(binding):
    binding = dict(binding)
    for key in ("artifact", "targets_path"):
        binding[key] = local_input(binding[key])
    # The final runs were trained on the graph built before a provenance-label rename; the rebuilt local
    # graph therefore fails the recorded digest. EXTRA_CONTROLS_ARTIFACT points at that trained artifact
    # folder (as analysis/trained_artifact.py would write it); the runner still checks every recorded sha256.
    trained = os.environ.get("EXTRA_CONTROLS_ARTIFACT")
    if trained:
        binding["artifact"] = str(Path(trained).resolve())
    if binding["method"] == "cei_gnn_mp2":
        config = dict(binding["method_config"])
        options = dict(config["effective_settings"])
        if options["v3_state"] != config["v3_state_path"]:
            raise ValueError("inconsistent recorded CEI state path")
        path = local_input(options["v3_state"])
        if sha256(path) != config["v3_state_sha256"]:
            raise ValueError("CEI state digest mismatch")
        options["v3_state"] = config["v3_state_path"] = path
        config["effective_settings"] = options
        binding["method_config"] = config
    return binding


@torch.no_grad()
def absence_controls(wrapper, batch, x, target, seed):
    # The private copy is already checked against the original adapter. A zero
    # gate removes the item's vote AND its share of the class-wise denominator.
    adapter = wrapper.adapter
    parts = adapter.forward_continuous(adapter.continuous_inputs(batch), batch.edge_index,
                                       batch, return_parts=True)
    slots = parts["absence_items"][1]
    entries = parts["absence_contributions"][:, target].cpu().numpy()
    reference = wrapper(x, batch.edge_index)[0]
    baseline = reference.softmax(0)[target]
    gates = wrapper.inner.network.absence_gate

    def turn_off(indices):
        saved = gates[indices].clone()
        try:
            gates[indices] = -torch.inf
            logits = wrapper(x, batch.edge_index)[0]
            return float(baseline - logits.softmax(0)[target]), float(reference[target] - logits[target])
        finally:
            gates[indices] = saved

    order = np.argsort(-np.abs(entries), kind="stable")
    result = {"count": len(entries), "entries_by_magnitude": entries[order].tolist(),
              "drop_top": None, "drop_random": None, "drop_all": 0., "spearman": None}
    if len(entries):
        drops, logit_changes = np.array([turn_off(slot.reshape(1)) for slot in slots]).T
        rng = np.random.default_rng(seed)
        random_items = rng.choice(len(entries), min(20, len(entries)), replace=False)
        changes = np.abs(logit_changes)
        result.update(drop_top=float(drops[order[0]]), drop_random=float(drops[random_items].mean()),
                      drop_all=turn_off(slots)[0])
        if np.ptp(np.abs(entries)) > 0 and np.ptp(changes) > 0:
            result["spearman"] = float(spearmanr(np.abs(entries), changes)[0])
    return result


@torch.no_grad()
def visit_controls(wrapper, records, data, method):
    batch = runner._single_graph_batch(data)
    x = wrapper.set_context(batch)
    if not wrapper.verify(x, batch.edge_index)[0]:
        raise ValueError("wrapper verification failed")
    target = int(wrapper(x, batch.edge_index).argmax(-1).item())
    scorer = records.scorer(wrapper.deletion_forward, data)
    seed = runner._stable_seed(SAMPLE_SEED, str(data.sample_id))
    eligible = fv2.removable_node_mask(scorer.node_type).cpu().numpy()
    weights = np.array([WEIGHTS.get(kind, 0) for kind in NODE_KINDS])
    rule = weights[scorer.node_type.cpu().numpy()]
    if not np.array_equal(rule > 0, eligible):
        raise ValueError("node kinds differ from the deletion contract")
    vectors = {"node_kind_rule": rule}
    sign_vectors = {}
    row = {}
    if method == "cei_mp2":
        vectors["builtin"] = wrapper.builtin_node_importance(x, batch.edge_index, target_class=target)
        signed = np.asarray(wrapper.builtin_detail(target)["signed_node_contributions"])
        sign_vectors = {"pos": np.maximum(signed, 0), "neg": np.maximum(-signed, 0)}
        row["absence"] = absence_controls(wrapper, batch, x, target, seed)
        row["sign"] = []

    supported = {}
    ks = set()
    for name, vector in vectors.items():
        row[name] = None
        support = fv2.eligible_support(scorer.node_type, vector)
        if support:
            n = int(eligible.sum())
            supported[name] = vector
            ks.update(fv2.curve_ks(n, support, fv2.CURVE_POINTS))
            ks.add(min(fv2.resolve_k(n), support))
    budgets = {side: min(5, fv2.eligible_support(scorer.node_type, vector))
               for side, vector in sign_vectors.items()}
    sign_ks = range(1, max(budgets.values(), default=0) + 1)
    ks.update(sign_ks)
    if not ks:
        return row
    reference = fv2.random_reference(scorer, target, sorted(ks), repeats=fv2.RANDOM_REPEATS, seed=seed)
    for name, vector in supported.items():
        metrics = runner._source_metrics(scorer, vector, target, curve_points=fv2.CURVE_POINTS,
                                         tie_draws=fv2.TIE_DRAWS, seed=seed, reference=reference)
        row[name] = {HEADLINE: source_metrics(metrics)[HEADLINE]}
    for k in sign_ks:
        point = {"k": k, "drop_rand": float(reference.deletion[k].mean())}
        for side, vector in sign_vectors.items():
            point["drop_" + side] = (fv2.fidelity_plus_v2(scorer, vector, target, k,
                                     tie_draws=fv2.TIE_DRAWS, seed=seed)["prob"]
                                     if k <= budgets[side] else None)
        row["sign"].append(point)
    return row


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def safe_failure(exc):
    # Exception messages can contain raw identifiers or patient features.
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    reason = f"{type(exc).__name__} in {Path(frame.filename).name}/{frame.name} line {frame.lineno}"
    if str(exc).startswith("the artifact's graphs.jsonl sha256 differs"):
        reason += " (frozen graph digest mismatch)"
    return reason


def measure(folder, run, k, method, seed, cap, identity):
    started = time.perf_counter()
    bundle = runner.load_run_bundle(run, "test")
    binding = bind_local_paths(bundle.binding)
    expected_method = "cei_gnn_mp2" if method == "cei_mp2" else method
    if (binding["protocol"] != "fair_v10t" or binding["protocol_overrides"] or
            (binding["method"], binding["seed"], binding["top_k_labels"]) != (expected_method, seed, k)):
        raise ValueError("run identity differs from fixed protocol")
    splits = runner.rebuild_split(binding, "test")
    model, adapter = runner.build_model(binding, bundle.state_dict)
    replay = runner.replay_check(model, splits, binding, is_method_adapter=adapter, fold="test",
                                 stored_npz=run / "test.npz")
    sample = runner.select_explained_subjects(splits["test"], sample_patients=500, sample_seed=SAMPLE_SEED)
    if len(sample) != VISITS[k] or len({d.subject for d in sample}) != 500:
        raise ValueError("paper cohort size differs")
    subjects = sample if cap is None else sample[:cap]
    records = splits.visit_records(d.sample_id for d in subjects)
    wrapper = runner.build_wrapper(binding, model)
    # Ordinals are assigned before scoring, including visits that later fail.
    patients = {}
    errors = Counter()
    headlines = defaultdict(lambda: defaultdict(list))
    coverage = Counter()
    explained = 0
    setup_seconds = time.perf_counter() - started
    with (folder / "visits.jsonl").open("x") as handle:
        for index, data in enumerate(subjects):
            patient = patients.setdefault(str(data.subject), len(patients))
            try:
                result = visit_controls(wrapper, records, data, method)
                line = json.dumps(dict(result, visit_index=index, patient_index=patient), allow_nan=False)
            except Exception as exc:
                errors[safe_failure(exc)] += 1
                continue
            handle.write(line + "\n")
            explained += 1
            for source in ("builtin", "node_kind_rule"):
                if result.get(source) is not None:
                    headlines[source][patient].append(result[source][HEADLINE])
            if "sign" in result:
                coverage["sign_visits"] += 1
                coverage["sign_budget_rows"] += len(result["sign"])
                coverage["absence_visits"] += 1
                coverage["absence_items"] += result["absence"]["count"]
    manifest = dict(identity, replay_verified=True, replay_mode=replay["mode"],
                    sample_patients=500, sample_seed=SAMPLE_SEED, sample_visits=len(sample),
                    selected_visits=len(subjects), selected_patients=len(patients),
                    cohort_digest=runner._canonical_sha256([(str(d.sample_id), str(d.subject)) for d in subjects]),
                    kept_label_indices=binding["kept_label_indices"],
                    explained_count=explained, failures=sum(errors.values()), failure_counts=dict(errors),
                    patient_equal_headlines={key: float(np.mean([np.mean(v) for v in values.values()]))
                                             for key, values in headlines.items()},
                    output_counts=dict(coverage),
                    node_kind_mapping={kind: i for i, kind in enumerate(NODE_KINDS)},
                    rule_weights=WEIGHTS, curve_points=fv2.CURVE_POINTS, random_draws=fv2.RANDOM_REPEATS,
                    tie_draws=fv2.TIE_DRAWS, setup_seconds=setup_seconds,
                    seconds=time.perf_counter() - started, visits_sha256=sha256(folder / "visits.jsonl"))
    write_json(folder / "run_manifest.json", manifest)
    return manifest


def run_one(job):
    runs, out, k, method, seed, cap, resume, head, code = job
    name = f"top{k}/{method}_seed{seed}"
    folder = out / name
    identity = dict(run=name, k=k, method=method, seed=seed, fold="test", protocol="fair_v10t",
                    max_subjects=cap, git_head=head, module_sha256=code)
    try:
        if folder.exists():
            if resume:
                manifest = json.loads((folder / "run_manifest.json").read_text())
                if (all(manifest.get(key) == value for key, value in identity.items())
                        and manifest["replay_verified"] and manifest["failures"] == 0
                        and manifest["explained_count"] == manifest["selected_visits"]
                        and sha256(folder / "visits.jsonl") == manifest["visits_sha256"]):
                    return name, "already finished", True
            raise FileExistsError("existing run folder is incomplete or incompatible")
        folder.parent.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=folder.parent) as staging:
            stage = Path(staging) / "run"
            stage.mkdir()
            with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
                m = measure(stage, runs / name, k, method, seed, cap, identity)
            stage.rename(folder)
        return name, (f"replay {m['replay_mode']}, {m['explained_count']} explained, "
                      f"{m['failures']} failed, {m['seconds']:.1f} seconds"), m["failures"] == 0
    except Exception as exc:
        return name, safe_failure(exc), False


def visit_metrics(row):
    rule = row["node_kind_rule"]
    rule = rule[HEADLINE] if rule else None
    values = {"rule_minus_random": rule}
    if "builtin" not in row:
        return values
    builtin = row["builtin"]
    builtin = builtin[HEADLINE] if builtin else None
    values.update(builtin_minus_random=builtin,
                  ledger_minus_rule=builtin - rule if builtin is not None and rule is not None else None)
    for side, direction in (("pos", 1), ("neg", -1)):
        values[f"{side}_top1_expected_direction"] = None
        for k in range(1, 6):
            values[f"drop_{side}_minus_random_k{k}"] = None
        for point in row["sign"]:
            drop = point["drop_" + side]
            if drop is not None:
                values[f"drop_{side}_minus_random_k{point['k']}"] = drop - point["drop_rand"]
                if point["k"] == 1:
                    values[f"{side}_top1_expected_direction"] = float(direction * drop > 0)
    absence = row["absence"]
    for key in ("count", "drop_top", "drop_random", "drop_all", "spearman"):
        values["absence_" + key] = absence[key]
    entries = np.asarray(absence["entries_by_magnitude"])
    values["absence_mean_abs_entry"] = float(np.abs(entries).mean()) if entries.size else None
    values["absence_top_minus_random"] = (absence["drop_top"] - absence["drop_random"]
                                          if entries.size else None)
    return values


def summarize_group(manifests):
    first = manifests[0][1]
    metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    patient_count = first["selected_patients"]
    for folder, m in manifests:
        if (m["cohort_digest"] != first["cohort_digest"] or m["selected_patients"] != patient_count
                or m["kept_label_indices"] != first["kept_label_indices"]
                or m["module_sha256"] != first["module_sha256"]):
            raise ValueError("cohort, classes or analysis implementation differ across seeds")
        if (not m["replay_verified"] or m["failures"] or m["selected_visits"] != m["explained_count"]
                or sha256(folder / "visits.jsonl") != m["visits_sha256"]):
            raise ValueError("incomplete or changed run")
        with (folder / "visits.jsonl").open() as handle:
            count = 0
            for count, line in enumerate(handle, 1):
                row = json.loads(line)
                patient = row["patient_index"]
                if row["visit_index"] != count - 1 or not 0 <= patient < patient_count:
                    raise ValueError("invalid visit or patient ordinal")
                for key, value in visit_metrics(row).items():
                    by_patient = metrics[key][m["seed"]]
                    if value is not None:
                        by_patient[patient].append(value)
            if count != m["explained_count"]:
                raise ValueError("visit count differs from manifest")

    seeds = sorted(m["seed"] for _, m in manifests)
    if seeds != sorted(SEEDS):
        raise ValueError("a three-seed summary requires all three fixed seeds")
    rng = np.random.default_rng(SAMPLE_SEED)
    draws = rng.integers(patient_count, size=(BOOTSTRAPS, patient_count))
    weights = np.stack([np.bincount(draw, minlength=patient_count) for draw in draws])
    estimates = {}
    for key, by_seed in metrics.items():
        cells = np.zeros((patient_count, len(seeds)))
        present = np.zeros_like(cells)
        nvisits = []
        for col, seed in enumerate(seeds):
            by_patient = by_seed[seed]
            nvisits.append(sum(map(len, by_patient.values())))
            for patient, values in by_patient.items():
                cells[patient, col] = np.mean(values)
                present[patient, col] = 1
        n = present.sum(axis=0)
        seed_means = [float(cells[:, i].sum() / size) if size else None for i, size in enumerate(n)]
        entry = dict(seed_means=seed_means, eligible_visits=nvisits, eligible_patients=n.astype(int).tolist(),
                     mean=None, seed_sd=None, patient_bootstrap_ci95=None, valid_draws=0)
        if n.min() > 0:
            denom = weights @ present
            valid = (denom > 0).all(axis=1)
            draws_used = ((weights[valid] @ cells) / denom[valid]).mean(axis=1)
            entry.update(mean=float(np.mean(seed_means)), seed_sd=float(np.std(seed_means, ddof=1)),
                         valid_draws=int(valid.sum()))
            if draws_used.size:
                entry["patient_bootstrap_ci95"] = np.percentile(draws_used, [2.5, 97.5]).tolist()
        estimates[key] = entry
    return dict(k=first["k"], method=first["method"], seeds=seeds, kept_label_indices=first["kept_label_indices"],
                selected_patients=patient_count, selected_visits=first["selected_visits"], metrics=estimates)


def summarize(source, out):
    groups = defaultdict(list)
    for path in sorted(source.glob("top*/*/run_manifest.json")):
        m = json.loads(path.read_text())
        if m["max_subjects"] is not None or m["fold"] != "test" or m["protocol"] != "fair_v10t":
            raise ValueError("summary requires full fair_v10t runs on test")
        groups[(m["method"], m["k"])].append((path.parent, m))
    if not groups:
        raise ValueError("no finished runs to summarize")
    results = [summarize_group(group) for group in groups.values()]
    payload = dict(protocol="fair_v10t", fold="test", post_hoc=True, bootstrap_draws=BOOTSTRAPS,
                   bootstrap_seed=SAMPLE_SEED, groups=results)
    lines = ["# Extra faithfulness controls", "",
             "These post-hoc robustness checks were motivated after the test results were seen. "
             "Visits are averaged within patient before taking each fixed seed's mean. "
             "The 95% percentile intervals resample patients jointly across the three seeds, "
             "preserving within-visit contrasts. Undefined metrics are omitted from their own denominators.", ""]
    for group in results:
        lines.extend([f"## {group['method']} at K = {group['k']}", "",
                      f"Test fold, {group['selected_patients']} patients, {group['selected_visits']} visits. "
                      f"Seeds {group['seeds']}. Kept class indices {group['kept_label_indices']}.", "",
                      "| Metric | Mean | Seed SD | Patient 95% CI | Eligible visits per seed |",
                      "|---|---:|---:|---:|---|"])
        for name, v in group["metrics"].items():
            ci = v["patient_bootstrap_ci95"]
            mean = "—" if v["mean"] is None else f"{v['mean']:.5f}"
            sd = "—" if v["seed_sd"] is None else f"{v['seed_sd']:.5f}"
            interval = "—" if ci is None else f"[{ci[0]:.5f}, {ci[1]:.5f}]"
            lines.append(f"| {name} | {mean} | {sd} | {interval} | {v['eligible_visits']} |")
        lines.append("")
    new_output(out, False)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        write_json(stage / "summary.json", payload)
        (stage / "summary.md").write_text("\n".join(lines))
        for path in stage.iterdir():
            os.link(path, out / path.name)


def output_path(path):
    path = path.resolve()
    if path.parent != STD or not path.name.startswith("extra_controls_"):
        raise ValueError("output must be a new extra_controls_* directory under comparison/standardized")
    return path


def new_output(path, resume):
    path.mkdir(parents=True, exist_ok=True)
    if not resume and any(path.iterdir()):
        raise FileExistsError("output directory must be new or empty")


def select(text, choices):
    if text is None:
        return tuple(choices)
    lookup = {str(choice): choice for choice in choices}
    parts = text.split(",")
    if any(item not in lookup for item in parts) or len(set(parts)) != len(parts):
        raise ValueError("invalid or duplicate matrix selection")
    return tuple(lookup[item] for item in parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key in ("plan", "smoke-run", "full-run"):
        mode.add_argument("--" + key, action="store_true")
    mode.add_argument("--summarize", type=Path)
    parser.add_argument("--summary-out", type=Path)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path)
    for key in ("ks", "methods", "seeds"):
        parser.add_argument("--" + key)
    parser.add_argument("--max-subjects", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        if not args.summary_out:
            parser.error("--summarize requires --summary-out")
        summarize(output_path(args.summarize), output_path(args.summary_out))
        return 0
    if not args.out or args.summary_out or args.jobs < 1:
        parser.error("run modes require --out and a positive --jobs value")
    if args.max_subjects is not None and (not args.smoke_run or not 1 <= args.max_subjects <= 20):
        parser.error("--max-subjects is a smoke-only visit cap from 1 to 20")
    out = output_path(args.out)
    runs = args.runs.resolve()
    if runs != RUNS:
        parser.error("--runs must identify the frozen fair_v10t run root")
    ks = select(args.ks, VISITS if not args.smoke_run else (20,))
    methods = select(args.methods, METHODS if not args.smoke_run else METHODS[:2])
    seeds = select(args.seeds, SEEDS if not args.smoke_run else (1234,))
    matrix = list(itertools.product(ks, methods, seeds))
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError("output directory must be new or empty")
    if args.plan:
        for k, method, seed in matrix:
            print(f"top{k}/{method}_seed{seed}")
        print(f"{len(matrix)} planned runs")
        return 0
    cap = (args.max_subjects or 20) if args.smoke_run else None
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    code = sha256(Path(__file__))
    new_output(out, args.resume)
    jobs = [(runs, out, *cell, cap, args.resume, head, code) for cell in matrix]
    ok = True

    def collect(results):
        nonlocal ok
        for name, status, passed in results:
            print(f"{name}  {status}", flush=True)
            ok &= passed

    if args.jobs == 1:
        collect(map(run_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as pool:
            collect(pool.map(run_one, jobs))
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        sys.exit(safe_failure(error))
