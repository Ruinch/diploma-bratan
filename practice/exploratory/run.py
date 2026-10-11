"""Complete an explicitly preliminary comparison without bypassing human-release gates."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.metrics import f1_score

from practice.research.comparison import CLASSES, Comparison, request_text
from practice.research.measures import (paired_cluster_bootstrap, probability_metrics,
                                       referral_metrics, risk_at_coverage, risk_curve, temperature_scale)

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def read_rows(path: Path) -> list[dict]:
    # JSONL uses LF/CRLF separators. Unicode U+2028/U+0085 inside a JSON string
    # must not be treated as record delimiters by str.splitlines().
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def code_hashes() -> dict:
    names = ['practice/exploratory/run.py', 'practice/exploratory/prepare.py', 'practice/exploratory/control.py',
             'practice/research/comparison.py', 'practice/research/bayesian_softmax.py', 'practice/research/measures.py']
    return {name: sha(ROOT / name) for name in names}


def frozen_inputs(data_dir: Path) -> tuple[dict, dict]:
    roles = {role: read_rows(data_dir / f'{role}.jsonl') for role in ('fit', 'selection', 'calibration', 'holdout_inputs')}
    seen_inputs, seen_ids, seen_groups = {}, {}, {}
    for role, rows in roles.items():
        if not rows:
            raise ValueError(f'Empty exploratory role: {role}')
        local = set()
        for row in rows:
            request_text(row)
            visible = (row['method'].upper(), row['url'], row['body'])
            if visible in local:
                raise ValueError(f'Duplicate visible request in {role}')
            local.add(visible)
            for seen, key in ((seen_inputs, visible), (seen_ids, row['request_id']),
                              (seen_groups, row['split_component_id'])):
                earlier = seen.setdefault(key, role)
                if earlier != role:
                    raise ValueError(f'Cross-role duplicate/group: {earlier} -> {role}')
            if role == 'holdout_inputs' and 'label' in row:
                raise ValueError('Holdout inputs must not contain target labels')
        if role != 'holdout_inputs' and {row['label'] for row in rows} != set(CLASSES):
            raise ValueError(f'All five classes are needed in {role}; do not fabricate missing labels')
    files = {name: sha(data_dir / name) for name in ('fit.jsonl', 'selection.jsonl', 'calibration.jsonl',
                                                   'holdout_inputs.jsonl', 'holdout_labels.jsonl', 'prepare_report.json')}
    return roles, files


def fit(data_dir: Path, out: Path) -> None:
    roles, files = frozen_inputs(data_dir)
    protocol = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
    prepared = json.loads((data_dir / 'prepare_report.json').read_text(encoding='utf-8'))
    if prepared['protocol_sha256'] != sha(HERE / 'protocol.json') or prepared['preparation_code_sha256'] != sha(HERE / 'prepare.py'):
        raise ValueError('Preparation does not match the frozen exploratory protocol/code')
    if protocol['independent_human_reviewers'] != 0 or protocol['blocking_enabled'] is not False:
        raise ValueError('This runner is only for explicitly preliminary source-label evidence')
    if out.exists():
        raise FileExistsError('Use a new run directory; preserve this run')
    out.mkdir(parents=True)
    save(out / 'data_lock.json', {'data_dir': str(data_dir.resolve()), 'file_sha256': files,
                                 'protocol_sha256': sha(HERE / 'protocol.json'), 'code_sha256': code_hashes(),
                                 'independent_human_review_count': 0, 'fresh_sealed_final': False,
                                 'role_counts': {key: len(value) for key, value in roles.items()}})
    artifacts, selection, timings = {}, {}, {}
    for seed, mc_seed in zip((17, 42, 73), (907, 1907, 2907)):
        start = perf_counter()
        print(f'Fitting matched three-model comparison, seed {seed}', flush=True)
        model = Comparison(seed=seed, mc_seed=mc_seed).fit(roles['fit'], roles['selection'], roles['calibration'])
        path = out / f'model_seed_{seed}.joblib'
        joblib.dump(model, path, compress=3)
        artifacts[str(seed)] = {'path': path.name, 'sha256': sha(path), 'bytes': path.stat().st_size}
        selection[str(seed)] = model.selection_
        timings[str(seed)] = perf_counter() - start
        print(f'Seed {seed} saved ({timings[str(seed)]:.1f} seconds)', flush=True)
    save(out / 'model_lock.json', {'status': 'source_label_exploratory_fit_complete', 'artifacts': artifacts,
        'data_lock_sha256': sha(out / 'data_lock.json'), 'selection': selection, 'fit_seconds': timings,
        'protocol_sha256': sha(HERE / 'protocol.json'), 'code_sha256': code_hashes(),
        'scientific_scope': 'Retrospective source-label experiment; no independent project ground truth or fresh final.',
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'sklearn': sklearn.__version__, 'os': platform.platform(), 'processor': platform.processor(),
            'logical_cpu_count': os.cpu_count(), 'threads': {key: os.environ.get(key) for key in
                ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}},
        'blocking_enabled': False, 'primary_demonstration_seed': 17})


def summarized_metrics(model, rows, raw, mi) -> dict:
    y = np.array([row['label'] for row in rows])
    report = {}
    for name, probability in raw.items():
        predicted = model.classes_[probability.argmax(axis=1)]
        calibrated = temperature_scale(probability, model.temperatures[name])
        report[name] = {'raw': probability_metrics(y, probability, model.classes_),
                        'calibrated': probability_metrics(y, calibrated, model.classes_), 'referral': {}}
        for variant, probs in (('raw', probability), ('calibrated', calibrated)):
            report[name]['referral']['max_probability_' + variant] = referral_metrics(
                y, predicted, 1 - probs.max(axis=1), model.thresholds[name + ':max_probability_' + variant])
    bayes = model.classes_[raw['bayesian'].argmax(axis=1)]
    report['bayesian']['referral']['mutual_information'] = referral_metrics(
        y, bayes, mi, model.thresholds['bayesian:mutual_information'])
    return report


def evaluate(out: Path, lab: Path, atrdf: Path | None, wcp: Path | None, resume_report=False) -> None:
    lock = json.loads((out / 'model_lock.json').read_text(encoding='utf-8'))
    data_lock = json.loads((out / 'data_lock.json').read_text(encoding='utf-8'))
    if sha(out / 'data_lock.json') != lock['data_lock_sha256']:
        raise ValueError('Data lock changed after fitting')
    current_code = code_hashes()
    if current_code != lock['code_sha256']:
        repair = json.loads((out / 'reporting_repair.json').read_text(encoding='utf-8')) if resume_report else {}
        changed = [name for name in current_code if current_code[name] != lock['code_sha256'].get(name)]
        if (changed != ['practice/exploratory/run.py']
                or sha(out / 'frozen_training_runner.py') != lock['code_sha256']['practice/exploratory/run.py']
                or repair.get('reporting_runner_sha256') != current_code['practice/exploratory/run.py']
                or repair.get('saved_predictions_sha256') != sha(out / 'holdout_predictions.jsonl')):
            raise ValueError('Scientific code changed, or reporting repair does not preserve frozen training/predictions')
    if sha(HERE / 'protocol.json') != lock['protocol_sha256']:
        raise ValueError('Protocol changed after fitting')
    data_dir = Path(data_lock['data_dir'])
    for name, expected in data_lock['file_sha256'].items():
        if sha(data_dir / name) != expected:
            raise ValueError(f'Changed role/evidence file after fitting: {name}')
    rows = read_rows(data_dir / 'holdout_inputs.jsonl')
    # Historical source labels were previously inspected. This ordering is useful
    # reproducibility discipline, not a claim of a fresh independently sealed test.
    models, predictions = {}, {}
    if resume_report:
        if not (out / 'evaluation_started.json').exists() or (out / 'results.json').exists():
            raise ValueError('Only an interrupted report with preserved predictions can resume')
        saved = read_rows(out / 'holdout_predictions.jsonl')
        for seed, ref in lock['artifacts'].items():
            artifact = out / ref['path']
            if sha(artifact) != ref['sha256']:
                raise ValueError('Model artifact hash mismatch')
            model = models[seed] = joblib.load(artifact)
            seed_rows = [row for row in saved if row['seed'] == seed]
            indexed = {row['request_id']: row for row in seed_rows}
            if len(indexed) != len(seed_rows) or set(indexed) != {row['request_id'] for row in rows}:
                raise ValueError('Interrupted predictions do not cover every frozen input')
            ordered = [indexed[row['request_id']] for row in rows]
            if any(row['class_order'] != model.classes_.tolist() for row in ordered):
                raise ValueError('Interrupted predictions have a different class order')
            raw = {name: np.array([row['probability'][name] for row in ordered])
                   for name in ('strong', 'deterministic', 'bayesian')}
            mi = np.array([row['mutual_information'] for row in ordered])
            if (not np.isfinite(mi).all() or np.any(mi < 0)
                    or any(not np.isfinite(prob).all() or np.any(prob < 0)
                           or not np.allclose(prob.sum(axis=1), 1) for prob in raw.values())):
                raise ValueError('Interrupted probabilities are invalid')
            predictions[seed] = raw, mi
    else:
        with (out / 'evaluation_started.json').open('x', encoding='utf-8') as handle:
            json.dump({'status': 'started_once_retrospective', 'fresh_final': False}, handle)
        with (out / 'holdout_predictions.jsonl').open('x', encoding='utf-8') as handle:
            for seed, ref in lock['artifacts'].items():
                artifact = out / ref['path']
                if sha(artifact) != ref['sha256']:
                    raise ValueError('Model artifact hash mismatch')
                model = models[seed] = joblib.load(artifact)
                raw, mi = predictions[seed] = model.predict(rows)
                for i, row in enumerate(rows):
                    handle.write(json.dumps({'request_id': row['request_id'], 'seed': seed,
                        'class_order': model.classes_.tolist(), 'probability': {key: value[i].tolist() for key, value in raw.items()},
                        'mutual_information': float(mi[i])}) + '\n')
    labels_rows = read_rows(data_dir / 'holdout_labels.jsonl')
    labels = {row['request_id']: row['label'] for row in labels_rows}
    if len(labels) != len(labels_rows) or set(labels) != {row['request_id'] for row in rows}:
        raise ValueError('Holdout label ids do not match unique inputs')
    labeled = [{**row, 'label': labels[row['request_id']]} for row in rows]
    y = np.array([row['label'] for row in labeled])
    groups = np.array([row['split_component_id'] for row in labeled])
    fit_rows = read_rows(data_dir / 'fit.jsonl')
    lab_rows = read_rows(lab)
    lab_labeled = [{key: row[key] for key in ('method', 'url', 'body', 'request_id')} |
                   {'label': row['generator_intent'], 'app': row['app']} for row in lab_rows]
    unique_lab = {tuple(row[key] for key in ('method', 'url', 'body')): row for row in lab_labeled}
    lab_labeled = list(unique_lab.values())
    fit_keys = {tuple(row[k] for k in ('method', 'url', 'body')) for row in fit_rows}
    report = {'status': 'completed_source_label_exploratory_comparison', 'independent_human_review_count': 0,
        'fresh_final': False, 'blocking_enabled': False, 'source_support': dict(Counter(y)),
        'reporting_repair_preserved_predictions': bool(resume_report),
        'heuristic_holdout_components': len(set(groups)), 'seed_results': {},
        'lab_probe': {'scope': 'Previously inspected four-app generator-intent/oracle-labelled stress probe; not a fresh final.',
                      'unique_requests': len(lab_labeled), 'sha256': sha(lab),
                      'exact_overlap_fit': sum(tuple(row[k] for k in ('method', 'url', 'body')) in fit_keys for row in lab_labeled)},
        'limitations': ['Source labels have not received independent project annotation.',
            'XSS and OS-command/path classes have source-exclusive support; source shortcuts may inflate pooled results.',
            'Near-copy groups are heuristic, not manually confirmed independent families or collection processes.',
            'Small XSS role support and previously inspected external probes limit transfer claims.',
            'Referral workload is not demonstrated correction by a human.']}
    from .control import evaluate_source_controls
    atrdf_rows = read_rows(atrdf) if atrdf else []
    wcp_rows = [{**row, 'label': 'normal'} for row in read_rows(wcp)] if wcp else []
    if wcp_rows:
        report['wcp_normal_stress'] = {'count': len(wcp_rows), 'sha256': sha(wcp),
            'scope': 'Publisher-assumed legitimate browser visits from seven collections (2024); one collection process, no independent human ground truth; not multiclass transfer.'}
    if atrdf:
        report['atrdf_probe_file_sha256'] = sha(atrdf)
    for seed, model in models.items():
        raw, mi = predictions[seed]
        metrics = summarized_metrics(model, labeled, raw, mi)
        bayes_prediction = model.classes_[raw['bayesian'].argmax(axis=1)]
        error = bayes_prediction != y
        max_score = 1 - raw['bayesian'].max(axis=1)
        seed_report = {'models': metrics, 'paired_heuristic_group_bootstrap': {},
                       'source_controls': evaluate_source_controls(model, fit_rows, labeled)}
        if len(set(groups)) >= 2:
            seed_report['paired_heuristic_group_bootstrap']['bayes_minus_map_macro_f1'] = paired_cluster_bootstrap(
                groups, model.classes_[raw['deterministic'].argmax(axis=1)], bayes_prediction,
                lambda ids, pred: f1_score(y[ids], pred[ids], labels=model.classes_, average='macro', zero_division=0))
            seed_report['paired_heuristic_group_bootstrap']['mi_minus_same_bayes_max_aurc'] = paired_cluster_bootstrap(
                groups, max_score, mi, lambda ids, score: float(np.mean(risk_curve(error[ids], score[ids])[1])))
            seed_report['paired_heuristic_group_bootstrap']['mi_minus_same_bayes_max_risk_at_coverage_08'] = paired_cluster_bootstrap(
                groups, max_score, mi, lambda ids, score: risk_at_coverage(error[ids], score[ids], .8))
        seed_report['bootstrap_scope'] = 'Conditional retrospective intervals over heuristic components; not verified generator/application independence.'
        lab_raw, lab_mi = model.predict(lab_labeled)
        seed_report['four_app_probe'] = {'models': summarized_metrics(model, lab_labeled, lab_raw, lab_mi), 'by_app': {}}
        for app in sorted({row['app'] for row in lab_labeled}):
            ids = np.array([i for i, row in enumerate(lab_labeled) if row['app'] == app])
            app_rows = [lab_labeled[i] for i in ids]
            seed_report['four_app_probe']['by_app'][app] = summarized_metrics(
                model, app_rows, {key: p[ids] for key, p in lab_raw.items()}, lab_mi[ids])
        if atrdf_rows:
            known = [row for row in atrdf_rows if row['label'] in CLASSES]
            unknown = [row for row in atrdf_rows if row['label'] == 'log_forging']
            if known:
                kp, km = model.predict(known)
                seed_report['historical_atrdf_known_probe'] = summarized_metrics(model, known, kp, km)
            if known and unknown:
                seed_report['historical_atrdf_withheld_log_forging'] = model.evaluate_novelty(known, unknown)
                seed_report['historical_atrdf_withheld_log_forging']['scope'] = 'Retrospective previously opened ATRDF probe; class absent from training, one generator/template; not prospective zero-day evidence.'
        if wcp_rows:
            wp, wm = model.predict(wcp_rows)
            normal_metrics = summarized_metrics(model, wcp_rows, wp, wm)
            seed_report['wcp_normal_stress'] = {'models': normal_metrics,
                'multiclass_macro_f1_interpretation': 'Not applicable as multiclass transfer: every source label is normal.'}
        report['seed_results'][seed] = seed_report
        print(f'Evaluated seed {seed}; holdout Bayesian macro-F1={metrics["bayesian"]["raw"]["macro_f1"]:.4f}', flush=True)
    save(out / 'results.json', report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    trainer = commands.add_parser('fit')
    trainer.add_argument('--data-dir', type=Path, required=True)
    trainer.add_argument('--out', type=Path, required=True)
    evaluator = commands.add_parser('evaluate')
    evaluator.add_argument('--run', type=Path, required=True)
    evaluator.add_argument('--lab', type=Path, default=ROOT / 'practice/derived/lab/oracle_records.jsonl')
    evaluator.add_argument('--atrdf', type=Path)
    evaluator.add_argument('--wcp', type=Path)
    evaluator.add_argument('--resume-report', action='store_true', help='Complete an interrupted report from hash-pinned predictions; never refit or overwrite a completed report')
    args = parser.parse_args()
    if args.command == 'fit':
        fit(args.data_dir, args.out)
    else:
        evaluate(args.run, args.lab, args.atrdf, args.wcp, args.resume_report)


if __name__ == '__main__':
    main()
