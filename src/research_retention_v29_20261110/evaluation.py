"""All fits, then all head calibrations/locks, then opened diagnostics only."""
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .data import role_data, input_text
from .training import training_state,fixed_odds15,classification
from src.research_mlp_v24_20261109 import metrics
from src.research_mlp_v24_20261109.modeling import load_network, mc_outputs

DRAWS = 64
BANK_SEED = 7151
CHUNK = 512


def predict_all(arm, seed, x, *, checked=None):
    """MC and deterministic dropout predictions use exactly the same checkpoint."""
    cfg = training_state()[0] if checked is None else checked
    plain = load_network(job_folder(arm, seed, 'plain') / 'network.npz', 0., seed)
    dropout = load_network(job_folder(arm, seed, 'dropout') / 'network.npz', .1, seed)
    if plain.weights[0].shape[0] != x.shape[1] or dropout.weights[0].shape[0] != x.shape[1]:
        raise ValueError('Wrong feature width')
    # Sparse matrices have ambiguous len(); all row counts below use shape.
    n = x.shape[0]
    output = {head+'_raw_p': np.empty((n, 5), np.float64) for head in HEADS}
    output.update(mc_draws=np.empty((DRAWS, n, 5), np.float64),
                  mi=np.empty(n, np.float64), predictive_entropy=np.empty(n, np.float64),
                  expected_entropy=np.empty(n, np.float64))
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        for start in range(0, n, CHUNK):
            stop = min(start+CHUNK, n)
            batch = x[start:stop]
            output['plain_raw_p'][start:stop] = plain.predict_proba(batch)
            output['dropout_det_raw_p'][start:stop] = dropout.predict_proba(batch)
            mc = mc_outputs(dropout, batch, DRAWS, BANK_SEED)
            output['dropout_mc64_raw_p'][start:stop] = mc['probability']
            output['mc_draws'][:, start:stop] = mc['draws']
            for key in ('mi', 'predictive_entropy', 'expected_entropy'):
                output[key][start:stop] = mc[key]
    return output


def calibrate_all():
    cfg, jobs = training_state()
    destinations = [RUN / 'CALIBRATION_COMPLETE.json', MODEL / 'LR_CALIBRATION.json']
    for arm in ARMS:
        for seed in SEEDS:
            destinations.extend(pair_folder(arm, seed) / name for name in ('CALIBRATION.json', 'MODEL_LOCK.json'))
    absent(destinations)
    if (RUN / 'EVALUATION_STARTED.json').exists():
        raise ValueError('No post-evaluation recalibration')
    x, y, _, _, binding = role_data('calibration')
    paired = {}
    for arm in ARMS:
        for seed in SEEDS:
            raw = predict_all(arm, seed, x, checked=cfg)
            heads = {head: metrics.calibrate(raw[head+'_raw_p'], y) for head in HEADS}
            folder = pair_folder(arm, seed)
            write(folder / 'CALIBRATION.json', {
                'schema': 'v29-calibration-1', 'created_utc': now(), 'arm': arm, 'seed': seed,
                'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
                'training_complete_sha256': sha(RUN / 'TRAINING_COMPLETE.json'),
                'calibration_cache': binding, 'heads': heads,
                'MC_definition': {'draws': DRAWS, 'bank_seed': BANK_SEED,
                                  'temperature_after_probability_mean': True,
                                  'mi_uses_uncalibrated_draws': True}})
            files = {'CALIBRATION.json': sha(folder / 'CALIBRATION.json')}
            for recipe in RECIPES:
                for name in ('network.npz', 'train_results.json'):
                    files[recipe+'/'+name] = sha(folder / recipe / name)
            write(folder / 'MODEL_LOCK.json', {
                'schema': 'v29-model-lock-1', 'arm': arm, 'seed': seed,
                'protocol_sha256': sha(RUN / 'PROTOCOL.json'), 'files': files,
                'dropout_det_and_mc_share_weights': True,
                'all_12_fits_completed_before_calibration': True})
            paired[arm+'/'+str(seed)] = {
                'calibration_sha256': sha(folder / 'CALIBRATION.json'),
                'model_lock_sha256': sha(folder / 'MODEL_LOCK.json')}
            del raw
            print('V29_CALIBRATED', arm, seed, flush=True)
    # The historical LR is contextual: it has no matched V29 data-distribution fit.
    reuse = read(RUN / 'REUSE.json')
    ref = ROOT / reuse['feature_reference_path']
    if sha(ref) != reuse['feature_reference_sha256']:
        raise ValueError('Frozen LR reference changed')
    lr = joblib.load(ref)['strong']
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        calibrated = metrics.calibrate(lr.predict_proba(x), y)
    write(MODEL / 'LR_CALIBRATION.json', {
        'calibration': calibrated, 'frozen_reference': True,
        'feature_reference_sha256': sha(ref), 'protocol_sha256': sha(RUN / 'PROTOCOL.json')})
    write(RUN / 'CALIBRATION_COMPLETE.json', {
        'schema': 'v29-calibration-complete-1', 'created_utc': now(),
        'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'training_complete_sha256': sha(RUN / 'TRAINING_COMPLETE.json'),
        'pairs': paired, 'LR_calibration_sha256': sha(MODEL / 'LR_CALIBRATION.json'),
        'all_models_locked_before_opened_diagnostics': True})


def calibration_state():
    cfg, _ = training_state()
    complete = read(RUN / 'CALIBRATION_COMPLETE.json')
    if complete['protocol_sha256'] != sha(RUN / 'PROTOCOL.json') or complete['training_complete_sha256'] != sha(RUN / 'TRAINING_COMPLETE.json'):
        raise ValueError('Calibration provenance mismatch')
    expected = {arm+'/'+str(seed) for arm in ARMS for seed in SEEDS}
    if set(complete['pairs']) != expected or not complete['all_models_locked_before_opened_diagnostics']:
        raise ValueError('All 6 paired calibrations must be locked')
    temperatures = {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = pair_folder(arm, seed)
            item = complete['pairs'][arm+'/'+str(seed)]
            if sha(folder / 'MODEL_LOCK.json') != item['model_lock_sha256'] or sha(folder / 'CALIBRATION.json') != item['calibration_sha256']:
                raise ValueError('Changed model/calibration lock')
            lock = read(folder / 'MODEL_LOCK.json')
            if lock['protocol_sha256'] != sha(RUN / 'PROTOCOL.json'):
                raise ValueError('Wrong model protocol')
            for name, digest in lock['files'].items():
                if sha(physical(folder / name)) != digest:
                    raise ValueError('Changed locked model artifact')
            cal = read(folder / 'CALIBRATION.json')
            temperatures[(arm, seed)] = {head: cal['heads'][head]['temperature'] for head in HEADS}
    if sha(MODEL / 'LR_CALIBRATION.json') != complete['LR_calibration_sha256']:
        raise ValueError('Changed LR calibration')
    return cfg, complete, temperatures


def _v25_role():
    """Now-opened V25 diagnostic only; quarantined labels never enter scoring."""
    directory = ROOT / 'data/releases/external_eval_v25_20261109/r1'
    manifest = read(directory / 'MANIFEST.json')
    for name in ('inputs.jsonl', 'labels.jsonl', 'units.jsonl'):
        if sha(directory / name) != manifest['files'][name]:
            raise ValueError('V25 release changed')
    def rows(name):
        with (directory/name).open(encoding='utf-8', newline='') as handle:
            return [json.loads(line) for line in handle if line.strip()]
    inputs, labels, units = [rows(name) for name in ('inputs.jsonl', 'labels.jsonl', 'units.jsonl')]
    by_id = {row['id']: row for row in inputs}
    unit_by_id = {row['id']: row for row in units}
    scored = [row for row in labels if row['label'] is not None]
    keys = [row['id'] for row in scored]
    if len(set(keys)) != len(keys) or len(keys) != 43:
        raise ValueError('Unexpected V25 scored identities')
    reuse = read(RUN / 'REUSE.json')
    ref = ROOT / reuse['feature_reference_path']
    if sha(ref) != reuse['feature_reference_sha256']:
        raise ValueError('Frozen transform changed')
    features = joblib.load(ref)['features']
    output = features.transform([input_text(by_id[key]) for key in keys])
    x = output[0] if isinstance(output, tuple) else output
    y = np.asarray([CLASSES.index(row['label']) for row in scored], np.int64)
    _, groups = np.unique([unit_by_id[key]['dependency_component'] for key in keys], return_inverse=True)
    return x, y, np.asarray(keys), groups, {
        'role': 'v25_opened', 'rows': len(y), 'manifest_sha256': sha(directory / 'MANIFEST.json'),
        'new_closed_test': False, 'labels_are_source_intent': True,
        'source_apps_seen_in_error_analysis_before_V29': True}


def _head_report(y, arrays, temperatures, ids):
    heads = {}
    for head in HEADS:
        raw = arrays[head+'_raw_p']
        calibrated = metrics.temperature(raw, temperatures[head])
        arrays[head+'_p'] = calibrated
        heads[head] = {'raw': metrics.basic(y, raw),
                       'calibrated': metrics.basic(y, calibrated),
                       'review80_MSP': metrics.review(y, raw, 1-raw.max(1), ids)}
        decision = fixed_odds15(raw)
        arrays[head+'_fixed_odds15_scores'] = decision
        heads[head]['fixed_odds15'] = classification(y,decision)
        heads[head]['fixed_odds15_scores_are_calibrated_probabilities'] = False
        heads[head]['review80_fixed_MSP'] = metrics.review(y,decision,1-raw.max(1),ids)
        if head == 'dropout_mc64':
            heads[head]['review80_MI'] = metrics.review(y, raw, arrays['mi'], ids)
            heads[head]['review80_fixed_MI'] = metrics.review(y,decision,arrays['mi'],ids)
    return heads


def evaluate_all(include_v25=True):
    cfg, complete, temperatures = calibration_state()
    roles = ('internal', 'external', 'v25_opened') if include_v25 else ('internal', 'external')
    directory = physical(RUN / 'evaluation')
    destinations = [RUN / 'EVALUATION_STARTED.json', RUN / 'EVALUATION_COMPLETE.json']
    for role in roles:
        for arm in ARMS:
            for seed in SEEDS:
                destinations.extend(directory / f'{role}_{arm}_seed{seed}.{ext}' for ext in ('npz', 'json'))
        destinations.extend(directory / f'{role}_LR.{ext}' for ext in ('npz', 'json'))
    absent(destinations)
    write(RUN / 'EVALUATION_STARTED.json', {
        'created_utc': now(), 'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'calibration_complete_sha256': sha(RUN / 'CALIBRATION_COMPLETE.json'),
        'roles': roles, 'new_closed_test': False,
        'V25_known_qualitative_errors_previously_opened': True})
    reuse = read(RUN / 'REUSE.json')
    ref = ROOT / reuse['feature_reference_path']
    if sha(ref) != reuse['feature_reference_sha256']:
        raise ValueError('Reference transform changed')
    lr = joblib.load(ref)['strong']
    lrt = read(MODEL / 'LR_CALIBRATION.json')['calibration']['temperature']
    files, bindings = {}, {}
    for role in roles:
        x, y, ids, groups, binding = _v25_role() if role == 'v25_opened' else role_data(role)
        bindings[role] = binding
        for arm in ARMS:
            for seed in SEEDS:
                arrays = predict_all(arm, seed, x, checked=cfg)
                heads = _head_report(y, arrays, temperatures[(arm, seed)], ids)
                arrays.update(labels=y, ids=ids, groups=groups)
                stem = f'{role}_{arm}_seed{seed}'
                save_npz(directory / (stem+'.npz'), **arrays)
                write(directory / (stem+'.json'), {
                    'schema': 'v29-opened-diagnostic-1', 'role': role, 'arm': arm, 'seed': seed,
                    'heads': heads, 'new_closed_test': False,
                    'temperature_after_MC_probability_mean': True,
                    'MI_MSP_use_identical_raw_MC_probability': True,
                    'decision_policy': 'attack odds1.5 from raw mean probability, before temperature; classification scores only',
                    'review_rule': 'accept N-floor(.2N) lowest uncertainty; tie opaque ID ascending',
                    'binding': binding})
                for extension in ('npz', 'json'):
                    path = directory / (stem+'.'+extension)
                    files[relative(path)] = sha(path)
                del arrays
                print('V29_EVALUATED', role, arm, seed, flush=True)
        with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
            raw = lr.predict_proba(x)
        p = metrics.temperature(raw, lrt)
        lrdecision = fixed_odds15(raw)
        save_npz(directory / (role+'_LR.npz'), raw_p=raw, p=p, fixed_odds15_scores=lrdecision,
                 labels=y, ids=ids, groups=groups)
        write(directory / (role+'_LR.json'), {
            'role': role, 'status': 'frozen V17/V24 LR contextual reference; no matched V29 extra-data fit',
            'raw': metrics.basic(y, raw), 'calibrated': metrics.basic(y, p),
            'review80_MSP': metrics.review(y, raw, 1-raw.max(1), ids),
            'fixed_odds15': classification(y,lrdecision),
            'fixed_odds15_scores_are_calibrated_probabilities': False,
            'review80_fixed_MSP': metrics.review(y,lrdecision,1-raw.max(1),ids)})
        for extension in ('npz', 'json'):
            path = directory / (role+'_LR.'+extension)
            files[relative(path)] = sha(path)
    calibration_state()
    write(RUN / 'EVALUATION_COMPLETE.json', {
        'schema': 'v29-opened-evaluation-complete-1', 'created_utc': now(),
        'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'calibration_complete_sha256': sha(RUN / 'CALIBRATION_COMPLETE.json'),
        'files': files, 'roles': bindings, 'new_closed_test': False,
        'model_or_thresholds_changed_after_evaluation': False})
