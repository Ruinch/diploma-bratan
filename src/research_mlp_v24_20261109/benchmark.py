"""Write-once, local CPU timings on a score-blind fixed selection subset.

Feature extraction, prediction on cached features, and their complete local
combination are measured separately. This is not an HTTP or production load
test. MC64 reuses the deterministic hidden activation within each prediction;
it still executes all 64 output/mask passes and the uncertainty calculations.
"""
from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from .common import (ROOT, RUN, MODEL, PARENT, CLASSES, SEEDS, HEADS,
                     check_protocol, environment, now, opaque, physical,
                     read, sha, write)
from .metrics import temperature
from .modeling import load_network, mc_outputs


RUNTIME_SPEC = {
    'selection_rows': 256,
    'subset_rule': 'ascending SHA256(str(original selection ID)); first 256',
    'batches': [1, 32, 256],
    'warmup_cycles': 3,
    'head_repeats': {'1': 50, '32': 25, '256': 15},
    'feature_repeats': {'1': 50, '32': 25, '256': 15},
    'full_local_repeats': {'1': 10, '32': 10, '256': 5},
    'threads': 4,
    'mc_draws': 64,
    'bank_seed': 7151,
    'feature_columns': 56798,
    'cache_absolute_tolerance': 1e-6,
}


def _transform(features, texts):
    """Use the frozen control representation without refitting or truncation."""
    if getattr(features, 'dimension', None) != RUNTIME_SPEC['feature_columns']:
        raise ValueError('Exact frozen 56798-column control features required')
    transformed = features.transform(texts)
    x = transformed[0] if isinstance(transformed, tuple) else transformed
    if not sparse.issparse(x) or x.shape != (len(texts), 56798):
        raise ValueError('Unexpected sparse feature shape')
    return x.tocsr()


def _predict(networks, temperatures, seed, head, x):
    if head == 'plain':
        result = {'probability': networks[seed]['plain'].predict_proba(x)}
    elif head == 'dropout_det':
        result = {'probability': networks[seed]['dropout'].predict_proba(x)}
    elif head == 'dropout_mc64':
        result = mc_outputs(networks[seed]['dropout'], x, draws=64, bank_seed=7151)
    else:
        raise ValueError('Unknown benchmark head')
    # The same calibrated probability boundary used by the V24 evaluator.
    result['probability'] = temperature(result['probability'], temperatures[seed][head])
    return result


def _stats(seconds, batch_size):
    values = np.asarray(seconds, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ArithmeticError('Finite positive runtime observations required')
    median = float(np.median(values))
    return {
        'repeats': len(values), 'raw_seconds': values.tolist(),
        'p50_batch_seconds': median,
        'p95_batch_seconds': float(np.percentile(values, 95, method='linear')),
        'mean_batch_seconds': float(values.mean()),
        'minimum_batch_seconds': float(values.min()),
        'maximum_batch_seconds': float(values.max()),
        'throughput_requests_per_second_at_p50': float(batch_size / median),
        'amortized_p50_seconds_per_request': float(median / batch_size),
    }


def _order(keys, cycle):
    # Rotate both seed and head positions; reverse alternate cycles to vary
    # neighbouring calls as well. No timing or prediction controls the order.
    shift = cycle % len(keys)
    ordered = keys[shift:] + keys[:shift]
    return ordered if cycle % 2 == 0 else list(reversed(ordered))


def _timed_cycle(keys, repeats, invoke):
    observations = {key: [] for key in keys}
    for cycle in range(RUNTIME_SPEC['warmup_cycles']):
        for seed, head in _order(keys, cycle):
            invoke(seed, head)
    for cycle in range(repeats):
        for seed, head in _order(keys, cycle):
            started = perf_counter()
            result = invoke(seed, head)
            elapsed = perf_counter() - started
            observations[(seed, head)].append(elapsed)
            # Computation is eager CPU NumPy/SciPy. Retain its result until the
            # timer stops; release outside that observation's timed interval.
            del result
    return observations


def _check_model_locks(protocol_sha):
    files = {}
    lock_reports = {}
    for seed in SEEDS:
        folder = physical(MODEL / f'seed{seed}')
        lock_path = folder / 'MODEL_LOCK.json'
        if lock_path.exists():
            lock = read(lock_path)
            if lock.get('protocol_sha256') != protocol_sha:
                raise ValueError('Runtime model lock has a different protocol')
            for name, expected in lock['files'].items():
                path = physical(folder / name)
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError('Model-lock path escapes its seed folder')
                if sha(path) != expected:
                    raise ValueError('Changed locked model artifact: ' + str(path))
            files[lock_path] = sha(lock_path)
            lock_reports[str(seed)] = {'present': True, 'files_verified': len(lock['files'])}
        else:
            lock_reports[str(seed)] = {'present': False, 'files_verified': 0}
        for name in ('plain.npz', 'dropout.npz', 'CALIBRATION.json'):
            path = physical(folder / name)
            files[path] = sha(path)
    return files, lock_reports


def _receipt_bindings(receipt):
    """Check explicit filename-to-hash mappings without interpreting scores."""
    verified = []
    def visit(value):
        if not isinstance(value, dict):
            return
        for name, item in value.items():
            if isinstance(item, dict):
                visit(item)
            elif isinstance(item, str) and len(item) == 64 and name.endswith(('.json', '.npz', '.joblib')):
                candidates = [Path(name)] if Path(name).is_absolute() else [ROOT / name, MODEL / name, RUN / name]
                matches = [physical(p) for p in candidates if p.is_file()]
                if len({str(p.resolve()) for p in matches}) != 1:
                    raise ValueError('Ambiguous or missing receipt artifact: ' + name)
                path = matches[0]
                if sha(path) != item:
                    raise ValueError('Receipt artifact changed: ' + name)
                verified.append(path.relative_to(ROOT).as_posix())
    visit(receipt)
    return verified


def _check_training_complete(receipt, protocol_sha):
    if receipt.get('protocol_sha256') != protocol_sha or set(receipt.get('seeds', {})) != {str(s) for s in SEEDS}:
        raise ValueError('All three seed fits must be completed under this protocol')
    verified = []
    for seed in SEEDS:
        values = receipt['seeds'][str(seed)]
        for filename, key in (('plain.npz', 'plain_sha256'),
                              ('dropout.npz', 'dropout_sha256'),
                              ('train_results.json', 'train_results_sha256')):
            path = physical(MODEL / f'seed{seed}' / filename)
            if sha(path) != values[key]:
                raise ValueError('Training completion artifact changed: ' + str(path))
            verified.append(path.relative_to(ROOT).as_posix())
    return verified


def benchmark_all():
    """Benchmark only after all three seed fits and calibration have finished."""
    cfg = check_protocol()
    destination = physical(RUN / 'RUNTIME.json')
    if destination.exists():
        raise FileExistsError('Preserve the completed V24 runtime receipt')
    training_path = RUN / 'TRAINING_COMPLETE.json'
    calibration_path = RUN / 'CALIBRATION_COMPLETE.json'
    training = read(training_path)
    calibration = read(calibration_path)
    protocol_sha = sha(RUN / 'PROTOCOL.json')
    if calibration.get('protocol_sha256', protocol_sha) != protocol_sha:
        raise ValueError('Calibration completion has a different protocol')
    receipt_checks = {
        'training': _check_training_complete(training, protocol_sha),
        'calibration': _receipt_bindings(calibration),
    }
    artifact_hashes, model_lock_checks = _check_model_locks(protocol_sha)
    reference_path = physical(MODEL / 'feature_reference.joblib')
    artifact_hashes[reference_path] = sha(reference_path)
    artifact_hashes[training_path] = sha(training_path)
    artifact_hashes[calibration_path] = sha(calibration_path)
    reference = joblib.load(reference_path)
    if not isinstance(reference, dict) or 'features' not in reference or 'strong' not in reference:
        raise ValueError('Expected frozen feature/reference-LR dictionary')
    features = reference['features']
    if getattr(features, 'dimension', None) != 56798:
        raise ValueError('The feature reference must be V17 control, not its position arm')

    # The released selection pool is open development. Do not inspect its
    # labels or use either predictive scores or historical runtime results.
    from src.research_v17_20261104.common import records, prior
    from src.research_v17_20261104.cache import load as load_cache
    selection_rows = records('selection')
    if len({str(r['id']) for r in selection_rows}) != len(selection_rows):
        raise ValueError('Unique selection identifiers required')
    chosen = sorted(selection_rows, key=lambda r: opaque(r['id']))[:256]
    if len(chosen) != 256:
        raise ValueError('Fixed runtime sample requires 256 selection rows')
    texts = [prior.input_text(r) for r in chosen]
    selected_ids = [r['id'] for r in chosen]
    index = read(PARENT / 'cache/selection/INDEX.json')
    lookup = {value: i for i, value in enumerate(index['ids'])}
    selected_indices = [lookup[value] for value in selected_ids]
    expected = load_cache(PARENT / 'cache/selection/prefix', verify=False)[selected_indices]

    networks, temperatures = {}, {}
    for seed in SEEDS:
        folder = MODEL / f'seed{seed}'
        networks[seed] = {
            'plain': load_network(folder / 'plain.npz', 0., seed),
            'dropout': load_network(folder / 'dropout.npz', .1, seed),
        }
        heads = read(folder / 'CALIBRATION.json')['heads']
        temperatures[seed] = {head: float(heads[head]['temperature']) for head in HEADS}
        for network in networks[seed].values():
            if network.weights[0].shape != (56798, 64) or network.weights[2].shape != (64, len(CLASSES)):
                raise ValueError('Runtime requires the locked 56798/64/5 architecture')
        if any(not np.isfinite(t) or t <= 0 for t in temperatures[seed].values()):
            raise ValueError('Positive finite calibrated temperatures required')

    keys = [(seed, head) for seed in SEEDS for head in HEADS]
    batches = {}
    started_utc = now()
    with threadpool_limits(limits=4):
        measured_environment = environment()
        transformed = _transform(features, texts)
        difference = (transformed - expected).tocsr()
        maximum_difference = float(np.max(np.abs(difference.data))) if difference.nnz else 0.
        if not np.isfinite(maximum_difference) or maximum_difference > 1e-6:
            raise ValueError('Frozen feature transform differs from the aligned selection prefix cache')
        for n in RUNTIME_SPEC['batches']:
            batch_texts = texts[:n]
            x = transformed[:n]
            for _ in range(RUNTIME_SPEC['warmup_cycles']):
                _transform(features, batch_texts)
            feature_seconds = []
            for _ in range(RUNTIME_SPEC['feature_repeats'][str(n)]):
                start = perf_counter()
                result = _transform(features, batch_texts)
                feature_seconds.append(perf_counter() - start)
                del result
            head_seconds = _timed_cycle(keys, RUNTIME_SPEC['head_repeats'][str(n)],
                lambda seed, head: _predict(networks, temperatures, seed, head, x))
            full_seconds = _timed_cycle(keys, RUNTIME_SPEC['full_local_repeats'][str(n)],
                lambda seed, head: _predict(networks, temperatures, seed, head, _transform(features, batch_texts)))
            batches[str(n)] = {
                'batch_size': n,
                'feature_extraction_shared_across_heads_and_seeds': _stats(feature_seconds, n),
                'heads': {f'{head}_seed{seed}': {
                    'prediction_on_cached_features': _stats(head_seconds[(seed, head)], n),
                    'full_local_feature_plus_prediction': _stats(full_seconds[(seed, head)], n),
                } for seed, head in keys},
            }

    # Integrity checks are outside the timed sections. Historical cache matrix
    # byte verification belongs to the prefit/root audit, not repeated here.
    check_protocol()
    for path, expected_hash in artifact_hashes.items():
        if sha(path) != expected_hash:
            raise ValueError('Runtime input changed during measurement: ' + str(path))
    report = {
        'schema': 'v24-local-cpu-runtime-1', 'started_utc': started_utc, 'completed_utc': now(),
        'protocol_sha256': protocol_sha, 'runtime_spec': RUNTIME_SPEC,
        'environment': measured_environment, 'logical_cpu_count': os.cpu_count(),
        'CPU_only': True, 'threadpool_limit': 4,
        'sample': {'source_role': 'original selection', 'pool_rows': len(selection_rows),
            'selected_rows': 256, 'opaque_ids_in_benchmark_order': [opaque(i) for i in selected_ids],
            'labels_used': False, 'historical_scores_or_timings_used': False,
            'nested_batches': True, 'feature_cache_max_absolute_difference': maximum_difference,
            'feature_cache_byte_hashes_rechecked': False},
        'model_lock_checks': model_lock_checks, 'completion_receipt_file_checks': receipt_checks,
        'artifact_hashes_before_and_after': {p.relative_to(ROOT).as_posix(): h for p, h in artifact_hashes.items()},
        'measurement_order': 'fixed batch order 1,32,256; per head/full stage rotate seed-head order each cycle and reverse alternate cycles',
        'scope': {
            'feature': 'Frozen parsing and sparse feature transformation; independently timed once per batch size, shared by all heads/seeds.',
            'head': 'Prediction from an already available sparse matrix, including temperature scaling. MC additionally returns all64 draws, raw MI and entropy.',
            'full_local': 'A fresh feature transform inside every timed call, then the corresponding calibrated head output.',
            'MC_optimization': 'Cache deterministic hidden activations within each MC64 call; regenerate the fixed coherent mask bank and execute64 output passes and uncertainty calculations. No hidden reuse across calls.',
            'excluded': ['model loading', 'disk audit', 'JSON request/response serialization', 'HTTP/network', 'queue', 'human review', 'cold start'],
        },
        'limits': [
            'Warm local CPU timings on256 score-blind selection requests; no production capacity or latency guarantee.',
            'Four BLAS/OpenMP threads requested via threadpoolctl; other processes, OS scheduling and hardware power/thermal state are not controlled.',
            'Head and full stages have different predeclared repeat counts; p95 is a descriptive sample percentile, not a confidence bound.',
            'Batched throughput is amortized; it must not be reported as single-request latency.',
            'Feature-only time is a shared measurement, not an independently repeated estimate for every seed/head.',
            'The historical LR reference is not timed; only the three authorized neural heads are benchmarked.',
        ],
    }
    write(destination, report)
    return report
