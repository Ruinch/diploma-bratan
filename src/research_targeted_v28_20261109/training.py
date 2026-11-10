"""Matched base512/extra64 continuation; only extra data distribution differs."""
import hashlib
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .data import training_data, matrix
from src.research_mlp_v24_20261109.modeling import load_network
from src.research_mlp_v24_20261109.metrics import basic
from src.research_mlp_v24_20261109.training import training_mask, adam_update


def _validate_batch(network, x, y, mask, weights):
    y, w = np.asarray(y), np.asarray(weights, dtype=np.float64)
    if (y.ndim != 1 or not len(y) or y.dtype.kind not in 'iu' or
        (y < 0).any() or (y >= 5).any() or x.shape != (len(y), network.weights[0].shape[0]) or
        mask.shape != (len(y), len(network.weights[1])) or not np.isfinite(mask).all() or (mask < 0).any()):
        raise ValueError('Aligned finite five-class batch and dropout mask required')
    if w.shape != y.shape or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Aligned finite nonnegative weights required')


def random_streams(seed):
    """Four named independent streams; extra sampling cannot consume base RNG."""
    return tuple(np.random.default_rng(seed+offset) for offset in (280100, 280200, 280300, 280400))


def mixed_gradient(network, x, y, mask, weights, *, extra, fraction=.05, weight_decay=1e-5):
    """(1-fraction) mean(w CE base) + fraction mean(v CE extra) + ONE L2.

    The control extra is a fresh uniform draw of old rows and original weights;
    the targeted extra is drawn from predeclared q with unit importance weight.
    Both pass through the same gradient code. Risks divide by their batch row
    counts, never by sum(weights). Global risk scale is preserved in expectation.
    """
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('Finite fraction in [0,1] required')
    if not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('Finite nonnegative weight decay required')
    _validate_batch(network, x, y, mask, weights)
    # Match the original numerical path exactly at lambda=0; do not compute
    # a second regularizer or silently renormalize any batch's sample weights.
    if fraction == 0:
        loss, grads = network.loss_gradient(x, y, mask, weight_decay, weights)
        l2 = .5*weight_decay*sum(float(np.sum(a.astype(np.float64)**2)) for a in network.weights)
        return loss, grads, {'base_loss': float(loss-l2), 'extra_loss': None, 'l2': l2}
    if extra is None:
        raise ValueError('Nonempty extra batch required')
    ex, ey, emask, ew = extra
    _validate_batch(network, ex, ey, emask, ew)
    base_loss, bg = network.loss_gradient(x, y, mask, 0., weights)
    extra_loss, eg = network.loss_gradient(ex, ey, emask, 0., ew)
    l2 = .5*weight_decay*sum(float(np.sum(a.astype(np.float64)**2)) for a in network.weights)
    grads = [(1-fraction)*g+fraction*h+weight_decay*a for g, h, a in zip(bg, eg, network.weights)]
    return float((1-fraction)*base_loss+fraction*extra_loss+l2), grads, {
        'base_loss': float(base_loss), 'extra_loss': float(extra_loss), 'l2': float(l2)}


def draw_extra_indices(uniforms, *, n_base=None, q=None):
    """Map common uniform variates to distinct old/new fixed distributions."""
    u = np.asarray(uniforms, dtype=np.float64)
    if u.ndim != 1 or not len(u) or not np.isfinite(u).all() or (u < 0).any() or (u >= 1).any():
        raise ValueError('Nonempty finite uniforms in [0,1) required')
    if (n_base is None) == (q is None):
        raise ValueError('Exactly one distribution required')
    if n_base is not None:
        if isinstance(n_base, bool) or not isinstance(n_base, (int, np.integer)) or n_base <= 0:
            raise ValueError('Positive integer base size required')
        return np.floor(u*n_base).astype(np.int64)
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not len(q) or not np.isfinite(q).all() or (q <= 0).any() or not np.isclose(q.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError('Strictly positive normalized q required')
    cdf = np.cumsum(q)
    cdf[-1] = 1.  # Last-bin roundoff must never create an out-of-range index.
    return np.searchsorted(cdf, u, side='right').astype(np.int64)


def selection_eligibility(metric, parent):
    allowance = max(2, int(np.ceil(.001*parent['false_alarms']['total'])))
    return bool(metric['accuracy'] >= parent['accuracy'] and
        metric['macro_f1_full5'] >= parent['macro_f1_full5']-.001 and
        metric['attack_misses']['count'] <= parent['attack_misses']['count'] and
        metric['false_alarms']['count'] <= parent['false_alarms']['count']+allowance)


def selection_key(metric, parent, epoch):
    return (not selection_eligibility(metric, parent), -metric['accuracy'],
        metric['attack_misses']['count'], metric['false_alarms']['count'],
        -metric['macro_f1_full5'], metric['nll'], epoch)


def _selection(network, x, y):
    p = np.concatenate([network.predict_proba(x[i:i+512]) for i in range(0, len(y), 512)])
    return basic(y, p)


def fit(arm, seed, recipe):
    cfg = check_protocol()
    folder = job_folder(arm, seed, recipe)
    absent([folder/'TRAINING_STARTED.json', folder/'network.npz', folder/'train_results.json', folder/'progress.jsonl'])
    if (RUN/'TRAINING_COMPLETE.json').exists() or (RUN/'CALIBRATION_COMPLETE.json').exists():
        raise ValueError('Continuation stage already complete')
    path = starting_checkpoint(seed, recipe)
    reuse = read(RUN/'REUSE.json')
    if sha(path) != reuse['starting_checkpoints'][f'{seed}/{recipe}']['sha256']:
        raise ValueError('Prepared starting checkpoint changed')
    write(folder/'TRAINING_STARTED.json', {'created_utc': now(), 'arm': arm, 'seed': seed, 'recipe': recipe,
        'protocol_sha256': sha(RUN/'PROTOCOL.json'), 'starting_checkpoint_path': relative(path),
        'starting_checkpoint_sha256': sha(path), 'optimizer_reset': True})
    hp = cfg['training']
    x, y, weights, ux, uy, q = training_data()
    sx = matrix('selection')
    sy = np.asarray(read(V17_RUN/'cache/selection/INDEX.json')['labels'], np.int64)
    net = load_network(path, RECIPES[recipe], seed)
    initial = weight_digest(net.weights)
    order_rng, mask_rng, extra_rng, extra_mask_rng = random_streams(seed)
    moments, variances = [np.zeros_like(w) for w in net.weights], [np.zeros_like(w) for w in net.weights]
    hashes = {k: hashlib.sha256() for k in ('base_order', 'base_masks', 'extra_uniforms', 'extra_indices', 'extra_masks')}
    history, step, best_key, best_weights, best_epoch, parent_metric = [], 0, None, None, None, None
    began = time.perf_counter()
    with threadpool_limits(limits=hp['blas_threads_per_worker']):
        for epoch in range(hp['epochs']+1):
            losses, bases, extras = [], [], []
            if epoch:
                order = order_rng.permutation(len(y))
                hashes['base_order'].update(order.astype('<i8').tobytes())
                for start in range(0, len(y), hp['batch_size']):
                    ix = order[start:start+hp['batch_size']]
                    mask = training_mask(mask_rng, len(ix), hp['hidden'], RECIPES[recipe])
                    hashes['base_masks'].update(mask.astype('<f4').tobytes())
                    uniform = extra_rng.random(hp['extra_batch_size'])
                    emask = training_mask(extra_mask_rng, hp['extra_batch_size'], hp['hidden'], RECIPES[recipe])
                    ei = draw_extra_indices(uniform, n_base=len(y)) if arm == 'control' else draw_extra_indices(uniform, q=q)
                    hashes['extra_uniforms'].update(uniform.astype('<f8').tobytes())
                    hashes['extra_indices'].update(ei.astype('<i8').tobytes())
                    hashes['extra_masks'].update(emask.astype('<f4').tobytes())
                    extra = (x[ei], y[ei], emask, weights[ei]) if arm == 'control' else (ux[ei], uy[ei], emask, np.ones(len(ei), np.float64))
                    loss, gradients, parts = mixed_gradient(net, x[ix], y[ix], mask, weights[ix],
                        extra=extra, fraction=hp['extra_fraction'], weight_decay=hp['weight_decay'])
                    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients):
                        raise ArithmeticError('Nonfinite continuation loss/gradient')
                    step += 1
                    adam_update(net.weights, gradients, moments, variances, step, hp['learning_rate'])
                    losses.append(loss*len(ix)); bases.append(parts['base_loss']*len(ix)); extras.append(parts['extra_loss']*len(ix))
            metric = _selection(net, sx, sy)
            if parent_metric is None:
                parent_metric = metric
            key = selection_key(metric, parent_metric, epoch)
            if best_key is None or key < best_key:
                best_key, best_weights, best_epoch = key, [w.copy() for w in net.weights], epoch
            record = {'epoch': epoch, 'step': step, 'selection_accuracy': metric['accuracy'],
                'selection_macro_f1': metric['macro_f1_full5'], 'selection_nll': metric['nll'],
                'selection_attack_misses': metric['attack_misses']['count'],
                'selection_false_alarms': metric['false_alarms']['count'],
                'selection_eligible': selection_eligibility(metric, parent_metric),
                'weighted_training_loss_with_l2': sum(losses)/len(y) if losses else None,
                'base_training_loss': sum(bases)/len(y) if bases else None,
                'extra_training_loss': sum(extras)/len(y) if extras else None,
                'elapsed_seconds': time.perf_counter()-began}
            history.append(record)
            with (folder/'progress.jsonl').open('a', encoding='utf8') as handle:
                handle.write(json.dumps(record, allow_nan=False)+'\n')
            print('V28_EPOCH', arm, seed, recipe, epoch, 'accuracy', round(metric['accuracy'], 6),
                  'F1', round(metric['macro_f1_full5'], 6), flush=True)
    expected = hp['epochs']*((len(y)+hp['batch_size']-1)//hp['batch_size'])
    if step != expected or len(history) != hp['epochs']+1 or best_key[0]:
        raise AssertionError('Registered budget or safe checkpoint missing')
    save_npz(folder/'network.npz', **{f'w{i}': w for i, w in enumerate(best_weights)})
    chosen = history[best_epoch]
    write(folder/'train_results.json', {'schema': 'v28-training-job-1', 'created_utc': now(),
        'arm': arm, 'seed': seed, 'recipe': recipe, 'dropout_training': RECIPES[recipe],
        'protocol_sha256': sha(RUN/'PROTOCOL.json'), 'starting_checkpoint_path': relative(path),
        'starting_checkpoint_sha256': sha(path), 'initial_weights_sha256': initial,
        **{k+'_sha256': v.hexdigest() for k, v in hashes.items()},
        'extra_distribution': 'uniform_original_fit_with_original_sample_weights' if arm == 'control' else 'admitted_q_with_unit_weights',
        'extra_fraction': hp['extra_fraction'], 'extra_batch_size': hp['extra_batch_size'],
        'selected_epoch': best_epoch, 'selected_accuracy': chosen['selection_accuracy'],
        'selection_n': len(sy), 'selected_total_errors': len(sy)-int(round(chosen['selection_accuracy']*len(sy))),
        'selected_attack_misses': chosen['selection_attack_misses'], 'selected_false_alarms': chosen['selection_false_alarms'],
        'selected_macro_f1': chosen['selection_macro_f1'], 'selected_nll': chosen['selection_nll'],
        'selected_eligible': chosen['selection_eligible'], 'parent_selection': parent_metric,
        'updates': step, 'epochs_completed': hp['epochs'], 'extra_rows_processed': step*hp['extra_batch_size'],
        'base_rows_processed': hp['epochs']*len(y), 'weights_sha256': sha(folder/'network.npz'),
        'wall_seconds': time.perf_counter()-began, 'history': history, 'optimizer_reset': True,
        'checkpoint_candidates': list(range(hp['epochs']+1)), 'selection_role': 'legacy_selection_only',
        'new_data_role': 'fit_only' if arm == 'targeted' else 'not_used_in_gradients',
        'V26_synthetic_supplement_used': False})
    print('V28_JOB_COMPLETE', arm, seed, recipe, flush=True)


def training_state(require_complete=True):
    cfg = check_protocol()
    protocol_sha = sha(RUN/'PROTOCOL.json')
    records = {}
    for arm in ARMS:
        for seed in SEEDS:
            for recipe in RECIPES:
                folder = job_folder(arm, seed, recipe)
                record = read(folder/'train_results.json')
                if (record['arm'], record['seed'], record['recipe']) != (arm, seed, recipe):
                    raise ValueError('Wrong registered training job')
                if record['protocol_sha256'] != protocol_sha or record['epochs_completed'] != cfg['training']['epochs'] or not record['selected_eligible']:
                    raise ValueError('Incomplete, unsafe or wrong-protocol training')
                expected_distribution = ('uniform_original_fit_with_original_sample_weights' if arm == 'control'
                                         else 'admitted_q_with_unit_weights')
                if record['dropout_training'] != RECIPES[recipe] or record['extra_distribution'] != expected_distribution:
                    raise ValueError('Wrong recipe or extra sampling distribution')
                if sha(folder/'network.npz') != record['weights_sha256'] or sha(ROOT/record['starting_checkpoint_path']) != record['starting_checkpoint_sha256']:
                    raise ValueError('Changed selected/starting checkpoint')
                hp = cfg['training']; expected = hp['epochs']*((99480+hp['batch_size']-1)//hp['batch_size'])
                if (record['updates'] != expected or len(record['history']) != hp['epochs']+1 or
                    record['extra_rows_processed'] != expected*hp['extra_batch_size'] or
                    record['base_rows_processed'] != hp['epochs']*99480 or
                    record['extra_fraction'] != hp['extra_fraction'] or record['extra_batch_size'] != hp['extra_batch_size']):
                    raise ValueError('Wrong registered update/exposure count')
                keys = []
                epoch_updates = (99480+hp['batch_size']-1)//hp['batch_size']
                for epoch, h in enumerate(record['history']):
                    if h['epoch'] != epoch or h['step'] != epoch*epoch_updates:
                        raise ValueError('Epoch/update history is not the registered sequence')
                    metric = {'accuracy': h['selection_accuracy'], 'macro_f1_full5': h['selection_macro_f1'],
                        'nll': h['selection_nll'], 'attack_misses': {'count': h['selection_attack_misses']},
                        'false_alarms': {'count': h['selection_false_alarms']}}
                    if h['selection_eligible'] != selection_eligibility(metric, record['parent_selection']):
                        raise ValueError('Saved checkpoint eligibility differs')
                    keys.append(selection_key(metric, record['parent_selection'], h['epoch']))
                chosen = min(range(len(keys)), key=lambda i: keys[i])
                if chosen != record['selected_epoch'] or not record['history'][chosen]['selection_eligible']:
                    raise ValueError('Checkpoint is not registered selector optimum')
                h = record['history'][chosen]; n = int(record['parent_selection']['n'])
                summaries = {'selected_accuracy': h['selection_accuracy'], 'selected_macro_f1': h['selection_macro_f1'],
                    'selected_nll': h['selection_nll'], 'selected_attack_misses': h['selection_attack_misses'],
                    'selected_false_alarms': h['selection_false_alarms'], 'selection_n': n,
                    'selected_total_errors': n-int(round(h['selection_accuracy']*n))}
                if any(record[k] != v for k, v in summaries.items()):
                    raise ValueError('Selected summary differs from history')
                records[(arm, seed, recipe)] = record
    for seed in SEEDS:
        for recipe in RECIPES:
            a, b = [records[(arm, seed, recipe)] for arm in ARMS]
            for key in ('starting_checkpoint_sha256', 'initial_weights_sha256', 'base_order_sha256',
                'base_masks_sha256', 'extra_uniforms_sha256', 'extra_masks_sha256', 'updates',
                'extra_rows_processed', 'base_rows_processed', 'epochs_completed', 'parent_selection'):
                if a[key] != b[key]:
                    raise ValueError('Paired condition differs: '+key)
    if require_complete:
        complete = read(RUN/'TRAINING_COMPLETE.json')
        if complete['protocol_sha256'] != protocol_sha or len(complete['jobs']) != 12:
            raise ValueError('All 12 fits must be complete')
        for path, digest in complete['jobs'].items():
            if sha(ROOT/path) != digest:
                raise ValueError('Changed training receipt')
        if sha(RUN/'MODEL_SELECTION.json') != complete['model_selection_sha256']:
            raise ValueError('Changed pre-evaluation arm choice')
        if read(RUN/'MODEL_SELECTION.json')['selection'] != arm_selection(records):
            raise ValueError('Arm choice differs from selection summary')
    return cfg, records


def arm_selection(records):
    scores = {}
    for arm in ARMS:
        chosen = [records[(arm, seed, recipe)] for seed in SEEDS for recipe in RECIPES]
        if any(r['selection_n'] != 23178 for r in chosen):
            raise ValueError('Wrong common selection population')
        n, errors = sum(r['selection_n'] for r in chosen), sum(r['selected_total_errors'] for r in chosen)
        scores[arm] = {name: float(np.mean([r[key] for r in chosen])) for name, key in {
            'mean_attack_misses': 'selected_attack_misses', 'mean_false_alarms': 'selected_false_alarms',
            'mean_macro_f1': 'selected_macro_f1', 'mean_nll': 'selected_nll'}.items()}
        scores[arm].update(mean_accuracy=(n-errors)/n, total_errors=errors,
            total_attack_misses=sum(r['selected_attack_misses'] for r in chosen),
            total_false_alarms=sum(r['selected_false_alarms'] for r in chosen), total_evaluated=n, networks=len(chosen),
            selected_epochs={f'{r["seed"]}/{r["recipe"]}': r['selected_epoch'] for r in chosen})
    def key(arm):
        s = scores[arm]
        return (s['total_errors'], s['total_attack_misses'], s['total_false_alarms'], -s['mean_macro_f1'], s['mean_nll'], ARMS.index(arm))
    ranking = sorted(ARMS, key=key)
    return {'scores': scores, 'ranking': ranking, 'selected_arm': ranking[0], 'role': 'legacy_selection_only',
        'raw_deterministic_heads_only': True, 'six_networks_equal_weight': True, 'primary_seed_fixed': 17,
        'integer_count_ranking_before_f1_nll': True, 'evaluation_not_used': True}


def complete_training():
    absent([RUN/'TRAINING_COMPLETE.json', RUN/'MODEL_SELECTION.json'])
    _, records = training_state(require_complete=False)
    write(RUN/'MODEL_SELECTION.json', {'schema': 'v28-selection-choice-1', 'created_utc': now(),
        'protocol_sha256': sha(RUN/'PROTOCOL.json'), 'selection': arm_selection(records),
        'chosen_before_calibration_and_diagnostics': True})
    write(RUN/'TRAINING_COMPLETE.json', {'schema': 'v28-training-complete-1', 'created_utc': now(),
        'protocol_sha256': sha(RUN/'PROTOCOL.json'),
        'jobs': {relative(job_folder(a, s, r)/'train_results.json'): sha(job_folder(a, s, r)/'train_results.json') for a, s, r in records},
        'paired_initialization_base_and_extra_random_streams_and_budget_checked': True,
        'model_selection_sha256': sha(RUN/'MODEL_SELECTION.json'), 'all_fits_before_calibration': True,
        'new_targeted_rows': read(RUN/'REUSE.json')['supplement_count']})
