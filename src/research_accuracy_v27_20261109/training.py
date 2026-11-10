"""Paired continuation: only the attack-versus-normal auxiliary term differs."""
import hashlib
import json
import time
import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits
from .common import *
from .data import training_data, matrix
from src.research_mlp_v24_20261109.modeling import load_network
from src.research_mlp_v24_20261109.metrics import basic
from src.research_mlp_v24_20261109.training import training_mask, adam_update


def boundary_gradient(network, x, y, mask, weights, *, beta=0., weight_decay=1e-5):
    """CE5 + beta * I[attack] * coarsened CE, mean over ALL batch rows, one L2.

    Coarsened CE is logsumexp(all logits)-logsumexp(attack logits).
    It amplifies attack-to-normal errors, not errors among attack subtypes.
    The fixed global weights are not renormalized on the batch or attack subset.
    """
    y = np.asarray(y)
    sw = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(beta) or beta < 0 or not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('Nonnegative finite beta and decay required')
    if y.ndim != 1 or not len(y) or y.dtype.kind not in 'iu' or (y < 0).any() or (y >= 5).any():
        raise ValueError('Nonempty integer five-class targets required')
    if sw.shape != y.shape or not np.isfinite(sw).all() or (sw < 0).any():
        raise ValueError('Aligned finite nonnegative sample weights required')
    if mask.shape != (len(y), len(network.weights[1])) or not np.isfinite(mask).all():
        raise ValueError('Aligned finite dropout mask required')
    if x.shape[0] != len(y) or x.shape[1] != network.weights[0].shape[0]:
        raise ValueError('Aligned feature dimensions required')
    # Exact old numerical path for beta0 makes the control objective unchanged.
    if beta == 0:
        loss, gradients = network.loss_gradient(x, y, mask, weight_decay, sw)
        l2 = .5*weight_decay*sum(float(np.sum(w.astype(np.float64)**2)) for w in network.weights)
        return loss, gradients, {'base_loss': float(loss-l2), 'auxiliary_loss': 0., 'l2': l2}
    w, b, v, c = network.weights
    pre = x@w+b
    hidden = np.maximum(pre, 0)
    dropped = hidden*mask
    logits = dropped@v+c
    lp = np.asarray(logits, dtype=np.float64)
    lse = logsumexp(lp, axis=1)
    base_loss = float(np.mean(sw*(lse-lp[np.arange(len(y)), y])))
    attack = y != 0
    coarse = lse-logsumexp(lp[:, 1:], axis=1)
    boundary_loss = float(np.mean(sw*attack*coarse))
    # Use a conditional attack softmax rather than p_normal/(1-p_normal).
    # This stays finite even when p_normal rounds to exactly one or zero.
    delta = softmax(logits, axis=1)
    auxiliary = np.asarray(softmax(lp, axis=1), dtype=delta.dtype)
    auxiliary[:, 1:] -= np.asarray(softmax(lp[:, 1:], axis=1), dtype=delta.dtype)
    auxiliary *= attack[:, None]
    delta[np.arange(len(y)), y] -= 1
    delta += beta*auxiliary
    delta *= np.asarray(sw/len(y), dtype=delta.dtype)[:, None]
    dh = (delta@v.T)*mask*(pre > 0)
    gradients = [x.T@dh+weight_decay*w, dh.sum(0)+weight_decay*b,
                 dropped.T@delta+weight_decay*v, delta.sum(0)+weight_decay*c]
    l2 = .5*weight_decay*sum(float(np.sum(a.astype(np.float64)**2)) for a in network.weights)
    return float(base_loss+beta*boundary_loss+l2), gradients, {
        'base_loss': base_loss, 'auxiliary_loss': boundary_loss, 'l2': float(l2)}


def cost_gradient(network, x, y, mask, weights, *, beta=.5, weight_decay=1e-5):
    """CE5 + beta * I[attack] * CE5, with no normalization of extra attack mass."""
    y = np.asarray(y)
    sw = np.asarray(weights, dtype=np.float64)
    # Reuse complete input validation and the exact parent branch for beta0.
    if beta == 0:
        return boundary_gradient(network, x, y, mask, sw, beta=0., weight_decay=weight_decay)
    if not np.isfinite(beta) or beta < 0 or not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('Nonnegative finite beta and decay required')
    if y.ndim != 1 or not len(y) or y.dtype.kind not in 'iu' or (y < 0).any() or (y >= 5).any():
        raise ValueError('Nonempty integer five-class targets required')
    if sw.shape != y.shape or not np.isfinite(sw).all() or (sw < 0).any():
        raise ValueError('Aligned finite nonnegative sample weights required')
    if mask.shape != (len(y), len(network.weights[1])) or not np.isfinite(mask).all():
        raise ValueError('Aligned finite dropout mask required')
    if x.shape[0] != len(y) or x.shape[1] != network.weights[0].shape[0]:
        raise ValueError('Aligned feature dimensions required')
    w, b, v, c = network.weights
    pre = x@w+b
    hidden = np.maximum(pre, 0)
    dropped = hidden*mask
    logits = dropped@v+c
    lp = np.asarray(logits, dtype=np.float64)
    ce = logsumexp(lp, axis=1)-lp[np.arange(len(y)), y]
    attack = y != 0
    base_loss = float(np.mean(sw*ce))
    auxiliary_loss = float(np.mean(sw*attack*ce))
    delta = softmax(logits, axis=1)
    delta[np.arange(len(y)), y] -= 1
    delta *= np.asarray(sw*(1+beta*attack)/len(y), dtype=delta.dtype)[:, None]
    dh = (delta@v.T)*mask*(pre > 0)
    gradients = [x.T@dh+weight_decay*w, dh.sum(0)+weight_decay*b,
                 dropped.T@delta+weight_decay*v, delta.sum(0)+weight_decay*c]
    l2 = .5*weight_decay*sum(float(np.sum(a.astype(np.float64)**2)) for a in network.weights)
    return float(base_loss+beta*auxiliary_loss+l2), gradients, {
        'base_loss': base_loss, 'auxiliary_loss': auxiliary_loss, 'l2': float(l2)}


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
    probabilities = np.concatenate([network.predict_proba(x[start:start+512])
                                    for start in range(0, len(y), 512)])
    return basic(y, probabilities)


def fit(arm, seed, recipe):
    cfg = check_protocol()
    folder = job_folder(arm, seed, recipe)
    absent([folder / 'TRAINING_STARTED.json', folder / 'network.npz',
            folder / 'train_results.json', folder / 'progress.jsonl'])
    if (RUN / 'TRAINING_COMPLETE.json').exists() or (RUN / 'CALIBRATION_COMPLETE.json').exists():
        raise ValueError('Continuation stage already complete')
    start_path = starting_checkpoint(seed, recipe)
    reuse = read(RUN / 'REUSE.json')
    if sha(start_path) != reuse['starting_checkpoints'][f'{seed}/{recipe}']['sha256']:
        raise ValueError('Prepared starting checkpoint changed')
    write(folder / 'TRAINING_STARTED.json', {
        'created_utc': now(), 'arm': arm, 'seed': seed, 'recipe': recipe,
        'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'starting_checkpoint_path': relative(start_path),
        'starting_checkpoint_sha256': sha(start_path), 'optimizer_reset': True})
    hp = cfg['training']
    x, y, weights = training_data()
    sx = matrix('selection')
    sy = np.asarray(read(V17_RUN / 'cache/selection/INDEX.json')['labels'], np.int64)
    net = load_network(start_path, RECIPES[recipe], seed)
    initial_digest = weight_digest(net.weights)
    order_rng = np.random.default_rng(seed+270100)
    mask_rng = np.random.default_rng(seed+270200)
    moments = [np.zeros_like(w) for w in net.weights]
    variances = [np.zeros_like(w) for w in net.weights]
    order_hash, mask_hash = hashlib.sha256(), hashlib.sha256()
    history, step, best_key, best_weights, best_epoch = [], 0, None, None, None
    parent_metric = None
    started = time.perf_counter()
    with threadpool_limits(limits=hp['blas_threads_per_worker']):
        for epoch in range(hp['epochs']+1):
            losses, bases, boundaries = [], [], []
            if epoch:
                order = order_rng.permutation(len(y))
                order_hash.update(order.astype('<i8').tobytes())
                for start in range(0, len(y), hp['batch_size']):
                    ix = order[start:start+hp['batch_size']]
                    mask = training_mask(mask_rng, len(ix), hp['hidden'], RECIPES[recipe])
                    mask_hash.update(mask.astype('<f4').tobytes())
                    gradient = cost_gradient if arm == 'cost' else boundary_gradient
                    loss, gradients, parts = gradient(
                        net, x[ix], y[ix], mask, weights[ix], beta=BETAS[arm],
                        weight_decay=hp['weight_decay'])
                    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients):
                        raise ArithmeticError('Nonfinite continuation loss/gradient')
                    step += 1
                    adam_update(net.weights, gradients, moments, variances, step, hp['learning_rate'])
                    losses.append(loss*len(ix)); bases.append(parts['base_loss']*len(ix))
                    boundaries.append(parts['auxiliary_loss']*len(ix))
            metric = _selection(net, sx, sy)
            if parent_metric is None:
                parent_metric = metric
            key = selection_key(metric, parent_metric, epoch)
            if best_key is None or key < best_key:
                best_key, best_weights, best_epoch = key, [w.copy() for w in net.weights], epoch
            record = {'epoch': epoch, 'step': step,
                      'selection_accuracy': metric['accuracy'],
                      'selection_macro_f1': metric['macro_f1_full5'],
                      'selection_nll': metric['nll'],
                      'selection_attack_misses': metric['attack_misses']['count'],
                      'selection_false_alarms': metric['false_alarms']['count'],
                      'selection_eligible': selection_eligibility(metric, parent_metric),
                      'weighted_training_loss_with_l2': sum(losses)/len(y) if losses else None,
                      'base_training_loss': sum(bases)/len(y) if bases else None,
                      'auxiliary_training_loss': sum(boundaries)/len(y) if boundaries else None,
                      'elapsed_seconds': time.perf_counter()-started}
            history.append(record)
            with (folder / 'progress.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, allow_nan=False)+'\n')
            print('V27_EPOCH', arm, seed, recipe, epoch,
                  'accuracy', round(metric['accuracy'], 6),
                  'F1', round(metric['macro_f1_full5'], 6), flush=True)
    expected_updates = hp['epochs']*((len(y)+hp['batch_size']-1)//hp['batch_size'])
    if step != expected_updates or len(history) != hp['epochs']+1 or best_key[0]:
        raise AssertionError('Registered update budget or safe checkpoint missing')
    save_npz(folder / 'network.npz', **{f'w{i}': w for i, w in enumerate(best_weights)})
    selected = history[best_epoch]
    result = {'schema': 'v27-training-job-1', 'created_utc': now(),
              'arm': arm, 'seed': seed, 'recipe': recipe, 'dropout_training': RECIPES[recipe],
              'objective_beta': BETAS[arm], 'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
              'starting_checkpoint_path': relative(start_path),
              'starting_checkpoint_sha256': sha(start_path),
              'initial_weights_sha256': initial_digest,
              'base_order_sha256': order_hash.hexdigest(), 'base_masks_sha256': mask_hash.hexdigest(),
              'selected_epoch': best_epoch, 'selected_accuracy': selected['selection_accuracy'],
              'selection_n': len(sy),
              'selected_total_errors': len(sy)-int(round(selected['selection_accuracy']*len(sy))),
              'selected_attack_misses': selected['selection_attack_misses'],
              'selected_false_alarms': selected['selection_false_alarms'],
              'selected_macro_f1': selected['selection_macro_f1'],
              'selected_nll': selected['selection_nll'],
              'selected_eligible': selected['selection_eligible'], 'parent_selection': parent_metric,
              'updates': step, 'epochs_completed': hp['epochs'],
              'weights_sha256': sha(folder / 'network.npz'),
              'wall_seconds': time.perf_counter()-started, 'history': history,
              'optimizer_reset': True, 'checkpoint_candidates': list(range(hp['epochs']+1)),
              'selection_role': 'legacy_selection_only', 'new_fit_rows': 0,
              'V26_synthetic_supplement_used': False}
    write(folder / 'train_results.json', result)
    print('V27_JOB_COMPLETE', arm, seed, recipe, flush=True)


def training_state(require_complete=True):
    cfg = check_protocol()
    protocol_sha = sha(RUN / 'PROTOCOL.json')
    records = {}
    for arm in ARMS:
        for seed in SEEDS:
            for recipe in RECIPES:
                folder = job_folder(arm, seed, recipe)
                record = read(folder / 'train_results.json')
                if (record['arm'], record['seed'], record['recipe']) != (arm, seed, recipe):
                    raise ValueError('Wrong registered training job')
                if (record['protocol_sha256'] != protocol_sha or
                        record['epochs_completed'] != cfg['training']['epochs'] or
                        record['objective_beta'] != BETAS[arm] or not record['selected_eligible']):
                    raise ValueError('Incomplete, unsafe or wrong-protocol training')
                if sha(folder / 'network.npz') != record['weights_sha256']:
                    raise ValueError('Changed chosen checkpoint')
                if sha(ROOT / record['starting_checkpoint_path']) != record['starting_checkpoint_sha256']:
                    raise ValueError('Changed starting checkpoint')
                expected_updates = cfg['training']['epochs']*((99480+cfg['training']['batch_size']-1)//cfg['training']['batch_size'])
                if record['updates'] != expected_updates or len(record['history']) != cfg['training']['epochs']+1:
                    raise ValueError('Wrong registered update count')
                keys = []
                for h in record['history']:
                    metric = {'accuracy': h['selection_accuracy'],
                              'macro_f1_full5': h['selection_macro_f1'], 'nll': h['selection_nll'],
                              'attack_misses': {'count': h['selection_attack_misses']},
                              'false_alarms': {'count': h['selection_false_alarms']}}
                    keys.append(selection_key(metric, record['parent_selection'], h['epoch']))
                chosen = min(range(len(keys)), key=lambda i: keys[i])
                if chosen != record['selected_epoch'] or not record['history'][chosen]['selection_eligible']:
                    raise ValueError('Checkpoint is not the registered selector optimum')
                h = record['history'][chosen]
                expected_n = int(record['parent_selection']['n'])
                expected_selected = {
                    'selected_accuracy': h['selection_accuracy'],
                    'selected_macro_f1': h['selection_macro_f1'],
                    'selected_nll': h['selection_nll'],
                    'selected_attack_misses': h['selection_attack_misses'],
                    'selected_false_alarms': h['selection_false_alarms'],
                    'selection_n': expected_n,
                    'selected_total_errors': expected_n-int(round(h['selection_accuracy']*expected_n)),
                }
                if any(record[k] != value for k, value in expected_selected.items()):
                    raise ValueError('Selected summary disagrees with selection history')
                records[(arm, seed, recipe)] = record
    for seed in SEEDS:
        for recipe in RECIPES:
            a = records[('control', seed, recipe)]
            for arm in ('cost', 'boundary'):
                b = records[(arm, seed, recipe)]
                for key in ('starting_checkpoint_sha256', 'initial_weights_sha256',
                            'base_order_sha256', 'base_masks_sha256', 'updates', 'epochs_completed', 'parent_selection'):
                    if a[key] != b[key]:
                        raise ValueError('Paired condition differs: ' + key)
    if require_complete:
        complete = read(RUN / 'TRAINING_COMPLETE.json')
        if complete['protocol_sha256'] != protocol_sha or len(complete['jobs']) != 18:
            raise ValueError('All 18 fits must be complete')
        for relpath, digest in complete['jobs'].items():
            if sha(ROOT / relpath) != digest:
                raise ValueError('Changed training receipt')
        if sha(RUN / 'MODEL_SELECTION.json') != complete['model_selection_sha256']:
            raise ValueError('Changed pre-evaluation arm choice')
        if read(RUN / 'MODEL_SELECTION.json')['selection'] != arm_selection(records):
            raise ValueError('Arm choice differs from registered raw selection summary')
    return cfg, records


def arm_selection(records):
    """One common arm, chosen on all six deterministic selected networks only."""
    scores = {}
    for arm in ARMS:
        chosen = [records[(arm, seed, recipe)] for seed in SEEDS for recipe in RECIPES]
        if any(r['selection_n'] != 23178 for r in chosen):
            raise ValueError('Arm selector requires the same registered selection population')
        total_n = sum(r['selection_n'] for r in chosen)
        total_errors = sum(r['selected_total_errors'] for r in chosen)
        total_fn = sum(r['selected_attack_misses'] for r in chosen)
        total_fa = sum(r['selected_false_alarms'] for r in chosen)
        metrics = {
            'mean_attack_misses': 'selected_attack_misses',
            'mean_false_alarms': 'selected_false_alarms',
            'mean_macro_f1': 'selected_macro_f1',
            'mean_nll': 'selected_nll',
        }
        scores[arm] = {name: float(np.mean([r[key] for r in chosen]))
                       for name, key in metrics.items()}
        scores[arm].update(mean_accuracy=(total_n-total_errors)/total_n,
                           total_errors=total_errors, total_attack_misses=total_fn,
                           total_false_alarms=total_fa, total_evaluated=total_n)
        scores[arm]['networks'] = len(chosen)
        scores[arm]['selected_epochs'] = {
            f'{r["seed"]}/{r["recipe"]}': r['selected_epoch'] for r in chosen}
    def key(arm):
        s = scores[arm]
        return (s['total_errors'], s['total_attack_misses'], s['total_false_alarms'],
                -s['mean_macro_f1'], s['mean_nll'], ARMS.index(arm))
    ranking = sorted(ARMS, key=key)
    return {'scores': scores, 'ranking': ranking, 'selected_arm': ranking[0],
            'role': 'legacy_selection_only', 'raw_deterministic_heads_only': True,
            'six_networks_equal_weight': True, 'primary_seed_fixed': 17,
            'integer_count_ranking_before_f1_nll': True,
            'evaluation_not_used': True}


def complete_training():
    absent([RUN / 'TRAINING_COMPLETE.json', RUN / 'MODEL_SELECTION.json'])
    _, records = training_state(require_complete=False)
    write(RUN / 'MODEL_SELECTION.json', {
        'schema': 'v27-selection-choice-1', 'created_utc': now(),
        'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'selection': arm_selection(records),
        'chosen_before_calibration_and_diagnostics': True})
    write(RUN / 'TRAINING_COMPLETE.json', {
        'schema': 'v27-training-complete-1', 'created_utc': now(),
        'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'jobs': {relative(job_folder(arm, seed, recipe) / 'train_results.json'):
                 sha(job_folder(arm, seed, recipe) / 'train_results.json')
                 for arm, seed, recipe in records},
        'paired_initialization_order_base_masks_and_budget_checked': True,
        'model_selection_sha256': sha(RUN / 'MODEL_SELECTION.json'),
        'all_fits_before_calibration': True, 'new_fit_rows': 0})
