"""Matched continuation. New data is a fixed 5% risk term, not extra base batches."""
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


def mixed_gradient(network, x, y, mask, weights, *, arm, supplement=None,
                   supplement_fraction=.05, weight_decay=1e-5):
    """Return mean batch risks plus ONE L2 term, with explicit independent masks."""
    if arm not in ARMS:
        raise ValueError('Unknown data arm')
    if not np.isfinite(supplement_fraction) or not 0 < supplement_fraction < 1:
        raise ValueError('Supplement fraction must be strictly between zero and one')
    if not np.isfinite(weight_decay) or weight_decay < 0 or not len(y):
        raise ValueError('Nonnegative decay and a nonempty base batch required')
    if mask.shape != (len(y), len(network.weights[1])):
        raise ValueError('Bad base dropout mask shape')
    base_loss, base_gradient = network.loss_gradient(x, y, mask, 0., weights)
    if arm == 'supplement':
        if supplement is None:
            raise ValueError('Supplement batch required')
        sx, sy, smask, sw = supplement
        if not len(sy) or smask.shape != (len(sy), len(network.weights[1])):
            raise ValueError('Nonempty supplement and aligned mask required')
        sup_loss, sup_gradient = network.loss_gradient(sx, sy, smask, 0., sw)
        a = float(supplement_fraction)
        loss = (1-a)*base_loss+a*sup_loss
        gradients = [(1-a)*g+a*sg for g, sg in zip(base_gradient, sup_gradient)]
    else:
        # .95*base + .05*base = base; keep control's exact numerical base scale.
        loss, gradients = base_loss, base_gradient
        sup_loss = None
    l2 = .5*weight_decay*sum(float(np.sum(w.astype(np.float64)**2)) for w in network.weights)
    gradients = [g+weight_decay*w for g, w in zip(gradients, network.weights)]
    return float(loss+l2), gradients, {'base_loss': float(base_loss),
                                     'supplement_loss': None if sup_loss is None else float(sup_loss),
                                     'l2': float(l2)}


def _selection(network, x, y):
    probabilities = np.concatenate([network.predict_proba(x[start:start+512])
                                    for start in range(0, len(y), 512)])
    return basic(y, probabilities)


def fit(arm, seed, recipe):
    cfg = check_protocol()
    folder = job_folder(arm, seed, recipe)
    absent([folder / 'TRAINING_STARTED.json', folder / 'network.npz',
            folder / 'train_results.json', folder / 'progress.jsonl'])
    # Existence means any accidental fit after evaluation/calibration fails closed.
    if (RUN / 'TRAINING_COMPLETE.json').exists() or (RUN / 'CALIBRATION_COMPLETE.json').exists():
        raise ValueError('Continuation stage already complete')
    parent = V24_MODEL / f'seed{seed}'
    parent_lock = read(parent / 'MODEL_LOCK.json')
    start_path = parent / f'{recipe}.npz'
    if sha(start_path) != parent_lock['files'][f'{recipe}.npz']:
        raise ValueError('V24 starting checkpoint changed')
    write(folder / 'TRAINING_STARTED.json', {
        'created_utc': now(), 'arm': arm, 'seed': seed, 'recipe': recipe,
        'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'starting_checkpoint_path': relative(start_path),
        'starting_checkpoint_sha256': sha(start_path), 'optimizer_reset': True})
    hp = cfg['training']
    x, y, weights, ux, uy, uw = training_data()
    sx = matrix('selection')
    sy = np.asarray(read(V17_RUN / 'cache/selection/INDEX.json')['labels'], np.int64)
    net = load_network(start_path, RECIPES[recipe], seed)
    initial_digest = weight_digest(net.weights)
    # All four RNG streams have fixed independent meanings. No supplemental draw
    # can consume base shuffle or base dropout randomness in either data arm.
    order_rng = np.random.default_rng(seed+260100)
    mask_rng = np.random.default_rng(seed+260200)
    supplement_rng = np.random.default_rng(seed+260300)
    supplement_mask_rng = np.random.default_rng(seed+260400)
    moments = [np.zeros_like(w) for w in net.weights]
    variances = [np.zeros_like(w) for w in net.weights]
    order_hash, mask_hash = hashlib.sha256(), hashlib.sha256()
    supplemental_indices_hash = hashlib.sha256()
    history, step, best_key, best_weights, best_epoch = [], 0, None, None, None
    started = time.perf_counter()
    with threadpool_limits(limits=hp['blas_threads_per_worker']):
        for epoch in range(hp['epochs']+1):
            losses, bases, supplements = [], [], []
            if epoch:
                order = order_rng.permutation(len(y))
                order_hash.update(order.astype('<i8').tobytes())
                for start in range(0, len(y), hp['batch_size']):
                    ix = order[start:start+hp['batch_size']]
                    mask = training_mask(mask_rng, len(ix), hp['hidden'], RECIPES[recipe])
                    mask_hash.update(mask.astype('<f4').tobytes())
                    extra = None
                    if arm == 'supplement':
                        # Uniform with replacement makes every gradient an unbiased
                        # estimate of the fixed mean-one supplemental objective.
                        ui = supplement_rng.integers(0, len(uy), size=hp['supplement_batch_size'])
                        umask = training_mask(supplement_mask_rng, len(ui), hp['hidden'], RECIPES[recipe])
                        supplemental_indices_hash.update(ui.astype('<i8').tobytes())
                        extra = (ux[ui], uy[ui], umask, uw[ui])
                    loss, gradients, parts = mixed_gradient(
                        net, x[ix], y[ix], mask, weights[ix], arm=arm,
                        supplement=extra, supplement_fraction=hp['supplement_fraction'],
                        weight_decay=hp['weight_decay'])
                    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients):
                        raise ArithmeticError('Nonfinite continuation loss/gradient')
                    step += 1
                    adam_update(net.weights, gradients, moments, variances, step, hp['learning_rate'])
                    losses.append(loss*len(ix)); bases.append(parts['base_loss']*len(ix))
                    if parts['supplement_loss'] is not None:
                        supplements.append(parts['supplement_loss']*len(ix))
            metrics = _selection(net, sx, sy)
            key = (-metrics['macro_f1_full5'], metrics['nll'], epoch)
            if best_key is None or key < best_key:
                best_key, best_weights, best_epoch = key, [w.copy() for w in net.weights], epoch
            record = {'epoch': epoch, 'step': step,
                      'selection_macro_f1': metrics['macro_f1_full5'],
                      'selection_nll': metrics['nll'],
                      'selection_attack_misses': metrics['attack_misses']['count'],
                      'selection_false_alarms': metrics['false_alarms']['count'],
                      'weighted_training_loss_with_l2': sum(losses)/len(y) if losses else None,
                      'base_training_loss': sum(bases)/len(y) if bases else None,
                      'supplement_training_loss': sum(supplements)/len(y) if supplements else None,
                      'elapsed_seconds': time.perf_counter()-started}
            history.append(record)
            # The directory was reserved with TRAINING_STARTED; only this job
            # owns the append-only progress stream. Reruns fail before reaching it.
            with (folder / 'progress.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, allow_nan=False)+'\n')
            print('V26_EPOCH', arm, seed, recipe, epoch,
                  'F1', round(metrics['macro_f1_full5'], 6), flush=True)
    expected_updates = hp['epochs']*((len(y)+hp['batch_size']-1)//hp['batch_size'])
    if step != expected_updates or len(history) != hp['epochs']+1:
        raise AssertionError('Registered update budget incomplete')
    save_npz(folder / 'network.npz', **{f'w{i}': w for i, w in enumerate(best_weights)})
    result = {'schema': 'v26-training-job-1', 'created_utc': now(),
              'arm': arm, 'seed': seed, 'recipe': recipe, 'dropout_training': RECIPES[recipe],
              'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
              'starting_checkpoint_path': relative(start_path),
              'starting_checkpoint_sha256': sha(start_path),
              'initial_weights_sha256': initial_digest,
              'base_order_sha256': order_hash.hexdigest(),
              'base_masks_sha256': mask_hash.hexdigest(),
              'supplement_indices_sha256': supplemental_indices_hash.hexdigest() if arm == 'supplement' else None,
              'selected_epoch': best_epoch, 'selected_macro_f1': -best_key[0],
              'selected_nll': best_key[1], 'updates': step, 'epochs_completed': hp['epochs'],
              'weights_sha256': sha(folder / 'network.npz'),
              'wall_seconds': time.perf_counter()-started, 'history': history,
              'optimizer_reset': True, 'checkpoint_candidates': list(range(hp['epochs']+1)),
              'selection_role': 'legacy_selection_only', 'new_data_role': 'fit_only'}
    write(folder / 'train_results.json', result)
    print('V26_JOB_COMPLETE', arm, seed, recipe, flush=True)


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
                if record['protocol_sha256'] != protocol_sha or record['epochs_completed'] != cfg['training']['epochs']:
                    raise ValueError('Incomplete or wrong-protocol training')
                if sha(folder / 'network.npz') != record['weights_sha256']:
                    raise ValueError('Changed chosen checkpoint')
                if sha(ROOT / record['starting_checkpoint_path']) != record['starting_checkpoint_sha256']:
                    raise ValueError('Changed starting checkpoint')
                records[(arm, seed, recipe)] = record
    for seed in SEEDS:
        for recipe in RECIPES:
            control, supplement = [records[(arm, seed, recipe)] for arm in ARMS]
            for key in ('starting_checkpoint_sha256', 'initial_weights_sha256',
                        'base_order_sha256', 'base_masks_sha256', 'updates', 'epochs_completed'):
                if control[key] != supplement[key]:
                    raise ValueError('Paired condition differs: ' + key)
    if require_complete:
        complete = read(RUN / 'TRAINING_COMPLETE.json')
        if complete['protocol_sha256'] != protocol_sha or len(complete['jobs']) != 12:
            raise ValueError('All 12 fits must be complete')
        for relpath, digest in complete['jobs'].items():
            if sha(ROOT / relpath) != digest:
                raise ValueError('Changed training receipt')
    return cfg, records


def complete_training():
    absent([RUN / 'TRAINING_COMPLETE.json'])
    _, records = training_state(require_complete=False)
    write(RUN / 'TRAINING_COMPLETE.json', {
        'schema': 'v26-training-complete-1', 'created_utc': now(),
        'protocol_sha256': sha(RUN / 'PROTOCOL.json'),
        'jobs': {relative(job_folder(arm, seed, recipe) / 'train_results.json'):
                 sha(job_folder(arm, seed, recipe) / 'train_results.json')
                 for arm, seed, recipe in records},
        'paired_initialization_order_base_masks_and_budget_checked': True,
        'all_fits_before_calibration': True})
