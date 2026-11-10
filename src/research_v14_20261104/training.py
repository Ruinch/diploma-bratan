"""Predeclared supplemental loss weights and guarded checkpoint selection."""
from collections import Counter
from time import perf_counter
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from src.review_policy_v9_20261103.calibration import nll64
from .modeling import Network, CLASSES


def weights_for(old_rows, n_http, supplement):
    counts = Counter(r['label'] for r in old_rows[:n_http])
    factors = {c: (n_http / (5 * counts[c])) ** .25 for c in CLASSES}
    old = np.asarray([factors[r['label']] * (.25 if r.get('input_unit') == 'payload' else 1.)
                      for r in old_rows], dtype=np.float64)
    sizes = Counter(r['ancestry_family'] for r in supplement)
    new = np.asarray([factors[r['label']] * r['reliability'] / sizes[r['ancestry_family']]
                      for r in supplement], dtype=np.float64)
    new *= (.01 * old.sum()) / new.sum()
    weights = np.concatenate([old, new])
    info = {'old_class_factors': factors, 'old_class_counts': dict(counts),
            'weak_multiplier': .25, 'auxiliary_to_old_raw_sum': float(new.sum() / old.sum()),
            'auxiliary_raw_sum': float(new.sum()), 'old_raw_sum': float(old.sum()),
            'family_weight_sum': {f: float(sum(w for r, w in zip(supplement, new) if r['ancestry_family'] == f)) for f in sizes},
            'reliability': {'published_test_expectation_not_observed': .25, 'controlled_synthetic_inert_normal': .10},
            'normalization': 'shared global mean1 for LR/MLP/MC; mini-batch gradients normalize within batch as V13',
            'old_weight_rescale_vs_V13': float((len(old_rows) + len(supplement)) / (1.01 * len(old_rows))),
            'regularization_caveat': 'New global mean changes old absolute sample weights and LR regularization scale; not an isolated new-row causal comparison',
            'not_independent_count': True}
    weights /= weights.mean()
    return weights, info


def selection_record(y, p, new_p, floor):
    f1 = float(f1_score(y, p.argmax(1), labels=range(5), average='macro', zero_division=0))
    return {'macro_f1': f1, 'nll64': nll64(y, p),
            'normal_selection_false_alarms': int((new_p.argmax(1) != 0).sum()),
            'normal_selection_n': len(new_p), 'eligible': bool(f1 >= floor)}


def selection_key(record, order):
    if record['eligible']:
        return (0, record['normal_selection_false_alarms'], -record['macro_f1'], record['nll64'], order)
    return (1, 0, -record['macro_f1'], record['nll64'], order)


def train_lr(x, y, xs, ys, xn, weights, budget, floor):
    history = []
    best = None
    for c in budget['C']:
        start = perf_counter()
        model = LogisticRegression(C=c, max_iter=400, tol=1e-4, solver='lbfgs', random_state=17)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(x, y, sample_weight=weights)
        record = selection_record(ys, model.predict_proba(xs), model.predict_proba(xn), floor)
        record.update(C=c, wall_seconds=perf_counter() - start, n_iter=model.n_iter_.tolist(),
                      warnings=[str(w.message) for w in caught])
        history.append(record)
        key = selection_key(record, c)
        if best is None or key < best[0]:
            best = (key, model, c)
        print('V14_LR', record, flush=True)
    return best[1], best[2], history


def train_network(x, y, xs, ys, xn, weights, seed, budget, parent_dim, floor):
    model = Network.paired_initialize(x.shape[1], parent_dim, budget['hidden'], budget['dropout'], seed)
    rng = np.random.default_rng(seed + 1000)
    first = [np.zeros_like(w) for w in model.weights]
    second = [np.zeros_like(w) for w in model.weights]
    step = stale = 0
    best = None
    saved = None
    history = []
    started = perf_counter()
    for epoch in range(budget['epochs']):
        order = rng.permutation(len(y))
        losses = []
        for start in range(0, len(y), budget['batch_size']):
            ix = order[start:start + budget['batch_size']]
            mask = (rng.random((len(ix), budget['hidden'])) >= budget['dropout']).astype(np.float32) / (1 - budget['dropout'])
            loss, gradients = model.loss_gradient(x[ix], y[ix], mask, budget['weight_decay'], weights[ix])
            step += 1
            if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients):
                raise ArithmeticError('Nonfinite V14 fit')
            for i, gradient in enumerate(gradients):
                first[i] *= .9
                first[i] += .1 * gradient
                second[i] *= .999
                second[i] += .001 * gradient * gradient
                model.weights[i] -= budget['lr'] * (first[i] / (1 - .9 ** step)) / (np.sqrt(second[i] / (1 - .999 ** step)) + 1e-8)
            losses.append(loss)
        record = selection_record(ys, model.predict_proba(xs), model.predict_proba(xn), floor)
        record.update(epoch=epoch + 1, stable_regularized_CE=float(np.mean(losses)))
        history.append(record)
        key = selection_key(record, epoch + 1)
        if best is None or key < best:
            best, saved, selected, stale = key, [w.copy() for w in model.weights], epoch + 1, 0
        else:
            stale += 1
        print('V14_MLP', seed, record, flush=True)
        # Do not stop four early ineligible epochs before the original quality floor.
        if best[0] == 0 and stale >= budget['patience']:
            break
    model.weights = saved
    return model, {'seed': seed, 'selected_epoch': selected, 'history': history,
                   'wall_seconds': perf_counter() - started, 'selection_floor': floor,
                   'selected_eligible': best[0] == 0}
