"""Fixed global mixture objective, paired RNG streams and misses-first selection."""
import copy
from collections import Counter
from time import perf_counter
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from src.review_policy_v9_20261103.calibration import nll64
from .modeling import CLASSES


def auxiliary_distribution(rows):
    families = {c: {r['ancestry_family'] for r in rows if r['label'] == c} for c in CLASSES}
    assert all(families.values()), 'Every target class requires an admitted family'
    sizes = Counter(r['ancestry_family'] for r in rows)
    assert all(len({r['label'] for r in rows if r['ancestry_family'] == f}) == 1 for f in sizes)
    q = np.asarray([1. / (len(CLASSES) * len(families[r['label']]) * sizes[r['ancestry_family']])
                    for r in rows], dtype=np.float64)
    q /= q.sum()
    return q


def lr_weights(base_weights, q, alpha):
    base_weights = np.asarray(base_weights, dtype=np.float64)
    assert 0 < alpha < 1 and np.isfinite(base_weights).all() and (base_weights > 0).all()
    assert np.isclose(q.sum(), 1.)
    weights = np.concatenate([(1 - alpha) * base_weights, alpha * base_weights.sum() * q])
    assert np.isclose(weights.sum(), base_weights.sum())
    return weights


def selection_record(y, p, floor, fa_cap):
    pred = p.argmax(1)
    f1 = float(f1_score(y, pred, labels=range(5), average='macro', zero_division=0))
    fa = int(((y == 0) & (pred != 0)).sum())
    miss = int(((y != 0) & (pred == 0)).sum())
    return {'macro_f1': f1, 'nll64': nll64(y, p), 'normal_false_alarms': fa,
            'attack_missed_as_normal': miss, 'eligible': bool(f1 >= floor and fa <= fa_cap)}


def selection_key(record, order):
    return (0 if record['eligible'] else 1,
            record['attack_missed_as_normal'], record['normal_false_alarms'],
            -record['macro_f1'], record['nll64'], order)


def fit_lr(x, y, xs, ys, weights, budget, floor, fa_cap, arm):
    best = None
    history = []
    for c in budget['C']:
        started = perf_counter()
        model = LogisticRegression(C=c, max_iter=400, tol=1e-4, solver='lbfgs', random_state=17)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(x, y, sample_weight=weights)
        record = selection_record(ys, model.predict_proba(xs), floor, fa_cap)
        record.update(C=c, wall_seconds=perf_counter() - started, n_iter=model.n_iter_.tolist(),
                      warnings=[str(w.message) for w in caught])
        history.append(record)
        key = selection_key(record, c)
        if best is None or key < best[0]:
            best = (key, model, c)
        print('V15_LR', arm, record, flush=True)
    return best[1], best[2], {'history': history, 'selected_C': best[2], 'selected_eligible': best[0][0] == 0,
                            'fallback_if_none_eligible': 'minimum misses, then false alarms, F1, NLL; research gate failed'}


def mixture_gradient(model, xb, yb, wb, n_base, total_base_weight, xa, ya, mask_b, mask_a,
                     alpha, weight_decay):
    # Inherited weighted gradient divides by a random batch sum. Undo it and use
    # the fixed empirical-risk denominator before mixing the two components.
    lb, gb = model.loss_gradient(xb, yb, mask_b, 0., wb)
    correction = n_base * float(np.sum(wb)) / (len(yb) * total_base_weight)
    la, ga = model.loss_gradient(xa, ya, mask_a, 0., None)
    gradients = [(1 - alpha) * correction * b + alpha * a + weight_decay * w
                 for b, a, w in zip(gb, ga, model.weights)]
    regularizer = .5 * weight_decay * sum(float(np.sum(w.astype(np.float64) ** 2)) for w in model.weights)
    loss = (1 - alpha) * correction * lb + alpha * la + regularizer
    return float(loss), gradients


def train(initial, x, y, weights, xa, ya, auxiliary_p, xs, ys, seed, budget, floor, fa_cap, arm):
    model = copy.deepcopy(initial)
    # Both arms reset Adam; only model weights, not optimizer states, were saved.
    order_rng = np.random.default_rng(seed + 150000)
    mask_rng = np.random.default_rng(seed + 151000)
    auxiliary_rng = np.random.default_rng(seed + 152000)
    first = [np.zeros_like(w) for w in model.weights]
    second = [np.zeros_like(w) for w in model.weights]
    step = 0
    total_weight = float(weights.sum())
    history = []
    record = selection_record(ys, model.predict_proba(xs), floor, fa_cap)
    record.update(epoch=0)
    history.append(record)
    best, saved, selected = selection_key(record, 0), [w.copy() for w in model.weights], 0
    started = perf_counter()
    for epoch in range(1, budget['epochs'] + 1):
        order = order_rng.permutation(len(y))
        losses = []
        for start in range(0, len(y), budget['batch_size']):
            ix = order[start:start + budget['batch_size']]
            ia = auxiliary_rng.choice(len(ya), size=budget['aux_batch_size'], replace=True, p=auxiliary_p)
            mb = (mask_rng.random((len(ix), 64)) >= .1).astype(np.float32) / .9
            ma = (mask_rng.random((len(ia), 64)) >= .1).astype(np.float32) / .9
            loss, gradients = mixture_gradient(model, x[ix], y[ix], weights[ix], len(y), total_weight,
                                               xa[ia], ya[ia], mb, ma, budget['alpha'], budget['weight_decay'])
            step += 1
            if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients):
                raise ArithmeticError('Nonfinite V15 continuation')
            for i, g in enumerate(gradients):
                first[i] *= .9
                first[i] += .1 * g
                second[i] *= .999
                second[i] += .001 * g * g
                model.weights[i] -= budget['lr'] * (first[i] / (1 - .9 ** step)) / (np.sqrt(second[i] / (1 - .999 ** step)) + 1e-8)
            losses.append(loss)
        record = selection_record(ys, model.predict_proba(xs), floor, fa_cap)
        record.update(epoch=epoch, regularized_mixture_loss=float(np.mean(losses)))
        history.append(record)
        key = selection_key(record, epoch)
        if key < best:
            best, saved, selected = key, [w.copy() for w in model.weights], epoch
        print('V15_MLP', arm, seed, record, flush=True)
    model.weights = saved
    return model, {'arm': arm, 'seed': seed, 'history': history, 'selected_epoch': selected,
                   'selected_eligible': best[0] == 0, 'wall_seconds': perf_counter() - started,
                   'epochs_completed': budget['epochs'], 'optimizer_states_reset': True}
