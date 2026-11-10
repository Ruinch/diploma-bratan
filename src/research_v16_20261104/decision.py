"""Binary alarm decisions, strict whole-score tie handling and honest routing."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

CLASSES = ('normal', 'sqli', 'xss', 'command_injection', 'path_traversal')


def checked(y, base, score):
    y, base, score = np.asarray(y), np.asarray(base, dtype=bool), np.asarray(score, dtype=np.float64)
    if y.ndim != 1 or base.shape != y.shape or score.shape != y.shape or not np.isfinite(score).all():
        raise ValueError('Aligned finite one-dimensional arrays required')
    if not np.issubdtype(y.dtype, np.integer) or (y < 0).any() or (y > 4).any() or not (y == 0).any():
        raise ValueError('Five canonical classes including normal required')
    return y, base, score


def cutoff_with_extra_budget(y, base, score, extra_budget):
    y, base, score = checked(y, base, score)
    if not isinstance(extra_budget, (int, np.integer)) or extra_budget < 0:
        raise ValueError('Nonnegative integer extra false-alarm budget required')
    eligible = score[(y == 0) & ~base]
    if not len(eligible):
        tau = float(score.max())
    elif extra_budget >= len(eligible):
        tau = float(np.nextafter(eligible.min(), -np.inf))
    else:
        tau = float(np.sort(eligible)[::-1][extra_budget])
    alarm = base | (score > tau)
    added = int(((y == 0) & ~base & alarm).sum())
    assert added <= extra_budget
    return {'threshold': tau, 'operator': '>', 'requested_extra_budget': int(extra_budget),
            'used_extra_false_alarms': added, 'unused_due_to_ties': int(extra_budget - added)}


def normal_budget(y, base, basis_points):
    y = np.asarray(y)
    base = np.asarray(base, dtype=bool)
    if not isinstance(basis_points, int) or not 0 < basis_points < 10000:
        raise ValueError('Integer basis-point FPR budget required')
    total = int((y == 0).sum()) * basis_points // 10000
    fixed = int(((y == 0) & base).sum())
    return {'normal_n': int((y == 0).sum()), 'total_allowed': total, 'baseline_FA': fixed,
            'remaining': max(0, total - fixed), 'feasible': fixed <= total, 'basis_points': basis_points}


def alarm_for(base, score_p, margin, policy):
    base = np.asarray(base, dtype=bool)
    alarm = base.copy()
    for key, score in (('probability_cutoff', score_p), ('binary_cutoff', margin)):
        if key in policy:
            values = np.asarray(score, dtype=np.float64)
            if values.shape != base.shape or not np.isfinite(values).all():
                raise ValueError('Finite aligned alarm score required')
            alarm |= values > policy[key]['threshold']
    assert np.all(alarm[base])
    return alarm


def counts(y, base, alarm):
    y, base, alarm = np.asarray(y), np.asarray(base, dtype=bool), np.asarray(alarm, dtype=bool)
    if y.shape != base.shape or y.shape != alarm.shape or not np.all(alarm[base]):
        raise ValueError('Alarm must preserve every baseline positive')
    n0, na = int((y == 0).sum()), int((y != 0).sum())
    missed, fp = int(((y != 0) & ~alarm).sum()), int(((y == 0) & alarm).sum())
    extra = ~base & alarm
    class_misses = {CLASSES[c]: {'support': int((y == c).sum()), 'misses': int(((y == c) & ~alarm).sum()),
                               'miss_rate': float((~alarm[y == c]).mean()) if (y == c).any() else None}
                    for c in range(1, 5)}
    rates = [v['miss_rate'] for v in class_misses.values() if v['support']]
    return {'rows': len(y), 'normal_n': n0, 'attack_n': na, 'attack_missed_as_normal': missed,
            'normal_false_alarms': fp, 'attack_miss_rate': missed / na if na else None,
            'normal_FPR': fp / n0 if n0 else None, 'worst_class_miss_rate': max(rates) if rates else None,
            'per_class': class_misses, 'extra_referrals': int(extra.sum()),
            'extra_referral_rate': float(extra.mean()),
            'extra_true_attacks_flagged': int((extra & (y != 0)).sum()),
            'extra_normal_flagged': int((extra & (y == 0)).sum()),
            'benign_automatic_normal_rate': float((~alarm[y == 0]).mean()) if n0 else None,
            'alarm_is_binary_estimate': True, 'extra_type_unknown_not_human_resolved': True}


def make_policy(y, base, score_p, margin=None, *, kind='S', basis_points=100):
    y, base, score_p = checked(y, base, score_p)
    budget = normal_budget(y, base, basis_points)
    k = budget['remaining']
    policy = {'kind': kind, 'normal_budget': budget}
    if kind in ('S', 'MI'):
        policy['probability_cutoff'] = cutoff_with_extra_budget(y, base, score_p, k)
    elif kind == 'B':
        policy['binary_cutoff'] = cutoff_with_extra_budget(y, base, margin, k)
    elif kind == 'D':
        policy['probability_cutoff'] = cutoff_with_extra_budget(y, base, score_p, k // 2)
        policy['binary_cutoff'] = cutoff_with_extra_budget(y, base, margin, k - k // 2)
    else:
        raise ValueError('Unknown alarm policy')
    alarm = alarm_for(base, score_p, margin, policy)
    m = counts(y, base, alarm)
    policy['selection_metrics'] = m
    policy['eligible'] = bool(budget['feasible'] and m['normal_false_alarms'] <= budget['total_allowed'])
    return policy


def choice_key(policy, order):
    m = policy['selection_metrics']
    return (not policy['eligible'], m['worst_class_miss_rate'], m['attack_missed_as_normal'],
            m['normal_false_alarms'], order)


def fit_platt(margin, y):
    margin, y = np.asarray(margin, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if margin.ndim != 1 or margin.shape != y.shape or not np.isfinite(margin).all() or set(np.unique(y)) != {0., 1.}:
        raise ValueError('Finite binary calibration data required')
    def loss_grad(v):
        a, b = np.exp(v[0]), v[1]
        z = a * margin + b
        residual = expit(z) - y
        return float(np.mean(np.logaddexp(0., z) - y * z)), np.asarray([np.mean(residual * a * margin), residual.mean()])
    result = minimize(loss_grad, np.zeros(2), jac=True, method='L-BFGS-B', bounds=[(-8., 8.), (-50., 50.)])
    if not result.success:
        raise ArithmeticError('Positive-slope Platt calibration failed: ' + str(result.message))
    return {'a': float(np.exp(result.x[0])), 'b': float(result.x[1]), 'NLL': float(result.fun),
            'decision_uses_raw_margin': True, 'role': 'old_calibration', 'rows': len(y)}


def platt_probability(margin, fitted):
    return expit(fitted['a'] * np.asarray(margin, dtype=np.float64) + fitted['b'])
