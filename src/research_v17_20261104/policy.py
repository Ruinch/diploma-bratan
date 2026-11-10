"""Selection-only alarm scores, typed uncertainty units and equal-budget diagnostics."""
import hashlib
import numpy as np
from src.research_v16_20261104.decision import (normal_budget, cutoff_with_extra_budget, counts, make_policy, choice_key)


def alarm(p, mi, policy):
    base = np.asarray(p).argmax(1) != 0
    s = 1 - np.asarray(p)[:, 0]
    if policy['kind'] == 'MI':
        if mi is None:
            raise ValueError('MI policy requires raw MI')
        return base | (mi > policy['probability_cutoff']['threshold'])
    result = base | (s > policy['probability_cutoff']['threshold'])
    if policy['kind'] == 'SMI':
        result |= mi > policy['mi_cutoff']['threshold']
    return result


def candidates(y, p, mi, basis_points=100):
    base = p.argmax(1) != 0; s = 1-p[:, 0]
    choices = [make_policy(y, base, s, kind='S', basis_points=basis_points)]
    if mi is not None:
        choices.append(make_policy(y, base, mi, kind='MI', basis_points=basis_points))
        budget = normal_budget(y, base, basis_points); k = budget['remaining']
        c = {'kind': 'SMI', 'normal_budget': budget,
             'probability_cutoff': cutoff_with_extra_budget(y, base, s, k//2),
             'mi_cutoff': cutoff_with_extra_budget(y, base, mi, k-k//2)}
        c['selection_metrics'] = counts(y, base, alarm(p, mi, c))
        c['eligible'] = bool(budget['feasible'] and c['selection_metrics']['normal_false_alarms'] <= budget['total_allowed'])
        choices.append(c)
    for c in choices:
        c['units'] = {'S': 'one_minus_calibrated_Pnormal', 'MI': 'raw_mutual_information_nats'}
        c['extra_route'] = 'review_unknown_type_not_human_resolved'
    ix = min(range(len(choices)), key=lambda i: choice_key(choices[i], i))
    return {'candidates': choices, 'selected_index': ix, 'selected': choices[ix]}


def exact_review(y, p, scores, ids, fraction):
    # Higher uncertainty is reviewed; SHA only makes equal-score budget diagnostic reproducible.
    n = len(y); k = int(np.floor(n*fraction))
    tie = np.asarray([hashlib.sha256(str(v).encode()).hexdigest() for v in ids])
    order = np.lexsort((tie, np.asarray(scores)))
    accepted = order[:n-k]
    pred = p.argmax(1)
    return {'review_count': k, 'automatic_count': len(accepted),
            'accepted_errors': int((pred[accepted] != y[accepted]).sum()),
            'accepted_attack_misses': int(((y[accepted] != 0) & (pred[accepted] == 0)).sum()),
            'accepted_normal_FA': int(((y[accepted] == 0) & (pred[accepted] != 0)).sum()),
            'remaining_error_rate': float((pred[accepted] != y[accepted]).mean()),
            'scope': 'Exact topK diagnostic with SHA tie-break, not frozen deployed threshold or resolved review'}
