"""Reuse fixed-normalizer math with matched auxiliary class masses in all four arms."""
from collections import Counter
import copy
import numpy as np
from src.research_v15_20261104.training import fit_lr, train, lr_weights, selection_record, selection_key


def distributions(base_rows, base_weights, extra):
    if not extra:
        raise ValueError('Nonempty admitted targeted supplement required')
    classes = sorted({r['label'] for r in extra})
    fam = {c: {r['mechanism_family'] for r in extra if r['label'] == c} for c in classes}
    sizes = Counter((r['label'], r['mechanism_family']) for r in extra)
    qnew = np.asarray([1/(len(classes)*len(fam[r['label']])*sizes[r['label'], r['mechanism_family']]) for r in extra], dtype=np.float64)
    qnew /= qnew.sum()
    qold = np.zeros(len(base_rows), dtype=np.float64)
    for c in classes:
        ix = np.asarray([r['label'] == c for r in base_rows])
        qold[ix] = base_weights[ix] / base_weights[ix].sum() / len(classes)
    if not np.isclose(qold.sum(), 1.) or not np.isclose(qnew.sum(), 1.):
        raise ArithmeticError('Auxiliary probabilities must sum to one')
    return qold, qnew


def initialize_network(parent, dimension):
    result = copy.deepcopy(parent)
    old = parent.weights[0]
    if dimension < old.shape[0]:
        raise ValueError('Cannot remove original coordinates')
    result.weights[0] = np.vstack([old.copy(), np.zeros((dimension-old.shape[0], old.shape[1]), dtype=np.float32)])
    return result
