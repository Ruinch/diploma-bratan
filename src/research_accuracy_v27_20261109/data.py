"""Reuse the admitted V24 base only; no V26 synthetic or evaluation fit rows."""
import numpy as np
from .common import *
from src.research_mlp_v24_20261109.data import matrix
from src.research_repair_v26_20261109.data import input_text, role_data


def prepare():
    """Hash frozen matrices and six starting networks; never fit or copy a transform."""
    absent([RUN / 'REUSE.json'])
    from src.research_repair_v26_20261109.common import check_protocol as check_parent
    check_parent()
    parent = read(V24_RUN / 'REUSE.json')
    if sha(V24_RUN / 'fit_arrays.npz') != parent['fit_arrays_sha256']:
        raise ValueError('Parent fit arrays changed')
    feature_path = V24_MODEL / 'feature_reference.joblib'
    if sha(feature_path) != parent['feature_reference_sha256']:
        raise ValueError('Frozen feature transform changed')
    roles = {}
    for role in ('fit', 'selection', 'calibration', 'internal', 'external'):
        x = matrix(role, verify=True)
        index = read(V17_RUN / 'cache' / role / 'INDEX.json')
        if x.shape != (len(index['labels']), 56798):
            raise ValueError('Unexpected frozen matrix shape')
        roles[role] = {'n': len(index['labels']), 'shape': list(x.shape),
                       'index_sha256': sha(V17_RUN / 'cache' / role / 'INDEX.json'),
                       'matrix': index['matrices']['prefix']}
        del x
    starts = {}
    for seed in SEEDS:
        for recipe in RECIPES:
            path = starting_checkpoint(seed, recipe)
            starts[f'{seed}/{recipe}'] = {'path': relative(path), 'sha256': sha(path)}
    with np.load(V24_RUN / 'fit_arrays.npz', allow_pickle=False) as arrays:
        y, weights = arrays['labels'], arrays['weights']
        if len(y) != 99480 or not np.isclose(weights.mean(), 1.):
            raise ValueError('Unexpected base count or global risk scale')
        counts = dict(zip(CLASSES, np.bincount(y, minlength=5).tolist()))
    write(RUN / 'REUSE.json', {
        'schema': 'v27-prepared-1', 'created_utc': now(),
        'feature_reference_path': relative(feature_path),
        'feature_reference_sha256': sha(feature_path),
        'parent_reuse_sha256': sha(V24_RUN / 'REUSE.json'),
        'parent_fit_arrays_sha256': sha(V24_RUN / 'fit_arrays.npz'),
        'V26_parent_protocol_sha256': sha(V26_RUN / 'PROTOCOL.json'),
        'V26_training_complete_sha256': sha(V26_RUN / 'TRAINING_COMPLETE.json'),
        'starting_checkpoints': starts, 'roles': roles,
        'fit_n': 99480, 'fit_class_counts': counts,
        'fit_units': {'original_http': 68044, 'admitted_v14_http': 285, 'weak_payload': 31151},
        'feature_dimension': 56798, 'transform_fitted_again': False,
        'new_fit_rows': 0, 'V26_synthetic_supplement_used': False,
        'input_fields': ['method', 'url', 'body'],
        'legacy_payload_units_preserved_as_original_risk_not_HTTP': True,
    })


def training_data():
    reuse = read(RUN / 'REUSE.json')
    if sha(V24_RUN / 'fit_arrays.npz') != reuse['parent_fit_arrays_sha256']:
        raise ValueError('Changed base fit labels/weights')
    with np.load(V24_RUN / 'fit_arrays.npz', allow_pickle=False) as arrays:
        y, weights = arrays['labels'].copy(), arrays['weights'].copy()
    x = matrix('fit')
    if x.shape != (len(y), 56798) or len(y) != 99480:
        raise ValueError('Base matrix/label shape mismatch')
    if not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.mean(), 1.):
        raise ValueError('Unexpected globally normalized base risk')
    return x, y, weights
