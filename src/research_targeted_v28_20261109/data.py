"""Admitted full HTTP supplement, frozen features, explicit risk distribution."""
from collections import defaultdict
import json
import joblib
import numpy as np
from scipy import sparse
from .common import *
from src.research_mlp_v24_20261109.data import matrix
from src.research_repair_v26_20261109.data import input_text, role_data


def balanced_distribution(rows, sampling):
    """Equal semantic families inside each predeclared class mass.

    A component is an ancestry/application proxy, not an independent observed
    application or an equal-mass sampling stratum. Semantic family identity is
    the tuple(component, family); all such families in a class share its mass
    equally. Source metadata chooses fit sampling only; method/url/body alone
    enter the frozen feature transform.
    """
    mass = sampling['class_mass']
    allowed = {'normal', 'command_injection', 'path_traversal'}
    if (not mass or not set(mass) <= allowed or
            any(not np.isfinite(v) or v <= 0 for v in mass.values()) or
            not np.isclose(sum(mass.values()), 1., atol=1e-12, rtol=0)):
        raise ValueError('Positive finite predeclared class mass must sum to one')
    component_key, family_key = sampling['component_field'], sampling['family_field']
    if not rows or set(r['label'] for r in rows) != set(mass):
        raise ValueError('Sampling class support differs from admitted rows')
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen = set()
    for i, row in enumerate(rows):
        if row['id'] in seen:
            raise ValueError('Duplicate supplemental ID')
        seen.add(row['id'])
        component, family = row[component_key], row[family_key]
        if not isinstance(component, str) or not component or not isinstance(family, str) or not family:
            raise ValueError('Nonempty textual component and family required')
        groups[row['label']][component][family].append(i)
    q = np.zeros(len(rows), np.float64)
    audit = {}
    for label, components in sorted(groups.items()):
        n_families = sum(len(families) for families in components.values())
        audit[label] = {}
        for component, families in sorted(components.items()):
            audit[label][component] = {'rows': sum(map(len, families.values())),
                'families': len(families),
                'mass': float(mass[label]*len(families)/n_families)}
            for family, ix in sorted(families.items()):
                q[ix] = mass[label]/n_families/len(ix)
    if not np.isfinite(q).all() or (q <= 0).any() or not np.isclose(q.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError('Invalid supplemental sampling probabilities')
    # One global normalization removes only round-off, not class/family design.
    q /= q.sum()
    return q, {'formula': 'class_mass[c]/n_semantic_families[c]/n_rows[c,component,family]',
               'semantic_family_identity': 'tuple(component,family)',
               'equal_component_mass': False,
               'sampling': sampling, 'by_class_component': audit,
               'q_min': float(q.min()), 'q_max': float(q.max()), 'q_sum': float(q.sum()),
               'unit_importance_weight_after_q_sampling': True}


def supplemental_rows(cfg):
    binding = cfg['supplement']
    for key in ('manifest', 'fit'):
        if sha(ROOT/binding[key+'_path']) != binding[key+'_sha256']:
            raise ValueError('Changed supplemental '+key)
    manifest = read(ROOT/binding['manifest_path'])
    if manifest.get('admission', {}).get('fit_admitted') is not True:
        raise ValueError('Supplement not admitted for fitting')
    entry = manifest.get('files', {}).get(Path(binding['fit_path']).name)
    digest = entry.get('sha256') if isinstance(entry, dict) else entry
    if digest != binding['fit_sha256']:
        raise ValueError('Admission manifest does not bind fit file')
    # Iterate physical LF: literal U+2028/2029 in JSON strings are not records.
    with (ROOT/binding['fit_path']).open(encoding='utf-8-sig', newline='') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Nonempty unique supplemental identities required')
    for row in rows:
        input_text(row)
        if row.get('input_unit', 'http') != 'http':
            raise ValueError('New supplement must contain full HTTP only')
    return rows


def prepare():
    """Transform only new fit data and verify all unchanged cached roles."""
    absent([RUN/'REUSE.json', RUN/'supplement_features.npz', RUN/'supplement_arrays.npz'])
    cfg = read(RUN/'PROTOCOL.json')
    rows = supplemental_rows(cfg)
    q, qaudit = balanced_distribution(rows, cfg['supplement_sampling'])
    parent = read(V24_RUN/'REUSE.json')
    ref = V24_MODEL/'feature_reference.joblib'
    if sha(ref) != parent['feature_reference_sha256'] or sha(V24_RUN/'fit_arrays.npz') != parent['fit_arrays_sha256']:
        raise ValueError('Changed frozen features or admitted base arrays')
    from src.research_repair_v26_20261109.common import check_protocol as check_parent
    check_parent()
    features = joblib.load(ref)['features']
    output = features.transform([input_text(row) for row in rows])
    sx = sparse.csr_matrix(output[0] if isinstance(output, tuple) else output, dtype=np.float32)
    if sx.shape != (len(rows), 56798) or not np.isfinite(sx.data).all():
        raise ValueError('Unexpected supplemental feature shape/values')
    with physical(RUN/'supplement_features.npz').open('xb') as handle:
        sparse.save_npz(handle, sx, compressed=True)
    save_npz(RUN/'supplement_arrays.npz', labels=np.asarray([CLASSES.index(r['label']) for r in rows], np.int64),
             q=q, ids=np.asarray([opaque(r['id']) for r in rows]))
    roles = {}
    for role in ('fit', 'selection', 'calibration', 'internal', 'external'):
        x = matrix(role, verify=True)
        index = read(V17_RUN/'cache'/role/'INDEX.json')
        if x.shape != (len(index['labels']), 56798):
            raise ValueError('Unexpected frozen matrix shape')
        roles[role] = {'n': len(index['labels']), 'shape': list(x.shape),
            'index_sha256': sha(V17_RUN/'cache'/role/'INDEX.json'), 'matrix': index['matrices']['prefix']}
        del x
    starts = {}
    for seed in SEEDS:
        for recipe in RECIPES:
            path = starting_checkpoint(seed, recipe)
            starts[f'{seed}/{recipe}'] = {'path': relative(path), 'sha256': sha(path)}
    write(RUN/'REUSE.json', {'schema': 'v28-prepared-1', 'created_utc': now(),
        'feature_reference_path': relative(ref), 'feature_reference_sha256': sha(ref),
        'parent_reuse_sha256': sha(V24_RUN/'REUSE.json'),
        'parent_fit_arrays_sha256': sha(V24_RUN/'fit_arrays.npz'),
        'V26_parent_protocol_sha256': sha(V26_RUN/'PROTOCOL.json'),
        'V26_training_complete_sha256': sha(V26_RUN/'TRAINING_COMPLETE.json'),
        'starting_checkpoints': starts, 'roles': roles, 'fit_n': 99480,
        'fit_units': {'original_http': 68044, 'admitted_v14_http': 285, 'weak_payload': 31151},
        'supplement': cfg['supplement'], 'supplement_count': len(rows),
        'supplement_class_counts': {c: sum(r['label'] == c for r in rows) for c in CLASSES},
        'supplement_sampling_audit': qaudit,
        'supplement_features_sha256': sha(RUN/'supplement_features.npz'),
        'supplement_arrays_sha256': sha(RUN/'supplement_arrays.npz'),
        'feature_dimension': 56798, 'transform_fitted_again': False,
        'input_fields': ['method', 'url', 'body'], 'metadata_not_in_features': True,
        'supplement_role': 'fit_only', 'V26_synthetic_supplement_used': False})


def training_data():
    reuse = read(RUN/'REUSE.json')
    cfg = read(RUN/'PROTOCOL.json')
    if (reuse['supplement'] != cfg['supplement'] or
        reuse['supplement_sampling_audit']['sampling'] != cfg['supplement_sampling']):
        raise ValueError('Final protocol differs from prepared supplemental distribution')
    for path, key in ((V24_RUN/'fit_arrays.npz', 'parent_fit_arrays_sha256'),
                      (RUN/'supplement_arrays.npz', 'supplement_arrays_sha256'),
                      (RUN/'supplement_features.npz', 'supplement_features_sha256')):
        if sha(path) != reuse[key]:
            raise ValueError('Changed prepared input '+str(path))
    with np.load(V24_RUN/'fit_arrays.npz', allow_pickle=False) as z:
        y, w = z['labels'].copy(), z['weights'].copy()
    with np.load(RUN/'supplement_arrays.npz', allow_pickle=False) as z:
        sy, q = z['labels'].copy(), z['q'].copy()
    x, sx = matrix('fit'), sparse.load_npz(RUN/'supplement_features.npz')
    if x.shape != (len(y), 56798) or len(y) != 99480 or sx.shape != (len(sy), 56798):
        raise ValueError('Prepared base/supplement shape mismatch')
    if not np.isfinite(w).all() or (w <= 0).any() or not np.isclose(w.mean(), 1.):
        raise ValueError('Invalid original globally mean-one weights')
    if q.shape != sy.shape or not np.isfinite(q).all() or (q <= 0).any() or not np.isclose(q.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError('Invalid prepared supplemental q')
    return x, y, w, sx, sy, q
