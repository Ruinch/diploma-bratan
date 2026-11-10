"""Only method/URL/body enter the frozen V17 transform; supplement is fit only."""
import json
import joblib
import numpy as np
from scipy import sparse
from .common import *
from src.research_mlp_v24_20261109.data import matrix


def input_text(row):
    obj = {key: row[key] for key in ('method', 'url', 'body')}
    if any(not isinstance(value, str) for value in obj.values()):
        raise ValueError('Request fields must be strings')
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def supplemental_rows(cfg):
    binding = cfg['supplement']
    for key in ('manifest', 'fit'):
        if sha(ROOT / binding[key + '_path']) != binding[key + '_sha256']:
            raise ValueError('Changed supplemental ' + key)
    manifest = read(ROOT / binding['manifest_path'])
    if manifest.get('admission', {}).get('fit_admitted') is not True:
        raise ValueError('Supplement is not admitted for fitting')
    named = manifest.get('files', {}).get(Path(binding['fit_path']).name)
    named_digest = named.get('sha256') if isinstance(named, dict) else named
    if named_digest != binding['fit_sha256']:
        raise ValueError('Supplement manifest does not bind the chosen fit file')
    rows = [json.loads(line) for line in (ROOT / binding['fit_path']).read_text(
        encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Nonempty supplement with unique IDs required')
    if set(row['label'] for row in rows) != {'normal', 'command_injection'}:
        raise ValueError('V26 supplement must contain only normal/CMDi')
    return rows


def prepare():
    """Deterministic preprocessing before final protocol freeze; never fit a transform."""
    absent([RUN / 'REUSE.json', RUN / 'supplement_features.npz',
            RUN / 'supplement_arrays.npz'])
    cfg = read(RUN / 'PROTOCOL.json')
    rows = supplemental_rows(cfg)
    refpath = V24_MODEL / 'feature_reference.joblib'
    parent = read(V24_RUN / 'REUSE.json')
    if sha(refpath) != parent['feature_reference_sha256']:
        raise ValueError('Parent feature transform changed')
    feature = joblib.load(refpath)['features']
    transformed = feature.transform([input_text(row) for row in rows])
    x = transformed[0] if isinstance(transformed, tuple) else transformed
    x = sparse.csr_matrix(x, dtype=np.float32)
    if x.shape != (len(rows), 56798) or not np.isfinite(x.data).all():
        raise ValueError('Frozen supplemental feature shape/value mismatch')
    destination = physical(RUN / 'supplement_features.npz')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as handle:
        sparse.save_npz(handle, x, compressed=True)
    labels = np.asarray([CLASSES.index(row['label']) for row in rows], np.int64)
    save_npz(RUN / 'supplement_arrays.npz', labels=labels,
             weights=np.ones(len(rows), np.float64),
             ids=np.asarray([opaque(row['id']) for row in rows]))
    if sha(V24_RUN / 'fit_arrays.npz') != parent['fit_arrays_sha256']:
        raise ValueError('Parent fit labels/weights changed')
    write(RUN / 'REUSE.json', {
        'schema': 'v26-prepared-1', 'created_utc': now(),
        'feature_reference_path': relative(refpath),
        'feature_reference_sha256': sha(refpath),
        'parent_reuse_sha256': sha(V24_RUN / 'REUSE.json'),
        'parent_fit_arrays_sha256': sha(V24_RUN / 'fit_arrays.npz'),
        'supplement_features_sha256': sha(destination),
        'supplement_arrays_sha256': sha(RUN / 'supplement_arrays.npz'),
        'supplement': cfg['supplement'], 'supplement_count': len(rows),
        'supplement_class_counts': dict(zip(CLASSES, np.bincount(labels, minlength=5).tolist())),
        'feature_dimension': 56798, 'transform_fitted_again': False,
        'supplement_role': 'fit_only', 'source_metadata_not_in_features': True,
    })


def training_data():
    reuse = read(RUN / 'REUSE.json')
    for path, key in ((V24_RUN / 'fit_arrays.npz', 'parent_fit_arrays_sha256'),
                      (RUN / 'supplement_arrays.npz', 'supplement_arrays_sha256'),
                      (RUN / 'supplement_features.npz', 'supplement_features_sha256')):
        if sha(path) != reuse[key]:
            raise ValueError('Changed prepared input: ' + str(path))
    with np.load(V24_RUN / 'fit_arrays.npz', allow_pickle=False) as arrays:
        y, weights = arrays['labels'].copy(), arrays['weights'].copy()
    with np.load(RUN / 'supplement_arrays.npz', allow_pickle=False) as arrays:
        sy, sw = arrays['labels'].copy(), arrays['weights'].copy()
    x = matrix('fit')
    sx = sparse.load_npz(RUN / 'supplement_features.npz')
    if x.shape != (len(y), 56798) or sx.shape != (len(sy), 56798):
        raise ValueError('Prepared matrix/label shape mismatch')
    if not np.isclose(weights.mean(), 1.) or not np.all(sw == 1):
        raise ValueError('Unexpected objective normalization')
    return x, y, weights, sx, sy, sw


def role_data(role):
    """Align opened legacy roles to numeric cache without creating old artifacts."""
    from src.research_mlp_v24_20261109.evaluation import _role
    return _role(role)
