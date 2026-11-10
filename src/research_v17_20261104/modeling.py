"""Matched point and coherent MC dropout outputs with explicit float64 UQ."""
from dataclasses import dataclass
from pathlib import Path
import json
import pickle
import numpy as np
from scipy.special import softmax
from src.review_policy_v9_20261103.calibration import probability64, temperature_scale64
from .common import ROOT, MODEL, RUN, CLASSES, ARMS, sha


def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    return -(p * np.log(np.maximum(p, np.finfo(np.float64).tiny))).sum(axis=-1)


def draws_for(network, x, draws=64, bank_seed=7151):
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or not 1 <= draws <= 4096:
        raise ValueError('Positive bounded integer draw count required')
    if not np.isfinite(network.dropout) or not 0 <= network.dropout < 1:
        raise ValueError('Finite dropout in [0,1) required')
    if x.ndim != 2 or not x.shape[0]:
        raise ValueError('Nonempty feature matrix required')
    bank = network.mask_bank(draws, bank_seed + int(network.seed))
    h = network.hidden(x)
    result = np.asarray([softmax(np.asarray((h * mask) @ network.weights[2] + network.weights[3], dtype=np.float64), axis=1)
                         for mask in bank], dtype=np.float64)
    return result


def summarize_draws(draws):
    p = np.asarray(draws, dtype=np.float64)
    if p.ndim != 3 or not p.shape[0] or not p.shape[1] or p.shape[2] < 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Finite nonnegative draws by rows by classes required')
    totals = p.sum(axis=2, keepdims=True)
    if not np.isfinite(totals).all() or (totals <= 0).any() or not np.allclose(totals, 1., atol=2e-6, rtol=0):
        raise ValueError('Positive finite simplex rows required')
    p = p / totals
    mean = p.mean(axis=0); mean /= mean.sum(axis=1, keepdims=True)
    eh = entropy(p).mean(axis=0); pe = entropy(mean)
    if np.min(pe - eh) < -1e-12:
        raise ArithmeticError('Negative mutual information beyond float64 tolerance')
    return {'probability': mean, 'mutual_information': np.maximum(pe - eh, 0.),
            'predictive_entropy': pe, 'expected_conditional_entropy': eh,
            'class_variance': np.mean((p - mean[None, :, :]) ** 2, axis=0)}


@dataclass
class Bundle:
    features: object
    strong: object
    networks: dict
    temperatures: dict
    policies: dict
    metadata: dict

    def predict(self, texts, head='bayesian', seed=17, draws=64, bank_seed=7151):
        x, _ = self.features.transform(texts)
        return self.predict_matrix(x, head, seed, draws, bank_seed)

    def predict_matrix(self, x, head='bayesian', seed=17, draws=64, bank_seed=7151):
        if x.ndim != 2 or not x.shape[0] or x.shape[1] != self.features.dimension:
            raise ValueError('Feature dimension mismatch')
        key = 'strong' if head == 'strong' else f'{head}_{seed}'
        if head == 'strong':
            if self.strong.classes_.tolist() != list(range(5)):
                raise ValueError('Unexpected class order')
            p = probability64(self.strong.predict_proba(x))
            result = {'probability': p, 'mutual_information': None, 'predictive_entropy': entropy(p)}
        elif head == 'map':
            p = probability64(self.networks[int(seed)].predict_proba(x))
            result = {'probability': p, 'mutual_information': None, 'predictive_entropy': entropy(p)}
        elif head == 'bayesian':
            # Chunk bounds peak draw memory independently of input-batch size.
            chunks = [summarize_draws(draws_for(self.networks[int(seed)], x[i:i+512], draws, bank_seed))
                      for i in range(0, x.shape[0], 512)]
            result = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
        else:
            raise ValueError('Head must be strong, map or bayesian')
        result['raw_probability'] = result['probability']
        result['probability'] = temperature_scale64(result['raw_probability'], self.temperatures.get(key, 1.))
        result['predicted_label'] = np.asarray(CLASSES)[result['probability'].argmax(axis=1)]
        result['msp_uncertainty'] = 1 - result['probability'].max(axis=1)
        result['class_order'] = CLASSES
        result['head'] = head
        result['approximation_kind'] = 'MC_dropout_approximate_posterior' if head == 'bayesian' else 'deterministic_point'
        return result


def load_checked(folder):
    original = Path(folder).absolute()
    if original.is_junction() or original.is_symlink():
        raise ValueError('Physical model folder required')
    folder = original.resolve(strict=True)
    if folder.parent != MODEL.resolve(strict=True) or folder.name not in ARMS:
        raise ValueError('Exact V17 model arm required')
    lock = json.loads((folder / 'MODEL_LOCK.json').read_text(encoding='utf8'))
    required = {'src/research_v17_20261104/modeling.py', 'src/research_v17_20261104/runner.py',
                'src/research_v17_20261104/common.py', 'src/research_v17_20261104/training.py',
                'src/research_v17_20261104/policy.py', 'src/research_v17_20261104/cache.py',
                'src/request_features_v17_20261104/features.py'}
    if not required <= set(lock['source_files']):
        raise ValueError('Missing bound source')
    if lock['protocol_path'] != 'experiments/repair_v17_20261104/PROTOCOL.json' or sha(RUN / 'PROTOCOL.json') != lock['protocol_sha256']:
        raise ValueError('Wrong protocol binding')
    for p, h in lock['source_files'].items():
        path = (ROOT / p).resolve(strict=True)
        if not path.is_relative_to(ROOT) or sha(path) != h:
            raise ValueError('Changed source: ' + p)
    if 'bundle.pkl' not in lock['files'] or 'POLICIES.json' not in lock['files']:
        raise ValueError('Bundle/policy binding required before pickle')
    for p, h in lock['files'].items():
        original_file = folder / p; path = original_file.resolve(strict=True)
        if original_file.is_symlink() or not path.is_relative_to(folder) or sha(path) != h:
            raise ValueError('Changed model file: ' + p)
    with (folder / 'bundle.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    if not isinstance(bundle, Bundle) or bundle.metadata['arm'] != folder.name or bundle.metadata['protocol_sha256'] != lock['protocol_sha256']:
        raise ValueError('Unexpected V17 bundle')
    if bundle.policies != json.loads((folder / 'POLICIES.json').read_text(encoding='utf8')):
        raise ValueError('Serialized policies differ')
    return bundle
