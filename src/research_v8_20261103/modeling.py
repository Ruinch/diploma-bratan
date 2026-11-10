"""Sparse-input NumPy dropout network and train-only text representation.

This is MC dropout approximate inference, not full-posterior inference. A frozen
neuron mask per draw is shared across observations, giving a coherent sampled
function and predictions invariant to input batch boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import hashlib, json, pickle
from pathlib import Path
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

CLASSES = ("normal", "sqli", "xss", "command_injection", "path_traversal")


class Features:
    def fit_transform(self, texts):
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
            min_df=2, max_features=40000, lowercase=False, sublinear_tf=True,
            dtype=np.float32)
        sparse = self.vectorizer.fit_transform(texts)
        # Every head receives this identical original sparse TF-IDF matrix.
        # No dense projection, source identifier, or response feature exists.
        return sparse.tocsr(), sparse.tocsr()

    def transform(self, texts):
        sparse = self.vectorizer.transform(texts)
        return sparse.tocsr(), sparse.tocsr()


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-30))).sum(axis=-1)


def diagonal_precision(x, probability, C):
    p=np.asarray(probability,dtype=np.float64)
    curvature=p*(1-p)
    weights=np.asarray(x.multiply(x).astype(np.float64).T@curvature).T+1/float(C)
    bias=curvature.sum(axis=0)
    if not np.isfinite(weights).all() or not np.isfinite(bias).all() or np.any(weights<=0) or np.any(bias<=0):
        raise ArithmeticError('Invalid Laplace precision')
    return weights,bias


@dataclass
class Network:
    weights: list
    dropout: float
    seed: int

    @classmethod
    def initialize(cls, dim, hidden, dropout, seed):
        rng = np.random.default_rng(seed)
        return cls([
            # TF-IDF rows have unit L2 norm: fan-in dimension is not their energy.
            # Var[w]=0.25 gives preactivation SD~0.5, avoiding near-zero starts.
            (rng.standard_normal((dim, hidden)) * .5).astype(np.float32),
            np.zeros(hidden, dtype=np.float32),
            (rng.standard_normal((hidden, len(CLASSES))) * np.sqrt(2 / hidden)).astype(np.float32),
            np.zeros(len(CLASSES), dtype=np.float32),
        ], dropout, seed)

    def hidden(self, x):
        w, b, _, _ = self.weights
        return np.maximum(x @ w + b, 0)

    def predict_proba(self, x):
        return softmax(self.hidden(x) @ self.weights[2] + self.weights[3], axis=1)

    def mask_bank(self, draws=64, seed=7151):
        rng = np.random.default_rng(seed)
        keep = 1 - self.dropout
        return (rng.random((draws, len(self.weights[1]))) < keep).astype(np.float32) / keep

    def posterior(self, x, bank):
        h = self.hidden(x)
        mean = np.zeros((x.shape[0], len(CLASSES)), dtype=np.float64)
        eh = np.zeros(x.shape[0], dtype=np.float64)
        for mask in bank:
            p = softmax((h * mask) @ self.weights[2] + self.weights[3], axis=1)
            mean += p
            eh += entropy(p)
        mean /= len(bank)
        eh /= len(bank)
        # Float32 softmax leaves small simplex errors; normalize before entropy.
        mean /= mean.sum(axis=1, keepdims=True)
        pe = entropy(mean)
        return {"probability": mean, "mutual_information": np.maximum(pe - eh, 0),
                "predictive_entropy": pe, "expected_conditional_entropy": eh}

    def loss_gradient(self, x, y, mask, weight_decay):
        w, b, v, c = self.weights
        pre = x @ w + b
        h = np.maximum(pre, 0)
        dropped = h * mask
        p = softmax(dropped @ v + c, axis=1)
        loss = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-30)).mean()
        loss += .5 * weight_decay * sum(float((a * a).sum()) for a in self.weights)
        delta = p.copy()
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        dh = (delta @ v.T) * mask * (pre > 0)
        grads = [x.T @ dh + weight_decay * w, dh.sum(axis=0) + weight_decay * b,
                 dropped.T @ delta + weight_decay * v, delta.sum(axis=0) + weight_decay * c]
        return float(loss), grads


@dataclass
class Bundle:
    features: Features
    strong: object
    networks: dict
    sparse: object
    temperatures: dict
    thresholds: dict
    metadata: dict
    weight_precision: object = None
    bias_precision: object = None
    _laplace_cache: object = field(default=None, repr=False)

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_laplace_cache'] = None
        return state

    def laplace_bank(self, draws=64, seed=7151):
        if draws not in (64,128) or seed != 7151:
            raise ValueError('Laplace has frozen draw budgets 64/128 and seed7151')
        if self._laplace_cache is None or self._laplace_cache[0] != draws:
            rng=np.random.default_rng(seed)
            w=(self.strong.coef_[None,:,:]+rng.standard_normal((draws,*self.strong.coef_.shape))/
               np.sqrt(self.weight_precision)[None,:,:]).astype(np.float32)
            b=(self.strong.intercept_[None,:]+rng.standard_normal((draws,len(CLASSES)))/
               np.sqrt(self.bias_precision)[None,:]).astype(np.float32)
            flat=np.ascontiguousarray(w.transpose(2,0,1).reshape(w.shape[2],-1))
            self._laplace_cache=(draws,flat,b.reshape(-1))
        return self._laplace_cache[1:]

    def laplace_raw(self,x,draws=64):
        w,b=self.laplace_bank(draws)
        means=[]; mis=[]; entropies=[]
        for start in range(0,x.shape[0],1024):
            logits=np.asarray(x[start:start+1024]@w)+b
            p=softmax(logits.reshape(-1,draws,len(CLASSES)).astype(np.float64),axis=2)
            mean=p.mean(axis=1);mean/=mean.sum(axis=1,keepdims=True)
            h=entropy(mean);eh=entropy(p).mean(axis=1)
            means.append(mean);mis.append(np.maximum(h-eh,0));entropies.append(h)
        return {'probability':np.concatenate(means),'mutual_information':np.concatenate(mis),
                'predictive_entropy':np.concatenate(entropies)}

    def predict(self, texts, head="bayesian", seed=17, draws=64, bank_seed=7151):
        sparse, _ = self.features.transform(texts)
        return self.predict_matrix(sparse,head,seed,draws,bank_seed)

    def predict_matrix(self, sparse, head="bayesian", seed=17, draws=64, bank_seed=7151):
        """Internal bulk path: the same already transformed matrix for each head."""
        dense=sparse
        if head == 'laplace':
            result=self.laplace_raw(sparse,draws)
        elif head in ("strong", "sparse"):
            model = self.strong if head == "strong" else self.sparse
            raw = model.predict_proba(dense if head == "strong" else sparse)
            lookup = {v: i for i, v in enumerate(model.classes_)}
            p = raw[:, [lookup[i] for i in range(len(CLASSES))]]
            result = {"probability": p, "mutual_information": None,
                      "predictive_entropy": entropy(p)}
        else:
            model = self.networks[int(seed)]
            if head == "map":
                p = model.predict_proba(dense)
                result = {"probability": p, "mutual_information": None,
                          "predictive_entropy": entropy(p)}
            elif head == "bayesian":
                result = model.posterior(dense, model.mask_bank(draws, bank_seed + int(seed)))
            else:
                raise ValueError("head must be strong, sparse, map or bayesian")
        key = head if head in ("strong", "sparse", "laplace") else f"{head}_{seed}"
        raw = result["probability"]
        result["raw_probability"] = raw
        result["probability"] = softmax(np.log(np.maximum(raw, 1e-30)) /
                                          self.temperatures.get(key, 1.), axis=1)
        result["class_order"] = CLASSES
        result["predicted_label"] = np.asarray(CLASSES)[result["probability"].argmax(axis=1)]
        result["msp_uncertainty"] = 1 - result["probability"].max(axis=1)
        result["head"] = head
        result["payload_only"] = bool(self.metadata.get("payload_only", True))
        return result


def load_checked(folder):
    """Load only a self-produced local bundle after every locked hash is checked."""
    root=Path(__file__).resolve().parents[2]
    folder=Path(folder).resolve(strict=True)
    if not folder.is_relative_to(root/'models'):
        raise ValueError('Only locally produced project models can be loaded')
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    lock=json.loads((folder/'MODEL_LOCK.json').read_text(encoding='utf8'))
    if digest(folder/'bundle.pkl')!=lock['files']['bundle.pkl']:
        raise ValueError('Bundle hash differs from model lock')
    for name,sha in lock['source_files'].items():
        if digest(root/name)!=sha:raise ValueError('Locked source changed: '+name)
    with (folder/'bundle.pkl').open('rb') as stream:
        return pickle.load(stream)
