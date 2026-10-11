"""Reproducible five-class HTTP-parameter experiment.

This is a research prototype, not a production web application firewall.
Input is a parameter value, not a full HTTP request.  The Bayesian model is a
diagonal-Laplace approximation to a softmax head on a fixed character encoder.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import time
from pathlib import Path
from urllib.parse import unquote

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import sklearn
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "payload_full.csv"
OUT = ROOT / "results.json"
CLASSES = ["norm", "sqli", "xss", "cmdi", "path-traversal"]
SEED = 42


def canonical(text: str) -> str:
    # Group common case, whitespace, and one level of percent-encoding variants.
    return re.sub(r"\s+", " ", unquote(text).casefold()).strip()


def entropy(prob: np.ndarray) -> np.ndarray:
    return -(prob * np.log(np.clip(prob, 1e-12, 1))).sum(axis=-1)


def metrics(y: np.ndarray, prob: np.ndarray, labels: list[str]) -> dict:
    pred = np.asarray(labels)[np.argmax(prob, axis=1)]
    confidence = prob.max(axis=1)
    correct = pred == y
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        np.mean(bins == b) * abs(correct[bins == b].mean() - confidence[bins == b].mean())
        for b in range(10) if np.any(bins == b)
    )
    onehot = (y[:, None] == np.asarray(labels)[None, :]).astype(float)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "nll": float(log_loss(y, prob, labels=labels)),
        "brier": float(np.mean(np.sum((prob - onehot) ** 2, axis=1))),
        "ece10": float(ece),
        "benign_false_positive_rate": float(np.mean(pred[y == "norm"] != "norm")),
        "error_count": int(np.sum(pred != y)),
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(y, pred, labels=labels).tolist(),
        "per_class": {
            label: {
                "support": int(np.sum(y == label)),
                "precision": float(np.sum((pred == label) & (y == label)) / max(1, np.sum(pred == label))),
                "recall": float(np.mean(pred[y == label] == label)),
            } for label in labels
        },
    }


def posterior(map_model: LogisticRegression, x_train: np.ndarray, y_train: np.ndarray,
              prior_precision: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal Hessian approximation around the multinomial MAP estimate."""
    xa = np.column_stack([x_train, np.ones(len(x_train))]).astype(np.float64)
    w = np.column_stack([map_model.coef_, map_model.intercept_]).astype(np.float64)
    p = softmax(xa @ w.T, axis=1)
    counts = np.bincount(np.searchsorted(map_model.classes_, y_train), minlength=len(map_model.classes_))
    class_weight = len(y_train) / (len(counts) * counts)
    sample_weight = class_weight[np.searchsorted(map_model.classes_, y_train)]
    hdiag = (p * (1 - p) * sample_weight[:, None]).T @ (xa ** 2)
    std = 1 / np.sqrt(hdiag + prior_precision)
    return w, std


def mc_predict(x: np.ndarray, w: np.ndarray, std: np.ndarray, draws: int,
               seed: int = 907, batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sampled = w[None, :, :] + rng.standard_normal((draws,) + w.shape) * std[None, :, :]
    mean = np.empty((len(x), len(w)))
    mutual_information = np.empty(len(x))
    for start in range(0, len(x), batch):
        xa = np.column_stack([x[start:start + batch], np.ones(min(batch, len(x) - start))])
        p = softmax(np.einsum("nd,tkd->tnk", xa, sampled), axis=2)
        avg = p.mean(axis=0)
        mean[start:start + batch] = avg
        mutual_information[start:start + batch] = entropy(avg) - entropy(p).mean(axis=0)
    return mean, mutual_information


def referral(y_val, p_val, score_val, y_test, p_test, score_test, labels):
    # Threshold is fixed on validation at 80% automatic coverage.
    cutoff = float(np.quantile(score_val, 0.8))
    keep = score_test <= cutoff
    pred = np.asarray(labels)[p_test.argmax(axis=1)]
    return {"validation_cutoff": cutoff, "test_coverage": float(keep.mean()),
            "accepted_error_rate": float(np.mean(pred[keep] != y_test[keep])) if keep.any() else None,
            "referred_count": int((~keep).sum())}


def calibrate(prob_cal: np.ndarray, y_cal: np.ndarray,
              other: dict[str, np.ndarray], labels: list[str]) -> tuple[float, dict[str, np.ndarray]]:
    """Fit one scalar temperature on calibration only, then apply to other splits."""
    logits = np.log(np.clip(prob_cal, 1e-12, 1))
    objective = lambda log_t: log_loss(y_cal, softmax(logits / np.exp(log_t), axis=1), labels=labels)
    fit = minimize_scalar(objective, bounds=(np.log(0.2), np.log(10.0)), method="bounded")
    temp = float(np.exp(fit.x))
    adjusted = {key: softmax(np.log(np.clip(value, 1e-12, 1)) / temp, axis=1)
                for key, value in other.items()}
    return temp, adjusted


def main() -> None:
    raw_bytes = DATA.read_bytes()
    raw = pd.read_csv(DATA).dropna(subset=["payload", "attack_type"])
    raw = raw[raw.attack_type.isin(CLASSES)].copy()
    raw["payload"] = raw.payload.astype(str)
    raw["group"] = raw.payload.map(canonical)
    raw = raw[raw.group != ""]
    conflicts = raw.groupby("group").attack_type.nunique()
    conflicting_groups = set(conflicts[conflicts > 1].index)
    clean = raw[~raw.group.isin(conflicting_groups)].drop_duplicates("group").copy()
    clean = clean.reset_index(drop=True)
    idx_train, idx_rest = train_test_split(np.arange(len(clean)), test_size=0.3,
                                            random_state=SEED, stratify=clean.attack_type)
    idx_val, idx_rest = train_test_split(idx_rest, test_size=2/3,
                                         random_state=SEED, stratify=clean.attack_type.iloc[idx_rest])
    idx_cal, idx_test = train_test_split(idx_rest, test_size=0.5,
                                         random_state=SEED, stratify=clean.attack_type.iloc[idx_rest])
    indices = {"train": idx_train, "validation": idx_val, "calibration": idx_cal, "test": idx_test}
    y = clean.attack_type.to_numpy()
    texts = clean.payload.tolist()

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2,
                                  max_features=20000, sublinear_tf=True, dtype=np.float64)
    sparse_train = vectorizer.fit_transform([texts[i] for i in idx_train])
    sparse = {"train": sparse_train}
    for key in ("validation", "calibration", "test"):
        sparse[key] = vectorizer.transform([texts[i] for i in indices[key]])
    svd = TruncatedSVD(n_components=64, random_state=SEED)
    norm = Normalizer()
    dense_train = norm.fit_transform(svd.fit_transform(sparse_train))
    dense = {"train": dense_train}
    for key in ("validation", "calibration", "test"):
        dense[key] = norm.transform(svd.transform(sparse[key]))

    models = {}
    tfidf = LogisticRegression(max_iter=500, class_weight="balanced", C=2.0)
    tfidf.fit(sparse_train, y[idx_train])
    models["tfidf_logistic"] = {key: tfidf.predict_proba(sparse[key]) for key in ("validation", "calibration", "test")}
    map_model = LogisticRegression(max_iter=500, class_weight="balanced", C=2.0)
    map_model.fit(dense_train, y[idx_train])
    models["deterministic_head"] = {key: map_model.predict_proba(dense[key]) for key in ("validation", "calibration", "test")}
    w, std = posterior(map_model, dense_train, y[idx_train])
    bayesian = {}
    disagreement = {}
    for key in ("validation", "calibration", "test"):
        bayesian[key], disagreement[key] = mc_predict(dense[key], w, std, 50)
    models["laplace_head"] = bayesian

    rng = np.random.default_rng(SEED)
    ensemble = []
    for _ in range(3):
        boot = rng.choice(len(idx_train), len(idx_train), replace=True)
        model = LogisticRegression(max_iter=500, class_weight="balanced", C=2.0)
        model.fit(dense_train[boot], y[idx_train][boot])
        ensemble.append(model)
    models["bootstrap_ensemble"] = {
        key: np.mean([model.predict_proba(dense[key]) for model in ensemble], axis=0)
        for key in ("validation", "calibration", "test")
    }

    results = {
        "data": {"source": "https://github.com/Morzeux/HttpParamsDataset",
                 "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                 "raw_rows": int(len(raw)), "conflicting_normalized_groups": len(conflicting_groups),
                 "deduplicated_rows": int(len(clean)),
                 "class_counts": {k: int(v) for k, v in clean.attack_type.value_counts().items()},
                 "split_counts": {key: {k: int(v) for k, v in clean.attack_type.iloc[idx].value_counts().items()}
                                  for key, idx in indices.items()}},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "seed": SEED},
        "svd_explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
        "models": {},
    }
    for name, probs in models.items():
        temperature, adjusted = calibrate(probs["calibration"], y[idx_cal],
                                           {"validation": probs["validation"], "test": probs["test"]},
                                           list(map_model.classes_))
        val, test = adjusted["validation"], adjusted["test"]
        score_val, score_test = entropy(val), entropy(test)
        results["models"][name] = {
            "temperature": temperature,
            "test": metrics(y[idx_test], test, list(map_model.classes_)),
            "entropy_referral": referral(y[idx_val], val, score_val, y[idx_test], test,
                                         score_test, list(map_model.classes_)),
        }
    _, bayes_adjusted = calibrate(bayesian["calibration"], y[idx_cal],
                                  {"validation": bayesian["validation"], "test": bayesian["test"]},
                                  list(map_model.classes_))
    results["models"]["laplace_head"]["disagreement_referral"] = referral(
        y[idx_val], bayes_adjusted["validation"], disagreement["validation"],
        y[idx_test], bayes_adjusted["test"], disagreement["test"], list(map_model.classes_))

    # The timing excludes vectorization and uses the same 512 encoded examples.
    x_time = dense["test"][:512]
    results["bayesian_sample_count"] = {}
    for count in (5, 10, 20, 50):
        trials = []
        for _ in range(5):
            start = time.perf_counter()
            mc_predict(x_time, w, std, count)
            trials.append((time.perf_counter() - start) * 1000 / len(x_time))
        results["bayesian_sample_count"][str(count)] = {"median_ms_per_payload": float(np.median(trials)),
                                                         "min_ms_per_payload": float(np.min(trials))}

    # Held-out-family probe: train without command injection and ask if it is uncertain.
    retained = y[idx_train] != "cmdi"
    ood_model = LogisticRegression(max_iter=500, class_weight="balanced", C=2.0)
    ood_model.fit(dense_train[retained], y[idx_train][retained])
    ood_w, ood_std = posterior(ood_model, dense_train[retained], y[idx_train][retained])
    ood_p, ood_mi = mc_predict(dense["test"], ood_w, ood_std, 50)
    is_ood = y[idx_test] == "cmdi"
    results["held_out_cmdi"] = {
        "ood_support": int(is_ood.sum()),
        "known_support": int((~is_ood).sum()),
        "entropy_auroc": float(roc_auc_score(is_ood, entropy(ood_p))),
        "disagreement_auroc": float(roc_auc_score(is_ood, ood_mi)),
    }
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
