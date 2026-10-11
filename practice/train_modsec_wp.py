"""Train three comparable ModSec-WP models, then evaluate the frozen test once.

`fit` reads only the training partition. `evaluate` predicts final-test inputs
before loading final-test labels, and refuses to rerun over existing results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer

from freeze_modsec_wp import PROTOCOL, ROOT, sha256, verify_protocol


DERIVED = ROOT / "derived"
TRAIN = DERIVED / "modsec_wp_train.jsonl"
TEST_INPUTS = DERIVED / "modsec_wp_final_test_inputs.jsonl"
TEST_LABELS = DERIVED / "modsec_wp_final_test_labels.jsonl"
ARTIFACT = DERIVED / "modsec_wp_models.joblib"
MODEL_LOCK = ROOT / "modsec_wp_model_lock.json"
RESULTS = DERIVED / "modsec_wp_final_results.json"
PREDICTIONS = DERIVED / "modsec_wp_final_predictions.jsonl"
SEED = 42
MC_SEED = 907
MC_DRAWS = 64
CLASSES = ["normal", "sqli", "xss", "bruteforce", "fileinclusion-ldf", "rce"]
VECTORIZER = {"ngram_range": (2, 5), "min_df": 2, "max_features": 50000, "sublinear_tf": True}
SVD_COMPONENTS = 64
LOGISTIC_C = 2.0


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def text_input(row: dict) -> str:
    return row["method"] + " " + row["url"] + "\n" + row["body"]


def entropy(prob: np.ndarray) -> np.ndarray:
    safe = np.clip(prob, 1e-12, 1)
    return -(safe * np.log(safe)).sum(axis=1)


def laplace_posterior(model: LogisticRegression, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal softmax Hessian at the deterministic L2 MAP coefficients."""
    xa = np.column_stack((x, np.ones(len(x)))).astype(np.float64)
    weights = np.column_stack((model.coef_, model.intercept_)).astype(np.float64)
    prob = softmax(xa @ weights.T, axis=1)
    class_counts = CounterInt(y, model.classes_)
    per_class_weight = len(y) / (len(model.classes_) * class_counts)
    sample_weight = per_class_weight[np.searchsorted(model.classes_, y)]
    hessian_diag = (prob * (1 - prob) * sample_weight[:, None]).T @ (xa ** 2)
    precision = hessian_diag + 1.0 / LOGISTIC_C
    return weights, 1.0 / np.sqrt(precision)


def CounterInt(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return np.bincount(np.searchsorted(classes, y), minlength=len(classes))


def mc_predict(x: np.ndarray, weights: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(MC_SEED)
    sampled = weights[None, :, :] + rng.standard_normal((MC_DRAWS,) + weights.shape) * std[None, :, :]
    mean = np.empty((len(x), len(weights)), dtype=np.float64)
    mutual_information = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), 512):
        block = x[start:start + 512]
        xa = np.column_stack((block, np.ones(len(block))))
        probability = softmax(np.einsum("nd,tkd->tnk", xa, sampled), axis=2)
        average = probability.mean(axis=0)
        mean[start:start + len(block)] = average
        mutual_information[start:start + len(block)] = entropy(average) - np.mean(
            -(np.clip(probability, 1e-12, 1) * np.log(np.clip(probability, 1e-12, 1))).sum(axis=2),
            axis=0,
        )
    return mean, mutual_information


def fit_temperature(prob: np.ndarray, labels: np.ndarray, classes: np.ndarray) -> float:
    logits = np.log(np.clip(prob, 1e-12, 1))
    objective = lambda log_t: log_loss(labels, softmax(logits / np.exp(log_t), axis=1), labels=classes)
    result = minimize_scalar(objective, bounds=(np.log(0.2), np.log(10.0)), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature calibration did not converge")
    return float(np.exp(result.x))


def apply_temperature(prob: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.log(np.clip(prob, 1e-12, 1)) / temperature, axis=1)


def error_auc(errors: np.ndarray, score: np.ndarray) -> float | None:
    if len(set(errors)) < 2:
        return None
    return float(roc_auc_score(errors, score))


def metrics(y: np.ndarray, prob: np.ndarray, classes: np.ndarray, extra_uncertainty: np.ndarray | None = None) -> dict:
    pred = classes[np.argmax(prob, axis=1)]
    errors = (pred != y).astype(int)
    confidence = prob.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        float(np.mean(bins == index) * abs(np.mean(1 - errors[bins == index]) - np.mean(confidence[bins == index])))
        for index in range(10) if np.any(bins == index)
    )
    onehot = (y[:, None] == classes[None, :]).astype(float)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    uncertain = entropy(prob)
    order = np.argsort(uncertain, kind="stable")
    cumulative_risk = np.cumsum(errors[order]) / np.arange(1, len(y) + 1)
    output = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
        "nll": float(log_loss(y, prob, labels=classes)),
        "brier": float(np.mean(np.sum((prob - onehot) ** 2, axis=1))),
        "ece_10": float(ece),
        "error_detection_auroc_entropy": error_auc(errors, uncertain),
        "aurc_entropy": float(np.mean(cumulative_risk)),
        "selective_error_rate_entropy": {
            str(coverage): float(cumulative_risk[max(1, int(np.ceil(len(y) * coverage))) - 1])
            for coverage in (0.5, 0.8, 1.0)
        },
        "per_class": {
            str(label): {"support": int(support[index]), "precision": float(precision[index]),
                         "recall": float(recall[index]), "f1": float(f1[index])}
            for index, label in enumerate(classes)
        },
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(y, pred, labels=classes).tolist(),
    }
    if extra_uncertainty is not None:
        output["error_detection_auroc_mutual_information"] = error_auc(errors, extra_uncertainty)
    return output


def predict_all(bundle: dict, rows: list[dict]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    sparse = bundle["vectorizer"].transform([text_input(row) for row in rows])
    dense = bundle["normalizer"].transform(bundle["svd"].transform(sparse))
    bayes_prob, mutual_information = mc_predict(dense, bundle["laplace_weights"], bundle["laplace_std"])
    return {
        "tfidf_logistic": bundle["tfidf_model"].predict_proba(sparse),
        "compact_deterministic": bundle["compact_model"].predict_proba(dense),
        "compact_laplace": bayes_prob,
    }, mutual_information


def fit() -> None:
    verify_protocol()
    if ARTIFACT.exists() or MODEL_LOCK.exists() or RESULTS.exists():
        raise FileExistsError("Model outputs already exist; preserve the frozen run")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["model_input_fields"] != ["method", "url", "body"]:
        raise ValueError("Protocol feature set changed")
    rows = read_jsonl(TRAIN)
    y = np.array([row["label"] for row in rows])
    if set(y) != set(CLASSES):
        raise ValueError("Training class support changed")

    fit_indices, rest_indices = train_test_split(
        np.arange(len(rows)), test_size=0.2, random_state=SEED, stratify=y,
    )
    cal_indices, val_indices = train_test_split(
        rest_indices, test_size=0.5, random_state=SEED, stratify=y[rest_indices],
    )
    texts = [text_input(row) for row in rows]
    vectorizer = TfidfVectorizer(analyzer="char", dtype=np.float32, **VECTORIZER)
    x_fit = vectorizer.fit_transform([texts[index] for index in fit_indices])
    x_cal = vectorizer.transform([texts[index] for index in cal_indices])
    x_val = vectorizer.transform([texts[index] for index in val_indices])

    tfidf_model = LogisticRegression(C=LOGISTIC_C, class_weight="balanced", max_iter=500)
    tfidf_model.fit(x_fit, y[fit_indices])
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=SEED)
    normalizer = Normalizer()
    dense_fit = normalizer.fit_transform(svd.fit_transform(x_fit))
    dense_cal = normalizer.transform(svd.transform(x_cal))
    dense_val = normalizer.transform(svd.transform(x_val))
    compact_model = LogisticRegression(C=LOGISTIC_C, class_weight="balanced", max_iter=500)
    compact_model.fit(dense_fit, y[fit_indices])
    if not np.array_equal(tfidf_model.classes_, compact_model.classes_):
        raise ValueError("Model class order mismatch")
    weights, std = laplace_posterior(compact_model, dense_fit, y[fit_indices])

    bundle = {
        "vectorizer": vectorizer,
        "svd": svd,
        "normalizer": normalizer,
        "tfidf_model": tfidf_model,
        "compact_model": compact_model,
        "laplace_weights": weights,
        "laplace_std": std,
        "classes": compact_model.classes_,
    }
    raw_cal = {
        "tfidf_logistic": tfidf_model.predict_proba(x_cal),
        "compact_deterministic": compact_model.predict_proba(dense_cal),
        "compact_laplace": mc_predict(dense_cal, weights, std)[0],
    }
    raw_val = {
        "tfidf_logistic": tfidf_model.predict_proba(x_val),
        "compact_deterministic": compact_model.predict_proba(dense_val),
        "compact_laplace": mc_predict(dense_val, weights, std)[0],
    }
    temperatures = {
        name: fit_temperature(prob, y[cal_indices], compact_model.classes_)
        for name, prob in raw_cal.items()
    }
    validation = {
        name: {
            "raw": metrics(y[val_indices], prob, compact_model.classes_),
            "calibrated": metrics(y[val_indices], apply_temperature(prob, temperatures[name]), compact_model.classes_),
        }
        for name, prob in raw_val.items()
    }
    joblib.dump(bundle, ARTIFACT, compress=3)
    lock = {
        "protocol_sha256": sha256(PROTOCOL),
        "training_script_sha256": sha256(Path(__file__)),
        "train_data_sha256": sha256(TRAIN),
        "model_artifact_sha256": sha256(ARTIFACT),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "input_fields": ["method", "url", "body"],
        "text_serialization": "method + space + url + newline + body",
        "seed": SEED,
        "core_fit_count": len(fit_indices),
        "calibration_count": len(cal_indices),
        "validation_count": len(val_indices),
        "vectorizer": {"analyzer": "char", **{key: list(value) if isinstance(value, tuple) else value for key, value in VECTORIZER.items()},
                       "actual_features": int(x_fit.shape[1])},
        "svd_components": SVD_COMPONENTS,
        "svd_explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
        "logistic_c": LOGISTIC_C,
        "class_weight": "balanced",
        "laplace": {"type": "diagonal Hessian around the same compact MAP model",
                    "prior_precision": 1.0 / LOGISTIC_C, "mc_draws": MC_DRAWS, "mc_seed": MC_SEED},
        "temperatures": temperatures,
        "validation_metrics": validation,
        "selected_before_final_test": True,
    }
    MODEL_LOCK.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"fit_count": len(fit_indices), "calibration_count": len(cal_indices),
                      "validation_count": len(val_indices), "temperatures": temperatures,
                      "validation_macro_f1_calibrated": {name: result["calibrated"]["macro_f1"] for name, result in validation.items()}}, indent=2))


def paired_bootstrap_delta(y: np.ndarray, compact: np.ndarray, laplace: np.ndarray, classes: np.ndarray) -> dict:
    rng = np.random.default_rng(20261011)
    macro = []
    brier = []
    for _ in range(1000):
        index = rng.integers(0, len(y), len(y))
        sample_y = y[index]
        compact_pred = classes[np.argmax(compact[index], axis=1)]
        laplace_pred = classes[np.argmax(laplace[index], axis=1)]
        macro.append(
            f1_score(sample_y, laplace_pred, labels=classes, average="macro", zero_division=0)
            - f1_score(sample_y, compact_pred, labels=classes, average="macro", zero_division=0)
        )
        onehot = (sample_y[:, None] == classes[None, :]).astype(float)
        brier.append(float(np.mean(np.sum((laplace[index] - onehot) ** 2 - (compact[index] - onehot) ** 2, axis=1))))
    return {
        "laplace_minus_deterministic_macro_f1_95pct_percentile_interval": np.quantile(macro, [0.025, 0.975]).tolist(),
        "laplace_minus_deterministic_brier_95pct_percentile_interval": np.quantile(brier, [0.025, 0.975]).tolist(),
    }


def evaluate() -> None:
    verify_protocol()
    if RESULTS.exists() or PREDICTIONS.exists():
        raise FileExistsError("Final test has already been evaluated")
    lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))
    for name, path, expected in (
        ("protocol", PROTOCOL, lock["protocol_sha256"]),
        ("training script", Path(__file__), lock["training_script_sha256"]),
        ("train data", TRAIN, lock["train_data_sha256"]),
        ("model artifact", ARTIFACT, lock["model_artifact_sha256"]),
    ):
        if sha256(path) != expected:
            raise ValueError(f"Frozen {name} changed")
    bundle = joblib.load(ARTIFACT)
    inputs = read_jsonl(TEST_INPUTS)
    raw, mutual_information = predict_all(bundle, inputs)
    temperatures = lock["temperatures"]
    calibrated = {name: apply_temperature(prob, temperatures[name]) for name, prob in raw.items()}

    # The labels are opened only after every prediction has been fixed.
    labels_by_id = {row["request_id"]: row["label"] for row in read_jsonl(TEST_LABELS)}
    if len(labels_by_id) != len(inputs):
        raise ValueError("Final test labels do not match inputs")
    y = np.array([labels_by_id[row["request_id"]] for row in inputs])
    classes = bundle["classes"]
    results = {
        "protocol_sha256": lock["protocol_sha256"],
        "model_lock_sha256": sha256(MODEL_LOCK),
        "test_count": len(inputs),
        "class_order": classes.tolist(),
        "models": {
            name: {
                "raw": metrics(y, prob, classes, mutual_information if name == "compact_laplace" else None),
                "calibrated": metrics(y, calibrated[name], classes, mutual_information if name == "compact_laplace" else None),
            }
            for name, prob in raw.items()
        },
        "paired_bootstrap_calibrated": paired_bootstrap_delta(
            y, calibrated["compact_deterministic"], calibrated["compact_laplace"], classes
        ),
    }
    with PREDICTIONS.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(inputs):
            handle.write(json.dumps({
                "request_id": row["request_id"],
                "probability_by_model": {
                    name: {str(label): float(value) for label, value in zip(classes, prob[index])}
                    for name, prob in calibrated.items()
                },
                "laplace_mutual_information": float(mutual_information[index]),
            }, ensure_ascii=False) + "\n")
    RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "test_count": len(inputs),
        "calibrated_macro_f1": {name: result["calibrated"]["macro_f1"] for name, result in results["models"].items()},
        "calibrated_brier": {name: result["calibrated"]["brier"] for name, result in results["models"].items()},
        "calibrated_error_detection_auroc_entropy": {name: result["calibrated"]["error_detection_auroc_entropy"] for name, result in results["models"].items()},
        "paired_bootstrap": results["paired_bootstrap_calibrated"],
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fit", "evaluate"))
    args = parser.parse_args()
    if args.mode == "fit":
        fit()
    else:
        evaluate()
