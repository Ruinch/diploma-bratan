"""Post-evaluation paired comparison; never fits or changes a model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score


ROOT = Path(__file__).resolve().parent
DERIVED = ROOT / "derived"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def entropy(prob: np.ndarray) -> np.ndarray:
    safe = np.clip(prob, 1e-15, 1)
    return -(safe * np.log(safe)).sum(axis=1)


def error_auc(y: np.ndarray, prob: np.ndarray, classes: np.ndarray, index: np.ndarray) -> float:
    errors = (classes[np.argmax(prob[index], axis=1)] != y[index]).astype(int)
    if len(np.unique(errors)) < 2:
        return np.nan
    return float(roc_auc_score(errors, entropy(prob[index])))


def main() -> None:
    final = json.loads((DERIVED / "modsec_wp_final_results.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "modsec_wp_model_lock.json").read_text(encoding="utf-8"))
    predictions = read_jsonl(DERIVED / "modsec_wp_final_predictions.jsonl")
    labels = {row["request_id"]: row["label"] for row in read_jsonl(DERIVED / "modsec_wp_final_test_labels.jsonl")}
    classes = np.array(final["class_order"])
    y = np.array([labels[row["request_id"]] for row in predictions])
    if len(y) != final["test_count"]:
        raise ValueError("Final result and prediction counts differ")

    calibrated = {
        name: np.array([[row["probability_by_model"][name][label] for label in classes] for row in predictions])
        for name in final["models"]
    }
    raw = {
        name: softmax(np.log(np.clip(prob, 1e-15, 1)) * lock["temperatures"][name], axis=1)
        for name, prob in calibrated.items()
    }
    onehot = (y[:, None] == classes[None, :]).astype(float)
    indices = np.arange(len(y))

    def macro_delta(index: np.ndarray, left: str, right: str) -> float:
        a = classes[np.argmax(calibrated[left][index], axis=1)]
        b = classes[np.argmax(calibrated[right][index], axis=1)]
        return float(f1_score(y[index], a, labels=classes, average="macro", zero_division=0)
                     - f1_score(y[index], b, labels=classes, average="macro", zero_division=0))

    def raw_brier_delta(index: np.ndarray) -> float:
        a = raw["compact_laplace"][index]
        b = raw["compact_deterministic"][index]
        target = onehot[index]
        return float(np.mean(np.sum((a - target) ** 2 - (b - target) ** 2, axis=1)))

    def entropy_auc_delta(index: np.ndarray) -> float:
        return error_auc(y, calibrated["compact_laplace"], classes, index) - error_auc(
            y, calibrated["compact_deterministic"], classes, index
        )

    comparisons = {
        "compact_minus_tfidf_macro_f1": lambda index: macro_delta(index, "compact_deterministic", "tfidf_logistic"),
        "laplace_minus_compact_macro_f1": lambda index: macro_delta(index, "compact_laplace", "compact_deterministic"),
        "laplace_minus_compact_raw_brier": raw_brier_delta,
        "laplace_minus_compact_calibrated_entropy_error_auroc": entropy_auc_delta,
    }
    rng = np.random.default_rng(20261011)
    samples = {name: [] for name in comparisons}
    for _ in range(1000):
        draw = rng.integers(0, len(y), len(y))
        for name, function in comparisons.items():
            samples[name].append(function(draw))
    output = {
        "method": "1,000 paired observation bootstrap resamples; percentile 95% intervals; descriptive after the frozen final evaluation",
        "test_count": len(y),
        "comparisons": {
            name: {
                "point_difference": function(indices),
                "interval_95_percentile": np.nanquantile(samples[name], [0.025, 0.975]).tolist(),
            }
            for name, function in comparisons.items()
        },
    }
    path = DERIVED / "modsec_wp_pairwise_comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
