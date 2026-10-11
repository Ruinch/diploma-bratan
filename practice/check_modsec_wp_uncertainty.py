"""Audit calibration and human-referral ranking without changing the frozen models.

The operational referral cutoffs use only the training partition's internal
validation fold. Final-test coverages are descriptive, never tuned thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from freeze_modsec_wp import PROTOCOL, ROOT, sha256, verify_protocol
from train_modsec_wp import (
    ARTIFACT, CLASSES, MODEL_LOCK, PREDICTIONS, RESULTS, SEED, TEST_INPUTS, TEST_LABELS,
    TRAIN, apply_temperature, predict_all, read_jsonl,
)


OUTPUT = ROOT / "derived" / "modsec_wp_uncertainty_audit.json"
COVERAGES = (0.5, 0.8, 0.9)
BOOTSTRAP_SEED = 20261012
BOOTSTRAP_RESAMPLES = 1000


def reliability_bins(probability: np.ndarray, errors: np.ndarray) -> list[dict]:
    confidence = probability.max(axis=1)
    bin_index = np.minimum((confidence * 10).astype(int), 9)
    output = []
    for index in range(10):
        mask = bin_index == index
        output.append({
            "confidence_interval": [index / 10, (index + 1) / 10],
            "count": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
            "accuracy": float(1 - errors[mask].mean()) if mask.any() else None,
        })
    return output


def expected_calibration_error(bins: list[dict], total: int) -> float:
    return float(sum(
        row["count"] / total * abs(row["accuracy"] - row["mean_confidence"])
        for row in bins if row["count"]
    ))


def ranked_metrics(score: np.ndarray, errors: np.ndarray) -> dict:
    order = np.argsort(score, kind="stable")
    cumulative_errors = np.cumsum(errors[order])
    n = len(errors)
    return {
        "error_detection_auroc": float(roc_auc_score(errors, score)),
        "area_under_risk_coverage_curve": float(np.mean(cumulative_errors / np.arange(1, n + 1))),
        "fixed_test_coverage_descriptive": {
            str(coverage): {
                "accepted_count": int(np.ceil(n * coverage)),
                "accepted_error_rate": float(
                    cumulative_errors[int(np.ceil(n * coverage)) - 1] / int(np.ceil(n * coverage))
                ),
            }
            for coverage in COVERAGES
        },
    }


def validation_cutoff(score: np.ndarray) -> float:
    # An 80% auto-decision target is fixed before consulting final-test labels.
    return float(np.quantile(score, 0.8))


def referral_metrics(score: np.ndarray, errors: np.ndarray, cutoff: float) -> dict:
    accepted = score <= cutoff
    referred = ~accepted
    return {
        "threshold_from_training_validation": cutoff,
        "test_accepted_count": int(accepted.sum()),
        "test_coverage": float(accepted.mean()),
        "test_accepted_error_count": int(errors[accepted].sum()),
        "test_accepted_error_rate": float(errors[accepted].mean()) if accepted.any() else None,
        "test_referred_count": int(referred.sum()),
        "test_referred_error_count": int(errors[referred].sum()),
        "test_referred_error_rate": float(errors[referred].mean()) if referred.any() else None,
        "fraction_of_all_errors_referred": float(errors[referred].sum() / errors.sum()),
    }


def paired_bootstrap(errors: np.ndarray, maxprob: np.ndarray, mi: np.ndarray) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    auc_deltas = []
    risk_deltas = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        indices = rng.integers(0, len(errors), len(errors))
        sample_errors = errors[indices]
        if len(np.unique(sample_errors)) < 2:
            continue
        sample_maxprob = maxprob[indices]
        sample_mi = mi[indices]
        auc_deltas.append(
            roc_auc_score(sample_errors, sample_mi) - roc_auc_score(sample_errors, sample_maxprob)
        )
        k = int(np.ceil(len(indices) * 0.8))
        mi_order = np.argsort(sample_mi, kind="stable")
        maxprob_order = np.argsort(sample_maxprob, kind="stable")
        risk_deltas.append(float(
            sample_errors[mi_order[:k]].mean() - sample_errors[maxprob_order[:k]].mean()
        ))
    return {
        "resamples": len(auc_deltas),
        "mutual_information_minus_maxprob_error_auroc_95pct_percentile_interval":
            np.quantile(auc_deltas, [0.025, 0.975]).tolist(),
        "mutual_information_minus_maxprob_accepted_error_rate_at_descriptive_80pct_test_coverage_95pct_percentile_interval":
            np.quantile(risk_deltas, [0.025, 0.975]).tolist(),
    }


def main() -> None:
    verify_protocol()
    lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))
    for name, path, expected in (
        ("protocol", PROTOCOL, lock["protocol_sha256"]),
        ("training script", Path(__file__).with_name("train_modsec_wp.py"), lock["training_script_sha256"]),
        ("training data", TRAIN, lock["train_data_sha256"]),
        ("model artifact", ARTIFACT, lock["model_artifact_sha256"]),
    ):
        if sha256(path) != expected:
            raise ValueError(f"Frozen {name} changed")

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    if results["model_lock_sha256"] != sha256(MODEL_LOCK):
        raise ValueError("Final results do not match frozen model lock")
    bundle = joblib.load(ARTIFACT)
    classes = np.asarray(results["class_order"])
    if not np.array_equal(bundle["classes"], classes) or set(classes) != set(CLASSES):
        raise ValueError("Class order changed")

    train_rows = read_jsonl(TRAIN)
    train_labels = np.asarray([row["label"] for row in train_rows])
    _, remaining = train_test_split(
        np.arange(len(train_rows)), test_size=0.2, random_state=SEED, stratify=train_labels,
    )
    _, validation_indices = train_test_split(
        remaining, test_size=0.5, random_state=SEED, stratify=train_labels[remaining],
    )
    if len(validation_indices) != lock["validation_count"]:
        raise ValueError("Validation fold changed")
    validation_raw, validation_mi = predict_all(bundle, [train_rows[i] for i in validation_indices])
    validation_prob = {
        name: apply_temperature(raw, lock["temperatures"][name])
        for name, raw in validation_raw.items()
    }

    prediction_rows = read_jsonl(PREDICTIONS)
    test_inputs = read_jsonl(TEST_INPUTS)
    test_raw, reproduced_mi = predict_all(bundle, test_inputs)
    ids = [row["request_id"] for row in prediction_rows]
    if ids != [row["request_id"] for row in test_inputs] or len(ids) != results["test_count"]:
        raise ValueError("Final prediction and test input IDs do not match")
    probability = {
        name: np.asarray([[row["probability_by_model"][name][label] for label in classes]
                          for row in prediction_rows], dtype=float)
        for name in results["models"]
    }
    for name, prob in probability.items():
        if not np.allclose(prob.sum(axis=1), 1, atol=1e-6):
            raise ValueError(f"Invalid probabilities for {name}")
        reproduced = apply_temperature(test_raw[name], lock["temperatures"][name])
        if not np.allclose(prob, reproduced, atol=1e-7):
            raise ValueError(f"Frozen predictions cannot be reproduced for {name}")
    mi = np.asarray([row["laplace_mutual_information"] for row in prediction_rows], dtype=float)
    if not np.allclose(mi, reproduced_mi, atol=1e-10):
        raise ValueError("Frozen mutual information cannot be reproduced")

    labels_by_id = {row["request_id"]: row["label"] for row in read_jsonl(TEST_LABELS)}
    if len(labels_by_id) != len(ids) or set(labels_by_id) != set(ids):
        raise ValueError("Final prediction and label IDs do not match")
    y = np.asarray([labels_by_id[request_id] for request_id in ids])
    errors = {
        name: (classes[np.argmax(prob, axis=1)] != y).astype(int)
        for name, prob in probability.items()
    }

    calibration = {}
    for name, prob in probability.items():
        raw_bins = reliability_bins(test_raw[name], errors[name])
        calibrated_bins = reliability_bins(prob, errors[name])
        if not np.isclose(expected_calibration_error(raw_bins, len(y)),
                          results["models"][name]["raw"]["ece_10"], atol=1e-8):
            raise ValueError(f"Raw calibration bins disagree with frozen results for {name}")
        if not np.isclose(expected_calibration_error(calibrated_bins, len(y)),
                          results["models"][name]["calibrated"]["ece_10"], atol=1e-8):
            raise ValueError(f"Calibrated bins disagree with frozen results for {name}")
        calibration[name] = {
            "raw": {
                "ece_10": results["models"][name]["raw"]["ece_10"],
                "brier": results["models"][name]["raw"]["brier"],
                "reliability_bins": raw_bins,
            },
            "calibrated": {
                "ece_10": results["models"][name]["calibrated"]["ece_10"],
                "brier": results["models"][name]["calibrated"]["brier"],
                "reliability_bins": calibrated_bins,
            },
        }

    bayes_maxprob = 1 - probability["compact_laplace"].max(axis=1)
    deterministic_maxprob = 1 - probability["compact_deterministic"].max(axis=1)
    validation_scores = {
        "laplace_maxprob": 1 - validation_prob["compact_laplace"].max(axis=1),
        "laplace_mutual_information": validation_mi,
        "deterministic_maxprob": 1 - validation_prob["compact_deterministic"].max(axis=1),
    }
    test_scores = {
        "laplace_maxprob": bayes_maxprob,
        "laplace_mutual_information": mi,
        "deterministic_maxprob": deterministic_maxprob,
    }
    score_errors = {
        "laplace_maxprob": errors["compact_laplace"],
        "laplace_mutual_information": errors["compact_laplace"],
        "deterministic_maxprob": errors["compact_deterministic"],
    }
    referral = {}
    for name, score in test_scores.items():
        cutoff = validation_cutoff(validation_scores[name])
        accepted = score <= cutoff
        referral[name] = {
            "validation_coverage_at_cutoff": float(np.mean(validation_scores[name] <= cutoff)),
            **referral_metrics(score, score_errors[name], cutoff),
            "accepted_errors_by_true_class": {
                str(label): int(np.sum(accepted & (score_errors[name] == 1) & (y == label)))
                for label in classes
            },
            **ranked_metrics(score, score_errors[name]),
        }

    output = {
        "provenance": {
            "protocol_sha256": sha256(PROTOCOL),
            "model_lock_sha256": sha256(MODEL_LOCK),
            "final_results_sha256": sha256(RESULTS),
            "final_predictions_sha256": sha256(PREDICTIONS),
            "test_labels_sha256": sha256(TEST_LABELS),
        },
        "method": {
            "test_count": len(y),
            "validation_count": len(validation_indices),
            "score_direction": "higher means more uncertain; send to human above cutoff",
            "maxprob_definition": "1 - maximum calibrated class probability",
            "bayesian_definition": "predictive mutual information across 64 Laplace weight samples",
            "threshold_policy": "80th percentile of training-partition validation scores",
            "fixed_test_coverages": "descriptive ranking only; no test-label tuning",
            "human_review_assumption": "reported accepted risk assumes referred requests receive human review; human accuracy is not estimated",
        },
        "overall_error_rate": {name: float(value.mean()) for name, value in errors.items()},
        "laplace_confident_errors": {
            str(confidence): {
                "request_count": int(np.sum(probability["compact_laplace"].max(axis=1) >= confidence)),
                "error_count": int(np.sum(errors["compact_laplace"][
                    probability["compact_laplace"].max(axis=1) >= confidence
                ])),
            }
            for confidence in (0.9, 0.99)
        },
        "calibration": calibration,
        "referral": referral,
        "paired_bootstrap_laplace_scores": paired_bootstrap(errors["compact_laplace"], bayes_maxprob, mi),
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "overall_error_rate": output["overall_error_rate"],
        "referral": referral,
        "paired_bootstrap": output["paired_bootstrap_laplace_scores"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
