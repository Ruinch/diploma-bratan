"""Probability, referral and paired cluster-bootstrap measures.

Risk curves average over random orderings *within score ties*; they do not let
file order accidentally rank equal-confidence errors. Thresholds are fitted on
calibration data only, then used unchanged elsewhere. Fixed-coverage rankings
describe the test curve; they never select or replace deployment thresholds.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score


RISK_COVERAGE_GRID = tuple(index / 10 for index in range(1, 11))


def temperature_scale(probability: np.ndarray, temperature: float) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return softmax(np.log(np.clip(probability, 1e-15, 1.0)) / temperature, axis=1)


def fit_temperature(probability: np.ndarray, y: np.ndarray, classes: np.ndarray) -> float:
    result = minimize_scalar(lambda log_t: log_loss(
        y, temperature_scale(probability, np.exp(log_t)), labels=classes),
        bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature fit failed")
    return float(np.exp(result.x))


def risk_curve(errors: np.ndarray, uncertainty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    errors = np.asarray(errors, dtype=float)
    score = np.asarray(uncertainty, dtype=float)
    if len(errors) == 0 or errors.shape != score.shape or not np.isfinite(score).all():
        raise ValueError("Risk curve needs nonempty aligned finite scores")
    order = np.argsort(score, kind="stable")
    sorted_score, sorted_error = score[order], errors[order]
    endpoints = np.r_[0, np.flatnonzero(np.diff(sorted_score)) + 1, len(order)]
    cumulative = np.empty(len(order))
    before = 0.0
    for start, stop in zip(endpoints[:-1], endpoints[1:]):
        block_errors = sorted_error[start:stop].sum()
        cumulative[start:stop] = before + np.arange(1, stop - start + 1) * block_errors / (stop - start)
        before += block_errors
    count = np.arange(1, len(order) + 1)
    return count / len(order), cumulative / count


def _risk_from_curve(coverage: np.ndarray, risk: np.ndarray, target: float) -> float:
    if not np.isfinite(target) or not 0 < target <= 1:
        raise ValueError("Coverage must lie in (0, 1]")
    # Interpolate expected error mass, not error rate. A fractional boundary
    # request is included at random; score ties use uniform random ordering.
    # This is expected errors / expected accepted count at the requested workload.
    error_mass = np.interp(target, np.r_[0.0, coverage], np.r_[0.0, coverage * risk])
    return float(error_mass / target)


def risk_at_coverage(errors: np.ndarray, uncertainty: np.ndarray, coverage: float) -> float:
    """Descriptive expected risk at fixed coverage, with random tie selection.

    If coverage*n is fractional, interpolate expected accepted/error counts.
    No final-data threshold is returned or installed by this ranking diagnostic.
    """
    curve_coverage, curve_risk = risk_curve(errors, uncertainty)
    return _risk_from_curve(curve_coverage, curve_risk, coverage)


def probability_metrics(y: np.ndarray, probability: np.ndarray, classes: np.ndarray) -> dict:
    prediction = classes[np.argmax(probability, axis=1)]
    confidence = probability.max(axis=1)
    correct = prediction == y
    bins = np.minimum((confidence * 10).astype(int), 9)
    reliability = [{"bin": index, "count": int(np.sum(bins == index)),
                    "confidence": float(np.mean(confidence[bins == index])),
                    "accuracy": float(np.mean(correct[bins == index]))}
                   for index in range(10) if np.any(bins == index)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y, prediction, labels=classes, zero_division=0)
    return {
        "class_order": [str(label) for label in classes],
        "accuracy": float(np.mean(correct)),
        "macro_f1": float(f1_score(y, prediction, labels=classes, average="macro", zero_division=0)),
        "nll": float(log_loss(y, probability, labels=classes)),
        "brier": float(np.mean(np.sum((probability - (y[:, None] == classes)) ** 2, axis=1))),
        "ece_10": float(sum(b["count"] / len(y) * abs(b["confidence"] - b["accuracy"]) for b in reliability)),
        "reliability_bins": reliability,
        "per_class": {str(label): {"precision": float(precision[index]), "recall": float(recall[index]),
                                    "f1": float(f1[index]), "support": int(support[index])}
                      for index, label in enumerate(classes)},
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(y, prediction, labels=classes).tolist(),
    }


def calibration_threshold(score: np.ndarray, referral_budget: float) -> float:
    if not 0 <= referral_budget < 1:
        raise ValueError("Referral budget must lie in [0, 1)")
    return float(np.quantile(score, 1 - referral_budget, method="lower"))


def referral_metrics(y: np.ndarray, prediction: np.ndarray, score: np.ndarray,
                     threshold: float, normal: str = "normal", costs: dict | None = None) -> dict:
    accept = score <= threshold
    errors = prediction != y
    attack = y != normal
    normal_rows = ~attack
    missed = accept & attack & (prediction == normal)
    false_alarm = accept & normal_rows & (prediction != normal)
    wrong_type = accept & attack & (prediction != normal) & errors
    curve_coverage, risk = risk_curve(errors, score)
    result = {
        "threshold": float(threshold), "count": len(y),
        "auto_count": int(accept.sum()), "referral_count": int((~accept).sum()),
        "coverage": float(np.mean(accept)), "referral_load": float(np.mean(~accept)),
        "accepted_errors": int(np.sum(accept & errors)),
        "accepted_error_rate": float(np.mean(errors[accept])) if accept.any() else None,
        "automatic_attack_misses": int(missed.sum()),
        "automatic_attack_miss_rate_of_all_attacks": float(missed.sum() / attack.sum()) if attack.any() else None,
        "automatic_false_alarms": int(false_alarm.sum()),
        "automatic_false_alarm_rate_of_all_normal": float(false_alarm.sum() / normal_rows.sum()) if normal_rows.any() else None,
        "attack_referral_rate": float(np.mean(~accept[attack])) if attack.any() else None,
        "normal_referral_rate": float(np.mean(~accept[normal_rows])) if normal_rows.any() else None,
        "aurc": float(np.mean(risk)),
        "risk_coverage": {
            "status": "descriptive_ranking_not_a_threshold_selection_rule",
            "tie_policy": "Uniform random selection within equal scores; fractional cutoff interpolates expected errors and accepted count.",
            "points": [{"coverage": coverage, "expected_accepted_error_rate": _risk_from_curve(curve_coverage, risk, coverage)}
                       for coverage in RISK_COVERAGE_GRID],
        },
        "error_detection_auroc": float(roc_auc_score(errors, score)) if len(np.unique(errors)) == 2 else None,
        "human_outcomes_measured": False,
    }
    if costs is not None:
        # Referral is a workload/cost, never an assertion that a human fixes every error.
        result["assumed_cost_per_request"] = float((
            missed.sum() * costs["missed_attack"] + false_alarm.sum() * costs["false_alarm"] +
            wrong_type.sum() * costs["wrong_attack_type"] + (~accept).sum() * costs["review"]
        ) / len(y))
        result["cost_assumptions"] = dict(costs)
    return result


def paired_cluster_bootstrap(group: np.ndarray, left: np.ndarray, right: np.ndarray,
                             metric, draws: int = 1000, seed: int = 901) -> dict:
    """CI for metric(right)-metric(left), paired resampling of whole groups.

    `metric(indices, prediction_or_score)` closes over the same labels/rows. Small
    cluster counts remain exploratory; this routine does not repair low diversity.
    """
    group = np.asarray(group)
    left, right = np.asarray(left), np.asarray(right)
    if len(group) != len(left) or len(group) != len(right) or draws < 100:
        raise ValueError("Bootstrap arrays must align and draws must be >=100")
    groups = np.unique(group)
    if len(groups) < 2:
        raise ValueError("A cluster bootstrap needs at least two independent groups")
    membership = [np.flatnonzero(group == value) for value in groups]
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(draws):
        indices = np.concatenate([membership[index] for index in rng.integers(0, len(groups), len(groups))])
        differences.append(metric(indices, right) - metric(indices, left))
    full = np.arange(len(group))
    point = float(metric(full, right) - metric(full, left))
    undefined = int(np.sum(~np.isfinite(differences)))
    return {"delta_right_minus_left": point if np.isfinite(point) else None,
            "percentile_95_ci": np.quantile(differences, [0.025, 0.975]).tolist() if undefined == 0 else [None, None],
            "undefined_bootstrap_draws": undefined,
            "ci_status": "defined" if undefined == 0 else "undefined_metric_in_some_draws_no_ci_claim",
            "group_count": len(groups), "draws": draws, "seed": seed,
            "exploratory_few_groups": len(groups) < 10}


def novelty_metrics(known_y: np.ndarray, known_score: np.ndarray, unknown_score: np.ndarray,
                    threshold: float, normal: str = "normal") -> dict:
    """Unknown-vs-known ranking, including the harder known-attack-only control."""
    known_y = np.asarray(known_y)
    if len(known_y) != len(known_score) or len(unknown_score) == 0:
        raise ValueError("Aligned known labels and a nonempty observable unknown set are required")
    def auc(control):
        if len(control) == 0:
            return None
        truth = np.r_[np.zeros(len(control)), np.ones(len(unknown_score))]
        return float(roc_auc_score(truth, np.r_[control, unknown_score]))
    known_attack = known_score[known_y != normal]
    known_normal = known_score[known_y == normal]
    return {"unknown_count": len(unknown_score), "known_count": len(known_score),
            "unknown_vs_all_known_auroc": auc(known_score),
            "unknown_vs_known_attacks_auroc": auc(known_attack),
            "unknown_referral_rate": float(np.mean(unknown_score > threshold)),
            "known_referral_rate": float(np.mean(known_score > threshold)),
            "known_attack_referral_rate": float(np.mean(known_attack > threshold)) if len(known_attack) else None,
            "normal_referral_rate": float(np.mean(known_normal > threshold)) if len(known_normal) else None,
            "threshold": float(threshold), "human_resolution_assumed": False}
