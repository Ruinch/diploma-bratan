"""Source shortcut diagnostics; source identifiers never enter attack features.

All auxiliary controls fit on development-fit rows only. These diagnostics do
not make weak source labels independent ground truth or repair domain confounding.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, roc_auc_score)

from practice.research.measures import probability_metrics, temperature_scale


def _majority(labels) -> str:
    counts = Counter(labels)
    if not counts:
        raise ValueError("Majority baseline requires fit labels")
    return min(counts, key=lambda label: (-counts[label], label))


def _classification(y: np.ndarray, prediction: np.ndarray, classes: np.ndarray) -> dict:
    supported = np.unique(y)
    return {
        "count": len(y),
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1_all_model_outputs": float(f1_score(
            y, prediction, labels=classes, average="macro", zero_division=0)),
        "macro_f1_supported_true_classes": float(f1_score(
            y, prediction, labels=supported, average="macro", zero_division=0)),
        "supported_true_classes": supported.tolist(),
        "class_order": classes.tolist(),
        "out_of_scope_prediction_count": int(np.sum(~np.isin(prediction, supported))),
        "support": {str(label): int(np.sum(y == label)) for label in classes},
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(
            y, prediction, labels=classes).tolist(),
    }


def evaluate_source_controls(model, fit_rows: list[dict], holdout_rows: list[dict]) -> dict:
    """Audit a fitted Comparison without changing its features/models/thresholds.

    A source-majority baseline deliberately uses source provenance, and is
    explicitly unavailable to the deployed detector. A separate audit classifier
    measures whether the detector's allowed feature matrix encodes source origin.
    High predictability alone does not prove reliance on that shortcut.
    """
    if not fit_rows or not holdout_rows:
        raise ValueError("Source controls require nonempty fit and holdout")
    for row in (*fit_rows, *holdout_rows):
        if not isinstance(row.get("source_id"), str) or not row["source_id"]:
            raise ValueError("Source controls require an audit-only source_id")
    classes = np.asarray(model.classes_)
    y_fit = np.array([row["label"] for row in fit_rows])
    y = np.array([row["label"] for row in holdout_rows])
    if not set(y_fit) <= set(classes) or not set(y) <= set(classes):
        raise ValueError("Source control labels must be supported model outputs")
    fit_source = np.array([row["source_id"] for row in fit_rows])
    holdout_source = np.array([row["source_id"] for row in holdout_rows])
    global_majority = _majority(y_fit)
    source_majorities = {str(source): _majority(y_fit[fit_source == source])
                        for source in np.unique(fit_source)}
    global_prediction = np.repeat(global_majority, len(y))
    source_prediction = np.array([source_majorities.get(source, global_majority)
                                  for source in holdout_source])
    x_fit = model.features.transform(fit_rows)
    x_holdout = model.features.transform(holdout_rows)
    raw, _ = model.predict_features(x_holdout)
    report = {
        "status": "exploratory_source_shortcut_audit",
        "source_id_is_detector_feature": False,
        "feature_policy": "Audit classifier uses the already fit-only method/URL/body representation; no vocabulary or projection refit.",
        "limitations": [
            "Predictability of source does not establish causal reliance on source by the attack detector.",
            "Source-only baseline uses audit provenance unavailable as a detector feature.",
            "Per-source estimates remain conditional on weak source labels and heuristic split groups.",
            "Supported-class macro-F1 is not a five-class transfer claim; all model outputs remain possible and wrong out-of-scope predictions are counted.",
        ],
        "fit_source_class_table": {
            str(source): dict(Counter(str(label) for label in y_fit[fit_source == source]))
            for source in np.unique(fit_source)},
        "holdout_source_class_table": {
            str(source): dict(Counter(str(label) for label in y[holdout_source == source]))
            for source in np.unique(holdout_source)},
        "fit_only_majority_baselines": {
            "global_fit_majority_label": global_majority,
            "source_fit_majority_labels": source_majorities,
            "unknown_source_fallback": global_majority,
            "global_majority": _classification(y, global_prediction, classes),
            "source_majority": _classification(y, source_prediction, classes),
        },
        "per_source_models": {},
    }
    for source in np.unique(holdout_source):
        mask = holdout_source == source
        block = {"global_fit_majority": _classification(y[mask], global_prediction[mask], classes),
                 "source_fit_majority": _classification(y[mask], source_prediction[mask], classes)}
        for name, probability in raw.items():
            prediction = classes[probability.argmax(axis=1)]
            calibrated = temperature_scale(probability[mask], model.temperatures[name])
            block[name] = {**_classification(y[mask], prediction[mask], classes),
                           "raw_probability_metrics": probability_metrics(y[mask], probability[mask], classes),
                           "calibrated_probability_metrics": probability_metrics(y[mask], calibrated, classes)}
        report["per_source_models"][str(source)] = block
    source_classes = np.unique(fit_source)
    seen_mask = np.isin(holdout_source, source_classes)
    if len(source_classes) < 2 or not seen_mask.any():
        report["source_predictability"] = {
            "status": "not_available", "reason": "Need at least two fit sources and a holdout source seen in fit.",
            "fit_source_count": len(source_classes), "known_source_holdout_count": int(seen_mask.sum())}
        return report
    audit_classifier = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    audit_classifier.fit(x_fit, fit_source)
    truth = holdout_source[seen_mask]
    probability = audit_classifier.predict_proba(x_holdout[seen_mask])
    prediction = audit_classifier.classes_[probability.argmax(axis=1)]
    audit = {
        "status": "fit_only_audit_classifier_not_attack_detector",
        "model": "LogisticRegression(C=1, lbfgs, max_iter=2000) on the detector's fixed dense feature matrix",
        "source_classes": audit_classifier.classes_.tolist(),
        "count": len(truth), "unseen_source_holdout_count_excluded": int((~seen_mask).sum()),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "nll": float(log_loss(truth, probability, labels=audit_classifier.classes_)),
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(
            truth, prediction, labels=audit_classifier.classes_).tolist(),
        "fit_majority_source_accuracy": float(np.mean(truth == _majority(fit_source))),
    }
    if len(audit_classifier.classes_) == 2 and len(np.unique(truth)) == 2:
        audit["binary_source_auroc"] = float(roc_auc_score(
            truth == audit_classifier.classes_[1], probability[:, 1]))
        audit["auroc_positive_source"] = str(audit_classifier.classes_[1])
    report["source_predictability"] = audit
    return report
