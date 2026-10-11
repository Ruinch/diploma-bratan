"""External ATRDF transfer test for the frozen ModSec-WP models.

No model fitting, calibration, threshold selection, or external-label remapping
occurs here. See atrdf_transfer_protocol.json for the pre-evaluation choices.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

import joblib
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from freeze_modsec_wp import PROTOCOL as MODSEC_PROTOCOL, ROOT, sha256, verify_protocol
from train_modsec_wp import ARTIFACT, MODEL_LOCK, TRAIN, apply_temperature, predict_all, read_jsonl


TRANSFER_PROTOCOL = ROOT / "atrdf_transfer_protocol.json"
ARCHIVE = ROOT / "derived" / "atrdf_dataset_3_train.7z"
SOURCE_JSON = ROOT / "derived" / "dataset_3_train.json"
MODSEC_UNCERTAINTY = ROOT / "derived" / "modsec_wp_uncertainty_audit.json"
OUTPUT = ROOT / "derived" / "atrdf_transfer_results.json"
BATCH_SIZE = 2048
ATTACK_TAG = "Attack_Tag"


def origin_form(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.netloc:
        raise ValueError(f"Unexpected ATRDF URL form: {url[:120]}")
    return (parts.path or "/") + ("?" + parts.query if parts.query else "")


def source_key(request: dict) -> tuple[str, str, str]:
    method, url, body = request["method"], request["url"], request["body"]
    if not all(isinstance(value, str) for value in (method, url, body)):
        raise ValueError("ATRDF request fields must be strings")
    return method, origin_form(url), body


def key_id(key: tuple[str, str, str]) -> str:
    return hashlib.sha256(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def model_metrics(y: np.ndarray, prob: np.ndarray, classes: np.ndarray,
                  mapped_classes: list[str], weights: np.ndarray) -> dict:
    pred = classes[np.argmax(prob, axis=1)]
    confidence = prob.max(axis=1)
    correct = pred == y
    index = np.searchsorted(classes, y)
    truth_prob = np.clip(prob[np.arange(len(y)), index], 1e-15, 1)
    onehot = (y[:, None] == classes[None, :]).astype(float)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = 0.0
    for b in range(10):
        mask = bins == b
        if mask.any():
            ece += weights[mask].sum() / weights.sum() * abs(
                np.average(correct[mask], weights=weights[mask])
                - np.average(confidence[mask], weights=weights[mask])
            )
    confusion = {
        true: {predicted: int(weights[(y == true) & (pred == predicted)].sum()) for predicted in classes}
        for true in mapped_classes
    }
    recall = {}
    for label in mapped_classes:
        mask = y == label
        support = int(weights[mask].sum())
        hits = int(weights[mask & correct].sum())
        recall[label] = {
            "support": support,
            "correct": hits,
            "recall": hits / support if support else None,
        }
    return {
        "count": int(weights.sum()),
        "accuracy": float(np.average(correct, weights=weights)),
        "macro_f1_on_four_mapped_labels": float(f1_score(
            y, pred, labels=mapped_classes, average="macro", sample_weight=weights, zero_division=0,
        )),
        "brier_six_class": float(np.average(np.sum((prob - onehot) ** 2, axis=1), weights=weights)),
        "negative_log_likelihood": float(np.average(-np.log(truth_prob), weights=weights)),
        "ece_10": float(ece),
        "out_of_scope_prediction_count": int(weights[~np.isin(pred, mapped_classes)].sum()),
        "recall_by_class": recall,
        "confusion_true_rows_predicted_columns": confusion,
    }


def main() -> None:
    verify_protocol()
    protocol = json.loads(TRANSFER_PROTOCOL.read_text(encoding="utf-8"))
    lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))
    for name, path, expected in (
        ("ATRDF archive", ARCHIVE, protocol["archive_sha256"]),
        ("ATRDF JSON", SOURCE_JSON, protocol["extracted_json_sha256"]),
        ("frozen model", ARTIFACT, protocol["frozen_modsec_model_sha256"]),
        ("prior uncertainty audit", MODSEC_UNCERTAINTY, protocol["modsec_uncertainty_audit_sha256"]),
        ("ModSec protocol", MODSEC_PROTOCOL, lock["protocol_sha256"]),
        ("ModSec training data", TRAIN, lock["train_data_sha256"]),
    ):
        if sha256(path) != expected:
            raise ValueError(f"{name} hash differs from frozen protocol")
    if sha256(MODEL_LOCK) != json.loads(MODSEC_UNCERTAINTY.read_text(encoding="utf-8"))["provenance"]["model_lock_sha256"]:
        raise ValueError("The uncertainty thresholds do not match this model lock")
    if protocol["input_fields"] != lock["input_fields"]:
        raise ValueError("External feature policy differs from model feature policy")
    bundle = joblib.load(ARTIFACT)
    classes = bundle["classes"]
    mapping = protocol["label_mapping"]
    mapped_classes = list(mapping.values())
    withheld_label = protocol["withheld_attack"]
    source = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    groups: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    raw_support = Counter()
    for record in source:
        request = record["request"]
        label = request.get(ATTACK_TAG, "Benign")
        raw_support[label] += 1
        groups[source_key(request)][label] += 1

    conflict_keys = {key for key, counts in groups.items() if len(counts) > 1}
    conflict_rows = Counter()
    for key in conflict_keys:
        conflict_rows.update(groups[key])
    unique_support = Counter()
    selected = []
    for key, counts in groups.items():
        if key in conflict_keys:
            continue
        label, multiplicity = next(iter(counts.items()))
        unique_support[label] += 1
        if label in mapping or label == withheld_label:
            selected.append((key, label, multiplicity))
    selected.sort(key=lambda row: key_id(row[0]))
    coarse_signatures = defaultdict(set)
    for key, label, _ in selected:
        path_query = urlsplit(key[1])
        query_names = tuple(sorted({name for name, _ in parse_qsl(path_query.query, keep_blank_values=True)}))
        coarse_signatures[label].add((key[0], path_query.path, query_names))
    matched_indices = np.asarray([i for i, row in enumerate(selected) if row[1] in mapping], dtype=int)
    unknown_indices = np.asarray([i for i, row in enumerate(selected) if row[1] == withheld_label], dtype=int)
    if len(matched_indices) == 0 or len(unknown_indices) == 0:
        raise ValueError("Mapped or withheld ATRDF support is empty")
    modsec_train_keys = {(row["method"], row["url"], row["body"]) for row in read_jsonl(TRAIN)}
    train_overlap = sum(key in modsec_train_keys for key, _, _ in selected)
    rce_keys = [key for key, label, _ in selected if label == "RCE"]
    xss_keys = [key for key, label, _ in selected if label == "XSS"]

    probabilities = {name: [] for name in ("tfidf_logistic", "compact_deterministic", "compact_laplace")}
    mi_blocks = []
    for start in range(0, len(selected), BATCH_SIZE):
        rows = [{"method": key[0], "url": key[1], "body": key[2]}
                for key, _, _ in selected[start:start + BATCH_SIZE]]
        raw, mi = predict_all(bundle, rows)
        for name, prob in raw.items():
            probabilities[name].append(apply_temperature(prob, lock["temperatures"][name]))
        mi_blocks.append(mi)
        if (start // BATCH_SIZE + 1) % 10 == 0:
            print(f"Predicted {min(start + BATCH_SIZE, len(selected))}/{len(selected)} unique ATRDF inputs", flush=True)
    probabilities = {name: np.concatenate(blocks) for name, blocks in probabilities.items()}
    mi = np.concatenate(mi_blocks)
    y = np.asarray([mapping[selected[i][1]] for i in matched_indices])
    matched_weights = np.asarray([selected[i][2] for i in matched_indices], dtype=int)
    all_weights = np.asarray([row[2] for row in selected], dtype=int)
    unknown = np.asarray([row[1] == withheld_label for row in selected])
    benign = np.asarray([row[1] == "Benign" for row in selected])
    known_attack = ~unknown & ~benign

    matched_results = {
        name: {
            "unique": model_metrics(y, prob[matched_indices], classes, mapped_classes,
                                    np.ones(len(matched_indices), dtype=int)),
            "record_weighted": model_metrics(y, prob[matched_indices], classes, mapped_classes,
                                             matched_weights),
        }
        for name, prob in probabilities.items()
    }
    laplace_prob = probabilities["compact_laplace"]
    maxprob_score = 1 - laplace_prob.max(axis=1)
    scores = {"maxprob": maxprob_score, "mutual_information": mi}
    thresholds = json.loads(MODSEC_UNCERTAINTY.read_text(encoding="utf-8"))["referral"]
    unknown_pred = classes[np.argmax(laplace_prob[unknown], axis=1)]
    laplace_mapped_pred = classes[np.argmax(laplace_prob[matched_indices], axis=1)]
    mapped_error = laplace_mapped_pred != y
    unknown_results = {
        "unique_count": len(unknown_indices),
        "record_count": int(all_weights[unknown].sum()),
        "laplace_predicted_class_counts_unique": dict(Counter(unknown_pred)),
        "laplace_predicted_class_counts_record_weighted": {
            str(label): int(all_weights[unknown & (classes[np.argmax(laplace_prob, axis=1)] == label)].sum())
            for label in classes
        },
        "laplace_confidence_ge_0_9_unique": int(np.sum(laplace_prob[unknown].max(axis=1) >= 0.9)),
        "uncertainty": {},
    }
    for name, score in scores.items():
        cutoff_name = "laplace_maxprob" if name == "maxprob" else "laplace_mutual_information"
        cutoff = thresholds[cutoff_name]["threshold_from_training_validation"]
        referred = score > cutoff
        unknown_results["uncertainty"][name] = {
            "auroc_unknown_vs_mapped_unique": float(roc_auc_score(unknown, score)),
            "auroc_unknown_vs_mapped_record_weighted": float(roc_auc_score(
                unknown, score, sample_weight=all_weights,
            )),
            "auroc_unknown_vs_external_benign_unique": float(roc_auc_score(
                unknown[unknown | benign], score[unknown | benign],
            )),
            "auroc_unknown_vs_external_known_attacks_unique": float(roc_auc_score(
                unknown[unknown | known_attack], score[unknown | known_attack],
            )),
            "threshold_from_modsec_training_validation": cutoff,
            "unknown_referred_count_unique": int(referred[unknown].sum()),
            "unknown_referred_fraction_unique": float(referred[unknown].mean()),
            "mapped_referred_fraction_unique": float(referred[~unknown].mean()),
            "benign_referred_fraction_unique": float(referred[benign].mean()),
            "known_attack_referred_fraction_unique": float(referred[known_attack].mean()),
            "mapped_auto_accepted_count_unique": int((~referred[matched_indices]).sum()),
            "mapped_auto_accepted_error_rate_unique": float(
                mapped_error[~referred[matched_indices]].mean()
            ) if (~referred[matched_indices]).any() else None,
            "unknown_median_score": float(np.median(score[unknown])),
            "mapped_median_score": float(np.median(score[~unknown])),
        }

    output = {
        "provenance": {
            "transfer_protocol_sha256": sha256(TRANSFER_PROTOCOL),
            "source_git_blob_sha": protocol["source_git_blob_sha"],
            "archive_sha256": sha256(ARCHIVE),
            "extracted_json_sha256": sha256(SOURCE_JSON),
            "model_artifact_sha256": sha256(ARTIFACT),
            "model_lock_sha256": sha256(MODEL_LOCK),
        },
        "audit": {
            "raw_record_count": len(source),
            "raw_label_support": dict(raw_support),
            "unique_visible_input_count_before_conflict_exclusion": len(groups),
            "conflicting_visible_input_count": len(conflict_keys),
            "conflicting_record_support_by_label": dict(conflict_rows),
            "unique_label_support_after_conflict_exclusion": dict(unique_support),
            "selected_unique_count": len(selected),
            "matched_unique_count": len(matched_indices),
            "matched_record_count": int(matched_weights.sum()),
            "matched_unique_label_support": {label: unique_support[label] for label in mapping},
            "always_normal_accuracy_on_matched_unique": unique_support["Benign"] / len(matched_indices),
            "always_normal_accuracy_on_matched_records": sum(
                multiplicity for _, label, multiplicity in selected if label == "Benign"
            ) / int(matched_weights.sum()),
            "rce_labeled_unique_inputs_containing_encoded_script": sum(
                "<script" in unquote(key[1]).lower() for key in rce_keys
            ),
            "xss_labeled_unique_inputs_without_script_text": sum(
                "<script" not in unquote(key[1]).lower() and "<script" not in unquote(key[2]).lower()
                for key in xss_keys
            ),
        "distinct_method_path_query_name_templates_by_selected_label": {
            label: len(signatures) for label, signatures in coarse_signatures.items()
        },
        "exact_input_overlap_with_modsec_training": train_overlap,
        },
        "matched_external_test": matched_results,
        "withheld_attack": {"source_label": withheld_label, **unknown_results},
        "interpretation_limits": [
            "ATRDF dataset 3 is API traffic, whereas the model was fitted on WordPress requests.",
            "The supplied ATRDF RCE and XSS labels have very few distinct URL/body inputs; row-weighted metrics are duplicate-sensitive.",
            "The withheld Log Forging requests share one method/path/query-name template, so their large count is not broad attack-family diversity.",
            "The model cannot name a class absent from its six-class training vocabulary; withheld-class metrics measure uncertainty and referral only.",
            "No attack header, response field, or ATRDF Attack_Tag was passed to the model.",
        ],
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "audit": output["audit"],
        "matched_unique": {
            name: {
                "accuracy": result["unique"]["accuracy"],
                "macro_f1": result["unique"]["macro_f1_on_four_mapped_labels"],
                "recall": {label: details["recall"] for label, details in result["unique"]["recall_by_class"].items()},
            }
            for name, result in matched_results.items()
        },
        "withheld_attack": output["withheld_attack"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
