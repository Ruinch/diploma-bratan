"""Create once, then verify the preregistered ModSec-WP data protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "modsec_wp_protocol.json"
FILES = {
    "source": ROOT / "data" / "modsec_wp_v2.xlsx",
    "preparation_code": ROOT / "prepare_modsec_wp.py",
    "freeze_code": ROOT / "freeze_modsec_wp.py",
    "requirements": ROOT / "requirements.txt",
    "clean_audit": ROOT / "derived" / "modsec_wp_clean.jsonl",
    "split_index": ROOT / "derived" / "modsec_wp_family_holdout.jsonl",
    "train": ROOT / "derived" / "modsec_wp_train.jsonl",
    "final_test_inputs": ROOT / "derived" / "modsec_wp_final_test_inputs.jsonl",
    "final_test_labels": ROOT / "derived" / "modsec_wp_final_test_labels.jsonl",
    "preparation_report": ROOT / "derived" / "modsec_wp_preparation.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def validate_prepared_data() -> dict:
    clean = read_jsonl(FILES["clean_audit"])
    train = read_jsonl(FILES["train"])
    test_inputs = read_jsonl(FILES["final_test_inputs"])
    test_labels = read_jsonl(FILES["final_test_labels"])
    split = read_jsonl(FILES["split_index"])
    report = json.loads(FILES["preparation_report"].read_text(encoding="utf-8"))

    train_ids = {row["request_id"] for row in train}
    test_ids = {row["request_id"] for row in test_inputs}
    label_ids = {row["request_id"] for row in test_labels}
    split_ids = {row["request_id"] for row in split}
    if len(train_ids) != len(train) or len(test_ids) != len(test_inputs) or len(label_ids) != len(test_labels):
        raise ValueError("Duplicate request ID in a prepared partition")
    if train_ids & test_ids or test_ids != label_ids or train_ids | test_ids != split_ids:
        raise ValueError("Prepared partitions have missing or overlapping request IDs")
    if len(clean) != len(train_ids | test_ids) or {row["request_id"] for row in clean} != train_ids | test_ids:
        raise ValueError("Combined audit table differs from the final partitions")
    if any(set(row) != {"request_id", "method", "url", "body", "label"} for row in train):
        raise ValueError("Training schema contains unexpected columns")
    if any(set(row) != {"request_id", "method", "url", "body"} for row in test_inputs):
        raise ValueError("Final test inputs contain unexpected columns")
    if any(set(row) != {"request_id", "label"} for row in test_labels):
        raise ValueError("Final test labels contain unexpected columns")

    family_sets = defaultdict(set)
    split_by_id = {}
    for row in split:
        if row["request_id"] in split_by_id:
            raise ValueError("Repeated request ID in split index")
        if row["split"] not in {"train", "test"}:
            raise ValueError("Unknown split name")
        split_by_id[row["request_id"]] = row["split"]
        family_sets[row["family_id"]].add(row["split"])
    if any(len(names) != 1 for names in family_sets.values()):
        raise ValueError("A template family crosses the final test boundary")
    if any(split_by_id[row["request_id"]] != "train" for row in train):
        raise ValueError("Training request assigned to test")
    if any(split_by_id[row["request_id"]] != "test" for row in test_inputs):
        raise ValueError("Final test request assigned to train")

    test_label_by_id = {row["request_id"]: row["label"] for row in test_labels}
    clean_by_id = {row["request_id"]: row for row in clean}
    if any(clean_by_id[row["request_id"]] != row for row in train):
        raise ValueError("Training record differs from the cleaned audit table")
    if any(
        {key: clean_by_id[row["request_id"]][key] for key in ("request_id", "method", "url", "body")} != row
        or clean_by_id[row["request_id"]]["label"] != test_label_by_id[row["request_id"]]
        for row in test_inputs
    ):
        raise ValueError("Final test record differs from the cleaned audit table")
    counts = {
        "train": Counter(row["label"] for row in train),
        "test": Counter(test_label_by_id[row["request_id"]] for row in test_inputs),
    }
    if {name: dict(sorted(value.items())) for name, value in counts.items()} != report["split_counts"]:
        raise ValueError("Class counts do not match the preparation report")
    if len(train) + len(test_inputs) != report["clean_requests"]:
        raise ValueError("Prepared partitions do not cover every clean request")
    return {
        "train": len(train),
        "test": len(test_inputs),
        "families": len(family_sets),
        "class_counts": {name: dict(sorted(value.items())) for name, value in counts.items()},
    }


def create_protocol() -> None:
    if PROTOCOL.exists():
        raise FileExistsError(f"Protocol already frozen: {PROTOCOL}")
    validation = validate_prepared_data()
    protocol = {
        "protocol_version": 1,
        "dataset": "ModSec-WP v2",
        "task": "six-class request-time attack-attempt classification",
        "unit": "unique (request_line, request_body) after transaction-level label reconciliation",
        "labels": ["normal", "sqli", "xss", "bruteforce", "fileinclusion-ldf", "rce"],
        "model_input_fields": ["method", "url", "body"],
        "input_rule": "Use the workbook request method and URL verbatim; map absent body to empty string. Fit all learned text transforms on training folds only.",
        "never_model_inputs": [
            "request_id", "family_id", "split", "label", "transaction_id", "event_time",
            "remote_address", "request_host", "request_useragent", "response_*",
            "action*", "message_*", "full_message_line",
        ],
        "label_rule": "Collapse rule rows by transaction; label 20 reviewed PHP upload attempts rce; exclude five request keys with conflicting labels across transactions.",
        "outer_split_rule": "Group by method, path, query parameter names, and body structure. Keep each attack class's largest family in train; put other attack families in final test; add normal-only families until normal test support is about 10%.",
        "outer_split_role": "final held-out different-family challenge; do not use for feature selection, tuning, calibration, threshold selection, or error analysis before models are frozen",
        "training_only_selection": "Choose preprocessing, models, hyperparameters, calibration, and decision thresholds using only the labeled training partition. Record the selected configuration before opening final test labels.",
        "primary_final_metric": "macro-F1 across all six classes",
        "secondary_final_metrics": [
            "per-class precision and recall", "confusion matrix", "negative log-likelihood",
            "multiclass Brier score", "ECE", "risk-coverage curve", "error-detection AUROC",
        ],
        "test_limit": "Family holdout is a challenge distribution, not a representative traffic sample. Only 54 XSS examples are in test; report uncertainty intervals. A three-way family-disjoint split cannot represent brute force in every partition at this grouping level.",
        "validated_counts": validation,
        "sha256": {name: sha256(path) for name, path in FILES.items()},
    }
    PROTOCOL.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {PROTOCOL}")


def verify_protocol() -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    changed = [name for name, path in FILES.items() if sha256(path) != protocol["sha256"][name]]
    if changed:
        raise ValueError(f"Frozen inputs changed: {', '.join(changed)}")
    print(f"Verified protocol v{protocol['protocol_version']}: {protocol['validated_counts']['train']} train, {protocol['validated_counts']['test']} held-out test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true", help="Freeze the current prepared data once")
    args = parser.parse_args()
    if args.create:
        create_protocol()
    else:
        verify_protocol()
