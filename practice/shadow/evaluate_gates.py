"""Compare existing frozen evaluations with proposed deployment design targets."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from runtime import HERE, PRACTICE, sha256


def available(name: str) -> Path:
    derived = PRACTICE / "derived" / name
    return derived if derived.exists() else PRACTICE / "reports" / name


def binary_metrics(confusion: dict[str, dict[str, int]]) -> dict:
    benign = sum(confusion["normal"].values())
    attacks = sum(sum(row.values()) for key, row in confusion.items() if key != "normal")
    fn = sum(row.get("normal", 0) for key, row in confusion.items() if key != "normal")
    fp = benign - confusion["normal"].get("normal", 0)
    return {"attacks": attacks, "benign": benign, "false_negatives": fn, "false_positives": fp,
            "attack_false_negative_rate": fn / attacks if attacks else None,
            "benign_false_positive_rate": fp / benign if benign else None}


def criterion(value, boundary, comparison="max", reason=None) -> dict:
    if value is None:
        return {"status": "insufficient", "observed": None, "design_target": boundary, "reason": reason}
    passed = value <= boundary if comparison == "max" else value >= boundary
    return {"status": "pass" if passed else ("insufficient" if comparison == "min" else "fail"),
            "observed": value, "design_target": boundary}


def family_counts() -> dict | None:
    index = PRACTICE / "derived/modsec_wp_family_holdout.jsonl"
    labels_path = PRACTICE / "derived/modsec_wp_final_test_labels.jsonl"
    if not index.exists() or not labels_path.exists():
        return None
    labels = {row["request_id"]: row["label"] for row in map(json.loads, labels_path.read_text(encoding="utf-8").splitlines())}
    families = defaultdict(set)
    for line in index.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] == "test":
            families[labels[row["request_id"]]].add(row["family_id"])
    return {label: len(values) for label, values in families.items()}


def evaluate(targets: dict, latency: dict | None = None) -> dict:
    config = json.loads((HERE / "runtime_config.json").read_text(encoding="utf-8"))
    result_path = available("modsec_wp_final_results.json")
    transfer_path = available("atrdf_transfer_results.json")
    audit_path = available("modsec_wp_uncertainty_audit.json")
    results = json.loads(result_path.read_text(encoding="utf-8"))
    transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    # Model IDs alone cannot detect an edited or stale confusion matrix.
    evidence = json.loads((PRACTICE / "release_evidence.json").read_text(encoding="utf-8"))
    for path in (result_path, transfer_path, audit_path):
        if sha256(path) != evidence["sha256"][path.name]:
            raise ValueError(f"frozen evidence checksum mismatch: {path.name}")
    if sha256(result_path) != audit["provenance"]["final_results_sha256"]:
        raise ValueError("ModSec result checksum differs from the frozen audit")
    if results["model_lock_sha256"] != config["model_lock_sha256"]:
        raise ValueError("ModSec results do not match the runtime lock")
    if transfer["provenance"]["model_artifact_sha256"] != config["model_artifact_sha256"]:
        raise ValueError("ATRDF results do not match the runtime model")
    if sha256(audit_path) != config["uncertainty_audit_sha256"]:
        raise ValueError("frozen thresholds changed")
    if latency is not None and latency.get("model_sha256") != config["model_artifact_sha256"]:
        raise ValueError("latency benchmark does not match the frozen runtime model")
    report = {
        "mode": "observe", "blocking_enabled": False,
        "target_status": targets["status"], "readiness": "not_ready",
        "interpretation": "Targets are proposals. A review referral is not a correct human decision. Frozen challenge data are not production traffic.",
        "sources_sha256": {path.name: sha256(path) for path in (result_path, transfer_path, audit_path)},
        "datasets": {},
    }
    compact = results["models"]["compact_laplace"]["calibrated"]
    classes = results["class_order"]
    confusion = {label: dict(zip(classes, compact["confusion_matrix_true_rows_predicted_columns"][i])) for i, label in enumerate(classes)}
    mapped = transfer["matched_external_test"]["compact_laplace"]["unique"]
    families = family_counts()
    atrdf_diversity = transfer["audit"]["distinct_method_path_query_name_templates_by_selected_label"]
    source_labels = {"normal": "Benign", "sqli": "SQL Injection", "xss": "XSS", "rce": "RCE"}
    for name, matrix, calibration, support, diversity, referral in (
        ("ModSec-WP different-family challenge", confusion, compact["ece_10"],
         {key: value["support"] for key, value in compact["per_class"].items()}, families,
         {key: 1 - audit["referral"][value]["test_coverage"] for key, value in
          (("maxprob", "laplace_maxprob"), ("mutual_information", "laplace_mutual_information"))}),
        ("ATRDF matched-class external test", mapped["confusion_true_rows_predicted_columns"], mapped["ece_10"],
         {key: value["support"] for key, value in mapped["recall_by_class"].items()},
         {key: atrdf_diversity[label] for key, label in source_labels.items()},
         {key: value["mapped_referred_fraction_unique"] for key, value in transfer["withheld_attack"]["uncertainty"].items()}),
    ):
        binary = binary_metrics(matrix)
        gates = {
            "attack_false_negative_rate": criterion(binary["attack_false_negative_rate"], targets["max_attack_false_negative_rate"]),
            "benign_false_positive_rate": criterion(binary["benign_false_positive_rate"], targets["max_benign_false_positive_rate"]),
            "ece_10": criterion(calibration, targets["max_ece_10"]),
            "test_support_per_class": {key: criterion(value, targets["min_unique_test_support_per_class"], "min") for key, value in support.items()},
            "test_family_diversity_per_class": {key: criterion(None if diversity is None else diversity.get(key), targets["min_test_families_per_class"], "min", "family index unavailable") for key in support},
            "review_fraction_by_score": {key: criterion(value, targets["max_review_fraction"]) for key, value in referral.items()},
        }
        report["datasets"][name] = {"binary": binary, "gates": gates,
            "family_count_definition": "frozen coarse family ID" if name.startswith("ModSec") else "method/path/query-name template; differs from ModSec grouping"}
    withheld = transfer["withheld_attack"]
    report["withheld_Log_Forging"] = {"unique_count": withheld["unique_count"],
        "classified_as_normal": withheld["laplace_predicted_class_counts_unique"].get("normal", 0),
        "binary_attack_false_negative_rate_without_review": withheld["laplace_predicted_class_counts_unique"].get("normal", 0) / withheld["unique_count"],
        "unknown_referred_by_score": {name: value["unknown_referred_fraction_unique"] for name, value in withheld["uncertainty"].items()},
        "diversity": criterion(1, targets["min_test_families_per_class"], "min"),
        "human_recovery": "insufficient: no measured human review outcomes"}
    report["system_gates"] = {
        "p95_full_path_ms": criterion(latency.get("latency_ms", {}).get("p95") if latency and latency.get("latency_ms") else None, targets["max_p95_full_path_ms"], reason="run replay on target hardware"),
        "p99_full_path_ms": criterion(latency.get("latency_ms", {}).get("p99") if latency and latency.get("latency_ms") else None, targets["max_p99_full_path_ms"], reason="run replay on target hardware"),
        "independent_applications": criterion(None, targets["min_independent_applications"], "min", "independent app inventory and annotations missing"),
        "live_drift_method_distribution": criterion(None, targets["max_method_distribution_jensen_shannon_divergence"], reason="requires reference and live windows of at least 1000 requests"),
        "live_drift_prediction_distribution": criterion(None, targets["max_prediction_distribution_jensen_shannon_divergence"], reason="requires reference and live windows; label mix may change without model degradation"),
        "live_unseen_family_fraction": criterion(None, targets["max_unseen_family_fraction"], reason="requires privacy-reviewed family extraction and reference corpus"),
        "live_labeled_quality": {"status": "insufficient", "reason": "requires at least 500 independently labeled live-window requests and class support"},
    }
    def statuses(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "status":
                    yield item
                else:
                    yield from statuses(item)
    observed = list(statuses(report))
    report["observed_status"] = "fail" if "fail" in observed else "insufficient" if "insufficient" in observed else "pass"
    report["remaining_evidence"] = "Independent labels, application diversity, live drift and reviewer outcomes remain insufficient. Numerical targets require explicit acceptance before deployment."
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latency-summary", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/design_target_report.json")
    args = parser.parse_args()
    targets = json.loads((HERE / "design_targets.json").read_text(encoding="utf-8"))
    latency = json.loads(args.latency_summary.read_text(encoding="utf-8")) if args.latency_summary else None
    report = evaluate(targets, latency)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"observed_status": report["observed_status"], "readiness": report["readiness"],
                      "blocking_enabled": False, "report": str(args.output)}, ensure_ascii=False))
    raise SystemExit({"pass": 0, "fail": 1, "insufficient": 2}[report["observed_status"]])


if __name__ == "__main__":
    main()
