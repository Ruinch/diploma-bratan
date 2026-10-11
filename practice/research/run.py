"""Guarded prospective fit and one-time final evaluation.

Commands use a reviewed release, not the old opened tests. No flag bypasses the
human/provenance/split gates. Developer smoke checks live only in test_research.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.metrics import f1_score

from .comparison import Comparison
from .measures import (paired_cluster_bootstrap, probability_metrics, referral_metrics,
                       risk_at_coverage, risk_curve, temperature_scale)
from .release_gate import PROTOCOL, ROOT, checked_reference, read_jsonl, sha256, verify_release


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def code_hashes() -> dict:
    return {name: sha256(ROOT / name) for name in ("run.py", "comparison.py", "bayesian_softmax.py", "measures.py", "release_gate.py")}


def fit(manifest_path: Path, output: Path) -> None:
    manifest, roles, gate = verify_release(manifest_path)
    if output.exists():
        raise FileExistsError("Run output exists; preserve a frozen run instead of overwriting it")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    save_json(output / "release_checks.json", gate)
    seeds = protocol["models"]["seeds"]
    mc_seeds = protocol["models"]["mc_seeds"]
    artifacts, selection = {}, {}
    for seed, mc_seed in zip(seeds, mc_seeds):
        model = Comparison(seed=seed, mc_seed=mc_seed).fit(roles["fit"], roles["selection"], roles["calibration"])
        artifact = output / f"model_seed_{seed}.joblib"
        joblib.dump(model, artifact, compress=3)
        artifacts[str(seed)] = {"path": artifact.name, "sha256": sha256(artifact)}
        selection[str(seed)] = model.selection_
    save_json(output / "model_lock.json", {
        "status": "fit_complete_final_not_evaluated", "protocol_sha256": sha256(PROTOCOL),
        "release_manifest": str(manifest_path.resolve()), "release_sha256": sha256(manifest_path),
        "sealed_final_labels_sha256": manifest["sealed_final_labels_sha256"],
        "final_inputs": manifest["roles"]["final_inputs"],
        "artifacts": artifacts, "selection": selection, "code_hashes": code_hashes(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "os": platform.platform(),
                        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
                        "thread_settings": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
        "costs": manifest.get("preregistered_costs"),
        "blocking_enabled": False,
    })


def evaluate(output: Path, labels_path: Path) -> None:
    lock = json.loads((output / "model_lock.json").read_text(encoding="utf-8"))
    if lock["code_hashes"] != code_hashes() or lock["protocol_sha256"] != sha256(PROTOCOL):
        raise ValueError("Code/protocol changed after fit; preserve the frozen run")
    manifest_path = Path(lock["release_manifest"])
    if lock["release_sha256"] != sha256(manifest_path):
        raise ValueError("Release manifest changed after fit")
    # Hash checking does not parse/expose final labels.
    if sha256(labels_path) != lock["sealed_final_labels_sha256"]:
        raise ValueError("Final labels do not match the preregistered sealed hash")
    rows = read_jsonl(checked_reference(lock["final_inputs"], manifest_path.parent))
    with (output / "evaluation_started.json").open("x", encoding="utf-8") as handle:
        json.dump({"status": "started_once", "label_hash": lock["sealed_final_labels_sha256"]}, handle)
    models, stored = {}, {}
    with (output / "final_predictions.jsonl").open("x", encoding="utf-8") as handle:
        for seed, reference in lock["artifacts"].items():
            models[seed] = model = joblib.load(checked_reference(reference, output))
            raw, mi = model.predict(rows)
            stored[seed] = (raw, mi)
            for index, row in enumerate(rows):
                handle.write(json.dumps({"request_id": row["request_id"], "seed": seed,
                                         "class_order": model.classes_.tolist(),
                                         "probability": {name: probability[index].tolist() for name, probability in raw.items()},
                                         "mutual_information": float(mi[index])}) + "\n")
    # Labels are first parsed only after every seed's final predictions are saved.
    label_rows = read_jsonl(labels_path)
    labels = {row["request_id"]: row["label"] for row in label_rows}
    if len(labels) != len(label_rows) or set(labels) != {row["request_id"] for row in rows}:
        raise ValueError("Final labels do not align one-to-one with frozen request ids")
    y = np.array([labels[row["request_id"]] for row in rows])
    group = np.array([row["split_component_id"] for row in rows])
    report = {"status": "one_time_fresh_final_evaluation", "seed_results": {}, "blocking_enabled": False,
              "support": {label: int(np.sum(y == label)) for label in np.unique(y)},
              "final_application_count": len({row["application_id"] for row in rows}),
              "unknown_attack_test": "not included in this primary final; collect and seal a separate prespecified unknown-attack set"}
    report["seed_interpretation"] = "Seeds describe algorithm variability on the same frozen test; they are not independent datasets or additional test examples."
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    floors = protocol["readiness_floors"]
    final_class_support = {}
    for label in protocol["primary_classes"]:
        matching = [row for row in rows if labels[row["request_id"]] == label]
        lineages = len({row["template_lineage_id"] for row in matching})
        final_class_support[label] = {"unique_requests": len(matching), "template_lineages": lineages,
                                      "primary_claim_support_pass": len(matching) >= floors["primary_claim_final_unique_requests_per_class"] and lineages >= floors["primary_claim_final_template_lineages_per_class"]}
    report["class_support_gate"] = final_class_support
    report["application_transfer_scope"] = "observed fresh held-out application(s); do not generalize from one application to all web applications"
    for seed, (raw, mi) in stored.items():
        model = models[seed]
        if not set(y) <= set(model.classes_):
            raise ValueError("Primary final contains unsupported labels; keep other attacks in a separate novelty test")
        seed_report = {"models": {}, "paired_group_bootstrap": {}}
        for name, probability in raw.items():
            calibrated = temperature_scale(probability, model.temperatures[name])
            prediction = model.classes_[probability.argmax(axis=1)]
            seed_report["models"][name] = {
                "raw": probability_metrics(y, probability, model.classes_),
                "calibrated": probability_metrics(y, calibrated, model.classes_), "referral": {}}
            for variant, probs in (("raw", probability), ("calibrated", calibrated)):
                key = name + ":max_probability_" + variant
                seed_report["models"][name]["referral"]["max_probability_" + variant] = referral_metrics(
                    y, prediction, 1 - probs.max(axis=1), model.thresholds[key], costs=lock["costs"])
        bayes_prediction = model.classes_[raw["bayesian"].argmax(axis=1)]
        seed_report["models"]["bayesian"]["referral"]["mutual_information"] = referral_metrics(
            y, bayes_prediction, mi, model.thresholds["bayesian:mutual_information"], costs=lock["costs"])
        left = model.classes_[raw["deterministic"].argmax(axis=1)]
        seed_report["paired_group_bootstrap"]["bayesian_minus_deterministic_macro_f1"] = paired_cluster_bootstrap(
            group, left, bayes_prediction,
            lambda ids, pred: f1_score(y[ids], pred[ids], labels=model.classes_, average="macro", zero_division=0))
        error = bayes_prediction != y
        seed_report["paired_group_bootstrap"]["mi_minus_same_bayesian_max_probability_aurc"] = paired_cluster_bootstrap(
            group, 1 - raw["bayesian"].max(axis=1), mi,
            lambda ids, scores: np.mean(risk_curve(error[ids], scores[ids])[1]))
        # Prespecified equal-workload ranking description. It does not change
        # calibration thresholds or choose a favorable final-data operating point.
        equal_workload = paired_cluster_bootstrap(
            group, 1 - raw["bayesian"].max(axis=1), mi,
            lambda ids, scores: risk_at_coverage(error[ids], scores[ids], 0.8))
        equal_workload.update({
            "status": "descriptive_equal_workload_ranking_not_deployment_threshold_test",
            "coverage": 0.8,
            "same_bayesian_predictions": True,
            "tie_policy": "Uniform random selection within equal scores; fractional cutoff uses expected counts.",
            "thresholds_retuned": False,
        })
        seed_report["paired_group_bootstrap"]["mi_minus_same_bayesian_max_probability_risk_at_coverage_0_8"] = equal_workload
        # Same predicted labels; only the score and its prespecified calibration
        # threshold change. Empty acceptance in a bootstrap draw is reported, never
        # converted into an invented zero risk.
        max_score = 1 - raw["bayesian"].max(axis=1)
        max_threshold = model.thresholds["bayesian:max_probability_raw"]
        mi_threshold = model.thresholds["bayesian:mutual_information"]
        accepted_max = max_score <= max_threshold
        accepted_mi = mi <= mi_threshold
        def accepted_risk(ids, acceptance):
            chosen = acceptance[ids]
            return float(np.mean(error[ids][chosen])) if chosen.any() else float("nan")
        risk_difference = paired_cluster_bootstrap(group, accepted_max, accepted_mi, accepted_risk)
        seed_report["paired_group_bootstrap"]["mi_minus_same_bayesian_max_probability_accepted_risk"] = risk_difference
        target = protocol["proposed_decision_rule"]
        interval = risk_difference["percentile_95_ci"]
        point = risk_difference["delta_right_minus_left"]
        statistical_pass = point is not None and all(value is not None for value in interval) and (
            -point >= target["minimum_accepted_error_rate_reduction_absolute"] and interval[1] < 0)
        seed_report["proposed_benefit_check"] = {
            "accepted_risk_improvement_and_interval_pass": bool(statistical_pass),
            "calibration_referral_budget": model.referral_budget,
            "realized_referral_load_max_probability": float(np.mean(~accepted_max)),
            "realized_referral_load_mi": float(np.mean(~accepted_mi)),
            "complete_http_audit_latency_gate": "not_measured_by_in_process_benchmark",
            "overall_practical_benefit": "not_demonstrated_without_complete_latency_and_workload_assessment",
            "target_status": target["status"],
        }
        scenarios = target["illustrative_cost_scenarios"]
        seed_report["illustrative_cost_sensitivity_not_owner_policy"] = {}
        for miss_cost in scenarios["missed_attack"]:
            costs = {"missed_attack": miss_cost, "false_alarm": scenarios["false_alarm"],
                     "wrong_attack_type": scenarios["wrong_attack_type"], "review": scenarios["review"]}
            seed_report["illustrative_cost_sensitivity_not_owner_policy"][str(miss_cost)] = {
                "mi": referral_metrics(y, bayes_prediction, mi, mi_threshold, costs=costs)["assumed_cost_per_request"],
                "same_bayesian_max_probability": referral_metrics(y, bayes_prediction, max_score, max_threshold, costs=costs)["assumed_cost_per_request"],
                "human_review_correctness": "unknown",
            }
        # Timings are measured after quality predictions; no temperature/threshold is adjusted.
        seed_report["in_process_latency"] = model.benchmark(rows[:min(len(rows), 100)], repeats=3)
        latencies = seed_report["in_process_latency"]
        seed_report["in_process_bayesian_overhead"] = {
            "p95_ratio_to_map": latencies["bayesian"]["p95_ms"] / latencies["deterministic"]["p95_ms"],
            "p95_increment_ms": latencies["bayesian"]["p95_ms"] - latencies["deterministic"]["p95_ms"],
            "complete_http_audit_path_measured": False,
        }
        report["seed_results"][seed] = seed_report
    save_json(output / "final_results.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    checker = commands.add_parser("check")
    checker.add_argument("--release", type=Path, required=True)
    trainer = commands.add_parser("fit")
    trainer.add_argument("--release", type=Path, required=True)
    trainer.add_argument("--out", type=Path, required=True)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--run", type=Path, required=True)
    evaluator.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "check":
            _, _, report = verify_release(args.release)
            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif args.command == "fit":
            fit(args.release, args.out)
        else:
            evaluate(args.run, args.labels)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Research run refused: {exc}\n")


if __name__ == "__main__":
    main()
