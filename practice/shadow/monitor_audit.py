"""Unlabeled drift signals from private audit summaries, never request text."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from evaluate_gates import criterion
from runtime import HERE, sha256


def js_divergence(left: Counter, right: Counter) -> float:
    """Jensen-Shannon divergence in nats, range [0, ln(2)]."""
    nleft, nright = sum(left.values()), sum(right.values())
    if not nleft or not nright:
        raise ValueError("both windows need observations")
    total = 0.0
    for key in left.keys() | right.keys():
        p, q = left[key] / nleft, right[key] / nright
        mixture = (p + q) / 2
        total += (p * math.log(p / mixture) if p else 0) / 2
        total += (q * math.log(q / mixture) if q else 0) / 2
    return total


def aggregate(path: Path) -> dict:
    labels, methods, reviews = Counter(), Counter(), Counter()
    model_hashes = set()
    invalid = count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        result = event["result"]
        model_hashes.add(result["model_sha256"])
        if not result.get("prediction_available", "label" in result):
            invalid += 1
            continue
        count += 1
        labels[result["label"]] += 1
        methods[event["input_summary"]["method"]] += 1
        for name, referred in result["review_by_score"].items():
            reviews[name] += referred
    return {"accepted_count": count, "unsupported_count": invalid, "labels": labels, "methods": methods,
            "reviews": reviews, "model_hashes": model_hashes}


def monitor(reference: Path, current: Path) -> dict:
    targets = json.loads((HERE / "design_targets.json").read_text(encoding="utf-8"))
    reference_data, current_data = aggregate(reference), aggregate(current)
    config = json.loads((HERE / "runtime_config.json").read_text(encoding="utf-8"))
    if reference_data["model_hashes"] != {config["model_artifact_sha256"]} or current_data["model_hashes"] != {config["model_artifact_sha256"]}:
        raise ValueError("audit windows must match the frozen runtime model")
    sufficient = min(reference_data["accepted_count"], current_data["accepted_count"]) >= targets["minimum_live_window_requests"]
    gates = {}
    for name, field, boundary in (("method_js", "methods", "max_method_distribution_jensen_shannon_divergence"),
                                  ("prediction_js", "labels", "max_prediction_distribution_jensen_shannon_divergence")):
        gates[name] = criterion(js_divergence(reference_data[field], current_data[field]) if sufficient else None,
                                targets[boundary], reason="both windows need at least 1000 accepted requests")
    count = current_data["accepted_count"]
    gates["review_fraction"] = {name: criterion(value / count if count else None, targets["max_review_fraction"])
                                for name, value in current_data["reviews"].items()}
    return {"mode": "observe", "blocking_enabled": False,
            "reference_sha256": sha256(reference), "current_sha256": sha256(current),
            "reference_accepted": reference_data["accepted_count"], "current_accepted": count,
            "current_unsupported": current_data["unsupported_count"], "drift_gates": gates,
            "divergence_definition": "Jensen-Shannon divergence using natural logarithms; 0 identical, ln(2) disjoint",
            "labeled_quality": {"status": "insufficient", "reason": "audit contains no independently verified labels"},
            "unseen_families": {"status": "insufficient", "reason": "audit intentionally excludes request text; family extractor requires separate reviewed input pipeline"},
            "interpretation": "Changed method/label frequencies are drift signals, not measured changes in accuracy."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/drift_report.json")
    args = parser.parse_args()
    result = monitor(args.reference, args.current)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
