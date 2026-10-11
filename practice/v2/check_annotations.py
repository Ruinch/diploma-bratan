"""Validate independent human annotation files and report remaining work.

This is a schema/progress gate, not a training entry point. It cannot validate
whether a person actually worked independently or supply missing source rights.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re

from fetch_atrdf4 import DATA, ROOT, digest


def load(path: Path) -> dict[str, dict]:
    result = {}
    if not path.exists():
        return result
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            request_id = row.get("request_id")
            if not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{64}", request_id) or request_id in result:
                raise ValueError(f"Invalid or duplicate request_id in {path}:{line_number}")
            result[request_id] = row
    return result


def valid_time(value: object) -> bool:
    try:
        return isinstance(value, str) and datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Use all unique request ids; default is the 73-request starting sample")
    parser.add_argument("--review-a", type=Path)
    parser.add_argument("--review-b", type=Path)
    parser.add_argument("--adjudications", type=Path, default=DATA / "adjudications.jsonl")
    parser.add_argument("--require-complete", action="store_true", help="Exit 2 unless every expected id has valid review/adjudication")
    args = parser.parse_args()
    suffix = "full" if args.full else "sample"
    a_path = args.review_a or DATA / f"annotations_a_{suffix}.jsonl"
    b_path = args.review_b or DATA / f"annotations_b_{suffix}.jsonl"
    queue_path = DATA / ("review_queue_blind.jsonl" if args.full else "review_sample_blind.jsonl")
    if not queue_path.exists():
        raise FileNotFoundError("Run prepare_atrdf4.py before annotation validation")
    expected = load(queue_path)
    provenance = load(DATA / "provenance_private.jsonl")
    a, b, adjudications = load(a_path), load(b_path), load(args.adjudications)
    protocol = json.loads((ROOT / "protocol_v2.json").read_text(encoding="utf-8"))
    allowed = set(protocol["annotation"]["labels"])
    excluded = {"ambiguous", "not_observable"}
    errors, pending, validated, needs_adjudication = [], [], {}, []
    a_ids, b_ids = set(), set()

    def validate(row: dict, who: str, request_id: str) -> bool:
        identity = row.get("reviewer_id" if who != "adjudicator" else "adjudicator_id")
        fields = ({"request_id", "adjudicator_id", "label", "evidence", "reviewed_at"} if who == "adjudicator"
                  else {"request_id", "reviewer_id", "independent", "label", "evidence", "reviewed_at"})
        if (set(row) != fields or not isinstance(identity, str) or not identity.strip() or row.get("label") not in allowed
                or not isinstance(row.get("evidence"), str) or len(row["evidence"].strip()) < 10
                or not valid_time(row.get("reviewed_at"))
                or (who != "adjudicator" and row.get("independent") is not True)):
            errors.append(f"{request_id}: invalid completed {who} record")
            return False
        return True

    for collection, name in ((a, "review a"), (b, "review b"), (adjudications, "adjudication")):
        extra = set(collection) - set(expected)
        if extra:
            errors.append(f"{name}: {len(extra)} ids outside selected queue")
    for request_id in sorted(expected):
        first, second = a.get(request_id, {}), b.get(request_id, {})
        if first.get("label") is None or second.get("label") is None:
            pending.append(request_id)
            continue
        valid_first = validate(first, "review a", request_id)
        valid_second = validate(second, "review b", request_id)
        if not valid_first or not valid_second:
            continue
        a_ids.add(first["reviewer_id"].strip())
        b_ids.add(second["reviewer_id"].strip())
        if first["reviewer_id"].strip() == second["reviewer_id"].strip():
            errors.append(f"{request_id}: reviewers are the same person")
            continue
        adjudicate = (first["label"] != second["label"] or first["label"] in excluded
                      or provenance[request_id]["source_tag_conflict"])
        if adjudicate:
            resolution = adjudications.get(request_id)
            if not resolution:
                needs_adjudication.append(request_id)
                continue
            if not validate(resolution, "adjudicator", request_id):
                continue
            if resolution["adjudicator_id"].strip() in {first["reviewer_id"].strip(), second["reviewer_id"].strip()}:
                errors.append(f"{request_id}: adjudicator must be a third person")
                continue
            validated[request_id] = resolution["label"]
        else:
            validated[request_id] = first["label"]
    if a_ids & b_ids:
        errors.append("Reviewer identities overlap across the two independent review files")
    complete = len(validated) == len(expected) and not errors
    report = {
        "status": "staged_not_ready",
        "scope": suffix,
        "source_label_access_policy": "Reviewers receive blind queue and blank form only. Provenance and tags are restricted to curator/adjudicator after first review.",
        "expected_unique_requests": len(expected), "valid_reviewed_and_adjudicated_requests": len(validated),
        "pending_two_reviews": len(pending), "pending_adjudication": len(needs_adjudication),
        "schema_error_count": len(errors), "schema_error_examples": errors[:20],
        "validated_label_counts": dict(Counter(validated.values())),
        "supervised_eligible_reviewed_requests": sum(label not in excluded for label in validated.values()),
        "complete_for_selected_queue": complete,
        "training_readiness": False,
        "remaining_readiness_gates": "Even complete sample/full review does not resolve source license, application/generator diversity, group split, sealed final data or class support. This command never marks training ready.",
        "files_sha256": {name: digest(path) if path.exists() else None for name, path in (
            ("queue", queue_path), ("review_a", a_path), ("review_b", b_path), ("adjudications", args.adjudications))}
    }
    output = DATA / f"annotation_progress_{suffix}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_complete and not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
