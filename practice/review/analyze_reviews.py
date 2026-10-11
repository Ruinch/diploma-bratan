"""Independent annotation agreement/adjudication. Never certifies model readiness."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

from server import HERE, load_queue


def load_reviews(path: Path, allowed: set[str], identities: set[str], adjudication=False) -> dict:
    if not path.exists():
        return {}
    rows = {}
    who = "adjudicator_id" if adjudication else "reviewer_id"
    fields = {"request_id", who, "label", "evidence", "reviewed_at"}
    if not adjudication:
        fields.add("independent")
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if set(row) != fields or row["label"] not in allowed:
            raise ValueError("Invalid annotation schema or class")
        if not isinstance(row[who], str) or not row[who].strip():
            raise ValueError("Reviewer identity missing")
        if not isinstance(row["evidence"], str) or len(row["evidence"].strip()) < 10:
            raise ValueError("Visible evidence missing")
        if not adjudication and row["independent"] is not True:
            raise ValueError("Independent review not confirmed")
        time = datetime.fromisoformat(row["reviewed_at"].replace("Z", "+00:00"))
        if time.tzinfo is None:
            raise ValueError("Timestamp must contain timezone")
        identity = row[who].strip()
        identities.add(identity)
        if row["request_id"] in rows and rows[row["request_id"]][who].strip() != identity:
            raise ValueError("An annotation journal cannot change reviewer identity")
        # Corrections remain in the journal; the most recent entry is evaluated.
        rows[row["request_id"]] = row
    return rows


def agreement(first: list[str], second: list[str]) -> dict:
    n = len(first)
    if not n:
        return {"paired_count": 0, "agreement": None, "cohen_kappa": None}
    observed = sum(a == b for a, b in zip(first, second)) / n
    a, b = Counter(first), Counter(second)
    chance = sum(a[label] * b[label] for label in a.keys() | b.keys()) / n**2
    return {"paired_count": n, "agreement": observed,
            "cohen_kappa": (observed - chance) / (1 - chance) if chance < 1 else None,
            "kappa_undefined_reason": "Only one observed class in both reviews" if chance == 1 else None}


def analyze(queue: Path, review_a: Path, review_b: Path, adjudications: Path | None = None,
            conflict_ids: set[str] | None = None) -> tuple[dict, list[dict]]:
    requests = {row["request_id"]: row for row in load_queue(queue)}
    config = json.loads((HERE / "review_config.json").read_text(encoding="utf-8"))
    allowed, excluded = set(config["labels"]), set(config["excluded_supervised_labels"])
    a_ids, b_ids, c_ids = set(), set(), set()
    a = load_reviews(review_a, allowed, a_ids)
    b = load_reviews(review_b, allowed, b_ids)
    queue_hash = hashlib.sha256(queue.read_bytes()).hexdigest()
    for path, identities in ((review_a, a_ids), (review_b, b_ids)):
        metadata = path.with_suffix(path.suffix + ".meta.json")
        if metadata.exists():
            binding = json.loads(metadata.read_text(encoding="utf-8"))
            if (binding.get("queue_sha256") != queue_hash
                    or identities - {binding.get("reviewer_id")}
                    or binding.get("config_version") != config["version"]):
                raise ValueError("Review journal was completed for a different queue, person or taxonomy")
    c = load_reviews(adjudications, allowed, c_ids, True) if adjudications else {}
    if a_ids & b_ids or c_ids & (a_ids | b_ids):
        raise ValueError("Two reviewers and adjudicator must be different people")
    for collection in (a, b, c):
        if set(collection) - set(requests):
            raise ValueError("Annotation includes requests outside the selected blind queue")
    conflict_ids = conflict_ids or set()
    if conflict_ids - set(requests):
        raise ValueError("Conflict list contains unknown request ids")
    paired = sorted(set(a) & set(b))
    disagreement = [rid for rid in paired if a[rid]["label"] != b[rid]["label"]]
    pending_adjudication, resolved, rejected = [], [], []
    for rid in paired:
        label_a, label_b = a[rid]["label"], b[rid]["label"]
        needs = label_a != label_b or label_a in excluded or rid in conflict_ids
        if needs and rid not in c:
            pending_adjudication.append(rid)
            continue
        label = c[rid]["label"] if needs else label_a
        if label in excluded:
            rejected.append({"request_id": rid, "label": label})
        else:
            resolved.append({"request_id": rid, "label": label})
    stats = agreement([a[rid]["label"] for rid in paired], [b[rid]["label"] for rid in paired])
    stats.update({"expected_requests": len(requests), "completed_review_a": len(a), "completed_review_b": len(b),
                  "pending_two_reviews": len(requests) - len(paired), "disagreement_count": len(disagreement),
                  "pending_adjudication_count": len(pending_adjudication),
                  "resolved_supervised_count": len(resolved), "excluded_after_adjudication_count": len(rejected),
                  "resolved_label_counts": dict(Counter(row["label"] for row in resolved)),
                  "complete_selected_queue": len(resolved) + len(rejected) == len(requests),
                  "human_independence_verification": "Curator must verify identities and blind working conditions; software only checks supplied fields.",
                  "training_readiness": False,
                  "scope": "Selected queue only; agreement is not ground-truth accuracy or approval of all source records.",
                  "queue_sha256": queue_hash,
                  "disagreement_ids": disagreement, "pending_adjudication_ids": pending_adjudication})
    return stats, resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--review-a", type=Path, required=True)
    parser.add_argument("--review-b", type=Path, required=True)
    parser.add_argument("--adjudications", type=Path)
    parser.add_argument("--conflicts", type=Path, help="JSON array of opaque ids requiring third-person review")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolved", type=Path, required=True)
    args = parser.parse_args()
    if len({path.resolve() for path in (args.queue, args.review_a, args.review_b, args.output, args.resolved)}) != 5:
        raise ValueError("Input and output paths must be different")
    if args.output.exists() or args.resolved.exists():
        raise FileExistsError("Choose new output names; existing analysis is preserved")
    conflicts = set(json.loads(args.conflicts.read_text(encoding="utf-8"))) if args.conflicts else None
    report, resolved = analyze(args.queue, args.review_a, args.review_b, args.adjudications, conflicts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.resolved.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.resolved.write_text("".join(json.dumps(row) + "\n" for row in resolved), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("expected_requests", "paired_count", "agreement", "cohen_kappa", "pending_adjudication_count", "training_readiness")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
