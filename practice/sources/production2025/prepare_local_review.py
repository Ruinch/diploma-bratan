"""Create a small immutable local blind audit sample; never assigns human labels."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import urllib.parse

try:
    from .audit import EMAIL, PRIMARY, SENSITIVE_KEY, file_hashes, json_text
    from .fetch import DEFAULT_OUT
except ImportError:
    from audit import EMAIL, PRIMARY, SENSITIVE_KEY, file_hashes, json_text
    from fetch import DEFAULT_OUT


def screen(row: dict, state: dict) -> set[str]:
    """Conservative heuristic screening, not privacy certification or relabeling."""
    reasons = set(state["privacy_flags"])
    reasons.update(state["flags"])
    if len(row["url"]) > 4096 or len(row["body"]) > 8192:
        reasons.add("large_visible_record")
    decoded = row["url"] + "\n" + row["body"]
    for _ in range(3):
        decoded = urllib.parse.unquote(decoded)
    if EMAIL.search(decoded):
        reasons.add("decoded_email_like_value")
    if re.search(r"(?<!\d)\d{10,}(?!\d)", decoded):
        reasons.add("long_numeric_visible_value")
    keys = urllib.parse.parse_qsl(urllib.parse.urlsplit(row["url"]).query,
                                  keep_blank_values=True, max_num_fields=4096)
    if any(SENSITIVE_KEY.search(key) or key.lower() in ("pwd", "pass", "auth", "accesskey") for key, _ in keys):
        reasons.add("sensitive_query_key")
    if re.search(r'''(?i)(?:["'&?{\s]|^)(?:password|passwd|pwd|pass|token|authorization|cookie|secret|session|csrf|api[_-]?key|accesskey)["']?\s*[:=]''', decoded):
        reasons.add("decoded_sensitive_key")
    return reasons


def prepare(index: Path, output: Path) -> dict:
    index = index.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Choose a new review directory; never replace a queue given to a person")
    quotas = {"candidate_" + name: 4 for name in PRIMARY}
    quotas["other_or_untagged"] = 9
    uri = index.as_uri() + "?mode=ro"
    database = sqlite3.connect(uri, uri=True)
    database.row_factory = sqlite3.Row
    selected, provenance, pool = [], [], {}
    exclusion_reasons = collections.Counter()
    for status, quota in quotas.items():
        eligible, rejected, taken = 0, 0, 0
        for record in database.execute("SELECT request_id,method,url,body,state,eligibility FROM inputs WHERE eligibility=? ORDER BY request_id", (status,)):
            row = {field: record[field] for field in ("request_id", "method", "url", "body")}
            state = json.loads(record["state"])
            reasons = screen(row, state)
            if reasons:
                rejected += 1
                exclusion_reasons.update(reasons)
                continue
            eligible += 1
            if taken < quota:
                selected.append(row)
                provenance.append({"request_id": row["request_id"], "selection_stratum_private": status,
                                   "source_categories_not_human_labels": state["source_categories"],
                                   "source_capture_members_private": state["members"],
                                   "screening_flags_at_selection": [], "raw_records": state["raw_records"]})
                taken += 1
        pool[status] = {"eligible_after_heuristic_screen": eligible, "rejected": rejected, "selected": taken, "quota": quota}
    database.close()
    selected.sort(key=lambda row: hashlib.sha256(("local-audit-v1:" + row["request_id"]).encode()).hexdigest())
    output.mkdir(parents=True)
    queue = output / "requests_blind.jsonl"
    queue.write_text("".join(json_text(row) + "\n" for row in selected), encoding="utf-8")
    mapping = output / "provenance_private.jsonl"
    mapping.write_text("".join(json_text(row) + "\n" for row in sorted(provenance, key=lambda row: row["request_id"])), encoding="utf-8")
    manifest = {
        "schema_version": 1, "status": "local_first_human_audit_sample_pending_review",
        "source": "Production2025 source-tag candidate strata, not human ground truth",
        "unique_requests": len(selected), "queue_sha256": file_hashes(queue)["sha256"],
        "private_source_index": {"path": str(index), **file_hashes(index)},
        "private_provenance_sha256": file_hashes(mapping)["sha256"],
        "selection": pool, "exclusion_reason_counts": dict(exclusion_reasons),
        "completed_human_reviews": 0, "human_labels_assigned_automatically": False,
        "queue_fields": ["request_id", "method", "url", "body"],
        "source_predictions_and_labels_in_queue": False,
        "input_payloads_modified": False, "local_only": True, "external_publication_authorized": False,
        "privacy_certified": False, "training_ready": False, "final_test_eligible": False,
        "selection_bias": "Small purposive source-tag strata after conservative length/privacy/capture screening; not a representative sample and not an accuracy estimate.",
        "context_policy": "Only visible request fields are shown. Anonymized paths and missing application context can require ambiguous/not_observable; no attack or normal label is inferred from the selection stratum.",
        "next_action": "One real person reviews locally without this private manifest/provenance. A second human review is unavailable; this remains a first-person audit.",
    }
    (output / "manifest_private.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_OUT / "audit/private_request_index.sqlite3")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "review_sample_local_1")
    args = parser.parse_args()
    manifest = prepare(args.index, args.out)
    print(json.dumps({key: manifest[key] for key in ("unique_requests", "queue_sha256", "completed_human_reviews", "training_ready", "selection")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
