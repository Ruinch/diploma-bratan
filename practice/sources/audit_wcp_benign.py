"""Audit genuine browser captures without sending HTTP traffic to their sites."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import parse_qsl, urlsplit

from audit_srbh2020 import family_key, origin_url, request_id

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "practice/derived/new_sources/wcp_benign"
MANIFEST = ROOT / "practice/sources/wcp_benign_manifest.json"
SENSITIVE = re.compile(r"(?:password|passwd|pwd|token|secret|authorization|credential|session|cookie|email|e-mail|phone|mobile|firstname|lastname|address|username)", re.I)


def safe_review_candidate(url: str, body: str) -> bool:
    """Select intact requests for review; never substitute redacted model input."""
    if len(url) > 1500 or len(body) > 3000:
        return False
    pairs = parse_qsl(urlsplit(url).query, keep_blank_values=True)
    pairs += parse_qsl(body, keep_blank_values=True) if "=" in body else []
    if any(SENSITIVE.search(key) for key, _ in pairs):
        return False
    if re.search(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|(?:\b\d[ -]?){10,}\b", url + " " + body):
        return False
    if body.lstrip().startswith(("{", "[")) and SENSITIVE.search(body):
        return False
    if re.search(r"[A-Za-z0-9_\-]{48,}", url + " " + body):
        return False
    return True


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = {}
    provenance = defaultdict(list)
    per_capture = {}
    methods, body_types = Counter(), Counter()
    invalid = 0
    for member in manifest["selection"]:
        path = ROOT / member["local_path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != member["sha256"]:
            raise ValueError(f"Capture SHA256 changed: {member['archive_member']}")
        rows = json.loads(data)
        capture_ids, capture_families, capture_methods, hosts = set(), set(), Counter(), Counter()
        n_body = 0
        for row_number, row in enumerate(rows, 1):
            method, url, body = row.get("method"), row.get("url"), row.get("data")
            body_types[type(body).__name__] += 1
            if not isinstance(method, str) or not isinstance(url, str) or not isinstance(body, str):
                invalid += 1
                continue
            url = origin_url(url)
            methods[method] += 1
            capture_methods[method] += 1
            n_body += bool(body)
            rid = request_id(method, url, body)
            family = family_key(method, url, body)
            records.setdefault(rid, {"request_id": rid, "method": method, "url": url, "body": body})
            capture_ids.add(rid)
            capture_families.add(family)
            headers = row.get("headers", {})
            host = next((str(value) for key, value in headers.items() if key.lower() == "host"), "") if isinstance(headers, dict) else ""
            hosts[host] += 1
            provenance[rid].append({"capture": member["archive_member"], "row": row_number, "candidate_family": family, "original_host": host})
        per_capture[member["archive_member"]] = {"raw_records": len(rows), "unique_visible_requests": len(capture_ids), "candidate_families": len(capture_families), "nonempty_body_raw": n_body, "methods": dict(capture_methods), "distinct_original_hosts": len({h for h in hosts if h}), "capture_identity": "Source archive filename identifies browser visit collection; third-party requests may be present"}
    with (BASE / "request_candidates.jsonl").open("w", encoding="utf-8") as candidates, (BASE / "provenance_private.jsonl").open("w", encoding="utf-8") as private:
        for rid in sorted(records):
            candidates.write(json.dumps(records[rid], ensure_ascii=False) + "\n")
            private.write(json.dumps({"request_id": rid, "source": "wcp_benign_captures_2024", "source_label": "normal", "lineage": provenance[rid]}, ensure_ascii=False) + "\n")
    sample = {}
    sampled_groups = defaultdict(set)
    sampled_counts = Counter()
    safe_ids = {rid for rid, request in records.items() if safe_review_candidate(request["url"], request["body"])}
    # Prefer body-bearing and uncommon methods, then stable ID; retain structural diversity.
    ordered_ids = sorted(safe_ids, key=lambda rid: (not bool(records[rid]["body"]), records[rid]["method"] == "GET", rid))
    for rid in ordered_ids:
        for lineage in provenance[rid]:
            capture, family = lineage["capture"], lineage["candidate_family"]
            if sampled_counts[capture] < 12 and family not in sampled_groups[capture]:
                sample[rid] = records[rid]
                sampled_groups[capture].add(family)
                sampled_counts[capture] += 1
    with (BASE / "review_sample_blind.jsonl").open("w", encoding="utf-8") as stream, (BASE / "review_sample_private.jsonl").open("w", encoding="utf-8") as private:
        for rid in sorted(sample):
            stream.write(json.dumps(sample[rid], ensure_ascii=False) + "\n")
            private.write(json.dumps({"request_id": rid, "source_label": "normal", "lineage": provenance[rid]}, ensure_ascii=False) + "\n")
    raw_count = sum(c["raw_records"] for c in per_capture.values())
    report = {"source": "openappsec WAF Comparison Project genuine legitimate browser captures", "source_repo_commit": "8ec8263eebba76816601f7c7052f8ffb83e31312", "source_zip_version_id": manifest["source_version_id"], "licence": "Apache-2.0 (legitimate dataset and tooling)", "model_fields": ["method", "origin-form URL", "data as body"], "features_exclude_headers_and_capture_identity": True, "uses_model_predictions": False, "capture_collections": len(per_capture), "raw_records": raw_count, "invalid_records": invalid, "unique_visible_requests": len(records), "duplicate_rows_beyond_first": raw_count - invalid - len(records), "visible_requests_shared_across_captures": sum(len({p['capture'] for p in lineage}) > 1 for lineage in provenance.values()), "methods_raw": dict(methods), "source_body_types": dict(body_types), "per_capture": per_capture, "safe_review_candidate_count": len(safe_ids), "blind_review_sample_records": len(sample), "privacy_screen": "Select intact modest-size records without obvious sensitive query/body keys, emails, long numeric identifiers or long token-like strings. Raw captures/provenance stay ignored. Screening is not a guarantee of absence of private data; curator must inspect before sharing.", "limitations": ["Normal is the source's browsing-procedure label, not independent ground truth", "Seven capture filenames identify different site visits; embedded third-party requests and shared components must be grouped together", "Browser collection run is one source, not seven independent generators", "Captured in 2024; newly acquired in 2026 does not mean collected in 2026", "No attack classes in this subset; do not confound source identity with attack class", "No training/validation/final role assigned; no model evaluated", "Family counts are a structural heuristic, not validated independent families"]}
    (ROOT / "practice/sources/wcp_benign_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
