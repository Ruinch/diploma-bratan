"""Request-only audit of original SR-BH2020; never trains or predicts a model."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import parse_qsl, urlsplit

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "practice/derived/new_sources/srbh2020"
SOURCE = BASE / "data_capec_multilabel.csv"
TARGETS = {"66 - SQL Injection": "sqli", "88 - OS Command Injection": "command_injection", "126 - Path Traversal": "path_traversal"}
EXPECTED_SHA = "9c73c90ce6564ae48b14f7179cd864d037a6a130ef69c68c1626ec5d7ce4a910"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def origin_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
        return (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
    return url


def family_key(method: str, url: str, body: str) -> str:
    parsed = urlsplit(url)
    parts = ["<id>" if re.fullmatch(r"\d+|[0-9a-fA-F]{16,}|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", p) else p for p in parsed.path.split("/")]
    query_keys = sorted({key for key, _ in parse_qsl(parsed.query, keep_blank_values=True)})
    if not body:
        body_structure: object = "empty"
    else:
        try:
            value = json.loads(body)
            def structure(v: object) -> object:
                if isinstance(v, dict):
                    return {str(k): structure(x) for k, x in sorted(v.items())}
                if isinstance(v, list):
                    return [structure(x) for x in v[:3]]
                return type(v).__name__
            body_structure = structure(value)
        except (ValueError, TypeError):
            body_structure = sorted({key for key, _ in parse_qsl(body, keep_blank_values=True)}) if "=" in body else "text"
    key = json.dumps([method, "/".join(parts), query_keys, body_structure], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(key.encode()).hexdigest()


def request_id(method: str, url: str, body: str) -> str:
    return hashlib.sha256(json.dumps([method, url, body], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def main() -> None:
    if digest(SOURCE) != EXPECTED_SHA:
        raise ValueError("SR-BH2020 source SHA256 changed")
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    database = BASE / "audit.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("DROP TABLE IF EXISTS requests")
    connection.execute("DROP TABLE IF EXISTS labels")
    connection.execute("CREATE TABLE requests(id TEXT PRIMARY KEY, method TEXT, url TEXT, body TEXT, family TEXT, n INTEGER)")
    connection.execute("CREATE TABLE labels(id TEXT, signature TEXT, mapped TEXT, PRIMARY KEY(id, signature))")
    raw, mapped_raw, methods = Counter(), Counter(), Counter()
    n_rows = n_empty_body = 0
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        label_columns = [key for key in reader.fieldnames or [] if re.match(r"^\d+ - ", key)]
        for row in reader:
            n_rows += 1
            method, url, body = row["request_http_method"], origin_url(row["request_http_request"]), row["request_body"]
            if not body:
                n_empty_body += 1
            methods[method] += 1
            active = sorted(key for key in label_columns if row[key].strip() == "1")
            raw.update(active)
            if active == ["000 - Normal"]:
                mapped = "normal"
            elif len(active) == 1 and active[0] in TARGETS:
                mapped = TARGETS[active[0]]
            elif "000 - Normal" in active and len(active) > 1:
                mapped = "normal_attack_conflict"
            elif len(active) > 1:
                mapped = "multiple_source_labels"
            else:
                mapped = "outside_taxonomy_or_unlabelled"
            mapped_raw[mapped] += 1
            rid = request_id(method, url, body)
            family = family_key(method, url, body)
            connection.execute("INSERT INTO requests VALUES(?,?,?,?,?,1) ON CONFLICT(id) DO UPDATE SET n=n+1", (rid, method, url, body, family))
            connection.execute("INSERT OR IGNORE INTO labels VALUES(?,?,?)", (rid, json.dumps(active), mapped))
            if n_rows % 10000 == 0:
                connection.commit()
    connection.commit()
    supports, families, largest_family = Counter(), defaultdict(set), defaultdict(Counter)
    n_unique = connection.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    conflicts = connection.execute("SELECT COUNT(*) FROM (SELECT id FROM labels GROUP BY id HAVING COUNT(*)>1)").fetchone()[0]
    sample = {}
    private_sample = {}
    unique_status = Counter()
    query = "SELECT r.id,r.method,r.url,r.body,r.family,r.n,GROUP_CONCAT(l.mapped,'|'),COUNT(l.signature) FROM requests r JOIN labels l ON r.id=l.id GROUP BY r.id ORDER BY r.id"
    with (BASE / "request_candidates.jsonl").open("w", encoding="utf-8") as candidates, (BASE / "provenance_private.jsonl").open("w", encoding="utf-8") as provenance:
        for rid, method, url, body, family, count, maps, signatures in connection.execute(query):
            label = maps if signatures == 1 else "conflicting_visible_input"
            unique_status[label] += 1
            request = {"request_id": rid, "method": method, "url": url, "body": body}
            if label in {"normal", *TARGETS.values()}:
                supports[label] += 1
                families[label].add(family)
                largest_family[label][family] += 1
                candidates.write(json.dumps(request, ensure_ascii=False) + "\n")
                provenance.write(json.dumps({"request_id": rid, "source": "srbh2020_v1.2", "application": "authors_wordpress_honeypot", "candidate_family": family, "source_label": label, "raw_multiplicity": count}) + "\n")
            # Stable first request per family, up to 16 families per target and conflicts.
            category = label if label in {"normal", *TARGETS.values(), "conflicting_visible_input"} else None
            if category and len(sample.setdefault(category, {})) < 16 and family not in sample[category]:
                sample[category][family] = request
                private_sample[rid] = {"request_id": rid, "source_label": label, "candidate_family": family, "application": "authors_wordpress_honeypot"}
    records = sorted((r for members in sample.values() for r in members.values()), key=lambda r: r["request_id"])
    with (BASE / "review_sample_blind.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (BASE / "review_sample_private.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(private_sample[record["request_id"]]) + "\n")
    report = {
        "source": "SR-BH2020 original v1.2, doi:10.7910/DVN/OGOIXX", "source_sha256": EXPECTED_SHA,
        "model_fields": ["method", "origin-form URL", "body"], "uses_model_predictions": False,
        "raw_records": n_rows, "empty_body_raw_records": n_empty_body,
        "source_columns": reader.fieldnames, "source_label_column_count": len(label_columns),
        "raw_active_label_counts": dict(raw), "strict_single_label_raw_counts": dict(mapped_raw),
        "unique_visible_requests": n_unique, "duplicate_rows_beyond_first": n_rows - n_unique,
        "conflicting_visible_requests": conflicts, "unique_status_counts": dict(unique_status),
        "strict_single_label_nonconflicting_candidates": dict(supports),
        "candidate_family_counts": {k: len(v) for k, v in families.items()},
        "largest_family_fraction": {k: max(v.values()) / supports[k] for k, v in largest_family.items()},
        "methods_raw": dict(methods), "blind_review_sample_records": len(records),
        "input_format_diagnostics_unique": {
            "empty_method": connection.execute("SELECT COUNT(*) FROM requests WHERE method='' ").fetchone()[0],
            "non_origin_form_target": connection.execute("SELECT COUNT(*) FROM requests WHERE url NOT LIKE '/%' ").fetchone()[0],
            "note": "Raw HTTP asterisk/authority/malformed targets are preserved for audit. Detector ingress compatibility must be checked separately before training or replay."
        },
        "limitations": ["One WordPress honeypot; does not establish multiple independent applications", "Original source labels were manually/semi-automatically reviewed by authors using ModSecurity; not independent reviews in this project", "No separate XSS class; CAPEC-242 Code Injection is not mapped to XSS", "CAPEC-248 Command Injection is not silently merged with CAPEC-88 OS Command Injection", "Multi-label source rows and request-only label conflicts are excluded from single-class candidates", "Family counts are an unvalidated structural heuristic, not independent generator counts", "2020 captures newly acquired by this project are not temporally fresh 2026 traffic", "No train/validation/final partition assigned; no model evaluated"]}
    (ROOT / "practice/sources/srbh2020_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    connection.close()


if __name__ == "__main__":
    main()
