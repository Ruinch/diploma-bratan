"""Bounded, inert ModSecurity ZIP audit. WAF tags are candidates, never labels."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import urllib.parse
import zipfile

try:
    from .fetch import DEFAULT_OUT, EXPECTED_MD5, EXPECTED_SIZE, file_hashes
except ImportError:
    from fetch import DEFAULT_OUT, EXPECTED_MD5, EXPECTED_SIZE, file_hashes

MAX_UNCOMPRESSED = 512 * 1024 * 1024
MAX_MEMBER = 64 * 1024 * 1024
MAX_MEMBERS = 128
MAX_LINE = 2 * 1024 * 1024
MAX_TRANSACTION = 8 * 1024 * 1024
MAX_BODY = 1024 * 1024
MAX_TRANSACTIONS = 250_000
MARKER = re.compile(rb"^--([A-Za-z0-9]+)-([A-Z])--\r?\n?$")
FIELD = re.compile(r'\[([a-z_]+) "((?:\\.|[^"\\])*)"\]')
LOCATION = re.compile(r"(?:found within|against variable| at)\s+['\"]?([A-Z][A-Z0-9_]+)(?=[: .\"'])")
VISIBLE_LOCATIONS = {"ARGS", "ARGS_GET", "ARGS_POST", "ARGS_NAMES", "REQUEST_URI", "REQUEST_URI_RAW",
                     "REQUEST_FILENAME", "REQUEST_BODY", "XML", "FILES", "FILES_NAMES", "MULTIPART_FILENAME"}
HIDDEN_LOCATIONS = {"REQUEST_HEADERS", "REQUEST_HEADERS_NAMES", "REQUEST_COOKIES", "REQUEST_COOKIES_NAMES",
                    "MULTIPART_PART_HEADERS", "REMOTE_ADDR", "REMOTE_PORT", "REQUEST_PROTOCOL"}
SENSITIVE_KEY = re.compile(r"(?i)(?:password|passwd|token|authorization|cookie|secret|session|csrf|api[_-]?key)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PRIMARY = ("sqli", "xss", "command_injection", "path_traversal")


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def safe_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = archive.infolist()
    if len(members) > MAX_MEMBERS:
        raise ValueError("Archive member count exceeds bound")
    total, names, logs = 0, set(), []
    for member in members:
        name = member.filename
        path = PurePosixPath(name)
        if (not name or "\\" in name or "\x00" in name or path.is_absolute()
                or any(part in ("..", ".") or ":" in part for part in path.parts)
                or name in names or stat.S_ISLNK(member.external_attr >> 16)):
            raise ValueError("Unsafe, duplicate or linked ZIP member")
        names.add(name)
        total += member.file_size
        if member.file_size > MAX_MEMBER or total > MAX_UNCOMPRESSED:
            raise ValueError("ZIP uncompressed byte bound exceeded")
        if member.flag_bits & 1:
            raise ValueError("Encrypted ZIP member is unsupported")
        if member.file_size and member.file_size / max(member.compress_size, 1) > 200:
            raise ValueError("ZIP compression ratio exceeds bound")
        if not member.is_dir():
            if path.name != "modsec_audit.anon.log" or len(path.parts) != 2:
                raise ValueError("Unexpected file in pinned ZIP")
            logs.append(member)
    return sorted(logs, key=lambda item: item.filename)


def transactions(handle, diagnostics: collections.Counter):
    """Stream complete A..Z records, retaining only A/B/C/H; discard responses."""
    boundary, section, sections, byte_count = None, None, None, 0
    while True:
        line = handle.readline(MAX_LINE + 1)
        if not line:
            break
        if len(line) > MAX_LINE:
            raise ValueError("Audit log line exceeds byte bound")
        marker = MARKER.fullmatch(line)
        if marker:
            identifier, letter = marker.groups()
            letter = letter.decode("ascii")
            diagnostics["section_" + letter] += 1
            if letter == "A":
                if boundary is not None:
                    diagnostics["incomplete_before_next_A"] += 1
                boundary, section, sections, byte_count = identifier, "A", {"A": []}, len(line)
            elif boundary is None:
                diagnostics["orphan_section"] += 1
            elif identifier != boundary:
                raise ValueError("Interleaved/mismatched transaction boundaries")
            elif letter == "Z":
                diagnostics["complete_records"] += 1
                yield sections
                boundary, section, sections, byte_count = None, None, None, 0
            else:
                section = letter
                if letter in ("B", "C", "H"):
                    if letter in sections:
                        raise ValueError("Repeated request/audit section inside one transaction")
                    sections[letter] = []
        elif boundary is None:
            if line.strip():
                diagnostics["nonempty_outside_records"] += 1
        else:
            byte_count += len(line)
            if byte_count > MAX_TRANSACTION:
                raise ValueError("Transaction byte bound exceeded")
            if section in ("A", "B", "C", "H"):
                sections[section].append(line)
    if boundary is not None:
        diagnostics["incomplete_at_eof"] += 1


def text_bytes(raw: bytes) -> tuple[str, str]:
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1_fallback"


def body_bytes(sections: dict, headers: dict) -> tuple[bytes, set[str]]:
    flags = set()
    content_lengths = headers.get("content-length", [])
    length = None
    if content_lengths:
        if len(set(content_lengths)) != 1 or not content_lengths[0].isdigit():
            flags.add("invalid_or_conflicting_content_length")
        else:
            length = int(content_lengths[0])
    if "C" not in sections:
        if length or headers.get("transfer-encoding"):
            flags.add("body_not_captured")
        return b"", flags
    raw = b"".join(sections["C"])
    # ModSecurity inserts a newline separating content from the next boundary.
    # Content-Length identifies the actual content when the byte count fits.
    if length is not None and len(raw) >= length and raw[length:] in (b"", b"\n", b"\r\n", b"\n\n", b"\r\n\r\n"):
        raw = raw[:length]
    elif raw.endswith(b"\n"):
        raw = raw[:-1]
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if length is not None and len(raw) != length:
            flags.add("body_length_mismatch")
    if len(raw) > MAX_BODY:
        flags.add("body_exceeds_detector_bound")
    return raw, flags


def message_categories(fields: dict[str, list[str]]) -> set[str]:
    tags = set(fields.get("tag", []))
    rule = next(iter(fields.get("id", [])), "")
    categories = set()
    if "attack-sqli" in tags or "OWASP_CRS/WEB_ATTACK/SQL_INJECTION" in tags:
        categories.add("sqli")
    if "attack-xss" in tags or "OWASP_CRS/WEB_ATTACK/XSS" in tags:
        categories.add("xss")
    if "OWASP_CRS/WEB_ATTACK/COMMAND_INJECTION" in tags:
        categories.add("command_injection")
    if rule in ("930100", "930110") or "OWASP_CRS/WEB_ATTACK/DIR_TRAVERSAL" in tags:
        categories.add("path_traversal")
    # Generic LFI includes restricted file access, not necessarily traversal.
    if ("attack-lfi" in tags or "OWASP_CRS/WEB_ATTACK/FILE_INJECTION" in tags) and "path_traversal" not in categories:
        categories.add("other_file_access")
    if "attack-rfi" in tags:
        categories.add("other_remote_file_inclusion")
    for tag, category in (("attack-injection-php", "other_php_injection"),
                          ("attack-injection-nodejs", "other_nodejs_injection"),
                          ("OWASP_CRS/WEB_ATTACK/JAVA_INJECTION", "other_java_injection")):
        if tag in tags:
            categories.add(category)
    if "attack-rce" in tags and "command_injection" not in categories:
        categories.add("other_rce")
    return categories


def parse_record(sections: dict) -> dict:
    a = b"".join(sections.get("A", [])).strip()
    match = re.match(rb"\[[^\]]+\]\s+(\S+)", a)
    if not match:
        raise ValueError("Missing transaction ID in A section")
    tx_hash = hashlib.sha256(match[1]).hexdigest()
    b = sections.get("B", [])
    flags = set()
    if not b:
        return {"transaction_id": tx_hash, "valid_input": False, "flags": ["missing_B"]}
    line, request_encoding = text_bytes(b[0].rstrip(b"\r\n"))
    request_match = re.fullmatch(r"([!#$%&'*+.^_`|~0-9A-Za-z-]{1,32}) (\S+) HTTP/\d(?:\.\d)?", line)
    if not request_match:
        return {"transaction_id": tx_hash, "valid_input": False, "flags": ["malformed_request_line"]}
    method, url = request_match.groups()
    method = method.upper()
    target_form = "origin"
    if url.startswith(("http://", "https://")):
        target = urllib.parse.urlsplit(url)
        url = (target.path or "/") + (("?" + target.query) if target.query else "")
        target_form = "absolute_converted_to_origin"
        if target.fragment:
            flags.add("fragment_in_request_target")
    if not url.startswith("/") or url.startswith("//") or "#" in url:
        flags.add("unsupported_request_target")
    if len(url) > 65536:
        flags.add("url_exceeds_detector_bound")
    headers = collections.defaultdict(list)
    for raw in b[1:]:
        header, _ = text_bytes(raw.rstrip(b"\r\n"))
        if ":" in header:
            key, value = header.split(":", 1)
            headers[key.lower()].append(value.strip())
    raw_body, body_flags = body_bytes(sections, headers)
    flags |= body_flags
    body, body_encoding = text_bytes(raw_body)
    tags, rule_ids, all_categories, visible_categories, hidden_categories, unlocated_categories = set(), set(), set(), set(), set(), set()
    locations = collections.Counter()
    h = sections.get("H", [])
    message_count = 0
    for raw in h:
        message, _ = text_bytes(raw.rstrip(b"\r\n"))
        if not message.startswith("Message:"):
            continue
        message_count += 1
        fields = collections.defaultdict(list)
        for key, value in FIELD.findall(message):
            fields[key].append(value)
        tags.update(fields.get("tag", []))
        rule_ids.update(fields.get("id", []))
        categories = message_categories(fields)
        all_categories |= categories
        # Only the rule's operator prefix identifies the match location. The
        # bracketed data field contains attacker-controlled text and is not a
        # trustworthy place to search for variable names.
        found = set(LOCATION.findall(message.split("[file", 1)[0]))
        locations.update(found)
        if found & VISIBLE_LOCATIONS:
            visible_categories |= categories
        elif found & HIDDEN_LOCATIONS:
            hidden_categories |= categories
        else:
            unlocated_categories |= categories
    if not h:
        flags.add("missing_H")
    primary = sorted(all_categories & set(PRIMARY))
    visible_primary = sorted(visible_categories & set(PRIMARY))
    other = sorted(category for category in all_categories if category not in PRIMARY)
    if len(primary) > 1 or (primary and other):
        signature = "mixed_source_categories"
    elif len(primary) == 1:
        signature = primary[0]
    else:
        signature = "other_or_untagged"
    privacy = set()
    parsed = urllib.parse.urlsplit(url)
    params = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=4096)
    if any(SENSITIVE_KEY.search(key) for key, _ in params):
        privacy.add("sensitive_query_key")
    if re.search(r'(?i)(?:["\'&?{\s]|^)(?:password|passwd|token|secret|session|csrf|api[_-]?key)["\']?\s*[:=]', body):
        privacy.add("sensitive_body_key")
    if EMAIL.search(url) or EMAIL.search(body):
        privacy.add("email_like_visible_value")
    if headers.get("authorization") or headers.get("cookie"):
        privacy.add("credentials_or_session_headers_in_raw_archive")
    decoded = url + "\n" + body
    for _ in range(3):
        decoded = urllib.parse.unquote(decoded)
    traversal_retained = bool(re.search(r"(?:^|[/\\=\s])\.\.(?:[/\\]|$)", decoded))
    if "path_traversal" in primary and not traversal_retained:
        flags.add("traversal_syntax_not_retained_in_visible_input")
    key = hashlib.sha256(json_text([method, url, body]).encode("utf-8")).hexdigest()
    return {"transaction_id": tx_hash, "request_id": key, "method": method, "url": url, "body": body,
            "valid_input": True, "flags": sorted(flags), "tags": sorted(tags), "rule_ids": sorted(rule_ids),
            "source_categories": sorted(all_categories), "visible_categories": sorted(visible_categories),
            "hidden_categories": sorted(hidden_categories), "unlocated_categories": sorted(unlocated_categories),
            "source_signature": signature, "source_tag_signature": hashlib.sha256(json_text(sorted(tags)).encode()).hexdigest(),
            "privacy_flags": sorted(privacy), "message_count": message_count, "matched_locations": dict(locations),
            "target_form": target_form, "request_encoding": request_encoding, "body_encoding": body_encoding}


def new_state(record: dict, member: str) -> dict:
    return {"raw_records": 1, "members": [member],
            **{field: record[field] for field in ("flags", "tags", "rule_ids", "source_categories", "visible_categories",
                "hidden_categories", "unlocated_categories", "privacy_flags")},
            "source_signatures": [record["source_signature"]], "source_tag_signatures": [record["source_tag_signature"]]}


def merge_state(left: dict, right: dict) -> dict:
    return {"raw_records": left["raw_records"] + right["raw_records"],
            **{field: sorted(set(left[field]) | set(right[field])) for field in left if field != "raw_records"}}


def eligibility(state: dict) -> str:
    if "transaction_id_input_conflict" in state["flags"]:
        return "transaction_id_input_conflict"
    if len(state["source_signatures"]) > 1:
        return "source_candidate_conflict"
    primary = set(state["source_categories"]) & set(PRIMARY)
    other = set(state["source_categories"]) - set(PRIMARY)
    if len(primary) > 1 or (primary and other):
        return "mixed_source_categories"
    if not primary:
        return "other_or_untagged"
    if set(state["flags"]):
        return "input_or_capture_needs_audit"
    target = next(iter(primary))
    if target not in state["visible_categories"]:
        if target in state["hidden_categories"]:
            return "evidence_only_in_omitted_fields"
        return "matched_location_not_established"
    return "candidate_" + target


def audit(directory: Path, audit_output: Path | None = None) -> dict:
    directory = directory.resolve()
    archive_path = directory / "owasp.zip"
    actual = file_hashes(archive_path)
    if actual["size"] != EXPECTED_SIZE or actual["md5"] != EXPECTED_MD5:
        raise ValueError("Pinned archive fails size/MD5")
    output = (audit_output if audit_output is not None else directory / "audit").resolve()
    if directory.resolve() not in output.resolve().parents:
        raise ValueError("Audit output must remain inside its private source directory")
    if output.exists():
        raise FileExistsError("Audit output exists; preserve it and choose a new --audit-out directory")
    output.mkdir()
    database = output / "private_request_index.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=DELETE")
    connection.execute("PRAGMA max_page_count=131072")
    connection.execute("CREATE TABLE tx (tx_id TEXT, request_id TEXT, method TEXT, url TEXT, body TEXT, state TEXT, PRIMARY KEY(tx_id, request_id))")
    connection.execute("CREATE TABLE inputs (request_id TEXT PRIMARY KEY, method TEXT, url TEXT, body TEXT, state TEXT, transaction_count INTEGER, eligibility TEXT)")
    parse_diagnostics, raw_counters = collections.Counter(), collections.Counter()
    raw_by_class, tags, rules, locations, privacy, flags, encodings, target_forms, methods = (collections.Counter() for _ in range(9))
    member_reports = []
    raw_count = 0
    with zipfile.ZipFile(archive_path) as archive:
        members = safe_members(archive)
        for member in members:
            digest = hashlib.sha256()
            member_diag = collections.Counter()
            with archive.open(member) as handle:
                # The wrapper hashes every streamed byte without another extraction/read.
                class HashedReader:
                    def readline(self, limit):
                        value = handle.readline(limit)
                        digest.update(value)
                        return value
                for sections in transactions(HashedReader(), member_diag):
                    raw_count += 1
                    if raw_count > MAX_TRANSACTIONS:
                        raise ValueError("Raw transaction count exceeds bound")
                    record = parse_record(sections)
                    if not record["valid_input"]:
                        raw_counters["invalid_input_records"] += 1
                        flags.update(record["flags"])
                        continue
                    raw_counters["valid_input_records"] += 1
                    raw_by_class[record["source_signature"]] += 1
                    tags.update(record["tags"])
                    rules.update(record["rule_ids"])
                    locations.update(record["matched_locations"])
                    privacy.update(record["privacy_flags"])
                    flags.update(record["flags"])
                    encodings.update(("request:" + record["request_encoding"], "body:" + record["body_encoding"]))
                    target_forms[record["target_form"]] += 1
                    methods[record["method"]] += 1
                    state = new_state(record, member.filename)
                    previous = connection.execute("SELECT state FROM tx WHERE tx_id=? AND request_id=?",
                                                  (record["transaction_id"], record["request_id"])).fetchone()
                    if previous:
                        state = merge_state(json.loads(previous[0]), state)
                        connection.execute("UPDATE tx SET state=? WHERE tx_id=? AND request_id=?",
                                           (json_text(state), record["transaction_id"], record["request_id"]))
                    else:
                        connection.execute("INSERT INTO tx VALUES (?,?,?,?,?,?)", (record["transaction_id"], record["request_id"],
                                           record["method"], record["url"], record["body"], json_text(state)))
            parse_diagnostics.update(member_diag)
            member_reports.append({"member": member.filename, "size": member.file_size,
                                   "sha256": digest.hexdigest(), "complete_records": member_diag["complete_records"]})
            connection.commit()
    conflicted_ids = {row[0] for row in connection.execute("SELECT tx_id FROM tx GROUP BY tx_id HAVING count(*)>1")}
    transaction_count = connection.execute("SELECT count(DISTINCT tx_id) FROM tx").fetchone()[0]
    tx_entries = connection.execute("SELECT count(*) FROM tx").fetchone()[0]
    cursor = connection.execute("SELECT tx_id,request_id,method,url,body,state FROM tx")
    for tx_id, key, method, url, body, raw_state in cursor:
        state = json.loads(raw_state)
        if tx_id in conflicted_ids:
            state["flags"].append("transaction_id_input_conflict")
        previous = connection.execute("SELECT state,transaction_count FROM inputs WHERE request_id=?", (key,)).fetchone()
        if previous:
            state = merge_state(json.loads(previous[0]), state)
            connection.execute("UPDATE inputs SET state=?,transaction_count=? WHERE request_id=?", (json_text(state), previous[1]+1, key))
        else:
            connection.execute("INSERT INTO inputs VALUES (?,?,?,?,?,?,?)", (key,method,url,body,json_text(state),1,"pending"))
    connection.commit()
    statuses, primary_counts, source_conflict_counts, input_privacy = (collections.Counter() for _ in range(4))
    candidate_members = collections.defaultdict(set)
    tag_conflicts = 0
    unique_count = 0
    for key, raw_state in connection.execute("SELECT request_id,state FROM inputs"):
        unique_count += 1
        state = json.loads(raw_state)
        status = eligibility(state)
        statuses[status] += 1
        input_privacy.update(state["privacy_flags"])
        if len(state["source_tag_signatures"]) > 1:
            tag_conflicts += 1
        if len(state["source_signatures"]) > 1:
            source_conflict_counts.update(state["source_signatures"])
        if status.startswith("candidate_"):
            name = status.removeprefix("candidate_")
            primary_counts[name] += 1
            candidate_members[name].update(state["members"])
        connection.execute("UPDATE inputs SET eligibility=? WHERE request_id=?", (status,key))
    connection.commit()
    connection.close()
    report = {
        "schema_version": 1, "status": "acquired_audited_source_candidates_only",
        "source": "Zenodo 17178461 / production ModSecurity July-August 2025",
        "archive": actual, "license": "CC-BY-4.0 per official Zenodo metadata",
        "paper_claim_raw_records": 147205, "raw_complete_records": raw_count,
        "paper_claim_count_matches": raw_count == 147205,
        "paper_count_discrepancy_policy": "Do not force the source count. Record actual complete A/Z transactions and the external reported count separately; discrepancy needs source clarification.",
        "valid_visible_input_records": raw_counters["valid_input_records"],
        "invalid_input_records": raw_counters["invalid_input_records"],
        "unique_transaction_ids_with_valid_inputs": transaction_count,
        "transaction_id_input_conflicts": len(conflicted_ids),
        "repeated_same_transaction_input_records": raw_counters["valid_input_records"] - tx_entries,
        "unique_method_url_body": unique_count,
        "duplicate_visible_rows_beyond_first": raw_counters["valid_input_records"] - unique_count,
        "raw_source_category_signatures": dict(raw_by_class),
        "unique_eligibility_status": dict(statuses),
        "primary_source_candidates_request_observable": {name: primary_counts[name] for name in PRIMARY},
        "normal_candidates": 0,
        "source_candidate_conflicting_unique_inputs": statuses["source_candidate_conflict"],
        "source_tag_set_conflicting_unique_inputs": tag_conflicts,
        "conflict_source_category_support": dict(source_conflict_counts),
        "matched_variable_root_counts": dict(locations), "source_tag_counts": dict(tags), "rule_id_counts": dict(rules),
        "raw_input_or_capture_flags": dict(flags), "raw_privacy_flags": dict(privacy),
        "unique_visible_input_privacy_flags": dict(input_privacy),
        "raw_methods": dict(methods), "raw_target_forms": dict(target_forms), "encoding_counts": dict(encodings),
        "member_count": len(member_reports), "members": member_reports, "parser_diagnostics": dict(parse_diagnostics),
        "candidate_capture_days_per_class": {name: len(candidate_members[name]) for name in PRIMARY},
        "independent_human_reviews": 0, "training_ready": False, "final_test_eligible": False,
        "tool_sha256": {name: file_hashes(Path(__file__).parent / name)["sha256"] for name in ("audit.py", "fetch.py")},
        "private_index": {"path": str(database.relative_to(directory)), **file_hashes(database)},
        "feature_policy": "Only B request method/target and C body. A/H are audit/grouping/provenance, never features. E/F response parts are discarded.",
        "candidate_policy": "CRS categories and locations select review candidates only. SQL/XSS and explicit command/traversal categories stay unconfirmed. Generic RCE/LFI/PHP/Java are not taxonomy aliases; none become normal.",
        "visibility_policy": "A primary category requires a WAF matched variable in URL/body-derived fields; header/cookie-only and unlocated matches stay excluded audits. Traversal also needs parent-path syntax retained after bounded decoding.",
        "privacy_policy": "Anonymization does not certify safe sharing. Private raw/index not exposed in a review UI; no queue generated. Heuristic privacy flags are not a complete privacy audit.",
        "limitations": [
            "Only WAF-flagged production requests; no verified benign population or missed-WAF attacks.",
            "One production server with WordPress-related content; multiple independent applications are not established.",
            "30 daily files are one collection process, not 30 independent generators or template lineages.",
            "July-August 2025 traffic is newly acquired, not freshly captured 2026 traffic.",
            "Labels are rule detections, subject to false positives, rule configuration and disabled-rule selection.",
            "URL/file anonymization can remove useful attack syntax and application context.",
            "Observability is inferred from logged match locations, not semantic verification by a person.",
            "No independent annotation, confirmed lineages, role assignment, training, prediction or replay performed.",
        ],
    }
    (output / "aggregate_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--audit-out", type=Path, help="New immutable child directory under --data; default: audit")
    args = parser.parse_args()
    report = audit(args.data, args.audit_out)
    print(json.dumps({key: report[key] for key in ("raw_complete_records", "paper_claim_count_matches", "unique_method_url_body",
                     "primary_source_candidates_request_observable", "unique_eligibility_status", "training_ready")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
