"""Audit new source labels and export blind review material; never fit a model.

The tracked report has aggregate counts only. Requests and source-tag provenance
remain under derived/v2 because the pinned source specifies no license.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import parse_qsl, urlsplit

from fetch_atrdf4 import DATA, ROOT, digest, verify


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def opaque_id(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def records(path: Path):
    """Stream an ordinary top-level JSON array using the standard library."""
    decoder = json.JSONDecoder()
    buffer, position, ended = "", 0, False
    with path.open(encoding="utf-8") as handle:
        def more() -> bool:
            nonlocal buffer, position, ended
            chunk = handle.read(1024 * 1024)
            buffer = buffer[position:] + chunk
            position = 0
            ended = not chunk
            return bool(chunk)
        more()
        while position < len(buffer) and buffer[position].isspace():
            position += 1
        if not buffer.startswith("[", position):
            raise ValueError("Expected top-level JSON array")
        position += 1
        while True:
            while True:
                while position < len(buffer) and (buffer[position].isspace() or buffer[position] == ","):
                    position += 1
                if position < len(buffer):
                    break
                if not more():
                    raise ValueError("Unterminated JSON array")
            if buffer[position] == "]":
                return
            try:
                value, position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                if ended or not more():
                    raise
                continue
            yield value


def input_key(request: dict) -> tuple[str, str, str]:
    fields = [request.get(name) for name in ("method", "url", "body")]
    if not all(isinstance(value, str) for value in fields):
        raise ValueError("method, URL and body must be present strings")
    method, absolute_url, body = fields
    parts = urlsplit(absolute_url)
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.fragment:
        raise ValueError("Expected absolute HTTP URL without fragment")
    if not re.fullmatch(r"[A-Z]+", method):
        raise ValueError("Unexpected HTTP method")
    return method, (parts.path or "/") + ("?" + parts.query if parts.query else ""), body


def json_shape(value: object, depth: int = 0):
    if depth >= 6:
        return "deep"
    if isinstance(value, dict):
        return {key: json_shape(item, depth + 1) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [sorted({canonical(json_shape(item, depth + 1)) for item in value})]
    return type(value).__name__


def template_id(key: tuple[str, str, str]) -> str:
    method, url, body = key
    parts = urlsplit(url)
    path = "/".join(
        "{number}" if re.fullmatch(r"[0-9]+", segment)
        else "{uuid}" if re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", segment)
        else segment for segment in parts.path.split("/")
    )
    if not body:
        shape = ["empty"]
    else:
        try:
            shape = ["json", json_shape(json.loads(body))]
        except json.JSONDecodeError:
            shape = (["form", sorted({name for name, _ in parse_qsl(body, keep_blank_values=True)})]
                     if "=" in body and "\n" not in body else ["unstructured_text"])
    return opaque_id([method, path, sorted({name for name, _ in parse_qsl(parts.query, keep_blank_values=True)}), shape])


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical(row) + "\n")


def main() -> None:
    source_path = ROOT / "source_manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    path = DATA / source["extracted_file"]
    verify(path, source["extracted_bytes"], source["extracted_sha256"])
    DATA.mkdir(parents=True, exist_ok=True)
    inputs, counts, row_indices = {}, defaultdict(Counter), defaultdict(list)
    raw_labels, methods, authorities, invalid = Counter(), Counter(), Counter(), Counter()
    missing_tags, raw_count = 0, 0
    for index, row in enumerate(records(path)):
        raw_count += 1
        request = row.get("request", {})
        label = request.get("Attack_Tag", "Benign")
        missing_tags += "Attack_Tag" not in request
        if label not in source["source_label_classes"]:
            raise ValueError(f"Unexpected source tag {label!r}")
        raw_labels[label] += 1
        try:
            key = input_key(request)
        except (ValueError, TypeError) as error:
            invalid[str(error)] += 1
            continue
        request_id = opaque_id(key)
        inputs[request_id] = key
        counts[request_id][label] += 1
        row_indices[request_id].append(index)
        methods[key[0]] += 1
        authorities[urlsplit(request["url"]).netloc] += 1

    conflicts = {request_id for request_id, value in counts.items() if len(value) > 1}
    unique_labels, conflict_rows, templates_by_class = Counter(), Counter(), defaultdict(set)
    families, family_labels = defaultdict(list), defaultdict(Counter)
    groups = {}
    for request_id, key in inputs.items():
        group = template_id(key)
        groups[request_id] = group
        families[group].append(request_id)
        family_labels[group].update(counts[request_id].keys())
        if request_id in conflicts:
            conflict_rows.update(counts[request_id])
        else:
            label = next(iter(counts[request_id]))
            unique_labels[label] += 1
            templates_by_class[label].add(group)

    # Both historical tests are audit-only. No source labels or model scores enter
    # the new preparation pipeline. Exact overlap strengthens duplicate scrutiny.
    old_modsec = DATA.parent / "modsec_wp_clean.jsonl"
    old_atrdf = DATA.parent / "dataset_3_train.json"
    overlaps = {}
    if old_modsec.exists():
        old_ids = set()
        with old_modsec.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                old_ids.add(opaque_id(tuple(row[name] for name in ("method", "url", "body"))))
        overlaps["modsec_wp_v1_all_inputs"] = len(set(inputs) & old_ids)
    else:
        overlaps["modsec_wp_v1_all_inputs"] = None
    if old_atrdf.exists():
        old_ids = {opaque_id(input_key(row["request"])) for row in records(old_atrdf)}
        overlaps["atrdf3_already_opened_external_test_source"] = len(set(inputs) & old_ids)
    else:
        overlaps["atrdf3_already_opened_external_test_source"] = None

    ordered = sorted(inputs)
    def blind(request_id):
        method, url, body = inputs[request_id]
        return {"request_id": request_id, "method": method, "url": url, "body": body}
    write_jsonl(DATA / "review_queue_blind.jsonl", (blind(request_id) for request_id in ordered))
    write_jsonl(DATA / "provenance_private.jsonl", (
        {"request_id": request_id, "source_id": source["source_id"], "source_row_indices": row_indices[request_id],
         "source_tag_counts": dict(counts[request_id]), "source_tag_conflict": request_id in conflicts,
         "template_id": groups[request_id], "generator_id": source["generator_id"],
         "application_id": None, "split_role": "unassigned"} for request_id in ordered
    ))

    # Small independent-review start: at most 16 distinct source-template strata
    # per provisional class, plus at most 16 visible-input conflicts. Hide strata
    # from reviewers and use opaque-id order, never predictions or confidence.
    sample_ids = set()
    for label in sorted(source["source_label_classes"]):
        candidates = sorted(request_id for request_id in ordered if counts[request_id].get(label))
        seen = set()
        for request_id in candidates:
            group = groups[request_id]
            if group not in seen:
                sample_ids.add(request_id)
                seen.add(group)
            if len(seen) >= 16:
                break
    sample_ids.update(sorted(conflicts)[:16])
    sample_ids = sorted(sample_ids)
    write_jsonl(DATA / "review_sample_blind.jsonl", (blind(request_id) for request_id in sample_ids))
    blank = lambda request_id: {
        "request_id": request_id, "reviewer_id": "", "independent": False, "label": None,
        "evidence": "", "reviewed_at": ""
    }
    for reviewer in ("a", "b"):
        file = DATA / f"annotations_{reviewer}_sample.jsonl"
        # Preserve manual work on repeat preparation.
        if not file.exists():
            write_jsonl(file, (blank(request_id) for request_id in sample_ids))

    output_names = ["review_queue_blind.jsonl", "review_sample_blind.jsonl", "provenance_private.jsonl", "annotations_a_sample.jsonl", "annotations_b_sample.jsonl"]
    report = {
        "status": "staged_not_ready",
        "provenance": {"source_manifest_sha256": digest(source_path), "protocol_sha256": digest(ROOT / "protocol_v2.json"),
                       "archive_sha256": source["archive_sha256"], "json_sha256": digest(path)},
        "source_label_warning": "Counts below use unreviewed generator/source tags. They are not independent human ground truth.",
        "audit": {
            "raw_records": raw_count, "source_tag_absent_treated_as_provisional_benign": missing_tags,
            "invalid_records": dict(invalid), "raw_source_label_counts": dict(raw_labels),
            "method_record_counts": dict(methods), "observed_authority_record_counts": dict(authorities),
            "unique_visible_inputs": len(inputs), "duplicate_records_beyond_first": sum(methods.values()) - len(inputs),
            "conflicting_unique_visible_inputs": len(conflicts), "conflicting_record_counts_by_source_label": dict(conflict_rows),
            "nonconflicting_unique_source_label_counts": dict(unique_labels),
            "label_blind_coarse_templates": len(families),
            "templates_per_nonconflicting_source_class": {label: len(value) for label, value in templates_by_class.items()},
            "multi_source_label_templates": sum(len(value) > 1 for value in family_labels.values()),
            "largest_template_unique_input_count": max(map(len, families.values())),
            "exact_overlap_with_historical_sources": overlaps,
            "documented_independent_generators": 1, "verified_application_count": 0,
            "completed_independent_reviews": 0, "review_queue_unique_count": len(ordered), "review_sample_count": len(sample_ids)
        },
        "gates": {
            "license_or_permission": "unresolved",
            "independent_review": "pending_two_human_reviewers_and_adjudication",
            "verified_application_diversity": "fails: no application provenance",
            "independent_generator_diversity": "fails: ATRDF only",
            "final_test": "not_collected_or_assigned; ATRDF4 already inspected for staging and cannot be called untouched final",
            "split_roles": "unassigned; no training or model selection authorized by this staging report"
        },
        "outputs_local_only": output_names,
        "derived_output_sha256": {name: digest(DATA / name) for name in output_names},
        "preparation_script_sha256": digest(Path(__file__)),
        "recommended_collection": "At least four documented application deployments and three independent collection/generator processes, with normal user tasks and visible attack evidence, license/consent, collection sessions and template lineage. Collect a fresh final application after development planning."
    }
    (ROOT / "staged_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["audit"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
