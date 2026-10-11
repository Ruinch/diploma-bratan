"""Freeze retrospective source-labelled roles without weakening human review gates.

No fitting, prediction, outcome-driven splitting, or final-test claim lives here.
Original sources and pending blind-review groups are kept separate from outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import parse_qsl, unquote_plus, urlsplit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CLASSES = ("normal", "sqli", "xss", "command_injection", "path_traversal")
ROLES = ("fit", "selection", "calibration", "diagnostic_holdout")
SR = ROOT / "practice/derived/new_sources/srbh2020"
MOD = ROOT / "practice/derived/modsec_wp_clean.jsonl"
BLIND = ROOT / "practice/derived/review_round_1/requests_blind.jsonl"
DEFAULT_OUTPUT = ROOT / "practice/derived/exploratory/source_roles"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def canonical_id(row: dict) -> str:
    return stable_hash([row["method"], row["url"], row["body"]])


def valid_request(row: dict) -> bool:
    method, url, body = (row.get(key) for key in ("method", "url", "body"))
    return (all(isinstance(value, str) for value in (method, url, body)) and
            bool(method) and len(method) <= 32 and method.isascii() and method.isalpha() and
            url.startswith("/") and "\r" not in url and "\n" not in url and len(url) <= 65536 and
            len(body.encode("utf-8")) <= 1048576)


def decoded(value: str) -> str:
    # Repeated percent encoding is a representation change, never a new group.
    for _ in range(3):
        changed = unquote_plus(value)
        if changed == value:
            break
        value = changed
    return value.casefold()


# Preserve a fixed grammar vocabulary; arbitrary identifiers, markers and numeric
# constants are deliberately collapsed. This is a heuristic, not verified lineage.
GRAMMAR = frozenset("""
select union all distinct from where and or not in is null true false if case when then else end
as cast char concat substring substr mid ascii ord sleep benchmark waitfor delay information_schema
schema_name table_name column_name database user password version load_file outfile into update insert
delete drop create exec execute declare convert count limit offset order by group having like regexp
script svg img iframe object embed input video audio body div a href src onerror onload onclick
javascript alert confirm prompt document window cookie eval function this dataset style expression
cat id whoami ls pwd echo printf ping curl wget bash sh cmd powershell system exec passthru php
etc passwd shadow proc self environ windows win ini boot var log www html home tmp root
wp admin content includes login cron xmlrpc index blog api vulnerabilities sql xss r d v
php js css jpg jpeg png gif ico txt html htm json xml svg bak old zip tar gz git env
""".split())
TOKEN = re.compile(r"[a-z_][a-z_0-9]*|0x[0-9a-f]+|[0-9]+|[^\w\s]|[\u0080-\uffff]+")


def skeleton(value: str) -> str:
    parts = []
    for token in TOKEN.findall(decoded(value)):
        if token in GRAMMAR:
            parts.append(token)
        elif token[0].isdigit():
            parts.append("#")
        elif token[0].isalnum() or token[0] == "_":
            parts.append("~")
        else:
            parts.append(token)
    return " ".join(parts)


ACTIVE = (
    ("sqli", re.compile(r"\b(?:select|union|sleep|benchmark|waitfor|information_schema|load_file)\b")),
    ("xss", re.compile(r"<(?:script|svg|img|iframe|object|embed)\b|javascript\s*:|\bon(?:error|load|click)\s*=")),
    ("command", re.compile(r"(?:^|[;&|])\s*(?:cat|id|whoami|ls|pwd|echo|printf|ping|curl|wget|bash|sh|cmd|powershell)\b")),
    ("traversal", re.compile(r"\.\.[/\\]")),
)


def fingerprints(row: dict) -> list[str]:
    parsed = urlsplit(row["url"])
    query = parse_qsl(parsed.query, keep_blank_values=True)
    body = row["body"]
    try:
        value = json.loads(body) if body else None
    except (ValueError, TypeError):
        value = None
    values = [parsed.path] + [value for _, value in query]
    if isinstance(value, (dict, list)):
        def struct(item: object) -> object:
            if isinstance(item, dict):
                return {skeleton(str(key)): struct(x) for key, x in sorted(item.items())}
            if isinstance(item, list):
                return [struct(x) for x in item]
            if isinstance(item, str):
                values.append(item)
                return skeleton(item)
            return type(item).__name__
        body_structure = ["json", struct(value)]
    elif "=" in body and "Content-Disposition" not in body:
        pairs = parse_qsl(body, keep_blank_values=True)
        values.extend(x for _, x in pairs)
        body_structure = ["form", sorted((skeleton(key), skeleton(x)) for key, x in pairs)]
    else:
        values.append(body)
        body_structure = ["text", skeleton(body)]
    main = [row["method"].upper(), skeleton(parsed.path),
            sorted((skeleton(key), skeleton(x)) for key, x in query), body_structure]
    keys = ["request-template:" + stable_hash(main)]
    # Same active payload skeleton is coupled across endpoints and sources.
    for value in values:
        text = decoded(value)
        for kind, pattern in ACTIVE:
            match = pattern.search(text)
            if match:
                payload = text[match.start():] if kind == "traversal" else text
                keys.append("active-payload:" + stable_hash([kind, skeleton(payload)]))
    return sorted(set(keys))


def legacy_mod_family(row: dict) -> str:
    """Preserve the coarse families of the already opened v1 experiment intact."""
    parsed = urlsplit(row["url"])
    query_names = tuple(sorted(name for name, _ in parse_qsl(parsed.query, keep_blank_values=True)))
    body = row["body"]
    if not body:
        body_type = "empty"
    elif "<methodCall>" in body:
        match = re.search(r"<methodName>(.*?)</methodName>", body, re.S)
        body_type = "xmlrpc:" + (match.group(1) if match else "unknown")
    elif "Content-Disposition: form-data" in body:
        body_type = "multipart:" + ",".join(sorted(set(re.findall(r'name="([^"]+)"', body))))
    elif "=" in body:
        body_type = "form:" + ",".join(sorted(name for name, _ in parse_qsl(body, keep_blank_values=True)))
    else:
        body_type = "other"
    return "legacy-mod-family:" + stable_hash([row["method"], parsed.path, query_names, body_type])


class Components:
    def __init__(self):
        self.parent: dict[str, str] = {}
        self.first: dict[str, str] = {}

    def find(self, key: str) -> str:
        parent = self.parent[key]
        if parent != key:
            self.parent[key] = self.find(parent)
        return self.parent[key]

    def add(self, request: str, keys: list[str]) -> None:
        self.parent.setdefault(request, request)
        for key in keys:
            previous = self.first.setdefault(key, request)
            left, right = self.find(request), self.find(previous)
            if left != right:
                self.parent[max(left, right)] = min(left, right)


def json_lines(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(output: Path) -> dict:
    if output.exists():
        raise FileExistsError("Roles directory exists; preserve this frozen retrospective split")
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    rows: dict[str, dict] = {}
    status = Counter()
    raw_counts: dict[str, Counter] = defaultdict(Counter)
    conflicts = set()
    components = Components()
    source_paths = [SR / "request_candidates.jsonl", SR / "provenance_private.jsonl", MOD, BLIND]

    def ingest(row: dict, label: str, source: str, extra_keys: list[str]) -> None:
        raw_counts[source][label] += 1
        if not valid_request(row):
            status["unsupported_ingress"] += 1
            return
        rid = canonical_id(row)
        # Upper-casing method also determines a collision key, since the model
        # input representation deliberately upper-cases the method.
        row = {key: row[key] for key in ("method", "url", "body")}
        row["method"] = row["method"].upper()
        rid = canonical_id(row)
        components.add(rid, fingerprints(row) + extra_keys)
        if rid in rows:
            status["exact_duplicate_occurrences"] += 1
            if rows[rid]["label"] != label:
                conflicts.add(rid)
            rows[rid]["source_ids"].add(source)
        else:
            rows[rid] = dict(row, request_id=rid, label=label, source_ids={source})

    requests = json_lines(SR / "request_candidates.jsonl")
    provenance = json_lines(SR / "provenance_private.jsonl")
    sentinel = object()
    from itertools import zip_longest
    for request, origin in zip_longest(requests, provenance, fillvalue=sentinel):
        if request is sentinel or origin is sentinel or request["request_id"] != origin["request_id"]:
            raise ValueError("SR-BH request/provenance alignment changed")
        label = origin["source_label"]
        if label not in CLASSES or label == "xss":
            raise ValueError("Unexpected SR-BH target mapping")
        ingest(request, label, "srbh2020", [])
    for row in json_lines(MOD):
        if row["label"] in {"normal", "sqli", "xss"}:
            ingest(row, row["label"], "modsec_wp", [legacy_mod_family(row)])
        else:
            status["modsec_outside_exact_taxonomy"] += 1

    # Link pending annotation requests before selecting data: every linked close
    # component is excluded, even when a blind request was not a source candidate.
    blind_ids = []
    for row in json_lines(BLIND):
        if not valid_request(row):
            continue
        row = dict(row, method=row["method"].upper())
        rid = canonical_id(row)
        blind_ids.append(rid)
        components.add(rid, fingerprints(row))
    blocked = {components.find(rid) for rid in blind_ids}
    survivors = []
    before_counts = Counter()
    component_sizes = Counter()
    for rid, row in rows.items():
        group = components.find(rid)
        before_counts[row["label"]] += 1
        component_sizes[group] += 1
        if rid in conflicts:
            status["conflicting_visible_inputs_excluded"] += 1
        elif group in blocked:
            status["blind_review_component_members_excluded"] += 1
        else:
            row["split_component_id"] = group
            survivors.append(row)
    grouped_counts = defaultdict(Counter)
    for row in survivors:
        grouped_counts[row["label"]][row["split_component_id"]] += 1
    selected = []
    selected_counts = Counter()
    group_label_counts = Counter()
    for row in sorted(survivors, key=lambda item: item["request_id"]):
        label, group = row["label"], row["split_component_id"]
        if selected_counts[label] >= protocol["sampling"]["max_unique_per_class"][label]:
            continue
        if group_label_counts[group, label] >= protocol["sampling"]["max_unique_per_component_per_class"]:
            continue
        selected.append(row)
        selected_counts[label] += 1
        group_label_counts[group, label] += 1
    roles = {role: [] for role in ROLES}
    role_groups = {role: set() for role in ROLES}
    for row in selected:
        group = row["split_component_id"]
        draw = int(stable_hash([protocol["split_seed"], group])[:16], 16) / 2**64
        role = "fit" if draw < .5 else "selection" if draw < .7 else "calibration" if draw < .85 else "diagnostic_holdout"
        sources = sorted(row.pop("source_ids"))
        row.update(source_id="+".join(sources), application_id="historical-source:" + "+".join(sources),
                   source_label_status="publisher_candidate_not_independently_reviewed",
                   template_lineage_id=group, lineage_status="unverified_conservative_heuristic")
        roles[role].append(row)
        role_groups[role].add(group)
    intersections = {f"{left}:{right}": len(role_groups[left] & role_groups[right])
                     for index, left in enumerate(ROLES) for right in ROLES[index + 1:]}
    if any(intersections.values()):
        raise AssertionError("A connected component crossed retrospective roles")
    supports = {role: dict(Counter(row["label"] for row in members)) for role, members in roles.items()}
    missing = {role: [label for label in CLASSES if not supports[role].get(label)] for role in ROLES}
    report = {
        "status": "frozen_retrospective_source_labelled_exploratory_roles",
        "independent_human_reviewers": 0, "fresh_final_test": False,
        "protocol_sha256": sha256(HERE / "protocol.json"), "preparation_code_sha256": sha256(Path(__file__)),
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "source_candidate_counts": {source: dict(counts) for source, counts in raw_counts.items()},
        "filter_counts": dict(status), "exact_label_conflict_requests": len(conflicts),
        "unique_valid_before_filter_counts": dict(before_counts),
        "pending_blind_valid_requests": len(blind_ids), "excluded_blind_components": len(blocked),
        "surviving_counts": dict(Counter(row["label"] for row in survivors)),
        "surviving_heuristic_components_per_class": {label: len(counts) for label, counts in grouped_counts.items()},
        "largest_surviving_component_per_class": {label: max(counts.values()) if counts else 0 for label, counts in grouped_counts.items()},
        "largest_global_component_before_blind_filter": max(component_sizes.values()),
        "selected_counts": dict(selected_counts), "selected_unique": len(selected),
        "role_support": supports, "role_groups": {role: len(groups) for role, groups in role_groups.items()},
        "role_class_groups": {role: {label: len({row["split_component_id"] for row in members if row["label"] == label}) for label in CLASSES} for role, members in roles.items()},
        "group_intersections": intersections, "missing_classes": missing,
        "fit_possible_all_five_classes": not any(missing[role] for role in ("fit", "selection", "calibration")),
        "source_class_confounding": {"normal_and_sqli": "both historical sources", "xss": "ModSec-WP only", "command_injection_and_path_traversal": "SR-BH2020 only"},
        "limitations": protocol["limitations"], "blocking_enabled": False,
    }
    # Create only after every preparation calculation succeeds; no existing role
    # may be silently replaced and no failed coverage gate triggers resplitting.
    output.mkdir(parents=True)
    references = {}
    for role, members in roles.items():
        if role == "diagnostic_holdout":
            inputs_path, labels_path = output / "holdout_inputs.jsonl", output / "holdout_labels.jsonl"
            with inputs_path.open("x", encoding="utf-8") as inputs, labels_path.open("x", encoding="utf-8") as labels:
                for row in members:
                    labels.write(json.dumps({"request_id": row["request_id"], "label": row["label"]}, ensure_ascii=False) + "\n")
                    inputs.write(json.dumps({key: value for key, value in row.items() if key != "label"}, ensure_ascii=False) + "\n")
            references["holdout_inputs"] = {"path": inputs_path.name, "sha256": sha256(inputs_path)}
            references["holdout_labels"] = {"path": labels_path.name, "sha256": sha256(labels_path)}
        else:
            path = output / f"{role}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in members:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            references[role] = {"path": path.name, "sha256": sha256(path)}
    report["roles"] = references
    save_json(output / "prepare_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
