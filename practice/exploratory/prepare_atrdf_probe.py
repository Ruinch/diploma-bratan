"""Prepare a retrospective ATRDF3 stress probe, with no model predictions.

This already opened source cannot become a fresh final test. Original source
labels are not independently verified. Exact conflicting visible inputs are
excluded before deterministic hash sampling. Headers/response are never inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import parse_qsl, unquote, urlsplit

from practice.research.comparison import request_text


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "derived/dataset_3_train.json"
EXPECTED_SHA = "add9846820733535eb6a33df3931769df699d2c3fc9d618a84b16e892b2d0aea"
MAPPING = {"Benign": "normal", "SQL Injection": "sqli", "XSS": "xss", "Log Forging": "log_forging"}
CAPS = {"normal": 6000, "sqli": 2000, "xss": None, "log_forging": None}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def opaque_id(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def stream_records(path: Path):
    """Stream the pinned ordinary JSON array without loading response/header trees."""
    decoder = json.JSONDecoder()
    buffer, position, ended = "", 0, False
    with path.open(encoding="utf-8") as stream:
        def more():
            nonlocal buffer, position, ended
            chunk = stream.read(1024 * 1024)
            buffer, position, ended = buffer[position:] + chunk, 0, not chunk
            return bool(chunk)
        more()
        while position < len(buffer) and buffer[position].isspace():
            position += 1
        if position >= len(buffer) or buffer[position] != "[":
            raise ValueError("Expected top-level array")
        position += 1
        first = True
        while True:
            while position >= len(buffer) or buffer[position].isspace():
                if position < len(buffer):
                    position += 1
                elif not more():
                    raise ValueError("Unterminated JSON array")
            if buffer[position] == "]":
                position += 1
                remainder = buffer[position:] + stream.read()
                if remainder.strip():
                    raise ValueError("Trailing content after JSON array")
                return
            if not first:
                if buffer[position] != ",":
                    raise ValueError("Missing array separator")
                position += 1
                while position >= len(buffer) or buffer[position].isspace():
                    if position < len(buffer):
                        position += 1
                    elif not more():
                        raise ValueError("Unterminated JSON array")
                if buffer[position] == "]":
                    raise ValueError("Trailing array comma")
            while True:
                try:
                    value, position = decoder.raw_decode(buffer, position)
                    break
                except json.JSONDecodeError:
                    if ended or not more():
                        raise
            if not isinstance(value, dict):
                raise ValueError("Expected record object")
            first = False
            yield value


def request_key(request: dict) -> tuple[str, str, str]:
    method, absolute, body = (request.get(name) for name in ("method", "url", "body"))
    if not all(isinstance(value, str) for value in (method, absolute, body)):
        raise ValueError("Non-string request fields")
    parsed = urlsplit(absolute)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.fragment:
        raise ValueError("Expected absolute HTTP target without fragment")
    url = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
    request_text({"method": method, "url": url, "body": body})
    return method, url, body


def structural_group(key: tuple[str, str, str]) -> str:
    method, url, body = key
    parsed = urlsplit(url)
    path = re.sub(r"(?<=/)\d+(?=/|$)", "{number}", parsed.path)
    names = sorted({name for name, _ in parse_qsl(parsed.query, keep_blank_values=True)})
    # Conservative endpoint structure, not a validated independent generator lineage.
    return opaque_id([method, path, names, "empty" if not body else "body"])


def visible_log_forging(key: tuple[str, str, str]) -> bool:
    decoded = unquote(unquote(key[1]))
    return bool(re.search(r"[\r\n][^\r\n]*\S", decoded))


def prepare(source: Path, output: Path) -> dict:
    if sha256(source) != EXPECTED_SHA:
        raise ValueError("ATRDF3 input SHA256 changed")
    if output.exists() or output.with_suffix(".audit.json").exists():
        raise FileExistsError("Preserve existing probe; use a new output path")
    raw_counts, invalid_counts = Counter(), Counter()
    # Keep all tags, including excluded classes, to detect request-only conflicts.
    requests, signatures, multiplicities = {}, defaultdict(set), Counter()
    total = 0
    for record in stream_records(source):
        total += 1
        request = record["request"]
        source_label = request.get("Attack_Tag", "Benign")
        raw_counts[source_label] += 1
        try:
            key = request_key(request)
        except ValueError as exc:
            invalid_counts[str(exc)] += 1
            continue
        rid = opaque_id(key)
        signatures[rid].add(source_label)
        multiplicities[rid] += 1
        if source_label in MAPPING:
            requests.setdefault(rid, key)
    conflicts = {rid for rid, labels in signatures.items() if len(labels) != 1}
    available = defaultdict(list)
    hidden_unknown = 0
    for rid, key in requests.items():
        if rid in conflicts:
            continue
        source_label = next(iter(signatures[rid]))
        label = MAPPING[source_label]
        if label == "log_forging" and not visible_log_forging(key):
            hidden_unknown += 1
            continue
        available[label].append((rid, key))
    selected = []
    for label, items in sorted(available.items()):
        items.sort(key=lambda item: item[0])
        cap = CAPS[label]
        for rid, key in items if cap is None else items[:cap]:
            group = structural_group(key)
            selected.append({"request_id": rid, "method": key[0], "url": key[1], "body": key[2],
                             "label": label, "source_id": "atrdf3", "application_id": "atrdf_bookstore",
                             "probe_role": "withheld_attack" if label == "log_forging" else "known",
                             "split_component_id": group, "template_lineage_id": group})
    selected.sort(key=lambda row: row["request_id"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(canonical(row) + "\n")
    report = {
        "status": "retrospective_weak_source_label_probe_not_fresh_final",
        "source_path": str(source.resolve()), "source_sha256": EXPECTED_SHA,
        "output_path": str(output.resolve()), "output_sha256": sha256(output),
        "preparation_code_sha256": sha256(Path(__file__)),
        "raw_records": total, "raw_source_label_counts": dict(raw_counts),
        "invalid_input_records": dict(invalid_counts),
        "unique_visible_inputs": len(signatures), "excluded_conflicting_visible_inputs": len(conflicts),
        "unknown_excluded_without_visible_newline_evidence": hidden_unknown,
        "unique_eligible_support": {label: len(items) for label, items in available.items()},
        "selected_support": dict(Counter(row["label"] for row in selected)),
        "sample_caps_fixed_before_predictions": CAPS,
        "sampling": "Within each source-label stratum choose smallest canonical request SHA256; uniform deterministic hash subsample. This changes class proportions; no population-weighted claim.",
        "model_input_fields": ["method", "url", "body"],
        "label_mapping": MAPPING, "excluded_source_labels": sorted(set(raw_counts) - set(MAPPING)),
        "human_review_count": 0, "fresh_final": False, "previously_opened": True,
        "model_predictions_used": False,
        "structural_group_count_by_label": {
            label: len({row["split_component_id"] for row in selected if row["label"] == label})
            for label in sorted({row["label"] for row in selected})},
        "limitations": [
            "ATRDF3 was already inspected in historical experiments; this is a retrospective stress probe.",
            "Source labels and newline visibility are not independent human ground truth.",
            "Original RCE is excluded; it does not imply OS Command Injection.",
            "Normal/SQLi/XSS subset does not test all five trained classes; rare XSS and one Log Forging family limit inference.",
            "Heuristic endpoint groups are not certified collection/generator independence.",
            "Unknown-vs-known scores may measure source/endpoint differences; show known-attack-only control.",
            "Headers and responses are ignored, including source attacks visible only there.",
        ],
    }
    output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=ROOT / "derived/exploratory/atrdf_probe.jsonl")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
