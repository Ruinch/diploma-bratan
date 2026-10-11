"""Build request-level ModSec-WP data and a coarse family holdout split."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "modsec_wp_v2.xlsx"
OUTPUT = ROOT / "derived"
EXPECTED_MD5 = "6d02547829e0b460ef6473d5603a84db"


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_id(line: str, body: str | None) -> str:
    return hashlib.sha256(json.dumps([line, body], ensure_ascii=False).encode()).hexdigest()


def family_id(signature: tuple) -> str:
    return hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()


def template_signature(method: str, url: str, body: str | None) -> tuple:
    """A coarse diagnostic family, not a claim of semantic equivalence."""
    parsed = urlsplit(url)
    query_names = tuple(sorted(name for name, _ in parse_qsl(parsed.query, keep_blank_values=True)))
    if not body:
        body_type = "empty"
    elif "<methodCall>" in body:
        match = re.search(r"<methodName>(.*?)</methodName>", body, re.S)
        body_type = "xmlrpc:" + (match.group(1) if match else "unknown")
    elif "Content-Disposition: form-data" in body:
        names = sorted(set(re.findall(r'name="([^"]+)"', body)))
        body_type = "multipart:" + ",".join(names)
    elif "=" in body:
        names = sorted(name for name, _ in parse_qsl(body, keep_blank_values=True))
        body_type = "form:" + ",".join(names)
    else:
        body_type = "other"
    return method, parsed.path, query_names, body_type


def main() -> None:
    actual_md5 = file_md5(SOURCE)
    if actual_md5 != EXPECTED_MD5:
        raise ValueError(f"Unexpected source hash: {actual_md5}")

    sheet = load_workbook(SOURCE, read_only=True, data_only=True).active
    rows = sheet.values
    columns = {name: index for index, name in enumerate(next(rows))}
    transactions: dict[str, dict] = {}

    for number, row in enumerate(rows, start=2):
        transaction_id = row[columns["transaction_id"]]
        if not transaction_id:
            raise ValueError(f"Missing transaction_id at row {number}")
        key = (row[columns["request_line"]], row[columns["request_body"]])
        tx = transactions.setdefault(transaction_id, {
            "key": key,
            "method": row[columns["request_line_method"]],
            "url": row[columns["request_line_url"]],
            "labels": set(),
            "row_count": 0,
            "first_row": number,
        })
        if tx["key"] != key:
            raise ValueError(f"Transaction {transaction_id} has multiple request keys")
        if (tx["method"], tx["url"]) != (row[columns["request_line_method"]], row[columns["request_line_url"]]):
            raise ValueError(f"Transaction {transaction_id} has inconsistent request fields")
        tx["labels"].add(row[columns["label"]])
        tx["row_count"] += 1

    requests = defaultdict(list)
    for transaction_id, tx in transactions.items():
        requests[tx["key"]].append((transaction_id, tx))

    clean = []
    decisions = Counter()
    excluded = []
    for (line, body), items in requests.items():
        labels = set().union(*(tx["labels"] for _, tx in items))
        if len(labels) == 1:
            label = next(iter(labels))
            decision = "single_label"
        elif (
            len(items) == 1
            and labels == {"normal", "rce"}
            and line == "POST /?bug_library_popup_content=true HTTP/1.1"
            and body is not None
            and "<?php" in body.lower()
            and re.search(r'filename="[^"]+\.php"', body, re.I)
        ):
            label = "rce"
            decision = "php_upload_reviewed"
        else:
            excluded.append({
                "request_id": request_id(line, body),
                "first_source_row": min(tx["first_row"] for _, tx in items),
                "labels": sorted(labels),
                "transactions": len(items),
            })
            continue

        first = items[0][1]
        clean.append({
            "request_id": request_id(line, body),
            "method": first["method"],
            "url": first["url"],
            "body": body or "",
            "label": label,
        })
        decisions[decision] += 1

    if decisions["php_upload_reviewed"] != 20 or len(excluded) != 5 or len(clean) != 18469:
        raise ValueError(f"Unexpected review outcome: {dict(decisions)}, excluded={len(excluded)}, clean={len(clean)}")

    # The model sees method, URL, and body. Check that distinct source keys do
    # not collapse to conflicting or repeated feature records after export.
    feature_keys = [(item["method"], item["url"], item["body"]) for item in clean]
    if len(feature_keys) != len(set(feature_keys)):
        raise ValueError("Duplicate model-visible request features remain")

    family_labels = defaultdict(Counter)
    item_families = {}
    for item in clean:
        signature = template_signature(item["method"], item["url"], item["body"])
        family_labels[signature][item["label"]] += 1
        item_families[item["request_id"]] = signature
    class_counts = Counter(item["label"] for item in clean)
    dominant_family = {}
    for label, total in sorted(class_counts.items()):
        signature, count = max(
            ((signature, counts[label]) for signature, counts in family_labels.items()),
            key=lambda pair: pair[1],
        )
        dominant_family[label] = {
            "count": count,
            "class_share": round(count / total, 6),
            "method": signature[0],
            "path": signature[1],
            "query_parameter_names": list(signature[2]),
            "body_structure": signature[3],
        }

    # Retain the largest family of each attack class for training. Hold out
    # whole remaining families as a deliberately different-family test.
    attack_classes = sorted(set(class_counts) - {"normal"})
    train_anchor = {
        max(family_labels, key=lambda signature: (family_labels[signature][label], family_id(signature)))
        for label in attack_classes
    }
    test_families = {
        signature for signature, counts in family_labels.items()
        if any(counts[label] for label in attack_classes) and signature not in train_anchor
    }
    if any(any(family_labels[signature][label] for label in attack_classes) for signature in train_anchor & test_families):
        raise ValueError("A train anchor was assigned to the test set")
    normal_test = sum(family_labels[signature]["normal"] for signature in test_families)
    normal_target = round(class_counts["normal"] * 0.1)
    normal_only = sorted(
        (signature for signature, counts in family_labels.items() if set(counts) == {"normal"}),
        key=lambda signature: (family_labels[signature]["normal"], family_id(signature)),
    )
    for signature in normal_only:
        if normal_test >= normal_target:
            break
        test_families.add(signature)
        normal_test += family_labels[signature]["normal"]

    split_counts = {"train": Counter(), "test": Counter()}
    split_family_ids = {"train": set(), "test": set()}
    for item in clean:
        signature = item_families[item["request_id"]]
        split = "test" if signature in test_families else "train"
        split_counts[split][item["label"]] += 1
        split_family_ids[split].add(family_id(signature))
    if any(split_counts[split][label] == 0 for split in split_counts for label in class_counts):
        raise ValueError(f"A class is absent from a split: {split_counts}")
    if split_family_ids["train"] & split_family_ids["test"]:
        raise ValueError("Template family overlap between train and test")

    OUTPUT.mkdir(exist_ok=True)
    ordered = sorted(clean, key=lambda value: value["request_id"])
    with (OUTPUT / "modsec_wp_clean.jsonl").open("w", encoding="utf-8") as handle:
        for item in ordered:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (OUTPUT / "modsec_wp_family_holdout.jsonl").open("w", encoding="utf-8") as handle:
        for item in ordered:
            signature = item_families[item["request_id"]]
            handle.write(json.dumps({
                "request_id": item["request_id"],
                "family_id": family_id(signature),
                "split": "test" if signature in test_families else "train",
            }) + "\n")
    with (OUTPUT / "modsec_wp_train.jsonl").open("w", encoding="utf-8") as train_file, \
         (OUTPUT / "modsec_wp_final_test_inputs.jsonl").open("w", encoding="utf-8") as test_inputs, \
         (OUTPUT / "modsec_wp_final_test_labels.jsonl").open("w", encoding="utf-8") as test_labels:
        for item in ordered:
            signature = item_families[item["request_id"]]
            if signature in test_families:
                test_inputs.write(json.dumps({key: item[key] for key in ("request_id", "method", "url", "body")}, ensure_ascii=False) + "\n")
                test_labels.write(json.dumps({key: item[key] for key in ("request_id", "label")}, ensure_ascii=False) + "\n")
            else:
                train_file.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {
        "source_md5": actual_md5,
        "source_rows": sum(tx["row_count"] for tx in transactions.values()),
        "transactions": len(transactions),
        "unique_request_keys": len(requests),
        "clean_requests": len(clean),
        "class_counts": dict(sorted(class_counts.items())),
        "decisions": dict(decisions),
        "excluded_conflicts": sorted(excluded, key=lambda item: item["first_source_row"]),
        "coarse_template_families": len(family_labels),
        "dominant_family_by_class": dominant_family,
        "split_strategy": "Train on each attack class's largest coarse family; hold out all other attack families and enough normal-only families to reach approximately 10% normal test support.",
        "split_counts": {name: dict(sorted(counts.items())) for name, counts in split_counts.items()},
        "train_families": len(family_labels) - len(test_families),
        "test_families": len(test_families),
        "split_limit": "Challenge-style family holdout, not a representative random test. No family-disjoint validation: brute force has only two coarse families.",
        "model_fields": ["method", "url", "body"],
    }
    (OUTPUT / "modsec_wp_preparation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
