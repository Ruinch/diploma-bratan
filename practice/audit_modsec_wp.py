"""Read-only audit of request-level labels in ModSec-WP v2."""

from __future__ import annotations

import json
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook


DATA = Path(__file__).parent / "data" / "modsec_wp_v2.xlsx"


def main() -> None:
    sheet = load_workbook(DATA, read_only=True, data_only=True).active
    rows = sheet.values
    columns = {name: index for index, name in enumerate(next(rows))}
    labels = Counter()
    exact_rows = Counter()
    requests = defaultdict(lambda: {"labels": Counter(), "rows": [], "transactions": set(), "useragents": set(), "first_row_by_label": {}, "last_row_by_label": {}})
    transactions = defaultdict(lambda: {"labels": Counter(), "keys": set(), "rows": []})
    missing = Counter()

    for row_number, row in enumerate(rows, start=2):
        label = row[columns["label"]]
        key = (row[columns["request_line"]], row[columns["request_body"]])
        transaction = row[columns["transaction_id"]]
        labels[label] += 1
        exact_rows[row] += 1
        record = requests[key]
        record["labels"][label] += 1
        record["rows"].append(row_number)
        record["first_row_by_label"].setdefault(label, row_number)
        record["last_row_by_label"][label] = row_number
        record["transactions"].add(transaction)
        record["useragents"].add(row[columns["request_useragent"]])
        tx = transactions[transaction]
        tx["labels"][label] += 1
        tx["keys"].add(key)
        tx["rows"].append(row_number)
        for column in ("request_line", "request_body", "request_useragent"):
            if row[columns[column]] in (None, ""):
                missing[column] += 1

    conflicts = []
    unique_unambiguous = Counter()
    unique_label_membership = Counter()
    first_row_label_counts = Counter()
    for (line, body), record in requests.items():
        unique_label_membership.update(record["labels"].keys())
        first_row_label_counts[next(iter(record["labels"]))] += 1
        if len(record["labels"]) > 1:
            filename = re.search(r'filename="([^"]+)"', body or "")
            conflicts.append({
                "request_line": line,
                "body_sha256": hashlib.sha256((body or "").encode()).hexdigest() if body is not None else None,
                "upload_filename": filename.group(1) if filename else None,
                "contains_php_open_tag": "<?php" in (body or "").lower(),
                "labels": dict(record["labels"]),
                "source_row_min": min(record["rows"]),
                "source_row_max": max(record["rows"]),
                "first_row_by_label": record["first_row_by_label"],
                "last_row_by_label": record["last_row_by_label"],
                "transaction_count": len(record["transactions"]),
                "useragent_count": len(record["useragents"]),
            })
        else:
            unique_unambiguous[next(iter(record["labels"]))] += 1

    output = {
        "raw_rows": sum(labels.values()),
        "raw_labels": dict(labels),
        "exact_duplicate_extra_rows": sum(count - 1 for count in exact_rows.values()),
        "unique_exact_rows": len(exact_rows),
        "unique_request_keys": len(requests),
        "unique_label_membership": dict(unique_label_membership),
        "first_row_dedup_labels": dict(first_row_label_counts),
        "request_key_duplicate_extra_rows": sum(len(record["rows"]) - 1 for record in requests.values()),
        "request_keys_with_multiple_rows": sum(len(record["rows"]) > 1 for record in requests.values()),
        "request_keys_across_multiple_transactions": sum(len(record["transactions"]) > 1 for record in requests.values()),
        "unique_unambiguous_labels": dict(unique_unambiguous),
        "conflicting_keys": len(conflicts),
        "conflicting_rows": sum(sum(item["labels"].values()) for item in conflicts),
        "conflicts": sorted(conflicts, key=lambda item: item["source_row_min"]),
        "unique_transaction_ids": len(transactions),
        "transactions_with_multiple_rows": sum(len(tx["rows"]) > 1 for tx in transactions.values()),
        "transactions_with_multiple_labels": sum(len(tx["labels"]) > 1 for tx in transactions.values()),
        "transactions_with_multiple_request_keys": sum(len(tx["keys"]) > 1 for tx in transactions.values()),
        "missing": dict(missing),
        "most_repeated_requests": [
            {"request_line": key[0], "body_sha256": hashlib.sha256((key[1] or "").encode()).hexdigest() if key[1] is not None else None, "labels": dict(record["labels"]), "rows": len(record["rows"]), "transactions": len(record["transactions"])}
            for key, record in sorted(requests.items(), key=lambda item: len(item[1]["rows"]), reverse=True)[:20]
        ],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
