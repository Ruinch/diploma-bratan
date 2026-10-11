"""Merge frozen blind queues into a deduplicated first human review round."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from server import load_queue


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Choose a new round directory; review queues are immutable")
    merged = {}
    provenance = {}
    sources = []
    for path in args.queue:
        rows = load_queue(path)
        sources.append({"path": str(path), "sha256": digest(path), "rows": len(rows)})
        for row in rows:
            visible = [row["method"], row["url"], row["body"]]
            canonical = json.dumps(visible, ensure_ascii=False, separators=(",", ":"))
            request_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            merged[request_id] = {"request_id": request_id, "method": row["method"], "url": row["url"], "body": row["body"]}
            provenance.setdefault(request_id, []).append({"queue": str(path), "source_request_id": row["request_id"]})
    args.output_dir.mkdir(parents=True)
    # Ordering is stable, label blind and independent of model confidence.
    queue = args.output_dir / "requests_blind.jsonl"
    queue.write_text("".join(json.dumps(merged[rid], ensure_ascii=False) + "\n" for rid in sorted(merged)), encoding="utf-8")
    private = args.output_dir / "curator_mapping_private.jsonl"
    private.write_text("".join(json.dumps({"request_id": rid, "aliases": provenance[rid]}, ensure_ascii=False) + "\n" for rid in sorted(merged)), encoding="utf-8")
    manifest = {"status": "awaiting_first_human_review", "reviewer_a": "available_user_not_yet_reviewed",
                "reviewer_b": "not_available", "completed_human_reviews": 0,
                "unit": "unique exact method, URL, body; no source/oracle/model labels in queue",
                "unique_requests": len(merged), "input_queue_rows": sum(item["rows"] for item in sources),
                "duplicate_visible_inputs_removed": sum(item["rows"] for item in sources) - len(merged),
                "queue_sha256": digest(queue), "sources_private": sources,
                "independence": "First round is one person's audit. Two independent human rounds are not completed.",
                "scope": "Starting audit only; never extends its labels to unreviewed records or assigns a final-test role.",
                "training_readiness": False}
    (args.output_dir / "manifest_private.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("status", "unique_requests", "duplicate_visible_inputs_removed", "queue_sha256", "training_readiness")}))


if __name__ == "__main__":
    main()
