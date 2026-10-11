"""Create a blank blind annotation form without overwriting manual work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fetch_atrdf4 import DATA


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    queue = DATA / ("review_queue_blind.jsonl" if args.full else "review_sample_blind.jsonl")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with queue.open(encoding="utf-8") as source, args.out.open("x", encoding="utf-8", newline="\n") as output:
        for line in source:
            request_id = json.loads(line)["request_id"]
            row = {"request_id": request_id, "reviewer_id": "", "independent": False,
                   "label": None, "evidence": "", "reviewed_at": ""}
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"Created blank form: {args.out}")


if __name__ == "__main__":
    main()
