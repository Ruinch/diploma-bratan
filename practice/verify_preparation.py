"""Verify prospective preparation without fitting or loading scientific test labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "practice/research/preparation_status.json"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def check(references: dict[str, str]) -> int:
    for name, expected in references.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed preparation file: {name}")
    return len(references)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-local-data", action="store_true", help="Also hash ignored source files and blind queues on this machine")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (manifest["training_ready"] is not False
            or manifest["prospective_independently_reviewed_training_performed"] is not False):
        raise ValueError("This preparation snapshot cannot certify a trained release")
    count = check(manifest["tracked_file_sha256"])
    raw_count = check(manifest["private_local_file_sha256"]) if args.with_local_data else 0
    protocol = json.loads((ROOT / "practice/research/protocol.json").read_text(encoding="utf-8"))
    if protocol["status"] != "prospective_not_trained" or protocol["primary_classes"] != [
            "normal", "sqli", "xss", "command_injection", "path_traversal"]:
        raise ValueError("Prospective topic/status differs from this snapshot")
    print(json.dumps({"status": "preparation_integrity_verified", "tracked_files": count,
                      "private_local_files": raw_count,
                      "human_reviews_at_snapshot": manifest["annotation"]["completed_human_reviews"],
                      "training_ready": False,
                      "scope": "Hashes and preparation status only; no proof of annotation correctness or model quality."}, indent=2))


if __name__ == "__main__":
    main()
