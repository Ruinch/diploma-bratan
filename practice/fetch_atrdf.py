"""Download and verify the exact ATRDF archive used by the transfer test.

Install py7zr==1.1.3 in the experiment environment before running this file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import py7zr

from freeze_modsec_wp import ROOT, sha256


PROTOCOL = ROOT / "atrdf_transfer_protocol.json"
ARCHIVE = ROOT / "derived" / "atrdf_dataset_3_train.7z"
JSON_FILE = ROOT / "derived" / "dataset_3_train.json"


def git_blob_sha(path: Path) -> str:
    digest = hashlib.sha1()
    digest.update(b"blob " + str(path.stat().st_size).encode() + bytes([0]))
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    ARCHIVE.parent.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix(".part")
        with urlopen(protocol["download_url"], timeout=120) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        if sha256(temporary) != protocol["archive_sha256"]:
            raise ValueError("Downloaded ATRDF archive hash mismatch")
        temporary.replace(ARCHIVE)
    if sha256(ARCHIVE) != protocol["archive_sha256"]:
        raise ValueError("ATRDF archive hash mismatch")
    if git_blob_sha(ARCHIVE) != protocol["source_git_blob_sha"]:
        raise ValueError("ATRDF archive differs from the pinned GitHub blob")
    if not JSON_FILE.exists():
        with py7zr.SevenZipFile(ARCHIVE, mode="r") as archive:
            archive.extractall(path=ARCHIVE.parent)
    if sha256(JSON_FILE) != protocol["extracted_json_sha256"]:
        raise ValueError("Extracted ATRDF JSON hash mismatch")
    print(f"Verified ATRDF archive and JSON: {JSON_FILE}")


if __name__ == "__main__":
    main()
