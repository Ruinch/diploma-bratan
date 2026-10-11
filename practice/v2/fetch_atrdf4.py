"""Fetch a pinned new staging source; no model or experiment code is imported."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import py7zr

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "derived" / "v2"


def digest(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def verify(path: Path, size: int, expected: str) -> None:
    if path.stat().st_size != size or digest(path) != expected:
        raise ValueError(f"Pinned source verification failed: {path}")


def main() -> None:
    source = json.loads((ROOT / "source_manifest.json").read_text(encoding="utf-8"))
    DATA.mkdir(parents=True, exist_ok=True)
    archive_path = DATA / source["archive_file"]
    if not archive_path.exists():
        temporary = archive_path.with_suffix(".part")
        with urlopen(source["download_url"], timeout=120) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        verify(temporary, source["archive_bytes"], source["archive_sha256"])
        temporary.replace(archive_path)
    verify(archive_path, source["archive_bytes"], source["archive_sha256"])
    blob = hashlib.sha1(b"blob " + str(archive_path.stat().st_size).encode() + b"\0")
    with archive_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            blob.update(chunk)
    if blob.hexdigest() != source["archive_git_blob_sha1"]:
        raise ValueError("Archive differs from the pinned Git blob")
    extracted = DATA / source["extracted_file"]
    if not extracted.exists():
        with py7zr.SevenZipFile(archive_path) as archive:
            if archive.getnames() != [source["extracted_file"]]:
                raise ValueError("Unexpected archive members; refusing extraction")
            archive.extractall(path=DATA)
    verify(extracted, source["extracted_bytes"], source["extracted_sha256"])
    print(f"Verified new staging source: {extracted}")


if __name__ == "__main__":
    main()
