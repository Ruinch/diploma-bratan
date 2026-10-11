"""Fetch a pinned public ZIP as inert bytes; never extract, execute or replay it."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

RECORD_ID = 17178461
API = f"https://zenodo.org/api/records/{RECORD_ID}"
EXPECTED_NAME = "owasp.zip"
EXPECTED_SIZE = 29_524_147
EXPECTED_MD5 = "95b7a8237abc163d8ca31e49f7318efd"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "derived/new_sources/production2025"


def read_url(url: str, limit: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "DiplomaDataAudit/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Response exceeds documented byte bound")
    return data


def file_hashes(path: Path) -> dict:
    hashes = {name: hashlib.new(name) for name in ("sha256", "md5")}
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            for value in hashes.values():
                value.update(block)
    return {"size": size, **{name: value.hexdigest() for name, value in hashes.items()}}


def fetch(out: Path) -> dict:
    metadata_raw = read_url(API, 2 * 1024 * 1024)
    metadata = json.loads(metadata_raw)
    if metadata.get("id") != RECORD_ID:
        raise ValueError("Metadata record ID changed")
    files = [item for item in metadata.get("files", []) if item.get("key") == EXPECTED_NAME]
    if len(files) != 1:
        raise ValueError("Pinned ZIP is missing or ambiguous")
    item = files[0]
    if item.get("size") != EXPECTED_SIZE or item.get("checksum") != "md5:" + EXPECTED_MD5:
        raise ValueError("Official size/checksum differs from pinned source")
    url = item["links"]["self"]
    if not url.startswith(f"https://zenodo.org/api/records/{RECORD_ID}/files/"):
        raise ValueError("Unexpected download origin or record")
    out.mkdir(parents=True, exist_ok=True)
    archive = out / EXPECTED_NAME
    if not archive.exists():
        temporary = out / (EXPECTED_NAME + ".part")
        if temporary.exists():
            raise FileExistsError("Interrupted .part exists; inspect it before retrying")
        request = urllib.request.Request(url, headers={"User-Agent": "DiplomaDataAudit/1.0"})
        size = 0
        try:
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("xb") as handle:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > EXPECTED_SIZE:
                        raise ValueError("Download exceeds pinned size")
                    handle.write(block)
            actual = file_hashes(temporary)
            if actual["size"] != EXPECTED_SIZE or actual["md5"] != EXPECTED_MD5:
                raise ValueError("Downloaded file fails pinned size/MD5")
            os.replace(temporary, archive)
        except BaseException:
            if temporary.exists():
                temporary.unlink()
            raise
    actual = file_hashes(archive)
    if actual["size"] != EXPECTED_SIZE or actual["md5"] != EXPECTED_MD5:
        raise ValueError("Existing archive fails pinned size/MD5")
    (out / "zenodo_metadata.json").write_bytes(metadata_raw)
    evidence = {
        "schema_version": 1, "record_id": RECORD_ID,
        "title": metadata["metadata"]["title"], "doi": metadata["metadata"]["doi"],
        "metadata_url": API, "download_url": url,
        "paper_url": "https://www.mdpi.com/2306-5729/10/11/186",
        "license": metadata["metadata"].get("license"),
        "publication_date": metadata["metadata"].get("publication_date"),
        "archive": {"filename": EXPECTED_NAME, **actual, "official_checksum": item["checksum"]},
        "metadata_sha256": hashlib.sha256(metadata_raw).hexdigest(),
        "acquisition_policy": "Inert bytes only; no extraction, execution, HTTP replay, training or predictions.",
        "raw_redistribution": "Not published by this project; raw remains local for privacy audit.",
    }
    (out / "acquisition.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    evidence = fetch(args.out)
    print(json.dumps({"record_id": RECORD_ID, "archive": evidence["archive"],
                      "license": evidence["license"], "status": "download_verified_no_execution"}))


if __name__ == "__main__":
    main()
