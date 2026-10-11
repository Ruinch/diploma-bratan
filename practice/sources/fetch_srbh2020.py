"""Fetch the authors' SR-BH 2020 v1.2 CSV, checking the Dataverse checksum."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "practice/derived/new_sources/srbh2020/data_capec_multilabel.csv"
URL = "https://dataverse.harvard.edu/api/access/datafile/6319496"
SIZE = 436_437_661
MD5 = "173ec515308bdce5aec19cfd5b792596"
SHA256 = "9c73c90ce6564ae48b14f7179cd864d037a6a130ef69c68c1626ec5d7ce4a910"


def verify(path: Path) -> dict[str, object]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            md5.update(chunk)
            sha.update(chunk)
    if path.stat().st_size != SIZE or md5.hexdigest() != MD5 or sha.hexdigest() != SHA256:
        raise ValueError("Downloaded file does not match Dataverse v1.2 size/MD5/pinned SHA256")
    return {"bytes": SIZE, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        partial = DEST.with_suffix(".csv.part")
        request = urllib.request.Request(URL, headers={"User-Agent": "Thesis-dataset-audit/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
        verify(partial)
        partial.replace(DEST)
    print(json.dumps({"path": str(DEST), **verify(DEST)}))


if __name__ == "__main__":
    main()
