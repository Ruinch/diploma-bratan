"""Download the pinned, licensed ModSec-WP workbook without changing its bytes."""

from __future__ import annotations

import json
from urllib.request import urlopen

from freeze_modsec_wp import FILES, PROTOCOL, sha256

URL = "https://zenodo.org/records/21872151/files/combined_final_dataset_augmented.xlsx?download=1"


def main() -> None:
    expected = json.loads(PROTOCOL.read_text(encoding="utf-8"))["sha256"]["source"]
    path = FILES["source"]
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        with urlopen(URL, timeout=120) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        if sha256(temporary) != expected:
            raise ValueError("Downloaded ModSec-WP workbook has an unexpected hash")
        temporary.replace(path)
    if sha256(path) != expected:
        raise ValueError("Existing ModSec-WP workbook differs from the frozen source")
    print(f"Verified ModSec-WP v2 workbook: {path}")


if __name__ == "__main__":
    main()
