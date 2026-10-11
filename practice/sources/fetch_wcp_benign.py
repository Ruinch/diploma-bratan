"""Download a pinned selection of genuine browsing captures, without replaying them.

The source ZIP is 1.2 GB. HTTP byte ranges retrieve its directory and chosen
members only. ZIP CRC, member SHA256, and archive version/ETag are recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "practice/derived/new_sources/wcp_benign"
URL = "https://downloads.openappsec.io/waf-comparison-project/legitimate.zip"
VERSION = "tGpuOS7cmUgoyfNC87zvekuaNdOxL5YV"
ETAG = '"7f7b53e6e8d780e4d390c8070bffce88-71"'
SIZE = 1_203_983_791


def byte_range(start: int, end: int) -> bytes:
    request = urllib.request.Request(URL, headers={
        "Range": f"bytes={start}-{end}", "If-Match": ETAG,
        "User-Agent": "Thesis-dataset-audit/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 206:
            raise ValueError("Source must honor HTTP byte ranges")
        if response.headers.get("ETag") != ETAG or response.headers.get("x-amz-version-id") != VERSION:
            raise ValueError("Source archive version changed")
        expected = f"bytes {start}-{end}/{SIZE}"
        if response.headers.get("Content-Range") != expected:
            raise ValueError("Unexpected source range or archive size")
        data = response.read()
    if len(data) != end - start + 1:
        raise ValueError("Truncated source range")
    return data


class RangeReader(io.RawIOBase):
    def __init__(self) -> None:
        self.position = 0
        self.cached_start = max(0, SIZE - 2 * 1024 * 1024)
        self.cache = byte_range(self.cached_start, SIZE - 1)

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset if whence == io.SEEK_SET else self.position + offset if whence == io.SEEK_CUR else SIZE + offset
        return self.position

    def tell(self) -> int:
        return self.position

    def read(self, size: int = -1) -> bytes:
        size = min(SIZE - self.position, SIZE if size < 0 else size)
        if size <= 0:
            return b""
        start, end = self.position, self.position + size
        if start >= self.cached_start and end <= self.cached_start + len(self.cache):
            result = self.cache[start - self.cached_start:end - self.cached_start]
        else:
            result = byte_range(start, end - 1)
        self.position = end
        return result


def fetch_member(info: zipfile.ZipInfo, expected: dict[str, object] | None = None) -> dict[str, object]:
    target = DEST / "captures" / info.filename
    if not target.resolve().is_relative_to((DEST / "captures").resolve()):
        raise ValueError("Archive member escapes capture directory")
    if expected and target.exists():
        if target.stat().st_size != expected["bytes"] or hashlib.sha256(target.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError("Existing capture does not match pinned SHA256")
        return expected
    header = byte_range(info.header_offset, info.header_offset + 29)
    signature, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", header)
    if signature != 0x04034B50 or flags & 1 or method != zipfile.ZIP_DEFLATED:
        raise ValueError("Unsupported archive member encoding")
    start = info.header_offset + 30 + name_len + extra_len
    compressed = byte_range(start, start + info.compress_size - 1)
    data = zlib.decompress(compressed, -zlib.MAX_WBITS)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError("ZIP member CRC/size mismatch")
    if expected and hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError("Downloaded capture does not match pinned SHA256")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"archive_member": info.filename, "compressed_bytes": info.compress_size,
            "bytes": info.file_size, "zip_crc32": f"{info.CRC:08x}",
            "sha256": hashlib.sha256(data).hexdigest(),
            "local_path": str(target.relative_to(ROOT)).replace("\\", "/")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--members", nargs="+", default=[])
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "practice/sources/wcp_benign_manifest.json"
    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    pinned = {r["archive_member"]: r for r in existing_manifest.get("selection", [])}
    members = args.members or ([] if args.inventory else list(pinned))
    with zipfile.ZipFile(RangeReader()) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
        inventory = [{"member": i.filename, "bytes": i.file_size, "compressed_bytes": i.compress_size} for i in infos]
        (DEST / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
        if args.inventory or not members:
            print(json.dumps({"archive_members": len(inventory), "directory_saved_to": str(DEST / "inventory.json"), "first_members": inventory[:5]}, indent=2))
        if members:
            chosen = [archive.getinfo(name) for name in members]
            records = [fetch_member(i, pinned.get(i.filename)) for i in chosen]
            manifest = {"source_url": URL, "source_version_id": VERSION, "source_etag": ETAG,
                        "archive_bytes": SIZE, "selection": records,
                        "selection_policy": "Explicit website captures selected before modeling; no model outputs consulted",
                        "labels": "Source assumes all legitimate browsing captures normal; independent review still required"}
            if args.members:
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"verified_capture_members": len(records), "uncompressed_bytes": sum(r["bytes"] for r in records)}, indent=2))


if __name__ == "__main__":
    main()
