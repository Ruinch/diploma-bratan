"""Loopback-only blind annotation UI. It never executes or forwards requests."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
FIELDS = {"request_id", "method", "url", "body"}
ID = re.compile(r"^[a-f0-9]{64}$")


def load_queue(path: Path) -> list[dict]:
    rows, ids = [], set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if set(row) != FIELDS or any(not isinstance(value, str) for value in row.values()):
                raise ValueError("Blind queue requires exactly string request_id, method, url, body")
            if not ID.fullmatch(row["request_id"]) or row["request_id"] in ids:
                raise ValueError("Invalid or duplicate request_id")
            ids.add(row["request_id"])
            rows.append(row)
    if not rows:
        raise ValueError("Empty review queue")
    return rows


class ReviewStore:
    def __init__(self, queue: Path, output: Path, reviewer: str,
                 context: Path | None = None, route: str = "unregistered_review"):
        if not reviewer.strip():
            raise ValueError("A reviewer identity is required")
        if queue.resolve() == output.resolve():
            raise ValueError("Queue and annotations must be different files")
        self.rows = load_queue(queue)
        self.ids = {row["request_id"] for row in self.rows}
        if route not in {"unregistered_review", "single_author_exploratory"}:
            raise ValueError("The review UI cannot attest independent primary review")
        self.route = route
        self.contexts = {}
        self.context_sha256 = None
        if context is not None:
            raw_context = context.read_bytes()
            self.context_sha256 = hashlib.sha256(raw_context).hexdigest()
            for line in raw_context.decode("utf-8").splitlines():
                item = json.loads(line)
                if (not isinstance(item, dict)
                        or set(item) != {"request_id", "context_status", "application_context"}
                        or any(not isinstance(value, str) for value in item.values())
                        or item["request_id"] in self.contexts
                        or item["context_status"] not in {"documented", "unavailable"}
                        or ((item["context_status"] == "unavailable") != (item["application_context"] == ""))):
                    raise ValueError("Invalid reviewer-visible neutral context")
                self.contexts[item["request_id"]] = item
            if set(self.contexts) != self.ids:
                raise ValueError("Neutral context must cover exactly this queue")
        self.queue_sha256 = hashlib.sha256(queue.read_bytes()).hexdigest()
        self.reviewer, self.output = reviewer.strip(), output
        self.config = json.loads((HERE / "review_config.json").read_text(encoding="utf-8"))
        self.current = {}
        self.lock = threading.Lock()
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = output.with_suffix(output.suffix + ".meta.json")
        expected = {"queue_sha256": self.queue_sha256, "reviewer_id": self.reviewer,
                    "config_version": self.config["version"]}
        if metadata.exists():
            if json.loads(metadata.read_text(encoding="utf-8")) != expected:
                raise ValueError("Queue or reviewer changed since this journal was started")
        elif output.exists() and output.stat().st_size:
            raise ValueError("Existing journal has no queue-binding metadata")
        else:
            metadata.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            for line in output.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("reviewer_id") != self.reviewer or row.get("request_id") not in self.ids:
                    raise ValueError("Annotation file belongs to a different reviewer or queue")
                self.current[row["request_id"]] = row

    def save(self, value: dict) -> dict:
        if not isinstance(value, dict) or set(value) != {"request_id", "label", "evidence", "independent"}:
            raise ValueError("Unexpected annotation fields")
        if value["request_id"] not in self.ids or value["label"] not in self.config["labels"]:
            raise ValueError("Unknown request or label")
        if value["independent"] is not True:
            raise ValueError("Independent review must be confirmed")
        evidence = value["evidence"]
        if not isinstance(evidence, str) or not 10 <= len(evidence.strip()) <= 8000:
            raise ValueError("Evidence must contain 10..8000 characters")
        row = {**value, "evidence": evidence.strip(), "reviewer_id": self.reviewer,
               "reviewed_at": datetime.now(timezone.utc).isoformat()}
        with self.lock, self.output.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            self.current[row["request_id"]] = row
        return row

    def export(self) -> bytes:
        with self.lock:
            return "".join(json.dumps(self.current[row["request_id"]], ensure_ascii=False) + "\n"
                           for row in self.rows if row["request_id"] in self.current).encode("utf-8")


def make_server(store: ReviewStore, port: int, token: str | None = None):
    token = token or secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send(self, status, payload, content_type="application/json; charset=utf-8", filename=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(payload)

        def json(self, status, value):
            self.send(status, json.dumps(value, ensure_ascii=False).encode())

        def authorized(self, write=False):
            host = f"127.0.0.1:{self.server.server_port}"
            origin = self.headers.get("Origin")
            if self.headers.get("Host") != host or (origin and origin != f"http://{host}") or (write and origin != f"http://{host}"):
                self.json(403, {"error": "Only the local review origin is allowed"})
                return False
            if not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token):
                self.json(403, {"error": "Review session token required"})
                return False
            return True

        def do_GET(self):
            path = urlsplit(self.path)
            static = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
                      "/ui.css": ("ui.css", "text/css; charset=utf-8")}
            if path.path in static:
                name, mime = static[path.path]
                self.send(200, (HERE / name).read_bytes(), mime)
                return
            if not self.authorized():
                return
            if path.path == "/api/state":
                self.json(200, {"reviewer": store.reviewer, "total": len(store.rows), "completed": len(store.current),
                                "labels": store.config["labels"], "queue_sha256": store.queue_sha256,
                                "review_route": store.route, "context_sha256": store.context_sha256})
            elif path.path == "/api/request":
                try:
                    index = int(parse_qs(path.query)["index"][0])
                    if not 0 <= index < len(store.rows):
                        raise ValueError()
                    row = store.rows[index]
                    self.json(200, {"index": index, "request": row,
                                    "application_context": store.contexts.get(row["request_id"],
                                        {"request_id": row["request_id"], "context_status": "unavailable", "application_context": ""}),
                                    "own_review": store.current.get(row["request_id"])})
                except (KeyError, ValueError):
                    self.json(400, {"error": "Invalid request index"})
            elif path.path == "/api/export":
                self.send(200, store.export(), "application/x-ndjson; charset=utf-8", "independent_annotations.jsonl")
            else:
                self.json(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/api/review":
                self.json(404, {"error": "Unknown route"})
                return
            if not self.authorized(write=True):
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 40000 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Invalid JSON size")
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("JSON required")
                raw = self.rfile.read(length)
                self.json(200, {"saved": store.save(json.loads(raw)), "completed": len(store.current)})
            except (ValueError, UnicodeError, TypeError) as exc:
                self.json(400, {"error": str(exc)})
            except OSError:
                self.json(503, {"error": "Could not save annotation; retry after checking disk"})
    service = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    service.daemon_threads = True
    return service, token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--output", required=True, type=Path, help="Append-only journal for this one reviewer")
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args()
    store = ReviewStore(args.queue, args.output, args.reviewer)
    service, token = make_server(store, args.port)
    print(f"Blind review: http://127.0.0.1:{service.server_port}/#{token}", flush=True)
    print("Give the other reviewer a separate queue copy/session and annotation file. No model predictions are loaded.", flush=True)
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.server_close()


if __name__ == "__main__":
    main()
