"""Local replay and loopback HTTP entry points for the observation prototype."""
from __future__ import annotations

import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import platform
import sys

import numpy as np
from threadpoolctl import threadpool_info

from runtime import Detector, HERE, InputError, parse_json


def replay(detector: Detector, source: Path, output: Path, summary: Path,
           limit: int | None = None, project_input_fields: bool = False) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() in (output.resolve(), summary.resolve(), detector.audit_path.resolve()):
        raise ValueError("source and output paths must differ")
    if len({output.resolve(), summary.resolve(), detector.audit_path.resolve()}) != 3:
        raise ValueError("prediction, summary and audit paths must differ")
    if output.exists() or summary.exists():
        raise FileExistsError("replay outputs already exist; choose a new output directory")
    durations, failures = [], []
    counts = {"maxprob": 0, "mutual_information": 0}
    with source.open("rb") as handle, output.open("wb") as writer:
        for line_number, line in enumerate(handle, 1):
            if limit is not None and line_number > limit:
                break
            try:
                if project_input_fields:
                    # Explicit exporter for research JSONL; no other field reaches the detector.
                    value = parse_json(line, detector.config["limits"])
                    line = json.dumps({key: value[key] for key in ("method", "url", "body")},
                                      ensure_ascii=False, allow_nan=False).encode("utf-8")
                response, duration, result = detector.process(line)
                writer.write(response + b"\n")
                durations.append(duration)
                for name in counts:
                    counts[name] += result["review_by_score"][name]
            except (InputError, KeyError) as exc:
                failures.append({"line": line_number, "error": str(exc) if isinstance(exc, InputError) else "missing input field",
                                 "needs_review": True, "audit_id": getattr(exc, "audit_id", None)})
    stats = {
        "mode": "observe", "blocking_enabled": False,
        "model_sha256": detector.config["model_artifact_sha256"],
        "input_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "successful_requests": len(durations), "invalid_requests": len(failures), "errors": failures,
        "feature_projection_explicit": project_input_fields,
        "cold_start_included": False,
        "benchmark_environment": {"python": platform.python_version(), "platform": platform.platform(),
                                  "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                                  "threadpools": [{"internal_api": item["internal_api"], "num_threads": item["num_threads"],
                                                   "architecture": item.get("architecture")} for item in threadpool_info()]},
        "unsupported_input_policy": "not classified, explicitly needs review; excluded from accepted-input latency and review fractions",
        "latency_definition": "JSON decode+validation+normalization+TF-IDF+SVD+64 posterior draws+calibration+response encoding+audit append/flush; excludes process startup, input-file/output-file and network I/O",
        "latency_ms": {"p50": float(np.percentile(durations, 50)),
                       "p95": float(np.percentile(durations, 95)),
                       "p99": float(np.percentile(durations, 99)), "max": float(max(durations))} if durations else None,
        "review_fraction_by_frozen_score": {name: value / len(durations) for name, value in counts.items()} if durations else None,
    }
    summary.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def make_server(detector: Detector, port: int = 8765) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, _format, *args):
            pass  # request path/body never enters HTTP access logs

        def send_json(self, status: int, body: bytes, latency: float | None = None):
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if latency is not None:
                self.send_header("X-Detector-Full-Path-Ms", f"{latency:.3f}")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, json.dumps({"status": "runtime_ready", "quality_readiness": "not_ready", "mode": "observe", "blocking_enabled": False,
                                               "model_sha256": detector.config["model_artifact_sha256"]}).encode())
            else:
                self.send_json(404, b'{"error":"unknown endpoint"}')

        def do_POST(self):
            if self.path != "/predict":
                self.send_json(404, b'{"error":"unknown endpoint"}')
                return
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") or len(lengths) != 1:
                self.send_json(411, b'{"error":"one Content-Length required; chunked input unsupported"}')
                return
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                self.send_json(415, b'{"error":"application/json required"}')
                return
            try:
                size = int(lengths[0])
                if size < 1 or size > detector.config["limits"]["json_utf8_bytes"]:
                    self.send_json(413, b'{"error":"invalid or oversized JSON length"}')
                    return
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise InputError("incomplete JSON input")
                response, latency, _ = detector.process(raw)
                self.send_json(200, response, latency)
            except InputError as exc:
                self.send_json(400, json.dumps({"error": str(exc), "prediction_available": False,
                                               "needs_review": True, "blocking_enabled": False, "audit_id": exc.audit_id}).encode())
            except ValueError:
                self.send_json(400, b'{"error":"invalid request length or input","needs_review":true,"blocking_enabled":false}')
            except (OSError, TimeoutError):
                self.send_json(503, b'{"error":"request processing or audit unavailable"}')
    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Observation only; no traffic blocking")
    parser.add_argument("--audit", type=Path, default=HERE / "outputs/audit.jsonl")
    parser.add_argument("--review-score", choices=("maxprob", "mutual_information"), default="maxprob")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay")
    run.add_argument("input", type=Path)
    run.add_argument("--output", type=Path, default=HERE / "outputs/predictions.jsonl")
    run.add_argument("--summary", type=Path, default=HERE / "outputs/replay_summary.json")
    run.add_argument("--limit", type=int)
    run.add_argument("--project-input-fields", action="store_true")
    server = commands.add_parser("serve")
    server.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "replay" and args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    detector = Detector(args.audit, args.review_score)
    if args.command == "replay":
        stats = replay(detector, args.input, args.output, args.summary, args.limit, args.project_input_fields)
        print(json.dumps(stats, indent=2))
        sys.exit(1 if stats["invalid_requests"] else 0)
    service = make_server(detector, args.port)
    print(f"Observation API ready: http://127.0.0.1:{service.server_port}; blocking disabled", flush=True)
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.server_close()


if __name__ == "__main__":
    main()
