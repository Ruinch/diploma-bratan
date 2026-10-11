"""Local, read-only model playground; never forwards requests to a website.

This is an observation demo of the saved source-labelled experiment, not a new
training run, independent annotation or blocking WAF. It reuses the published
Detector implementation and frozen calibration/referral thresholds unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import socket
import threading
from time import perf_counter_ns
import uuid

# Keep the interactive process from filling the computer with BLAS workers.
# These are process runtime settings, not fitted model/protocol changes.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from practice.exploratory.runtime import Detector, InputError, MAX_JSON_BYTES, load_model, parse_request
from practice.exploratory.verify_release import ROOT, HERE as RELEASE_DIR, read_json, verify

HERE = Path(__file__).resolve().parent
HEADS = ("strong", "deterministic", "bayesian")
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; font-src 'self'; object-src 'none'; base-uri 'none'; "
       "form-action 'none'; frame-ancestors 'none'")


def _probability_summary(metrics: dict) -> dict:
    return {key: metrics[key] for key in ("accuracy", "macro_f1", "ece_10", "reliability_bins")}


def _dataset_summary(models: dict, support: dict) -> dict:
    return {"n": sum(support.values()), "support": support,
            "models": {head: {kind: _probability_summary(models[head][kind])
                              for kind in ("raw", "calibrated")} for head in HEADS}}


def _uncertainty_summary(models: dict) -> dict:
    return {score: {key: models["bayesian"]["referral"][score][key] for key in
                    ("risk_coverage", "error_detection_auroc", "aurc", "coverage", "accepted_error_rate")}
            for score in ("mutual_information", "max_probability_raw", "max_probability_calibrated")}


def published_status(manifest: dict, results: dict, benchmark: dict) -> dict:
    """Expose only aggregate saved evidence, never review/source request rows."""
    primary = results["seed_results"]["17"]
    source_models = primary["models"]
    lab_models = primary["four_app_probe"]["models"]
    lab_support = {label: values["support"] for label, values in
                   lab_models["bayesian"]["raw"]["per_class"].items()}
    return {"model_sha256": manifest["primary_model"]["sha256"], "primary_seed": 17,
            "classes": manifest["classes"],
            "scope": {"label_status": "source_label_exploratory", "independent_human_review_count": 0,
                      "fresh_final": False, "blocking_enabled": False,
                      "local_only": True, "requests_forwarded": False},
            "metrics": {"source_holdout": _dataset_summary(source_models, results["source_support"]),
                        "four_app_lab": _dataset_summary(lab_models, lab_support),
                        "uncertainty": {"source_holdout": _uncertainty_summary(source_models),
                                        "four_app_lab": _uncertainty_summary(lab_models)},
                        "latency": {head: {key: benchmark["latency"][head][key] for key in
                                           ("p50_ms", "p95_ms", "p99_ms")}
                                    for head in ("deterministic", "bayesian")},
                        "seed_macro_f1": {head: {"min": min(seed["models"][head]["raw"]["macro_f1"]
                                                                 for seed in results["seed_results"].values()),
                                                 "max": max(seed["models"][head]["raw"]["macro_f1"]
                                                                 for seed in results["seed_results"].values())}
                                          for head in HEADS},
                        "latency_scope": benchmark["execution_context"]}}


class Demo:
    def __init__(self, detectors: dict, status: dict):
        if set(detectors) != set(HEADS):
            raise ValueError("the demo must include the three published model heads")
        self.detectors, self.status = detectors, status
        self._prediction_lock = threading.Lock()

    def compare(self, raw: bytes) -> dict:
        # Reject bad shape/Unicode/duplicates before any model is invoked.
        parse_request(raw)
        start = perf_counter_ns()
        output = {}
        # Shared readonly features/model banks; serialize requests so demo
        # timings are not confused with overlapping interactive inference.
        with self._prediction_lock:
            for head in HEADS:
                head_start = perf_counter_ns()
                output[head] = json.loads(self.detectors[head].process(raw))
                output[head]["inference_ms"] = (perf_counter_ns() - head_start) / 1e6
        return {"models": output, "model_sha256": self.status["model_sha256"],
                "total_ms": (perf_counter_ns() - start) / 1e6}


def load_demo(audit_dir: Path | None = None) -> Demo:
    # Check the published code, model bytes and recorded result links before
    # unpickling the trusted primary artifact. No raw dataset is needed here.
    verify()
    manifest = read_json(RELEASE_DIR / "release_evidence.json")
    model_path = ROOT / manifest["primary_model"]["path"]
    model_sha256 = manifest["primary_model"]["sha256"]
    model = load_model(model_path, model_sha256)
    if audit_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        audit_dir = ROOT / "practice" / "derived" / "demo" / (stamp + "_" + uuid.uuid4().hex[:8])
    audit_dir = audit_dir.resolve()
    # Explicit directories must also be new; existing journals are never
    # resumed implicitly or overwritten by a demonstration.
    audit_dir.mkdir(parents=True, exist_ok=False)
    detectors = {head: Detector(model, model_sha256, head, audit_dir / (head + ".jsonl"))
                 for head in HEADS}
    results = read_json(ROOT / manifest["provenance"]["results_path"])
    benchmark = read_json(ROOT / manifest["provenance"]["http_benchmark_path"])
    return Demo(detectors, published_status(manifest, results, benchmark))


def make_server(demo: Demo, port: int = 0, *, token: str | None = None,
                static_dir: Path = HERE) -> ThreadingHTTPServer:
    token = token or secrets.token_urlsafe(32)
    allowlist = {"/": (static_dir / "index.html", "text/html; charset=utf-8"),
                 "/index.html": (static_dir / "index.html", "text/html; charset=utf-8"),
                 "/ui.css": (static_dir / "ui.css", "text/css; charset=utf-8"),
                 "/ui.js": (static_dir / "ui.js", "text/javascript; charset=utf-8"),
                 "/reliability.png": (RELEASE_DIR / "figures" / "reliability.png", "image/png"),
                 "/risk_coverage.png": (RELEASE_DIR / "figures" / "risk_coverage.png", "image/png")}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(10)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, *_):
            pass  # Session tokens and pasted requests are never console logs.

        def respond(self, code: int, content: bytes | dict, content_type: str = "application/json; charset=utf-8"):
            encoded = content if isinstance(content, bytes) else json.dumps(
                content, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(encoded)
            self.wfile.flush()

        def local_request(self) -> bool:
            authority = f"127.0.0.1:{self.server.server_port}"
            hosts = self.headers.get_all("Host", [])
            origins = self.headers.get_all("Origin", [])
            return hosts == [authority] and (not origins or origins == ["http://" + authority])

        def fail(self, status: int, error: str):
            self.respond(status, {"error": error, "prediction_available": False,
                                  "blocking_enabled": False})

        def do_GET(self):
            if not self.local_request():
                self.fail(403, "only the loopback origin is accepted")
                return
            if self.path == "/api/status":
                self.respond(200, demo.status)
                return
            if self.path not in allowlist:
                self.fail(404, "unknown endpoint")
                return
            path, content_type = allowlist[self.path]
            try:
                content = path.read_bytes()
            except OSError:
                self.fail(503, "demo asset unavailable")
                return
            self.respond(200, content, content_type)

        def do_POST(self):
            if not self.local_request():
                self.fail(403, "only the loopback origin is accepted")
                return
            if self.path != "/api/compare":
                self.fail(404, "unknown endpoint")
                return
            provided = self.headers.get_all("X-Demo-Token", [])
            if len(provided) != 1 or not hmac.compare_digest(provided[0].encode("utf-8"), token.encode("utf-8")):
                self.fail(403, "open the current demo session link")
                return
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,9}", lengths[0]):
                self.fail(400, "one decimal Content-Length is required")
                return
            size = int(lengths[0])
            if not 1 <= size <= MAX_JSON_BYTES:
                self.fail(400, "JSON byte count is outside the accepted bound")
                return
            types = self.headers.get_all("Content-Type", [])
            if len(types) != 1 or types[0].split(";", 1)[0].strip().lower() != "application/json":
                self.fail(400, "Content-Type must be application/json")
                return
            try:
                raw = self.rfile.read(size)
                if len(raw) != size:
                    self.fail(400, "incomplete JSON body")
                    return
                result = demo.compare(raw)
            except InputError as exc:
                self.fail(400, str(exc))
                return
            except TimeoutError:
                self.fail(400, "request body timed out")
                return
            except Exception:
                self.fail(500, "prediction or audit unavailable")
                return
            self.respond(200, result)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.demo_token = token
    server.daemon_threads = True
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8781)
    parser.add_argument("--audit-dir", type=Path, help="new private audit directory; existing directories are rejected")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    demo = load_demo(args.audit_dir)
    server = make_server(demo, args.port)
    print(f"http://127.0.0.1:{server.server_port}/#{server.demo_token}", flush=True)
    print("Source-labelled exploratory model; observation only; requests stay on this computer.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
