"""Local observation API and HTTP latency benchmark for exploratory models.

This runner consumes only method, origin-form URL and body. Its model was fitted
to source/generator labels, not independent human annotations. It never blocks
traffic and does not turn a source-labelled evaluation into a fresh final test.

Run from the repository root with ``python -m practice.exploratory.runtime``.
Only load the project's own joblib artifact with its separately recorded SHA256:
joblib is executable pickle data; a checksum is integrity, not proof of trust.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import random
import re
import socket
import threading
from time import perf_counter_ns
import uuid

import joblib
import numpy as np

from practice.research.comparison import CLASSES, Comparison, request_text
from practice.research.measures import temperature_scale

HERE = Path(__file__).resolve().parent
FEATURES = frozenset(("method", "url", "body"))
HEADS = ("deterministic", "bayesian", "strong")
LABEL_STATUS = "source_label_exploratory"
MAX_JSON_BYTES = 8 * 1024 * 1024


class InputError(ValueError):
    """No request payload is included in this exception."""

    audit_id: str | None = None


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate JSON field")
        result[key] = value
    return result


def parse_request(raw: bytes) -> dict[str, str]:
    if len(raw) > MAX_JSON_BYTES:
        raise InputError("JSON exceeds the byte limit")
    try:
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                         parse_constant=lambda _: (_ for _ in ()).throw(InputError("non-finite JSON number")))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("invalid UTF-8 JSON") from exc
    if not isinstance(row, dict) or set(row) != FEATURES:
        raise InputError("exactly method, url and body are required")
    if any(not isinstance(value, str) for value in row.values()):
        raise InputError("method, url and body must be strings")
    try:
        # Keep the feature contract identical to the training code; do not decode
        # URL escapes, add response fields, infer a host or silently truncate.
        request_text(row)
        for value in row.values():
            value.encode("utf-8")
    except (ValueError, UnicodeEncodeError) as exc:
        raise InputError("request violates the training input contract") from exc
    return {"method": row["method"].upper(), "url": row["url"], "body": row["body"]}


def load_model(path: Path, expected_sha256: str) -> Comparison:
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("the model SHA256 must be 64 lowercase hexadecimal characters")
    if path.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("the model artifact exceeds the 256 MiB loading bound")
    content = path.read_bytes()
    if len(content) > 256 * 1024 * 1024:
        raise ValueError("the model artifact exceeds the 256 MiB loading bound")
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("model artifact checksum differs from the separately recorded lock")
    # Load the verified bytes, rather than reopening a possibly changed path.
    model = joblib.load(io.BytesIO(content))
    if not isinstance(model, Comparison):
        raise ValueError("the artifact must contain a direct Comparison model")
    return model


class Detector:
    def __init__(self, model: Comparison, model_sha256: str, head: str,
                 audit_path: Path, *, resume_audit: bool = False):
        if head not in HEADS:
            raise ValueError("unknown model head")
        self.model, self.model_sha256, self.head = model, model_sha256, head
        self.classes = [str(value) for value in model.classes_]
        if set(self.classes) != set(CLASSES) or len(self.classes) != len(CLASSES):
            raise ValueError("the artifact must support the exact five target classes")
        if not np.array_equal(model.classes_, model.compact.classes_) or not np.array_equal(model.classes_, model.strong.classes_):
            raise ValueError("classifier class order differs from the artifact")
        temperature = model.temperatures[head]
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("invalid frozen temperature")
        keys = [head + ":max_probability_calibrated"]
        if head == "bayesian":
            keys.append("bayesian:mutual_information")
        self.thresholds = {key: float(model.thresholds[key]) for key in keys}
        if any(not math.isfinite(value) or value < 0 for value in self.thresholds.values()):
            raise ValueError("invalid frozen referral threshold")
        self.audit_path = Path(audit_path)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path = self.audit_path.with_suffix(self.audit_path.suffix + ".meta.json")
        metadata = {"model_sha256": model_sha256, "model_head": head,
                    "label_status": LABEL_STATUS, "blocking_enabled": False,
                    "runtime_sha256": digest(Path(__file__))}
        if self.audit_path.exists() or meta_path.exists():
            if not resume_audit:
                raise ValueError("audit output already exists; use explicit resume with the same model/head/code")
            if not self.audit_path.exists() or not meta_path.exists() or json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
                raise ValueError("audit journal metadata differs from this model/head/code")
        else:
            meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            self.audit_path.touch(exist_ok=False)
        self._audit_lock = threading.Lock()

    def _append(self, event: dict) -> None:
        encoded = json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
        with self._audit_lock, self.audit_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()  # synchronous OS write-cache flush, not fsync/power-loss durability

    def reject(self, reason: str, byte_count: int | None = None) -> str:
        audit_id = str(uuid.uuid4())
        self._append({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                      "audit_id": audit_id, "prediction_available": False,
                      "reason": reason, "json_utf8_bytes": byte_count,
                      "model_sha256": self.model_sha256, "model_head": self.head,
                      "label_status": LABEL_STATUS, "blocking_enabled": False})
        return audit_id

    def process(self, raw: bytes) -> bytes:
        try:
            row = parse_request(raw)
        except InputError as exc:
            exc.audit_id = self.reject(str(exc), len(raw))
            raise
        x = self.model.features.transform([row])
        mi = None
        if self.head == "bayesian":
            posterior = self.model.compact.posterior_predict(x, self.model.bank)
            probability = posterior["probability"]
            mi = float(posterior["mutual_information"][0])
        elif self.head == "deterministic":
            probability = self.model.compact.predict_proba(x)
        else:
            probability = self.model.strong.predict_proba(x)
        calibrated = temperature_scale(probability, self.model.temperatures[self.head])[0]
        score_key = self.head + ":max_probability_calibrated"
        scores = {score_key: float(1 - calibrated.max())}
        if mi is not None:
            scores["bayesian:mutual_information"] = mi
        referral_score = "bayesian:mutual_information" if self.head == "bayesian" else score_key
        needs_review = bool(scores[referral_score] > self.thresholds[referral_score])
        result = {"prediction_available": True,
                  "label": self.classes[int(np.argmax(calibrated))],
                  "confidence": float(calibrated.max()),
                  "probabilities": dict(zip(self.classes, map(float, calibrated))),
                  "uncertainty": {"max_probability_calibrated": scores[score_key],
                                  "mutual_information": mi},
                  "review_by_score": {key: bool(value > self.thresholds[key]) for key, value in scores.items()},
                  "review_score": referral_score, "referral_thresholds": self.thresholds,
                  "needs_review": needs_review, "decision": "review" if needs_review else "observe",
                  "mode": "observe", "model_head": self.head, "blocking_enabled": False,
                  "model_version": "exploratory-" + self.model_sha256[:16],
                  "model_sha256": self.model_sha256, "label_status": LABEL_STATUS,
                  "audit_id": str(uuid.uuid4())}
        response = json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        canonical = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._append({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "result": result,
                      "input_summary": {"method": row["method"],
                                        "url_utf8_bytes": len(row["url"].encode("utf-8")),
                                        "body_utf8_bytes": len(row["body"].encode("utf-8")),
                                        "request_sha256": hashlib.sha256(canonical).hexdigest()}})
        return response  # successful output only after the audit write is flushed


def make_server(detector: Detector, port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(10)
            # The client also uses TCP_NODELAY. Do not accidentally benchmark a
            # delayed-ACK/Nagle interaction between separate header/body writes.
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, *_):
            pass  # payloads and bearer headers are not copied to console logs

        def send_json(self, code: int, value: bytes | dict, *, close: bool = False):
            content = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(content)
            self.wfile.flush()

        def local_request(self) -> bool:
            authority = f"127.0.0.1:{self.server.server_port}"
            origin = self.headers.get("Origin")
            return self.headers.get("Host") == authority and (origin is None or origin == "http://" + authority)

        def fail_input(self, reason: str):
            try:
                audit_id = detector.reject(reason)
            except OSError:
                self.send_json(500, {"error": "audit unavailable", "blocking_enabled": False}, close=True)
                return
            self.send_json(400, {"error": reason, "audit_id": audit_id,
                                 "prediction_available": False, "blocking_enabled": False}, close=True)

        def do_POST(self):
            if not self.local_request():
                self.send_json(403, {"error": "only the loopback origin is accepted"}, close=True)
                return
            if self.path != "/predict":
                self.send_json(404, {"error": "unknown endpoint"}, close=True)
                return
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,9}", lengths[0]):
                self.fail_input("one decimal Content-Length is required; transfer coding is unsupported")
                return
            size = int(lengths[0])
            if not 1 <= size <= MAX_JSON_BYTES:
                self.fail_input("JSON byte count is outside the accepted bound")
                return
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                self.fail_input("Content-Type must be application/json")
                return
            try:
                raw = self.rfile.read(size)
                if len(raw) != size:
                    self.fail_input("incomplete JSON body")
                    return
                response = detector.process(raw)
            except InputError as exc:
                self.send_json(400, {"error": str(exc), "audit_id": exc.audit_id,
                                     "prediction_available": False, "blocking_enabled": False}, close=True)
                return
            except TimeoutError:
                self.fail_input("request body timed out")
                return
            except Exception:
                # Do not disclose model paths, payloads or exception internals.
                # An inference/audit failure never becomes a success or a block.
                self.send_json(500, {"error": "prediction or audit unavailable",
                                     "prediction_available": False, "blocking_enabled": False}, close=True)
                return
            self.send_json(200, response)

        def do_GET(self):
            if not self.local_request():
                self.send_json(403, {"error": "only the loopback origin is accepted"}, close=True)
            elif self.path != "/health":
                self.send_json(404, {"error": "unknown endpoint"}, close=True)
            else:
                self.send_json(200, {"status": "ready", "model_head": detector.head,
                                     "model_sha256": detector.model_sha256,
                                     "label_status": LABEL_STATUS, "blocking_enabled": False})

        def do_OPTIONS(self):
            self.send_json(405, {"error": "cross-origin access is unsupported"}, close=True)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def load_workload(path: Path, maximum: int) -> tuple[list[dict], dict]:
    if maximum < 1:
        raise ValueError("max requests must be positive")
    rows, skipped = [], Counter()
    input_count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            input_count += 1
            try:
                value = json.loads(line, object_pairs_hook=_pairs)
                if not isinstance(value, dict) or set(value) not in (FEATURES, FEATURES | {"request_id"}):
                    raise InputError("benchmark queue must contain only request fields and optional request_id")
                row = {key: value[key] for key in FEATURES}
                row = parse_request(json.dumps(row, ensure_ascii=True).encode("utf-8"))
                if len(rows) < maximum:
                    rows.append(row)
            except (InputError, ValueError, TypeError, RecursionError):
                skipped["invalid_input_contract"] += 1
    if not rows:
        raise ValueError("benchmark workload has no supported requests")
    return rows, {"queue_sha256": digest(path), "input_nonempty_rows": input_count,
                  "supported_rows_measured": len(rows), "invalid_rows": int(sum(skipped.values())),
                  "invalid_reasons": dict(skipped), "max_requests": maximum,
                  "selection": "first supported queue rows up to max_requests; no labels are read"}


def benchmark(model: Comparison, model_sha256: str, rows: list[dict], output_dir: Path,
              *, repeats: int = 3, warmup: int = 10, strong: bool = False) -> dict:
    if not rows or repeats < 1 or warmup < 0:
        raise ValueError("benchmark requires nonempty requests, positive repeats and nonnegative warmup")
    output_dir.mkdir(parents=True, exist_ok=False)
    modes = ("deterministic", "bayesian", "strong") if strong else ("deterministic", "bayesian")
    resources = {}
    timings = {mode: [] for mode in modes}
    rng = random.Random(901)
    try:
        for mode in modes:
            detector = Detector(model, model_sha256, mode, output_dir / (mode + "_audit.jsonl"))
            server = make_server(detector)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            resources[mode] = (server, thread, HTTPConnection("127.0.0.1", server.server_port, timeout=30))

        def exchange(mode: str, row: dict) -> float:
            connection = resources[mode][2]
            start = perf_counter_ns()
            raw = json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
            connection.request("POST", "/predict", body=raw, headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            value = json.loads(response.read())
            elapsed = (perf_counter_ns() - start) / 1e6
            if response.status != 200 or value.get("model_head") != mode or value.get("model_sha256") != model_sha256:
                raise RuntimeError("benchmark HTTP response does not match the expected model/head")
            if value.get("blocking_enabled") is not False or value.get("label_status") != LABEL_STATUS:
                raise RuntimeError("benchmark response lost its exploratory observation contract")
            return elapsed

        for index in range(warmup):
            order = list(modes)
            rng.shuffle(order)
            for mode in order:
                exchange(mode, rows[index % len(rows)])
        for _ in range(repeats):
            for row in rows:
                order = list(modes)
                rng.shuffle(order)
                for mode in order:
                    timings[mode].append(exchange(mode, row))
    finally:
        for server, thread, connection in resources.values():
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    metrics = {mode: {"count": len(values),
                      "p50_ms": float(np.quantile(values, .5)),
                      "p95_ms": float(np.quantile(values, .95)),
                      "p99_ms": float(np.quantile(values, .99))}
               for mode, values in timings.items()}
    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "status": "exploratory_latency_measurement_not_detection_validation",
              "model_sha256": model_sha256, "runtime_sha256": digest(Path(__file__)),
              "label_status": LABEL_STATUS, "blocking_enabled": False,
              "request_fields": sorted(FEATURES), "classes": [str(value) for value in model.classes_],
              "warmup_requests_per_head": warmup, "repeats": repeats, "workload_rows": len(rows),
              "scope": "client request JSON encoding; persistent loopback HTTP; server JSON decode/validation; TF-IDF/SVD/L2; exactly one selected head; calibration/referral; response JSON encoding; synchronous append-and-flush audit write to OS cache; client response read/decode",
              "excludes": ["model loading and server startup", "queue file reading", "cold start",
                           "external network", "concurrent traffic", "fsync/power-loss durability"],
              "order": "per-request shuffled head order with fixed seed 901; separate audit journals, same handler and model",
              "latency": metrics,
              "bayesian_over_deterministic": {key: metrics["bayesian"][key] / metrics["deterministic"][key]
                                               for key in ("p50_ms", "p95_ms", "p99_ms")}}
    (output_dir / "benchmark_http.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("serve", "benchmark"):
        child = sub.add_parser(name)
        child.add_argument("--model", type=Path, required=True, help="own trusted Comparison artifact")
        child.add_argument("--sha256", required=True, help="artifact SHA256 from the independently saved model lock")
    serve = sub.choices["serve"]
    serve.add_argument("--head", choices=HEADS, default="bayesian")
    serve.add_argument("--port", type=int, default=8780)
    serve.add_argument("--audit", type=Path, required=True)
    serve.add_argument("--resume-audit", action="store_true")
    bench = sub.choices["benchmark"]
    bench.add_argument("--queue", type=Path, required=True)
    bench.add_argument("--output-dir", type=Path, required=True, help="new directory; existing output is not overwritten")
    bench.add_argument("--max-requests", type=int, default=120)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--warmup", type=int, default=10)
    bench.add_argument("--include-strong", action="store_true")
    args = parser.parse_args(argv)
    try:
        model = load_model(args.model, args.sha256)
        if args.command == "benchmark":
            rows, workload = load_workload(args.queue, args.max_requests)
            report = benchmark(model, args.sha256, rows, args.output_dir,
                               repeats=args.repeats, warmup=args.warmup, strong=args.include_strong)
            report["workload"] = workload
            report["model_path"] = str(args.model.resolve())
            (args.output_dir / "benchmark_http.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
        else:
            if not 1 <= args.port <= 65535:
                raise ValueError("serve port must be between 1 and 65535")
            detector = Detector(model, args.sha256, args.head, args.audit, resume_audit=args.resume_audit)
            server = make_server(detector, args.port)
            print(json.dumps({"url": f"http://127.0.0.1:{server.server_port}/predict",
                              "model_head": args.head, "model_sha256": args.sha256,
                              "label_status": LABEL_STATUS, "blocking_enabled": False}), flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
    except (ValueError, OSError, KeyError, AttributeError) as exc:
        parser.exit(2, f"runtime rejected: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
