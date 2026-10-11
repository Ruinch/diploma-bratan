"""Request-time inference and privacy-preserving audit; never blocks traffic."""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PRACTICE = HERE.parent
ALLOWED_FIELDS = frozenset(("method", "url", "body"))
METHOD = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Z-]{1,32}$")


class InputError(ValueError):
    """An unsupported request; the payload is never included in the error."""

    audit_id: str | None = None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate JSON field")
        result[key] = value
    return result


def parse_json(raw: bytes, limits: dict) -> dict:
    if len(raw) > limits["json_utf8_bytes"]:
        raise InputError("JSON exceeds byte limit")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(InputError("non-finite JSON number")))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("invalid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise InputError("input must be a JSON object")
    return value


def validate_request(value: dict, limits: dict) -> dict[str, str]:
    if set(value) != ALLOWED_FIELDS:
        raise InputError("exactly method, url, body are required; metadata is forbidden")
    if any(not isinstance(value[key], str) for key in ALLOWED_FIELDS):
        raise InputError("method, url and body must be strings")
    method, url, body = value["method"], value["url"], value["body"]
    if not METHOD.fullmatch(method):
        raise InputError("method must be an uppercase HTTP token of 1..32 characters")
    try:
        url_bytes = len(url.encode("utf-8"))
        body_bytes = len(body.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise InputError("unpaired Unicode surrogate") from exc
    if not url or url_bytes > limits["url_utf8_bytes"]:
        raise InputError("URL is empty or exceeds byte limit")
    if body_bytes > limits["body_utf8_bytes"]:
        raise InputError("body exceeds byte limit; truncation is forbidden")
    if "\0" in body:
        raise InputError("binary NUL bodies are unsupported")
    if any(ord(c) <= 32 or ord(c) == 127 for c in url) or "#" in url or "\\" in url:
        raise InputError("URL contains spaces, control characters, fragment or backslash")
    try:
        parsed = urlsplit(url)
        if parsed.scheme:
            if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or not parsed.hostname:
                raise InputError("only absolute HTTP(S) URLs or origin-form paths are supported")
            if parsed.username is not None or parsed.password is not None:
                raise InputError("URL credentials are unsupported")
            _ = parsed.port  # validates malformed ports
            # Same external-test rule: host is discarded; escapes and query order survive.
            url = (parsed.path or "/") + (("?" + parsed.query) if parsed.query else "")
        elif not url.startswith("/") or url.startswith("//"):
            raise InputError("URL must be an origin-form path beginning with / or absolute HTTP(S)")
    except ValueError as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError("invalid URL authority or port") from exc
    return {"method": method, "url": url, "body": body}


class Detector:
    def __init__(self, audit_path: Path, review_score: str | None = None,
                 config_path: Path = HERE / "runtime_config.json", practice: Path = PRACTICE):
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if self.config["blocking_enabled"] is not False or self.config["mode"] != "observe":
            raise ValueError("only observe mode with blocking disabled is implemented")
        lock_path = practice / "modsec_wp_model_lock.json"
        model_path = practice / "derived/modsec_wp_models.joblib"
        if not model_path.exists():
            model_path = practice / "artifacts/modsec_wp_models.joblib"
        audit_source = practice / "derived/modsec_wp_uncertainty_audit.json"
        if not audit_source.exists():
            audit_source = practice / "reports/modsec_wp_uncertainty_audit.json"
        for path, expected in ((lock_path, self.config["model_lock_sha256"]),
                               (model_path, self.config["model_artifact_sha256"]),
                               (audit_source, self.config["uncertainty_audit_sha256"])):
            if sha256(path) != expected:
                raise ValueError(f"frozen artifact checksum mismatch: {path.name}")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_source.read_text(encoding="utf-8"))
        if lock["model_artifact_sha256"] != self.config["model_artifact_sha256"]:
            raise ValueError("model hash differs from training lock")
        if lock["input_fields"] != ["method", "url", "body"]:
            raise ValueError("locked feature contract differs")
        if audit["provenance"]["model_lock_sha256"] != self.config["model_lock_sha256"]:
            raise ValueError("threshold provenance differs from training lock")
        # joblib is loaded only after checking the trusted local artifact checksum.
        self.bundle = joblib.load(model_path)
        self.classes = list(self.bundle["classes"])
        if self.classes != self.config["class_order"]:
            raise ValueError("frozen class order mismatch")
        for name in ("tfidf_model", "compact_model"):
            if list(self.bundle[name].classes_) != self.classes:
                raise ValueError("classifier class order mismatch")
        shape = (len(self.classes), self.bundle["compact_model"].coef_.shape[1] + 1)
        weights, std = self.bundle["laplace_weights"], self.bundle["laplace_std"]
        if weights.shape != shape or std.shape != shape or not np.all(std > 0):
            raise ValueError("Laplace weight dimensions or standard deviations differ")
        self.temperature = lock["temperatures"]["compact_laplace"]
        self.sampled_weights = weights[None, :, :] + np.random.default_rng(lock["laplace"]["mc_seed"]).standard_normal(
            (lock["laplace"]["mc_draws"],) + shape) * std[None, :, :]
        self.thresholds = {
            "maxprob": audit["referral"]["laplace_maxprob"]["threshold_from_training_validation"],
            "mutual_information": audit["referral"]["laplace_mutual_information"]["threshold_from_training_validation"],
        }
        if any(not math.isfinite(v) or v < 0 for v in self.thresholds.values()):
            raise ValueError("invalid frozen cutoff")
        self.review_score = review_score or self.config["review_score"]
        if self.review_score not in self.thresholds:
            raise ValueError("unknown review score")
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path = audit_path
        self._audit_lock = threading.Lock()

    def _predict(self, row: dict[str, str]) -> dict:
        text = row["method"] + " " + row["url"] + "\n" + row["body"]
        sparse = self.bundle["vectorizer"].transform([text])
        dense = self.bundle["normalizer"].transform(self.bundle["svd"].transform(sparse))
        augmented = np.column_stack((dense, np.ones(1)))
        draws = softmax(np.einsum("nd,tkd->tnk", augmented, self.sampled_weights), axis=2)
        raw = draws.mean(axis=0)
        entropy_mean = -(np.clip(raw, 1e-12, 1) * np.log(np.clip(raw, 1e-12, 1))).sum(axis=1)
        mean_entropy = np.mean(-(np.clip(draws, 1e-12, 1) * np.log(np.clip(draws, 1e-12, 1))).sum(axis=2), axis=0)
        mi = float((entropy_mean - mean_entropy)[0])
        calibrated = softmax(np.log(np.clip(raw, 1e-12, 1)) / self.temperature, axis=1)[0]
        scores = {"maxprob": float(1 - calibrated.max()), "mutual_information": mi}
        return {
            "label": self.classes[int(np.argmax(calibrated))],
            "confidence": float(calibrated.max()),
            "probabilities": dict(zip(self.classes, map(float, calibrated))),
            "uncertainty": scores,
            "review_by_score": {name: bool(score > self.thresholds[name]) for name, score in scores.items()},
            "needs_review": bool(scores[self.review_score] > self.thresholds[self.review_score]),
            "review_score": self.review_score,
            "thresholds": self.thresholds,
            "blocking_enabled": False,
            "mode": "observe",
            "model_version": self.config["version"],
            "model_sha256": self.config["model_artifact_sha256"],
            "audit_id": str(uuid.uuid4()),
        }

    def process(self, raw: bytes) -> tuple[bytes, float, dict]:
        """Full local path: decode, validate, transform, infer, encode and flush audit.

        The measured interval excludes startup, network I/O, and caller output writes.
        Audit errors propagate; no successful response is returned without audit.
        """
        start = time.perf_counter_ns()
        try:
            row = validate_request(parse_json(raw, self.config["limits"]), self.config["limits"])
        except InputError as exc:
            exc.audit_id = str(uuid.uuid4())
            self._append_audit({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "result": {"audit_id": exc.audit_id, "prediction_available": False, "needs_review": True,
                           "blocking_enabled": False, "mode": "observe", "reason": str(exc),
                           "model_sha256": self.config["model_artifact_sha256"]},
                "input_summary": {"json_utf8_bytes": len(raw)}})
            raise
        result = self._predict(row)
        result["prediction_available"] = True
        response = json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
        event = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "result": result,
                 "input_summary": {"method": row["method"], "url_utf8_bytes": len(row["url"].encode("utf-8")),
                                   "body_utf8_bytes": len(row["body"].encode("utf-8"))}}
        self._append_audit(event)
        duration = (time.perf_counter_ns() - start) / 1e6
        return response, duration, result

    def _append_audit(self, event: dict):
        encoded = json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
        with self._audit_lock, self.audit_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()  # OS write cache; no claim of power-loss durability
