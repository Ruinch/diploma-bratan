"""Runtime contract tests; all fixtures are fabricated and temporary."""
from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from practice.exploratory.runtime import (Detector, InputError, LABEL_STATUS, benchmark,
                                          digest, load_model, make_server, parse_request)
from practice.research.bayesian_softmax import MatchedSoftmax
from practice.research.comparison import CLASSES, Comparison


class FixtureFeatures:
    """Synthetic numeric mapping; this is never saved as a project model."""

    def transform(self, rows):
        return np.array([[len(row["url"]) / 20, len(row["body"]) / 20] for row in rows])


class FixtureStrong:
    def __init__(self, compact):
        self.compact = compact
        self.classes_ = compact.classes_

    def predict_proba(self, x):
        return self.compact.predict_proba(x)


def fixture_model():
    # A real full-Laplace compact head on fabricated data, without expensive text
    # or boosted-tree training. The unrelated strong head is a test stub only.
    x = np.array([[index / 10, (index % 4) / 10] for index in range(30)])
    y = np.array([CLASSES[index % len(CLASSES)] for index in range(30)])
    model = Comparison(dimensions=2, draws=16)
    model.compact = MatchedSoftmax().fit(x, y)
    model.classes_ = model.compact.classes_
    model.features = FixtureFeatures()
    model.strong = FixtureStrong(model.compact)
    model.bank = model.compact.sample_bank(16, 907)
    model.temperatures = {head: 1.2 for head in ("deterministic", "bayesian", "strong")}
    model.thresholds = {head + ":max_probability_calibrated": 0.6 for head in model.temperatures}
    model.thresholds["bayesian:mutual_information"] = 0.1
    return model


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fixture_model()

    def test_feature_only_validation_and_invalid_json(self):
        self.assertEqual(parse_request(b'{"method":"get","url":"/a%2Fb","body":""}'),
                         {"method": "GET", "url": "/a%2Fb", "body": ""})
        for raw in (b'{"method":"GET","url":"/","body":"","source_label":"normal"}',
                    b'{"method":"GET","method":"POST","url":"/","body":""}',
                    b'{"method":"GET","url":"http://example.test/a","body":""}',
                    rb'{"method":"GET","url":"/","body":"\ud800"}', b'[]'):
            with self.subTest(raw=raw), self.assertRaises(InputError):
                parse_request(raw)

    def test_same_head_math_and_privacy_preserving_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            row = {"method": "GET", "url": "/private-token-987", "body": "secret-password-987"}
            raw = json.dumps(row).encode()
            for head in ("deterministic", "bayesian"):
                detector = Detector(self.model, "0" * 64, head, base / (head + ".jsonl"))
                result = json.loads(detector.process(raw))
                expected = self.model.decide_one(row, head)
                self.assertEqual(result["label"], expected["label"])
                np.testing.assert_allclose(list(result["probabilities"].values()), expected["probabilities"])
                self.assertEqual(result["needs_review"], expected["refer"])
                self.assertFalse(result["blocking_enabled"])
                self.assertEqual(result["label_status"], LABEL_STATUS)
                audit = detector.audit_path.read_text()
                self.assertNotIn("private-token-987", audit)
                self.assertNotIn("secret-password-987", audit)
                self.assertEqual(len(audit.splitlines()), 1)
                with patch.object(detector, "_append", side_effect=OSError("test failure")):
                    with self.assertRaises(OSError):
                        detector.process(raw)

    def test_artifact_hash_and_journal_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            artifact = base / "model.joblib"
            joblib.dump(self.model, artifact)
            sha = digest(artifact)
            self.assertIsInstance(load_model(artifact, sha), Comparison)
            with self.assertRaises(ValueError):
                load_model(artifact, "0" * 64)
            journal = base / "audit.jsonl"
            Detector(self.model, sha, "bayesian", journal)
            Detector(self.model, sha, "bayesian", journal, resume_audit=True)
            with self.assertRaises(ValueError):
                Detector(self.model, sha, "deterministic", journal, resume_audit=True)

    def test_persistent_http_errors_and_actual_latency_path(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            detector = Detector(self.model, "0" * 64, "bayesian", base / "http.jsonl")
            server = make_server(detector)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            try:
                row = {"method": "GET", "url": "/fixture", "body": ""}
                for _ in range(2):
                    connection.request("POST", "/predict", json.dumps(row), {"Content-Type": "application/json"})
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertFalse(json.loads(response.read())["blocking_enabled"])
                connection.request("POST", "/predict", b'{"method":4}', {"Content-Type": "application/json"})
                response = connection.getresponse()
                self.assertEqual(response.status, 400)
                self.assertFalse(json.loads(response.read())["prediction_available"])
                self.assertEqual(len(detector.audit_path.read_text().splitlines()), 3)
            finally:
                connection.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            report = benchmark(self.model, "0" * 64, [row], base / "benchmark", repeats=2, warmup=1)
            self.assertEqual(set(report["latency"]), {"deterministic", "bayesian"})
            for head in report["latency"]:
                self.assertEqual(report["latency"][head]["count"], 2)
                self.assertGreater(report["latency"][head]["p95_ms"], 0)
                self.assertEqual(len((base / "benchmark" / (head + "_audit.jsonl")).read_text().splitlines()), 3)
            with self.assertRaises(FileExistsError):
                benchmark(self.model, "0" * 64, [row], base / "benchmark", repeats=1, warmup=0)


if __name__ == "__main__":
    unittest.main()
