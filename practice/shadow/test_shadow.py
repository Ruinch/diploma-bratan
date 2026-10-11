"""Tests for the input/security contract and frozen artifact inference path."""
import copy
from collections import Counter
import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from cli import make_server, replay
from evaluate_gates import available, binary_metrics, evaluate
from monitor_audit import js_divergence
from runtime import Detector, HERE, InputError, PRACTICE, parse_json, validate_request


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = json.loads((HERE / "runtime_config.json").read_text())["limits"]

    def test_metadata_and_response_never_become_features(self):
        for field in ("label", "response_status", "message_rule_id", "transaction_id", "request_id", "family_id"):
            with self.subTest(field=field), self.assertRaises(InputError):
                validate_request({"method": "GET", "url": "/", "body": "", field: "secret"}, self.limits)

    def test_absolute_url_normalization_preserves_payload(self):
        row = validate_request({"method": "GET", "url": "https://demo.invalid:8443/a?q=%2F%27&x=1", "body": ""}, self.limits)
        self.assertEqual(row["url"], "/a?q=%2F%27&x=1")

    def test_size_type_and_url_rules(self):
        bad = [("url", "//demo.invalid/path"), ("url", "ftp://demo.invalid/a"),
               ("url", "https://user:pwd@demo.invalid/a"), ("url", "/a#fragment"),
               ("url", "/a\r\nHeader:x"), ("url", "https://demo.invalid:bad/a"),
               ("url", "/" + "a" * self.limits["url_utf8_bytes"]),
               ("body", "é" * (self.limits["body_utf8_bytes"] // 2 + 1)),
               ("body", "\0"), ("body", {}), ("method", "get")]
        for key, value in bad:
            row = {"method": "GET", "url": "/", "body": ""}
            row[key] = value
            with self.subTest(key=key, value_type=type(value).__name__), self.assertRaises(InputError):
                validate_request(row, self.limits)

    def test_duplicate_fields_and_oversized_json(self):
        with self.assertRaises(InputError):
            parse_json(b'{"method":"GET","method":"POST","url":"/","body":""}', self.limits)
        with self.assertRaises(InputError):
            parse_json(b" " * (self.limits["json_utf8_bytes"] + 1), self.limits)

    def test_binary_confusion_collapse(self):
        result = binary_metrics({"normal": {"normal": 90, "sqli": 10}, "sqli": {"normal": 20, "xss": 30}})
        self.assertEqual(result["false_negatives"], 20)
        self.assertEqual(result["attack_false_negative_rate"], 0.4)
        self.assertEqual(result["benign_false_positive_rate"], 0.1)

    def test_drift_divergence(self):
        self.assertEqual(js_divergence(Counter(GET=5), Counter(GET=10)), 0)
        self.assertAlmostEqual(js_divergence(Counter(GET=5), Counter(POST=10)), 0.6931471805599453)

    def test_changed_confusion_report_is_rejected_with_original_model_id(self):
        targets = json.loads((HERE / "design_targets.json").read_text(encoding="utf-8"))
        for name in ("modsec_wp_final_results.json", "atrdf_transfer_results.json"):
            with self.subTest(report=name), tempfile.TemporaryDirectory() as directory:
                original = json.loads(available(name).read_text(encoding="utf-8"))
                if name.startswith("modsec"):
                    matrix = original["models"]["compact_laplace"]["calibrated"]["confusion_matrix_true_rows_predicted_columns"]
                    matrix[0][0] += 1
                else:
                    matrix = original["matched_external_test"]["compact_laplace"]["unique"]["confusion_true_rows_predicted_columns"]
                    matrix["normal"]["normal"] += 1
                changed = Path(directory) / name
                changed.write_text(json.dumps(original), encoding="utf-8")
                def selected(filename):
                    return changed if filename == name else available(filename)
                with patch("evaluate_gates.available", side_effect=selected), self.assertRaisesRegex(ValueError, "evidence checksum"):
                    evaluate(targets)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name)
        cls.detector = Detector(cls.path / "audit.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_model_hash_before_loading(self):
        config = copy.deepcopy(self.detector.config)
        config["model_artifact_sha256"] = "0" * 64
        path = self.path / "bad_hash.json"
        path.write_text(json.dumps(config))
        with patch("runtime.joblib.load") as load, self.assertRaisesRegex(ValueError, "checksum"):
            Detector(self.path / "bad_audit.jsonl", config_path=path)
        load.assert_not_called()

    def test_class_order_checked(self):
        config = copy.deepcopy(self.detector.config)
        config["class_order"] = list(reversed(config["class_order"]))
        path = self.path / "bad_order.json"
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "class order"):
            Detector(self.path / "bad_order_audit.jsonl", config_path=path)

    def test_frozen_probabilities_and_thresholds(self):
        inputs_path = PRACTICE / "derived/modsec_wp_final_test_inputs.jsonl"
        predictions_path = PRACTICE / "derived/modsec_wp_final_predictions.jsonl"
        if not inputs_path.exists() or not predictions_path.exists():
            self.skipTest("large derived test requests are not restored; other e2e checks still run")
        source = json.loads(inputs_path.read_text(encoding="utf-8").splitlines()[0])
        expected = json.loads(predictions_path.read_text(encoding="utf-8").splitlines()[0])
        value = {key: source[key] for key in ("method", "url", "body")}
        _, _, actual = self.detector.process(json.dumps(value).encode())
        for label, prob in expected["probability_by_model"]["compact_laplace"].items():
            self.assertAlmostEqual(actual["probabilities"][label], prob, places=10)
        self.assertAlmostEqual(actual["uncertainty"]["mutual_information"], expected["laplace_mutual_information"], places=10)
        self.assertFalse(actual["blocking_enabled"])

    def test_replay_and_audit_exclude_secrets(self):
        source = self.path / "requests.jsonl"
        payload = {"method": "POST", "url": "/login?token=SECRET_TOKEN", "body": "password=SECRET_PASSWORD"}
        source.write_text(json.dumps(payload) + "\n")
        stats = replay(self.detector, source, self.path / "predictions.jsonl", self.path / "summary.json")
        self.assertEqual(stats["successful_requests"], 1)
        self.assertGreater(stats["latency_ms"]["p95"], 0)
        audit = self.detector.audit_path.read_text(encoding="utf-8")
        self.assertNotIn("SECRET_TOKEN", audit)
        self.assertNotIn("SECRET_PASSWORD", audit)
        self.assertNotIn("/login", audit)
        with self.assertRaises(FileExistsError):
            replay(self.detector, source, self.path / "predictions.jsonl", self.path / "summary.json")

    def test_loopback_http_predict_and_invalid_payload(self):
        server = make_server(self.detector, 0)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            connection.request("POST", "/predict", json.dumps({"method": "GET", "url": "/", "body": ""}), {"Content-Type": "application/json"})
            response = connection.getresponse()
            result = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertTrue(result["audit_id"])
            self.assertFalse(result["blocking_enabled"])
            self.assertIsNotNone(response.getheader("X-Detector-Full-Path-Ms"))
            connection.close()
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            connection.request("POST", "/predict", '{"method":"GET","url":"/","body":"","response_status":403}', {"Content-Type": "application/json"})
            response = connection.getresponse()
            rejected = json.loads(response.read())
            self.assertEqual(response.status, 400)
            self.assertTrue(rejected["needs_review"])
            self.assertTrue(rejected["audit_id"])
            connection.close()
        finally:
            server.shutdown()
            worker.join(timeout=5)
            server.server_close()


if __name__ == "__main__":
    unittest.main()
