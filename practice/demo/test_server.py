"""Endpoint protections and exact model-response wiring, without fitting."""
from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest

from practice.demo.server import Demo, HEADS, make_server


class StubDetector:
    def __init__(self, head: str):
        self.head, self.seen = head, []
        self.fail = False

    def process(self, raw: bytes) -> bytes:
        if self.fail:
            raise OSError("private audit unavailable")
        self.seen.append(json.loads(raw))
        return json.dumps({"label": "normal", "confidence": 0.7,
                           "probabilities": {"normal": 0.7, "sqli": 0.3},
                           "model_head": self.head, "audit_id": self.head + "-audit",
                           "needs_review": self.head == "bayesian", "blocking_enabled": False}).encode()


class DemoEndpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        assets = Path(self.temp.name)
        (assets / "index.html").write_text("<main>local demo</main>", encoding="utf-8")
        self.detectors = {head: StubDetector(head) for head in HEADS}
        self.status = {"model_sha256": "a" * 64, "scope": {"blocking_enabled": False}}
        self.server = make_server(Demo(self.detectors, self.status), token="test-session-token", static_dir=assets)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.origin = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def request(self, path="/api/compare", payload=None, *, token="test-session-token", origin=None, method="POST", headers=None):
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        fields = {"Content-Type": "application/json", "Origin": origin or self.origin}
        if token is not None:
            fields["X-Demo-Token"] = token
        fields.update(headers or {})
        if payload is None and method == "POST":
            payload = json.dumps({"method": "GET", "url": "/", "body": ""}).encode()
        client.request(method, path, body=payload, headers=fields)
        response = client.getresponse()
        content = response.read()
        result = (response.status, dict(response.getheaders()), content)
        client.close()
        return result

    def test_three_actual_adapter_results_and_unicode_body_are_preserved(self):
        row = {"method": "POST", "url": "/search?q=%27", "body": "Привет\u2028<script>x</script>"}
        code, _, content = self.request(payload=json.dumps(row, ensure_ascii=False).encode())
        self.assertEqual(code, 200)
        result = json.loads(content)
        self.assertEqual(set(result["models"]), set(HEADS))
        self.assertEqual(result["model_sha256"], "a" * 64)
        self.assertGreaterEqual(result["total_ms"], 0)
        for head in HEADS:
            self.assertEqual(self.detectors[head].seen, [row])
            self.assertEqual(result["models"][head]["audit_id"], head + "-audit")
            self.assertGreaterEqual(result["models"][head]["inference_ms"], 0)

    def test_foreign_origin_host_and_absent_or_wrong_token_never_invoke_models(self):
        cases = ({"origin": "https://foreign.invalid"}, {"token": None}, {"token": "wrong"},
                 {"token": "\xff"}, {"headers": {"Host": "evil.invalid"}})
        for case in cases:
            self.assertEqual(self.request(**case)[0], 403)
        self.assertTrue(all(not detector.seen for detector in self.detectors.values()))

    def test_duplicate_extra_wrong_type_and_invalid_ingress_are_rejected(self):
        invalid = [b'{"method":"GET","method":"POST","url":"/","body":""}',
                   b'{"method":"GET","url":"/","body":"","label":"normal"}',
                   b'{"method":"GET","url":"/","body":null}',
                   b'{"method":"GET","url":"https://target.invalid/","body":""}',
                   b'{"method":"GET","url":"/","body":"\xed\xa0\x80"}']
        for raw in invalid:
            code, _, content = self.request(payload=raw)
            self.assertEqual(code, 400)
            self.assertFalse(json.loads(content)["prediction_available"])
        self.assertTrue(all(not detector.seen for detector in self.detectors.values()))

    def test_static_allowlist_csp_and_aggregate_status(self):
        code, headers, content = self.request("/", method="GET", token=None)
        self.assertEqual(code, 200)
        self.assertIn(b"local demo", content)
        self.assertIn("script-src 'self'", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(self.request("/../exploratory/release_evidence.json", method="GET")[0], 404)
        code, _, content = self.request("/api/status", method="GET", token=None)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(content), self.status)

    def test_audit_failure_never_becomes_a_success_or_block(self):
        self.detectors["bayesian"].fail = True
        code, _, content = self.request()
        self.assertEqual(code, 500)
        response = json.loads(content)
        self.assertFalse(response["prediction_available"])
        self.assertFalse(response["blocking_enabled"])
        self.assertNotIn("private", content.decode())


if __name__ == "__main__":
    unittest.main()
