"""Tests with fabricated fixtures only; they are not human annotations."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

from analyze_reviews import agreement, analyze
from server import ReviewStore, load_queue, make_server


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue = self.root / "queue.jsonl"
        self.row = {"request_id": "a" * 64, "method": "GET", "url": '/?q=<script>alert("x")</script>', "body": ""}
        self.queue.write_text(json.dumps(self.row) + "\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_hidden_metadata_is_rejected(self):
        self.queue.write_text(json.dumps({**self.row, "source_label": "xss"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly"):
            load_queue(self.queue)

    def test_journal_is_bound_to_queue_and_keeps_edits(self):
        path = self.root / "review.jsonl"
        store = ReviewStore(self.queue, path, "person-a")
        value = {"request_id": self.row["request_id"], "label": "xss", "evidence": "Fixture explanation of script tag", "independent": True}
        store.save(value)
        store.save({**value, "label": "ambiguous"})
        self.assertEqual(len(path.read_text().splitlines()), 2)
        self.assertEqual(len(store.export().splitlines()), 1)
        self.assertEqual(json.loads(store.export())["label"], "ambiguous")
        metadata = path.with_suffix(".jsonl.meta.json")
        binding = json.loads(metadata.read_text())
        metadata.write_text(json.dumps({**binding, "config_version": "changed-taxonomy"}))
        with self.assertRaisesRegex(ValueError, "taxonomy"):
            analyze(self.queue, path, self.root / "missing-b.jsonl")
        with self.assertRaises(ValueError):
            ReviewStore(self.queue, path, "person-a")
        metadata.write_text(json.dumps(binding))
        self.queue.write_text(json.dumps({**self.row, "url": "/different"}) + "\n")
        with self.assertRaisesRegex(ValueError, "Queue or reviewer changed"):
            ReviewStore(self.queue, path, "person-a")

    def test_same_person_and_unadjudicated_disagreement_do_not_pass(self):
        a_path, b_path = self.root / "a.jsonl", self.root / "b.jsonl"
        a = ReviewStore(self.queue, a_path, "person-a")
        b = ReviewStore(self.queue, b_path, "person-b")
        value = {"request_id": self.row["request_id"], "label": "xss", "evidence": "Fixture explanation of script tag", "independent": True}
        a.save(value)
        b.save({**value, "label": "ambiguous"})
        report, resolved = analyze(self.queue, a_path, b_path)
        self.assertEqual(report["pending_adjudication_count"], 1)
        self.assertFalse(report["complete_selected_queue"])
        self.assertEqual(resolved, [])
        b_path.write_text(a_path.read_text())
        b_path.with_suffix(".jsonl.meta.json").unlink()
        with self.assertRaisesRegex(ValueError, "different people"):
            analyze(self.queue, a_path, b_path)

    def test_known_nominal_agreement(self):
        report = agreement(["normal", "normal", "xss", "xss"], ["normal", "xss", "normal", "xss"])
        self.assertEqual(report["agreement"], .5)
        self.assertEqual(report["cohen_kappa"], 0)
        self.assertIsNone(agreement(["normal"], ["normal"])["cohen_kappa"])

    def test_http_requires_session_and_same_origin(self):
        store = ReviewStore(self.queue, self.root / "review.jsonl", "person-a")
        service, token = make_server(store, 0)
        worker = threading.Thread(target=service.serve_forever, daemon=True)
        worker.start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", service.server_port)
            connection.request("GET", "/api/state")
            response = connection.getresponse()
            self.assertEqual(response.status, 403)
            response.read()
            headers = {"X-Review-Token": token}
            connection.request("GET", "/api/request?index=0", headers=headers)
            response = connection.getresponse()
            self.assertEqual(json.loads(response.read())["request"], self.row)
            value = {"request_id": self.row["request_id"], "label": "xss", "evidence": "Fixture script-tag evidence only", "independent": True}
            headers.update({"Content-Type": "application/json", "Origin": "https://untrusted.invalid"})
            connection.request("POST", "/api/review", json.dumps(value), headers)
            response = connection.getresponse()
            self.assertEqual(response.status, 403)
            response.read()
            self.assertFalse(store.current)
            headers["Origin"] = f"http://127.0.0.1:{service.server_port}"
            connection.request("POST", "/api/review", json.dumps(value), headers)
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            self.assertEqual(len(store.current), 1)
            connection.close()
        finally:
            service.shutdown()
            service.server_close()
            worker.join()


if __name__ == "__main__":
    unittest.main()
