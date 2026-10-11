"""Meaningful checks: annotation schema cannot bypass independent-review gates."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_annotations


class AnnotationGateTests(unittest.TestCase):
    request_id = "a" * 64

    def run_gate(self, reviewers=None, conflict=False, adjudication=None):
        with tempfile.TemporaryDirectory(prefix="v2_annotation_gate_") as directory:
            root = Path(directory)
            protocol = {"annotation": {"labels": ["normal", "sqli", "ambiguous", "not_observable"]}}
            (root / "protocol_v2.json").write_text(json.dumps(protocol), encoding="utf-8")
            (root / "review_sample_blind.jsonl").write_text(json.dumps({"request_id": self.request_id}) + "\n", encoding="utf-8")
            (root / "provenance_private.jsonl").write_text(
                json.dumps({"request_id": self.request_id, "source_tag_conflict": conflict}) + "\n", encoding="utf-8")
            if reviewers:
                for suffix, row in zip(("a", "b"), reviewers):
                    (root / f"annotations_{suffix}_sample.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            if adjudication:
                (root / "adjudications.jsonl").write_text(json.dumps(adjudication) + "\n", encoding="utf-8")
            with patch.object(check_annotations, "DATA", root), patch.object(check_annotations, "ROOT", root), \
                    patch("sys.argv", ["check_annotations.py", "--require-complete"]), redirect_stdout(StringIO()):
                try:
                    check_annotations.main()
                    code = 0
                except SystemExit as error:
                    code = error.code
            report = json.loads((root / "annotation_progress_sample.json").read_text(encoding="utf-8"))
            return code, report

    def reviewer(self, identity):
        return {"request_id": self.request_id, "reviewer_id": identity, "independent": True,
                "label": "normal", "evidence": "Synthetic fixture with documented normal example task.",
                "reviewed_at": "2026-10-11T00:00:00Z"}

    def test_blank_review_is_not_complete(self):
        code, report = self.run_gate()
        self.assertEqual(code, 2)
        self.assertEqual(report["pending_two_reviews"], 1)
        self.assertFalse(report["training_readiness"])

    def test_same_person_cannot_supply_two_reviews(self):
        code, report = self.run_gate([self.reviewer("same"), self.reviewer("same")])
        self.assertEqual(code, 2)
        self.assertGreater(report["schema_error_count"], 0)
        self.assertEqual(report["valid_reviewed_and_adjudicated_requests"], 0)

    def test_source_conflict_requires_third_person(self):
        reviewers = [self.reviewer("first"), self.reviewer("second")]
        code, report = self.run_gate(reviewers, conflict=True)
        self.assertEqual(code, 2)
        self.assertEqual(report["pending_adjudication"], 1)
        decision = {"request_id": self.request_id, "adjudicator_id": "third", "label": "normal",
                    "evidence": "Synthetic fixture adjudicated using documented task context.",
                    "reviewed_at": "2026-10-11T01:00:00Z"}
        code, report = self.run_gate(reviewers, conflict=True, adjudication=decision)
        self.assertEqual(code, 0)
        self.assertTrue(report["complete_for_selected_queue"])
        self.assertFalse(report["training_readiness"])

    def test_hidden_extra_metadata_is_rejected(self):
        first = self.reviewer("first")
        first["source_label"] = "Benign"
        code, report = self.run_gate([first, self.reviewer("second")])
        self.assertEqual(code, 2)
        self.assertGreater(report["schema_error_count"], 0)


if __name__ == "__main__":
    unittest.main()
