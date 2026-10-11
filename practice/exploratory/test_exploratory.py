"""Reporting repair checks on temporary fixtures, not attack-detector results."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from practice.exploratory import run
from practice.exploratory import control


class ReportingRepairChecks(unittest.TestCase):
    def test_jsonl_preserves_unicode_line_characters_inside_body(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requests.jsonl"
            records = [{"body": "alpha\u2028bravo\u0085charlie\u2029delta"}, {"body": "second"}]
            with path.open("w", encoding="utf-8", newline="") as stream:
                for row in records:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\r\n")
            self.assertEqual(run.read_rows(path), records)

    def fixture(self, folder):
        out = Path(folder) / "run"
        data = Path(folder) / "data"
        out.mkdir()
        data.mkdir()
        runner = out / "frozen_training_runner.py"
        runner.write_text("# frozen artificial trainer fixture\n")
        prediction = out / "holdout_predictions.jsonl"
        prediction.write_text("{}\n")
        inputs = data / "holdout_inputs.jsonl"
        inputs.write_text(json.dumps({"request_id": "fixture-request", "method": "GET",
                                     "url": "/fixture", "body": ""}) + "\n")
        old_code = {"practice/exploratory/run.py": run.sha(runner),
                    "practice/research/bayesian_softmax.py": "unchanged-fixture-math"}
        current_code = {**old_code, "practice/exploratory/run.py": "new-fixture-reporting-runner"}
        data_lock = {"data_dir": str(data), "file_sha256": {"holdout_inputs.jsonl": run.sha(inputs)},
                     "code_sha256": old_code}
        run.save(out / "data_lock.json", data_lock)
        run.save(out / "model_lock.json", {
            "data_lock_sha256": run.sha(out / "data_lock.json"), "code_sha256": old_code,
            "protocol_sha256": run.sha(run.HERE / "protocol.json"), "artifacts": {}})
        run.save(out / "reporting_repair.json", {
            "reporting_runner_sha256": current_code["practice/exploratory/run.py"],
            "saved_predictions_sha256": run.sha(prediction)})
        return out, current_code

    def test_resume_rejects_changed_posterior_math(self):
        with tempfile.TemporaryDirectory() as folder:
            out, code = self.fixture(folder)
            code["practice/research/bayesian_softmax.py"] = "tampered-fixture-math"
            with patch.object(run, "code_hashes", return_value=code):
                with self.assertRaisesRegex(ValueError, "Scientific code changed"):
                    run.evaluate(out, Path("unused"), None, None, resume_report=True)

    def test_resume_rejects_changed_saved_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            out, code = self.fixture(folder)
            (out / "holdout_predictions.jsonl").write_text("{}\n{}\n")
            with patch.object(run, "code_hashes", return_value=code):
                with self.assertRaisesRegex(ValueError, "does not preserve"):
                    run.evaluate(out, Path("unused"), None, None, resume_report=True)

    def test_resume_never_overwrites_completed_results(self):
        with tempfile.TemporaryDirectory() as folder:
            out, code = self.fixture(folder)
            (out / "evaluation_started.json").write_text("{}")
            completed = out / "results.json"
            completed.write_text('{"status":"completed-fixture"}')
            original = completed.read_bytes()
            with patch.object(run, "code_hashes", return_value=code):
                with self.assertRaisesRegex(ValueError, "Only an interrupted report"):
                    run.evaluate(out, Path("unused"), None, None, resume_report=True)
            self.assertEqual(completed.read_bytes(), original)

    def test_resume_rejects_incomplete_saved_prediction_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            out, code = self.fixture(folder)
            artifact = out / "model_fixture.joblib"
            artifact.write_bytes(b"artificial artifact for hash check only")
            model_lock = json.loads((out / "model_lock.json").read_text())
            model_lock["artifacts"] = {"17": {"path": artifact.name, "sha256": run.sha(artifact)}}
            run.save(out / "model_lock.json", model_lock)
            (out / "evaluation_started.json").write_text("{}")
            saved = out / "holdout_predictions.jsonl"
            saved.write_text(json.dumps({"seed": "17", "request_id": "wrong-fixture-id"}) + "\n")
            repair = json.loads((out / "reporting_repair.json").read_text())
            repair["saved_predictions_sha256"] = run.sha(saved)
            run.save(out / "reporting_repair.json", repair)
            fake_model = type("FixtureModel", (), {"classes_": np.array(["normal", "sqli"])})()
            with patch.object(run, "code_hashes", return_value=code), \
                    patch.object(run.joblib, "load", return_value=fake_model):
                with self.assertRaisesRegex(ValueError, "cover every frozen input"):
                    run.evaluate(out, Path("unused"), None, None, resume_report=True)

    def test_evaluation_bootstrap_callbacks_align_unequal_cluster_draws(self):
        # Resampling a group of size two twice produces four rows from three
        # original rows. Scores and labels must both use those same indices.
        with tempfile.TemporaryDirectory() as folder:
            out, code = self.fixture(folder)
            data = Path(folder) / "data"
            labels = ["normal", "sqli", "xss"]
            inputs = [{"request_id": f"fixture-{index}", "method": "GET", "url": f"/fixture/{index}",
                       "body": "", "split_component_id": "a" if index < 2 else "b"}
                      for index in range(3)]
            def jsonl(path, records):
                path.write_text("".join(json.dumps(row) + "\n" for row in records))
            jsonl(data / "holdout_inputs.jsonl", inputs)
            jsonl(data / "holdout_labels.jsonl", [{"request_id": row["request_id"], "label": label}
                                                   for row, label in zip(inputs, labels)])
            jsonl(data / "fit.jsonl", [{**row, "label": label} for row, label in zip(inputs, labels)])
            lab = Path(folder) / "lab.jsonl"
            jsonl(lab, [{**inputs[0], "generator_intent": "normal", "app": "fixture-app"}])
            data_lock = json.loads((out / "data_lock.json").read_text())
            data_lock["file_sha256"]["holdout_inputs.jsonl"] = run.sha(data / "holdout_inputs.jsonl")
            run.save(out / "data_lock.json", data_lock)
            classes = np.array(["command_injection", "normal", "path_traversal", "sqli", "xss"])
            probability = np.array([[.025, .9, .025, .025, .025],
                                    [.05, .8, .05, .05, .05], [.075, .7, .075, .075, .075]])
            heads = ("strong", "deterministic", "bayesian")
            saved_rows = [{"seed": "17", "request_id": row["request_id"], "class_order": classes.tolist(),
                           "probability": {name: probability[index].tolist() for name in heads},
                           "mutual_information": (index + 1) * .01}
                          for index, row in enumerate(inputs)]
            jsonl(out / "holdout_predictions.jsonl", saved_rows)
            artifact = out / "model_fixture.joblib"
            artifact.write_bytes(b"not a fitted model; mocked loader only")
            lock = json.loads((out / "model_lock.json").read_text())
            lock["data_lock_sha256"] = run.sha(out / "data_lock.json")
            lock["artifacts"] = {"17": {"path": artifact.name, "sha256": run.sha(artifact)}}
            run.save(out / "model_lock.json", lock)
            repair = json.loads((out / "reporting_repair.json").read_text())
            repair["saved_predictions_sha256"] = run.sha(out / "holdout_predictions.jsonl")
            run.save(out / "reporting_repair.json", repair)
            (out / "evaluation_started.json").write_text("{}")
            fake_model = type("FixtureModel", (), {
                "classes_": classes,
                "predict": lambda self, rows: ({name: probability[:len(rows)] for name in heads},
                                               np.zeros(len(rows)))})()
            called = []
            def bootstrap(group, left, right, metric):
                self.assertEqual(len(group), 3)
                indices = np.array([0, 1, 0, 1])
                # These are the actual callbacks in evaluate(), not copies of
                # their implementation; the earlier full-score bug fails here.
                point = float(metric(indices, right) - metric(indices, left))
                self.assertTrue(np.isfinite(point))
                called.append(point)
                return {"delta_right_minus_left": point, "fixture_only": True}
            with patch.object(run, "code_hashes", return_value=code), \
                    patch.object(run.joblib, "load", return_value=fake_model), \
                    patch.object(control, "evaluate_source_controls", return_value={}), \
                    patch.object(run, "summarized_metrics", return_value={"bayesian": {"raw": {"macro_f1": .5}}}), \
                    patch.object(run, "paired_cluster_bootstrap", side_effect=bootstrap):
                run.evaluate(out, lab, None, None, resume_report=True)
            self.assertEqual(len(called), 3)
            self.assertTrue((out / "results.json").exists())


if __name__ == "__main__":
    unittest.main()
