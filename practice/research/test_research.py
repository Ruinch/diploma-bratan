"""Numerical implementation checks on artificial arrays, NOT web-attack evidence."""
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.optimize import OptimizeResult

from practice.research.bayesian_softmax import (
    MatchedSoftmax, augmented, full_hessian, objective_gradient, prior_vector,
)
from practice.research.measures import paired_cluster_bootstrap, referral_metrics, risk_at_coverage, risk_curve
from practice.research.comparison import CLASSES, Comparison, request_text
from practice.research.release_gate import PROTOCOL, sha256, verify_release


class SoftmaxChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(140)
        self.x = rng.normal(size=(45, 3))
        self.y = np.tile(np.arange(3), 15)
        self.xa = augmented(self.x)
        self.theta = rng.normal(scale=.2, size=12)
        self.weights = rng.uniform(.3, 2, size=45)
        self.prior = prior_vector(3, 3, .7, 1.3)

    def test_gradient_and_hessian_of_identical_weighted_posterior(self):
        args = (self.xa, self.y, self.weights, self.prior, 3)
        _, gradient = objective_gradient(self.theta, *args)
        finite_gradient = approx_derivative(lambda theta: objective_gradient(theta, *args)[0], self.theta)
        finite_hessian = approx_derivative(lambda theta: objective_gradient(theta, *args)[1], self.theta)
        hessian = full_hessian(self.theta, self.xa, self.weights, self.prior, 3)
        np.testing.assert_allclose(gradient, finite_gradient.ravel(), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(hessian, finite_hessian, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(hessian, hessian.T, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(hessian)[0], 0)

    def test_matched_zero_covariance_and_batch_independence(self):
        model = MatchedSoftmax(.7, 1.3).fit(self.x, self.y)
        zero_bank = model.sample_bank(16, 12, covariance_scale=0)
        posterior = model.posterior_predict(self.x, zero_bank)
        np.testing.assert_allclose(posterior["probability"], model.predict_proba(self.x), atol=1e-15)
        np.testing.assert_allclose(posterior["mutual_information"], 0, atol=1e-14)
        bank = model.sample_bank(128, 91)
        full = model.posterior_predict(self.x, bank)
        parts = model.posterior_predict(self.x, bank, chunk_size=1)
        np.testing.assert_allclose(full["probability"], parts["probability"], atol=1e-15)
        self.assertTrue(np.all(full["mutual_information"] >= 0))
        self.assertTrue(np.all(full["mutual_information"] <= full["predictive_entropy"] + 1e-12))

    def test_sample_covariance_matches_inverse_full_hessian(self):
        model = MatchedSoftmax(.7, 1.3).fit(self.x, self.y)
        bank = model.sample_bank(40000, 202)
        observed = np.cov(bank.reshape(len(bank), -1), rowvar=False)
        expected = np.linalg.inv(model.precision_)
        np.testing.assert_allclose(observed, expected, atol=.009, rtol=.08)

    def test_weighted_likelihood_is_explicit_and_invalid_prior_rejected(self):
        model = MatchedSoftmax().fit(self.x, self.y, self.weights)
        self.assertEqual(model.fit_diagnostics_["likelihood"], "generalized_power_likelihood")
        with self.assertRaises(ValueError):
            MatchedSoftmax(intercept_alpha=0).fit(self.x, self.y)

    def test_relative_objective_stop_is_polished_without_relaxing_gradient_gate(self):
        reference = MatchedSoftmax(.7, 1.3).fit(self.x, self.y)
        theta = reference.weights_.ravel().copy()
        theta[0] += 2e-4
        args = (self.xa, self.y, np.ones(len(self.y)), reference.prior_, 3)
        before_objective, before_gradient = objective_gradient(theta, *args)
        self.assertGreater(np.max(np.abs(before_gradient)), 1e-4)
        stop = OptimizeResult(x=theta, fun=before_objective, jac=before_gradient,
                              nit=35, success=True,
                              message="CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH")
        with patch("practice.research.bayesian_softmax.minimize", return_value=stop):
            polished = MatchedSoftmax(.7, 1.3).fit(self.x, self.y)
        final = polished.weights_.ravel()
        objective, gradient = objective_gradient(final, *args)
        self.assertLessEqual(np.max(np.abs(gradient)), 1e-4)
        self.assertLessEqual(objective, before_objective + 1e-12)
        self.assertGreater(polished.fit_diagnostics_["newton_refinements"], 0)
        self.assertGreater(polished.fit_diagnostics_["lbfgs_gradient_inf_norm"], 1e-4)
        self.assertEqual(polished.fit_diagnostics_["objective"], objective)
        finite_hessian = approx_derivative(lambda value: objective_gradient(value, *args)[1], final)
        np.testing.assert_allclose(polished.precision_, finite_hessian, rtol=1e-6, atol=1e-7)
        # Hitting an unsuccessful iteration/line-search limit is still a hard
        # failure; Newton polish is not a way to disguise failed optimisation.
        stop.success = False
        stop.message = "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"
        with patch("practice.research.bayesian_softmax.minimize", return_value=stop):
            with self.assertRaisesRegex(RuntimeError, "MAP failed convergence"):
                MatchedSoftmax(.7, 1.3).fit(self.x, self.y)


class MeasureChecks(unittest.TestCase):
    def test_equal_scores_do_not_rank_by_file_order(self):
        error = np.array([1, 1, 0, 0])
        _, first = risk_curve(error, np.ones(4))
        _, reverse = risk_curve(error[::-1], np.ones(4))
        np.testing.assert_allclose(first, .5)
        np.testing.assert_allclose(first, reverse)

    def test_fixed_coverage_ties_and_fractional_boundary(self):
        error = np.array([1, 1, 0, 0])
        for coverage in (.1, .3, .8, 1.0):
            self.assertAlmostEqual(risk_at_coverage(error, np.ones(4), coverage), .5)
            self.assertAlmostEqual(risk_at_coverage(error[::-1], np.ones(4), coverage), .5)
        # Coverage=.375 expects 1.5 accepted requests: the first is correct,
        # the erroneous second is included with probability .5, giving .5/1.5.
        self.assertAlmostEqual(risk_at_coverage(np.array([0, 1, 0, 1]), np.arange(4), .375), 1 / 3)
        y = np.array(["normal"] * 4)
        pred = np.array(["xss", "xss", "normal", "normal"])
        report = referral_metrics(y, pred, np.ones(4), 1.0)
        self.assertEqual([point["coverage"] for point in report["risk_coverage"]["points"]],
                         [index / 10 for index in range(1, 11)])
        np.testing.assert_allclose([point["expected_accepted_error_rate"] for point in report["risk_coverage"]["points"]], .5)

    def test_referral_is_not_reported_as_human_correction(self):
        y = np.array(["normal", "sqli", "xss", "normal"])
        pred = np.array(["xss", "normal", "normal", "normal"])
        result = referral_metrics(y, pred, np.array([.1, .9, .2, .1]), .5,
                                  costs={"missed_attack": 100, "false_alarm": 10,
                                         "wrong_attack_type": 2, "review": 1})
        self.assertEqual(result["automatic_attack_misses"], 1)
        self.assertEqual(result["referral_count"], 1)
        self.assertFalse(result["human_outcomes_measured"])
        self.assertEqual(result["assumed_cost_per_request"], 111 / 4)

    def test_bootstrap_identical_predictions_is_zero(self):
        score = np.arange(6, dtype=float)
        result = paired_cluster_bootstrap(np.array(["a", "a", "b", "b", "c", "c"]),
                                          score, score,
                                          lambda ids, values: values[ids].mean(), draws=100)
        self.assertEqual(result["percentile_95_ci"], [0.0, 0.0])
        self.assertTrue(result["exploratory_few_groups"])
        error = np.array([0, 1, 0, 1, 1, 0])
        tied_score = np.array([0, 0, 1, 1, 2, 2])
        curve_difference = paired_cluster_bootstrap(
            np.array(["a", "a", "b", "b", "c", "c"]), tied_score, tied_score,
            lambda ids, values: risk_at_coverage(error[ids], values[ids], .8), draws=100)
        self.assertEqual(curve_difference["delta_right_minus_left"], 0.0)
        self.assertEqual(curve_difference["percentile_95_ci"], [0.0, 0.0])


class PipelineChecks(unittest.TestCase):
    def test_matched_http_pipeline_on_developer_fixture(self):
        # Deliberately artificial tokens; these are not attack payloads or a dataset.
        tokens = ["alpha", "bravo", "charlie", "delta", "echo"]
        def fixture(count, start):
            return [{"method": "POST", "url": "/fixture", "body": tokens[label] * 4 + str(i),
                     "label": target, "source_tag": "must never become a feature"}
                    for label, target in enumerate(CLASSES) for i in range(start, start + count)]
        fit, selection, cal = fixture(45, 0), fixture(12, 100), fixture(12, 200)
        comparison = Comparison(dimensions=4, draws=16).fit(fit, selection, cal)
        report, predictions = comparison.evaluate(cal)
        self.assertEqual(set(report), {"strong", "deterministic", "bayesian"})
        self.assertEqual(predictions["bayesian"]["raw"].shape, (60, 5))
        self.assertEqual(report["bayesian"]["raw"]["class_order"], comparison.classes_.tolist())
        x = comparison.features.transform(cal)
        zero_bank = comparison.compact.sample_bank(16, covariance_scale=0)
        np.testing.assert_allclose(comparison.compact.posterior_predict(x, zero_bank)["probability"],
                                   predictions["deterministic"]["raw"], atol=1e-15)
        decision = comparison.decide_one(cal[0], "bayesian")
        self.assertFalse(decision["blocking_enabled"])
        changed = dict(cal[0], label="anything", response="secret", application_id="forbidden")
        self.assertEqual(request_text(cal[0]), request_text(changed))


class ReleaseGateChecks(unittest.TestCase):
    def test_not_ready_template_cannot_start_fit(self):
        with self.assertRaisesRegex(ValueError, "Release is not ready"):
            verify_release(PROTOCOL.parent / "release.template.json")

    def test_review_leakage_and_historical_final_are_blocked(self):
        # Recorded fake reviewer ids are a test of consistency only, not human review.
        with tempfile.TemporaryDirectory(prefix="bayes_gate_fixture_") as directory:
            base = Path(directory)
            roles = {}
            all_rows = {}
            for role_index, role in enumerate(("fit", "selection", "calibration", "final_inputs")):
                rows = []
                if role == "final_inputs":
                    rows = [{"request_id": f"final-fixture-{index}", "method": "GET", "url": f"/fixture/final/{index}", "body": "",
                             "source_id": "fresh-fixture", "application_id": "app3", "split_component_id": f"final-component-{index}",
                             "template_lineage_id": f"final-lineage-{index}", "collection_session_id": f"final-session-{index}"}
                            for index in range(2)]
                else:
                    for label in CLASSES:
                        count = 400 if role == "fit" and label == "normal" else 50
                        for index in range(count):
                            rows.append({"request_id": f"{role}-{label}-{index}", "method": "GET",
                                         "url": f"/fixture/{role}/{label}/{index}", "body": "",
                                         "label": label, "source_id": "development-fixture", "application_id": f"app{role_index}",
                                         "split_component_id": f"{role}-{label}-component-{index % 3}",
                                         "template_lineage_id": f"{role}-{label}-lineage-{index % 3}",
                                         "collection_session_id": role + "-session", "review_status": "two_human_agree",
                                         "reviewer_ids": ["fixture_a", "fixture_b"], "label_evidence": "Artificial developer fixture only"})
                all_rows[role] = rows
                file = base / (role + ".jsonl")
                file.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                roles[role] = {"path": file.name, "sha256": sha256(file)}
            evidence = base / "audit.json"
            evidence.write_text('{"status":"developer_fixture_not_review_evidence"}', encoding="utf-8")
            manifest = {"status": "ready_for_research_fit", "protocol_sha256": sha256(PROTOCOL),
                        "permissions_documented": True, "two_human_reviews_complete": True,
                        "final_labels_sealed_before_fit": True, "sealed_final_labels_sha256": "a" * 64,
                        "close_template_audit": {"reviewer_id": "fixture", "completed_at": "fixture",
                                                 "evidence": {"path": evidence.name, "sha256": sha256(evidence)}},
                        "applications": [{"application_id": f"app{i}", "name": "fixture", "version": "fixture",
                                          "collection_process_id": f"process{i % 2}", "provenance": "fixture", "fresh_final": i == 3}
                                         for i in range(4)],
                        "sources": [{"source_id": sid, "permissions_documented": True, "permission_evidence": "fixture",
                                     "historical_opened": False, "fresh_after_preregistration": True}
                                    for sid in ("development-fixture", "fresh-fixture")], "roles": roles}
            file = base / "release.json"
            def save_role(role):
                data_file = base / roles[role]["path"]
                data_file.write_text("".join(json.dumps(row) + "\n" for row in all_rows[role]), encoding="utf-8")
                roles[role]["sha256"] = sha256(data_file)
                file.write_text(json.dumps(manifest), encoding="utf-8")
            file.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(verify_release(file)[2]["status"], "recorded_release_checks_pass")
            all_rows["fit"][0]["reviewer_ids"] = ["fixture_a", "fixture_a"]
            save_role("fit")
            with self.assertRaisesRegex(ValueError, "Two distinct"):
                verify_release(file)
            all_rows["fit"][0]["reviewer_ids"] = ["fixture_a", " fixture_a "]
            save_role("fit")
            with self.assertRaisesRegex(ValueError, "Two distinct"):
                verify_release(file)
            all_rows["fit"][0]["reviewer_ids"] = ["fixture_a", "fixture_b"]
            save_role("fit")
            all_rows["fit"][0]["review_status"] = "adjudicated"
            all_rows["fit"][0]["adjudicator_id"] = " fixture_a "
            save_role("fit")
            with self.assertRaisesRegex(ValueError, "distinct third"):
                verify_release(file)
            all_rows["fit"][0]["review_status"] = "two_human_agree"
            del all_rows["fit"][0]["adjudicator_id"]
            save_role("fit")
            original_component = all_rows["final_inputs"][1]["split_component_id"]
            all_rows["final_inputs"][1]["split_component_id"] = all_rows["final_inputs"][0]["split_component_id"]
            save_role("final_inputs")
            with self.assertRaisesRegex(ValueError, "at least two independent components"):
                verify_release(file)
            all_rows["final_inputs"][1]["split_component_id"] = original_component
            save_role("final_inputs")
            original = all_rows["selection"][0]["template_lineage_id"]
            all_rows["selection"][0]["template_lineage_id"] = all_rows["fit"][0]["template_lineage_id"]
            save_role("selection")
            with self.assertRaisesRegex(ValueError, "Cross-role leakage"):
                verify_release(file)
            all_rows["selection"][0]["template_lineage_id"] = original
            save_role("selection")
            manifest["sources"][1]["historical_opened"] = True
            file.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Opened/historical"):
                verify_release(file)


if __name__ == "__main__":
    unittest.main()
