"""Three models on one fit-only HTTP representation, with a matched MAP pair.

This module is preparation, not a published experiment. It never loads historical
v1 data. The prospective runner requires independently reviewed, frozen roles.
"""
from __future__ import annotations

from time import perf_counter_ns
import json

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.preprocessing import Normalizer

from .bayesian_softmax import MatchedSoftmax
from .measures import (calibration_threshold, fit_temperature, novelty_metrics, probability_metrics,
                       referral_metrics, temperature_scale)


CLASSES = ("normal", "sqli", "xss", "command_injection", "path_traversal")


def request_text(row: dict) -> str:
    """Only request-time fields; provenance/annotation are never concatenated."""
    method, url, body = row["method"], row["url"], row["body"]
    if not all(isinstance(value, str) for value in (method, url, body)):
        raise ValueError("method, url and body must be strings")
    if not method or len(method) > 32 or not method.isascii() or not method.isalpha():
        raise ValueError("method must be an ASCII alphabetic HTTP token")
    if not url.startswith("/") or "\r" in url or "\n" in url or len(url) > 65536:
        raise ValueError("url must be a bounded origin-form target without CR/LF")
    if len(body.encode("utf-8")) > 1048576:
        raise ValueError("body exceeds the 1 MiB request limit")
    return method.upper() + " " + url + "\n" + body


class SharedFeatures:
    def __init__(self, dimensions: int = 32, seed: int = 42):
        self.dimensions = dimensions
        self.seed = seed
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                         min_df=2, max_features=50000,
                                         sublinear_tf=True, dtype=np.float64)
        self.normalizer = Normalizer()

    def fit_transform(self, rows: list[dict]) -> np.ndarray:
        sparse = self.vectorizer.fit_transform([request_text(row) for row in rows])
        if min(sparse.shape) <= self.dimensions:
            raise ValueError("Fit data cannot support the prespecified projection width")
        self.svd = TruncatedSVD(n_components=self.dimensions, random_state=self.seed)
        return self.normalizer.fit_transform(self.svd.fit_transform(sparse))

    def transform(self, rows: list[dict]) -> np.ndarray:
        sparse = self.vectorizer.transform([request_text(row) for row in rows])
        return self.normalizer.transform(self.svd.transform(sparse))


class Comparison:
    def __init__(self, dimensions: int = 32, seed: int = 42, mc_seed: int = 907,
                 draws: int = 128, referral_budget: float = 0.2):
        self.features = SharedFeatures(dimensions, seed)
        self.seed, self.mc_seed, self.draws = seed, mc_seed, draws
        self.referral_budget = referral_budget

    def fit(self, fit_rows: list[dict], selection_rows: list[dict], calibration_rows: list[dict]) -> "Comparison":
        y_fit = np.array([row["label"] for row in fit_rows])
        y_selection = np.array([row["label"] for row in selection_rows])
        y_cal = np.array([row["label"] for row in calibration_rows])
        expected = set(CLASSES)
        if any(set(labels) != expected for labels in (y_fit, y_selection, y_cal)):
            raise ValueError("All prospective development roles must support the five primary classes")
        x_fit = self.features.fit_transform(fit_rows)
        x_selection = self.features.transform(selection_rows)
        x_cal = self.features.transform(calibration_rows)
        candidates = []
        # Architecture is fixed. The same selected MAP is used for point and Laplace predictions.
        for alpha in (0.1, 1.0, 10.0):
            model = MatchedSoftmax(alpha=alpha, intercept_alpha=alpha).fit(x_fit, y_fit)
            loss = log_loss(y_selection, model.predict_proba(x_selection), labels=model.classes_)
            candidates.append((float(loss), alpha, model))
        selected_loss, self.alpha, self.compact = min(candidates, key=lambda value: value[:2])
        self.classes_ = self.compact.classes_
        strong_candidates = []
        for leaves in (15, 31):
            model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=leaves,
                                                   min_samples_leaf=20, l2_regularization=1.0,
                                                   early_stopping=False, random_state=self.seed)
            model.fit(x_fit, y_fit)
            loss = log_loss(y_selection, model.predict_proba(x_selection), labels=model.classes_)
            strong_candidates.append((float(loss), leaves, model))
        strong_loss, self.leaves, self.strong = min(strong_candidates, key=lambda value: value[:2])
        if not np.array_equal(self.classes_, self.strong.classes_):
            raise ValueError("Model class orders differ")
        stability_bank = self.compact.sample_bank(max(self.draws, 256), self.mc_seed)
        self.bank = stability_bank[:self.draws]
        selection_mc = {count: self.compact.posterior_predict(x_selection, stability_bank[:count])
                        for count in (64, 128, 256)}
        mc_stability = {str(count): {
            "mean_absolute_probability_change_vs_256": float(np.mean(np.abs(
                prediction["probability"] - selection_mc[256]["probability"]))),
            "maximum_absolute_probability_change_vs_256": float(np.max(np.abs(
                prediction["probability"] - selection_mc[256]["probability"]))),
            "mean_absolute_mi_change_vs_256": float(np.mean(np.abs(
                prediction["mutual_information"] - selection_mc[256]["mutual_information"])))
        } for count, prediction in selection_mc.items()}
        raw, mi = self.predict_features(x_cal)
        self.temperatures = {name: fit_temperature(prob, y_cal, self.classes_) for name, prob in raw.items()}
        self.thresholds = {}
        for name, probability in raw.items():
            calibrated = temperature_scale(probability, self.temperatures[name])
            self.thresholds[name + ":max_probability_raw"] = calibration_threshold(
                1 - probability.max(axis=1), self.referral_budget)
            self.thresholds[name + ":max_probability_calibrated"] = calibration_threshold(
                1 - calibrated.max(axis=1), self.referral_budget)
        self.thresholds["bayesian:mutual_information"] = calibration_threshold(mi, self.referral_budget)
        self.selection_ = {
            "compact_map_nll": selected_loss, "compact_prior_precision": self.alpha,
            "strong_nll": strong_loss, "strong_max_leaf_nodes": self.leaves,
            "posterior_draws": self.draws, "mc_seed": self.mc_seed,
            "shared_representation": "fit-only char TF-IDF -> SVD -> L2 normalisation",
            "strong_model": "histogram gradient boosted trees on the SAME compact feature matrix",
            "calibration_temperatures": self.temperatures,
            "referral_thresholds": self.thresholds,
            "compact_fit": self.compact.fit_diagnostics_,
            "selection_mc_stability": mc_stability,
        }
        return self

    def predict_features(self, x: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        posterior = self.compact.posterior_predict(x, self.bank)
        return {"strong": self.strong.predict_proba(x),
                "deterministic": self.compact.predict_proba(x),
                "bayesian": posterior["probability"]}, posterior["mutual_information"]

    def predict(self, rows: list[dict]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        return self.predict_features(self.features.transform(rows))

    def evaluate(self, rows: list[dict], costs: dict | None = None) -> tuple[dict, dict]:
        # Caller controls fresh-test locking. This API alone does not certify untouched data.
        y = np.array([row["label"] for row in rows])
        raw, mi = self.predict(rows)
        report, predictions = {}, {}
        for name, probability in raw.items():
            calibrated = temperature_scale(probability, self.temperatures[name])
            predicted = self.classes_[np.argmax(probability, axis=1)]
            predictions[name] = {"raw": probability, "calibrated": calibrated, "label": predicted}
            report[name] = {"raw": probability_metrics(y, probability, self.classes_),
                            "calibrated": probability_metrics(y, calibrated, self.classes_), "referral": {}}
            for variant, probs in (("raw", probability), ("calibrated", calibrated)):
                score = 1 - probs.max(axis=1)
                key = f"{name}:max_probability_{variant}"
                report[name]["referral"]["max_probability_" + variant] = referral_metrics(
                    y, predicted, score, self.thresholds[key], costs=costs)
        predictions["bayesian"]["mutual_information"] = mi
        report["bayesian"]["referral"]["mutual_information"] = referral_metrics(
            y, predictions["bayesian"]["label"], mi,
            self.thresholds["bayesian:mutual_information"], costs=costs)
        return report, predictions

    def decide_one(self, row: dict, model: str) -> dict:
        """Complete in-process path, excluding network, audit writes and cold start."""
        x = self.features.transform([row])
        mi = None
        if model == "strong":
            raw = self.strong.predict_proba(x)
        elif model == "deterministic":
            raw = self.compact.predict_proba(x)
        elif model == "bayesian":
            posterior = self.compact.posterior_predict(x, self.bank)
            raw, mi = posterior["probability"], float(posterior["mutual_information"][0])
        else:
            raise ValueError("Unknown comparison model")
        probability = temperature_scale(raw, self.temperatures[model])[0]
        uncertainty = mi if model == "bayesian" else float(1 - probability.max())
        key = "bayesian:mutual_information" if model == "bayesian" else model + ":max_probability_calibrated"
        return {"label": str(self.classes_[probability.argmax()]), "probabilities": probability.tolist(),
                "uncertainty": uncertainty, "refer": bool(uncertainty > self.thresholds[key]),
                "blocking_enabled": False}

    def evaluate_novelty(self, known_rows: list[dict], unknown_rows: list[dict]) -> dict:
        """Descriptive API for a separately frozen, observable unknown attack.

        A caller must seal/verify its independent release. The primary run command
        never silently merges unknown attacks into its five-class final labels.
        """
        known_y = np.array([row["label"] for row in known_rows])
        known_raw, known_mi = self.predict(known_rows)
        unknown_raw, unknown_mi = self.predict(unknown_rows)
        report = {}
        for name in known_raw:
            for variant in ("raw", "calibrated"):
                kp, up = known_raw[name], unknown_raw[name]
                if variant == "calibrated":
                    kp = temperature_scale(kp, self.temperatures[name])
                    up = temperature_scale(up, self.temperatures[name])
                key = name + ":max_probability_" + variant
                report[key] = novelty_metrics(known_y, 1 - kp.max(axis=1), 1 - up.max(axis=1),
                                              self.thresholds[key])
        report["bayesian:mutual_information"] = novelty_metrics(
            known_y, known_mi, unknown_mi, self.thresholds["bayesian:mutual_information"])
        report["scope"] = "Only the independently confirmed, observable withheld attack and its verified template/application support; source/generator differences may confound novelty scores."
        return report

    def benchmark(self, rows: list[dict], repeats: int = 3, warmup: int = 10) -> dict:
        if not rows or repeats < 1 or warmup < 0:
            raise ValueError("Benchmark requires rows, positive repeats and nonnegative warmup")
        report = {}
        for model in ("strong", "deterministic", "bayesian"):
            for index in range(warmup):
                self.decide_one(rows[index % len(rows)], model)
            timings = []
            for _ in range(repeats):
                for row in rows:
                    start = perf_counter_ns()
                    # JSON parsing/serialisation are included; disk/network/queue are not.
                    input_json = json.dumps({key: row[key] for key in ("method", "url", "body")})
                    json.dumps(self.decide_one(json.loads(input_json), model))
                    timings.append((perf_counter_ns() - start) / 1e6)
            report[model] = {"count": len(timings), "p50_ms": float(np.quantile(timings, .5)),
                             "p95_ms": float(np.quantile(timings, .95)), "p99_ms": float(np.quantile(timings, .99)),
                             "scope": "in-process JSON, validation, text/vector/projection, prediction, calibration, referral and output JSON; excludes disk audit, network, queuing and cold start"}
        return report
