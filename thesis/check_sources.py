"""Read-only thesis checks against published aggregate JSON reports.

Never opens individual final/holdout records, predictions, or human journals.
This does not compile LaTeX or verify page layout.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
EVIDENCE = PROJECT / "practice/parallel_20261022_v2/06_thesis/evidence_map.json"
NEW_EVIDENCE = PROJECT / "practice/next_20261023/06_thesis/evidence_map.json"
SEEDS = ("17", "42", "73")
CLASSES = ("normal", "sqli", "xss", "command_injection", "path_traversal")
SCIENTIFIC_REVISION = ROOT / "revision_20261023_scientific"
SCIENTIFIC_TABLES = {"tab:operational_taxonomy", "tab:scientific_related_work",
                     "tab:ex5_secondary_augrc", "tab:p1_evidence"}


def read(relative: str) -> dict:
    return json.loads((PROJECT / relative).read_text(encoding="utf-8"))


def frozen_hashes(evidence: dict) -> None:
    for relative, expected in evidence["aggregate_files"].items():
        actual = hashlib.sha256((PROJECT / relative).read_bytes()).hexdigest()
        assert actual == expected, (relative, actual, expected)


def structure(name: str, source: str, evidence: dict) -> None:
    clean = re.sub(r"(?<!\\)%[^\n]*", "", source)
    assert source.count(r"\begin{document}") == source.count(r"\end{document}") == 1, name
    assert source.count(r"\begin{filecontents*}") == source.count(r"\end{filecontents*}") == 1, name
    assert r"\appendix" in source and r"\begin{tikzpicture}" in source, name
    assert "INSERT_" not in source and "EMPIRICAL_BODY" not in source, name
    stack: list[str] = []
    for action, environment in re.findall(r"\\(begin|end)\{([^}]+)\}", clean):
        if action == "begin":
            stack.append(environment)
        else:
            assert stack and stack.pop() == environment, (name, environment)
    assert not stack, (name, stack)
    unescaped = re.sub(r"\\[{}]", "", clean)
    assert unescaped.count("{") == unescaped.count("}"), name
    bibliography = re.findall(r"@\w+\{([^,]+),", clean)
    references = set(bibliography)
    assert len(bibliography) == len(references) and len(references) >= 29, name
    citations = {key.strip() for group in re.findall(r"\\cite(?:p|t)?(?:\[[^\]]*\])*\{([^}]+)\}", clean)
                 for key in group.split(",")}
    assert citations <= references, (name, sorted(citations - references))
    for key, url in evidence["primary_methods"].items():
        assert key in citations and url in source, (name, key)
    labels = re.findall(r"\\label\{([^}]+)\}", clean)
    assert len(labels) == len(set(labels)), (name, "duplicate labels")
    linked = set(re.findall(r"\\(?:ref|pageref|eqref)\{([^}]+)\}", clean))
    assert linked <= set(labels), (name, sorted(linked - set(labels)))
    for token in ("HP1", "M6", "EX5", "P1", "SVD32", "128", "17/42/73"):
        assert token in source, (name, token)
    for class_name in CLASSES:
        assert class_name.replace("_", r"\_") in source, (name, class_name)
    for item in ("SR-BH2020", "ModSec-WP", "HttpParamsDataset", "ATRDF", "laplace-torch"):
        assert item in source, (name, item)
    for item in evidence["source_data"].values():
        assert item["sha256"] in source, (name, item["reference"])
    abstract_heading = "Аннотация" if name.endswith("ru.tex") else "Abstract"
    abstract = re.search(rf"\\section\*\{{{abstract_heading}\}}(.*?)(?=\\clearpage)", source, re.S)
    assert abstract is not None, name
    abstract_text = abstract.group(1).replace(r"\,", "").replace(",", "")
    for count in (25425, 12570, 5270, 3665, 3920):
        assert str(count) in abstract_text, (name, "abstract count", count)
    decimal = "," if name.endswith("ru.tex") else "."
    for value in (0.8588, 0.9111, 0.7950, 0.8320, 0.7956, 0.8251,
                  0.0588, 0.0289, 0.0652, 0.0327, 0.0555, 0.0323):
        assert f"{value:.4f}".replace(".", decimal) in abstract.group(1), (name, "abstract value", value)
    if name.endswith("ru.tex"):
        assert "вариацион" in source and "не реализована" in source
    else:
        assert "variational" in source and "not implemented" in source


def block(source: str, environment: str, label: str) -> str:
    chunks = re.findall(rf"\\begin\{{{environment}\}}.*?\\end\{{{environment}\}}", source, re.S)
    matches = [chunk for chunk in chunks if rf"\label{{{label}}}" in chunk]
    assert len(matches) == 1, (environment, label, len(matches))
    return matches[0]


NUMBER = re.compile(r"[-+]?(?:\d+[.,]\d+|\.\d+|\d+)")


def row(table: str, label: str) -> list[str]:
    label = label.replace(r"\_", "_")
    for line in table.splitlines():
        cells = line.split("&")
        if len(cells) >= 2 and cells[0].replace(r"\_", "_").strip() == label:
            return cells[1:]
    raise AssertionError(("missing table row", label))


def check_row(table: str, label: str, expected: list[float | int],
              decimals: list[int | None]) -> None:
    cells = row(table, label)
    assert len(cells) >= len(expected), (label, cells)
    for index, (target, precision) in enumerate(zip(expected, decimals, strict=True)):
        match = NUMBER.search(cells[index].replace(r"\,", ""))
        assert match, (label, index)
        raw = match.group()
        actual = int(raw.replace(",", "")) if precision is None else float(raw.replace(",", "."))
        if precision is None:
            assert actual == target, (label, index, actual, target)
        else:
            assert abs(actual - target) <= 0.5 * 10 ** (-precision) + 1e-11, (
                label, index, actual, target)


def plot(source: str, label: str, series: list[list[float]]) -> None:
    figure = block(source, "figure", label)
    arrays = re.findall(r"\\addplot[^\n]*coordinates\s*\{([^}]+)\}", figure)
    assert len(arrays) == len(series), (label, len(arrays))
    for data, values in zip(arrays, series, strict=True):
        points = re.findall(r"\((\d+),([0-9.]+)\)", data)
        assert len(points) == len(SEEDS), (label, points)
        for (actual_seed, actual_value), seed, value in zip(points, SEEDS, values, strict=True):
            assert actual_seed == seed
            assert abs(float(actual_value) - value) <= 0.5e-4 + 1e-11, (
                label, seed, actual_value, value)


def current_tables(source: str, language: str, prep: dict, results: dict,
                   explanation: dict, numerical: dict, historical: dict,
                   atrdf: dict) -> None:
    support = block(source, "table", "tab:ex5_support")
    roles = ("fit", "selection", "calibration", "diagnostic_holdout")
    for class_name in CLASSES:
        counts = [prep["role_support"][role][class_name] for role in roles]
        counts.append(prep["selected_counts"][class_name])
        check_row(support, class_name, counts, [None] * 5)
    totals = [sum(prep["role_support"][role].values()) for role in roles]
    totals.append(sum(prep["selected_counts"].values()))
    check_row(support, "Всего" if language == "ru" else "Total", totals, [None] * 5)

    models = block(source, "table", "tab:ex5_models")
    mi = block(source, "table", "tab:ex5_mi")
    calibration = block(source, "table", "tab:ex5_calibration")
    model_series: list[list[float]] = [[], [], []]
    mi_series: list[list[float]] = [[], []]
    for seed in SEEDS:
        model_values = [results["seed_results"][seed]["models"][key]["raw"]["macro_f1"]
                        for key in ("strong", "deterministic", "bayesian")]
        check_row(models, seed, model_values, [4] * 3)
        for series, value in zip(model_series, model_values, strict=True):
            series.append(value)
        values = explanation["roles"][seed]["selection"]["equal_coverage_0_8"]
        mi_values = [values["mi_risk"], values["one_minus_max_probability_risk"],
                     values["mi_minus_max_risk"]]
        check_row(mi, seed, mi_values, [4] * 3)
        for series, value in zip(mi_series, mi_values[:2], strict=True):
            series.append(value)
        check = numerical["calibration_external"][seed]
        assert check["status"] == "pass" and check["n"] == 3665
        check_row(calibration, seed, [check["ece_native"], check["brier_native_sum"]], [4, 4])
    assert numerical["status"] == "pass" and numerical["laplace_reference"]["status"] == "pass"
    assert explanation["status"] == "pass" and not explanation["failures"]
    plot(source, "fig:ex5_models", model_series)
    plot(source, "fig:ex5_mi", mi_series)
    old_table = block(source, "table", "tab:m6_models")
    names = (["Полный TF--IDF", "Компактная SVD64", "Диагональный Лаплас"]
             if language == "ru" else ["Full TF--IDF", "Compact SVD64", "Diagonal Laplace"])
    for label, key in zip(names, ("tfidf_logistic", "compact_deterministic", "compact_laplace"), strict=True):
        check_row(old_table, label, [historical["models"][key]["raw"]["macro_f1"]], [4])
    assert historical["test_count"] == 1198
    assert atrdf["audit"]["matched_unique_count"] == 72749
    history_text = source.split(r"\section{Исторический шестиклассовый этап M6}" if language == "ru"
                                else r"\section{Historical Six-Class Stage M6}", 1)[1].split(
                                    r"\section{Пилот на HttpParamsDataset}" if language == "ru"
                                    else r"\section{HttpParamsDataset pilot}", 1)[0]
    for model in ("compact_deterministic", "compact_laplace"):
        value = atrdf["matched_external_test"][model]["unique"]["macro_f1_on_four_mapped_labels"]
        expected = f"{value:.4f}".replace(".", "," if language == "ru" else ".")
        assert expected in history_text, (language, model, expected)


def pilot_tables(source: str, language: str, pilot: dict) -> None:
    labels = ({"classes": "tab:ruclasses", "models": "tab:ruresults",
               "referral": "tab:rureferral", "timing": "tab:rulatency"}
              if language == "ru" else
              {"classes": "tab:classdist", "models": "tab:measuredmodels",
               "referral": "tab:referral", "timing": "tab:latency"})
    tables = {key: block(source, "table", value) for key, value in labels.items()}
    class_names = ({"norm": "Норма", "sqli": "SQL-инъекция", "xss": "XSS",
                    "cmdi": "Инъекция команд", "path-traversal": "Обход каталогов"}
                   if language == "ru" else
                   {"norm": "Benign", "sqli": "SQL injection", "xss": "XSS",
                    "cmdi": "Command injection", "path-traversal": "Path traversal"})
    for key, name in class_names.items():
        counts = [pilot["data"]["class_counts"][key]]
        counts += [pilot["data"]["split_counts"][role][key]
                   for role in ("train", "validation", "calibration", "test")]
        check_row(tables["classes"], name, counts, [None] * 5)
    model_names = (["Полный TF--IDF", "Компактная детерм.",
                    "Компактная Лаплас", "Бутстрэп-ансамбль"]
                   if language == "ru" else
                   ["Full TF--IDF logistic", "Compact deterministic",
                    "Compact Laplace head", "Three-head bootstrap"])
    keys = ("tfidf_logistic", "deterministic_head", "laplace_head", "bootstrap_ensemble")
    for name, key in zip(model_names, keys, strict=True):
        metrics = pilot["models"][key]["test"]
        values = [metrics[field] for field in
                  ("accuracy", "macro_f1", "nll", "brier", "ece10", "benign_false_positive_rate")]
        check_row(tables["models"], name, values, [4] * 6)
    names = (["Полный TF--IDF, энтропия", "Компактная детерм., энтропия",
              "Компактная Лаплас, энтропия", "Компактная Лаплас, расхождение",
              "Бутстрэп-ансамбль, энтропия"]
             if language == "ru" else
             ["Full TF--IDF, entropy", "Compact deterministic, entropy",
              "Compact Laplace, entropy", "Compact Laplace, disagreement",
              "Three-head bootstrap, entropy"])
    choices = (("tfidf_logistic", "entropy_referral"),
               ("deterministic_head", "entropy_referral"),
               ("laplace_head", "entropy_referral"),
               ("laplace_head", "disagreement_referral"),
               ("bootstrap_ensemble", "entropy_referral"))
    for name, (model, score) in zip(names, choices, strict=True):
        metrics = pilot["models"][model][score]
        check_row(tables["referral"], name,
                  [metrics["test_coverage"], metrics["accepted_error_rate"], metrics["referred_count"]],
                  [4, 5, None])
    for draws, metrics in pilot["bayesian_sample_count"].items():
        check_row(tables["timing"], draws, [metrics["median_ms_per_payload"]], [5])


def metadata(source: str, language: str, evidence: dict, new_evidence: dict) -> None:
    aliases = ({"tab:pilot_classes": "tab:ruclasses", "tab:pilot_models": "tab:ruresults",
                "tab:pilot_referral": "tab:rureferral", "tab:pilot_timing": "tab:rulatency"}
               if language == "ru" else
               {"tab:pilot_classes": "tab:classdist", "tab:pilot_models": "tab:measuredmodels",
                "tab:pilot_referral": "tab:referral", "tab:pilot_timing": "tab:latency"})
    all_tables = {**evidence["tables"], **new_evidence["tables"]}
    for logical in all_tables:
        label = aliases.get(logical, logical)
        table = block(source, "table", label)
        assert r"\caption{" in table and r"\label{" in table, label
        if logical not in {"tab:method_trace", "tab:stages"}:
            assert "seed" in table.lower() and "json" in table, label
    actual = set(re.findall(r"\\label\{(tab:[^}]+)\}", source))
    expected = {aliases.get(item, item) for item in all_tables} | SCIENTIFIC_TABLES
    assert actual == expected, (language, sorted(actual ^ expected))
    all_figures = {**evidence["figures"], **new_evidence["figures"]}
    for label in all_figures:
        figure = block(source, "figure", label)
        assert "seed" in figure.lower() and "EX5" in figure, label
    assert set(re.findall(r"\\label\{(fig:[^}]+)\}", source)) == set(all_figures)


def sensitivity_and_latency(source: str, language: str, new_evidence: dict,
                            plan: dict, metrics: dict, classwise: dict,
                            verification: dict, timing: dict, curves: dict) -> None:
    assert metrics["status"] == "complete" and verification["status"] == "pass"
    fixed = plan["fixed_experiment"]
    assert fixed["model_seed"] == 17 and fixed["mc_seed"] == 907 and fixed["draws"] == 128
    assert fixed["detector_fields"] == ["method", "url", "body"]
    assert fixed["new_fit_limit"] == 3 and fixed["no_new_model_promotion"]
    assert verification["checks"]["all_four_saved_models_match_fit_only_objective_and_hessian"]
    assert metrics["roles_used"] == ["fit", "selection", "calibration"]
    sensitivity = block(source, "table", "tab:ex5_sensitivity")
    names = ["SVD32 / 0,1", "SVD64 / 0,1", "SVD32 / 0,01", "SVD32 / 1"] if language == "ru" else [
        "SVD32 / 0.1", "SVD64 / 0.1", "SVD32 / 0.01", "SVD32 / 1"]
    variants = [item["id"] for item in fixed["variants_in_fixed_order"]]
    assert list(metrics["variants"]) == variants
    for label, key in zip(names, variants, strict=True):
        variant = metrics["variants"][key]
        selection = variant["roles"]["selection"]
        assert selection["count"] == 5270 and variant["roles"]["calibration"]["count"] == 3665
        scores = selection["uncertainty_comparison"]["scores"]
        mi = scores["mutual_information"]
        maximum = scores["one_minus_max_probability"]
        assert mi["risk_at_0_8_tie_aware"] > maximum["risk_at_0_8_tie_aware"]
        assert mi["aurc_tie_aware"] > maximum["aurc_tie_aware"]
        values = [selection["heads"]["bayesian"]["raw"]["macro_f1"],
                  mi["risk_at_0_8_tie_aware"], maximum["risk_at_0_8_tie_aware"],
                  mi["aurc_tie_aware"], maximum["aurc_tie_aware"]]
        check_row(sensitivity, label, values, [4] * 5)
    assert metrics["variants"][variants[0]]["roles"]["selection"]["uncertainty_comparison"]["scores"]["mutual_information"]["actual_referral_count"] == 1064
    assert metrics["variants"][variants[1]]["roles"]["selection"]["uncertainty_comparison"]["scores"]["mutual_information"]["actual_referral_count"] == 1986

    for key in variants[:2]:
        bins_by_class = classwise["variants"][key]["roles"]["selection"]["bayesian"]["raw"]
        for class_name in CLASSES:
            item = bins_by_class[class_name]
            assert len(item["bins"]) == 10
            assert sum(entry["count"] for entry in item["bins"]) == 5270
            assert sum(entry["positive_count"] for entry in item["bins"]) == item["support"]
            if class_name == "xss":
                assert item["support"] == 2
    normalized = source.replace(r"\,", "").replace(",", "")
    for class_name, support in (("normal", 1212), ("SQLi", 2099), ("XSS", 2),
                                ("CMDi", 415), ("traversal", 1542)):
        assert f"{class_name} {support}" in normalized, (language, class_name, support)
    assert "seven" in source.lower() or "семь" in source.lower() or "семью" in source.lower()

    for label, info in new_evidence["figure_files"].items():
        figure = block(source, "figure", label)
        assert info["sha256"] in figure, label
        assert Path(info["thesis_copy"]).name in figure, label
        for relative in (info["published"], info["thesis_copy"]):
            actual = hashlib.sha256((PROJECT / relative).read_bytes()).hexdigest()
            assert actual == info["sha256"], (relative, actual)

    reliability_info = new_evidence["inline_figures"]["fig:ex5_sensitivity_reliability"]
    reliability_figure = block(source, "figure", "fig:ex5_sensitivity_reliability")
    assert reliability_info["sha256"] in reliability_figure
    reliability_pdf = PROJECT / "practice/parallel_20261022_v2/05_uncertainty/classwise_reliability_selection.pdf"
    assert hashlib.sha256(reliability_pdf.read_bytes()).hexdigest() == reliability_info["published_pdf_sha256"]
    axes = reliability_figure.split(r"\nextgroupplot[")[1:]
    assert len(axes) == 10
    marker_pattern = re.compile(
        r"\\addplot\[only marks,mark=\*,mark size=([0-9.]+)pt,color=(blue|red)\] "
        r"coordinates \{\(([0-9.]+),([0-9.]+)\)\}; % variant=(\d+) class=(\d+) "
        r"bin=(\d+) count=(\d+) positive=(\d+)"
    )
    for variant_index, key in enumerate(variants[:2]):
        for class_index, class_name in enumerate(CLASSES):
            axis = axes[variant_index * 5 + class_index]
            assert r"\addplot[gray,dashed,thin] coordinates {(0,0) (1,1)};" in axis
            item = classwise["variants"][key]["roles"]["selection"]["bayesian"]["raw"][class_name]
            assert f"n^+={item['support']}" in axis
            expected_bins = [entry for entry in item["bins"] if entry["count"]]
            found = marker_pattern.findall(axis)
            assert len(found) == len(expected_bins), (language, key, class_name, len(found))
            for values, entry in zip(found, expected_bins, strict=True):
                radius, color, x, y, variant_number, class_number, bin_number, count, positive = values
                expected_radius = math.sqrt(max(12.0, min(110.0, entry["count"] * .16)) / math.pi)
                assert abs(float(radius) - expected_radius) <= .0005001
                assert color == ("blue" if variant_index == 0 else "red")
                assert abs(float(x) - entry["mean_probability"]) <= .500001e-6
                assert abs(float(y) - entry["observed_frequency"]) <= .500001e-6
                assert (int(variant_number), int(class_number), int(bin_number), int(count), int(positive)) == (
                    variant_index, class_index, entry["bin"], entry["count"], entry["positive_count"])

    risk_info = new_evidence["inline_figures"]["fig:ex5_sensitivity_risk"]
    risk_figure = block(source, "figure", "fig:ex5_sensitivity_risk")
    assert risk_info["sha256"] in risk_figure
    original_pdf = PROJECT / "practice/parallel_20261022_v2/05_uncertainty/risk_coverage_selection.pdf"
    assert hashlib.sha256(original_pdf.read_bytes()).hexdigest() == risk_info["published_full_curve_pdf_sha256"]
    exported = curves["selection_risk_coverage_exact"]
    assert exported["role"] == "selection" and exported["fit_calls"] == 0
    assert list(exported["variants"]) == variants
    arrays = re.findall(r"\\addplot[^\n]*coordinates\s*\{([^}]+)\}", risk_figure, re.S)
    assert len(arrays) == risk_info["series_count"] == 8
    for series_index, (score, key) in enumerate(
        (score, key) for score in ("mutual_information", "one_minus_max_probability")
        for key in variants
    ):
        item = exported["variants"][key]["scores"][score]
        coverage = item["coverage"]
        risk = item["expected_accepted_error_rate"]
        count = item["count"]
        assert count == len(coverage) == len(risk) == 5270
        assert abs(coverage[-1] - 1.0) < 1e-12
        expected_indices = [0] + [round(percent * count / 100) - 1 for percent in range(1, 101)]
        assert len(expected_indices) == len(set(expected_indices)) == 101
        actual = re.findall(r"\(([0-9.]+),([0-9.]+)\)", arrays[series_index])
        assert len(actual) == len(expected_indices), (language, key, score, len(actual))
        for (x, y), index in zip(actual, expected_indices, strict=True):
            assert abs(float(x) - coverage[index]) <= 0.500001e-6, (key, score, index, "coverage")
            assert abs(float(y) - risk[index]) <= 0.500001e-6, (key, score, index, "risk")
        published = metrics["variants"][key]["roles"]["selection"]["uncertainty_comparison"]["scores"][score]
        assert abs(risk[4215] - published["risk_at_0_8_tie_aware"]) < 1e-12
        assert abs(math.fsum(risk) / count - published["aurc_tie_aware"]) < 1e-12

    assert timing["status"] == "bounded_local_latency_not_detection_validation"
    assert timing["http_attempts"] == 384 and timing["http_errors"] == 0
    assert timing["http_timeouts"] == 0 and timing["all_audits_complete"]
    assert timing["actual_crs_evaluated"] is False
    assert abs(timing["setup"]["model_load_ms"] - 442.2845) < 1e-9
    http = block(source, "table", "tab:ex5_http_cost")
    rows: dict[tuple[int, int], list[float]] = {}
    for line in http.splitlines():
        cells = line.split("&")
        if len(cells) != 6 or not cells[0].strip().isdigit() or not cells[1].strip().isdigit():
            continue
        key = (int(cells[0].strip()), int(cells[1].strip()))
        assert key not in rows, key
        values = []
        for cell in cells[2:]:
            match = NUMBER.search(cell)
            assert match, (key, cell)
            values.append(float(match.group().replace(",", ".")))
        rows[key] = values
    assert len(rows) == 8 and len(timing["http_audit"]) == 16
    for body in (128, 1024, 8192, 32768):
        for concurrency in (1, 4):
            expected = []
            for head in ("deterministic", "bayesian"):
                cell = timing["http_audit"][f"{body}B_c{concurrency}_{head}"]
                assert cell["count"] == 24 and cell["errors"] == 0 and cell["timeouts"] == 0
                expected.extend((cell["p50_ms"], cell["p95_ms"]))
            actual = rows[(body, concurrency)]
            for got, target in zip(actual, expected, strict=True):
                assert abs(got - target) <= 0.005000001, ((body, concurrency), got, target)
    assert "384" in source and "24" in source


def scientific_revision(source: str, language: str, curves: dict) -> None:
    """Check added evidence without relaxing any historical table/figure checks."""
    report = json.loads((SCIENTIFIC_REVISION / "evaluation/analysis.json").read_text(encoding="utf-8"))
    assert report["status"] == "complete_posthoc_secondary_development_only"
    for relative, expected in report["inputs_sha256"].items():
        assert hashlib.sha256((PROJECT / relative).read_bytes()).hexdigest() == expected
    assert hashlib.sha256((SCIENTIFIC_REVISION / "evaluation/analysis.py").read_bytes()).hexdigest() == report["analysis_script_sha256"]
    assert report["fixed_experiment"]["model_seed"] == 17
    assert report["fixed_experiment"]["draws"] == 128
    for label in SCIENTIFIC_TABLES:
        table = block(source, "table", label)
        assert r"\caption{" in table and r"\label{" in table
    taxonomy = block(source, "table", "tab:operational_taxonomy")
    assert all(name.replace("_", r"\_") in taxonomy for name in CLASSES)
    related = block(source, "table", "tab:scientific_related_work")
    assert all(key in related for key in ("roman2025aiwaf", "HTTP06_Zhou2026_UEDKL",
                                          "HTTP09_Li2023_RETSINA", "HTTP07_Osama2026_WAMM",
                                          "talpini2024trustworthiness"))
    table = block(source, "table", "tab:ex5_secondary_augrc")
    rows = [line for line in table.splitlines() if line.strip().startswith("SVD")]
    assert len(rows) == len(report["results"]) == 4
    for row, result in zip(rows, report["results"], strict=True):
        n = result["n"]
        assert n == 5270
        computed = {}
        for key, field in (("mutual_information", "augrc_mi"), ("one_minus_max_probability", "augrc_msp")):
            vector = curves["selection_risk_coverage_exact"]["variants"][result["variant"]]["scores"][key]
            risk = vector["expected_accepted_error_rate"]
            assert len(risk) == n
            # Closed cumulative-error identity; independent of the analysis script's trapezoids.
            weighted = math.fsum((i + 1) * value for i, value in enumerate(risk[:-1]))
            computed[field] = (weighted + n * risk[-1] / 2) / (n * n)
            assert abs(computed[field] - result[field]) < 1e-12
        expected = (computed["augrc_mi"], computed["augrc_msp"], computed["augrc_mi"]-computed["augrc_msp"])
        fields = row.split("&")[1:]
        assert len(fields) == 3
        for field, value in zip(fields, expected, strict=True):
            got = float(re.search(r"[+-]?\d+[.,]\d+", field).group().replace(",", "."))
            assert abs(got-value) <= 0.500001e-6, (language, result["variant"], got, value)
    assert "post-hoc" in source and "5270" in source.replace(r"\,", "").replace(",", "")
    assert "Неисправленные ограничения release gate" not in source
    assert "A known release-gate gap" not in source
    plain = source.replace(r"\,", "").replace(",", "")
    assert all(str(value) in plain for value in (25638, 358, 19716, 5564))
    assert "GET" in source and "POST" in source
    assert all(question in source for question in ("RQ1", "RQ2", "RQ3", "RQ4"))


def main() -> None:
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    new_evidence = json.loads(NEW_EVIDENCE.read_text(encoding="utf-8"))
    assert evidence["workstream_id"] == "06_thesis"
    assert new_evidence["workstream_id"] == "06_thesis"
    frozen_hashes(evidence)
    frozen_hashes(new_evidence)
    prep = read("practice/exploratory/reports/prepare_report.json")
    results = read("practice/exploratory/reports/results.json")
    explanation = read("practice/parallel_20261021/03_bayes_validation/continuation_20261022/uncertainty_explanation.json")
    numerical = read("practice/parallel_20261021/03_bayes_validation/numerical_report.json")
    historical = read("practice/reports/modsec_wp_final_results.json")
    atrdf = read("practice/reports/atrdf_transfer_results.json")
    pilot = read("practice/results.json")
    audit = read("practice/parallel_20261021/continuation_20261022/second_audit_20261022.json")
    capture = read("practice/parallel_20261021/01_data_capture/continuation_20261022/quality_summary.json")
    plan = read("practice/parallel_20261022_v2/05_uncertainty/ablation_plan.json")
    metrics = read("practice/parallel_20261022_v2/05_uncertainty/metrics.json")
    classwise = read("practice/parallel_20261022_v2/05_uncertainty/classwise_calibration.json")
    verification = read("practice/parallel_20261022_v2/05_uncertainty/verification.json")
    timing = read("practice/parallel_20261022_v2/07_latency/timing_results.json")
    curves = read("practice/next_20261023/05_safe_ablation/confirmed_results_with_curves.json")
    assert sum(prep["selected_counts"].values()) == 25425
    assert prep["pending_blind_valid_requests"] == 284
    assert prep["filter_counts"]["blind_review_component_members_excluded"] == 2494
    assert audit["current_data_scope"]["unresolved_historical_similarity_pair_candidates"] == 20637
    assert audit["current_data_scope"]["earlier_controlled_lab"]["unique"] == 120
    real = capture["captures"]["realworld_capture_v1"]
    assert real["unique_visible_requests"] == 11 and real["verified_collection_sessions"] == 1
    assert real["candidate_label_counts"] == {"normal": 11} and real["human_labels_present"] is False
    assert capture["captures"]["fixture_capture_v1"]["unique_visible_requests"] == 21
    assert results["independent_human_review_count"] == 0 and not results["fresh_final"]
    assert tuple(sorted(results["seed_results"], key=int)) == SEEDS
    for language in ("ru", "en"):
        name = f"thesis_{language}.tex"
        source = (ROOT / name).read_text(encoding="utf-8")
        assert re.search(r"284.{0,180}2(?:\\,|,)494", source, re.S), (name, "blind-review exclusions")
        if language == "ru":
            assert r"20\,637 пар-кандидатов" in source and "без проверки меток людьми" in source
        else:
            assert "20,637 candidate cross-role structural-similarity pairs" in source
            assert "candidate normal labels but no human label review" in source
        structure(name, source, evidence)
        metadata(source, language, evidence, new_evidence)
        current_tables(source, language, prep, results, explanation, numerical, historical, atrdf)
        pilot_tables(source, language, pilot)
        sensitivity_and_latency(source, language, new_evidence, plan, metrics,
                                classwise, verification, timing, curves)
        scientific_revision(source, language, curves)
        print(f"{name}: structure, references, historical tables/figures, scientific additions, and independent AUGRC recomputation PASS")
    print("Aggregate SHA-256 bindings PASS. Compilation and page layout require a separate check.")


if __name__ == "__main__":
    main()
