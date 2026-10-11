"""Generate scientific plots and standalone LaTeX plot data from frozen results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "practice" / "derived"
REPORTS = ROOT / "practice" / "reports"
OUT = ROOT / "thesis" / "figures"


def source(name: str) -> Path:
    for directory in (DERIVED, REPORTS):
        path = directory / name
        if path.exists():
            return path
    raise FileNotFoundError(name)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def coordinates(points: list[list[float]]) -> str:
    return " ".join(f"({x:.6f},{y:.6f})" for x, y in points)


def latex_figures(data: dict, language: str) -> str:
    ru = language == "ru"
    xlabel = "Средняя уверенность" if ru else "Mean confidence"
    ylabel = "Доля верных прогнозов" if ru else "Observed accuracy"
    raw_name = "Исходные" if ru else "Raw"
    cal_name = "После калибровки" if ru else "Temperature scaled"
    ideal_name = "Идеальная" if ru else "Ideal"
    titles = ["Компактная обычная", "Приближение Лапласа"] if ru else ["Compact deterministic", "Diagonal Laplace"]
    caption = (
        "Калибровка на ModSec-WP с отложенными семействами. Точки показывают среднюю уверенность и долю верных прогнозов в непустых интервалах шириной 0,1. Температура выбрана только на обучающей части; калибровка не переносится на тестовые семейства."
        if ru else
        "Calibration on the ModSec-WP family holdout. Points show mean confidence and observed accuracy in non-empty bins of width 0.1. Temperature was selected within training; calibration does not transfer to the held-out families."
    )
    blocks = [r"\begin{figure}[H]", r"\centering", r"\begin{tikzpicture}",
        rf"\begin{{groupplot}}[group style={{group size=2 by 1,horizontal sep=1.1cm}},width=0.45\textwidth,height=5.7cm,xmin=0.3,xmax=1,ymin=0,ymax=1,grid=major,xlabel={{{xlabel}}},ylabel={{{ylabel}}},tick label style={{font=\scriptsize}},label style={{font=\small}},title style={{font=\small}},legend style={{font=\scriptsize,at={{(0.03,0.97)}},anchor=north west}}]" ]
    for index, name in enumerate(("compact_deterministic", "compact_laplace")):
        blocks.append(rf"\nextgroupplot[title={{{titles[index]}}}]")
        for state, color, legend in (("raw", "blue", raw_name), ("calibrated", "red", cal_name)):
            points = data["reliability"][name][state]
            blocks.append(rf"\addplot[{color},thick,mark=*] coordinates {{{coordinates(points)}}};")
            blocks.append(rf"\addlegendentry{{{legend}}}")
        blocks.extend([r"\addplot[black,dashed,domain=0.3:1] {x};", rf"\addlegendentry{{{ideal_name}}}"])
    blocks.extend([r"\end{groupplot}", r"\end{tikzpicture}", rf"\caption{{{caption}}}", r"\label{fig:modsec-calibration}", r"\end{figure}"])
    xlabel = "Доля автоматических решений" if ru else "Automatic coverage"
    ylabel = "Доля ошибок среди принятых решений" if ru else "Accepted error rate"
    names = ["1 -- максимальная вероятность", "Байесовское расхождение", "Без отбора"] if ru else ["1 -- maximum probability", "Mutual information", "No selection"]
    caption = (
        "Ошибки при разной доле автоматических решений на том же тесте и тех же прогнозах Лапласа. Кривые являются описательной оценкой ранжирования; точки обозначают отдельные пороги, выбранные на обучающей проверочной части. При выбранных порогах оба показателя увеличивают долю ошибок среди принятых решений."
        if ru else
        "Accepted error versus coverage on the same test and Laplace predictions. Curves are descriptive ranking measurements; markers indicate separate thresholds selected on training validation. Both selected thresholds increase accepted error under this family shift."
    )
    blocks.extend([r"\begin{figure}[H]", r"\centering", r"\begin{tikzpicture}",
        rf"\begin{{axis}}[width=0.92\textwidth,height=7cm,xmin=0.1,xmax=1,ymin=0,ymax=1,grid=major,xlabel={{{xlabel}}},ylabel={{{ylabel}}},legend style={{font=\small,at={{(0.98,0.98)}},anchor=north east}}]" ])
    for key, color, legend in zip(("maxprob", "mutual_information"), ("blue", "red"), names):
        blocks.append(rf"\addplot[{color},thick] coordinates {{{coordinates(data['risk_coverage'][key])}}};")
        blocks.append(rf"\addlegendentry{{{legend}}}")
    base = data["overall_error"]
    blocks.extend([rf"\addplot[black,dashed] coordinates {{(0.1,{base:.6f}) (1,{base:.6f})}};", rf"\addlegendentry{{{names[2]}}}"])
    for key, color in (("maxprob", "blue"), ("mutual_information", "red")):
        p = data["operational_threshold_points"][key]
        blocks.append(rf"\addplot[only marks,mark=*,mark size=3pt,{color},forget plot] coordinates {{({p[0]:.6f},{p[1]:.6f})}};")
    blocks.extend([r"\end{axis}", r"\end{tikzpicture}", rf"\caption{{{caption}}}", r"\label{fig:modsec-risk-coverage}", r"\end{figure}"])
    return "\n".join(blocks) + "\n"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    audit_path = source("modsec_wp_uncertainty_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    data = {"reliability": {}, "risk_coverage": {},
            "overall_error": audit["overall_error_rate"]["compact_laplace"],
            "operational_threshold_points": {}}
    for name in ("tfidf_logistic", "compact_deterministic", "compact_laplace"):
        data["reliability"][name] = {
            state: [[b["mean_confidence"], b["accuracy"]]
                    for b in audit["calibration"][name][state]["reliability_bins"] if b["count"]]
            for state in ("raw", "calibrated")
        }

    predictions_path = DERIVED / "modsec_wp_final_predictions.jsonl"
    labels_path = DERIVED / "modsec_wp_final_test_labels.jsonl"
    if predictions_path.exists() and labels_path.exists():
        predictions = load_jsonl(predictions_path)
        labels = {r["request_id"]: r["label"] for r in load_jsonl(labels_path)}
        prob = [r["probability_by_model"]["compact_laplace"] for r in predictions]
        errors = np.array([max(p, key=p.get) != labels[r["request_id"]] for p, r in zip(prob, predictions)], dtype=int)
        scores = {"maxprob": np.array([1 - max(p.values()) for p in prob]),
                  "mutual_information": np.array([r["laplace_mutual_information"] for r in predictions])}
        for name, score in scores.items():
            risk = np.cumsum(errors[np.argsort(score, kind="stable")]) / np.arange(1, len(errors) + 1)
            selected = np.unique(np.ceil(np.linspace(0.01, 1, 100) * len(errors)).astype(int))
            data["risk_coverage"][name] = [[int(k) / len(errors), float(risk[k - 1])] for k in selected]
        data["provenance"] = {"audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                              "predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
                              "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest()}
    else:
        stored = json.loads((OUT / "plot_data.json").read_text(encoding="utf-8"))
        data["risk_coverage"] = stored["risk_coverage"]
        data["provenance"] = stored["provenance"]
    for name, key in (("maxprob", "laplace_maxprob"), ("mutual_information", "laplace_mutual_information")):
        r = audit["referral"][key]
        data["operational_threshold_points"][name] = [r["test_coverage"], r["test_accepted_error_rate"]]
    (OUT / "plot_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharex=True, sharey=True, constrained_layout=True)
    for ax, name, title in zip(axes, data["reliability"], ("TF-IDF logistic", "Compact deterministic", "Diagonal Laplace")):
        ax.plot([0.3, 1], [0.3, 1], color="#707070", linestyle="--", label="Ideal")
        for state, color, label in (("raw", "#1768a4", "Raw"), ("calibrated", "#b44c36", "Temperature scaled")):
            values = np.asarray(data["reliability"][name][state])
            ax.plot(values[:, 0], values[:, 1], marker="o", color=color, label=label)
        ax.set(xlim=(0.3, 1), ylim=(0, 1), xlabel="Mean predicted confidence", title=title)
        ax.grid(alpha=0.2)
        ax.text(0.04, 0.06, f"ECE raw: {audit['calibration'][name]['raw']['ece_10']:.3f}\nECE scaled: {audit['calibration'][name]['calibrated']['ece_10']:.3f}", transform=ax.transAxes,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 3})
    axes[0].set_ylabel("Observed accuracy")
    axes[-1].legend(loc="upper left", fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"modsec_calibration.{suffix}", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    for key, color, label in (("maxprob", "#1768a4", "1 − max class probability"),
                              ("mutual_information", "#b44c36", "Laplace mutual information")):
        values = np.asarray(data["risk_coverage"][key])
        ax.plot(values[:, 0], values[:, 1], color=color, linewidth=2, label=label)
        ax.scatter(*data["operational_threshold_points"][key], color=color, s=55, zorder=5)
    ax.axhline(data["overall_error"], color="#555555", linestyle="--", label="Unfiltered test error")
    ax.set(xlim=(0.1, 1), ylim=(0, 1), xlabel="Automatic coverage", ylabel="Error rate among accepted requests")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("Dots: thresholds selected on training validation", fontsize=10, pad=10)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"modsec_risk_coverage.{suffix}", dpi=220)
    plt.close(fig)
    for language in ("ru", "en"):
        (OUT / f"inline_figures_{language}.tex").write_text(latex_figures(data, language), encoding="utf-8")
    print(f"Figures and standalone LaTeX fragments saved to {OUT}")


if __name__ == "__main__":
    main()
