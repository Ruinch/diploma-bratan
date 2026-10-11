"""Check thesis structure and agreement with frozen evidence; not a TeX compiler."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRACTICE = ROOT.parent / "practice"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    final = read(PRACTICE / "reports/modsec_wp_final_results.json")
    pilot = read(PRACTICE / "results.json")
    audit = read(PRACTICE / "reports/modsec_wp_uncertainty_audit.json")
    expected = [m["calibrated"]["macro_f1"] for m in final["models"].values()]
    expected += [m["raw"]["brier"] for m in final["models"].values()]
    expected += [m["calibrated"]["ece_10"] for m in final["models"].values()]
    expected += [m["test"]["macro_f1"] for m in pilot["models"].values()]
    assert final["test_count"] == 1198
    assert audit["laplace_confident_errors"]["0.99"] == {"request_count": 742, "error_count": 469}
    for language in ("en", "ru"):
        name = f"thesis_{language}.tex"
        source = (ROOT / name).read_text(encoding="utf-8")
        assert source.count(r"\begin{document}") == 1, name
        assert source.count(r"\end{document}") == 1, name
        assert "INSERT_" not in source and "EMPIRICAL_BODY" not in source and "% RU_BODY" not in source, name
        clean = re.sub(r"(?<!\\)%[^\n]*", "", source)
        stack: list[str] = []
        for action, environment in re.findall(r"\\(begin|end)\{([^}]+)\}", clean):
            if action == "begin":
                stack.append(environment)
            else:
                assert stack and stack.pop() == environment, (name, environment)
        assert not stack, (name, stack)
        unescaped = re.sub(r"\\[{}]", "", clean)
        assert unescaped.count("{") == unescaped.count("}"), name
        entries = re.findall(r"@\w+\{([^,]+),", clean)
        references = set(entries)
        assert len(entries) == len(references), (name, "duplicate bibliography key")
        citations = {item.strip() for group in re.findall(r"\\cite(?:p|t)?(?:\[[^\]]*\])*\{([^}]+)\}", clean)
                     for item in group.split(",")}
        assert len(references) >= 20, (name, len(references))
        assert citations <= references, (name, sorted(citations - references))
        labels = re.findall(r"\\label\{([^}]+)\}", clean)
        assert len(labels) == len(set(labels)), (name, "duplicate label")
        linked = set(re.findall(r"\\(?:ref|pageref|eqref)\{([^}]+)\}", clean))
        assert linked <= set(labels), (name, sorted(linked - set(labels)))
        numeric = source.replace(r"\,", "").replace(",", ".")
        for actual in expected:
            rounded = f"{actual:.4f}"
            assert rounded in numeric or rounded.removeprefix("0") in numeric, (name, rounded)
        for token in ("ModSec", "ATRDF", "HttpParamsDataset", "0.4851", "0.9520", "0.9223"):
            assert token in numeric, (name, token)
        counts = source.replace(r"\,", "").replace(",", "").replace(" ", "")
        for token in ("658", "1084"):
            assert token in counts, (name, token)
        assert r"\appendix" in clean and r"\begin{tikzpicture}" in clean, name
        figure = (ROOT / f"figures/inline_figures_{language}.tex").read_text(encoding="utf-8")
        for coords in re.findall(r"coordinates\s*\{([^}]+)\}", figure):
            assert coords in source, (name, "stale figure coordinates")
        print(f"{name}: structure, citations, numeric results and embedded figures verified ({len(references)} references).")
    print("Compilation and PDF page layout require a working LaTeX compiler; these checks do not confirm them.")


if __name__ == "__main__":
    main()
