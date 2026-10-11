# Diploma sources and build status

- `thesis_ru.tex`: Russian version; `thesis_en.tex`: English version of the same study.
- Both are standalone files with embedded bibliography and inline PGFPlots figures. Upload either file as `main.tex` to Overleaf, or use pdfLaTeX → BibTeX → pdfLaTeX → pdfLaTeX in a separate build directory. They do not require additional image files to compile.
- The main experiment is ModSec-WP; ATRDF dataset 3 is external evidence. HttpParamsDataset appears as the earlier pilot in an appendix. Abstracts, method, tables, limitations and conclusions reflect the completed frozen outputs.
- `python thesis/check_sources.py` verifies structural consistency, references, reported metrics and inline figure coordinates against tracked evidence. It is a static guard, not a TeX compiler.

## Figures

`python thesis/make_figures.py` regenerates the standalone scientific PDF/PNG plots and inline figure snippets. A fresh checkout uses the tracked `figures/plot_data.json` fallback; when original predictions/labels are available, the script uses them and records their hashes. Regenerating snippets does not silently replace figures embedded in the thesis; `check_sources.py` detects a mismatch.

The reliability plots use the completed final-test probabilities, and the risk-coverage curve is a post-hoc description. Operational referral cutoffs come from the original training validation. No setting was chosen from this curve. ECE binning and the family-shift limitations are described in the text.

## Verification on this host: 11 October 2026

The built-in Codex compiler was called for **both** updated sources. Both failed before source diagnostics with:

```text
Unable to find standard directories for platform
```

No terminal TeX compiler is installed. Thus **compilation, bibliography rendering, page breaks and final PDF layout remain unverified**. The individual generated scientific plot PDFs/PNGs were visually inspected; this does not verify the full thesis PDF. No substitute document is presented as a compiled thesis.

The AITU guide requests an approved LaTeX template. The supplied materials did not include it; these sources use an A4 layout. Applying the department template and visually checking the compiled pages remain submission tasks.
