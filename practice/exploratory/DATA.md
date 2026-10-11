# Retrospective data preparation

This exploratory comparison uses publisher candidate labels, with **zero independent human reviews** in this project. It does not qualify as the independently reviewed prospective experiment under `practice/research/`.

## Sources and exact taxonomy

- Original SR-BH2020 v1.2: 287,386 strict single-label, nonconflicting request candidates. Normal, CAPEC-66 SQL Injection, CAPEC-88 **OS Command Injection**, and CAPEC-126 **Path Traversal** only.
- Previously request-aggregated ModSec-WP: 15,105 normal, SQLi and XSS candidates. Generic RCE and file inclusion are excluded rather than renamed to Command Injection or Path Traversal.
- Fresh application-lab requests are excluded from these historical development roles. Their small application-oracle-labelled transfer probe is reported separately by the runner.

Attribution: ModSec-WP is Eko Sakti Pramukantoro's *WordPress Web Attack Audit Log Dataset*, [Zenodo DOI 10.5281/zenodo.21872151](https://doi.org/10.5281/zenodo.21872151), CC BY 4.0, released 10 August 2026. The source workbook is request-aggregated, conflicts/deduplication resolved under the preserved v1 protocol, and only normal/SQLi/XSS classes are used here. Original SR-BH2020 v1.2 is the CC0 release at [Harvard Dataverse DOI 10.7910/DVN/OGOIXX](https://doi.org/10.7910/DVN/OGOIXX). File hashes and source details are preserved in the preparation report, [source registry](../sources/source_registry.json) and [ModSec-WP attribution](../data/MODSEC_WP_SOURCE.md). Publisher release date and traffic collection date are distinct; these historical candidates are not a new collection by this project.

Normal and SQLi occur in both historical sources. XSS occurs only in ModSec-WP; Command Injection and Path Traversal occur only in SR-BH2020. **Class/source confounding remains.** The publishers' collection/annotation processes cannot be counted as independent human reviewers for this project.

## Filtering, grouping and sampling

The preparation reads `method`, origin-form `url` and text `body`; response and ModSecurity messages are never model inputs. Of 302,491 candidates, 14 violate the shared ingress contract. No new exact visible-input label conflict or cross-source exact duplicate was found among the remaining 302,477 requests.

All 284 requests awaiting first-round blind review, and their structurally connected groups, are excluded: **2,494 candidate requests**. Annotation answers, journals and model predictions are not read. The review UI continues to show the original blind queue without any experimental forecast.

Connected groups combine exact visible inputs, method/path/query/body structure, repeated URL-decoding variants, normalized numeric/random identifiers and shared active payload grammar across endpoints. The coarse ModSec-WP groups from the opened v1 experiment are also retained intact. This is a conservative **heuristic near-copy control**, not a claim of certified collection/session independence. It may merge unrelated inputs and may miss undocumented shared generators.

From 299,983 surviving candidates, request hashes and prespecified class/component caps select **25,425 unique requests**. A component contributes at most 150 examples per class, all in the same role. Per-class caps are normal 6,000, SQLi 10,000, XSS 2,000, Command Injection 4,000 and Path Traversal 7,000. These caps bound computing time and change prevalence; they do not reproduce live traffic.

One fixed SHA256 draw per component assigns fit/selection/calibration/diagnostic roles in proportions 50/20/15/15. The split is never searched repeatedly for a favourable score.

| Class | Fit | Selection | Calibration | Diagnostic holdout | Total |
|---|---:|---:|---:|---:|---:|
| Normal | 2,954 | 1,212 | 872 | 962 | 6,000 |
| SQL Injection | 4,908 | 2,099 | 1,513 | 1,480 | 10,000 |
| XSS | 169 | 2 | 7 | 20 | 198 |
| Command Injection | 1,175 | 415 | 330 | 307 | 2,227 |
| Path Traversal | 3,364 | 1,542 | 943 | 1,151 | 7,000 |
| **Total** | **12,570** | **5,270** | **3,665** | **3,920** | **25,425** |

There are zero component intersections between roles. The largest surviving XSS component contains 1,222 candidates and stays wholly in fit; its retained 150 examples are not fragmented across roles. **Only 2 selection, 7 calibration and 20 diagnostic XSS examples remain.** XSS selection/calibration/class conclusions are consequently weak even if aggregate scores are high.

Source representation is also uneven after grouping and fixed hash sampling. Fit contains only 23 ModSec-WP normal, 21 ModSec-WP SQLi and 169 ModSec-WP XSS examples; its SR-BH2020 normal/SQLi counts are 2,931/4,887. Calibration contains 4 ModSec-WP normal and **zero ModSec-WP SQLi**. Including normal/SQLi from both sources globally therefore only partially addresses source shortcuts; it does not establish balanced source coverage in every role.

## Frozen files and reproduction

Run from the repository root:

```powershell
.venv/Scripts/python.exe practice/exploratory/prepare.py
```

The default output directory is `practice/derived/exploratory/source_roles/`. Existing output is rejected to preserve the first frozen split. It contains `fit.jsonl`, `selection.jsonl`, `calibration.jsonl`, `holdout_inputs.jsonl`, `holdout_labels.jsonl` and `prepare_report.json`. The report binds source files, protocol, preparation code and all role files by SHA256; it records exclusion counts, class/group support and the full limitations. Original candidate data and blind inputs are kept outside Git.

The diagnostic labels are historical source labels already available during preparation. Saving predictions before parsing the separate holdout-label file protects execution order, but **does not turn this retrospective diagnostic set into a fresh final test**. `practice/research/run.py` still requires the independent-review and sealed fresh-application release, with no exploratory bypass.
