# Experiments, candidate models and product releases

The project is **Bayesian Web Attack Classification**. The selected method is
**Last-Layer Laplace Classifier**. A method name describes mathematics; a run ID
identifies evidence; a research release identifies the exact selected package.
Later dates and higher accuracy on opened data do not automatically promote a model.

## Permanent locations

| Material | Physical destination |
| --- | --- |
| Protocol, run configuration, metrics, figures, report | `experiments/YYYYMMDD-question/` |
| Shared implementation or a new method | `src/webattack/` or a separate descriptive package in `src/` |
| Model artifacts and `model.json` | `models/<model-id>/` |
| Source snapshots and their licences | `data/sources/<run-id>/` |
| Admitted, immutable data release | `data/releases/<run-id>/` |
| Local capture sessions | `data/local_sessions/<session-id>/` |
| Numerical reviews, validation receipts, audit | `audits/<run-id>/` |
| Method references | `theory/<method-name>/` |
| Canonical thesis | Existing `thesis/thesis_en.tex` and `thesis/thesis_ru.tex` |
| Selected offline product release | `apps/research_cli/releases/<release-id>.json` |

Paths are workspace-relative, with forward slashes. Use physical directories;
the management tool refuses symlinks/junctions at every path component. Do not
write into `current`, `detector`, `raw`, `processed` or old research aliases.
Old frozen packages keep their import paths; no new work belongs in `practice/`.

## Name an experiment by its question

Examples: `20261204-confidence-ranking`, `20261204-confidence-ranking-seed42`,
`20261204-posterior-stability`. These are naming examples, not executed studies.
Choose a distinct descriptive suffix for a repeated run. Model IDs can use
`last-layer-laplace-<date>-<seed>`; product release IDs use
`research-<date>-<purpose>`. Do not rename the project after an experiment.

```powershell
.venv/Scripts/python.exe -B tools/manage.py experiment create confidence-ranking --date 2026-12-04 --title "Confidence ranking comparison"
```

This creates one physical experiment directory, a draft protocol and the
`metrics/`, `figures/`, `reports/` output directories, then registers the run.
Other destination paths are reserved in `experiment.json`, without creating
empty model/source/audit trees. It refuses collisions and never trains a model.
No example run was added to the real catalogue during setup.

## Freeze before fitting

Complete `protocol.json`: question, method, comparison plan, selection rule,
decision policy, evaluation role, seeds, admitted data manifests and source files.
Every bound file has `path` and lowercase `sha256`. Bind the data release
manifest, not closed labels copied into a public report. Describe independent
sources, grouping, label provenance and review budgets in the protocol/report.

```powershell
.venv/Scripts/python.exe -B tools/manage.py experiment freeze 20261204-confidence-ranking
.venv/Scripts/python.exe -B tools/manage.py experiment check 20261204-confidence-ranking
```

`freeze` refuses incomplete protocols and writes an immutable `protocol.lock.json`.
`check` verifies protocol/data-manifest/source hashes. After freezing, changing
those bytes requires a new run. This records preservation; it cannot establish
that labels are true or that an evaluation set was previously unseen.
Training and evaluation remain explicit method commands; the manager executes neither.

## Register a candidate without changing the product

The model belongs in its own physical directory with a `model.json` following
the [model template](../models/_template/model.json). Bind trained artifacts,
the frozen experiment ID, `http-classification/1`, the class order, display
name and adapter ID. Null template values must be replaced before registration.

```powershell
.venv/Scripts/python.exe -B tools/manage.py model register models/<model-id>/model.json
```

The catalogue pins that manifest's hash. Registration does not activate it.
An immutable ID cannot be overwritten with different weights. A candidate may
be registered for inspection before its adapter exists; it cannot become a
product release until a reviewed adapter is implemented.

## Validate, release, then select explicitly

Keep requests and predictions on the same contract. Compare the candidate
with the selected baseline on permitted fixed inputs. Record calibration,
class-specific misses/false alarms, equal-coverage risk, uncertainty stability
and data-role limits separately from byte integrity. Set acceptance criteria
before opening final evaluation results. Do not choose thresholds using a
closed test. A smoke test is not a quality acceptance experiment.

Write a validation receipt following the [validation template](../apps/research_cli/validation.template.json).
It must identify the exact model manifest and pass contract, artifact and
behavior checks. Put genuine comparison evidence in the audit directory.

```powershell
.venv/Scripts/python.exe -B tools/manage.py release create research-<date>-<purpose> --model <model-id> --validation audits/<run-id>/validation.json
.venv/Scripts/python.exe -B tools/manage.py release check research-<date>-<purpose>
.venv/Scripts/python.exe -B tools/manage.py release activate research-<date>-<purpose>
```

Creation and activation are separate. Roll back by activating a previous
validated research release; no model weights or archived manifests are changed.
These commands only select the **offline research CLI**. They do not deploy,
publish, start a server or approve automatic blocking. Validation receipts
are local evidence, not independent certification. New adapters require a
code change and actual tests; a command string in JSON cannot execute code.

## Output contract

Input: UTF-8 JSON with exactly three strings, `method`, `url`, `body`.
The request remains inert. The stable command is `tools/manage.py predict`.
Output schema `webattack.prediction/1` identifies the model and research release,
retains all representation/head probabilities and decisions, and reports that
requests/training were not executed. Current MAP/MC16/64/256 values are unchanged.
Consumers must check the schema and requested head; they must not assume every
future method supports the same Monte Carlo budgets. A future incompatible
class taxonomy or prediction envelope needs a new contract and consumer tests.

## Public files and historical names

Only explicitly reviewed source, permitted aggregates and manuscript artifacts
belong in a publication package. New experiment folders are ignored by default;
registration is not publication approval. Never recursively export data, models,
logs or private audits. An old public supplement remains a historical snapshot.

The archived internal identifier `V33` maps to `shared-map-laplace-20261110`;
the selected model is `last-layer-laplace-20261110`. This is a catalogue mapping,
not a new fit or a rewritten protocol. Original identifiers may remain in sealed
source/metadata and the current manuscript edition. Further manuscript edits
need their own revision, compilation and checks; renaming a catalogue does not
silently replace the existing PDF.
