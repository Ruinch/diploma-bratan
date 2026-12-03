# Bayesian Web Attack Classification _(diploma-bratan)_

Research on last-layer Laplace uncertainty and selective multi-class web attack classification.

The method is **Last-Layer Laplace Classifier**: a fixed neural encoder and
ordinary MAP/Laplace heads sharing a refined parameter point. Author:
Ersainov Ramazan, Astana IT University. `diploma-bratan` is the workspace name;
experiment identifiers are recorded separately from the project and method names.

**Thesis:** [English PDF, 63 pages](audits/thesis_v33_revision_e_20261110/Thesis_V33_Ersainov_Ramazan.pdf)
· [Overleaf ZIP](audits/thesis_v33_revision_e_20261110/overleaf_v33_thesis_E.zip)
· [editable source](thesis/thesis_en.tex) · [53 cited references](thesis/README.md).

## Install

Use the existing local Windows environment:

```powershell
.venv/Scripts/python.exe --version
.venv/Scripts/python.exe -X utf8 -B tools/manage.py status
```

[requirements.lock.txt](practice/requirements.lock.txt) records installed packages.
Local prediction still needs retained frozen encoders/data and environment
bindings. Clean portable full inference has not been established.

## Usage

```powershell
.venv/Scripts/python.exe -X utf8 -B tools/manage.py predict
.venv/Scripts/python.exe -X utf8 -B tools/manage.py check --json
.venv/Scripts/python.exe -X utf8 -B tools/manage.py experiment list
```

Prediction uses an [artificial GET /health](data/examples/http/README.md) by default.
Requests remain inert; neither training nor HTTP execution starts.
The selected offline research release pins the model and validation evidence.
[Commands](tools/README.md) · [research application](apps/research_cli/README.md).

## Results

Previously opened external diagnostic: 2,060 requests, same fixed1.5 policy.

| Method | Accuracy | Missed attacks | False alarms |
| --- | ---: | ---: | ---: |
| MAP Classifier | 95.7282% | 63 | 15 |
| Last-Layer Laplace, MC64 | **95.9709%** | **59** | 15 |

Raw argmax shows no accuracy advantage. At 20% review, MI leaves 23 errors
versus 16 for MSP on the same MC64 predictions. Practical uncertainty improvement
is unproven. There is no new closed test; the external set has no path traversal
cases. Selection for the thesis was retrospective. Automatic blocking is not approved.
[Saved experiment](experiments/shared-map-laplace-20261110/README.md).

## Experiments and releases

Each new run gets a descriptive question/date ID, its own protocol and outputs:

```powershell
.venv/Scripts/python.exe -B tools/manage.py experiment create confidence-ranking --date 2026-12-04 --title "Confidence ranking comparison"
```

This is a creation example, not an already executed study. A run never replaces
the active model. Candidate registration, validated release creation and explicit
selection are separate operations. [Workflow and directory contract](experiments/WORKFLOW.md).

| Location | Contents |
| --- | --- |
| [experiments/](experiments/README.md) | Run catalogue, protocols, metrics, figures and reports |
| [src/](src/README.md) | Stable interface and preserved method implementations |
| [models/](models/README.md) | Pinned candidate manifests and local model artifacts |
| [apps/research_cli/](apps/research_cli/README.md) | Selected offline release; no deployment |
| [data/](data/README.md) | Source custody, admitted releases, private labels and examples |
| [thesis/](thesis/README.md), [theory/](theory/README.md) | Manuscript and references |
| [audits/](audits/README.md) | Verification and provenance |

Frozen scientific files retain internal archive names and hashes for compatibility.
The existing thesis/PDF and historical public supplement retain their original
edition identifiers. They were not silently rewritten by this interface change.
[Implementation and checks](audits/project_structure_20261204/README.md).

## Publication

The [reviewed historical public supplement](audits/v33_github_cleanup_20261110/public_repository/README.md)
contains method source, permitted aggregates and the thesis. Its snapshot is
separate from this live workspace. New runs, local weights, raw requests, labels,
journals and caches are excluded by default. Registering an experiment grants
no publication permission. No Git operation or upload has been performed.

## Contributing

Coordinate changes with the thesis author. No public contact/PR policy is declared.
Use the experiment workflow; preserve data roles and provenance, and require an
explicit validated research release before changing the selected model.

## License

UNLICENSED: no project-wide licence has been selected. No new rights to
third-party material are granted; source datasets are not publicly redistributed.
