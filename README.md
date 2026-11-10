# Bayesian Web Attack Detection _(diploma-bratan)_

English diploma thesis and research code for V33 last-layer Laplace uncertainty.

V33 is the selected thesis experiment: a fixed neural encoder, ordinary MAP
and a Bayesian Laplace head evaluated at their common refined parameter point.
Author: Ersainov Ramazan, Astana IT University.

**Thesis:** [English PDF, 63 pages](audits/thesis_v33_revision_e_20261110/Thesis_V33_Ersainov_Ramazan.pdf)
· [complete Overleaf ZIP](audits/thesis_v33_revision_e_20261110/overleaf_v33_thesis_E.zip)
· [editable LaTeX](thesis/thesis_en.tex) · [53 cited references](thesis/README.md).

**Prepared GitHub copy:** [public_repository](audits/v33_github_cleanup_20261110/public_repository/README.md).
It contains reviewed source, aggregate results and the thesis. Raw requests,
private labels, journals, environments, trained models and large caches are
excluded. Use that folder as the publication tree; this working directory
also retains permitted local research inputs. Nothing has been uploaded.

## Install

The local workspace uses its existing Windows environment:

```powershell
.venv/Scripts/python.exe --version
.venv/Scripts/python.exe -X utf8 -B tools/v33.py status
```

[requirements.lock.txt](practice/requirements.lock.txt) records installed
dependencies. Full local inference needs pinned model/data predecessors and
absolute environment bindings; a clean portable installation is not claimed.
The public copy documents a separate runnable mathematical example.

## Usage

```powershell
.venv/Scripts/python.exe -X utf8 -B tools/v33.py predict
.venv/Scripts/python.exe -X utf8 -B tools/v33.py check --json
.venv/Scripts/python.exe -X utf8 -B tools/prepare_github_v33.py check --json
```

The default input is an artificial [GET /health](data/examples/v33/README.md).
Inference returns MAP, MC16/64/256, calibration, fixed1.5 decisions and MI.
Requests are inert: no HTTP execution or training occurs.
[CLI details](tools/README.md).

## Results

Previously opened external diagnostic: 2,060 requests, same fixed1.5 policy.

| Method | Accuracy | Missed attacks | False alarms |
| --- | ---: | ---: | ---: |
| Ordinary MAP | 95.7282% | 63 | 15 |
| Laplace MC64 | **95.9709%** | **59** | 15 |

Raw argmax shows no accuracy advantage. At 20% human review, MC64 MI leaves
23 errors versus 16 for MSP. Practical uncertainty improvement is unproven.
There is no new closed test; this external set has no path traversal cases.
Selection of V33 for the thesis was retrospective. Automatic blocking is not approved.
[Full V33 results](experiments/last_layer_laplace_v33_20261110/README.md).

## Structure

| Directory | Purpose |
| --- | --- |
| [thesis/](thesis/README.md) | Canonical English thesis and bibliography |
| [src/](src/README.md) | V33 method and required compatible source modules |
| [models/](models/README.md) | Local V33 posterior and predecessor encoders |
| [experiments/](experiments/README.md) | Frozen V33 results and related evidence |
| [theory/](theory/README.md) | Method references |
| [tools/](tools/README.md) | Local inference, integrity and public-package checks |
| [data/](data/README.md) | Local source custody and artificial input examples |
| [audits/](audits/README.md) | V33 verification, thesis edition and cleanup receipts |

Older version numbers remain only where needed for source/model compatibility,
scientific evidence or original data custody. V34–V37 support the thesis appendix;
they are not alternative selected releases. Historical manifests are unchanged.
[Cleanup and publication scope](audits/v33_github_cleanup_20261110/README.md).

## Contributing

Changes are coordinated with the thesis author. No public contribution policy
or contact address has been declared. Preserve data provenance, separate opened
diagnostics from closed tests, and do not publish private labels or journals.

## License

UNLICENSED: no project-wide licence has been selected. No new redistribution
rights are granted. Third-party sources retain their respective rights and
licence obligations; source datasets are excluded from the public supplement.
