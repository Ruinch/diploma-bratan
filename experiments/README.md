# Experiments

Project: **Bayesian Web Attack Classification**.
Selected method: **Last-Layer Laplace Classifier**.

- [Run catalogue](catalog.json).
- [Selected shared-MAP comparison](shared-map-laplace-20261110/README.md).
- [Complete workflow, naming and output rules](WORKFLOW.md).
- [Draft protocol template](_template/protocol.json).

Create future runs with `tools/manage.py experiment create`, using an explicit
date and a descriptive question. Each run owns its protocol, metrics, figures
and report. New model artifacts belong in `models/<model-id>/`; source data,
admitted releases and validation audits have separate prescribed locations.

Archived physical paths are preserved for the selected computation and its
related sensitivity/negative evidence. Do not write new results into these
directories or into junction aliases. Original/private historical inputs remain
local. A newly registered run never changes the selected product release.
