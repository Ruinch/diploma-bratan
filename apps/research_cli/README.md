# Offline research CLI releases

Project: **Bayesian Web Attack Classification**.
Selected method: **Last-Layer Laplace Classifier**.

`active.json` pins one immutable release descriptor in `releases/`. Each
release pins an exact model manifest and its validation receipt. The manager
resolves and verifies them before using the registered implementation adapter.
Training a new model or registering a candidate never changes this selection.

```powershell
.venv/Scripts/python.exe -X utf8 -B tools/manage.py status
.venv/Scripts/python.exe -X utf8 -B tools/manage.py predict
.venv/Scripts/python.exe -X utf8 -B tools/manage.py check
```

Run from the workspace root. This application is an offline research interface:
no request execution, server, publication, deployment or automatic blocking.
Historical detector/demo aliases remain separate applications.
See the [complete experiment-to-release workflow](../../experiments/WORKFLOW.md).
