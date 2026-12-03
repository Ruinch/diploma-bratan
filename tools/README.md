# Project commands

The stable entry point is [manage.py](manage.py), run from the workspace root:

```powershell
.venv/Scripts/python.exe -X utf8 -B tools/manage.py status
.venv/Scripts/python.exe -X utf8 -B tools/manage.py predict
.venv/Scripts/python.exe -X utf8 -B tools/manage.py check --json
.venv/Scripts/python.exe -B tools/manage.py experiment list
.venv/Scripts/python.exe -B tools/manage.py model list
```

`status` identifies the selected method/release and artifact presence. `check`
verifies release/model/evidence bindings plus the frozen scientific and thesis
packages. `predict` preserves the original probabilities, MI and decisions,
inside the `webattack.prediction/1` envelope. No training or HTTP execution occurs.

Experiment creation/freezing, candidate registration, release creation and
activation are distinct commands. See the [workflow](../experiments/WORKFLOW.md)
for concrete examples and [contract tests](../src/webattack/test_workspace.py).
No example experiment is pre-created in the live catalogue.

Old versioned commands remain compatibility/provenance interfaces. They are
not the naming convention for new work. Historical project/layout checks
retain their original scope and may report deliberate earlier removals.
