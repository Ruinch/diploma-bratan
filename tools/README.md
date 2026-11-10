# V33 commands

Use the existing local environment from the repository root:

```powershell
.venv/Scripts/python.exe -X utf8 -B tools/v33.py status
.venv/Scripts/python.exe -X utf8 -B tools/v33.py check --json
.venv/Scripts/python.exe -X utf8 -B tools/v33.py predict
.venv/Scripts/python.exe -X utf8 -B tools/v33.py predict data/examples/v33/request_normal.json --representation all
.venv/Scripts/python.exe -X utf8 -B tools/prepare_github_v33.py check --json
```

`status` reports the selected V33/thesis edition and file presence. `check`
hashes the saved V33/E scientific packages; it does not validate labels or
recompute accuracy. `predict` delegates unchanged to the frozen V33 CLI,
using an [artificial inert request](../data/examples/v33/README.md) by default.
No HTTP request or training is started.

[prepare_github_v33.py](prepare_github_v33.py) verifies the explicitly selected
public copy, including its exact file set, hashes, archives and credential
patterns. Its build command prepares a separate directory; it never publishes.
[Public copy and usage](../audits/v33_github_cleanup_20261110/public_repository/README.md).

Predecessor helpers remain only where retained code imports or binds them.
Historical `project.py` and layout checks describe earlier snapshots; they
can report deliberate removals and old thesis differences after this cleanup.
[Current verification receipt](../audits/v33_github_cleanup_20261110/README.md).
