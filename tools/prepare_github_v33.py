"""Build or inspect the explicitly selected V33 public research supplement.

No Git, network calls, training, deletions, or modification of frozen inputs.
The public folder is a new artifact, not a portable full-detector release.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
STAGE = "audits/v33_github_cleanup_20261110"
DEFAULT_OUTPUT = ROOT / STAGE / "public_repository"
V33 = "last_layer_laplace_v33_20261110"
EDITION = "audits/thesis_v33_revision_e_20261110"
DEPENDENCIES = STAGE + "/SOURCE_SELECTION.json"
LIMIT = 100 * 1024 * 1024
REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024)
TEXT_SUFFIXES = {".py", ".md", ".json", ".tex", ".bib", ".txt", ".svg"}
SECRET_PATTERNS = {
    "private-key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "github-token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,})\b"),
    "aws-access-key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "openai-token": re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b"),
    "slack-token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    "long-credential-assignment": re.compile(r'''(?i)\b(?:api[_-]?key|access[_-]?token|client[_-]?secret|password|passwd)\s*[:=]\s*['"][^'"\r\n]{12,}['"]'''),
    "local-user-path": re.compile(r"(?i)(?:C:[\\/]+Users[\\/]+|/Users/|/home/)[A-Za-z][A-Za-z0-9_.-]*"),
}
SENSITIVE_NAME = re.compile(r"(?i)(?:^|/)(?:\.env(?:\..*)?|id_rsa|id_ed25519|credentials(?:\..*)?|secrets?(?:\..*)?)$")


def dump(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def relative_name(value):
    p = PurePosixPath(value)
    if p.is_absolute() or not p.parts or any(x in {"..", "."} for x in p.parts) or "\\" in value or ":" in value:
        raise ValueError("Unsafe package-relative path")
    return p.as_posix()


def physical(path, root, *, missing=False):
    """Check every component before access, without traversing a reparse point."""
    path, root = Path(os.path.abspath(path)), Path(os.path.abspath(root))
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        raise ValueError("Path leaves the intended workspace") from None
    for ancestor in reversed(root.parents):
        info = ancestor.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & REPARSE:
            raise ValueError("A publication root ancestor is a reparse point")
    current = root
    for part in (None, *parts):
        if part is not None:
            current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if missing:
                continue
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & REPARSE:
            raise ValueError("Reparse point is excluded: " + current.relative_to(root).as_posix())
    return path


def read_source(name):
    path = physical(ROOT / relative_name(name), ROOT)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise ValueError("A selected source is not a regular single-link file: " + name)
    return path.read_bytes()


def read_json(name):
    return json.loads(read_source(name).decode("utf-8"))


def scan_text(name, data):
    """Report categories and line numbers only; never echo a possible secret."""
    if Path(name).suffix.lower() not in TEXT_SUFFIXES and Path(name).name not in {".gitignore", ".gitattributes"}:
        return []
    try:
        content = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return [{"path": name, "category": "non-UTF8-text"}]
    found = []
    for key, pattern in SECRET_PATTERNS.items():
        for match in pattern.finditer(content):
            found.append({"path": name, "category": key, "line": content.count("\n", 0, match.start()) + 1})
    return found


def scan_zip(name, data):
    findings, members = [], []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            member_name = relative_name(member.filename.rstrip("/"))
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode) or member.flag_bits & 1 or member.file_size > LIMIT:
                raise ValueError("Excluded archive member in " + name)
            if member.is_dir():
                continue
            if SENSITIVE_NAME.search(member_name):
                findings.append({"path": name + "!" + member_name, "category": "sensitive-filename"})
            payload = archive.read(member)
            findings.extend(scan_text(name + "!" + member_name, payload))
            members.append({"path": member_name, "bytes": len(payload), "sha256": digest(payload)})
    return findings, members


def source_names():
    review = read_json(DEPENDENCIES)
    names = set(review["source_import_closure_files"])
    names.update("src/research_laplace_v33_20261110/" + n for n in (
        "__init__.py", "common.py", "data.py", "evaluation.py", "modeling.py", "runner.py", "test_laplace.py", "training.py"))
    names.update({"tools/predict_http_v27.py", "tools/predict_http_v28.py", "tools/predict_http_v33.py"})
    # Windows recorded Features.py/features.py as aliases of the same file.
    names.discard("src/request_features_v17_20261104/Features.py")
    for name in tuple(names):
        parts = PurePosixPath(name).parts[:-1]
        for end in range(1, len(parts) + 1):
            init = "/".join(parts[:end]) + "/__init__.py"
            if (ROOT / init).is_file():
                names.add(init)
    return sorted(names)


def public_readme():
    return """# Bayesian Web Attack Detection: V33 _(diploma-bratan / public_repository)_

English diploma thesis and research source for last-layer Laplace uncertainty.

Author: Ersainov Ramazan, Astana IT University.
`public_repository` is the prepared public supplement of the local `diploma-bratan`
research project; a GitHub repository name and URL have not been assigned here.

## Table of Contents

- [Install](#install)
- [Usage](#usage)
- [Thesis](#thesis)
- [Main result](#main-result)
- [Research code](#research-code)
- [Package verification](#package-verification)
- [Contributing](#contributing)
- [License](#license)

## Install

Reading the PDF or compiling the Overleaf ZIP requires no Python installation.
For the optional mathematical example, use Python with NumPy and SciPy:

```powershell
python -m pip install numpy scipy
```

This installation command was not executed during publication preparation.
The existing environment was used for verification; clean installation and
the full pinned detector environment have not been validated.

## Usage

Run from the package root. The unchanged mathematical core can compute
five-class softmax probabilities from a hidden representation:

```python
import numpy as np
from src.research_laplace_v33_20261110.modeling import design, theta_probabilities

z = design(np.zeros((1, 64)))
probabilities = theta_probabilities(np.zeros((4, 65)), z)
print(probabilities)  # five equal probabilities
```

The 13 existing synthetic mathematical checks can run without the corpus:

```powershell
python -B -m unittest src.research_laplace_v33_20261110.test_laplace -q
```

They verify the objective derivatives, sampling orientation, common draws,
strict factorization and MAP convergence using artificial arrays only.

## Thesis

- [English PDF, 63 pages](thesis/Thesis_V33_Ersainov_Ramazan.pdf)
- [Complete Overleaf archive](thesis/overleaf_v33_thesis_E.zip)
- [Canonical LaTeX source](thesis/thesis_en.tex)
- [Verified bibliography: uncertainty](references/references_uq.json) and [security/software](references/references_security.json), 53 cited sources

Upload the ZIP to Overleaf, select `main.tex` and pdfLaTeX. The bibliography
and all five figures are included. For the unpacked sources, run pdfLaTeX and
BibTeX from `thesis/`, using `thesis_en` as the document name.

## Main result

V33 compares ordinary MAP and Laplace at the same refined parameter point,
using a fixed seed-17 encoder. Other encoders are sensitivity analyses.
The five classes are normal, SQL injection, XSS, command injection, and path traversal.

On the previously opened external set of 2,060 requests, with the same fixed1.5 policy:

| Method | Accuracy | Missed attacks | False alarms |
| --- | ---: | ---: | ---: |
| Ordinary MAP | 95.7282% | 63 | 15 |
| Laplace MC64 | 95.9709% | 59 | 15 |

Raw argmax shows no accuracy advantage. With 20% human review, MC64 mutual
information leaves 23 errors, versus 16 for ordinary confidence (MSP).
Practical uncertainty improvement has not been established. No new closed
test exists, and the opened external set has no path traversal cases.
V33 was selected retrospectively for the thesis; automatic blocking is not approved.

[Aggregate results](results/v33_results.json) and [method settings](results/v33_protocol_summary.json).

![External policy comparison](figures/external_map_mc64_probabilities.png)
![Review budget](figures/primary_fixed_budget_review.png)

## Research code

The [original V33 package](src/research_laplace_v33_20261110/README.md) includes
the unchanged objective, Hessian, MAP refinement, posterior sampling, training
and evaluation code. Earlier source modules are included because V33 imports
them; their version numbers do not make them separate selected thesis models.
[Source provenance](SOURCE_PROVENANCE.json) records original hashes.

[requirements.lock.txt](requirements.lock.txt) records the author's existing
Python environment; a clean installation of that environment is not claimed.

This public supplement omits raw requests, author/private labels, row-level
predictions, fitted encoders, trained posterior packages, and local caches.
Full HTTP inference, numerical replay on the corpus, and retraining require
those permitted local inputs and their pinned environment. The original
pipeline also contains absolute environment bindings. Included CLI sources
document that pipeline; they are not an independently runnable detector here.
The artificial [GET /health example](data/examples/v33/request_normal.json)
is an inert input-format illustration, not a test set.

## Package verification

```powershell
python -B tools/prepare_github_v33.py check --directory . --json
```

This checks the explicit file manifest, SHA-256 hashes, unexpected files,
reparse points, the 100 MiB file limit and high-confidence credential patterns.
The Overleaf ZIP's members are checked separately. No Git or network command
is executed. Hash checks establish preserved bytes, not scientific validity.

## Contributing

Discuss proposed scientific changes with the thesis author. A public contact
channel and pull-request acceptance policy have not been established.
Changes must preserve data roles, original evidence and the distinction between
opened diagnostics and a future closed test. Private requests and labels must
not be submitted with contributions.

## License

Project status is **UNLICENSED**: no project-wide licence has been selected.
No copyright assignment or third-party redistribution rights are implied.
This package does not grant new
rights to third-party material; respective rights holders retain their rights.
Source datasets and their licence obligations are not redistributed.

This folder is a prepared publication candidate. It has no Git metadata.
The local repository's existing Git history/index was not inspected, and
nothing has been uploaded or published.
"""


def selection():
    """Return reviewed bytes and provenance, without including private manifests."""
    outputs, provenance = {}, []

    def copy(source, target=None):
        target = target or source
        data = read_source(source)
        outputs[relative_name(target)] = data
        provenance.append({"path": target, "original_path": source, "sha256": digest(data), "bytes": len(data), "transformed": False})

    for name in source_names():
        copy(name)
    copy("tools/prepare_github_v33.py")
    copy("practice/requirements.lock.txt", "requirements.lock.txt")
    copy("data/examples/v33/request_normal.json")
    copy("thesis/thesis_en.tex")
    copy(EDITION + "/build/diploma_sources.bib", "thesis/diploma_sources.bib")
    copy(EDITION + "/Thesis_V33_Ersainov_Ramazan.pdf", "thesis/Thesis_V33_Ersainov_Ramazan.pdf")
    copy(EDITION + "/overleaf_v33_thesis_E.zip", "thesis/overleaf_v33_thesis_E.zip")
    for name in ("architecture", "policy_accuracy", "external_fixed_confusion", "reliability", "risk_coverage"):
        copy(EDITION + "/figures/" + name + ".pdf", "thesis/figures/" + name + ".pdf")
    for name in ("references_uq.json", "references_security.json"):
        copy(EDITION + "/sources/" + name, "references/" + name)
    for name in ("external_map_mc64_probabilities", "primary_draw_stability", "primary_fixed_budget_review"):
        for extension in (".png", ".svg"):
            copy("experiments/" + V33 + "/figures/" + name + extension, "figures/" + name + extension)
    summary_name = "experiments/" + V33 + "/SUMMARY.json"
    summary = read_json(summary_name)
    representation = "hidden_dropout_seed17"
    roles = {}
    for role, packages in summary["roles"].items():
        record = packages[representation]
        roles[role] = {key: value for key, value in record.items() if key not in {"binding", "inference_cost"}}
    fit = summary["fit"][representation]
    outputs["results/v33_results.json"] = dump({
        "schema": "v33-public-aggregate-results-1", "derived_from_sha256": digest(read_source(summary_name)),
        "primary_representation": representation, "primary_head": summary["primary_head"],
        "fit": {key: fit[key] for key in ("C", "fit_n", "sum_fit_weights", "theta_dimension", "MAP_and_Laplace_share_exact_head", "uncertainty_scope", "jitter_added")},
        "roles": roles, "primary_usefulness": summary["primary_usefulness"],
        "new_closed_test": summary["new_closed_test"], "limits": summary["limits"],
        "per_row_inputs_labels_or_predictions_exported": False})
    protocol_name = "experiments/" + V33 + "/PROTOCOL.json"
    protocol = read_json(protocol_name)
    outputs["results/v33_protocol_summary.json"] = dump({
        "schema": "v33-public-method-settings-1", "original_protocol_sha256": digest(read_source(protocol_name)),
        **{key: protocol[key] for key in ("class_order", "representations", "heads", "training", "posterior", "decision_policy", "objective", "MAP_convergence", "line_search", "sampling", "calibration", "scientific_limits")},
        "full_protocol_and_private_bindings_are_retained_locally": True})
    outputs["README.md"] = public_readme().encode("utf-8")
    outputs["src/research_laplace_v33_20261110/README.md"] = (
        "# Original V33 source\n\n"
        "`modeling.py` implements the five-class reference-softmax weighted-SUM objective, "
        "full Hessian, strict Cholesky factorization, common MAP refinement and Gaussian sampling.\n\n"
        "`common.py`, `data.py`, `training.py`, `evaluation.py`, `runner.py` and `test_laplace.py` "
        "are exact copies of the local research code. Their required source dependencies "
        "are included elsewhere in `src/`. The full pipeline's frozen data/model/protocol "
        "bindings remain local; only mathematical imports and synthetic checks are runnable "
        "without those inputs. See the root README for limitations.\n"
    ).encode("utf-8")
    outputs["SOURCE_PROVENANCE.json"] = dump({
        "schema": "v33-public-source-provenance-1", "copied_files": sorted(provenance, key=lambda x: x["path"]),
        "derived_aggregates": {"results/v33_results.json": {"source": summary_name, "source_sha256": digest(read_source(summary_name))},
                               "results/v33_protocol_summary.json": {"source": protocol_name, "source_sha256": digest(read_source(protocol_name))}},
        "source_closure_review_sha256": digest(read_source(DEPENDENCIES)),
        "historical_Features_case_alias_deduplicated": True,
        "private_data_labels_models_and_row_predictions_excluded": True})
    outputs[".gitattributes"] = b"# Preserve the scientific hashes across checkout platforms.\n* -text\n"
    outputs[".gitignore"] = ignore_allowlist(set(outputs) | {".gitignore", "MANIFEST.json"}).encode("utf-8")
    return outputs


def ignore_allowlist(names):
    directories = set()
    for name in names:
        parts = PurePosixPath(name).parts
        directories.update("/".join(parts[:i]) for i in range(1, len(parts)))
    lines = ["# Explicit V33 publication allowlist. New files require review.", "*", ""]
    for directory in sorted(directories, key=lambda x: (x.count("/"), x)):
        lines.append("!/" + directory + "/")
    lines.extend("!/" + name for name in sorted(names))
    return "\n".join(lines) + "\n"


def validate_bytes(outputs):
    findings, archives = [], {}
    folded = set()
    for name, data in sorted(outputs.items()):
        relative_name(name)
        if name.casefold() in folded:
            raise ValueError("Case-insensitive duplicate publication path")
        folded.add(name.casefold())
        if len(data) > LIMIT or SENSITIVE_NAME.search(name):
            raise ValueError("Excluded publication filename or file size: " + name)
        findings.extend(scan_text(name, data))
        if name.endswith(".zip"):
            extra, members = scan_zip(name, data)
            findings.extend(extra)
            archives[name] = members
        if name.endswith(".py"):
            ast.parse(data.decode("utf-8-sig"), filename=name)
    if findings:
        raise ValueError("Credential/text review findings (values withheld): " + json.dumps(findings))
    return archives


def inventory(root):
    found = {}
    stack = [physical(root, root)]
    while stack:
        directory = stack.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = physical(Path(entry.path), root)
                if entry.is_dir(follow_symlinks=False):
                    if entry.name == ".git":
                        raise ValueError("Git metadata is outside the clean publication folder scope")
                    stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    if path.stat().st_nlink > 1:
                        raise ValueError("Hard-linked file in publication tree")
                    found[path.relative_to(root).as_posix()] = path
                else:
                    raise ValueError("Non-regular publication entry")
    return found


def check(directory):
    directory = Path(os.path.abspath(directory))
    physical(directory, directory)
    manifest_path = physical(directory / "MANIFEST.json", directory)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "v33-publication-manifest-1":
        raise ValueError("Unknown publication manifest")
    expected = manifest["files"]
    paths = inventory(directory)
    actual = set(paths) - {"MANIFEST.json"}
    if actual != set(expected):
        raise ValueError("Missing or unexpected publication files: " + json.dumps({"missing": sorted(set(expected) - actual), "unexpected": sorted(actual - set(expected))}))
    outputs = {}
    for name, reference in expected.items():
        data = paths[relative_name(name)].read_bytes()
        if digest(data) != reference["sha256"] or len(data) != reference["bytes"]:
            raise ValueError("Publication hash mismatch: " + name)
        outputs[name] = data
    archives = validate_bytes(outputs)
    if archives != manifest["archives"]:
        raise ValueError("Archive member manifest mismatch")
    return {"status": "PASS", "files": len(expected), "total_bytes": sum(len(d) for d in outputs.values()),
            "largest_file_bytes": max(map(len, outputs.values())), "max_file_bytes": LIMIT,
            "archive_members": sum(map(len, archives.values())), "credential_pattern_findings": 0,
            "unexpected_files": 0, "reparse_points": 0, "git_or_network_executed": False,
            "portable_full_inference_claimed": False, "git_history_or_index_reviewed": False,
            "manifest_sha256": digest(manifest_path.read_bytes())}


def build(directory):
    directory = Path(os.path.abspath(directory))
    physical(directory, ROOT, missing=True)
    if directory.exists():
        raise FileExistsError("Preserve existing publication folder; use check or a fresh destination")
    outputs = selection()
    archives = validate_bytes(outputs)
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in sorted(outputs.items()):
        target = physical(directory / name, ROOT, missing=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(data)
    manifest = {"schema": "v33-publication-manifest-1", "scope": "V33 public research supplement; permitted source and aggregate evidence",
                "files": {name: {"bytes": len(data), "sha256": digest(data)} for name, data in sorted(outputs.items())},
                "archives": archives, "self_excluded": "MANIFEST.json", "private_raw_data_or_labels_exported": False,
                "trained_models_exported": False, "full_inference_or_retraining_is_portable": False,
                "licence_selected": False, "git_history_or_index_reviewed": False, "published": False}
    with (directory / "MANIFEST.json").open("xb") as handle:
        handle.write(dump(manifest))
    return check(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "check"))
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build(args.directory) if args.command == "build" else check(args.directory)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False) if args.json else "FAIL: " + str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else f"PASS: {result['files']} files, {result['total_bytes']:,} bytes; no Git or upload performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
