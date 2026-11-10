"""Current V33 entry point: recorded status, artifact hashes and existing inference.

The frozen scientific implementation remains in its original paths. This file
does not train, write artifacts, promote a model, or replace historical checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EDITION = ROOT / "audits/thesis_v33_revision_e_20261110/THESIS_EDITION_E.json"
SCIENTIFIC_SEAL = ROOT / "audits/last_layer_laplace_v33_20261110/FINAL_SEAL.json"
PRIMARY = ROOT / "audits/thesis_v33_revision_e_20261110/PRIMARY_EXPERIMENT.json"
EXAMPLE = ROOT / "data/examples/v33/request_normal.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def project_file(name: str) -> Path:
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Artifact escapes workspace: {name}")
    return path


def status() -> dict:
    edition, primary = read(EDITION), read(PRIMARY)
    required = [
        edition["canonical_source"], *edition["outputs"],
        "experiments/last_layer_laplace_v33_20261110/PROTOCOL_LOCK.json",
        "experiments/last_layer_laplace_v33_20261110/TRAINING_COMPLETE.json",
        "experiments/last_layer_laplace_v33_20261110/CALIBRATION_COMPLETE.json",
        "models/last_layer_laplace_v33_20261110/hidden_dropout_seed17/posterior.npz",
        "tools/predict_http_v33.py", EXAMPLE.relative_to(ROOT).as_posix(),
    ]
    missing = [name for name in required if not project_file(name).is_file()]
    return {
        "experiment": edition["primary_experiment"],
        "representation": primary["primary_representation"],
        "posterior_head": primary["primary_head"],
        "ordinary_control": primary["ordinary_control"],
        "thesis": {"language": "English", "edition": "E", "pages": edition["pages"],
                   "references": edition["references"], "source": edition["canonical_source"],
                   "outputs": list(edition["outputs"])},
        "listed_artifacts_present": not missing,
        "missing_artifacts": missing,
        "integrity_verified_by_status": False,
        "scope": "Recorded V33/E selection and listed file presence only; use check for sealed V33/E hashes and predict for operational validation.",
        "new_closed_test": edition["new_closed_test"],
    }


def check() -> dict:
    manifest_before = {p: digest(p) for p in (SCIENTIFIC_SEAL, EDITION)}
    seal, edition = read(SCIENTIFIC_SEAL), read(EDITION)
    groups = {
        "V33_scientific_seal": seal["scientific_files"],
        "thesis_E_edition": edition["edition_files"],
        "canonical_thesis": {edition["canonical_source"]: edition["canonical_source_sha256"]},
        "thesis_outputs": edition["outputs"],
    }
    bindings: dict[str, str] = {}
    for group, values in groups.items():
        if not isinstance(values, dict) or not values:
            raise ValueError(f"Empty or invalid binding group: {group}")
        for name, expected in values.items():
            if not isinstance(name, str) or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"Invalid binding in {group}")
            if name in bindings and bindings[name] != expected:
                raise ValueError(f"Conflicting checksums: {name}")
            project_file(name)
            bindings[name] = expected
    failures = []
    for name, expected in sorted(bindings.items()):
        try:
            if digest(project_file(name)) != expected:
                failures.append({"path": name, "error": "checksum mismatch"})
        except OSError as error:
            failures.append({"path": name, "error": str(error)})
    for path, expected in manifest_before.items():
        if digest(path) != expected:
            failures.append({"path": path.relative_to(ROOT).as_posix(), "error": "manifest changed during check"})
    return {
        "status": "passed" if not failures else "failed",
        "groups": {name: len(values) for name, values in groups.items()},
        "declared_file_references": sum(map(len, groups.values())),
        "unique_files_checked": len(bindings),
        "matched_unique_files": len(bindings) - len([f for f in failures if f["path"] in bindings]),
        "failures": failures,
        "manifest_sha256": {p.relative_to(ROOT).as_posix(): h for p, h in manifest_before.items()},
        "scope": "Saved byte bindings for V33 and thesis E only. Navigation snapshots and historical preservation chains are separate. No fitting, inference, or metric recomputation; manifests are not an external signed trust root.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("status", "Show current recorded V33/thesis state"),
                            ("check", "Verify sealed V33 and thesis E bytes")):
        child = commands.add_parser(name, help=help_text)
        child.add_argument("--json", action="store_true")
    predict = commands.add_parser("predict", help="Run the existing frozen offline V33 CLI")
    predict.add_argument("input", nargs="?", type=Path, default=EXAMPLE)
    predict.add_argument("--representation", default="hidden_dropout_seed17")
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            request = args.input.expanduser().resolve()
            return subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT / "tools/predict_http_v33.py"),
                                   str(request), "--representation", args.representation], cwd=ROOT, check=False).returncode
        result = status() if args.command == "status" else check()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "status":
            print(f"V33: {result['representation']}; shared MAP / {result['posterior_head']}.")
            print(f"Thesis E: English, {result['thesis']['pages']} pages, {result['thesis']['references']} references.")
            print(f"Listed artifacts present: {result['listed_artifacts_present']}. Byte integrity: run check.")
            for name in result["missing_artifacts"]:
                print(f"Missing: {name}")
        else:
            print(f"V33/E {result['status']}: {result['matched_unique_files']}/{result['unique_files_checked']} unique files; "
                  f"{result['declared_file_references']} declared references.")
            for failure in result["failures"]:
                print(f"{failure['path']}: {failure['error']}")
        return int(not result["listed_artifacts_present"]) if args.command == "status" else int(bool(result["failures"]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"V33 error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
