"""Verify published exploratory files and their recorded provenance, without pickle.

This verifies integrity and agreement of the source-labelled experiment records.
It does not reannotate data, regenerate predictions, retrain a model or certify a
fresh independently reviewed final test. The manifest itself is trusted through
the repository history; these checks are not a digital signature.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STATUS = "completed_source_label_exploratory_comparison"
SEEDS = frozenset(("17", "42", "73"))
CLASSES = frozenset(("normal", "sqli", "xss", "command_injection", "path_traversal"))
SCIENCE_RUNNER = "practice/exploratory/run.py"


class VerificationError(ValueError):
    pass


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise VerificationError(reason)


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def valid_hash(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def project_file(name: object) -> Path:
    require(isinstance(name, str) and bool(name) and "\\" not in name,
            "published paths must be nonempty project-relative paths with forward slashes")
    part = Path(name)
    require(not part.is_absolute() and not part.drive and ".." not in part.parts,
            f"published path escapes the project: {name}")
    resolved = (ROOT / part).resolve()
    require(resolved.is_relative_to(ROOT), f"published path resolves outside the project: {name}")
    require(resolved.is_file(), f"published file is missing: {name}")
    return resolved


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    def invalid_constant(_: str):
        raise VerificationError("non-finite JSON values are forbidden")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs,
                           parse_constant=invalid_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise VerificationError(f"malformed UTF-8 JSON: {path.name}") from exc
    require(isinstance(value, dict), f"JSON root must be an object: {path.name}")
    return value


def mapping(value: object, name: str) -> dict:
    require(isinstance(value, dict) and bool(value), f"missing or malformed {name}")
    return value


def zero_reviews(value: object) -> bool:
    return type(value) is int and value == 0


def positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def exploratory_scope(value: dict, name: str) -> None:
    require(zero_reviews(value.get("independent_human_review_count")),
            f"{name} must record zero independent project human reviews")
    require(value.get("fresh_final") is False, f"{name} must not claim a fresh final test")
    require(value.get("blocking_enabled") is False, f"{name} must keep blocking disabled")


def verify(manifest_path: Path = HERE / "release_evidence.json") -> dict:
    manifest_path = manifest_path.resolve()
    require(manifest_path.is_relative_to(ROOT) and manifest_path.is_file(),
            "the release manifest is missing or outside the project")
    manifest = read_json(manifest_path)
    require(manifest.get("status") == STATUS, "release status differs from the completed exploratory comparison")
    exploratory_scope(manifest, "release manifest")
    require(type(manifest.get("primary_seed")) is int and manifest["primary_seed"] == 17,
            "the published primary demonstration seed must remain 17")
    recorded = mapping(manifest.get("file_sha256"), "file_sha256 manifest")
    resolved, observed = {}, {}
    for name, expected in recorded.items():
        require(valid_hash(expected), f"malformed file checksum: {name}")
        path = project_file(name)
        require(path not in resolved.values(), f"duplicate resolved published file: {name}")
        observed[name] = sha256(path)
        require(observed[name] == expected, f"published file checksum differs: {name}")
        resolved[name] = path

    def published(name: object) -> Path:
        require(isinstance(name, str) and name in resolved,
                f"provenance file is missing from file_sha256: {name}")
        return resolved[name]

    provenance = mapping(manifest.get("provenance"), "provenance")
    documents = {}
    for role in ("model_lock", "data_lock", "results", "http_benchmark", "reporting_repair"):
        documents[role] = read_json(published(provenance.get(role + "_path")))
    frozen_runner = published(provenance.get("frozen_training_runner_path"))
    published(SCIENCE_RUNNER)
    published("practice/exploratory/protocol.json")
    published("practice/exploratory/runtime.py")
    published("practice/exploratory/verify_release.py")
    lock, data, results = documents["model_lock"], documents["data_lock"], documents["results"]
    repair, http = documents["reporting_repair"], documents["http_benchmark"]

    require(lock.get("status") == "source_label_exploratory_fit_complete",
            "model lock does not record the completed source-labelled fitting")
    require(lock.get("blocking_enabled") is False and lock.get("primary_demonstration_seed") == 17,
            "model lock changed the observation scope or primary seed")
    require(valid_hash(lock.get("data_lock_sha256")) and
            lock["data_lock_sha256"] == observed[provenance["data_lock_path"]],
            "published data lock differs from the model's original training lock")
    require(zero_reviews(data.get("independent_human_review_count")) and
            data.get("fresh_sealed_final") is False,
            "data lock must retain zero project human reviews and a non-fresh final")
    counts = mapping(data.get("role_counts"), "data role counts")
    require(set(counts) == {"fit", "selection", "calibration", "holdout_inputs"} and
            all(positive_int(count) for count in counts.values()), "malformed frozen data role counts")
    raw_files = mapping(data.get("file_sha256"), "original raw role/evidence hashes")
    require(all(valid_hash(value) for value in raw_files.values()), "malformed recorded raw data checksum")

    original_code = mapping(lock.get("code_sha256"), "model-lock scientific code hashes")
    require(data.get("code_sha256") == original_code, "data and model locks disagree on training code")
    require(valid_hash(original_code.get(SCIENCE_RUNNER)) and
            sha256(frozen_runner) == original_code[SCIENCE_RUNNER] == repair.get("frozen_training_runner_sha256"),
            "preserved original training runner differs from the original model lock or reporting repair")
    require(observed[SCIENCE_RUNNER] == repair.get("reporting_runner_sha256"),
            "current reporting runner differs from the documented reporting repair")
    for name, expected in original_code.items():
        require(valid_hash(expected), f"malformed original scientific code checksum: {name}")
        if name != SCIENCE_RUNNER:
            published(name)
            require(observed[name] == expected, f"fitted scientific code changed: {name}")
    require(lock.get("protocol_sha256") == data.get("protocol_sha256") ==
            observed["practice/exploratory/protocol.json"], "the frozen experiment protocol changed")
    original_predictions = provenance.get("original_saved_predictions_sha256")
    require(valid_hash(original_predictions) and original_predictions == repair.get("saved_predictions_sha256"),
            "recorded original saved-prediction checksum differs from the reporting repair")

    models = mapping(manifest.get("models"), "published model mapping")
    locked_artifacts = mapping(lock.get("artifacts"), "original model artifact mapping")
    require(set(models) == SEEDS == set(locked_artifacts), "all three originally fitted model seeds must be published")
    for seed, reference in models.items():
        reference = mapping(reference, f"published model {seed}")
        artifact = published(reference.get("path"))
        original = mapping(locked_artifacts[seed], f"original model {seed}")
        require(valid_hash(reference.get("sha256")) and
                reference["sha256"] == observed[reference["path"]] == original.get("sha256"),
                f"published model differs from originally fitted seed {seed}")
        require(positive_int(original.get("bytes")) and artifact.stat().st_size == original["bytes"],
                f"published model byte count differs from originally fitted seed {seed}")
    primary = mapping(manifest.get("primary_model"), "primary_model")
    require(primary.get("path") == models["17"]["path"] and
            primary.get("sha256") == models["17"]["sha256"],
            "the primary model differs from published seed 17")

    require(results.get("status") == STATUS, "results do not record the completed exploratory comparison")
    exploratory_scope(results, "results")
    support = mapping(results.get("source_support"), "holdout source support")
    require(set(support) == CLASSES and all(positive_int(count) for count in support.values()) and
            sum(support.values()) == counts["holdout_inputs"],
            "results class support differs from the recorded holdout size or target classes")
    seeds = mapping(results.get("seed_results"), "seed results")
    require(set(seeds) == SEEDS, "results must include the same three fitted seeds")
    for seed, seed_result in seeds.items():
        require(isinstance(seed_result, dict) and set(mapping(seed_result.get("models"), f"seed {seed} models")) ==
                {"strong", "deterministic", "bayesian"}, f"results omit a matched comparison model for seed {seed}")

    require(http.get("status") == "exploratory_latency_measurement_not_detection_validation" and
            http.get("label_status") == "source_label_exploratory" and http.get("blocking_enabled") is False,
            "HTTP benchmark changed the exploratory observation scope")
    require(http.get("model_sha256") == primary["sha256"] and
            http.get("runtime_sha256") == observed["practice/exploratory/runtime.py"],
            "HTTP benchmark refers to another model or runtime version")
    require(positive_int(http.get("repeats")) and positive_int(http.get("workload_rows")),
            "malformed HTTP benchmark workload or repetitions")
    latency = mapping(http.get("latency"), "HTTP head latency")
    require({"deterministic", "bayesian"}.issubset(latency), "HTTP benchmark omits a matched head")
    for head, values in latency.items():
        require(isinstance(values, dict) and values.get("count") == http["repeats"] * http["workload_rows"],
                f"HTTP benchmark measured count differs for {head}")
        quantiles = [values.get(key) for key in ("p50_ms", "p95_ms", "p99_ms")]
        require(all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in quantiles) and
                quantiles == sorted(quantiles), f"malformed HTTP latency quantiles for {head}")

    return {"status": "verified_exploratory_release", "published_files_checked": len(recorded),
            "model_seeds": sorted(models, key=int), "primary_seed": 17,
            "independent_human_review_count": 0, "fresh_final": False, "blocking_enabled": False,
            "raw_data_regenerated": False, "original_prediction_bytes_rechecked": False,
            "scope": "published file integrity and recorded provenance links; no reannotation, retraining or fresh-test certification"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "release_evidence.json")
    args = parser.parse_args()
    try:
        result = verify(args.manifest)
    except (VerificationError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "rejected", "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
