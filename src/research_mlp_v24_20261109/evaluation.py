"""Write-once V24 calibration, followed by the opened diagnostic evaluation.

All three seeds must finish training before any temperature is fitted; all
temperatures and model locks must finish before diagnostic predictions begin.
The historical LR reference is deliberately outside this module's scope.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import common, metrics, modeling


CHUNK = 512
DRAWS = 64
BANK_SEED = 7151
DROPOUT = 0.1
ROLES = ("internal", "external")


def _training_state(seed=None):
    cfg = common.check_protocol()
    protocol_sha = common.sha(common.RUN / "PROTOCOL.json")
    path = common.physical(common.RUN / "TRAINING_COMPLETE.json")
    complete = common.read(path)
    if complete["protocol_sha256"] != protocol_sha:
        raise ValueError("Training receipt belongs to another protocol")
    if set(complete["seeds"]) != {str(s) for s in common.SEEDS}:
        raise ValueError("All three registered training seeds are required")
    if seed is not None and seed not in common.SEEDS:
        raise ValueError("Unregistered seed")
    selected = common.SEEDS if seed is None else (seed,)
    for number in selected:
        folder = common.physical(common.MODEL / f"seed{number}")
        record = complete["seeds"][str(number)]
        result_path = folder / "train_results.json"
        if common.sha(result_path) != record["train_results_sha256"]:
            raise ValueError("Changed training results")
        result = common.read(result_path)
        if result["seed"] != number or result["protocol_sha256"] != protocol_sha or set(result["arms"]) != {"plain", "dropout"}:
            raise ValueError("Wrong seed/protocol/arms in training results")
        for arm, dropout in (("plain", 0.0), ("dropout", DROPOUT)):
            model_path = common.physical(folder / (arm + ".npz"))
            digest = common.sha(model_path)
            if digest != record[arm + "_sha256"] or digest != result["arms"][arm]["weights_sha256"]:
                raise ValueError("Selected checkpoint changed: " + arm)
            if result["arms"][arm]["dropout_training"] != dropout:
                raise ValueError("Wrong training dropout setting")
        plain, dropout = result["arms"]["plain"], result["arms"]["dropout"]
        for key in ("initial_weights_sha256", "epoch_order_sha256", "updates", "epochs_completed"):
            if plain[key] != dropout[key]:
                raise ValueError("Paired training condition differs: " + key)
    return cfg, complete


def _role(role):
    """Align V17 records to the sealed cache; export only opaque numeric IDs."""
    if role not in ("calibration", *ROLES):
        raise ValueError("This module does not load fit or private closed roles")
    from src.research_v17_20261104 import cache as old_cache
    from src.research_v17_20261104 import common as old_common

    reuse = common.read(common.RUN / "REUSE.json")
    folder = common.PARENT / "cache" / role
    index_path = folder / "INDEX.json"
    index = common.read(index_path)
    expected = reuse["roles"][role]
    if common.sha(index_path) != expected["index_sha256"] or index["matrices"]["prefix"] != expected["matrix"]:
        raise ValueError("Reused role cache binding changed: " + role)
    rows = old_common.records(role)
    _, labels = old_common.prior.arrays(rows)
    original_ids = [row["id"] for row in rows]
    if index["ids"] != original_ids or index["labels"] != labels.tolist():
        raise ValueError("Request IDs/labels do not align with cache: " + role)
    if len(set(original_ids)) != len(rows):
        raise ValueError("Duplicate request identity in role")
    x = old_cache.load(folder / "prefix", verify=True)
    if x.shape != (len(rows), reuse["feature_dimension"]) or len(rows) != expected["n"]:
        raise ValueError("Reused cache shape differs")
    ids = np.asarray([common.opaque(item) for item in original_ids], dtype="<U64")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Opaque identity collision")
    # Canonical JSON distinguishes structured groups and scalar group types.
    canonical = np.asarray([json.dumps(row["group_id"], sort_keys=True,
                            separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                            for row in rows])
    _, groups = np.unique(canonical, return_inverse=True)
    binding = {"role": role, "rows": len(rows), "dimension": x.shape[1],
               "index_sha256": common.sha(index_path),
               "matrix_metadata_sha256": common.sha(folder / "prefix" / "MATRIX.json"),
               "matrix": index["matrices"]["prefix"],
               "group_rule": "sorted unique canonical JSON(group_id), encoded as nonnegative integers",
               "identity_rule": "SHA256(str(original_id)); no raw request text or IDs exported"}
    return x, np.asarray(labels, dtype=np.int64), ids, groups.astype(np.int64), binding


def predict_all(seed, x):
    """Predict all heads in chunks, sharing selected dropout weights and MC bank."""
    cfg, _ = _training_state(seed)
    if x.ndim != 2 or not x.shape[0]:
        raise ValueError("Nonempty two-dimensional feature matrix required")
    folder = common.MODEL / f"seed{seed}"
    plain = modeling.load_network(folder / "plain.npz", 0.0, seed)
    dropout = modeling.load_network(folder / "dropout.npz", DROPOUT, seed)
    if plain.weights[0].shape[0] != x.shape[1] or dropout.weights[0].shape[0] != x.shape[1]:
        raise ValueError("Checkpoint feature dimension differs")
    n = x.shape[0]
    output = {head + "_raw_p": np.empty((n, 5), dtype=np.float64) for head in common.HEADS}
    output.update(mc_draws=np.empty((DRAWS, n, 5), dtype=np.float64),
                  mi=np.empty(n, dtype=np.float64),
                  predictive_entropy=np.empty(n, dtype=np.float64),
                  expected_entropy=np.empty(n, dtype=np.float64))
    with threadpool_limits(limits=cfg["training"]["blas_threads_per_worker"]):
        for start in range(0, n, CHUNK):
            stop = min(start + CHUNK, n)
            batch = x[start:stop]
            output["plain_raw_p"][start:stop] = plain.predict_proba(batch)
            output["dropout_det_raw_p"][start:stop] = dropout.predict_proba(batch)
            mc = modeling.mc_outputs(dropout, batch, DRAWS, BANK_SEED)
            output["dropout_mc64_raw_p"][start:stop] = mc["probability"]
            output["mc_draws"][:, start:stop] = mc["draws"]
            for key in ("mi", "predictive_entropy", "expected_entropy"):
                output[key][start:stop] = mc[key]
    return output


def _require_absent(paths):
    for path in paths:
        common.physical(path)
        if path.exists():
            raise FileExistsError("Write-once output already exists: " + str(path))


def calibrate_all():
    """Fit three own temperatures per seed, using only the calibration role."""
    _, training = _training_state()
    destinations = [common.RUN / "CALIBRATION_COMPLETE.json"]
    for seed in common.SEEDS:
        destinations.extend(common.MODEL / f"seed{seed}" / name for name in ("CALIBRATION.json", "MODEL_LOCK.json"))
    _require_absent(destinations)
    if (common.RUN / "EVALUATION_STARTED.json").exists() or (common.RUN / "EVALUATION_COMPLETE.json").exists():
        raise ValueError("Calibration cannot follow diagnostic evaluation")
    x, y, _, _, binding = _role("calibration")
    protocol_sha = common.sha(common.RUN / "PROTOCOL.json")
    training_sha = common.sha(common.RUN / "TRAINING_COMPLETE.json")
    seeds = {}
    for seed in common.SEEDS:
        raw = predict_all(seed, x)
        heads = {head: metrics.calibrate(raw[head + "_raw_p"], y) for head in common.HEADS}
        folder = common.MODEL / f"seed{seed}"
        record = {"schema": "v24-own-head-calibration-1", "created_utc": common.now(),
                  "seed": seed, "protocol_sha256": protocol_sha,
                  "training_complete_sha256": training_sha,
                  "selected_checkpoints": training["seeds"][str(seed)],
                  "calibration_cache": binding, "heads": heads,
                  "MC_definition": {"draws": DRAWS, "bank_seed": BANK_SEED,
                                    "temperature_after_probability_mean": True,
                                    "mi_uses_uncalibrated_draws": True}}
        common.write(folder / "CALIBRATION.json", record)
        files = {name: common.sha(folder / name) for name in
                 ("plain.npz", "dropout.npz", "train_results.json", "CALIBRATION.json")}
        common.write(folder / "MODEL_LOCK.json", {
            "schema": "v24-calibrated-model-lock-1", "seed": seed,
            "protocol_sha256": protocol_sha, "files": files,
            "training_complete_sha256": training_sha,
            "source_files": common.check_protocol()["source_files"],
            "dropout_det_and_mc_share_weights": True,
            "no_diagnostic_metric_used_for_calibration": True})
        seeds[str(seed)] = {"calibration_sha256": files["CALIBRATION.json"],
                            "model_lock_sha256": common.sha(folder / "MODEL_LOCK.json")}
        del raw
        print("V24_CALIBRATED", seed, flush=True)
    _training_state()
    common.write(common.RUN / "CALIBRATION_COMPLETE.json", {
        "schema": "v24-calibration-complete-1", "created_utc": common.now(),
        "protocol_sha256": protocol_sha, "training_complete_sha256": training_sha,
        "calibration_cache": binding, "seeds": seeds,
        "all_calibrations_locked_before_diagnostic": True})


def _calibration_state():
    cfg, _ = _training_state()
    complete = common.read(common.RUN / "CALIBRATION_COMPLETE.json")
    if complete["protocol_sha256"] != common.sha(common.RUN / "PROTOCOL.json") or complete["training_complete_sha256"] != common.sha(common.RUN / "TRAINING_COMPLETE.json"):
        raise ValueError("Calibration/protocol/training binding differs")
    if set(complete["seeds"]) != {str(s) for s in common.SEEDS} or not complete["all_calibrations_locked_before_diagnostic"]:
        raise ValueError("All seed calibrations must be completed first")
    temperatures = {}
    for seed in common.SEEDS:
        folder = common.MODEL / f"seed{seed}"
        expected = complete["seeds"][str(seed)]
        if common.sha(folder / "CALIBRATION.json") != expected["calibration_sha256"] or common.sha(folder / "MODEL_LOCK.json") != expected["model_lock_sha256"]:
            raise ValueError("Calibration or model lock changed")
        lock = common.read(folder / "MODEL_LOCK.json")
        if lock["protocol_sha256"] != complete["protocol_sha256"] or lock["seed"] != seed:
            raise ValueError("Wrong model lock")
        for name, digest in lock["files"].items():
            if name not in ("plain.npz", "dropout.npz", "train_results.json", "CALIBRATION.json") or common.sha(common.physical(folder / name)) != digest:
                raise ValueError("Changed or unexpected locked model file")
        if set(lock["files"]) != {"plain.npz", "dropout.npz", "train_results.json", "CALIBRATION.json"}:
            raise ValueError("Incomplete calibrated model lock")
        calibration = common.read(folder / "CALIBRATION.json")
        if calibration["seed"] != seed or calibration["protocol_sha256"] != complete["protocol_sha256"] or set(calibration["heads"]) != set(common.HEADS):
            raise ValueError("Wrong calibration heads/seed/protocol")
        temperatures[seed] = {head: calibration["heads"][head]["temperature"] for head in common.HEADS}
    return cfg, complete, temperatures


def evaluate_all():
    """Persist all 64 numeric draws and metrics for two already-opened roles."""
    _, calibration, temperatures = _calibration_state()
    directory = common.physical(common.RUN / "evaluation")
    paths = [common.RUN / "EVALUATION_STARTED.json", common.RUN / "EVALUATION_COMPLETE.json"]
    for role in ROLES:
        for seed in common.SEEDS:
            paths.extend(directory / f"{role}_seed{seed}.{suffix}" for suffix in ("npz", "json"))
    _require_absent(paths)
    calibration_sha = common.sha(common.RUN / "CALIBRATION_COMPLETE.json")
    common.write(common.RUN / "EVALUATION_STARTED.json", {
        "created_utc": common.now(), "protocol_sha256": calibration["protocol_sha256"],
        "calibration_complete_sha256": calibration_sha,
        "models": calibration["seeds"], "roles": ROLES,
        "opened_development_roles_not_new_closed_test": True})
    files, role_bindings = {}, {}
    for role in ROLES:
        x, y, ids, groups, binding = _role(role)
        role_bindings[role] = binding
        for seed in common.SEEDS:
            arrays = predict_all(seed, x)
            arrays.update(labels=y, ids=ids, groups=groups)
            heads = {}
            for head in common.HEADS:
                raw = arrays[head + "_raw_p"]
                calibrated = metrics.temperature(raw, temperatures[seed][head])
                arrays[head + "_p"] = calibrated
                item = {"raw": metrics.basic(y, raw), "calibrated": metrics.basic(y, calibrated)}
                if head == "dropout_mc64":
                    item["review80"] = {"MI": metrics.review(y, raw, arrays["mi"], ids),
                                        "MSP": metrics.review(y, raw, 1 - raw.max(axis=1), ids)}
                else:
                    item["review80"] = metrics.review(y, raw, 1 - raw.max(axis=1), ids)
                heads[head] = item
            basename = role + "_seed" + str(seed)
            numeric, report = directory / (basename + ".npz"), directory / (basename + ".json")
            common.save_npz(numeric, **arrays)
            common.write(report, {"schema": "v24-opened-evaluation-1", "role": role, "seed": seed,
                "created_utc": common.now(), "protocol_sha256": calibration["protocol_sha256"],
                "calibration_complete_sha256": calibration_sha,
                "model_lock_sha256": calibration["seeds"][str(seed)]["model_lock_sha256"],
                "numeric_sha256": common.sha(numeric), "cache": binding, "heads": heads,
                "review_rule": "review floor(0.2*N); accept remaining; ascending uncertainty then opaque SHA256 ID",
                "MI_MSP_use_identical_raw_MC_probability": True,
                "opened_development_not_closed_external_test": True})
            files[numeric.name], files[report.name] = common.sha(numeric), common.sha(report)
            print("V24_EVALUATED", role, seed, len(y), flush=True)
            del arrays
        del x
    _calibration_state()
    if common.sha(common.RUN / "CALIBRATION_COMPLETE.json") != calibration_sha:
        raise ValueError("Calibration completion changed during evaluation")
    common.write(common.RUN / "EVALUATION_COMPLETE.json", {
        "schema": "v24-evaluation-complete-1", "created_utc": common.now(),
        "protocol_sha256": calibration["protocol_sha256"],
        "calibration_complete_sha256": calibration_sha,
        "models": calibration["seeds"], "files": files, "roles": role_bindings,
        "head_seed_role_records": len(common.HEADS) * len(common.SEEDS) * len(ROLES),
        "new_closed_test": False, "LR_reference_included": False,
        "training_data_or_thresholds_changed_after_diagnostic": False})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    arguments = parser.parse_args()
    calibrate_all() if arguments.stage == "calibrate" else evaluate_all()
