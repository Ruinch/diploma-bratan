"""Verify the frozen release without loading models or reading request corpora."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path: Path, expected: str) -> None:
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Hash mismatch: {path.relative_to(ROOT.parent)}: {actual}")


def main() -> None:
    evidence = read(ROOT / "release_evidence.json")
    for name, expected in evidence["sha256"].items():
        verify(ROOT / "reports" / name, expected)
    protocol = read(ROOT / "modsec_wp_protocol.json")
    lock = read(ROOT / "modsec_wp_model_lock.json")
    verify(ROOT / "modsec_wp_protocol.json", lock["protocol_sha256"])
    verify(ROOT / "train_modsec_wp.py", lock["training_script_sha256"])
    verify(ROOT / "prepare_modsec_wp.py", protocol["sha256"]["preparation_code"])
    verify(ROOT / "freeze_modsec_wp.py", protocol["sha256"]["freeze_code"])
    verify(ROOT / "requirements.txt", protocol["sha256"]["requirements"])
    verify(ROOT / "artifacts/modsec_wp_models.joblib", lock["model_artifact_sha256"])
    verify(ROOT / "reports/modsec_wp_preparation.json", protocol["sha256"]["preparation_report"])
    final = read(ROOT / "reports/modsec_wp_final_results.json")
    assert final["protocol_sha256"] == digest(ROOT / "modsec_wp_protocol.json")
    assert final["model_lock_sha256"] == digest(ROOT / "modsec_wp_model_lock.json")
    audit = read(ROOT / "reports/modsec_wp_uncertainty_audit.json")
    for key, path in (
        ("protocol_sha256", ROOT / "modsec_wp_protocol.json"),
        ("model_lock_sha256", ROOT / "modsec_wp_model_lock.json"),
        ("final_results_sha256", ROOT / "reports/modsec_wp_final_results.json"),
    ):
        verify(path, audit["provenance"][key])
    external = read(ROOT / "reports/atrdf_transfer_results.json")["provenance"]
    verify(ROOT / "atrdf_transfer_protocol.json", external["transfer_protocol_sha256"])
    assert external["model_artifact_sha256"] == lock["model_artifact_sha256"]
    verify(ROOT / "modsec_wp_model_lock.json", external["model_lock_sha256"])
    plot = read(ROOT.parent / "thesis/figures/plot_data.json")["provenance"]
    verify(ROOT / "reports/modsec_wp_uncertainty_audit.json", plot["audit_sha256"])
    assert plot["predictions_sha256"] == audit["provenance"]["final_predictions_sha256"]
    assert plot["labels_sha256"] == protocol["sha256"]["final_test_labels"]
    config = read(ROOT / "shadow/runtime_config.json")
    verify(ROOT / "artifacts/modsec_wp_models.joblib", config["model_artifact_sha256"])
    verify(ROOT / "modsec_wp_model_lock.json", config["model_lock_sha256"])
    verify(ROOT / "reports/modsec_wp_uncertainty_audit.json", config["uncertainty_audit_sha256"])
    assert config["blocking_enabled"] is False and config["mode"] == "observe"
    bench = read(ROOT / "shadow/benchmark_result.json")
    verify(ROOT / "shadow/runtime.py", bench["runtime_sha256"])
    verify(ROOT / "shadow/cli.py", bench["cli_sha256"])
    assert bench["model_sha256"] == lock["model_artifact_sha256"]
    assert bench["input_file_sha256"] == protocol["sha256"]["final_test_inputs"]
    staged = read(ROOT / "v2/staged_audit.json")
    verify(ROOT / "v2/source_manifest.json", staged["provenance"]["source_manifest_sha256"])
    verify(ROOT / "v2/protocol_v2.json", staged["provenance"]["protocol_sha256"])
    verify(ROOT / "v2/prepare_atrdf4.py", staged["preparation_script_sha256"])
    assert staged["status"] == "staged_not_ready"
    print("Frozen code, model, reports, figure provenance and observation configuration verified.")
    print("No final-test labels opened; no fitting or evaluation performed.")


if __name__ == "__main__":
    main()
