"""Verify a prospective reviewed release before fitting; never read final labels.

These checks verify recorded evidence and consistency. They cannot prove that a
person reviewed independently, an application provenance is truthful, or a close
template audit was adequate; a curator remains accountable for those facts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .comparison import CLASSES, request_text


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def checked_reference(reference: dict, base: Path) -> Path:
    path = (base / reference["path"]).resolve()
    if sha256(path) != reference["sha256"]:
        raise ValueError(f"Release file hash changed: {path.name}")
    return path


def visible_key(row: dict) -> str:
    request_text(row)
    text = json.dumps([row["method"].upper(), row["url"], row["body"]],
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_release(path: Path) -> tuple[dict, dict[str, list[dict]], dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if manifest.get("status") != "ready_for_research_fit":
        raise ValueError("Release is not ready: complete independent review and prospective freezing first")
    if manifest.get("protocol_sha256") != sha256(PROTOCOL):
        raise ValueError("Release does not freeze the current research protocol")
    for key in ("permissions_documented", "two_human_reviews_complete", "final_labels_sealed_before_fit"):
        if manifest.get(key) is not True:
            raise ValueError(f"Release gate missing: {key}")
    audit = manifest.get("close_template_audit", {})
    if not audit.get("reviewer_id") or not audit.get("completed_at"):
        raise ValueError("A documented cross-role close-template audit is required")
    checked_reference(audit["evidence"], path.parent)
    if len(manifest.get("sealed_final_labels_sha256", "")) != 64:
        raise ValueError("A separately held final-label hash is required")
    floors = protocol["readiness_floors"]
    apps = {app["application_id"]: app for app in manifest["applications"]}
    if len(apps) < floors["documented_applications_total"]:
        raise ValueError("Insufficient documented applications")
    for app in apps.values():
        if not all(app.get(field) for field in ("name", "version", "collection_process_id", "provenance")):
            raise ValueError("Application version, collection process and provenance must be documented")
    processes = {app["collection_process_id"] for app in apps.values()}
    if len(processes) < floors["independent_collection_processes"]:
        raise ValueError("Insufficient independent collection processes")
    sources = {source["source_id"]: source for source in manifest["sources"]}
    if not sources or any(source.get("permissions_documented") is not True or not source.get("permission_evidence") for source in sources.values()):
        raise ValueError("Every source requires documented permission/license")

    roles, counts = {}, {}
    seen = {key: {} for key in ("visible", "request_id", "split_component_id", "template_lineage_id", "collection_session_id")}
    development_apps, final_apps = set(), set()
    normal_count = 0
    for role in ("fit", "selection", "calibration", "final_inputs"):
        rows = read_jsonl(checked_reference(manifest["roles"][role], path.parent))
        if not rows:
            raise ValueError(f"Role {role} is empty")
        roles[role] = rows
        support = {label: 0 for label in CLASSES}
        lineages = {label: set() for label in CLASSES}
        local_visible, local_ids = set(), set()
        for row in rows:
            key = visible_key(row)
            if key in local_visible or row["request_id"] in local_ids:
                raise ValueError(f"Duplicate unique request in {role}")
            local_visible.add(key)
            local_ids.add(row["request_id"])
            for field in ("request_id", "split_component_id", "template_lineage_id", "collection_session_id", "application_id", "source_id"):
                if not isinstance(row.get(field), str) or not row[field]:
                    raise ValueError(f"Missing documented grouping field: {field}")
            if row["application_id"] not in apps:
                raise ValueError("Unknown application provenance")
            if row["source_id"] not in sources:
                raise ValueError("Unknown source provenance")
            for grouping, value in (("visible", key), ("request_id", row["request_id"]),
                                    *((field, row[field]) for field in ("split_component_id", "template_lineage_id", "collection_session_id"))):
                previous = seen[grouping].setdefault(value, role)
                if previous != role:
                    raise ValueError(f"Cross-role leakage: {grouping} joins {previous} and {role}")
            if role == "final_inputs":
                if any(field in row for field in ("label", "source_label", "source_tag", "reviewer_labels", "prediction")):
                    raise ValueError("Final inputs expose label/prediction fields")
                source = sources[row["source_id"]]
                known_opened = ("modsec", "atrdf", "dataset_3", "dataset_4")
                source_id = row["source_id"].lower()
                if any(name in source_id for name in known_opened) or source.get("historical_opened") is not False or source.get("fresh_after_preregistration") is not True:
                    raise ValueError("Opened/historical source cannot become a fresh prospective final test")
                final_apps.add(row["application_id"])
            else:
                development_apps.add(row["application_id"])
                label = row["label"]
                if label not in CLASSES:
                    raise ValueError("Only independently supported primary labels enter supervised fitting")
                reviewers = row.get("reviewer_ids", [])
                if not isinstance(reviewers, list) or len(reviewers) != 2 or not all(isinstance(r, str) and r.strip() for r in reviewers):
                    raise ValueError("Two distinct recorded human reviewer ids are required")
                reviewers = [reviewer.strip() for reviewer in reviewers]
                if len(set(reviewers)) != 2:
                    raise ValueError("Two distinct recorded human reviewer ids are required")
                if row.get("review_status") not in ("two_human_agree", "adjudicated") or not row.get("label_evidence"):
                    raise ValueError("Final label and review evidence are missing")
                adjudicator = row.get("adjudicator_id")
                if row["review_status"] == "adjudicated" and (
                    not isinstance(adjudicator, str) or not adjudicator.strip() or adjudicator.strip() in reviewers):
                    raise ValueError("Adjudication requires a distinct third recorded reviewer")
                support[label] += 1
                lineages[label].add(row["template_lineage_id"])
                normal_count += int(label == "normal")
        if role != "final_inputs":
            for label in CLASSES:
                if support[label] < floors["development_unique_requests_per_class_per_role"]:
                    raise ValueError(f"Insufficient independently reviewed {label} support in {role}")
                if len(lineages[label]) < floors["confirmed_template_lineages_per_class_per_role"]:
                    raise ValueError(f"Insufficient confirmed {label} families in {role}")
        counts[role] = {"requests": len(rows), "class_support": support if role != "final_inputs" else "sealed",
                        "class_lineages": {label: len(values) for label, values in lineages.items()} if role != "final_inputs" else "sealed"}
    if development_apps & final_apps:
        raise ValueError("Final application overlaps development")
    if len({row["split_component_id"] for row in roles["final_inputs"]}) < 2:
        raise ValueError("Final inputs need at least two independent components for the prespecified cluster bootstrap")
    if len(final_apps) < floors["fresh_final_applications"] or any(apps[app].get("fresh_final") is not True for app in final_apps):
        raise ValueError("Final data need a fresh, fully withheld documented application")
    if normal_count < floors["independently_reviewed_normal_development_total"]:
        raise ValueError("Insufficient reviewed ordinary traffic")
    return manifest, roles, {"status": "recorded_release_checks_pass", "counts": counts,
                            "development_applications": sorted(development_apps), "final_applications": sorted(final_apps),
                            "human_independence_verified_automatically": False,
                            "limitations": "Consistency checks rely on curator provenance and manual lineage audit; they cannot establish their truth."}
