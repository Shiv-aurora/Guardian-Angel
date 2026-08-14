"""Read-only local replay of aligned baseline and optimized benchmark evidence."""

# ruff: noqa: E501

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from deadlineai.crossing.data import (
    CrossingFrameRecord,
    SplitName,
    compute_crossing_fingerprint,
    iter_frame_records,
    validate_crossing_dataset,
)

_RUN_LABELS = ("BASELINE", "OPTIMIZED")
_EVIDENCE_FILES = (
    "config.json",
    "environment.json",
    "raw_frames.jsonl",
    "events.jsonl",
    "summary.json",
    "summary.csv",
)
_SHARED_IDENTITY_FIELDS = (
    "checkpoint_sha256",
    "checkpoint_metadata_sha256",
    "model_config_sha256",
    "model_state_sha256",
    "preprocessing_config_sha256",
    "frozen_test_evaluation_receipt_identity_sha256",
)
_FRAME_ROUTE = re.compile(r"^/frames/(0|[1-9]\d*)\.jpg$")


class DemoEvidenceError(ValueError):
    """Raised when evidence cannot support an honest aligned replay."""


@dataclass(frozen=True, slots=True)
class DemoPayload:
    """Public replay data plus a private, fixed frame-index-to-source-path map."""

    dataset_identifier: str
    sequence_id: str
    nominal_fps: float
    deadline_ms: float
    identities: dict[str, Any]
    runs: dict[str, dict[str, Any]]
    frames: tuple[dict[str, Any], ...]
    _frame_paths: tuple[tuple[int, Path], ...] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return deterministic JSON-safe data without exposing local filesystem paths."""
        return {
            "schema_version": 1,
            "dataset_identifier": self.dataset_identifier,
            "sequence_id": self.sequence_id,
            "evaluation_split": SplitName.TEST.value,
            "nominal_fps": self.nominal_fps,
            "selected_deadline_ms": self.deadline_ms,
            "identities": self.identities,
            "runs": self.runs,
            "frames": list(self.frames),
        }

    def source_frame(self, frame_index: int) -> Path | None:
        """Resolve only an index captured from the validated TEST sequence."""
        return dict(self._frame_paths).get(frame_index)


@dataclass(frozen=True, slots=True)
class DemoResponse:
    """Pure response representation shared by the HTTP handler and route tests."""

    status: HTTPStatus
    content_type: str
    body: bytes


@dataclass(frozen=True, slots=True)
class _Evidence:
    label: str
    directory: Path
    config: dict[str, Any]
    environment: dict[str, Any]
    summary: dict[str, Any]
    run_zero: tuple[dict[str, Any], ...]


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DemoEvidenceError(f"required evidence file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DemoEvidenceError(f"invalid JSON evidence in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DemoEvidenceError(f"expected a JSON object in evidence file: {path}")
    return value


def _frozen_test_receipt_identity(
    *, checkpoint_sha256: str, dataset_sha256: str, split_sha256: str
) -> str:
    encoded = json.dumps(
        {
            "schema": "deadlineai-frozen-test-evaluation-receipt-v1",
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_fingerprint_sha256": dataset_sha256,
            "split_sha256": split_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DemoEvidenceError(
                        f"invalid JSONL evidence at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(value, dict):
                    raise DemoEvidenceError(f"expected a JSON object at {path}:{line_number}")
                records.append(value)
    except FileNotFoundError as exc:
        raise DemoEvidenceError(f"required evidence file does not exist: {path}") from exc
    return records


def _required_mapping(value: dict[str, Any], key: str, *, context: str) -> dict[str, Any]:
    selected = value.get(key)
    if not isinstance(selected, dict):
        raise DemoEvidenceError(f"{context}.{key} must be an object")
    return selected


def _required_string(value: dict[str, Any], key: str, *, context: str) -> str:
    selected = value.get(key)
    if not isinstance(selected, str) or not selected:
        raise DemoEvidenceError(f"{context}.{key} must be a nonempty string")
    return selected


def _finite_number(value: Any, *, context: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise DemoEvidenceError(f"{context} must be a finite number")
    selected = float(value)
    if minimum is not None and selected < minimum:
        raise DemoEvidenceError(f"{context} must be >= {minimum}")
    return selected


def _nonnegative_integer(value: Any, *, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DemoEvidenceError(f"{context} must be a nonnegative integer")
    return value


def _load_evidence(
    directory: str | Path,
    *,
    label: str,
    fingerprint: dict[str, Any],
    expected_records: tuple[CrossingFrameRecord, ...],
) -> _Evidence:
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise DemoEvidenceError(f"{label} evidence directory does not exist: {root}")
    missing = [name for name in _EVIDENCE_FILES if not (root / name).is_file()]
    if missing:
        raise DemoEvidenceError(f"{label} evidence is incomplete; missing: {', '.join(missing)}")

    config = _read_json_object(root / "config.json")
    environment = _read_json_object(root / "environment.json")
    summary = _read_json_object(root / "summary.json")
    if config.get("evaluation_split") != SplitName.TEST.value:
        raise DemoEvidenceError(f"{label} evidence was not produced on the held-out TEST split")
    run_summary = _required_mapping(summary, "run", context=f"{label} summary")
    if run_summary.get("evaluation_split") != SplitName.TEST.value:
        raise DemoEvidenceError(f"{label} summary does not identify the held-out TEST split")
    if config.get("dataset_identifier") != fingerprint["dataset_identifier"]:
        raise DemoEvidenceError(f"{label} dataset identifier does not match the manifest")
    if config.get("dataset_fingerprint") != fingerprint:
        raise DemoEvidenceError(f"{label} dataset fingerprint does not match the source dataset")
    timing = _required_mapping(config, "timing", context=f"{label} config")
    if timing.get("jpeg_decode_in_decoded_rgb_to_decision_timing") is not False:
        raise DemoEvidenceError(
            f"{label} evidence must exclude JPEG decode from decoded-RGB-to-decision timing"
        )
    _required_string(
        timing,
        "decoded_rgb_to_decision_scope",
        context=f"{label} config.timing",
    )
    deadline_summary = _required_mapping(summary, "deadline", context=f"{label} summary")
    if deadline_summary.get("timing_scope") != "decoded_rgb_to_decision":
        raise DemoEvidenceError(
            f"{label} deadline evidence must use decoded_rgb_to_decision timing"
        )
    measurement_notes = _required_mapping(summary, "measurement_notes", context=f"{label} summary")
    _required_string(
        measurement_notes,
        "decoded_rgb_to_decision_scope",
        context=f"{label} summary.measurement_notes",
    )

    identities = _required_mapping(config, "identities", context=f"{label} config")
    for field_name, fingerprint_name in (
        ("dataset_fingerprint_sha256", "digest"),
        ("manifest_sha256", "manifest_sha256"),
        ("split_sha256", "split_sha256"),
        ("frames_sha256", "frames_sha256"),
    ):
        if identities.get(field_name) != fingerprint[fingerprint_name]:
            raise DemoEvidenceError(
                f"{label} identity {field_name} does not match the validated dataset"
            )
    for field_name in _SHARED_IDENTITY_FIELDS:
        _required_string(identities, field_name, context=f"{label} config.identities")
    expected_receipt_identity = _frozen_test_receipt_identity(
        checkpoint_sha256=identities["checkpoint_sha256"],
        dataset_sha256=fingerprint["digest"],
        split_sha256=fingerprint["split_sha256"],
    )
    if identities["frozen_test_evaluation_receipt_identity_sha256"] != expected_receipt_identity:
        raise DemoEvidenceError(f"{label} frozen TEST receipt identity is inconsistent")
    receipt = _required_mapping(config, "frozen_test_evaluation_receipt", context=f"{label} config")
    if receipt.get("receipt_identity_sha256") != expected_receipt_identity:
        raise DemoEvidenceError(f"{label} frozen TEST receipt metadata is inconsistent")
    if receipt.get("status") != "complete" or receipt.get("quality_gate_passed") is not True:
        raise DemoEvidenceError(f"{label} requires a completed, passing frozen TEST receipt")
    if not isinstance(receipt.get("bug_recheck"), bool):
        raise DemoEvidenceError(f"{label} frozen TEST receipt bug_recheck must be a boolean")

    threshold = _finite_number(
        config.get("alert_threshold"), context=f"{label} alert_threshold", minimum=0.0
    )
    if threshold > 1.0:
        raise DemoEvidenceError(f"{label} alert_threshold must be <= 1.0")
    _required_mapping(config, "model", context=f"{label} config")
    _required_mapping(config, "preprocessing", context=f"{label} config")
    _required_mapping(config, "runtime", context=f"{label} config")

    raw = _read_jsonl(root / "raw_frames.jsonl")
    run_zero = tuple(record for record in raw if record.get("run_index") == 0)
    if not run_zero:
        raise DemoEvidenceError(f"{label} evidence has no run-0 frame records")
    runtime = _required_mapping(config, "runtime", context=f"{label} config")
    summary_runtime = _required_mapping(summary, "runtime", context=f"{label} summary")
    environment_runtime = _required_mapping(
        environment, "benchmark_runtime", context=f"{label} environment"
    )
    for field_name in ("backend", "execution_mode", "device", "precision"):
        if summary_runtime.get(field_name) != runtime.get(field_name):
            raise DemoEvidenceError(f"{label} summary/runtime {field_name} differs")
        if environment_runtime.get(field_name) != runtime.get(field_name):
            raise DemoEvidenceError(f"{label} environment/runtime {field_name} differs")
    if environment_runtime.get("dataset_fingerprint_sha256") != fingerprint["digest"]:
        raise DemoEvidenceError(f"{label} environment dataset fingerprint differs")

    expected_keys = [
        (
            record.sequence_id,
            record.frame_index,
            record.label,
            record.path.name,
            record.source_category.value,
        )
        for record in expected_records
    ]
    actual_keys: list[tuple[str, int, int, str, str]] = []
    seen: set[tuple[str, int]] = set()
    for line_number, record in enumerate(run_zero, start=1):
        context = f"{label} run-0 record {line_number}"
        if record.get("split") != SplitName.TEST.value:
            raise DemoEvidenceError(f"{context} is not from the TEST split")
        sequence_id = _required_string(record, "sequence_id", context=context)
        frame_index = _nonnegative_integer(
            record.get("frame_index"), context=f"{context}.frame_index"
        )
        label_value = record.get("label")
        if isinstance(label_value, bool) or label_value not in (0, 1):
            raise DemoEvidenceError(f"{context}.label must be 0 or 1")
        source_frame = _required_string(record, "source_frame", context=context)
        source_category = _required_string(record, "source_category", context=context)
        key = (sequence_id, frame_index)
        if key in seen:
            raise DemoEvidenceError(f"{label} run 0 contains duplicate frame identity {key}")
        seen.add(key)
        actual_keys.append((sequence_id, frame_index, label_value, source_frame, source_category))

        probability = _finite_number(record.get("probability"), context=f"{context}.probability")
        if not 0.0 <= probability <= 1.0:
            raise DemoEvidenceError(f"{context}.probability must be between 0 and 1")
        if record.get("alert_threshold") != threshold:
            raise DemoEvidenceError(f"{context} threshold differs from frozen config")
        predicted_state = "CROSSING_ALERT" if probability >= threshold else "CLEAR"
        if record.get("state") != predicted_state:
            raise DemoEvidenceError(f"{context} state is inconsistent with probability/threshold")
        preprocessing_ns = _nonnegative_integer(
            record.get("preprocessing_ns"), context=f"{context}.preprocessing_ns"
        )
        inference_ns = _nonnegative_integer(
            record.get("inference_ns"), context=f"{context}.inference_ns"
        )
        decision_ns = _nonnegative_integer(
            record.get("decision_ns"), context=f"{context}.decision_ns"
        )
        decoded_rgb_to_decision_ns = _nonnegative_integer(
            record.get("decoded_rgb_to_decision_ns"),
            context=f"{context}.decoded_rgb_to_decision_ns",
        )
        if decoded_rgb_to_decision_ns != preprocessing_ns + inference_ns + decision_ns:
            raise DemoEvidenceError(
                f"{context} decoded-RGB-to-decision latency is inconsistent with stage timings"
            )

    if actual_keys != expected_keys:
        raise DemoEvidenceError(
            f"{label} run-0 frame order/identity does not match the validated TEST split"
        )
    if run_summary.get("evaluated_frames_per_run") != len(run_zero):
        raise DemoEvidenceError(f"{label} summary run-0 frame count is inconsistent")
    return _Evidence(label, root, config, environment, summary, run_zero)


def _verify_shared_identity(baseline: _Evidence, optimized: _Evidence) -> dict[str, Any]:
    for field_name in ("dataset_identifier", "model", "preprocessing", "alert_threshold"):
        if baseline.config.get(field_name) != optimized.config.get(field_name):
            raise DemoEvidenceError(f"BASELINE/OPTIMIZED {field_name} identities differ")
    baseline_ids = baseline.config["identities"]
    optimized_ids = optimized.config["identities"]
    for field_name in (
        "dataset_fingerprint_sha256",
        "manifest_sha256",
        "split_sha256",
        "frames_sha256",
        *_SHARED_IDENTITY_FIELDS,
    ):
        if baseline_ids.get(field_name) != optimized_ids.get(field_name):
            raise DemoEvidenceError(f"BASELINE/OPTIMIZED identity {field_name} differs")
    return {
        "dataset_fingerprint_sha256": baseline_ids["dataset_fingerprint_sha256"],
        "split_sha256": baseline_ids["split_sha256"],
        "checkpoint_sha256": baseline_ids["checkpoint_sha256"],
        "checkpoint_metadata_sha256": baseline_ids["checkpoint_metadata_sha256"],
        "model_config_sha256": baseline_ids["model_config_sha256"],
        "model_state_sha256": baseline_ids["model_state_sha256"],
        "preprocessing_config_sha256": baseline_ids["preprocessing_config_sha256"],
        "alert_threshold": baseline.config["alert_threshold"],
    }


def _verify_run_alignment(baseline: _Evidence, optimized: _Evidence) -> None:
    fields = (
        "sequence_id",
        "frame_index",
        "source_frame",
        "source_category",
        "split",
        "label",
        "alert_threshold",
    )
    baseline_alignment = [
        tuple(record.get(field) for field in fields) for record in baseline.run_zero
    ]
    optimized_alignment = [
        tuple(record.get(field) for field in fields) for record in optimized.run_zero
    ]
    if baseline_alignment != optimized_alignment:
        raise DemoEvidenceError("BASELINE/OPTIMIZED run-0 frame alignment differs")


def _runtime_identity(evidence: _Evidence) -> dict[str, Any]:
    runtime = evidence.config["runtime"]
    return {
        "label": evidence.label,
        "backend": _required_string(runtime, "backend", context=f"{evidence.label} runtime"),
        "execution_mode": _required_string(
            runtime, "execution_mode", context=f"{evidence.label} runtime"
        ),
        "device": _required_string(runtime, "device", context=f"{evidence.label} runtime"),
        "precision": _required_string(runtime, "precision", context=f"{evidence.label} runtime"),
        "runtime_artifact_sha256": evidence.config["identities"].get("runtime_artifact_sha256"),
    }


def build_demo_payload(
    manifest: str | Path,
    split: str | Path,
    baseline_evidence: str | Path,
    optimized_evidence: str | Path,
    sequence_id: str,
    *,
    deadline_ms: float | None = None,
) -> DemoPayload:
    """Build an aligned replay payload without training, inference, or threshold selection."""
    if not isinstance(sequence_id, str) or not sequence_id:
        raise DemoEvidenceError("sequence_id must be a nonempty string")
    report = validate_crossing_dataset(manifest, split, decode_images=False)
    fingerprint = compute_crossing_fingerprint(report)
    expected_records = tuple(iter_frame_records(report, splits=[SplitName.TEST]))
    selected_records = tuple(
        record for record in expected_records if record.sequence_id == sequence_id
    )
    if not selected_records:
        assigned = {
            inventory.sequence.id: inventory.sequence.split for inventory in report.inventories
        }.get(sequence_id)
        if assigned is not None:
            raise DemoEvidenceError(
                f"sequence {sequence_id!r} belongs to {assigned.value}, not held-out TEST"
            )
        raise DemoEvidenceError(f"unknown held-out TEST sequence: {sequence_id!r}")

    baseline = _load_evidence(
        baseline_evidence,
        label="BASELINE",
        fingerprint=fingerprint,
        expected_records=expected_records,
    )
    optimized = _load_evidence(
        optimized_evidence,
        label="OPTIMIZED",
        fingerprint=fingerprint,
        expected_records=expected_records,
    )
    identities = _verify_shared_identity(baseline, optimized)
    _verify_run_alignment(baseline, optimized)

    selected_deadline = (
        _finite_number(deadline_ms, context="deadline_ms", minimum=0.0)
        if deadline_ms is not None
        else _finite_number(
            baseline.config.get("deadline_ms"),
            context="BASELINE config.deadline_ms",
            minimum=0.0,
        )
    )
    if selected_deadline <= 0.0:
        raise DemoEvidenceError("deadline_ms must be greater than zero")

    run_records = {
        evidence.label: {
            (record["sequence_id"], record["frame_index"]): record for record in evidence.run_zero
        }
        for evidence in (baseline, optimized)
    }
    frames: list[dict[str, Any]] = []
    first_frame_index = selected_records[0].frame_index
    for source in selected_records:
        measurements: dict[str, dict[str, Any]] = {}
        for label in _RUN_LABELS:
            raw = run_records[label][(source.sequence_id, source.frame_index)]
            decoded_rgb_to_decision_ns = raw["decoded_rgb_to_decision_ns"]
            inference_ns = raw["inference_ns"]
            measurements[label] = {
                "probability": raw["probability"],
                "predicted_state": raw["state"],
                "decoded_rgb_to_decision_latency_ms": (decoded_rgb_to_decision_ns / 1_000_000.0),
                "inference_latency_ms": inference_ns / 1_000_000.0,
                "deadline_met": (decoded_rgb_to_decision_ns <= selected_deadline * 1_000_000.0),
                "deadline_status": (
                    "MET"
                    if decoded_rgb_to_decision_ns <= selected_deadline * 1_000_000.0
                    else "MISSED"
                ),
            }
        frames.append(
            {
                "frame_index": source.frame_index,
                "sequence_time_seconds": (
                    (source.frame_index - first_frame_index) / report.manifest.nominal_fps
                ),
                "source_frame": source.path.name,
                "source_category": source.source_category.value,
                "image_url": f"/frames/{source.frame_index}.jpg",
                "ground_truth_label": source.label,
                "ground_truth_state": "CROSSING_ALERT" if source.label else "CLEAR",
                "measurements": measurements,
            }
        )

    if compute_crossing_fingerprint(report) != fingerprint:
        raise DemoEvidenceError("source dataset changed while the replay payload was built")

    return DemoPayload(
        dataset_identifier=report.manifest.identifier,
        sequence_id=sequence_id,
        nominal_fps=report.manifest.nominal_fps,
        deadline_ms=selected_deadline,
        identities=identities,
        runs={
            label: _runtime_identity(value)
            for label, value in zip(_RUN_LABELS, (baseline, optimized), strict=True)
        },
        frames=tuple(frames),
        _frame_paths=tuple((record.frame_index, record.path) for record in selected_records),
    )


def _safe_embedded_json(value: dict[str, Any]) -> str:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def render_demo_html(payload: DemoPayload) -> str:
    """Render a deterministic, dependency-free synchronized replay page."""
    data = _safe_embedded_json(payload.to_dict())
    title = html.escape(payload.sequence_id, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Guardian Angel synchronized evidence replay — {title}</title>
<style>
:root{{--bg:#071018;--panel:#101c27;--panel2:#152432;--text:#f3f7fb;--muted:#9eb0bf;--line:#294052;--good:#20c997;--bad:#ff5d68;--baseline:#aab4bd;--optimized:#31d5c8;--amber:#ffcc66}}
*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at top,#102433 0,var(--bg) 46%);color:var(--text);font:15px system-ui,-apple-system,sans-serif}}
main{{max-width:1440px;margin:auto;padding:18px 26px 24px}}header{{margin-bottom:12px}}h1{{font-size:31px;margin:0 0 2px;letter-spacing:-.03em}}.subtitle{{color:var(--optimized);font-weight:750;font-size:14px}}.muted{{color:var(--muted)}}
.controls{{display:grid;grid-template-columns:auto auto auto auto 1fr;gap:10px;align-items:center;background:var(--panel);border:1px solid var(--line);padding:10px 12px;border-radius:12px;margin-bottom:12px}}button,select{{border:1px solid #395166;background:#1b2c3a;color:var(--text);padding:9px 13px;border-radius:8px;font-weight:750;cursor:pointer}}button:hover,button.active{{border-color:var(--optimized);color:var(--optimized)}}input{{width:100%;accent-color:var(--optimized)}}.clock{{font-variant-numeric:tabular-nums;font-weight:800;min-width:150px;text-align:right}}
.truth{{display:flex;align-items:center;justify-content:center;gap:10px;padding:9px;margin-bottom:14px;border:1px solid var(--line);border-radius:10px;background:#0c1720;font-weight:750}}.truth strong{{color:var(--amber)}}
.comparison{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.runtime-card{{background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 14px 35px #0005}}.runtime-card.baseline{{border-top:4px solid var(--baseline)}}.runtime-card.optimized{{border-top:4px solid var(--optimized)}}.card-head{{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:13px 16px;background:var(--panel2)}}.card-head h2{{font-size:18px;margin:0}}.runtime-name{{font-size:12px;color:var(--muted);margin-top:2px}}.chip{{border-radius:999px;padding:5px 9px;font-size:11px;font-weight:850;letter-spacing:.05em}}.baseline .chip{{background:#aab4bd22;color:#d7dee4}}.optimized .chip{{background:#31d5c822;color:var(--optimized)}}
.frame-wrap{{position:relative;background:#030609;aspect-ratio:8/3;overflow:hidden}}.frame-wrap img{{display:block;width:100%;height:100%;object-fit:cover}}.decision-overlay{{position:absolute;inset:auto 12px 12px 12px;padding:11px 13px;border-radius:9px;background:#061018ed;border:1px solid var(--line);backdrop-filter:blur(5px);transition:opacity .12s,transform .12s}}.decision-overlay.alert{{background:#651923ed;border-color:var(--bad)}}.decision-overlay.pending{{opacity:.42;transform:scale(.985)}}.decision-title{{font-size:18px;font-weight:900;letter-spacing:.035em}}.decision-time{{font-size:12px;margin-top:2px;color:#d5e0e8}}
.metrics{{padding:13px 16px 15px}}dl{{display:grid;grid-template-columns:1fr 1fr;gap:7px 14px;margin:0}}dt{{color:var(--muted)}}dd{{margin:0;text-align:right;font-variant-numeric:tabular-nums;font-size:17px;font-weight:850}}dd.score.alert-value{{color:var(--bad);font-size:24px}}.MET{{color:var(--good)}}.MISSED{{color:var(--bad)}}
.delta{{margin-top:12px;padding:12px;text-align:center;border-radius:11px;background:#0d1d25;border:1px solid #24515a;font-size:19px;font-weight:900;color:var(--optimized)}}.delta small{{display:block;color:var(--muted);font-size:11px;font-weight:600;margin-top:2px}}
@media(max-width:850px){{.comparison{{grid-template-columns:1fr}}.controls{{grid-template-columns:auto auto auto}}.controls input,.clock{{grid-column:1/-1}}.clock{{text-align:left}}}}
</style>
</head>
<body><main>
<header><h1>Guardian Angel</h1><div class="subtitle">Synchronized Arm AI Replay · Pedestrian Crossing</div></header>
<div class="controls"><button id="play" type="button">▶ PLAY</button><button id="restart" type="button">↺ RESTART</button><select id="speed" aria-label="Playback speed"><option value="0.1">0.1&times;</option><option value="0.25" selected>0.25&times;</option><option value="0.5">0.5&times;</option><option value="1">1&times;</option></select><button id="reaction" type="button" class="active">REACTION SLOW-MO · 75&times;</button><input id="seek" aria-label="Replay timeline" type="range" min="0" step="1"><div class="clock" id="clock"></div></div>
<div class="truth">GROUND TRUTH <strong id="groundTruth"></strong><span class="muted" id="frameIndex"></span></div>
<div class="comparison">
<section class="runtime-card baseline"><div class="card-head"><div><h2>PyTorch eager</h2><div class="runtime-name" id="baselineRuntime"></div></div><span class="chip">ARM CPU BASELINE</span></div><div class="frame-wrap"><img id="baselineFrame" alt="Baseline source RGB frame"><div class="decision-overlay" id="baselineOverlay"><div class="decision-title" id="baselineDecision"></div><div class="decision-time" id="baselineDecisionTime"></div></div></div><div class="metrics"><dl><dt>Crossing score</dt><dd class="score" id="baselineProbability"></dd><dt>First alert</dt><dd id="baselineFirstAlert"></dd><dt>Decision latency</dt><dd id="baselineLatency"></dd><dt>10 ms deadline</dt><dd id="baselineDeadline"></dd></dl></div></section>
<section class="runtime-card optimized"><div class="card-head"><div><h2>ExecuTorch / XNNPACK</h2><div class="runtime-name" id="optimizedRuntime"></div></div><span class="chip">ARM-OPTIMIZED XNNPACK</span></div><div class="frame-wrap"><img id="optimizedFrame" alt="Optimized source RGB frame"><div class="decision-overlay" id="optimizedOverlay"><div class="decision-title" id="optimizedDecision"></div><div class="decision-time" id="optimizedDecisionTime"></div></div></div><div class="metrics"><dl><dt>Crossing score</dt><dd class="score" id="optimizedProbability"></dd><dt>First alert</dt><dd id="optimizedFirstAlert"></dd><dt>Decision latency</dt><dd id="optimizedLatency"></dd><dt>10 ms deadline</dt><dd id="optimizedDeadline"></dd></dl></div></section>
</div>
<div class="delta" id="delta"></div>
</main><script>
const DATA={data};const LABELS=["BASELINE","OPTIMIZED"],REACTION_SCALE=75;const byId=id=>document.getElementById(id);const seek=byId("seek");let cursor=0;let playing=false;let lastTick=null;let accumulated=0;let reactionSlow=true;let reactionShown=false;let reactionTimer=[];
seek.max=String(DATA.frames.length-1);
const firstAlert={{}};for(const label of LABELS){{const found=DATA.frames.find(frame=>frame.measurements[label].predicted_state==="CROSSING_ALERT");firstAlert[label]=found?found.sequence_time_seconds:null}}
function seconds(value){{return value===null?"None":value.toFixed(2)+" s"}}
function revealPanel(prefix,label,frame){{const measurement=frame.measurements[label],isAlert=measurement.predicted_state==="CROSSING_ALERT",optimized=label==="OPTIMIZED",overlay=byId(prefix+"Overlay"),score=byId(prefix+"Probability"),path=optimized?"ARM-OPTIMIZED":"BASELINE";overlay.classList.remove("pending");overlay.classList.toggle("alert",isAlert);byId(prefix+"Decision").textContent=isAlert?"CROSSING DETECTED · "+path:"CLEAR · "+path+" MONITORING";byId(prefix+"DecisionTime").textContent=(isAlert?"Alert":"Decision")+" at t="+seconds(frame.sequence_time_seconds);score.textContent=(measurement.probability*100).toFixed(2)+"%";score.classList.toggle("alert-value",isAlert)}}
function panel(prefix,label,frame,reaction){{const measurement=frame.measurements[label],runtime=DATA.runs[label],overlay=byId(prefix+"Overlay");byId(prefix+"Frame").src=frame.image_url;byId(prefix+"Runtime").textContent=runtime.execution_mode+" · "+runtime.precision.toUpperCase();byId(prefix+"FirstAlert").textContent=seconds(firstAlert[label]);byId(prefix+"Latency").textContent=measurement.decoded_rgb_to_decision_latency_ms.toFixed(3)+" ms";const deadline=byId(prefix+"Deadline");deadline.textContent=measurement.deadline_status;deadline.className=measurement.deadline_status;if(reaction){{overlay.classList.add("pending");overlay.classList.remove("alert");byId(prefix+"Decision").textContent="PROCESSING ON ARM CPU…";byId(prefix+"DecisionTime").textContent="Recorded latency at "+REACTION_SCALE+"x presentation scale";byId(prefix+"Probability").textContent="—";byId(prefix+"Probability").classList.remove("alert-value");reactionTimer.push(setTimeout(()=>revealPanel(prefix,label,frame),measurement.decoded_rgb_to_decision_latency_ms*REACTION_SCALE))}}else{{revealPanel(prefix,label,frame)}}}}
function preload(){{for(let offset=1;offset<=8;offset++){{const next=DATA.frames[cursor+offset];if(next){{const image=new Image();image.src=next.image_url}}}}}}
function draw(reaction=false){{for(const timer of reactionTimer)clearTimeout(timer);reactionTimer=[];const frame=DATA.frames[cursor];panel("baseline","BASELINE",frame,reaction);panel("optimized","OPTIMIZED",frame,reaction);byId("groundTruth").textContent=frame.ground_truth_state;byId("frameIndex").textContent="frame "+frame.frame_index;byId("clock").textContent="t="+seconds(frame.sequence_time_seconds)+" / "+seconds(DATA.frames.at(-1).sequence_time_seconds);seek.value=String(cursor);const baseline=frame.measurements.BASELINE.decoded_rgb_to_decision_latency_ms,optimized=frame.measurements.OPTIMIZED.decoded_rgb_to_decision_latency_ms,saved=baseline-optimized,ratio=baseline/optimized,same=frame.measurements.BASELINE.predicted_state===frame.measurements.OPTIMIZED.predicted_state;byId("delta").innerHTML=(same?"SAME DECISION · ":"DECISIONS DIFFER · ")+saved.toFixed(3)+" ms earlier · "+ratio.toFixed(2)+"&times; faster<small>ExecuTorch / XNNPACK response on this frame</small>";preload()}}
function setPlaying(value){{playing=value;byId("play").textContent=playing?"❚❚ PAUSE":"▶ PLAY";lastTick=null;accumulated=0}}
function animate(now){{if(playing){{if(lastTick!==null){{accumulated+=(now-lastTick)*Number(byId("speed").value);const frameDuration=1000/DATA.nominal_fps;const advance=Math.floor(accumulated/frameDuration);if(advance>0){{accumulated-=advance*frameDuration;const previous=DATA.frames[cursor];cursor=Math.min(cursor+advance,DATA.frames.length-1);const current=DATA.frames[cursor],firstReaction=reactionSlow&&!reactionShown&&previous.measurements.OPTIMIZED.predicted_state!=="CROSSING_ALERT"&&current.measurements.OPTIMIZED.predicted_state==="CROSSING_ALERT";if(firstReaction){{reactionShown=true;setPlaying(false);draw(true);const longest=Math.max(current.measurements.BASELINE.decoded_rgb_to_decision_latency_ms,current.measurements.OPTIMIZED.decoded_rgb_to_decision_latency_ms)*REACTION_SCALE;reactionTimer.push(setTimeout(()=>setPlaying(true),longest+900))}}else draw();if(cursor===DATA.frames.length-1)setPlaying(false)}}}}lastTick=now}}requestAnimationFrame(animate)}}
byId("play").onclick=()=>setPlaying(!playing);byId("restart").onclick=()=>{{cursor=0;reactionShown=false;setPlaying(false);draw()}};byId("reaction").onclick=()=>{{reactionSlow=!reactionSlow;byId("reaction").classList.toggle("active",reactionSlow);byId("reaction").innerHTML=reactionSlow?"REACTION SLOW-MO · 75&times;":"REACTION SLOW-MO · OFF"}};seek.oninput=()=>{{cursor=Number(seek.value);setPlaying(false);const alert=DATA.frames[cursor].measurements.OPTIMIZED.predicted_state==="CROSSING_ALERT";draw(reactionSlow&&alert)}};draw();requestAnimationFrame(animate);
</script></body></html>
"""


def resolve_demo_request(payload: DemoPayload, request_target: str) -> DemoResponse:
    """Resolve one read-only request without opening a socket or constructing filesystem paths."""
    path = urlsplit(request_target).path
    if path == "/":
        return DemoResponse(
            HTTPStatus.OK,
            "text/html; charset=utf-8",
            render_demo_html(payload).encode("utf-8"),
        )
    if path == "/payload.json":
        body = (
            json.dumps(payload.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        return DemoResponse(HTTPStatus.OK, "application/json; charset=utf-8", body)
    match = _FRAME_ROUTE.fullmatch(path)
    if match is not None:
        source = payload.source_frame(int(match.group(1)))
        if source is not None:
            try:
                return DemoResponse(HTTPStatus.OK, "image/jpeg", source.read_bytes())
            except OSError:
                pass
    return DemoResponse(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not found\n")


class _DemoServer(ThreadingHTTPServer):
    daemon_threads = True
    payload: DemoPayload


class _DemoHandler(BaseHTTPRequestHandler):
    server: _DemoServer

    def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # Browsers cancel preloaded frames as the shared timeline advances.
                return

    def do_GET(self) -> None:
        response = resolve_demo_request(self.server.payload, self.path)
        self._send_bytes(response.status, response.content_type, response.body)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)

    def log_message(self, _format: str, *_args: Any) -> None:
        return


def create_demo_server(
    payload: DemoPayload,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Create, but do not start, the read-only local replay server."""
    if not isinstance(host, str) or not host:
        raise ValueError("host must be a nonempty string")
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("port must be an integer between 0 and 65535")
    server = _DemoServer((host, port), _DemoHandler)
    server.payload = payload
    return server


def serve_demo(
    payload: DemoPayload,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    """Serve until interrupted; ``open_browser=False`` implements CLI ``--no-open``."""
    if not isinstance(open_browser, bool):
        raise ValueError("open_browser must be a boolean")
    server = create_demo_server(payload, host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
