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
    """Render a deterministic, dependency-free replay page."""
    data = _safe_embedded_json(payload.to_dict())
    title = html.escape(payload.sequence_id, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Guardian Angel evidence replay — {title}</title>
<style>
:root{{--bg:#0b1018;--panel:#141c28;--text:#eef4ff;--muted:#9aabc2;--good:#43d17c;--bad:#ff5b6e;--accent:#75a7ff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px system-ui,sans-serif}}
main{{max-width:1060px;margin:auto;padding:28px}}h1{{font-size:24px;margin:0 0 6px}}.muted{{color:var(--muted)}}
.toolbar,.metrics{{display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}}button{{border:1px solid #314056;background:#1c2737;color:var(--text);padding:9px 14px;border-radius:8px;cursor:pointer}}button.active{{border-color:var(--accent);background:#203c68}}
.viewer{{display:grid;grid-template-columns:minmax(0,2fr) minmax(260px,1fr);gap:18px}}img{{display:block;width:100%;background:#05070a;border-radius:10px;image-rendering:auto}}.panel{{background:var(--panel);border-radius:10px;padding:16px}}dl{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:0}}dt{{color:var(--muted)}}dd{{margin:0;text-align:right}}.MET{{color:var(--good)}}.MISSED{{color:var(--bad)}}input{{width:100%}}@media(max-width:720px){{.viewer{{grid-template-columns:1fr}}}}
</style>
</head>
<body><main>
<h1>Guardian Angel</h1>
<div class="muted">Pedestrian crossing perception · Physical AI · Arm CPU</div>
<div class="muted">Held-out TEST sequence <strong>{title}</strong> · frozen threshold · no live inference</div>
<div class="toolbar"><button id="BASELINE" class="active">BASELINE</button><button id="OPTIMIZED">OPTIMIZED</button></div>
<div class="viewer"><div><img id="frame" alt="Current source RGB frame"><input id="seek" type="range" min="0" step="1"></div>
<section class="panel"><dl>
<dt>Frame</dt><dd id="frameIndex"></dd><dt>Ground truth</dt><dd id="groundTruth"></dd>
<dt>Prediction</dt><dd id="prediction"></dd><dt>Crossing probability</dt><dd id="probability"></dd>
<dt>Decoded RGB → decision latency</dt><dd id="decodedRgbToDecisionLatency"></dd><dt>Inference latency</dt><dd id="inferenceLatency"></dd>
<dt>Deadline</dt><dd id="deadline"></dd><dt>Backend</dt><dd id="backend"></dd><dt>Runtime</dt><dd id="runtime"></dd>
</dl></section></div>
<p class="muted">The toggle changes only the recorded implementation evidence; the source frame index remains identical.</p>
</main><script>
const DATA={data};let selected="BASELINE";let cursor=0;
const byId=id=>document.getElementById(id);const seek=byId("seek");seek.max=String(DATA.frames.length-1);
function draw(){{const f=DATA.frames[cursor],m=f.measurements[selected],r=DATA.runs[selected];byId("frame").src=f.image_url;byId("frameIndex").textContent=String(f.frame_index);byId("groundTruth").textContent=f.ground_truth_state;byId("prediction").textContent=m.predicted_state;byId("probability").textContent=(m.probability*100).toFixed(2)+"%";byId("decodedRgbToDecisionLatency").textContent=m.decoded_rgb_to_decision_latency_ms.toFixed(3)+" ms";byId("inferenceLatency").textContent=m.inference_latency_ms.toFixed(3)+" ms";const d=byId("deadline");d.textContent=m.deadline_status+" ("+DATA.selected_deadline_ms.toFixed(1)+" ms)";d.className=m.deadline_status;byId("backend").textContent=r.backend;byId("runtime").textContent=r.execution_mode;seek.value=String(cursor)}}
for(const label of ["BASELINE","OPTIMIZED"]){{byId(label).onclick=()=>{{selected=label;byId("BASELINE").classList.toggle("active",label==="BASELINE");byId("OPTIMIZED").classList.toggle("active",label==="OPTIMIZED");draw()}}}}seek.oninput=()=>{{cursor=Number(seek.value);draw()}};draw();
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
            self.wfile.write(body)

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
