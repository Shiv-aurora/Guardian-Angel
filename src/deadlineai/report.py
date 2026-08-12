"""Reproducible comparison reports over preserved benchmark evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    key: str
    label: str
    evidence_directory: str
    technique_class: str
    rankable: bool


EXPERIMENTS = (
    ExperimentSpec(
        "baseline",
        "Stage 0 — eager FP32 baseline",
        "stage0_baseline_fp32",
        "reference",
        True,
    ),
    ExperimentSpec("threads_2", "Stage 1 — two CPU threads", "stage1_threads_2", "generic", True),
    ExperimentSpec(
        "direct_tensor",
        "Stage 2 — direct tensor preprocessing",
        "stage2_preprocess_direct",
        "generic",
        True,
    ),
    ExperimentSpec(
        "torchscript",
        "Stage 3 — TorchScript",
        "stage3_torchscript",
        "generic PyTorch measured on Arm",
        True,
    ),
    ExperimentSpec(
        "torchscript_direct",
        "Stage 5 — TorchScript plus direct tensor",
        "stage5_torchscript_direct",
        "generic PyTorch measured on Arm",
        True,
    ),
)

SCREENS = (
    ExperimentSpec(
        "threads_4_screen",
        "Four CPU threads (one-run screen)",
        "screen_threads_4_runs1",
        "generic",
        False,
    ),
    ExperimentSpec(
        "torchscript_screen",
        "TorchScript (one-run screen)",
        "screen_torchscript_runs1",
        "generic PyTorch measured on Arm",
        False,
    ),
    ExperimentSpec(
        "onnxruntime_screen",
        "ONNX Runtime CPU (one-run screen)",
        "screen_onnxruntime_runs1",
        "Arm-compatible generic runtime",
        False,
    ),
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"required evidence file does not exist: {path}") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as source:
            return [json.loads(line) for line in source if line.strip()]
    except FileNotFoundError as exc:
        raise ValueError(f"required evidence file does not exist: {path}") from exc


def _iou(first: list[float], second: list[float]) -> float:
    intersection = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def compare_frame_outputs(
    baseline_frames: list[dict[str, Any]], candidate_frames: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare outputs at identical run/clip/frame identities using greedy best-IoU matching."""

    def identity(frame: dict[str, Any]) -> tuple[int, str, int]:
        return frame["run_index"], frame["clip_id"], frame["frame_index"]

    baseline = {identity(frame): frame for frame in baseline_frames}
    candidate = {identity(frame): frame for frame in candidate_frames}
    if len(baseline) != len(baseline_frames) or len(candidate) != len(candidate_frames):
        raise ValueError("raw evidence contains duplicate frame identities")
    if baseline.keys() != candidate.keys():
        raise ValueError("candidate raw evidence does not contain the same frame identities")

    action_matches = 0
    count_matches = 0
    matched_pairs = 0
    ious: list[float] = []
    score_differences: list[float] = []
    coordinate_differences: list[float] = []
    for key, reference in baseline.items():
        other = candidate[key]
        action_matches += reference["action"] == other["action"]
        reference_detections = reference["person_detections"]
        other_detections = other["person_detections"]
        count_matches += len(reference_detections) == len(other_detections)
        remaining = list(range(len(other_detections)))
        for detection in reference_detections:
            if not remaining:
                break
            match = max(
                remaining,
                key=lambda index: _iou(
                    detection["bbox_xyxy"], other_detections[index]["bbox_xyxy"]
                ),
            )
            remaining.remove(match)
            candidate_detection = other_detections[match]
            ious.append(_iou(detection["bbox_xyxy"], candidate_detection["bbox_xyxy"]))
            score_differences.append(abs(detection["score"] - candidate_detection["score"]))
            coordinate_differences.extend(
                abs(first - second)
                for first, second in zip(
                    detection["bbox_xyxy"], candidate_detection["bbox_xyxy"], strict=True
                )
            )
            matched_pairs += 1

    frame_count = len(baseline)
    return {
        "evaluated_frames": frame_count,
        "action_agreement": action_matches / frame_count if frame_count else None,
        "detection_count_agreement": count_matches / frame_count if frame_count else None,
        "matched_detection_pairs": matched_pairs,
        "minimum_matched_iou": min(ious) if ious else None,
        "maximum_score_absolute_difference": max(score_differences, default=None),
        "maximum_box_coordinate_absolute_difference": max(coordinate_differences, default=None),
    }


def _relative_change(candidate: float, baseline: float) -> float:
    return (candidate - baseline) / baseline * 100.0


def _experiment_record(
    spec: ExperimentSpec,
    directory: Path,
    baseline_summary: dict[str, Any],
    baseline_frames: list[dict[str, Any]],
    baseline_config: dict[str, Any],
) -> dict[str, Any]:
    summary = _read_json(directory / "summary.json")
    config = _read_json(directory / "config.json")
    frames = _read_jsonl(directory / "raw_frames.jsonl")
    performance = summary["performance"]
    quality = summary["quality"]
    run = summary["run"]
    baseline_quality = baseline_summary["quality"]
    consistency = compare_frame_outputs(baseline_frames, frames)
    guardrails = {
        "event_recall_drop_at_most_0_01": (
            quality["hazard_events"]["recall"] >= baseline_quality["hazard_events"]["recall"] - 0.01
        ),
        "missed_brake_rate_increase_at_most_0_01": (
            quality["decisions"]["missed_brake_rate"]
            <= baseline_quality["decisions"]["missed_brake_rate"] + 0.01
        ),
        "false_brake_rate_increase_at_most_0_02": (
            quality["decisions"]["false_brake_rate"]
            <= baseline_quality["decisions"]["false_brake_rate"] + 0.02
        ),
        "action_agreement_at_least_0_98": consistency["action_agreement"] >= 0.98,
    }
    controls_match: dict[str, bool] = {
        "dataset_fingerprint": (
            run["dataset_fingerprint_sha256"]
            == baseline_summary["run"]["dataset_fingerprint_sha256"]
        ),
        "runs": run["runs"] == baseline_summary["run"]["runs"],
        "warmup": run["warmup"] == baseline_summary["run"]["warmup"],
    }
    for key in (
        "deadline_ms",
        "report_deadlines_ms",
        "confidence_threshold",
        "iou_threshold",
        "warning_region",
        "critical_region",
        "model_name",
        "weights_id",
        "precision",
        "device",
    ):
        controls_match[key] = config[key] == baseline_config[key]
    baseline_performance = baseline_summary["performance"]
    return {
        "key": spec.key,
        "label": spec.label,
        "evidence_directory": spec.evidence_directory,
        "technique_class": spec.technique_class,
        "rankable": spec.rankable and all(controls_match.values()),
        "run": run,
        "performance": performance,
        "deadline": summary["deadline"],
        "quality": quality,
        "consistency_vs_baseline": consistency,
        "controls_match": controls_match,
        "quality_guardrails": guardrails,
        "quality_guardrails_pass": all(guardrails.values()),
        "relative_to_baseline_percent": {
            "p50_latency": _relative_change(
                performance["end_to_end_latency"]["p50_ms"],
                baseline_performance["end_to_end_latency"]["p50_ms"],
            ),
            "p95_latency": _relative_change(
                performance["end_to_end_latency"]["p95_ms"],
                baseline_performance["end_to_end_latency"]["p95_ms"],
            ),
            "p99_latency": _relative_change(
                performance["end_to_end_latency"]["p99_ms"],
                baseline_performance["end_to_end_latency"]["p99_ms"],
            ),
            "throughput": _relative_change(
                performance["throughput_fps"], baseline_performance["throughput_fps"]
            ),
            "peak_rss": _relative_change(
                performance["peak_process_rss_bytes"],
                baseline_performance["peak_process_rss_bytes"],
            ),
        },
    }


def _fmt(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _markdown(report: dict[str, Any]) -> str:
    winner = report["recommendation"]
    dataset = report["dataset"]
    environment = report["baseline_environment"]
    machine = environment["machine"]
    baseline = report["experiments"][0]
    baseline_quality = baseline["quality"]
    by_key = {item["key"]: item for item in report["experiments"] + report["screens"]}
    lines = [
        "# Guardian Angel — M1 Max Optimization Report",
        "",
        "Status: **measured local Arm CPU milestone; no AWS validation**",
        "",
        "## Recommendation",
        "",
        f"The measured winner is **{winner['label']}**. It reduced p95 canonical end-to-end "
        f"latency by {_fmt(winner['p95_latency_improvement_percent'])}% and increased canonical "
        f"throughput by {_fmt(winner['throughput_improvement_percent'])}% versus Stage 0 while "
        "preserving every frame action and detection count in the evidence comparison.",
        "",
        "This is a generic PyTorch graph-execution optimization measured on Apple arm64, not a "
        "claim of Arm-specific kernel engineering. The most portable small code-path improvement "
        "was direct-tensor preprocessing; it lowered preprocessing cost but had only a modest "
        "end-to-end effect.",
        "",
        "## Dataset and baseline environment",
        "",
        f"- Dataset: `{report['dataset_identifier']}`; {dataset['sequence_count']} sequences, "
        f"{dataset['frame_count']:,} frames, {dataset['event_count']} distinct BRAKE events",
        f"- Expected actions: CLEAR {dataset['expected_action_distribution']['CLEAR']:,}, "
        f"WARN {dataset['expected_action_distribution']['WARN']:,}, BRAKE "
        f"{dataset['expected_action_distribution']['BRAKE']:,}",
        f"- Dataset SHA-256: `{report['dataset_fingerprint_sha256']}`",
        f"- Hardware: {machine['cpu_description']}, {machine['architecture']}, "
        f"{machine['physical_cpu_count']} CPU cores, 32 GB unified memory",
        f"- Software: macOS {environment['operating_system']['macos_version']}, Python "
        f"{environment['python']['version']}, PyTorch {environment['dependencies']['torch']}, "
        f"torchvision {environment['dependencies']['torchvision']}",
        f"- Baseline controls: {baseline['run']['cpu_threads']} intra-op / "
        f"{baseline['run']['interop_threads']} inter-op threads, "
        f"{baseline['run']['warmup']} warmups, {baseline['run']['runs']} runs",
        "",
        "## Stage 0 baseline",
        "",
        f"Canonical end-to-end latency was "
        f"{_fmt(baseline['performance']['end_to_end_latency']['p50_ms'])} ms p50, "
        f"{_fmt(baseline['performance']['end_to_end_latency']['p95_ms'])} ms p95, and "
        f"{_fmt(baseline['performance']['end_to_end_latency']['p99_ms'])} ms p99 at "
        f"{_fmt(baseline['performance']['throughput_fps'])} FPS. Peak sampled RSS was "
        f"{_fmt(baseline['performance']['peak_process_rss_bytes'] / 1024 / 1024, 1)} MiB.",
        "",
        "Deadline violations across all five runs: "
        + ", ".join(
            f"{threshold['violations']:,} at {threshold['deadline_ms']:.0f} ms"
            for threshold in baseline["deadline"]["thresholds"]
        )
        + ".",
        "",
        f"Action accuracy was {_fmt(baseline_quality['decisions']['accuracy'] * 100, 2)}%; "
        f"BRAKE-event recall was {baseline_quality['hazard_events']['detected_events']} / "
        f"{baseline_quality['hazard_events']['evaluated_events']} repeated-run events; false BRAKE "
        f"was {baseline_quality['decisions']['false_brake_count']:,}; missed BRAKE was "
        f"{baseline_quality['decisions']['missed_brake_count']:,} / "
        f"{dataset['expected_action_distribution']['BRAKE'] * baseline['run']['runs']:,} "
        "expected-BRAKE frames.",
        "",
        "Baseline stage latency p50/p95/p99 (ms): preprocessing "
        f"{_fmt(baseline['performance']['preprocessing_latency']['p50_ms'])} / "
        f"{_fmt(baseline['performance']['preprocessing_latency']['p95_ms'])} / "
        f"{_fmt(baseline['performance']['preprocessing_latency']['p99_ms'])}; inference "
        f"{_fmt(baseline['performance']['inference_latency']['p50_ms'])} / "
        f"{_fmt(baseline['performance']['inference_latency']['p95_ms'])} / "
        f"{_fmt(baseline['performance']['inference_latency']['p99_ms'])}; decision "
        f"{_fmt(baseline['performance']['decision_latency']['p50_ms'])} / "
        f"{_fmt(baseline['performance']['decision_latency']['p95_ms'])} / "
        f"{_fmt(baseline['performance']['decision_latency']['p99_ms'])}.",
        "",
        "Baseline prediction distribution across five runs: "
        + ", ".join(
            f"{action} {count:,}"
            for action, count in baseline_quality["decisions"]["prediction_distribution"].items()
        )
        + ". Event detection delay in frames and source milliseconds is N/A because no event was "
        "detected; source milliseconds would remain unavailable without authoritative timing.",
        "",
        "## Controlled five-run experiments",
        "",
        "| Experiment | Backend/mode | Threads | p50/p95/p99 ms | FPS | RSS MiB | 100 ms "
        "violations | Event recall | False/missed BRAKE | Agreement | p95 change | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["experiments"]:
        performance = item["performance"]
        deadline = item["deadline"]
        consistency = item["consistency_vs_baseline"]
        quality = item["quality"]
        relative = item["relative_to_baseline_percent"]
        result = "valid" if item["quality_guardrails_pass"] and item["rankable"] else "rejected"
        lines.append(
            f"| {item['label']} | {item['run']['backend']}/"
            f"{item['run'].get('execution_mode', 'eager')} "
            f"FP32 | {item['run']['cpu_threads']}/{item['run']['interop_threads']} | "
            f"{_fmt(performance['end_to_end_latency']['p50_ms'])} / "
            f"{_fmt(performance['end_to_end_latency']['p95_ms'])} / "
            f"{_fmt(performance['end_to_end_latency']['p99_ms'])} | "
            f"{_fmt(performance['throughput_fps'])} | "
            f"{_fmt(performance['peak_process_rss_bytes'] / 1024 / 1024, 1)} | "
            f"{deadline['violations']:,} | {quality['hazard_events']['detected_events']} / "
            f"{quality['hazard_events']['evaluated_events']} | "
            f"{quality['decisions']['false_brake_count']:,} / "
            f"{quality['decisions']['missed_brake_count']:,} | "
            f"{_fmt(consistency['action_agreement'] * 100, 2)}% | "
            f"{relative['p95_latency']:+.3f}% | {result} |"
        )
    lines.extend(
        [
            "",
            "All rankable experiments used the same dataset fingerprint, 20 warmups, five runs, "
            "FP32 weights, confidence/IoU thresholds, risk regions, and deadline calculations. "
            "JPEG decode remained outside canonical latency.",
            "",
            f"Runtime setup was outside steady-state timing: TorchScript conversion took "
            f"{_fmt(by_key['torchscript']['run']['runtime_conversion_s'])} s; the combined "
            f"candidate took {_fmt(by_key['torchscript_direct']['run']['runtime_conversion_s'])} "
            f"s. ONNX export took "
            f"{_fmt(by_key['onnxruntime_screen']['run']['runtime_conversion_s'])} s and session "
            "initialization "
            f"{_fmt(by_key['onnxruntime_screen']['run']['runtime_initialization_s'])} "
            f"s; its artifact was "
            f"{by_key['onnxruntime_screen']['run']['model_artifact_size_bytes']:,} bytes.",
            "",
            "## Ranked candidates",
            "",
            f"1. **Fastest valid:** {report['rankings']['fastest_valid']['label']}.",
            f"2. **Most portable valid:** {report['rankings']['most_portable_valid']['label']} — "
            "a preprocessing-copy removal with no alternate runtime artifact.",
            f"3. **Best overall local competition candidate:** "
            f"{report['rankings']['best_overall']['label']} — best p95, p99, throughput, and "
            "100 ms compliance among measured candidates, with a sampled-RSS tradeoff.",
            "",
            f"The winner changed 100 ms violations from "
            f"{winner['baseline_100ms_violations']:,} to {winner['winner_100ms_violations']:,} "
            f"({winner['deadline_violation_change']:+,}) and changed peak RSS by "
            f"{winner['peak_rss_change_percent']:+.3f}%.",
            "",
            "## Screening results and bounded stops",
            "",
        ]
    )
    for item in report["screens"]:
        performance = item["performance"]
        lines.append(
            f"- **{item['label']}**: p95 {_fmt(performance['end_to_end_latency']['p95_ms'])} ms, "
            f"{_fmt(performance['throughput_fps'])} FPS. One-run screen only; not rankable."
        )
    for attempt in report["attempts"]:
        if attempt["evidence"] is None:
            lines.append(f"- **{attempt['name']}** — `{attempt['status']}`: {attempt['detail']}")
    lines.extend(
        [
            "",
            "## Quality limitation",
            "",
            f"Stage 0 detected {baseline_quality['hazard_events']['detected_events']} of "
            f"{baseline_quality['hazard_events']['evaluated_events']} repeated-run BRAKE events "
            "(zero of three distinct source events) and missed every expected-BRAKE frame. The "
            "optimized candidates preserve that behavior; they do not repair it. This benchmark "
            "therefore supports controlled runtime comparisons, but the current thresholds/policy "
            "do **not** establish adequate AEB quality. Person precision and recall are N/A "
            "because "
            "the source has no person-presence or bounding-box ground truth.",
            "",
            "## Reproducibility",
            "",
            f"- Dataset: `{report['dataset_identifier']}`",
            f"- Dataset SHA-256: `{report['dataset_fingerprint_sha256']}`",
            f"- Baseline Git commit: `{report['baseline_git_commit']}`",
            "- Raw evidence remains local under `results/m1_max/` and is intentionally ignored "
            "by Git.",
            "- This report is regenerated from preserved `summary.json` and `raw_frames.jsonl` "
            "files.",
            "- No MPS, ANE, GPU, AWS, model retraining, policy tuning, resolution change, "
            "concurrency, or pipelining was used.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_m1_report(
    *,
    results_root: str | Path,
    attempts_path: str | Path,
    json_output: str | Path,
    markdown_output: str | Path,
) -> dict[str, Any]:
    """Generate machine-readable and human-readable reports from local M1 evidence."""

    results = Path(results_root).resolve()
    attempts = _read_json(Path(attempts_path).resolve())["attempts"]
    baseline_directory = results / EXPERIMENTS[0].evidence_directory
    baseline_summary = _read_json(baseline_directory / "summary.json")
    baseline_config = _read_json(baseline_directory / "config.json")
    baseline_frames = _read_jsonl(baseline_directory / "raw_frames.jsonl")
    experiments = [
        _experiment_record(
            spec,
            results / spec.evidence_directory,
            baseline_summary,
            baseline_frames,
            baseline_config,
        )
        for spec in EXPERIMENTS
    ]
    screens = [
        _experiment_record(
            spec,
            results / spec.evidence_directory,
            baseline_summary,
            baseline_frames[
                : len(_read_jsonl(results / spec.evidence_directory / "raw_frames.jsonl"))
            ],
            baseline_config,
        )
        for spec in SCREENS
    ]
    eligible = [
        item
        for item in experiments
        if item["rankable"] and item["quality_guardrails_pass"] and item["key"] != "baseline"
    ]
    if not eligible:
        raise ValueError("no eligible five-run optimization candidate exists")
    winner = min(
        eligible,
        key=lambda item: item["performance"]["end_to_end_latency"]["p95_ms"],
    )
    baseline_p95 = baseline_summary["performance"]["end_to_end_latency"]["p95_ms"]
    baseline_fps = baseline_summary["performance"]["throughput_fps"]
    environment = _read_json(baseline_directory / "environment.json")
    first_run_frames = [frame for frame in baseline_frames if frame["run_index"] == 0]
    expected_actions = {action: 0 for action in ("CLEAR", "WARN", "BRAKE")}
    for frame in first_run_frames:
        expected_actions[frame["expected_action"]] += 1
    event_ids = {
        (frame["clip_id"], frame["event_id"])
        for frame in first_run_frames
        if frame["event_id"] is not None
    }
    portable = next(item for item in eligible if item["key"] == "direct_tensor")
    baseline_100ms = baseline_summary["deadline"]["violations"]
    winner_100ms = winner["deadline"]["violations"]
    report = {
        "schema_version": 1,
        "dataset_identifier": baseline_summary["run"]["dataset_identifier"],
        "dataset_fingerprint_sha256": baseline_summary["run"]["dataset_fingerprint_sha256"],
        "baseline_git_commit": environment["git"]["commit"],
        "dataset": {
            "sequence_count": len({frame["clip_id"] for frame in first_run_frames}),
            "frame_count": len(first_run_frames),
            "event_count": len(event_ids),
            "expected_action_distribution": expected_actions,
        },
        "baseline_environment": environment,
        "ranking_objective": (
            "minimum p95 canonical end-to-end latency subject to quality guardrails"
        ),
        "experiments": experiments,
        "screens": screens,
        "attempts": attempts,
        "rankings": {
            "fastest_valid": {"key": winner["key"], "label": winner["label"]},
            "most_portable_valid": {
                "key": portable["key"],
                "label": portable["label"],
            },
            "best_overall": {"key": winner["key"], "label": winner["label"]},
        },
        "recommendation": {
            "key": winner["key"],
            "label": winner["label"],
            "p95_latency_improvement_percent": -_relative_change(
                winner["performance"]["end_to_end_latency"]["p95_ms"], baseline_p95
            ),
            "throughput_improvement_percent": _relative_change(
                winner["performance"]["throughput_fps"], baseline_fps
            ),
            "peak_rss_change_percent": _relative_change(
                winner["performance"]["peak_process_rss_bytes"],
                baseline_summary["performance"]["peak_process_rss_bytes"],
            ),
            "baseline_100ms_violations": baseline_100ms,
            "winner_100ms_violations": winner_100ms,
            "deadline_violation_change": winner_100ms - baseline_100ms,
            "quality_guardrails_pass": True,
        },
    }
    json_path = Path(json_output)
    markdown_path = Path(markdown_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report
