#!/usr/bin/env python3
"""Generate the Guardian Angel paper-style technical figure pack from frozen reports."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASELINE = "#6B7280"
OPTIMIZED = "#0F9D8C"
REJECTED = "#D64545"
INK = "#17212B"
MUTED = "#5E6B78"
GRID = "#DCE3E8"
PAPER = "#FFFFFF"
PALE_TEAL = "#E8F7F4"
PALE_GREY = "#F3F5F7"
PALE_RED = "#FCECEC"


@dataclass(frozen=True, slots=True)
class ArchitectureData:
    input_width: int
    input_height: int
    precision: str
    architecture: str
    threshold: float
    states: tuple[str, str]


@dataclass(frozen=True, slots=True)
class PlatformResult:
    name: str
    architecture: str
    baseline_ms: float
    optimized_ms: float
    speedup: float
    baseline_threads: int
    optimized_threads: int
    matching_decisions: int
    compared_frames: int


@dataclass(frozen=True, slots=True)
class CandidateResult:
    key: str
    p95_ms: float
    recall: float
    valid: bool


@dataclass(frozen=True, slots=True)
class FigureData:
    architecture: ArchitectureData
    platforms: tuple[PlatformResult, PlatformResult]
    candidates: tuple[CandidateResult, ...]
    winner_key: str
    recall_floor: float
    standard_recall: float
    adverse_recall: float
    unique_frames: int
    latency_observations: int
    runs: int


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _platform_result(name: str, value: dict[str, Any]) -> PlatformResult:
    baseline = value["baseline"]
    if name == "Apple M1 Max":
        optimized = value["optimized"]
        agreement = value["prediction_agreement"]
        architecture = value["platform"]["architecture"]
    else:
        optimized = value["selected"]["metrics"]
        agreement = value["selected"]["prediction_agreement"]
        architecture = value["platform"]["architecture"]
    compared = int(agreement["compared_frames"])
    matching = int(agreement["matching_states"])
    if compared <= 0 or matching != compared:
        raise ValueError(f"{name} does not preserve every within-platform decision")
    baseline_ms = float(baseline["p95_ms"])
    optimized_ms = float(optimized["p95_ms"])
    speedup = float(value["gain"]["p95_speedup"])
    if abs(speedup - baseline_ms / optimized_ms) > 1e-12:
        raise ValueError(f"{name} p95 speedup is inconsistent with recorded latency")
    return PlatformResult(
        name=name,
        architecture=str(architecture),
        baseline_ms=baseline_ms,
        optimized_ms=optimized_ms,
        speedup=speedup,
        baseline_threads=int(baseline["cpu_threads"]),
        optimized_threads=int(optimized["cpu_threads"]),
        matching_decisions=matching,
        compared_frames=compared,
    )


def load_figure_data(cross_platform_path: Path, optimization_path: Path) -> FigureData:
    """Load and cross-check only the frozen fields used by the public figures."""
    cross_platform = _read_object(cross_platform_path)
    optimization = _read_object(optimization_path)
    model = optimization["model_training"]["model"]
    decision = optimization["model_training"]["decision"]
    states = tuple(optimization["model_training"]["states"])
    if len(states) != 2:
        raise ValueError("paper figure requires exactly two frozen output states")
    architecture = ArchitectureData(
        input_width=int(model["input_width"]),
        input_height=int(model["input_height"]),
        precision=str(model["precision"]).upper(),
        architecture=str(model["architecture"]),
        threshold=float(decision["alert_threshold"]),
        states=(str(states[0]), str(states[1])),
    )

    platforms = (
        _platform_result("Apple M1 Max", cross_platform["m1"]),
        _platform_result("AWS Graviton4", cross_platform["graviton"]),
    )
    if len({platform.compared_frames for platform in platforms}) != 1:
        raise ValueError("platform decision comparisons cover different frame counts")

    candidates = tuple(
        CandidateResult(
            key=str(candidate["key"]),
            p95_ms=float(candidate["performance"]["p95_ms"]),
            recall=float(candidate["quality"]["crossing_recall"]),
            valid=bool(candidate["valid"]),
        )
        for candidate in optimization["validation_candidates"]
    )
    candidate_keys = {candidate.key for candidate in candidates}
    expected_keys = {
        "eager_fp32",
        "executorch_xnnpack_fp32_t1",
        "executorch_xnnpack_fp32_t2",
        "executorch_xnnpack_int8_t2",
        "onnxruntime_fp32",
        "onnxruntime_int8",
        "torchscript_fp32",
    }
    if candidate_keys != expected_keys:
        raise ValueError("validation candidate set differs from the frozen figure contract")
    winner_key = str(optimization["selection"]["winner_key"])
    winner = next(candidate for candidate in candidates if candidate.key == winner_key)
    if not winner.valid or winner_key != "executorch_xnnpack_fp32_t2":
        raise ValueError("frozen paper-figure winner is not the accepted XNNPACK FP32 candidate")

    reference = next(candidate for candidate in candidates if candidate.key == "eager_fp32")
    recall_floor = reference.recall - float(
        optimization["guardrail_policy"]["crossing_recall_max_absolute_drop"]
    )
    weather = optimization["heldout_test_quality"]["by_source_category"]
    standard_recall = float(weather["standard"]["frame"]["crossing_recall"])
    adverse_recall = float(weather["adverse_weather"]["frame"]["crossing_recall"])
    unique_frames = int(optimization["heldout_test_quality"]["frame"]["evaluated_frames"])
    deadlines = optimization["winner"]["heldout_test_vs_reference"]["deadlines"]
    latency_observations = int(deadlines[0]["evaluated_frames"])
    if any(int(row["evaluated_frames"]) != latency_observations for row in deadlines):
        raise ValueError("held-out deadline rows cover different latency populations")
    runs, remainder = divmod(latency_observations, unique_frames)
    if remainder or runs <= 0:
        raise ValueError("latency observations are not complete repeated held-out runs")

    return FigureData(
        architecture=architecture,
        platforms=platforms,
        candidates=candidates,
        winner_key=winner_key,
        recall_floor=recall_floor,
        standard_recall=standard_recall,
        adverse_recall=adverse_recall,
        unique_frames=unique_frames,
        latency_observations=latency_observations,
        runs=runs,
    )


def _configure_matplotlib() -> tuple[Any, Any, Any]:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import patches

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.hashsalt": "guardian-angel-paper-figures-v1",
        }
    )
    return mpl, plt, patches


def _save(fig: Any, output_dir: Path, stem: str) -> tuple[Path, Path]:
    svg = output_dir / f"{stem}.svg"
    png = output_dir / f"{stem}.png"
    fig.savefig(
        svg,
        format="svg",
        facecolor=PAPER,
        metadata={"Creator": "Guardian Angel deterministic figure generator", "Date": None},
    )
    # Matplotlib emits path data with trailing spaces. Normalize the text so the
    # committed SVGs remain friendly to Git whitespace checks.
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    fig.savefig(
        png,
        format="png",
        dpi=150,
        facecolor=PAPER,
        metadata={"Software": "Guardian Angel deterministic figure generator"},
    )
    return svg, png


def _rounded_box(
    ax: Any,
    patches: Any,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    face: str = PAPER,
    edge: str = GRID,
    size: float = 10.5,
    weight: str = "bold",
) -> tuple[float, float]:
    box = patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.6,
        facecolor=face,
        edgecolor=edge,
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight=weight,
        color=INK,
        linespacing=1.3,
    )
    return x + width / 2, y + height / 2


def _arrow(ax: Any, patches: Any, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        patches.FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.5,
            color=MUTED,
            shrinkA=3,
            shrinkB=3,
        )
    )


def render_architecture(data: FigureData, output_dir: Path) -> tuple[Path, Path]:
    _, plt, patches = _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.94, bottom=0.04)
    ax.text(
        0.5,
        0.96,
        "Guardian Angel — system and timing architecture",
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.5,
        0.915,
        "One frozen perception pipeline; interchangeable Arm CPU runtime paths",
        ha="center",
        va="center",
        fontsize=11.5,
        color=MUTED,
    )

    y, h = 0.55, 0.16
    alert_state = data.architecture.states[1].replace("_", "_\n", 1)
    nodes = [
        (0.025, 0.13, "Forward-facing\nRGB frame", PAPER, INK),
        (
            0.19,
            0.15,
            (
                "Resize + normalize\n"
                f"{data.architecture.input_width}\N{MULTIPLICATION SIGN}"
                f"{data.architecture.input_height} {data.architecture.precision}"
            ),
            PALE_TEAL,
            OPTIMIZED,
        ),
        (0.38, 0.15, "MobileNetV3 Small\nfrozen checkpoint", PALE_TEAL, OPTIMIZED),
        (0.57, 0.105, "Crossing\nlogit", PALE_TEAL, OPTIMIZED),
        (
            0.71,
            0.15,
            f"Sigmoid + threshold\n{data.architecture.threshold:.6f}",
            PALE_TEAL,
            OPTIMIZED,
        ),
        (
            0.875,
            0.10,
            f"{data.architecture.states[0]}\n/\n{alert_state}",
            PAPER,
            INK,
        ),
    ]
    centers: list[tuple[float, float]] = []
    for x, width, label, face, edge in nodes:
        centers.append(
            _rounded_box(ax, patches, x, y, width, h, label, face=face, edge=edge, size=10)
        )
    for index in range(len(nodes) - 1):
        x, width, *_ = nodes[index]
        next_x = nodes[index + 1][0]
        _arrow(ax, patches, (x + width, y + h / 2), (next_x, y + h / 2))

    scope_left, scope_right = 0.19, 0.86
    scope_y = 0.49
    ax.plot([scope_left, scope_right], [scope_y, scope_y], color=OPTIMIZED, linewidth=2.5)
    ax.plot([scope_left, scope_left], [scope_y - 0.015, scope_y + 0.015], color=OPTIMIZED, lw=2.5)
    ax.plot([scope_right, scope_right], [scope_y - 0.015, scope_y + 0.015], color=OPTIMIZED, lw=2.5)
    ax.text(
        (scope_left + scope_right) / 2,
        scope_y - 0.035,
        "CANONICAL TIMING SCOPE  ·  preprocessing → synchronous inference → decision",
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color=OPTIMIZED,
    )

    baseline_center = _rounded_box(
        ax,
        patches,
        0.23,
        0.19,
        0.24,
        0.13,
        "BASELINE\nPyTorch eager · CPU · FP32",
        face=PALE_GREY,
        edge=BASELINE,
        size=10.5,
    )
    optimized_center = _rounded_box(
        ax,
        patches,
        0.53,
        0.19,
        0.24,
        0.13,
        "OPTIMIZED\nExecuTorch / XNNPACK · CPU · FP32\nverified delegation",
        face=PALE_TEAL,
        edge=OPTIMIZED,
        size=10.5,
    )
    _arrow(ax, patches, (baseline_center[0], 0.32), (0.47, 0.52))
    _arrow(ax, patches, (optimized_center[0], 0.32), (0.51, 0.52))

    exclusion = patches.FancyBboxPatch(
        (0.12, 0.055),
        0.76,
        0.07,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor=PALE_GREY,
        edgecolor=GRID,
        linewidth=1.0,
    )
    ax.add_patch(exclusion)
    ax.text(
        0.5,
        0.09,
        "Excluded from latency: JPEG decode · file I/O · runtime startup · conversion · warmup",
        ha="center",
        va="center",
        fontsize=10.5,
        color=MUTED,
    )
    paths = _save(fig, output_dir, "guardian-angel-system-timing")
    plt.close(fig)
    return paths


def render_cross_platform(data: FigureData, output_dir: Path) -> tuple[Path, Path]:
    _, plt, _ = _configure_matplotlib()
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 7.2), sharex=True)
    fig.subplots_adjust(left=0.18, right=0.94, top=0.84, bottom=0.16, hspace=0.55)
    fig.suptitle(
        "Held-out p95 latency on two Arm platforms",
        x=0.5,
        y=0.955,
        fontsize=20,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.5,
        0.905,
        "Within-platform stack comparisons · decoded RGB → preprocessing → inference → decision",
        ha="center",
        fontsize=11.5,
        color=MUTED,
    )
    maximum = max(platform.baseline_ms for platform in data.platforms) * 1.14
    for ax, platform in zip(axes, data.platforms, strict=True):
        values = [platform.baseline_ms, platform.optimized_ms]
        labels = [
            f"PyTorch eager\n{platform.baseline_threads} thread",
            f"ExecuTorch / XNNPACK\n{platform.optimized_threads} threads",
        ]
        bars = ax.barh([1, 0], values, height=0.46, color=[BASELINE, OPTIMIZED])
        ax.set_yticks([1, 0], labels, fontsize=10.5)
        ax.set_xlim(0, maximum)
        ax.set_title(
            f"{platform.name}  ·  {platform.architecture}",
            loc="left",
            pad=10,
            fontsize=14,
            fontweight="bold",
        )
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                value + maximum * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f} ms",
                va="center",
                ha="left",
                fontsize=11,
                fontweight="bold",
                color=INK,
            )
        ax.text(
            0.985,
            0.52,
            f"{platform.speedup:.3f}\N{MULTIPLICATION SIGN} faster",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=OPTIMIZED,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": PALE_TEAL, "edgecolor": OPTIMIZED},
        )
        ax.text(
            0.985,
            0.18,
            f"{platform.matching_decisions:,} / {platform.compared_frames:,} decisions preserved",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=10.5,
            color=MUTED,
        )
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("p95 decoded-RGB-to-decision latency (ms)")
    fig.text(
        0.5,
        0.06,
        (
            f"{data.runs} complete runs  ·  {data.latency_observations:,} latency observations "
            f"per implementation  ·  {data.unique_frames:,} unique TEST frames"
        ),
        ha="center",
        fontsize=10.5,
        color=MUTED,
    )
    paths = _save(fig, output_dir, "guardian-angel-arm-latency")
    plt.close(fig)
    return paths


def render_quality_guardrails(data: FigureData, output_dir: Path) -> tuple[Path, Path]:
    _, plt, _ = _configure_matplotlib()
    fig, (ax, weather_ax) = plt.subplots(
        1,
        2,
        figsize=(12.8, 7.2),
        gridspec_kw={"width_ratios": [2.15, 0.85]},
    )
    fig.subplots_adjust(left=0.085, right=0.96, top=0.82, bottom=0.19, wspace=0.28)
    fig.suptitle(
        "Fastest is not the winner unless quality holds",
        x=0.5,
        y=0.955,
        fontsize=20,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.5,
        0.905,
        "VALIDATION selects the runtime · held-out TEST only confirms the frozen choice",
        ha="center",
        fontsize=11.5,
        color=MUTED,
    )

    compact = {
        "eager_fp32": "PyTorch eager",
        "torchscript_fp32": "TorchScript FP32",
        "onnxruntime_fp32": "ONNX FP32",
        "executorch_xnnpack_fp32_t1": "XNNPACK FP32 · 1T",
        "executorch_xnnpack_fp32_t2": "XNNPACK FP32 · 2T",
        "executorch_xnnpack_int8_t2": "XNNPACK INT8 · 2T",
        "onnxruntime_int8": "ONNX INT8",
    }
    annotations = {
        "eager_fp32": (-6, 12, "center"),
        "torchscript_fp32": (-6, -19, "center"),
        "onnxruntime_fp32": (8, 18, "left"),
        "executorch_xnnpack_fp32_t1": (-10, 18, "right"),
        "executorch_xnnpack_fp32_t2": (9, -19, "left"),
        "executorch_xnnpack_int8_t2": (9, 10, "left"),
        "onnxruntime_int8": (9, 10, "left"),
    }
    for candidate in data.candidates:
        if candidate.key == data.winner_key:
            color, marker, size, zorder = OPTIMIZED, "*", 260, 5
        elif not candidate.valid:
            color, marker, size, zorder = REJECTED, "X", 125, 4
        else:
            color, marker, size, zorder = BASELINE, "o", 70, 3
        ax.scatter(
            candidate.p95_ms,
            candidate.recall,
            s=size,
            color=color,
            marker=marker,
            edgecolors=PAPER,
            linewidths=1.2,
            zorder=zorder,
        )
        dx, dy, horizontal_alignment = annotations[candidate.key]
        suffix = (
            " · WINNER"
            if candidate.key == data.winner_key
            else " · REJECT"
            if not candidate.valid
            else ""
        )
        ax.annotate(
            compact[candidate.key] + suffix,
            (candidate.p95_ms, candidate.recall),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=horizontal_alignment,
            fontsize=9.2,
            fontweight="bold"
            if candidate.key == data.winner_key or not candidate.valid
            else "normal",
            color=color if candidate.key == data.winner_key or not candidate.valid else INK,
        )
    ax.axhline(
        data.recall_floor,
        color=REJECTED,
        linestyle="--",
        linewidth=1.3,
        alpha=0.8,
        label=f"crossing-recall floor {data.recall_floor:.3f}",
    )
    ax.fill_between(
        [0, 12.4],
        [data.recall_floor, data.recall_floor],
        [0.79, 0.79],
        color=OPTIMIZED,
        alpha=0.035,
    )
    ax.set_xlim(0, 12.4)
    ax.set_ylim(-0.055, 0.80)
    ax.set_xlabel("p95 decoded-RGB-to-decision latency (ms)  ·  lower is better")
    ax.set_ylabel("Validation crossing recall  ·  higher is better")
    ax.set_title("Candidate selection", loc="left", fontsize=14, fontweight="bold")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)

    weather_names = ["Standard", "Adverse\nweather"]
    weather_values = [data.standard_recall, data.adverse_recall]
    bars = weather_ax.bar(
        weather_names,
        weather_values,
        color=[OPTIMIZED, REJECTED],
        width=0.58,
    )
    weather_ax.set_ylim(0, 1.0)
    weather_ax.set_ylabel("Crossing recall")
    weather_ax.set_title("Held-out TEST limitation", loc="left", fontsize=14, fontweight="bold")
    weather_ax.grid(axis="y", color=GRID, linewidth=0.8)
    weather_ax.set_axisbelow(True)
    for bar, value in zip(bars, weather_values, strict=True):
        weather_ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.035,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color=INK,
        )
    weather_ax.text(
        0.5,
        -0.17,
        "Disclosed limitation\n—not a safety claim",
        transform=weather_ax.transAxes,
        ha="center",
        va="center",
        fontsize=10.5,
        color=REJECTED,
        fontweight="bold",
    )
    for axis in (ax, weather_ax):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.045,
        (
            "Both faster INT8 candidates failed crossing recall, event recall, AUPRC and F1 "
            "guardrails; the selected FP32 XNNPACK runtime passed."
        ),
        ha="center",
        fontsize=10.3,
        color=MUTED,
    )
    paths = _save(fig, output_dir, "guardian-angel-quality-guardrails")
    plt.close(fig)
    return paths


def generate_figures(data: FigureData, output_dir: Path) -> tuple[Path, ...]:
    """Generate all SVG and PNG artifacts in stable filename order."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for renderer in (render_architecture, render_cross_platform, render_quality_guardrails):
        generated.extend(renderer(data, output_dir))
    return tuple(generated)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Guardian Angel paper figures from frozen machine-readable reports."
    )
    parser.add_argument(
        "--cross-platform-report",
        type=Path,
        default=Path("reports/arm_cross_platform_validation.json"),
    )
    parser.add_argument(
        "--optimization-report",
        type=Path,
        default=Path("reports/crossing_model_arm_optimization.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("assets/figures"))
    args = parser.parse_args()
    data = load_figure_data(args.cross_platform_report, args.optimization_report)
    for path in generate_figures(data, args.output_dir):
        print(f"WROTE {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
