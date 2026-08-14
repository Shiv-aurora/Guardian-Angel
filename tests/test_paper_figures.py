from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]


def _load_generator() -> ModuleType:
    path = REPOSITORY / "scripts/generate_paper_figures.py"
    spec = importlib.util.spec_from_file_location("generate_paper_figures", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_paper_figure_data_is_bound_to_frozen_reports() -> None:
    module = _load_generator()
    data = module.load_figure_data(
        REPOSITORY / "reports/arm_cross_platform_validation.json",
        REPOSITORY / "reports/crossing_model_arm_optimization.json",
    )

    assert data.architecture.input_width == 320
    assert data.architecture.input_height == 128
    assert data.architecture.threshold == pytest.approx(0.8422244787216187)
    assert [platform.baseline_ms for platform in data.platforms] == pytest.approx(
        [11.6504254, 8.134052]
    )
    assert [platform.optimized_ms for platform in data.platforms] == pytest.approx(
        [2.239875, 2.149505]
    )
    assert all(platform.matching_decisions == 24_759 for platform in data.platforms)
    assert data.runs == 3
    assert data.latency_observations == 74_277
    assert data.winner_key == "executorch_xnnpack_fp32_t2"
    assert data.standard_recall == pytest.approx(0.9208236658932715)
    assert data.adverse_recall == pytest.approx(0.3238888888888889)


def test_committed_paper_figures_have_both_delivery_formats() -> None:
    for stem in (
        "guardian-angel-system-timing",
        "guardian-angel-arm-latency",
        "guardian-angel-quality-guardrails",
    ):
        svg = REPOSITORY / "assets/figures" / f"{stem}.svg"
        png = REPOSITORY / "assets/figures" / f"{stem}.png"
        assert svg.read_text(encoding="utf-8").startswith("<?xml")
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
