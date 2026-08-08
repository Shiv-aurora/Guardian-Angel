import pytest

from deadlineai.dataset import DatasetError
from deadlineai.telemetry import load_telemetry


def test_load_and_lookup_telemetry(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    path.write_text(
        '\n{"timestamp_ms": 0, "robot_speed_mps": 0.5, "distance_m": 3}\n'
        '{"timestamp_ms": 100, "robot_speed_mps": 0.25}\n',
        encoding="utf-8",
    )

    series = load_telemetry(path)

    assert series.at_or_before(-1) is None
    assert series.at_or_before(99).robot_speed_mps == 0.5
    assert series.at_or_before(100).robot_speed_mps == 0.25
    assert series.samples[0].extras == {"distance_m": 3.0}


def test_telemetry_must_be_ordered(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    path.write_text(
        '{"timestamp_ms": 10, "robot_speed_mps": 1}\n{"timestamp_ms": 5, "robot_speed_mps": 1}\n',
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="ordered"):
        load_telemetry(path)


def test_telemetry_requires_speed(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    path.write_text('{"timestamp_ms": 10}\n', encoding="utf-8")

    with pytest.raises(DatasetError, match="robot_speed_mps"):
        load_telemetry(path)
