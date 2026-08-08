import csv
import json

import pytest

from deadlineai.evidence import EvidenceWriter, flatten_mapping


def test_evidence_writer_creates_all_artifacts(tmp_path):
    output = tmp_path / "run"
    EvidenceWriter(output).write(
        config={"deadline_ms": 100.0},
        environment={"machine": {"architecture": "test-arch"}},
        frame_records=[{"frame_index": 0, "total_ns": 123}],
        event_records=[{"event_id": "event-1", "detected": True}],
        summary={"deadline": {"violations": 0}},
    )

    assert {path.name for path in output.iterdir()} == {
        "config.json",
        "environment.json",
        "raw_frames.jsonl",
        "events.jsonl",
        "summary.json",
        "summary.csv",
    }
    assert json.loads((output / "raw_frames.jsonl").read_text()) == {
        "frame_index": 0,
        "total_ns": 123,
    }
    with (output / "summary.csv").open(newline="") as file:
        assert list(csv.reader(file))[1] == ["deadline.violations", "0"]


def test_evidence_writer_refuses_to_overwrite(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "summary.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        EvidenceWriter(output)


def test_flatten_mapping():
    assert flatten_mapping({"a": {"b": 1}, "c": None}) == {"a.b": 1, "c": None}
