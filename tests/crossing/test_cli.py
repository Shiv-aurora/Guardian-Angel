import json
from types import SimpleNamespace

import pytest

import deadlineai.cli as cli_module
from deadlineai.cli import build_parser, main


def _write_crossing_fixture(tmp_path):
    sequences = []
    for number, labels in enumerate(([0, 1], [0, 0], [0, 1, 1], [0])):
        sequence_id = f"sequence-{number}"
        directory = tmp_path / "source" / sequence_id
        directory.mkdir(parents=True)
        for index, label in enumerate(labels):
            (directory / f"{index}-{label}.jpg").write_bytes(
                f"{sequence_id}-{index}-{label}".encode()
            )
        sequences.append(
            {
                "id": sequence_id,
                "image_sequence": directory.relative_to(tmp_path).as_posix(),
                "source_category": "standard",
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "crossing-v1",
                "dataset_version": "1.0.0",
                "nominal_fps": 30.0,
                "sequences": sequences,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_crossing_cli_defaults_point_to_full_source_and_frozen_metadata():
    prepare = build_parser().parse_args(["crossing", "prepare"])
    split = build_parser().parse_args(["crossing", "split"])
    validate = build_parser().parse_args(["crossing", "validate"])

    assert prepare.archive.as_posix().endswith("DVS_PedX_CARLA_FULL.tar.xz")
    assert prepare.extraction_root.as_posix() == "data/source/dvs-pedx/full-extracted"
    assert prepare.output.as_posix() == "data/crossing-v1"
    assert prepare.overwrite_extracted is False
    assert split.manifest.as_posix() == "data/crossing-v1/manifest.json"
    assert split.output.as_posix() == "splits/crossing-v1.json"
    assert validate.manifest == split.manifest
    assert validate.split == split.output
    assert validate.decode_images is False


def test_crossing_prepare_json_reports_real_preparer_fields(monkeypatch, tmp_path, capsys):
    prepared = SimpleNamespace(
        manifest=tmp_path / "manifest.json",
        archive=tmp_path / "source.tar.xz",
        source_root=tmp_path / "source",
        sequence_count=198,
        frame_count=178_200,
        negative_frame_count=150_000,
        positive_frame_count=28_200,
        crossing_event_count=80,
        category_counts={
            "standard": {"sequences": 117, "frames": 105_300},
            "adverse_weather": {"sequences": 81, "frames": 72_900},
        },
        published_count_discrepancies={},
        written_frame_count=178_200,
        reused_frame_count=0,
    )
    captured = {}

    def fake_prepare(**kwargs):
        captured.update(kwargs)
        return prepared

    monkeypatch.setattr(cli_module, "prepare_crossing_v1", fake_prepare)

    assert main(["crossing", "prepare", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["status"] == "PREPARED"
    assert payload["sequences"] == 198
    assert payload["category_counts"]["adverse_weather"]["sequences"] == 81
    assert captured["overwrite_extracted"] is False


def test_crossing_split_validate_audit_and_fingerprint_json_lifecycle(tmp_path, capsys):
    manifest = _write_crossing_fixture(tmp_path)
    split = tmp_path / "crossing-v1.json"

    assert (
        main(
            [
                "crossing",
                "split",
                "--manifest",
                str(manifest),
                "--output",
                str(split),
                "--seed",
                "12",
                "--json",
            ]
        )
        == 0
    )
    split_payload = json.loads(capsys.readouterr().out)
    assert split_payload["status"] == "SPLIT"
    assert sum(split_payload["sequence_counts"].values()) == 4
    assert split.is_file()

    # Identical regeneration is idempotent; a conflicting frozen seed is not overwritten.
    assert (
        main(
            [
                "crossing",
                "split",
                "--manifest",
                str(manifest),
                "--output",
                str(split),
                "--seed",
                "12",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "crossing",
                "split",
                "--manifest",
                str(manifest),
                "--output",
                str(split),
                "--seed",
                "13",
                "--json",
            ]
        )
        == 2
    )
    assert "refusing to replace nonmatching split" in capsys.readouterr().err

    common = ["--manifest", str(manifest), "--split", str(split), "--json"]
    assert main(["crossing", "validate", *common]) == 0
    validation = json.loads(capsys.readouterr().out)
    assert validation == {
        "dataset_identifier": "crossing-v1@1.0.0",
        "decoded_images": False,
        "frames": 8,
        "sequences": 4,
        "status": "VALID",
    }

    assert main(["crossing", "audit", *common]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["status"] == "AUDIT"
    assert audit["positive_frames"] == 3
    assert audit["crossing_events"] == 2

    assert main(["crossing", "fingerprint", *common]) == 0
    fingerprint = json.loads(capsys.readouterr().out)
    assert fingerprint["status"] == "FINGERPRINT"
    assert fingerprint["frame_count"] == 8
    assert len(fingerprint["digest"]) == 64
    assert "files" not in fingerprint


def test_crossing_validate_forwards_explicit_decode_flag(monkeypatch, tmp_path, capsys):
    calls = []
    report = SimpleNamespace(manifest=SimpleNamespace(identifier="crossing-v1@1.0.0"))

    def fake_validate(manifest, split, *, decode_images):
        calls.append((manifest, split, decode_images))
        return report

    monkeypatch.setattr(cli_module, "validate_crossing_dataset", fake_validate)
    monkeypatch.setattr(
        cli_module,
        "audit_crossing_dataset",
        lambda _report: {"sequences": 2, "frames": 4},
    )

    assert (
        main(
            [
                "crossing",
                "validate",
                "--manifest",
                str(tmp_path / "manifest.json"),
                "--split",
                str(tmp_path / "split.json"),
                "--decode-images",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["decoded_images"] is True
    assert calls[0][2] is True


@pytest.mark.parametrize("command", ["validate", "audit", "fingerprint"])
def test_crossing_read_commands_return_nonzero_for_missing_inputs(command, tmp_path, capsys):
    code = main(
        [
            "crossing",
            command,
            "--manifest",
            str(tmp_path / "missing-manifest.json"),
            "--split",
            str(tmp_path / "missing-split.json"),
            "--json",
        ]
    )

    assert code == 2
    assert capsys.readouterr().err.startswith("INVALID:")
