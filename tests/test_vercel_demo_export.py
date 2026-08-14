from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]


def _load_exporter():
    path = REPOSITORY / "scripts/export_vercel_demo.py"
    spec = importlib.util.spec_from_file_location("export_vercel_demo", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_static_vercel_export_is_attributed_bound_and_create_once(tmp_path, monkeypatch):
    module = _load_exporter()
    source = tmp_path / "source.jpg"
    source.write_bytes(b"validated-jpeg-bytes")
    public_payload = {
        "dataset_identifier": "fixture@1.0.0",
        "frames": [{"frame_index": 7, "image_url": "/frames/7.jpg"}],
    }
    payload = SimpleNamespace(
        frames=tuple(public_payload["frames"]),
        deadline_ms=10.0,
        nominal_fps=30.0,
        identities={"dataset_fingerprint_sha256": "a" * 64},
        source_frame=lambda frame_index: source if frame_index == 7 else None,
        to_dict=lambda: public_payload,
    )
    monkeypatch.setattr(module, "build_demo_payload", lambda *args, **kwargs: payload)
    monkeypatch.setattr(
        module,
        "render_demo_html",
        lambda _payload: "<!doctype html><style></style><main>demo</main>",
    )
    output = tmp_path / "site"

    identity = module.export_demo_site(
        output_directory=output,
        manifest=tmp_path / "manifest.json",
        split=tmp_path / "split.json",
        baseline_evidence=tmp_path / "baseline",
        optimized_evidence=tmp_path / "optimized",
        sequence_id="held-out-sequence",
        deadline_ms=10.0,
    )

    assert identity["frame_count"] == 1
    assert (output / "frames/7.jpg").read_bytes() == source.read_bytes()
    assert "DVS-PedX · CC BY 4.0" in (output / "index.html").read_text()
    assert "10.5281/zenodo.18226882" in (output / "credits.html").read_text()
    assert json.loads((output / "payload.json").read_text()) == public_payload
    headers = json.loads((output / "vercel.json").read_text())["headers"]
    assert headers[0]["headers"][0]["value"].endswith("immutable")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        module.export_demo_site(
            output_directory=output,
            manifest=tmp_path / "manifest.json",
            split=tmp_path / "split.json",
            baseline_evidence=tmp_path / "baseline",
            optimized_evidence=tmp_path / "optimized",
            sequence_id="held-out-sequence",
            deadline_ms=10.0,
        )
