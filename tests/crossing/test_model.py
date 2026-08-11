import json

import pytest
import torch

from deadlineai.crossing.model import (
    IMAGENET_WEIGHTS_ID,
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    build_crossing_model,
    load_crossing_checkpoint,
    resolve_device,
    save_crossing_checkpoint,
    sha256_file,
)
from deadlineai.crossing.preprocess import PreprocessConfig


def _metadata() -> CrossingCheckpointMetadata:
    model = CrossingModelConfig(
        input_width=64,
        input_height=64,
        weights_id=None,
        initialization_seed=7,
    )
    return CrossingCheckpointMetadata(
        model=model,
        preprocessing=PreprocessConfig(width=64, height=64),
        alert_threshold=0.42,
        training_seed=11,
        selected_epoch=3,
        dataset_fingerprint_sha256="a" * 64,
        split_fingerprint_sha256="b" * 64,
        threshold_selection="validation recall at fixed specificity",
    )


def test_model_factory_has_frozen_imagenet_default_and_one_logit_head():
    assert CrossingModelConfig().weights_id == IMAGENET_WEIGHTS_ID
    config = CrossingModelConfig(
        input_width=64,
        input_height=64,
        weights_id=None,
        initialization_seed=5,
    )
    model = build_crossing_model(config, load_pretrained=False)
    model.eval()

    with torch.inference_mode():
        output = model(torch.zeros((2, 3, 64, 64), dtype=torch.float32))

    assert output.shape == (2, 1)
    assert next(model.parameters()).device.type == "cpu"


def test_model_head_initialization_is_seeded_without_consuming_caller_rng():
    config = CrossingModelConfig(input_width=64, input_height=64, weights_id=None)
    torch.manual_seed(99)
    expected = torch.rand(1)
    torch.manual_seed(99)

    first = build_crossing_model(config, load_pretrained=False)
    actual = torch.rand(1)
    second = build_crossing_model(config, load_pretrained=False)

    assert torch.equal(actual, expected)
    assert torch.equal(first.classifier[-1].weight, second.classifier[-1].weight)


def test_checkpoint_metadata_is_canonical_hash_ready_and_dimension_checked():
    metadata = _metadata()

    serialized = json.dumps(metadata.canonical_dict(), sort_keys=True)

    assert metadata.sha256() == metadata.sha256()
    assert len(metadata.sha256()) == 64
    assert "mobilenet_v3_small" in serialized
    assert "validation recall" in serialized
    with pytest.raises(ValueError, match="dimensions must match"):
        CrossingCheckpointMetadata(
            model=metadata.model,
            preprocessing=PreprocessConfig(width=32, height=64),
            alert_threshold=0.5,
            training_seed=0,
            selected_epoch=0,
        )


def test_checkpoint_round_trip_is_cpu_safe_and_does_not_download_weights(tmp_path):
    metadata = _metadata()
    model = build_crossing_model(metadata.model, load_pretrained=False)
    model.eval()
    sample = torch.randn((1, 3, 64, 64))
    with torch.inference_mode():
        expected = model(sample)
    checkpoint = tmp_path / "crossing.pt"

    saved_hash = save_crossing_checkpoint(checkpoint, model, metadata)
    loaded = load_crossing_checkpoint(checkpoint)
    with torch.inference_mode():
        actual = loaded.model(sample)

    assert saved_hash == sha256_file(checkpoint) == loaded.artifact_sha256
    assert loaded.metadata == metadata
    assert next(loaded.model.parameters()).device.type == "cpu"
    assert loaded.model.training is False
    assert torch.equal(actual, expected)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        save_crossing_checkpoint(checkpoint, model, metadata)


def test_device_selection_never_silently_falls_back():
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="explicitly set"):
        resolve_device("auto")
