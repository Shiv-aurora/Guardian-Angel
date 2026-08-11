import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from deadlineai.crossing.data import CrossingFrameRecord, SourceCategory, SplitName
from deadlineai.crossing.model import CrossingModelConfig
from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.training import (
    CrossingFrameDataset,
    TrainingConfig,
    compute_training_pos_weight,
    create_training_loaders,
    score_frame_records,
    select_validation_threshold,
    train_frame_records,
)


def _jpeg(path: Path, rgb: np.ndarray) -> None:
    assert cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _record(
    path: Path,
    *,
    index: int,
    label: int,
    split: SplitName,
    sequence: str | None = None,
) -> CrossingFrameRecord:
    return CrossingFrameRecord(
        sequence_id=sequence or f"sequence-{split.value}",
        frame_index=index,
        label=label,
        path=path,
        source_category=SourceCategory.STANDARD,
        split=split,
    )


def _records(tmp_path: Path) -> tuple[list[CrossingFrameRecord], list[CrossingFrameRecord]]:
    train: list[CrossingFrameRecord] = []
    validation: list[CrossingFrameRecord] = []
    for split, target in ((SplitName.TRAIN, train), (SplitName.VALIDATION, validation)):
        for index, label in enumerate((0, 0, 1, 1)):
            path = tmp_path / f"{split.value}-{index}-{label}.jpg"
            value = 32 + label * 160 + index
            _jpeg(path, np.full((32, 32, 3), value, dtype=np.uint8))
            target.append(_record(path, index=index, label=label, split=split))
    return train, validation


def test_dataset_decodes_current_jpeg_and_train_flip_is_seeded(tmp_path):
    # The asymmetric frame makes a horizontal flip observable after preprocessing.
    rgb = np.zeros((8, 12, 3), dtype=np.uint8)
    rgb[:, :6] = [220, 20, 10]
    path = tmp_path / "frame.jpg"
    _jpeg(path, rgb)
    record = _record(path, index=0, label=1, split=SplitName.TRAIN)
    config = PreprocessConfig(width=12, height=8)
    first = CrossingFrameDataset(
        [record], config, training=True, seed=4, horizontal_flip_probability=1.0
    )
    second = CrossingFrameDataset(
        [record], config, training=True, seed=4, horizontal_flip_probability=1.0
    )

    first.set_epoch(2)
    second.set_epoch(2)
    sample = first[0]

    assert torch.equal(sample["input"], second[0]["input"])
    assert sample["input"].shape == (3, 8, 12)
    assert sample["label"] == 1.0
    assert sample["split"] == "train"
    assert sample["input"][0, :, -1].mean() > sample["input"][0, :, 0].mean()


def test_loaders_shuffle_without_replacement_and_leave_validation_untouched(tmp_path):
    train, validation = _records(tmp_path)
    config = TrainingConfig(batch_size=2, horizontal_flip_probability=1.0, seed=3)

    loaders = create_training_loaders(
        train,
        validation,
        PreprocessConfig(width=32, height=32),
        config,
    )

    assert isinstance(loaders.train.sampler, RandomSampler)
    assert loaders.train.sampler.replacement is False
    assert isinstance(loaders.validation.sampler, SequentialSampler)
    assert loaders.validation_dataset.training is False
    assert loaders.validation_dataset.horizontal_flip_probability == 0.0


def test_pos_weight_rejects_nontrain_data_and_uses_train_labels_only(tmp_path):
    train, validation = _records(tmp_path)
    train = train[:3]

    assert compute_training_pos_weight(train) == 2.0
    with pytest.raises(ValueError, match="TRAIN records only"):
        compute_training_pos_weight([*train, validation[0]])


class _MeanLogit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        return (inputs.mean(dim=(1, 2, 3), keepdim=False) * self.scale).unsqueeze(1)


def test_scoring_returns_stable_scored_frames_and_threshold_selection_is_validation_only(tmp_path):
    _, validation = _records(tmp_path)
    preprocessing = PreprocessConfig(width=32, height=32)

    scores = score_frame_records(_MeanLogit(), validation, preprocessing, batch_size=2)
    selection = select_validation_threshold(
        _MeanLogit(),
        validation,
        preprocessing,
        minimum_specificity=0.5,
        batch_size=2,
    )

    assert [frame.frame_index for frame in scores] == [0, 1, 2, 3]
    assert [frame.label for frame in scores] == [0, 0, 1, 1]
    assert all(0.0 <= frame.probability <= 1.0 for frame in scores)
    assert 0.0 <= selection["selected_threshold"] <= 1.0
    with pytest.raises(ValueError, match="validation records only"):
        select_validation_threshold(
            _MeanLogit(),
            [_record(validation[0].path, index=0, label=0, split=SplitName.TEST)],
            preprocessing,
            minimum_specificity=0.5,
        )


def test_no_download_synthetic_training_smoke_writes_best_validation_history(tmp_path):
    train, validation = _records(tmp_path)
    preprocessing = PreprocessConfig(width=32, height=32)
    model_config = CrossingModelConfig(
        input_width=32,
        input_height=32,
        weights_id=None,
        initialization_seed=2,
    )

    result = train_frame_records(
        train,
        validation,
        model_config=model_config,
        preprocessing=preprocessing,
        training=TrainingConfig(
            epochs=3,
            batch_size=2,
            learning_rate=0.0,
            early_stopping_patience=1,
            minimum_validation_specificity=0.5,
            horizontal_flip_probability=0.0,
            seed=9,
        ),
        output_directory=tmp_path / "training-output",
        nominal_fps=30.0,
        dataset_fingerprint_sha256="a" * 64,
        split_fingerprint_sha256="b" * 64,
    )

    history = [json.loads(line) for line in result.history_path.read_text().splitlines()]
    saved_config = json.loads((result.output_directory / "training_config.json").read_text())
    assert result.checkpoint_path.is_file()
    assert len(result.checkpoint_sha256) == 64
    assert result.best_epoch == 1
    assert result.stopped_early is True
    assert len(result.history) == len(history) == 2
    assert history[0]["is_best"] is True
    assert history[1]["is_best"] is False
    assert saved_config["test_data_used_for_selection"] is False
    assert saved_config["train_pos_weight"] == 1.0
