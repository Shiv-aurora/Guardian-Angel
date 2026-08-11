"""Deterministic train/validation workflow for current-frame crossing classification."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from deadlineai.crossing.data import (
    CrossingDataError,
    CrossingFrameRecord,
    CrossingValidationReport,
    SplitName,
    iter_frame_records,
)
from deadlineai.crossing.metrics import ScoredFrame, quality_summary, select_threshold
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    build_crossing_model,
    resolve_device,
    save_crossing_checkpoint,
)
from deadlineai.crossing.preprocess import (
    PreprocessConfig,
    preprocess_rgb_tensor,
    seeded_horizontal_flip_rgb,
)
from deadlineai.environment import collect_environment
from deadlineai.evidence import write_jsonl


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Controls for a reproducible, bounded model-training run."""

    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    minimum_validation_specificity: float = 0.95
    horizontal_flip_probability: float = 0.5
    seed: int = 20260810
    num_workers: int = 0
    device: str = "cpu"
    train_frame_stride: int = 1

    def __post_init__(self) -> None:
        for name, value in (
            ("epochs", self.epochs),
            ("batch_size", self.batch_size),
            ("early_stopping_patience", self.early_stopping_patience),
            ("train_frame_stride", self.train_frame_stride),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int):
            raise ValueError("num_workers must be a nonnegative integer")
        if self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name, value in (
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name, value in (
            ("minimum_validation_specificity", self.minimum_validation_specificity),
            ("horizontal_flip_probability", self.horizontal_flip_probability),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"{name} must be between 0 and 1")
        if self.device not in {"cpu", "mps"}:
            raise ValueError("device must be explicitly set to 'cpu' or 'mps'")


@dataclass(frozen=True, slots=True)
class TrainingLoaders:
    train: Any
    validation: Any
    train_dataset: CrossingFrameDataset
    validation_dataset: CrossingFrameDataset


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    frames: tuple[ScoredFrame, ...]
    quality: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TrainingResult:
    output_directory: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    history_path: Path
    validation_predictions_path: Path
    history: tuple[dict[str, Any], ...]
    best_epoch: int
    best_alert_threshold: float
    best_validation_auprc: float
    best_validation_crossing_recall: float
    stopped_early: bool
    training_elapsed_s: float


def _decode_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() not in {".jpg", ".jpeg"}:
        raise CrossingDataError(f"training frame must be a JPEG file: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise CrossingDataError(f"JPEG frame cannot be decoded: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class CrossingFrameDataset:
    """PyTorch dataset that reads exactly one declared current frame per sample."""

    def __init__(
        self,
        records: Sequence[CrossingFrameRecord],
        preprocessing: PreprocessConfig,
        *,
        training: bool,
        seed: int,
        horizontal_flip_probability: float = 0.5,
    ) -> None:
        if not records:
            raise ValueError("crossing frame dataset cannot be empty")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal_flip_probability must be between 0 and 1")
        ordered = tuple(sorted(records, key=lambda item: (item.sequence_id, item.frame_index)))
        identities = {(record.sequence_id, record.frame_index) for record in ordered}
        if len(identities) != len(ordered):
            raise ValueError("crossing frame records contain duplicate sequence/frame identities")
        for record in ordered:
            if record.label not in (0, 1):
                raise ValueError("crossing frame labels must be 0 or 1")
        self.records = ordered
        self.preprocessing = preprocessing
        self.training = training
        self.seed = seed
        self.horizontal_flip_probability = horizontal_flip_probability
        self._epoch = 0

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self._epoch = epoch

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        rgb = _decode_rgb(record.path)
        if self.training:
            rgb = seeded_horizontal_flip_rgb(
                rgb,
                seed=self.seed,
                sample_index=index,
                epoch=self._epoch,
                probability=self.horizontal_flip_probability,
            )
        return {
            "input": preprocess_rgb_tensor(rgb, self.preprocessing),
            "label": np.float32(record.label),
            "sequence_id": record.sequence_id,
            "frame_index": record.frame_index,
            "source_category": record.source_category.value,
            "split": record.split.value,
        }


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch without changing execution devices."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _seed_loader_worker(_worker_id: int) -> None:
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def compute_training_pos_weight(records: Sequence[CrossingFrameRecord]) -> float:
    """Return negative/positive using TRAIN labels only, rejecting degenerate training sets."""
    if not records:
        raise ValueError("training records cannot be empty")
    non_train = [record for record in records if record.split is not SplitName.TRAIN]
    if non_train:
        raise ValueError("pos_weight may be computed from TRAIN records only")
    positives = sum(record.label == 1 for record in records)
    negatives = len(records) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("training records must contain both crossing classes")
    return negatives / positives


def create_training_loaders(
    train_records: Sequence[CrossingFrameRecord],
    validation_records: Sequence[CrossingFrameRecord],
    preprocessing: PreprocessConfig,
    config: TrainingConfig,
) -> TrainingLoaders:
    """Create shuffled-without-replacement train and untouched sequential validation loaders."""
    import torch
    from torch.utils.data import DataLoader

    if any(record.split is not SplitName.TRAIN for record in train_records):
        raise ValueError("train_records must contain only the train split")
    if any(record.split is not SplitName.VALIDATION for record in validation_records):
        raise ValueError("validation_records must contain only the validation split")
    train_dataset = CrossingFrameDataset(
        train_records,
        preprocessing,
        training=True,
        seed=config.seed,
        horizontal_flip_probability=config.horizontal_flip_probability,
    )
    validation_dataset = CrossingFrameDataset(
        validation_records,
        preprocessing,
        training=False,
        seed=config.seed,
        horizontal_flip_probability=0.0,
    )
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "worker_init_fn": _seed_loader_worker,
        "drop_last": False,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common,
    )
    return TrainingLoaders(
        train_loader,
        validation_loader,
        train_dataset,
        validation_dataset,
    )


def _one_logit(output: Any):
    if output.ndim == 2 and output.shape[1] == 1:
        return output[:, 0]
    if output.ndim == 1:
        return output
    raise RuntimeError(f"crossing model must return Bx1 or B logits, got {tuple(output.shape)}")


def _score_loader(model: Any, loader: Any, *, device: Any) -> tuple[ScoredFrame, ...]:
    import torch

    model.eval()
    scores: list[ScoredFrame] = []
    with torch.inference_mode():
        for batch in loader:
            logits = _one_logit(model(batch["input"].to(device)))
            probabilities = torch.sigmoid(logits).detach().cpu().tolist()
            labels = batch["label"].detach().cpu().to(torch.int64).tolist()
            indices = batch["frame_index"].detach().cpu().tolist()
            for sequence_id, frame_index, label, probability, category in zip(
                batch["sequence_id"],
                indices,
                labels,
                probabilities,
                batch["source_category"],
                strict=True,
            ):
                scores.append(
                    ScoredFrame(
                        sequence_id=sequence_id,
                        frame_index=int(frame_index),
                        label=int(label),
                        probability=float(probability),
                        source_category=category,
                    )
                )
    return tuple(scores)


def score_frame_records(
    model: Any,
    records: Sequence[CrossingFrameRecord],
    preprocessing: PreprocessConfig,
    *,
    device: str = "cpu",
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[ScoredFrame, ...]:
    """Score current frames in stable order; no threshold is selected or changed here."""
    from torch.utils.data import DataLoader

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    dataset = CrossingFrameDataset(
        records,
        preprocessing,
        training=False,
        seed=0,
        horizontal_flip_probability=0.0,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=_seed_loader_worker,
        drop_last=False,
    )
    selected_device = resolve_device(device)
    model.to(selected_device)
    return _score_loader(model, loader, device=selected_device)


def evaluate_frame_records(
    model: Any,
    records: Sequence[CrossingFrameRecord],
    preprocessing: PreprocessConfig,
    *,
    threshold: float,
    nominal_fps: float | None,
    device: str = "cpu",
    batch_size: int = 64,
    num_workers: int = 0,
) -> EvaluationResult:
    """Evaluate any frozen split at an already selected threshold."""
    frames = score_frame_records(
        model,
        records,
        preprocessing,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    return EvaluationResult(
        frames=frames,
        quality=quality_summary(frames, threshold, nominal_fps=nominal_fps),
    )


def select_validation_threshold(
    model: Any,
    records: Sequence[CrossingFrameRecord],
    preprocessing: PreprocessConfig,
    *,
    minimum_specificity: float,
    device: str = "cpu",
    batch_size: int = 64,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Select a threshold only when every supplied frame belongs to validation."""
    if any(record.split is not SplitName.VALIDATION for record in records):
        raise ValueError("threshold selection accepts validation records only")
    frames = score_frame_records(
        model,
        records,
        preprocessing,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    return select_threshold(frames, minimum_specificity=minimum_specificity)


def _validation_pass(
    model: Any,
    loader: Any,
    *,
    device: Any,
    loss_function: Any,
) -> tuple[tuple[ScoredFrame, ...], float]:
    import torch

    model.eval()
    total_loss = 0.0
    total_samples = 0
    scores: list[ScoredFrame] = []
    with torch.inference_mode():
        for batch in loader:
            inputs = batch["input"].to(device)
            labels = batch["label"].to(device=device, dtype=torch.float32)
            logits = _one_logit(model(inputs))
            loss = loss_function(logits, labels)
            total_loss += float(loss.detach().cpu()) * len(labels)
            total_samples += len(labels)
            probabilities = torch.sigmoid(logits).detach().cpu().tolist()
            raw_labels = labels.detach().cpu().to(torch.int64).tolist()
            indices = batch["frame_index"].detach().cpu().tolist()
            scores.extend(
                ScoredFrame(
                    sequence_id=sequence_id,
                    frame_index=int(frame_index),
                    label=int(label),
                    probability=float(probability),
                    source_category=category,
                )
                for sequence_id, frame_index, label, probability, category in zip(
                    batch["sequence_id"],
                    indices,
                    raw_labels,
                    probabilities,
                    batch["source_category"],
                    strict=True,
                )
            )
    return tuple(scores), total_loss / total_samples


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def train_frame_records(
    train_records: Sequence[CrossingFrameRecord],
    validation_records: Sequence[CrossingFrameRecord],
    *,
    model_config: CrossingModelConfig,
    preprocessing: PreprocessConfig,
    training: TrainingConfig,
    output_directory: str | Path,
    nominal_fps: float | None,
    dataset_fingerprint_sha256: str | None = None,
    split_fingerprint_sha256: str | None = None,
) -> TrainingResult:
    """Train and select a checkpoint exclusively from train and validation records."""
    import torch

    if (
        model_config.input_width != preprocessing.width
        or model_config.input_height != preprocessing.height
    ):
        raise ValueError("model and preprocessing input dimensions must match")
    if any(record.split is not SplitName.TRAIN for record in train_records):
        raise ValueError("train_records must contain only the train split")
    if any(record.split is not SplitName.VALIDATION for record in validation_records):
        raise ValueError("validation_records must contain only the validation split")
    source_train_frame_count = len(train_records)
    train_records = tuple(
        record for record in train_records if record.frame_index % training.train_frame_stride == 0
    )
    if not train_records:
        raise ValueError("training stride removed every training frame")

    output = Path(output_directory).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"training output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    seed_everything(training.seed)
    device = resolve_device(training.device)
    loaders = create_training_loaders(
        train_records,
        validation_records,
        preprocessing,
        training,
    )
    pos_weight = compute_training_pos_weight(train_records)
    model = build_crossing_model(model_config, device=training.device, load_pretrained=True)
    loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device, dtype=torch.float32)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    history_path = output / "history.jsonl"
    checkpoint_path = output / "best.pt"
    validation_predictions_path = output / "best_validation_predictions.jsonl"
    _write_json(
        output / "training_config.json",
        {
            "schema_version": 1,
            "model": model_config.canonical_dict(),
            "preprocessing": asdict(preprocessing),
            "training": asdict(training),
            "source_train_frames": source_train_frame_count,
            "train_frames": len(train_records),
            "validation_frames": len(validation_records),
            "train_pos_weight": pos_weight,
            "dataset_fingerprint_sha256": dataset_fingerprint_sha256,
            "split_fingerprint_sha256": split_fingerprint_sha256,
            "selection_rule": "validation AUPRC, then validation crossing recall",
            "train_sampling": (
                "deterministic within-sequence frame_index modulo train_frame_stride"
            ),
            "validation_sampling": "all validation frames in stable sequence/frame order",
            "deterministic_algorithms": True,
            "test_data_used_for_selection": False,
        },
    )
    environment = collect_environment(
        repository=Path.cwd(),
        backend="torch-training",
        model_name=model_config.architecture,
        weights_id=model_config.weights_id,
        preprocess_mode="letterbox-imagenet-fp32",
        execution_mode="training",
        experiment="crossing-model-training",
        optimization_stage=0,
        device=training.device,
        precision="fp32",
        dataset_fingerprint_sha256=dataset_fingerprint_sha256,
    )
    environment["training_runtime"] = {
        "inference_benchmark": False,
        "device": training.device,
        "deterministic_algorithms": True,
        "num_workers": training.num_workers,
        "train_frame_stride": training.train_frame_stride,
    }
    _write_json(output / "training_environment.json", environment)

    history: list[dict[str, Any]] = []
    best_rank: tuple[float, float] | None = None
    best_epoch = 0
    best_threshold = 0.5
    best_checkpoint_hash = ""
    epochs_without_improvement = 0
    stopped_early = False
    started = time.perf_counter()
    with history_path.open("w", encoding="utf-8") as history_output:
        for epoch in range(1, training.epochs + 1):
            epoch_started = time.perf_counter()
            loaders.train_dataset.set_epoch(epoch - 1)
            model.train()
            training_loss = 0.0
            training_samples = 0
            for batch in loaders.train:
                inputs = batch["input"].to(device)
                labels = batch["label"].to(device=device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                logits = _one_logit(model(inputs))
                loss = loss_function(logits, labels)
                loss.backward()
                optimizer.step()
                training_loss += float(loss.detach().cpu()) * len(labels)
                training_samples += len(labels)

            validation_scores, validation_loss = _validation_pass(
                model,
                loaders.validation,
                device=device,
                loss_function=loss_function,
            )
            threshold_selection = select_threshold(
                validation_scores,
                minimum_specificity=training.minimum_validation_specificity,
            )
            selected_threshold = float(threshold_selection["selected_threshold"])
            validation_quality = quality_summary(
                validation_scores,
                selected_threshold,
                nominal_fps=nominal_fps,
            )
            frame_quality = validation_quality["frame"]
            auprc = float(frame_quality["auprc"])
            crossing_recall = float(frame_quality["crossing_recall"])
            rank = (auprc, crossing_recall)
            is_best = best_rank is None or rank > best_rank
            if is_best:
                best_rank = rank
                best_epoch = epoch
                best_threshold = selected_threshold
                epochs_without_improvement = 0
                metadata = CrossingCheckpointMetadata(
                    model=model_config,
                    preprocessing=preprocessing,
                    alert_threshold=selected_threshold,
                    training_seed=training.seed,
                    selected_epoch=epoch,
                    dataset_fingerprint_sha256=dataset_fingerprint_sha256,
                    split_fingerprint_sha256=split_fingerprint_sha256,
                    threshold_selection=(
                        "validation-only: maximize crossing recall subject to specificity floor; "
                        "checkpoint ranked by AUPRC then crossing recall"
                    ),
                )
                best_checkpoint_hash = save_crossing_checkpoint(
                    checkpoint_path,
                    model,
                    metadata,
                    overwrite=True,
                )
                write_jsonl(
                    validation_predictions_path,
                    (
                        {
                            "sequence_id": frame.sequence_id,
                            "frame_index": frame.frame_index,
                            "label": frame.label,
                            "probability": frame.probability,
                            "source_category": frame.source_category,
                            "split": SplitName.VALIDATION.value,
                        }
                        for frame in validation_scores
                    ),
                )
            else:
                epochs_without_improvement += 1

            epoch_record = {
                "epoch": epoch,
                "training_loss": training_loss / training_samples,
                "validation_loss": validation_loss,
                "validation_threshold_selection": threshold_selection,
                "validation_quality": validation_quality,
                "selection_rank": {"auprc": auprc, "crossing_recall": crossing_recall},
                "is_best": is_best,
                "epochs_without_improvement": epochs_without_improvement,
                "epoch_elapsed_s": time.perf_counter() - epoch_started,
            }
            history.append(epoch_record)
            history_output.write(json.dumps(epoch_record, sort_keys=True, allow_nan=False) + "\n")
            history_output.flush()
            if epochs_without_improvement >= training.early_stopping_patience:
                stopped_early = epoch < training.epochs
                break

    elapsed = time.perf_counter() - started
    assert best_rank is not None
    summary = {
        "schema_version": 1,
        "selection_source": "validation_only",
        "best_epoch": best_epoch,
        "best_alert_threshold": best_threshold,
        "best_validation_auprc": best_rank[0],
        "best_validation_crossing_recall": best_rank[1],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": best_checkpoint_hash,
        "best_validation_predictions": str(validation_predictions_path),
        "epochs_completed": len(history),
        "stopped_early": stopped_early,
        "training_elapsed_s": elapsed,
    }
    _write_json(output / "training_summary.json", summary)
    return TrainingResult(
        output_directory=output,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=best_checkpoint_hash,
        history_path=history_path,
        validation_predictions_path=validation_predictions_path,
        history=tuple(history),
        best_epoch=best_epoch,
        best_alert_threshold=best_threshold,
        best_validation_auprc=best_rank[0],
        best_validation_crossing_recall=best_rank[1],
        stopped_early=stopped_early,
        training_elapsed_s=elapsed,
    )


def train_crossing_model(
    report: CrossingValidationReport,
    *,
    model_config: CrossingModelConfig,
    preprocessing: PreprocessConfig,
    training: TrainingConfig,
    output_directory: str | Path,
    dataset_fingerprint_sha256: str | None = None,
    split_fingerprint_sha256: str | None = None,
) -> TrainingResult:
    """Train from the validated public frame iterator without ever consuming TEST records."""
    train_records = tuple(iter_frame_records(report, splits=[SplitName.TRAIN]))
    validation_records = tuple(iter_frame_records(report, splits=[SplitName.VALIDATION]))
    return train_frame_records(
        train_records,
        validation_records,
        model_config=model_config,
        preprocessing=preprocessing,
        training=training,
        output_directory=output_directory,
        nominal_fps=report.manifest.nominal_fps,
        dataset_fingerprint_sha256=dataset_fingerprint_sha256,
        split_fingerprint_sha256=split_fingerprint_sha256,
    )
