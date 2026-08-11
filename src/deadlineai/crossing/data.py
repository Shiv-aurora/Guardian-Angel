"""Frozen DVS-PedX CARLA RGB inventory, split, audit, and fingerprint controls."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import cv2

SCHEMA_VERSION = 1
DEFAULT_SPLIT_SEED = 20260810
DEFAULT_SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}
SPLIT_STRATEGY = "sequence_stratified_by_category_and_has_positive_v1"
_FRAME_NAME = re.compile(r"^(\d+)-([01])\.jpg$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

CROSSING_V1_DATASET_IDENTIFIER = "crossing-v1@1.0.0"
CROSSING_V1_DATASET_FINGERPRINT_SHA256 = (
    "e06bb17fa809c102e1719d8102984d585fc83c8cf9e74285fe853e8790d63359"
)
CROSSING_V1_SPLIT_SHA256 = "9f33c362d529862da260eeb7b5a6606d71e0c4d1d24397b9d2fc29e1c247fc26"


class CrossingDataError(ValueError):
    """Raised when crossing-v1 source data violates its frozen contract."""


class SourceCategory(StrEnum):
    STANDARD = "standard"
    ADVERSE_WEATHER = "adverse_weather"


class SplitName(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class CrossingProtocolIdentity:
    """Pinned dataset and split controls for an authoritative crossing experiment."""

    dataset_identifier: str
    dataset_fingerprint_sha256: str
    split_sha256: str
    split_seed: int
    split_strategy: str
    split_ratios: tuple[tuple[SplitName, float], ...]

    def __post_init__(self) -> None:
        if not self.dataset_identifier.strip():
            raise ValueError("dataset_identifier must be nonempty")
        for name in ("dataset_fingerprint_sha256", "split_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if (
            isinstance(self.split_seed, bool)
            or not isinstance(self.split_seed, int)
            or self.split_seed < 0
        ):
            raise ValueError("split_seed must be a nonnegative integer")
        if not isinstance(self.split_strategy, str) or not self.split_strategy.strip():
            raise ValueError("split_strategy must be nonempty")
        if {split for split, _ in self.split_ratios} != set(SplitName):
            raise ValueError("split_ratios must define train, validation, and test")
        if not math.isclose(sum(value for _, value in self.split_ratios), 1.0, abs_tol=1e-9):
            raise ValueError("split_ratios must sum to 1")
        if any(not math.isfinite(value) or value < 0.0 for _, value in self.split_ratios):
            raise ValueError("split_ratios must contain nonnegative finite values")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_identifier": self.dataset_identifier,
            "dataset_fingerprint_sha256": self.dataset_fingerprint_sha256,
            "split_sha256": self.split_sha256,
            "split_seed": self.split_seed,
            "split_strategy": self.split_strategy,
            "split_ratios": {split.value: ratio for split, ratio in sorted(self.split_ratios)},
        }


CANONICAL_CROSSING_V1_PROTOCOL = CrossingProtocolIdentity(
    dataset_identifier=CROSSING_V1_DATASET_IDENTIFIER,
    dataset_fingerprint_sha256=CROSSING_V1_DATASET_FINGERPRINT_SHA256,
    split_sha256=CROSSING_V1_SPLIT_SHA256,
    split_seed=DEFAULT_SPLIT_SEED,
    split_strategy=SPLIT_STRATEGY,
    split_ratios=tuple((split, DEFAULT_SPLIT_RATIOS[split.value]) for split in SplitName),
)


@dataclass(frozen=True, slots=True)
class CrossingFrame:
    index: int
    label: int
    path: Path


@dataclass(frozen=True, slots=True)
class CrossingSequenceSource:
    id: str
    image_sequence: Path
    source_category: SourceCategory


@dataclass(frozen=True, slots=True)
class CrossingSequence:
    id: str
    image_sequence: Path
    source_category: SourceCategory
    split: SplitName


@dataclass(frozen=True, slots=True)
class CrossingFrameRecord:
    """Model-facing record; labels and provenance stay separate from image tensors."""

    sequence_id: str
    frame_index: int
    label: int
    path: Path
    source_category: SourceCategory
    split: SplitName


@dataclass(frozen=True, slots=True)
class CrossingSplitDefinition:
    dataset_identifier: str
    seed: int
    strategy: str
    ratios: tuple[tuple[SplitName, float], ...]
    assignments: tuple[tuple[str, SplitName], ...]

    def assignment_map(self) -> dict[str, SplitName]:
        return dict(self.assignments)

    def to_dict(self) -> dict[str, Any]:
        by_split = {split.value: [] for split in SplitName}
        for sequence_id, split in self.assignments:
            by_split[split.value].append(sequence_id)
        return {
            "schema_version": SCHEMA_VERSION,
            "dataset_identifier": self.dataset_identifier,
            "seed": self.seed,
            "strategy": self.strategy,
            "ratios": {split.value: ratio for split, ratio in self.ratios},
            "splits": by_split,
        }


@dataclass(frozen=True, slots=True)
class CrossingManifest:
    dataset_name: str
    dataset_version: str
    nominal_fps: float
    sequences: tuple[CrossingSequence, ...]
    source_path: Path
    split_path: Path
    split_definition: CrossingSplitDefinition

    @property
    def identifier(self) -> str:
        return f"{self.dataset_name}@{self.dataset_version}"


@dataclass(frozen=True, slots=True)
class SequenceInventory:
    sequence: CrossingSequence
    frames: tuple[CrossingFrame, ...]
    crossing_event_count: int
    width: int | None = None
    height: int | None = None

    @property
    def has_positive(self) -> bool:
        return any(frame.label == 1 for frame in self.frames)

    @property
    def positive_frames(self) -> int:
        return sum(frame.label == 1 for frame in self.frames)

    @property
    def negative_frames(self) -> int:
        return len(self.frames) - self.positive_frames


@dataclass(frozen=True, slots=True)
class CrossingValidationReport:
    manifest: CrossingManifest
    inventories: tuple[SequenceInventory, ...]


def enforce_crossing_protocol_identity(
    report: CrossingValidationReport,
    fingerprint: Mapping[str, Any],
    protocol: CrossingProtocolIdentity = CANONICAL_CROSSING_V1_PROTOCOL,
) -> dict[str, Any]:
    """Fail closed unless validated data matches every pinned protocol identity field."""

    split = report.manifest.split_definition
    actual_ratios = {name.value: value for name, value in split.ratios}
    expected_ratios = {name.value: value for name, value in protocol.split_ratios}
    checks = {
        "dataset_identifier": (
            report.manifest.identifier,
            protocol.dataset_identifier,
        ),
        "dataset_fingerprint_sha256": (
            fingerprint.get("digest"),
            protocol.dataset_fingerprint_sha256,
        ),
        "split_sha256": (
            fingerprint.get("split_sha256"),
            protocol.split_sha256,
        ),
        "split_seed": (split.seed, protocol.split_seed),
        "split_strategy": (split.strategy, protocol.split_strategy),
        "split_ratios": (actual_ratios, expected_ratios),
    }
    mismatches = [
        f"{name}: actual={actual!r}, expected={expected!r}"
        for name, (actual, expected) in checks.items()
        if actual != expected
    ]
    if mismatches:
        raise CrossingDataError(
            "dataset does not match the pinned crossing protocol identity; " + "; ".join(mismatches)
        )
    return protocol.to_dict()


@dataclass(frozen=True, slots=True)
class CrossingSourceManifest:
    dataset_name: str
    dataset_version: str
    nominal_fps: float
    sequences: tuple[CrossingSequenceSource, ...]
    source_path: Path

    @property
    def identifier(self) -> str:
        return f"{self.dataset_name}@{self.dataset_version}"


def parse_frame_filename(filename: str | Path) -> tuple[int, int]:
    """Parse the complete official ``<index>-<0|1>.jpg`` filename contract."""
    name = Path(filename).name
    match = _FRAME_NAME.fullmatch(name)
    if match is None:
        raise CrossingDataError(
            f"invalid crossing frame filename {name!r}; expected <index>-<0|1>.jpg"
        )
    return int(match.group(1)), int(match.group(2))


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CrossingDataError(f"required file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CrossingDataError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CrossingDataError(f"expected a JSON object in {path}")
    return value


def _required_string(data: Mapping[str, Any], key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CrossingDataError(f"{context}.{key} must be a nonempty string")
    return value


def _parse_ratios(raw: Any) -> tuple[tuple[SplitName, float], ...]:
    if not isinstance(raw, dict) or set(raw) != {split.value for split in SplitName}:
        raise CrossingDataError("split.ratios must define train, validation, and test")
    ratios: list[tuple[SplitName, float]] = []
    for split in SplitName:
        value = raw[split.value]
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise CrossingDataError(f"split.ratios.{split.value} must be nonnegative")
        ratios.append((split, float(value)))
    if not math.isclose(sum(value for _, value in ratios), 1.0, abs_tol=1e-9):
        raise CrossingDataError("split ratios must sum to 1")
    return tuple(ratios)


def load_crossing_sources(
    path: str | Path, *, require_directories: bool = True
) -> CrossingSourceManifest:
    """Load the task-aligned manifest before split assignments are applied."""
    source_path = Path(path).expanduser().resolve()
    data = _read_json_object(source_path)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise CrossingDataError(f"{source_path}: schema_version must be {SCHEMA_VERSION}")
    dataset_name = _required_string(data, "dataset_name", "manifest")
    dataset_version = _required_string(data, "dataset_version", "manifest")
    nominal_fps = data.get("nominal_fps")
    if (
        isinstance(nominal_fps, bool)
        or not isinstance(nominal_fps, int | float)
        or nominal_fps <= 0
    ):
        raise CrossingDataError("manifest.nominal_fps must be positive")
    raw_sequences = data.get("sequences")
    if not isinstance(raw_sequences, list) or not raw_sequences:
        raise CrossingDataError("manifest.sequences must be a nonempty array")

    sequences: list[CrossingSequenceSource] = []
    seen_ids: set[str] = set()
    seen_paths: dict[Path, str] = {}
    for index, raw in enumerate(raw_sequences):
        context = f"manifest.sequences[{index}]"
        if not isinstance(raw, dict):
            raise CrossingDataError(f"{context} must be an object")
        sequence_id = _required_string(raw, "id", context)
        if sequence_id in seen_ids:
            raise CrossingDataError(f"duplicate sequence id: {sequence_id}")
        seen_ids.add(sequence_id)
        raw_path = _required_string(raw, "image_sequence", context)
        if Path(raw_path).is_absolute():
            raise CrossingDataError(f"{context}.image_sequence must be relative to the manifest")
        image_sequence = (source_path.parent / raw_path).resolve()
        previous_id = seen_paths.get(image_sequence)
        if previous_id is not None:
            raise CrossingDataError(
                f"sequence {sequence_id!r} aliases source directory used by {previous_id!r}"
            )
        seen_paths[image_sequence] = sequence_id
        if require_directories and not image_sequence.is_dir():
            raise CrossingDataError(
                f"required image-sequence directory does not exist: {image_sequence}"
            )
        try:
            category = SourceCategory(_required_string(raw, "source_category", context))
        except ValueError as exc:
            raise CrossingDataError(
                f"{context}.source_category must be standard or adverse_weather"
            ) from exc
        sequences.append(CrossingSequenceSource(sequence_id, image_sequence, category))
    return CrossingSourceManifest(
        dataset_name,
        dataset_version,
        float(nominal_fps),
        tuple(sequences),
        source_path,
    )


def load_split_definition(
    path: str | Path,
    *,
    dataset_identifier: str,
    sequence_ids: Sequence[str],
) -> CrossingSplitDefinition:
    split_path = Path(path).expanduser().resolve()
    data = _read_json_object(split_path)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise CrossingDataError(f"{split_path}: schema_version must be {SCHEMA_VERSION}")
    if _required_string(data, "dataset_identifier", "split") != dataset_identifier:
        raise CrossingDataError("split.dataset_identifier does not match the manifest")
    seed = data.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise CrossingDataError("split.seed must be a nonnegative integer")
    strategy = _required_string(data, "strategy", "split")
    ratios = _parse_ratios(data.get("ratios"))
    raw_splits = data.get("splits")
    if not isinstance(raw_splits, dict) or set(raw_splits) != {split.value for split in SplitName}:
        raise CrossingDataError("split.splits must define train, validation, and test")

    assignments: list[tuple[str, SplitName]] = []
    seen: set[str] = set()
    for split in SplitName:
        raw_ids = raw_splits[split.value]
        if not isinstance(raw_ids, list):
            raise CrossingDataError(f"split.splits.{split.value} must be an array")
        for index, value in enumerate(raw_ids):
            if not isinstance(value, str) or not value.strip():
                raise CrossingDataError(
                    f"split.splits.{split.value}[{index}] must be a nonempty sequence id"
                )
            if value in seen:
                raise CrossingDataError(f"sequence {value!r} occurs in multiple split entries")
            seen.add(value)
            assignments.append((value, split))

    expected = set(sequence_ids)
    if seen != expected:
        missing = sorted(expected - seen)
        unknown = sorted(seen - expected)
        raise CrossingDataError(
            f"split assignments do not exactly cover manifest sequences; "
            f"missing={missing}, unknown={unknown}"
        )
    return CrossingSplitDefinition(
        dataset_identifier,
        seed,
        strategy,
        ratios,
        tuple(sorted(assignments, key=lambda item: item[0])),
    )


def load_crossing_manifest(
    manifest_path: str | Path,
    split_path: str | Path,
    *,
    require_directories: bool = True,
) -> CrossingManifest:
    sources = load_crossing_sources(manifest_path, require_directories=require_directories)
    split = load_split_definition(
        split_path,
        dataset_identifier=sources.identifier,
        sequence_ids=[sequence.id for sequence in sources.sequences],
    )
    assignments = split.assignment_map()
    sequences = tuple(
        CrossingSequence(
            source.id,
            source.image_sequence,
            source.source_category,
            assignments[source.id],
        )
        for source in sources.sequences
    )
    return CrossingManifest(
        sources.dataset_name,
        sources.dataset_version,
        sources.nominal_fps,
        sequences,
        sources.source_path,
        Path(split_path).expanduser().resolve(),
        split,
    )


def _frame_paths(directory: Path) -> tuple[CrossingFrame, ...]:
    if not directory.is_dir():
        raise CrossingDataError(f"image-sequence directory does not exist: {directory}")
    candidates = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not candidates:
        raise CrossingDataError(f"image sequence contains no JPEG frames: {directory}")
    frames: list[CrossingFrame] = []
    seen: set[int] = set()
    for path in candidates:
        index, label = parse_frame_filename(path.name)
        if index in seen:
            raise CrossingDataError(f"duplicate frame index {index} in {directory}")
        seen.add(index)
        frames.append(CrossingFrame(index, label, path.resolve()))
    frames.sort(key=lambda frame: frame.index)
    actual = [frame.index for frame in frames]
    expected = list(range(len(frames)))
    if actual != expected:
        raise CrossingDataError(
            f"sequence frame indices must be contiguous from 0 in {directory}; "
            f"expected 0..{len(frames) - 1}"
        )
    return tuple(frames)


def _count_events(frames: Sequence[CrossingFrame]) -> int:
    count = 0
    previous_label = 0
    for frame in frames:
        if frame.label == 1 and previous_label == 0:
            count += 1
        previous_label = frame.label
    return count


def inventory_sequence(
    sequence: CrossingSequence, *, decode_images: bool = False
) -> SequenceInventory:
    frames = _frame_paths(sequence.image_sequence)
    width: int | None = None
    height: int | None = None
    if decode_images:
        dimensions: set[tuple[int, int]] = set()
        for frame in frames:
            image = cv2.imread(str(frame.path), cv2.IMREAD_COLOR)
            if image is None:
                raise CrossingDataError(f"JPEG frame cannot be decoded: {frame.path}")
            frame_height, frame_width = image.shape[:2]
            dimensions.add((int(frame_width), int(frame_height)))
        if len(dimensions) != 1:
            raise CrossingDataError(
                f"sequence has inconsistent decoded dimensions: {sequence.image_sequence}"
            )
        width, height = next(iter(dimensions))
    return SequenceInventory(sequence, frames, _count_events(frames), width, height)


def validate_crossing_dataset(
    manifest_path: str | Path,
    split_path: str | Path,
    *,
    decode_images: bool = False,
) -> CrossingValidationReport:
    """Validate structure and split integrity without changing any source file."""
    manifest = load_crossing_manifest(manifest_path, split_path, require_directories=True)
    inventories = tuple(
        inventory_sequence(sequence, decode_images=decode_images) for sequence in manifest.sequences
    )
    return CrossingValidationReport(manifest, inventories)


def iter_frame_records(
    report: CrossingValidationReport,
    *,
    splits: Sequence[SplitName | str] | None = None,
) -> Iterator[CrossingFrameRecord]:
    """Yield sequence-safe model input records in stable sequence/frame order."""
    allowed = {SplitName(value) for value in splits} if splits is not None else set(SplitName)
    for inventory in sorted(report.inventories, key=lambda item: item.sequence.id):
        sequence = inventory.sequence
        if sequence.split not in allowed:
            continue
        for frame in inventory.frames:
            yield CrossingFrameRecord(
                sequence.id,
                frame.index,
                frame.label,
                frame.path,
                sequence.source_category,
                sequence.split,
            )


def _allocate_counts(size: int, ratios: Mapping[SplitName, float]) -> dict[SplitName, int]:
    raw = {split: size * ratios[split] for split in SplitName}
    counts = {split: math.floor(raw[split]) for split in SplitName}
    remaining = size - sum(counts.values())
    order = sorted(SplitName, key=lambda split: (-(raw[split] - counts[split]), split.value))
    for split in order[:remaining]:
        counts[split] += 1

    positive_splits = [split for split in SplitName if ratios[split] > 0]
    if size >= len(positive_splits):
        for empty in [split for split in positive_splits if counts[split] == 0]:
            donor = max(positive_splits, key=lambda split: (counts[split], ratios[split]))
            if counts[donor] <= 1:
                break
            counts[donor] -= 1
            counts[empty] += 1
    return counts


def build_stratified_split(
    sequences: Sequence[CrossingSequenceSource],
    *,
    dataset_identifier: str,
    seed: int = DEFAULT_SPLIT_SEED,
    ratios: Mapping[str | SplitName, float] | None = None,
) -> CrossingSplitDefinition:
    """Assign whole sequences, stratified only by category and observed label presence."""
    if not dataset_identifier.strip():
        raise CrossingDataError("dataset_identifier must be nonempty")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise CrossingDataError("seed must be a nonnegative integer")
    raw_ratios = DEFAULT_SPLIT_RATIOS if ratios is None else ratios
    try:
        normalized_ratios = {SplitName(key).value: value for key, value in raw_ratios.items()}
    except ValueError as exc:
        raise CrossingDataError("split ratios contain an unknown split name") from exc
    ratio_pairs = _parse_ratios(normalized_ratios)
    ratio_map = dict(ratio_pairs)

    seen_ids: set[str] = set()
    seen_paths: dict[Path, str] = {}
    strata: dict[tuple[SourceCategory, bool], list[str]] = defaultdict(list)
    for source in sequences:
        if source.id in seen_ids:
            raise CrossingDataError(f"duplicate sequence id: {source.id}")
        seen_ids.add(source.id)
        resolved_path = source.image_sequence.resolve()
        previous_id = seen_paths.get(resolved_path)
        if previous_id is not None:
            raise CrossingDataError(
                f"sequence {source.id!r} aliases source directory used by {previous_id!r}"
            )
        seen_paths[resolved_path] = source.id
        frames = _frame_paths(source.image_sequence)
        strata[(source.source_category, any(frame.label == 1 for frame in frames))].append(
            source.id
        )

    assignments: list[tuple[str, SplitName]] = []
    for (category, has_positive), sequence_ids in sorted(
        strata.items(), key=lambda item: (item[0][0].value, item[0][1])
    ):
        stable_ids = sorted(sequence_ids)
        stratum_seed = int.from_bytes(
            hashlib.sha256(f"{seed}\0{category.value}\0{int(has_positive)}".encode()).digest()[:8],
            "big",
        )
        random.Random(stratum_seed).shuffle(stable_ids)
        counts = _allocate_counts(len(stable_ids), ratio_map)
        offset = 0
        for split in SplitName:
            next_offset = offset + counts[split]
            assignments.extend(
                (sequence_id, split) for sequence_id in stable_ids[offset:next_offset]
            )
            offset = next_offset
    return CrossingSplitDefinition(
        dataset_identifier,
        seed,
        SPLIT_STRATEGY,
        ratio_pairs,
        tuple(sorted(assignments, key=lambda item: item[0])),
    )


def write_split_definition(definition: CrossingSplitDefinition, path: str | Path) -> Path:
    """Write one canonical, reviewable split document."""
    output = Path(path)
    content = json.dumps(definition.to_dict(), indent=2, sort_keys=True) + "\n"
    if output.exists():
        if not output.is_file() or output.read_text(encoding="utf-8") != content:
            raise CrossingDataError(f"refusing to replace nonmatching split definition: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    return output


def _empty_group() -> dict[str, int]:
    return {
        "sequences": 0,
        "sequences_with_positive": 0,
        "frames": 0,
        "negative_frames": 0,
        "positive_frames": 0,
        "crossing_events": 0,
    }


def _add_inventory(group: dict[str, int], inventory: SequenceInventory) -> None:
    group["sequences"] += 1
    group["sequences_with_positive"] += int(inventory.has_positive)
    group["frames"] += len(inventory.frames)
    group["negative_frames"] += inventory.negative_frames
    group["positive_frames"] += inventory.positive_frames
    group["crossing_events"] += inventory.crossing_event_count


def audit_crossing_dataset(report: CrossingValidationReport) -> dict[str, Any]:
    """Return compact composition evidence without any detector or model execution."""
    overall = _empty_group()
    by_split = {split.value: _empty_group() for split in SplitName}
    by_category = {category.value: _empty_group() for category in SourceCategory}
    by_split_and_category = {
        split.value: {category.value: _empty_group() for category in SourceCategory}
        for split in SplitName
    }
    dimensions: set[tuple[int, int]] = set()
    for inventory in report.inventories:
        _add_inventory(overall, inventory)
        _add_inventory(by_split[inventory.sequence.split.value], inventory)
        _add_inventory(by_category[inventory.sequence.source_category.value], inventory)
        _add_inventory(
            by_split_and_category[inventory.sequence.split.value][
                inventory.sequence.source_category.value
            ],
            inventory,
        )
        if inventory.width is not None and inventory.height is not None:
            dimensions.add((inventory.width, inventory.height))
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_identifier": report.manifest.identifier,
        "nominal_fps": report.manifest.nominal_fps,
        **overall,
        "sequences_without_positive": overall["sequences"] - overall["sequences_with_positive"],
        "by_split": by_split,
        "by_source_category": by_category,
        "by_split_and_source_category": by_split_and_category,
        "decoded_dimensions": [
            {"width": width, "height": height} for width, height in sorted(dimensions)
        ],
    }


def _sha256_file(path: Path) -> tuple[bytes, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return digest.digest(), size


def _update_record(digest: Any, *values: str | bytes | int) -> None:
    for value in values:
        encoded = value if isinstance(value, bytes) else str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)


def compute_crossing_fingerprint(report: CrossingValidationReport) -> dict[str, Any]:
    """Hash manifest, split, and all frame bytes without returning a per-frame hash list."""
    manifest_hash, _ = _sha256_file(report.manifest.source_path)
    split_hash, _ = _sha256_file(report.manifest.split_path)
    frames_digest = hashlib.sha256()
    frame_count = 0
    frame_bytes = 0
    for inventory in sorted(report.inventories, key=lambda item: item.sequence.id):
        sequence = inventory.sequence
        for frame in inventory.frames:
            file_hash, size = _sha256_file(frame.path)
            _update_record(
                frames_digest,
                sequence.id,
                sequence.source_category.value,
                sequence.split.value,
                frame.index,
                frame.label,
                frame.path.name,
                size,
                file_hash,
            )
            frame_count += 1
            frame_bytes += size

    frames_hash = frames_digest.digest()
    combined = hashlib.sha256()
    _update_record(
        combined,
        "deadlineai-crossing-dataset-v1",
        report.manifest.identifier,
        manifest_hash,
        split_hash,
        frames_hash,
        len(report.inventories),
        frame_count,
        frame_bytes,
    )
    return {
        "algorithm": "sha256",
        "dataset_identifier": report.manifest.identifier,
        "digest": combined.hexdigest(),
        "manifest_sha256": manifest_hash.hex(),
        "split_sha256": split_hash.hex(),
        "frames_sha256": frames_hash.hex(),
        "sequence_count": len(report.inventories),
        "frame_count": frame_count,
        "frame_bytes": frame_bytes,
    }
