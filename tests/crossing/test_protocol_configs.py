import json
import tomllib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]


def _load(relative_path: str):
    with (REPOSITORY / relative_path).open("rb") as source:
        return tomllib.load(source)


def test_crossing_training_recipe_is_frozen_to_validation_only_mps_controls():
    config = _load("configs/crossing_training.toml")

    assert config["dataset"]["identifier"] == "crossing-v1@1.0.0"
    assert config["dataset"]["training_partition"] == "train"
    assert config["dataset"]["selection_partition"] == "validation"
    assert config["dataset"]["test_data_used_for_selection"] is False
    assert config["model"] == {
        "architecture": "mobilenet_v3_small",
        "weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        "output_logits": 1,
        "precision": "fp32",
        "input_width": 320,
        "input_height": 128,
        "initialization_seed": 0,
    }
    assert config["training"] == {
        "device": "mps",
        "epochs": 8,
        "batch_size": 128,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "early_stopping_patience": 3,
        "minimum_validation_specificity": 0.95,
        "horizontal_flip_probability": 0.5,
        "seed": 20260810,
        "num_workers": 4,
        "train_frame_stride": 6,
        "deterministic_algorithms": True,
        "checkpoint_selection": "validation_auprc_then_crossing_recall",
        "threshold_selection": "validation_recall_subject_to_specificity_floor",
    }


def test_crossing_baseline_recipe_is_cpu_fp32_eager_test_reference():
    config = _load("configs/crossing_baseline.toml")

    assert config["experiment"]["name"] == "eager_fp32"
    assert config["experiment"]["optimization_stage"] == 0
    assert config["dataset"]["evaluation_split"] == "test"
    assert config["benchmark"] == {
        "backend": "torch-cpu",
        "execution_mode": "eager",
        "device": "cpu",
        "precision": "fp32",
        "cpu_threads": 1,
        "interop_threads": 1,
        "warmup": 50,
        "runs": 3,
        "seed": 0,
        "deadline_ms": 20.0,
        "report_deadlines_ms": [5.0, 10.0, 20.0, 30.0, 50.0, 100.0],
        "timing_scope": "decoded_rgb_to_decision",
        "jpeg_decode_in_decoded_rgb_to_decision_timing": False,
    }
    assert config["decision"] == {
        "states": ["CLEAR", "CROSSING_ALERT"],
        "alert_threshold_source": "frozen_checkpoint_validation_metadata",
        "future_labels_used": False,
    }


def test_tracked_model_freeze_is_validation_selected_and_precedes_test_scoring():
    identity = json.loads(
        (REPOSITORY / "models/crossing-v1-baseline.json").read_text(encoding="utf-8")
    )

    assert identity["status"] == "frozen_before_held_out_test_model_scoring"
    assert identity["dataset"]["selection_split"] == "validation"
    assert identity["dataset"]["test_used_for_selection"] is False
    assert identity["model"]["architecture"] == "mobilenet_v3_small"
    assert identity["decision"]["threshold_source"] == "validation_only"
    assert identity["checkpoint"]["redistributed_by_this_repository"] is False
    assert len(identity["checkpoint"]["sha256"]) == 64
    assert identity["validation_quality"]["events"] == {
        "detected": 19,
        "total": 19,
        "recall": 1.0,
        "false_alert_segments": 201,
        "detection_delay_frames_mean": 16.263157894736842,
        "detection_delay_frames_p50": 9.0,
        "detection_delay_frames_p95": 53.900000000000055,
    }
    assert identity["held_out_test_protocol"]["status"] == "not_yet_scored_at_freeze"


def test_tracked_runtime_winner_is_validation_selected_before_test_timing():
    metadata = json.loads(
        (REPOSITORY / "configs/crossing_candidates.json").read_text(encoding="utf-8")
    )

    assert metadata["selection_split"] == "validation"
    assert metadata["reference_key"] == "eager_fp32"
    assert metadata["frozen_candidate_key"] == "executorch_xnnpack_fp32_t2"
    assert metadata["test_candidate_keys"] == [
        "eager_fp32",
        "executorch_xnnpack_fp32_t2",
    ]
    candidates = {candidate["key"]: candidate for candidate in metadata["candidates"]}
    assert set(candidates) == {
        "eager_fp32",
        "torchscript_fp32",
        "onnxruntime_fp32",
        "executorch_xnnpack_fp32_t1",
        "executorch_xnnpack_fp32_t2",
        "onnxruntime_int8",
        "executorch_xnnpack_int8_t2",
    }
    assert candidates["executorch_xnnpack_fp32_t1"]["optimization_class"] == "arm_relevant"
    assert candidates["executorch_xnnpack_fp32_t2"]["optimization_class"] == "arm_relevant"
    assert all(candidate["portability"] == "portable" for candidate in candidates.values())
    assert all(attempt["ranking_eligible"] is False for attempt in metadata["attempts"])
