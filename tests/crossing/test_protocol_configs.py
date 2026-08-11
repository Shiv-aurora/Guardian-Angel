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

    assert config["experiment"]["name"] == "baseline"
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
