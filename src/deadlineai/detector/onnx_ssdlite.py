"""ONNX Runtime CPU backend for the frozen torchvision SSDLite workload."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np

from deadlineai.detector.base import Detection, Detector
from deadlineai.detector.torch_ssdlite import COCO_PERSON_CLASS_ID


class ONNXRuntimeSSDLiteDetector(Detector):
    backend_name = "onnxruntime-cpu"
    model_name = "ssdlite320_mobilenet_v3_large"
    weights_id = "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1"

    def __init__(
        self,
        *,
        artifact_path: Path,
        confidence_threshold: float = 0.5,
        cpu_threads: int = 1,
        interop_threads: int = 1,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if cpu_threads < 1 or interop_threads < 1:
            raise ValueError("ONNX Runtime thread counts must be positive")
        self.artifact_path = artifact_path.expanduser().resolve()
        self.confidence_threshold = confidence_threshold
        self.cpu_threads = cpu_threads
        self.interop_threads = interop_threads
        self._session: Any | None = None
        self._input_shape: tuple[int, int, int] | None = None
        self.runtime_conversion_s = 0.0
        self.runtime_initialization_s = 0.0
        self.artifact_size_bytes: int | None = None
        self.artifact_sha256: str | None = None

    def prepare(self, frame: Any) -> None:
        if getattr(frame, "ndim", None) != 3 or frame.shape[2] != 3:
            raise ValueError("expected an RGB image with shape HxWx3")
        shape = (3, int(frame.shape[0]), int(frame.shape[1]))
        if self._session is not None:
            if shape != self._input_shape:
                raise ValueError("ONNX artifact input shape cannot change during a run")
            return
        if not self.artifact_path.is_file():
            start = time.perf_counter()
            self._export(shape)
            self.runtime_conversion_s = time.perf_counter() - start
        start = time.perf_counter()
        self._load_session(shape)
        self.runtime_initialization_s = time.perf_counter() - start
        self.artifact_size_bytes = self.artifact_path.stat().st_size
        self.artifact_sha256 = self._sha256(self.artifact_path)

    def _export(self, shape: tuple[int, int, int]) -> None:
        import onnx
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        class ExportWrapper(torch.nn.Module):
            def __init__(self, model: Any) -> None:
                super().__init__()
                self.model = model

            def forward(self, image: Any) -> tuple[Any, Any, Any]:
                output = self.model([image])[0]
                return output["boxes"], output["scores"], output["labels"]

        torch.set_num_threads(self.cpu_threads)
        torch.set_num_interop_threads(self.interop_threads)
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        model = ExportWrapper(ssdlite320_mobilenet_v3_large(weights=weights).eval()).eval()
        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            torch.zeros(shape, dtype=torch.float32),
            self.artifact_path,
            opset_version=18,
            input_names=["image"],
            output_names=["boxes", "scores", "labels"],
            dynamo=False,
        )
        onnx.checker.check_model(onnx.load(self.artifact_path))

    def _load_session(self, shape: tuple[int, int, int]) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.cpu_threads
        options.inter_op_num_threads = self.interop_threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(self.artifact_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if self._session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError(
                f"unexpected ONNX Runtime providers: {self._session.get_providers()}"
            )
        model_shape = tuple(self._session.get_inputs()[0].shape)
        if model_shape != shape:
            raise ValueError(f"ONNX artifact shape {model_shape} does not match input {shape}")
        self._input_shape = shape

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def preprocess(self, frame: Any) -> np.ndarray:
        if getattr(frame, "ndim", None) != 3 or frame.shape[2] != 3:
            raise ValueError("expected an RGB image with shape HxWx3")
        return np.ascontiguousarray(frame.transpose(2, 0, 1), dtype=np.float32) / 255.0

    def infer(self, model_input: np.ndarray) -> list[Detection]:
        if self._session is None:
            raise RuntimeError("ONNX Runtime detector was not prepared")
        boxes, scores, labels = self._session.run(None, {"image": model_input})
        detections: list[Detection] = []
        for box, score, class_id in zip(boxes, scores, labels, strict=True):
            if float(score) < self.confidence_threshold:
                continue
            detections.append(
                Detection(
                    bbox_xyxy=tuple(float(value) for value in box),  # type: ignore[arg-type]
                    score=float(score),
                    class_id=int(class_id),
                    label="person" if int(class_id) == COCO_PERSON_CLASS_ID else None,
                )
            )
        return detections

    def close(self) -> None:
        self._session = None
