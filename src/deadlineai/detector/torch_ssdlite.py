"""Official torchvision SSDLite baseline running explicitly on the CPU."""

from __future__ import annotations

import time
from typing import Any

from deadlineai.detector.base import Detection, Detector

COCO_PERSON_CLASS_ID = 1


class TorchSSDLiteDetector(Detector):
    """Unoptimized PyTorch CPU reference backend.

    Imports are intentionally local to construction so dataset and metrics tooling can run without
    initializing PyTorch. The device is hard-coded to CPU; this backend never falls back to MPS.
    """

    backend_name = "torch-cpu"
    model_name = "ssdlite320_mobilenet_v3_large"
    weights_id = "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1"

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.5,
        cpu_threads: int = 1,
        interop_threads: int = 1,
        preprocess_mode: str = "baseline",
        execution_mode: str = "eager",
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if cpu_threads < 1:
            raise ValueError("cpu_threads must be at least 1")
        if interop_threads < 1:
            raise ValueError("interop_threads must be at least 1")
        if preprocess_mode not in {"baseline", "direct-tensor"}:
            raise ValueError(f"unsupported preprocessing mode: {preprocess_mode}")
        if execution_mode not in {"eager", "torchscript"}:
            raise ValueError(f"unsupported execution mode: {execution_mode}")

        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        self._torch = torch
        self._device = torch.device("cpu")
        self.confidence_threshold = confidence_threshold
        self.preprocess_mode = preprocess_mode
        self.execution_mode = execution_mode
        torch.set_num_threads(cpu_threads)
        torch.set_num_interop_threads(interop_threads)

        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self._model = ssdlite320_mobilenet_v3_large(weights=weights)
        self._model.eval()
        self._model.to(self._device)
        conversion_start = time.perf_counter()
        if execution_mode == "torchscript":
            self._model = torch.jit.script(self._model)
        self.runtime_conversion_s = time.perf_counter() - conversion_start

    @property
    def device(self) -> str:
        return str(self._device)

    def preprocess(self, frame: Any) -> Any:
        if getattr(frame, "ndim", None) != 3 or frame.shape[2] != 3:
            raise ValueError("expected an RGB image with shape HxWx3")
        # Baseline deliberately materializes a contiguous CHW uint8 tensor before conversion. The
        # direct-tensor ablation removes only that redundant copy; both modes preserve RGB/FP32.
        tensor = self._torch.from_numpy(frame).permute(2, 0, 1)
        if self.preprocess_mode == "baseline":
            tensor = tensor.contiguous()
        return tensor.to(device=self._device, dtype=self._torch.float32).div_(255.0)

    def infer(self, model_input: Any) -> list[Detection]:
        with self._torch.inference_mode():
            raw_output = self._model([model_input])
            output = raw_output[1][0] if self.execution_mode == "torchscript" else raw_output[0]

        detections: list[Detection] = []
        boxes = output["boxes"].detach().cpu().tolist()
        scores = output["scores"].detach().cpu().tolist()
        labels = output["labels"].detach().cpu().tolist()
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

    def synchronize(self) -> None:
        # CPU calls above are synchronous. This hook is part of the backend contract for later
        # accelerator runtimes where timing requires an explicit barrier.
        return None
