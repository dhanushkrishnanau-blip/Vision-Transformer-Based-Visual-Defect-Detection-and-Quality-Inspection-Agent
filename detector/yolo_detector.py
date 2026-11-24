"""YOLO-based automatic bottle detection for the PatchCore inspection service."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from detector.bottle_roi import (
    BottleROI,
    MultipleBottlesDetectedError,
    NoBottleDetectedError,
    expand_bbox,
)

logger = logging.getLogger(__name__)

COCO_BOTTLE_CLASS_ID = 39
_DEFAULT_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.40"))
_DEFAULT_MODEL = os.getenv("YOLO_MODEL_NAME", "yolov8n.pt")


@dataclass(frozen=True)
class YOLODetection:
    """A single YOLO bounding-box prediction."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class YOLOBottleDetector:
    """Detect bottles using a pretrained YOLOv8n COCO model.

    Parameters
    ----------
    model_name:
        Ultralytics model identifier or path, e.g. ``"yolov8n.pt"``.
        The weights are downloaded automatically on first use.
    confidence_threshold:
        Minimum YOLO confidence (0–1) to accept a detection.
    _model:
        Injected model object — used only in unit tests to bypass the
        ultralytics import and weight download.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        confidence_threshold: float = _DEFAULT_CONFIDENCE,
        *,
        _model: Any = None,
    ) -> None:
        self._confidence_threshold = confidence_threshold
        if _model is not None:
            self._model = _model
        else:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise ImportError(
                    "ultralytics is not installed. "
                    "In the CUDA environment run: pip install ultralytics"
                ) from error
            self._model = YOLO(model_name)
            logger.info(
                "YOLO detector loaded: model=%s threshold=%.2f",
                model_name,
                confidence_threshold,
            )

    def _run(self, rgb_array: Any) -> list[YOLODetection]:
        """Run inference on a prepared numpy array; filter by confidence.

        Parameters
        ----------
        rgb_array:
            HxWx3 uint8 numpy array in RGB order.  Passed directly to the
            underlying YOLO model.  Unit tests may pass ``None`` because the
            injected fake model ignores the value.
        """
        results = self._model.predict(
            rgb_array,
            classes=[COCO_BOTTLE_CLASS_ID],
            verbose=False,
        )
        detections: list[YOLODetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                confidence = float(box.conf.item())
                if confidence < self._confidence_threshold:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(
                    YOLODetection(float(x1), float(y1), float(x2), float(y2), confidence)
                )
        return detections

    def detect(self, image: Any) -> list[YOLODetection]:
        """Accept a PIL Image; convert to a numpy array and run YOLO.

        Parameters
        ----------
        image:
            A PIL ``Image`` object.  ``image.convert("RGB")`` is called
            before passing to YOLO.
        """
        import numpy as np

        rgb = np.asarray(image.convert("RGB"))
        return self._run(rgb)


def detect_bottle_yolo(image: Any, detector: YOLOBottleDetector) -> BottleROI:
    """Detect exactly one bottle in *image* using *detector*.

    Returns a ``BottleROI`` with ``source="yolo_detection"`` and the YOLO
    confidence score.

    Raises
    ------
    NoBottleDetectedError
        When no bottle is found above the confidence threshold.
    MultipleBottlesDetectedError
        When two or more bottles are detected.
    """
    detections = detector.detect(image)
    image_width, image_height = image.size

    if not detections:
        raise NoBottleDetectedError(
            "YOLO did not detect a bottle in this frame. "
            "Adjust the camera angle or switch to manual ROI selection."
        )

    if len(detections) > 1:
        rois = [
            BottleROI(
                expand_bbox(
                    (d.x1, d.y1, d.x2, d.y2),
                    (image_width, image_height),
                ),
                "yolo_detection",
                d.confidence,
            )
            for d in detections
        ]
        raise MultipleBottlesDetectedError(rois)

    det = detections[0]
    bbox = expand_bbox(
        (det.x1, det.y1, det.x2, det.y2),
        (image_width, image_height),
    )
    return BottleROI(bbox, "yolo_detection", det.confidence)
