"""Tests for the YOLO-based automatic bottle detector.

All tests run in the project venv (no ultralytics, numpy or cv2).  The
YOLOBottleDetector._model and _run() interfaces are tested via injected fake
objects so that the actual ultralytics import is never triggered.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from detector.bottle_roi import (
    MultipleBottlesDetectedError,
    NoBottleDetectedError,
)
from detector.yolo_detector import (
    COCO_BOTTLE_CLASS_ID,
    YOLOBottleDetector,
    YOLODetection,
    detect_bottle_yolo,
)


# ---------------------------------------------------------------------------
# Fake detector — bypasses ultralytics and numpy entirely
# ---------------------------------------------------------------------------

class _FakeDetector:
    """Minimal object that satisfies the ``detect_bottle_yolo`` interface."""

    def __init__(self, detections: list[YOLODetection]) -> None:
        self._detections = detections

    def detect(self, image: object) -> list[YOLODetection]:  # noqa: ARG002
        return list(self._detections)


def _image(w: int = 900, h: int = 900) -> SimpleNamespace:
    """Return a minimal image stub with a ``size`` attribute."""
    return SimpleNamespace(size=(w, h))


# ---------------------------------------------------------------------------
# detect_bottle_yolo — decision logic
# ---------------------------------------------------------------------------

def test_single_detection_returns_roi() -> None:
    detector = _FakeDetector([YOLODetection(100.0, 50.0, 400.0, 500.0, 0.92)])
    roi = detect_bottle_yolo(_image(), detector)

    assert roi.source == "yolo_detection"
    assert roi.confidence == pytest.approx(0.92)
    # expand_bbox adds padding, so the returned bbox is slightly wider
    left, top, right, bottom = roi.bbox
    assert left <= 100
    assert top <= 50
    assert right >= 400
    assert bottom >= 500


def test_no_detections_raises_no_bottle() -> None:
    detector = _FakeDetector([])
    with pytest.raises(NoBottleDetectedError):
        detect_bottle_yolo(_image(), detector)


def test_multiple_detections_raises_multiple_bottles() -> None:
    detector = _FakeDetector([
        YOLODetection(10.0, 10.0, 200.0, 300.0, 0.90),
        YOLODetection(400.0, 10.0, 600.0, 300.0, 0.85),
    ])
    with pytest.raises(MultipleBottlesDetectedError) as exc_info:
        detect_bottle_yolo(_image(), detector)

    assert len(exc_info.value.rois) == 2
    for candidate in exc_info.value.rois:
        assert candidate.source == "yolo_detection"
        assert candidate.confidence is not None


def test_multiple_detections_error_carries_all_rois() -> None:
    detections = [
        YOLODetection(10.0, 10.0, 100.0, 100.0, 0.95),
        YOLODetection(200.0, 10.0, 300.0, 100.0, 0.80),
        YOLODetection(400.0, 10.0, 500.0, 100.0, 0.75),
    ]
    detector = _FakeDetector(detections)
    with pytest.raises(MultipleBottlesDetectedError) as exc_info:
        detect_bottle_yolo(_image(), detector)
    assert len(exc_info.value.rois) == 3


def test_roi_bbox_does_not_exceed_image_bounds() -> None:
    # Detection touching image edges — expand_bbox must clip, not go negative.
    detector = _FakeDetector([YOLODetection(0.0, 0.0, 900.0, 900.0, 0.88)])
    roi = detect_bottle_yolo(_image(900, 900), detector)
    left, top, right, bottom = roi.bbox
    assert left >= 0
    assert top >= 0
    assert right <= 900
    assert bottom <= 900


def test_confidence_stored_on_roi() -> None:
    detector = _FakeDetector([YOLODetection(50.0, 50.0, 300.0, 300.0, 0.73)])
    roi = detect_bottle_yolo(_image(), detector)
    assert roi.confidence == pytest.approx(0.73)


# ---------------------------------------------------------------------------
# YOLOBottleDetector._run() — confidence filtering and result extraction
# ---------------------------------------------------------------------------

def _make_fake_box(x1: float, y1: float, x2: float, y2: float, conf: float) -> SimpleNamespace:
    """Create a stub that matches the ultralytics Box interface."""
    return SimpleNamespace(
        conf=SimpleNamespace(item=lambda c=conf: c),
        cls=SimpleNamespace(item=lambda: COCO_BOTTLE_CLASS_ID),
        xyxy=[SimpleNamespace(tolist=lambda x=x1, y=y1, x2=x2, y2=y2: [x, y, x2, y2])],
    )


class _FakeModel:
    """Stub YOLO model that returns a fixed list of boxes."""

    def __init__(self, boxes: list) -> None:
        self._boxes = boxes

    def predict(self, img: object, **kwargs: object) -> list:  # noqa: ARG002
        return [SimpleNamespace(boxes=self._boxes)]


def test_run_filters_below_threshold() -> None:
    model = _FakeModel([
        _make_fake_box(10, 20, 300, 400, 0.85),   # above threshold
        _make_fake_box(400, 20, 600, 400, 0.30),  # below threshold
    ])
    detector = YOLOBottleDetector(confidence_threshold=0.40, _model=model)

    # _run accepts an array; FakeModel ignores it, so None is fine.
    results = detector._run(None)

    assert len(results) == 1
    assert results[0].x1 == pytest.approx(10.0)
    assert results[0].confidence == pytest.approx(0.85)


def test_run_returns_all_above_threshold() -> None:
    model = _FakeModel([
        _make_fake_box(0, 0, 100, 100, 0.95),
        _make_fake_box(200, 0, 300, 100, 0.90),
        _make_fake_box(400, 0, 500, 100, 0.20),  # filtered
    ])
    detector = YOLOBottleDetector(confidence_threshold=0.50, _model=model)
    results = detector._run(None)
    assert len(results) == 2


def test_run_handles_empty_results() -> None:
    model = _FakeModel([])
    detector = YOLOBottleDetector(confidence_threshold=0.40, _model=model)
    results = detector._run(None)
    assert results == []


def test_run_handles_none_boxes() -> None:
    class _NoBoxModel:
        def predict(self, *args, **kwargs):
            return [SimpleNamespace(boxes=None)]

    detector = YOLOBottleDetector(confidence_threshold=0.40, _model=_NoBoxModel())
    results = detector._run(None)
    assert results == []


def test_run_returns_correct_coordinates() -> None:
    model = _FakeModel([_make_fake_box(10.5, 20.5, 300.5, 400.5, 0.75)])
    detector = YOLOBottleDetector(confidence_threshold=0.40, _model=model)
    results = detector._run(None)
    assert results[0].x1 == pytest.approx(10.5)
    assert results[0].y1 == pytest.approx(20.5)
    assert results[0].x2 == pytest.approx(300.5)
    assert results[0].y2 == pytest.approx(400.5)


# ---------------------------------------------------------------------------
# YOLOBottleDetector constructor — import error handling
# ---------------------------------------------------------------------------

def test_constructor_raises_import_error_without_ultralytics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    # Temporarily hide ultralytics from the import system
    original = sys.modules.get("ultralytics")
    sys.modules["ultralytics"] = None  # type: ignore[assignment]
    try:
        with pytest.raises((ImportError, TypeError)):
            YOLOBottleDetector()
    finally:
        if original is None:
            sys.modules.pop("ultralytics", None)
        else:
            sys.modules["ultralytics"] = original


def test_constructor_accepts_injected_model() -> None:
    model = _FakeModel([])
    detector = YOLOBottleDetector(_model=model)
    assert detector._run(None) == []
