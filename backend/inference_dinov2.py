"""Lazy in-process DINOv2+FAISS inference caller for the FastAPI backend."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import HTTPException

logger = logging.getLogger(__name__)

_engine: Any = None
_engine_error: str = ""
_lock = Lock()


def _load_engine() -> Any:
    global _engine, _engine_error
    with _lock:
        if _engine is not None:
            return _engine
        if _engine_error:
            raise RuntimeError(_engine_error)
        try:
            # Late import: torch/cv2/numpy only loaded here, not at module import time.
            from detector.dinov2_inference import DINOv2InferenceEngine

            _engine = DINOv2InferenceEngine()
            logger.info("DINOv2InferenceEngine loaded successfully")
            return _engine
        except Exception as error:
            _engine_error = f"{type(error).__name__}: {error}"
            logger.error("DINOv2 engine failed to load: %s", _engine_error)
            raise RuntimeError(f"DINOv2 engine failed to load: {_engine_error}") from None


def call_dinov2_inference(
    image_path: Path,
    inspection_id: str,
    *,
    roi_bbox: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run DINOv2+FAISS inference in-process and return a result dict."""
    try:
        engine = _load_engine()
    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=f"DINOv2 inference is unavailable: {error}",
        ) from None

    started = time.perf_counter()
    try:
        result = engine.predict(image_path, inspection_id, roi_bbox=roi_bbox)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except FileExistsError:
        raise HTTPException(
            status_code=409, detail="Inspection output already exists."
        ) from None
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"DINOv2 inference failed: {type(error).__name__}",
        ) from None

    roi_status = result.get("roi_status", "detected")
    if roi_status in {"no_bottle", "multiple_bottles"}:
        return result
    if roi_status != "detected":
        raise HTTPException(
            status_code=502, detail="DINOv2 returned an invalid ROI status."
        )

    required = {"anomaly_score", "predicted_label", "decision", "heatmap_path", "overlay_path"}
    if not required.issubset(result):
        raise HTTPException(
            status_code=502, detail="DINOv2 result is missing required fields."
        )
    if isinstance(result["anomaly_score"], bool):
        raise HTTPException(status_code=502, detail="DINOv2 anomaly score is invalid.")
    if not isinstance(result["predicted_label"], bool):
        raise HTTPException(status_code=502, detail="DINOv2 predicted label is invalid.")
    try:
        result["anomaly_score"] = float(result["anomaly_score"])
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=502, detail="DINOv2 anomaly score is invalid."
        ) from None
    if not math.isfinite(result["anomaly_score"]):
        raise HTTPException(status_code=502, detail="DINOv2 anomaly score is invalid.")

    result.setdefault("_processing_time_seconds", time.perf_counter() - started)
    return result
