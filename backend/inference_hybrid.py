"""Hybrid YOLO (primary) + DINOv2+FAISS (advisory) live inference.

YOLO determines PASS / REVIEW / DEFECT / NO BOTTLE.
DINOv2+FAISS provides an advisory anomaly score and heatmap only.
DINOv2 alone does NOT trigger rejection; this detector has a 21.7% test
false-positive rate so automatic ticket creation is kept disabled in the UI.

Call flow:
  1. YOLO via CUDA service /yolo  →  state + detections
  2. DINOv2+FAISS via RoboflowEngine  →  anomaly score + heatmap (advisory)
  3. Combine: YOLO drives decision; DINOv2 score/heatmap added for display

Both engines reuse their lazy singletons — models are never reloaded per frame.
"""

import logging
import time
from pathlib import Path
from typing import Any

from backend.inference_roboflow import call_roboflow_inference
from backend.inference_yolo import call_yolo_inference

logger = logging.getLogger(__name__)

DISPLAY_MODEL_NAME = "Hybrid YOLOv8n + DINOv2"
_HEATMAP_KEYS = (
    "roi_bbox", "roi_source", "roi_confidence",
    "heatmap_path", "overlay_path", "roi_path", "roi_heatmap_path",
)


def call_hybrid_inference(
    image_path: Path,
    inspection_id: str,
    roi_bbox: dict | None = None,
) -> dict[str, Any]:
    """
    Hybrid inference for live inspection.

    Returns the same keys as call_yolo_inference / call_roboflow_inference so
    main.py's inspect_live_frame can handle them uniformly.  Additional keys:
      yolo_state  — YOLO primary state
      detections  — YOLO detection list (for bounding-box overlay)
      inference_ms — YOLO model latency
      anomaly_score — DINOv2 advisory score (0.0 when DINOv2 unavailable)
      heatmap_path / overlay_path / roi_path — from DINOv2 (omitted on failure)
    """
    started = time.perf_counter()
    source  = Path(image_path).resolve()

    # ── 1. YOLO primary ───────────────────────────────────────────────────────
    yolo = call_yolo_inference(source, inspection_id)

    roi_status = yolo.get("roi_status", "no_bottle")
    if roi_status == "error":
        return {**yolo, "model_name": DISPLAY_MODEL_NAME}
    if roi_status != "detected":
        return {
            **yolo,
            "model_name": DISPLAY_MODEL_NAME,
            "_processing_time_seconds": time.perf_counter() - started,
        }

    # ── 2. DINOv2+FAISS advisory ──────────────────────────────────────────────
    dinov2: dict[str, Any] = {}
    dinov2_ok = False
    try:
        dinov2 = call_roboflow_inference(source, inspection_id, roi_bbox)
        dinov2_ok = dinov2.get("roi_status") == "detected"
    except Exception as exc:
        logger.warning("DINOv2 advisory step failed (non-fatal): %s", exc)

    # ── 3. Combine ────────────────────────────────────────────────────────────
    result: dict[str, Any] = {
        "roi_status":      "detected",
        "yolo_state":      yolo.get("yolo_state"),
        "detections":      yolo.get("detections", []),
        "frame_size":      yolo.get("frame_size") or dinov2.get("frame_size"),
        "anomaly_score":   float(dinov2.get("anomaly_score", 0.0)) if dinov2_ok else 0.0,
        "predicted_label": yolo.get("predicted_label", False),
        "decision":        yolo["decision"],
        "decision_source": "yolo_v5_primary",
        "model_name":      DISPLAY_MODEL_NAME,
        "model_version":   "yolov8n+dinov2-small/roboflow-v5+faiss",
        "inference_ms":    yolo.get("inference_ms", 0.0),
        "_processing_time_seconds": time.perf_counter() - started,
    }

    if dinov2_ok:
        for key in _HEATMAP_KEYS:
            if key in dinov2:
                result[key] = dinov2[key]

    return result
