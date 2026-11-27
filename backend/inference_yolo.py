"""YOLO-only live inference via the CUDA microservice (port 8001 /yolo endpoint).

Calls the fine-tuned YOLOv8n best.pt (Roboflow v5, 6-class) that runs in the
CUDA environment.  Returns detections and state without creating heatmap files.

Class map (verified against data.yaml and test_v5_live.py):
  0=bottle  1=cap  2=cap missing[D]  3=damaged plastic[D]  4=label  5=label missing[D]
  DEFECT_IDS = {2, 3, 5}

Decision mapping (matches test_v5_live.py thresholds):
  NO BOTTLE → roi_status=no_bottle
  PASS      → decision=normal
  REVIEW    → decision=uncertain   (defect conf in [0.25, 0.50))
  DEFECT    → decision=defect      (defect conf >= 0.50)
"""

import logging
import time
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

_YOLO_URL      = "http://127.0.0.1:8001/yolo"
_YOLO_TIMEOUT  = 15.0

DISPLAY_MODEL_NAME = "YOLOv8n (Roboflow v5, 6-class)"
_DECISION_MAP  = {"PASS": "normal", "REVIEW": "uncertain", "DEFECT": "defect"}


def call_yolo_inference(
    image_path: Path,
    inspection_id: str,
) -> dict[str, Any]:
    """
    Post the saved frame path to the CUDA service /yolo endpoint.

    Returns a dict compatible with inspect_live_frame's inference handling:
      roi_status  — "detected" | "no_bottle" | "error"
      decision    — "normal" | "uncertain" | "defect"  (absent for no_bottle/error)
      yolo_state  — "PASS" | "REVIEW" | "DEFECT" | "NO BOTTLE"
      detections  — list of detection dicts
      frame_size  — {"width": W, "height": H}
      inference_ms — YOLO model inference time in milliseconds

    No heatmap files are created.
    """
    started = time.perf_counter()
    source  = Path(image_path).resolve()

    try:
        resp = requests.post(
            _YOLO_URL,
            json={"image_path": str(source)},
            timeout=_YOLO_TIMEOUT,
        )
        resp.raise_for_status()
        yolo = resp.json()
    except requests.exceptions.ConnectionError:
        return {
            "roi_status": "error",
            "error": (
                "YOLO CUDA service is unavailable on port 8001. "
                "Start run_patchcore_service.bat first."
            ),
            "_processing_time_seconds": time.perf_counter() - started,
        }
    except Exception as exc:
        return {
            "roi_status": "error",
            "error": f"YOLO service error: {str(exc)[:200]}",
            "_processing_time_seconds": time.perf_counter() - started,
        }

    yolo_state  = yolo.get("yolo_state", "NO BOTTLE")
    detections  = yolo.get("detections", [])
    frame_size  = yolo.get("frame_size", {"width": 0, "height": 0})
    inference_ms = float(yolo.get("inference_ms", 0.0))

    if yolo_state == "NO BOTTLE":
        return {
            "roi_status": "no_bottle",
            "yolo_state": yolo_state,
            "detections": detections,
            "frame_size": frame_size,
            "_processing_time_seconds": time.perf_counter() - started,
        }

    decision = _DECISION_MAP.get(yolo_state, "normal")

    return {
        "roi_status":        "detected",
        "yolo_state":        yolo_state,
        "detections":        detections,
        "frame_size":        frame_size,
        "anomaly_score":     0.0,
        "predicted_label":   yolo_state == "DEFECT",
        "decision":          decision,
        "model_name":        DISPLAY_MODEL_NAME,
        "model_version":     "yolov8n/roboflow-v5/6-class",
        "decision_source":   "yolo_v5_threshold",
        "inference_ms":      inference_ms,
        "_processing_time_seconds": time.perf_counter() - started,
    }
