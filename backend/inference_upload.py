"""Validated upload storage and PatchCore service client for the backend."""

from pathlib import Path
from typing import Any
import logging
import math
import os
import time

import requests
from fastapi import HTTPException, UploadFile

try:
    from PIL import Image
except ImportError:
    Image = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = (PROJECT_ROOT / "data" / "mvtec" / "bottle" / "inspections").resolve()
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
INFERENCE_URL = "http://127.0.0.1:8001"
INFERENCE_CONNECT_TIMEOUT_SECONDS = 3.05
INFERENCE_READ_TIMEOUT_SECONDS = 180
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


async def save_upload(upload: UploadFile, inspection_id: str) -> Path:
    """Save one validated image under the project upload folder."""
    original_name = Path(upload.filename or "").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format. Use JPG, PNG, BMP, TIFF or TIF.",
        )

    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    inspection_root = (UPLOAD_ROOT / inspection_id).resolve()
    try:
        inspection_root.relative_to(UPLOAD_ROOT)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid inspection identifier.") from None
    inspection_root.mkdir(parents=True, exist_ok=False)
    destination = inspection_root / f"original{suffix}"

    size = 0
    try:
        with destination.open("wb") as file:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded image exceeds the 10 MB limit.",
                    )
                file.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        inspection_root.rmdir()
        raise

    if size < 8:
        destination.unlink(missing_ok=True)
        inspection_root.rmdir()
        raise HTTPException(status_code=400, detail="Uploaded file is too small to be an image.")

    if Image is None:
        raise HTTPException(
            status_code=503,
            detail="Image validation is unavailable.",
        )
    try:
        with Image.open(destination) as image:
            image.verify()
        with Image.open(destination) as image:
            if image.format not in {"JPEG", "PNG", "BMP", "TIFF"}:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image content.",
                )
    except HTTPException:
        destination.unlink(missing_ok=True)
        inspection_root.rmdir()
        raise
    except (OSError, ValueError):
        destination.unlink(missing_ok=True)
        inspection_root.rmdir()
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from None

    return destination


def call_patchcore_inference(
    image_path: Path,
    inspection_id: str,
    *,
    roi_bbox: dict[str, float] | None = None,
    read_timeout_seconds: float = INFERENCE_READ_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Call the persistent local inference service with a trusted upload path."""
    url = os.getenv("PATCHCORE_INFERENCE_URL", INFERENCE_URL).strip()
    payload: dict[str, Any] = {
        "image_path": str(image_path.resolve()),
        "inspection_id": inspection_id,
    }
    if roi_bbox is not None:
        payload["roi_bbox"] = roi_bbox
    try:
        started = time.perf_counter()
        logger.info("inspection_id=%s stage=inference_request_started", inspection_id)
        response = requests.post(
            f"{url.rstrip('/')}/predict",
            json=payload,
            timeout=(
                INFERENCE_CONNECT_TIMEOUT_SECONDS,
                read_timeout_seconds,
            ),
        )
        processing_time = time.perf_counter() - started
    except requests.ConnectTimeout:
        logger.warning("inspection_id=%s stage=inference_connect_timeout", inspection_id)
        raise HTTPException(
            status_code=503,
            detail="PatchCore inference service did not accept the connection.",
        ) from None
    except requests.ReadTimeout:
        logger.warning("inspection_id=%s stage=inference_read_timeout", inspection_id)
        raise HTTPException(
            status_code=504,
            detail=(
                "PatchCore inference exceeded the "
                f"{read_timeout_seconds:g}-second time limit."
            ),
        ) from None
    except requests.Timeout:
        logger.warning("inspection_id=%s stage=inference_timeout", inspection_id)
        raise HTTPException(
            status_code=504,
            detail=(
                "PatchCore inference exceeded the "
                f"{read_timeout_seconds:g}-second time limit."
            ),
        ) from None
    except requests.RequestException as error:
        logger.warning(
            "inspection_id=%s stage=inference_connection_failed error_type=%s",
            inspection_id,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail=f"PatchCore inference service is unavailable ({type(error).__name__}).",
        ) from None

    logger.info(
        "inspection_id=%s stage=inference_response_received status=%d elapsed_seconds=%.3f",
        inspection_id,
        response.status_code,
        processing_time,
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", "Inference failed.")
        except ValueError:
            detail = "Inference failed."
        if response.status_code in {400, 403, 404, 415, 429}:
            raise HTTPException(status_code=response.status_code, detail=str(detail))
        raise HTTPException(status_code=502, detail=str(detail))

    try:
        result = response.json()
    except ValueError:
        raise HTTPException(status_code=502, detail="Inference service returned invalid JSON.") from None
    if not isinstance(result, dict):
        raise HTTPException(status_code=502, detail="Inference service returned an invalid result.")
    roi_status = result.get("roi_status", "detected")
    if roi_status in {"no_bottle", "multiple_bottles"}:
        return result
    if roi_status != "detected":
        raise HTTPException(status_code=502, detail="Inference service returned an invalid ROI status.")
    required = {
        "anomaly_score",
        "predicted_label",
        "decision",
        "heatmap_path",
        "overlay_path",
    }
    if not required.issubset(result):
        raise HTTPException(status_code=502, detail="Inference result is missing required fields.")
    if isinstance(result["anomaly_score"], bool):
        raise HTTPException(status_code=502, detail="Inference anomaly score is invalid.")
    if not isinstance(result["predicted_label"], bool):
        raise HTTPException(status_code=502, detail="Inference predicted label is invalid.")
    try:
        result["anomaly_score"] = float(result["anomaly_score"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Inference anomaly score is invalid.") from None
    if not math.isfinite(result["anomaly_score"]):
        raise HTTPException(status_code=502, detail="Inference anomaly score is invalid.")
    result["_processing_time_seconds"] = processing_time
    return result
