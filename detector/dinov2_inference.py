"""DINOv2+FAISS in-process inference engine for bottle inspection."""

import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from detector.bottle_roi import (
    MultipleBottlesDetectedError,
    NoBottleDetectedError,
    select_bottle_roi,
)
from detector.config import MODEL_NAME, decision_for_score, load_thresholds
from detector.score import score_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HEATMAP_ROOT = (PROJECT_ROOT / "demo_data" / "heatmaps" / "inspections").resolve()
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DISPLAY_MODEL_NAME = "DINOv2 + FAISS"

logger = logging.getLogger(__name__)


class DINOv2InferenceError(RuntimeError):
    """Raised when model loading or inference cannot complete safely."""


class DINOv2InferenceEngine:
    """Score bottle images with the DINOv2+FAISS patch memory bank."""

    def __init__(self) -> None:
        from detector.score import _load_index

        try:
            _load_index()
        except FileNotFoundError as error:
            raise DINOv2InferenceError(
                f"DINOv2+FAISS index is missing: {error}"
            ) from None

        thresholds = load_thresholds()
        if thresholds is None:
            raise DINOv2InferenceError(
                "Calibrated thresholds are missing. Run python -m detector.evaluate first."
            )
        self.low_threshold = float(thresholds["low_threshold"])
        self.high_threshold = float(thresholds["high_threshold"])
        self._yolo_detector: Any = None
        logger.info(
            "DINOv2InferenceEngine ready low=%.4f high=%.4f",
            self.low_threshold,
            self.high_threshold,
        )

    def _get_yolo_detector(self) -> Any:
        if self._yolo_detector is None:
            try:
                from detector.yolo_detector import YOLOBottleDetector

                self._yolo_detector = YOLOBottleDetector()
                logger.info("YOLO bottle detector ready")
            except ImportError:
                logger.warning("ultralytics not installed; YOLO auto-detection disabled")
                self._yolo_detector = "unavailable"
            except Exception as error:
                logger.error("YOLO detector failed to load: %s", type(error).__name__)
                self._yolo_detector = "unavailable"
        return None if self._yolo_detector == "unavailable" else self._yolo_detector

    def _auto_select_roi(self, image: Any) -> Any:
        yolo = self._get_yolo_detector()
        if yolo is not None:
            from detector.yolo_detector import detect_bottle_yolo

            try:
                return detect_bottle_yolo(image, yolo)
            except NoBottleDetectedError:
                logger.debug("YOLO found no bottle; trying bright-background contour fallback")
        return select_bottle_roi(image, None)

    def predict(
        self,
        image_path: str | Path,
        inspection_id: str,
        roi_bbox: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        source = Path(image_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Image file was not found: {source}")
        if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {source.suffix.lower()}")
        try:
            with Image.open(source) as image:
                image.verify()
        except (OSError, ValueError):
            raise ValueError("The uploaded file is not a valid image.") from None

        with Image.open(source) as image:
            rgb_original = image.convert("RGB")

        try:
            if roi_bbox is not None:
                roi = select_bottle_roi(rgb_original, roi_bbox)
            else:
                roi = self._auto_select_roi(rgb_original)
        except NoBottleDetectedError:
            return {"roi_status": "no_bottle", "roi_candidates": []}
        except MultipleBottlesDetectedError as error:
            return {
                "roi_status": "multiple_bottles",
                "roi_candidates": [item.as_dict() for item in error.rois],
            }

        image_width, image_height = rgb_original.size
        bbox = roi.bbox
        left, top, right, bottom = bbox
        roi_image = rgb_original.crop(bbox)

        output_root = HEATMAP_ROOT.resolve()
        inspection_root = (output_root / inspection_id).resolve()
        try:
            inspection_root.relative_to(output_root)
        except ValueError:
            raise ValueError("Invalid inspection identifier.") from None
        if inspection_root.exists():
            raise FileExistsError(f"Inspection output already exists: {inspection_root}")

        with tempfile.TemporaryDirectory(prefix="inspectai-dinov2-roi-") as tmp:
            roi_input = Path(tmp) / "roi.png"
            roi_image.save(roi_input)
            anomaly_score, anomaly_map = score_image(roi_input)

        decision = decision_for_score(anomaly_score, self.low_threshold, self.high_threshold)

        HEATMAP_ROOT.mkdir(parents=True, exist_ok=True)
        inspection_root.mkdir(parents=True, exist_ok=False)

        heatmap_path = inspection_root / "heatmap.png"
        overlay_path = inspection_root / "overlay.png"
        roi_path = inspection_root / "roi.png"
        roi_heatmap_path = inspection_root / "roi_heatmap.png"

        roi_width, roi_height = roi_image.size
        values = np.asarray(anomaly_map, dtype="float32")
        # Threshold-relative normalization: values at 2 × high_threshold → full red.
        # This keeps normal images (all distances << high_threshold) mostly blue,
        # so heatmap color conveys actual severity rather than just per-image rank.
        clip_max = max(2.0 * self.high_threshold, float(values.max()) * 0.1, 1e-6)
        normalized = np.clip(values / clip_max, 0.0, 1.0).astype("float32")
        normalized_resized = cv2.resize(
            normalized, (roi_width, roi_height), interpolation=cv2.INTER_CUBIC
        )
        colored = cv2.applyColorMap(
            (normalized_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        roi_heatmap = Image.fromarray(colored_rgb, mode="RGB")

        full_heatmap = Image.new("RGBA", (image_width, image_height), (0, 0, 0, 0))
        full_heatmap.paste(roi_heatmap.convert("RGBA"), (left, top))
        full_heatmap.save(heatmap_path)
        roi_heatmap.save(roi_heatmap_path)

        roi_overlay = Image.blend(roi_image, roi_heatmap, alpha=0.45)
        overlay = rgb_original.copy()
        overlay.paste(roi_overlay, (left, top))
        ImageDraw.Draw(overlay).rectangle(
            (left, top, right - 1, bottom - 1),
            outline=(0, 255, 255),
            width=max(2, round(min(image_width, image_height) / 300)),
        )
        overlay.save(overlay_path)
        roi_image.save(roi_path)

        return {
            "inspection_id": inspection_id,
            "image_path": str(source),
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
            "roi_path": str(roi_path),
            "roi_heatmap_path": str(roi_heatmap_path),
            "roi_status": "detected",
            "roi_bbox": {"x1": left, "y1": top, "x2": right, "y2": bottom},
            "roi_source": roi.source,
            "roi_confidence": roi.confidence,
            "frame_size": {"width": image_width, "height": image_height},
            "anomaly_score": anomaly_score,
            "predicted_label": decision == "defect",
            "decision": decision,
            "decision_source": "dinov2_threshold",
            "low_threshold": self.low_threshold,
            "high_threshold": self.high_threshold,
            "threshold_usage": "threshold_based_decision",
            "checkpoint_image_threshold": None,
            "model_name": DISPLAY_MODEL_NAME,
            "model_version": f"{MODEL_NAME}/faiss-flat",
            "checkpoint_id": "patches.faiss",
            "cuda": False,
            "_processing_time_seconds": time.perf_counter() - started,
        }
