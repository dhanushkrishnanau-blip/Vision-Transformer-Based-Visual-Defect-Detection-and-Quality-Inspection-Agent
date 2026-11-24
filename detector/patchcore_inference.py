"""Reusable PatchCore checkpoint inference for the bottle inspection service."""

import logging
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from anomalib.engine import Engine
from anomalib.models import Patchcore

from detector.bottle_roi import (
    MultipleBottlesDetectedError,
    NoBottleDetectedError,
    select_bottle_roi,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "Patchcore"
    / "MVTecAD"
    / "bottle"
    / "v0"
    / "weights"
    / "lightning"
    / "model.ckpt"
)
UPLOAD_ROOT = (PROJECT_ROOT / "data" / "mvtec" / "bottle" / "inspections").resolve()
HEATMAP_ROOT = (PROJECT_ROOT / "demo_data" / "heatmaps" / "inspections").resolve()
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MODEL_NAME = "Anomalib PatchCore"


class PatchcoreInferenceError(RuntimeError):
    """Raised when checkpoint loading or inference cannot complete safely."""


def _as_float(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        if not value:
            raise PatchcoreInferenceError("Prediction did not contain an anomaly score.")
        value = value[0]
    result = float(value)
    if not np.isfinite(result):
        raise PatchcoreInferenceError("Anomaly score is not a finite number.")
    return result


def _as_bool(value: Any) -> bool:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        if not value:
            raise PatchcoreInferenceError("Prediction did not contain a label.")
        value = value[0]
    return bool(value)


def _tensor_or_array(value: Any) -> np.ndarray:
    if value is None:
        raise PatchcoreInferenceError("The prediction did not contain an anomaly map.")
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    array = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
    array = np.asarray(array, dtype=np.float32)
    array = np.squeeze(array)
    if array.ndim != 2:
        raise PatchcoreInferenceError(
            f"Anomaly map must be two-dimensional, received shape {array.shape}."
        )
    if not np.isfinite(array).all():
        raise PatchcoreInferenceError("Anomaly map contains invalid values.")
    return array


def _checkpoint_threshold(model: Any) -> float | None:
    post_processor = getattr(model, "post_processor", None)
    if post_processor is None:
        return None
    image_threshold = getattr(post_processor, "_image_threshold", None)
    if image_threshold is None:
        return None
    if hasattr(image_threshold, "detach"):
        image_threshold = image_threshold.detach()
    if hasattr(image_threshold, "cpu"):
        image_threshold = image_threshold.cpu()
    if hasattr(image_threshold, "tolist"):
        image_threshold = float(image_threshold.tolist())
    else:
        image_threshold = float(image_threshold)
    return image_threshold if np.isfinite(image_threshold) else None


class PatchcoreInferenceEngine:
    """Load one checkpoint and reuse the model and Engine for every prediction."""

    def __init__(
        self,
        checkpoint_path: str | Path = CHECKPOINT_PATH,
        *,
        use_cuda: bool | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise PatchcoreInferenceError(
                f"PatchCore checkpoint is missing: {self.checkpoint_path}"
            )
        if use_cuda is None:
            use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        if use_cuda and not torch.cuda.is_available():
            raise PatchcoreInferenceError("CUDA was requested but is unavailable.")

        try:
            self.model = Patchcore.load_from_checkpoint(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as error:
            raise PatchcoreInferenceError(
                f"PatchCore checkpoint could not be loaded: {type(error).__name__}"
            ) from None

        parameters = list(self.model.parameters())
        if parameters and not all(parameter.device.type == self.device.type for parameter in parameters):
            raise PatchcoreInferenceError(
                "PatchCore parameters were not placed on the selected device."
            )

        accelerator = "cuda" if self.device.type == "cuda" else "cpu"
        self.engine = Engine(accelerator=accelerator, devices=1)
        self.image_threshold = _checkpoint_threshold(self.model)
        # YOLO detector: loaded lazily; "unavailable" sentinel when import fails.
        self._yolo_detector: Any = None

    def _get_yolo_detector(self) -> Any:
        """Return a cached YOLOBottleDetector, or None if ultralytics is unavailable."""
        if self._yolo_detector is None:
            try:
                from detector.yolo_detector import YOLOBottleDetector

                self._yolo_detector = YOLOBottleDetector()
                logger.info("YOLO bottle detector ready")
            except ImportError:
                logger.warning(
                    "ultralytics not installed; YOLO auto-detection disabled"
                )
                self._yolo_detector = "unavailable"
            except Exception as error:
                logger.error(
                    "YOLO detector failed to load: %s", type(error).__name__
                )
                self._yolo_detector = "unavailable"
        return None if self._yolo_detector == "unavailable" else self._yolo_detector

    def _auto_select_roi(self, image: Any) -> Any:
        """YOLO detection with bright-background contour fallback.

        Tries YOLO first; if no bottle is found, falls back to the existing
        brightness-based contour segmentation.  A YOLO ``MultipleBottlesDetectedError``
        propagates immediately — it is not retried with the contour method.
        """
        yolo = self._get_yolo_detector()
        if yolo is not None:
            from detector.yolo_detector import detect_bottle_yolo

            try:
                return detect_bottle_yolo(image, yolo)
            except NoBottleDetectedError:
                logger.debug(
                    "YOLO found no bottle; trying bright-background contour fallback"
                )
            # MultipleBottlesDetectedError propagates — do not suppress it.
        # Contour fallback (also reached when YOLO is unavailable).
        return select_bottle_roi(image, None)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": MODEL_NAME,
            "checkpoint": str(self.checkpoint_path.relative_to(PROJECT_ROOT))
            if self.checkpoint_path.is_relative_to(PROJECT_ROOT)
            else self.checkpoint_path.name,
            "device": str(self.device),
            "cuda": torch.cuda.is_available() and self.device.type == "cuda",
            "checkpoint_available": self.checkpoint_path.is_file(),
        }

    def predict(
        self,
        image_path: str | Path,
        inspection_id: str,
        roi_bbox: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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

        with tempfile.TemporaryDirectory(prefix="inspectai-bottle-roi-") as temporary:
            roi_input = Path(temporary) / "roi.png"
            roi_image.save(roi_input)
            try:
                predictions = self.engine.predict(
                    model=self.model,
                    data_path=roi_input,
                    return_predictions=True,
                )
            except Exception as error:
                raise PatchcoreInferenceError(
                    f"Inference failed: {type(error).__name__}"
                ) from None
        if not predictions:
            raise PatchcoreInferenceError("PatchCore returned no prediction.")

        prediction = predictions[0]
        anomaly_score = _as_float(getattr(prediction, "pred_score", None))
        predicted_label = _as_bool(getattr(prediction, "pred_label", None))
        anomaly_map = _tensor_or_array(getattr(prediction, "anomaly_map", None))

        mask_value = getattr(prediction, "pred_mask", None)
        pred_mask = None
        if mask_value is not None:
            try:
                pred_mask = _tensor_or_array(mask_value).astype(bool).tolist()
            except PatchcoreInferenceError:
                pred_mask = None

        HEATMAP_ROOT.mkdir(parents=True, exist_ok=True)
        inspection_root.mkdir(parents=True, exist_ok=False)

        heatmap_path = inspection_root / "heatmap.png"
        overlay_path = inspection_root / "overlay.png"
        original_path = inspection_root / "original.png"
        roi_path = inspection_root / "roi.png"
        roi_heatmap_path = inspection_root / "roi_heatmap.png"
        roi_width, roi_height = roi_image.size
        minimum = float(anomaly_map.min())
        maximum = float(anomaly_map.max())
        spread = maximum - minimum
        normalized = (
            (anomaly_map - minimum) / spread
            if spread > 0
            else np.zeros_like(anomaly_map, dtype=np.float32)
        )
        normalized = cv2.resize(
            normalized,
            (roi_width, roi_height),
            interpolation=cv2.INTER_CUBIC,
        )
        colored = cv2.applyColorMap(
            (normalized * 255).astype(np.uint8),
            cv2.COLORMAP_JET,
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
        rgb_original.save(original_path)

        return {
            "inspection_id": inspection_id,
            "image_path": str(source),
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
            "roi_path": str(roi_path),
            "roi_heatmap_path": str(roi_heatmap_path),
            "roi_status": "detected",
            "roi_bbox": {
                "x1": left,
                "y1": top,
                "x2": right,
                "y2": bottom,
            },
            "roi_source": roi.source,
            "roi_confidence": roi.confidence,
            "frame_size": {"width": image_width, "height": image_height},
            "anomaly_score": anomaly_score,
            "predicted_label": predicted_label,
            "decision": "defect" if predicted_label else "normal",
            "decision_source": "checkpoint_predicted_label",
            "checkpoint_image_threshold": self.image_threshold,
            "threshold_usage": "not_used_for_decision",
            "model_name": MODEL_NAME,
            "model_version": "Patchcore/MVTecAD/bottle/v0",
            "checkpoint_id": self.checkpoint_path.name,
            "anomaly_mask": pred_mask,
            "cuda": torch.cuda.is_available() and self.device.type == "cuda",
        }
