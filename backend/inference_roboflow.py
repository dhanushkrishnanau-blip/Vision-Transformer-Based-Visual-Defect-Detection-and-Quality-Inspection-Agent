"""Roboflow DINOv2+FAISS inference engine for the CPU backend.

ROI localization: calls the PatchCore CUDA service /roi endpoint (YOLO).
If the CUDA service is unavailable, falls back to contour-based detection.
Scoring: DINOv2-small + Roboflow FAISS memory bank (CPU).

This engine is completely independent of the MVTec DINOv2 engine and
does not modify any MVTec weights, indexes, or thresholds.
"""

import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

from detector.bottle_roi import (
    MultipleBottlesDetectedError,
    NoBottleDetectedError,
    select_bottle_roi,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT    = Path(__file__).resolve().parents[1]
YOLO_INDEX_DIR  = PROJECT_ROOT / "results" / "roboflow_bottle" / "yolo_index"
YOLO_THRESHOLDS = PROJECT_ROOT / "results" / "roboflow_bottle" / "yolo_thresholds.json"
HEATMAP_ROOT    = PROJECT_ROOT / "demo_data" / "heatmaps" / "inspections"
PATCHCORE_ROI_URL = "http://127.0.0.1:8001/roi"
ROI_TIMEOUT_S   = 5.0

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DISPLAY_MODEL_NAME   = "Roboflow DINOv2 + FAISS"


class RoboflowInferenceError(RuntimeError):
    pass


class RoboflowEngine:
    """Score bottle images using the Roboflow FAISS memory bank."""

    def __init__(self) -> None:
        import json
        import faiss
        import torch
        import torch.nn.functional as F
        from scipy.ndimage import gaussian_filter
        from detector.features import extract_patch_features, DEVICE
        from detector.config import IMAGE_SIZE

        idx_path = YOLO_INDEX_DIR / "patches.faiss"
        if not idx_path.is_file():
            raise RoboflowInferenceError(
                f"Roboflow FAISS index not found: {idx_path}. "
                "Run tools/build_and_evaluate_yolo_pipeline.py first."
            )
        if not YOLO_THRESHOLDS.is_file():
            raise RoboflowInferenceError(
                f"Roboflow thresholds not found: {YOLO_THRESHOLDS}."
            )
        self._faiss   = faiss.read_index(str(idx_path))
        thresholds    = json.loads(YOLO_THRESHOLDS.read_text(encoding="utf-8"))
        self.low_thr  = float(thresholds["low_threshold"])
        self.high_thr = float(thresholds["high_threshold"])

        # Import lazily to avoid heavy import at module load
        self._extract = extract_patch_features
        self._F       = F
        self._gaussian= gaussian_filter
        self._IMAGE_SIZE = IMAGE_SIZE
        self._DEVICE  = DEVICE
        self._torch   = torch

        logger.info(
            "RoboflowEngine ready  low=%.4f high=%.4f  index=%d vectors",
            self.low_thr, self.high_thr, self._faiss.ntotal
        )

    def _score_crop(self, crop: Image.Image) -> tuple[float, np.ndarray]:
        """DINOv2+FAISS score for a pre-cropped bottle image."""
        rgb  = crop.convert("RGB")
        W, H = rgb.size
        feats = self._extract([rgb]).cpu().numpy()[0].astype("float32")
        dists, _ = self._faiss.search(feats, 1)
        pd   = dists[:, 0]
        gs   = int(np.sqrt(len(pd)))
        g    = self._torch.from_numpy(pd).reshape(1, 1, gs, gs)
        r    = self._F.interpolate(g, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
        sigma = max(1, self._IMAGE_SIZE / 56)
        amap = self._gaussian(r, sigma=sigma).astype("float32")
        return float(pd.max()), amap

    def _get_roi_via_patchcore(self, image_path: Path) -> dict[str, Any] | None:
        """Call PatchCore /roi (YOLO).  Returns bbox dict or None on failure."""
        try:
            resp = requests.post(
                PATCHCORE_ROI_URL,
                json={"image_path": str(image_path)},
                timeout=ROI_TIMEOUT_S,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            logger.debug("PatchCore /roi unavailable: %s", exc)
        return None

    def _get_roi_via_contour(self, image: Image.Image) -> dict[str, Any] | None:
        """Contour-based fallback ROI detection."""
        try:
            roi = select_bottle_roi(image, None)
            x1, y1, x2, y2 = roi.bbox
            return {
                "roi_status": "detected",
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "confidence": float(roi.confidence) if roi.confidence is not None else 0.0,
                "source": "contour",
            }
        except (NoBottleDetectedError, MultipleBottlesDetectedError):
            return None

    def _decision(self, score: float) -> str:
        if score <= self.low_thr:
            return "normal"
        if score <= self.high_thr:
            return "uncertain"
        return "defect"

    def _make_heatmap(
        self,
        original: Image.Image,
        crop: Image.Image,
        bbox: dict,
        amap: np.ndarray,
        inspection_root: Path,
    ) -> dict[str, str]:
        """Save heatmap, overlay, and ROI crop.  Returns paths dict."""
        W, H = original.size
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        cW, cH = crop.size

        values   = np.asarray(amap, dtype="float32")
        clip_max = max(2.0 * self.high_thr, float(values.max()) * 0.1, 1e-6)
        normed   = np.clip(values / clip_max, 0.0, 1.0)
        normed_r = cv2.resize(normed, (cW, cH), interpolation=cv2.INTER_CUBIC)
        colored  = cv2.applyColorMap((normed_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        roi_heatmap  = Image.fromarray(colored_rgb, mode="RGB")

        full_heatmap = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        full_heatmap.paste(roi_heatmap.convert("RGBA"), (x1, y1))

        roi_overlay  = Image.blend(crop.convert("RGB"), roi_heatmap, alpha=0.45)
        overlay      = original.copy().convert("RGB")
        overlay.paste(roi_overlay, (x1, y1))
        ImageDraw.Draw(overlay).rectangle(
            (x1, y1, x2 - 1, y2 - 1),
            outline=(0, 255, 0),
            width=max(2, round(min(W, H) / 300)),
        )

        inspection_root.mkdir(parents=True, exist_ok=True)
        heatmap_path = inspection_root / "heatmap.png"
        overlay_path = inspection_root / "overlay.png"
        roi_path     = inspection_root / "roi.png"
        roi_hm_path  = inspection_root / "roi_heatmap.png"

        full_heatmap.save(heatmap_path)
        overlay.save(overlay_path)
        crop.convert("RGB").save(roi_path)
        roi_heatmap.save(roi_hm_path)

        return {
            "heatmap_path":     str(heatmap_path),
            "overlay_path":     str(overlay_path),
            "roi_path":         str(roi_path),
            "roi_heatmap_path": str(roi_hm_path),
        }

    def predict(
        self,
        image_path: Path,
        inspection_id: str,
        roi_bbox: dict | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        source  = Path(image_path).resolve()

        if not source.is_file():
            raise FileNotFoundError(f"Image not found: {source}")
        if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported extension: {source.suffix.lower()}")

        with Image.open(source) as _im:
            original = _im.convert("RGB")

        W, H = original.size
        roi_source = "manual"

        if roi_bbox is not None:
            # Manual ROI from frontend
            from detector.bottle_roi import select_bottle_roi as _sel
            roi_obj = _sel(original, roi_bbox)
            x1, y1, x2, y2 = roi_obj.bbox
            roi_data = {
                "roi_status": "detected",
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "confidence": float(roi_obj.confidence),
                "source": "manual",
            }
        else:
            # 1. Try YOLO via PatchCore service
            roi_data = self._get_roi_via_patchcore(source)
            if roi_data and roi_data.get("roi_status") == "detected":
                roi_source = "yolo"
            else:
                # 2. Try contour fallback
                roi_data = self._get_roi_via_contour(original)
                if roi_data:
                    roi_source = "contour"
                else:
                    return {"roi_status": "no_bottle", "roi_candidates": []}

        bbox   = roi_data["bbox"]
        x1, y1 = bbox["x1"], bbox["y1"]
        x2, y2 = bbox["x2"], bbox["y2"]
        crop   = original.crop((x1, y1, x2, y2))

        anomaly_score, amap = self._score_crop(crop)
        decision = self._decision(anomaly_score)

        inspection_root = (HEATMAP_ROOT / inspection_id).resolve()
        HEATMAP_ROOT.mkdir(parents=True, exist_ok=True)
        if inspection_root.exists():
            raise FileExistsError(f"Inspection output already exists: {inspection_root}")

        paths = self._make_heatmap(original, crop, bbox, amap, inspection_root)

        return {
            "inspection_id":   inspection_id,
            "image_path":      str(source),
            "roi_status":      "detected",
            "roi_bbox":        bbox,
            "roi_source":      roi_source,
            "roi_confidence":  float(roi_data.get("confidence", 0.0)),
            "frame_size":      {"width": W, "height": H},
            "anomaly_score":   anomaly_score,
            "predicted_label": decision == "defect",
            "decision":        decision,
            "decision_source": "roboflow_threshold",
            "low_threshold":   self.low_thr,
            "high_threshold":  self.high_thr,
            "model_name":      DISPLAY_MODEL_NAME,
            "model_version":   "facebook/dinov2-small/roboflow-faiss",
            "checkpoint_id":   "yolo_index/patches.faiss",
            "cuda":            False,
            "_processing_time_seconds": time.perf_counter() - started,
            **paths,
        }


# ---- Lazy singleton ----
_engine: RoboflowEngine | None = None


def call_roboflow_inference(
    image_path: Path,
    inspection_id: str,
    roi_bbox: dict | None = None,
) -> dict[str, Any]:
    global _engine
    if _engine is None:
        _engine = RoboflowEngine()
    return _engine.predict(image_path, inspection_id, roi_bbox)
