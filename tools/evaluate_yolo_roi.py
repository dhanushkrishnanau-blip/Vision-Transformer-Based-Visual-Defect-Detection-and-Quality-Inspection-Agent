#!/usr/bin/env python3
"""Phase L6.1 — YOLO automatic ROI verification on Roboflow test images.

Requires the CUDA environment (ultralytics installed).

Usage:
    E:\\GenAI-CUDA-Test\\Scripts\\python.exe tools\\evaluate_yolo_roi.py
"""

import json
import sys
import time
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MANIFEST   = PROJECT_ROOT / "data" / "roboflow_bottle" / "dataset_manifest.json"
INDEX_DIR  = PROJECT_ROOT / "results" / "roboflow_bottle" / "index"
OUT_PATH   = PROJECT_ROOT / "results" / "roboflow_bottle" / "yolo_roi_evaluation.json"

from detector.features import extract_patch_features, DEVICE
from detector.config import IMAGE_SIZE, decision_for_score

try:
    from detector.yolo_detector import YOLOBottleDetector, detect_bottle_yolo
    _HAS_YOLO = True
except ImportError:
    print("ERROR: ultralytics not installed. Run from E:\\GenAI-CUDA-Test env.", file=sys.stderr)
    sys.exit(1)


# ---- Standalone scorer (same as evaluate_roboflow.py) ----

class RoboflowScorer:
    def __init__(self, index_dir: Path) -> None:
        self._index = faiss.read_index(str(index_dir / "patches.faiss"))

    def score(self, image: Image.Image) -> tuple[float, np.ndarray]:
        rgb = image.convert("RGB")
        W, H = rgb.size
        features = extract_patch_features([rgb]).cpu().numpy()[0].astype("float32")
        distances, _ = self._index.search(features, 1)
        patch_dists = distances[:, 0]
        grid_size = int(np.sqrt(len(patch_dists)))
        grid = torch.from_numpy(patch_dists).reshape(1, 1, grid_size, grid_size)
        resized = F.interpolate(grid, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
        sigma = max(1, IMAGE_SIZE / 56)
        anomaly_map = gaussian_filter(resized, sigma=sigma).astype("float32")
        return float(patch_dists.max()), anomaly_map


def _iou(b1: tuple, b2: tuple) -> float:
    """IoU between two (x1, y1, x2, y2) boxes."""
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def _ann_to_abs(ann: dict, W: int, H: int) -> tuple:
    """Convert normalized YOLO annotation to absolute (x1,y1,x2,y2)."""
    cx, cy, bw, bh = ann["cx"], ann["cy"], ann["bw"], ann["bh"]
    x1 = int((cx - bw/2) * W); y1 = int((cy - bh/2) * H)
    x2 = int((cx + bw/2) * W); y2 = int((cy + bh/2) * H)
    return (max(0,x1), max(0,y1), min(W,x2), min(H,y2))


def main() -> None:
    if not MANIFEST.is_file():
        print("ERROR: Run prepare_roboflow_dataset.py first.", file=sys.stderr)
        sys.exit(1)
    if not (INDEX_DIR / "patches.faiss").is_file():
        print("ERROR: Run build_roboflow_faiss.py first.", file=sys.stderr)
        sys.exit(1)

    manifest   = json.loads(MANIFEST.read_text(encoding="utf-8"))
    thresholds = json.loads((PROJECT_ROOT / "results" / "roboflow_bottle" / "thresholds.json").read_text())
    low_thr    = thresholds["low_threshold"]
    high_thr   = thresholds["high_threshold"]
    records    = manifest["records"]
    test_recs  = [r for r in records if r["split"] == "test"]

    print(f"Device: {DEVICE}")
    print(f"Loading YOLO detector…")
    yolo = YOLOBottleDetector()
    print(f"Loading Roboflow FAISS scorer…")
    scorer = RoboflowScorer(INDEX_DIR)
    print(f"  FAISS: {scorer._index.ntotal:,} vectors")
    print(f"  Thresholds: low={low_thr:.4f}  high={high_thr:.4f}")
    print(f"\nEvaluating YOLO ROI on {len(test_recs)} test images…\n")

    results = []
    yolo_success = 0
    yolo_fail    = 0
    iou_scores   = []

    t_start = time.perf_counter()
    for rec in test_recs:
        img_path = Path(rec["image_path"])
        if not img_path.is_file():
            results.append({"filename": rec["filename"], "yolo_status": "image_missing"})
            yolo_fail += 1
            continue

        with Image.open(img_path) as im:
            orig = im.convert("RGB")
        W, H = orig.size

        # YOLO detection
        t0 = time.perf_counter()
        try:
            roi_result = detect_bottle_yolo(orig, yolo)
            x1, y1, x2, y2 = roi_result.bbox
            yolo_bbox = (x1, y1, x2, y2)
            yolo_status = "detected"
            yolo_success += 1
        except Exception as e:
            yolo_bbox = None
            yolo_status = f"failed: {type(e).__name__}: {str(e)[:60]}"
            yolo_fail += 1
            results.append({
                "filename":     rec["filename"],
                "binary_label": rec["binary_label"],
                "class_name":   rec["class_name"],
                "yolo_status":  yolo_status,
            })
            continue
        yolo_time = time.perf_counter() - t0

        # IoU with ground truth annotation
        anns = rec.get("annotations", [])
        gt_iou = None
        if anns:
            ann = max(anns, key=lambda a: a["bw"]*a["bh"])
            gt_bbox = _ann_to_abs(ann, W, H)
            gt_iou = _iou(yolo_bbox, gt_bbox)
            iou_scores.append(gt_iou)

        # Score with YOLO crop
        yolo_crop = orig.crop(yolo_bbox)
        t0 = time.perf_counter()
        score, _ = scorer.score(yolo_crop)
        infer_time = time.perf_counter() - t0
        decision = decision_for_score(score, low_thr, high_thr)

        result = {
            "filename":        rec["filename"],
            "binary_label":    rec["binary_label"],
            "class_name":      rec["class_name"],
            "yolo_status":     yolo_status,
            "yolo_bbox":       {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "yolo_confidence": float(roi_result.confidence),
            "gt_iou":          round(gt_iou, 4) if gt_iou is not None else None,
            "score":           round(score, 6),
            "decision":        decision,
            "yolo_ms":         round(yolo_time * 1000, 1),
            "infer_ms":        round(infer_time * 1000, 1),
        }
        results.append(result)

        label = "[normal]" if rec["binary_label"] == "normal" else f"[{rec['class_name']}]"
        iou_str = f"iou={gt_iou:.3f}" if gt_iou is not None else "iou=N/A"
        print(f"  {rec['filename'][:40]:<42} {label:<14}  "
              f"yolo={roi_result.confidence:.2f}  {iou_str}  "
              f"score={score:.4f}  {decision}")

    total_time = time.perf_counter() - t_start
    print(f"\nTotal: {total_time:.1f}s  avg {total_time/len(test_recs):.2f}s/image")
    print(f"YOLO success: {yolo_success}/{len(test_recs)}  "
          f"failures: {yolo_fail}/{len(test_recs)}")
    if iou_scores:
        print(f"IoU: mean={np.mean(iou_scores):.3f}  "
              f"median={np.median(iou_scores):.3f}  "
              f"min={min(iou_scores):.3f}  "
              f"IoU>=0.5: {sum(1 for x in iou_scores if x >= 0.5)}/{len(iou_scores)}")

    # Binary metrics on YOLO-scored results
    scored = [r for r in results if "score" in r]
    if scored:
        from sklearn.metrics import (
            accuracy_score, f1_score, precision_score,
            recall_score, roc_auc_score
        )
        labels = [1 if r["binary_label"] == "defective" else 0 for r in scored]
        scores_arr = [r["score"] for r in scored]
        preds  = [1 if r["decision"] == "defect" else 0 for r in scored]
        uncertain_n = sum(1 for r in scored if r["decision"] == "uncertain")

        print("\n=== YOLO-ROI Metrics (annotation thresholds, no retuning) ===")
        if len(set(labels)) > 1:
            auroc = float(roc_auc_score(labels, scores_arr))
            print(f"  AUROC:     {auroc:.4f}")
        else:
            auroc = float("nan")
            print("  AUROC:     N/A (single class in YOLO-scored subset)")
        print(f"  Accuracy:  {accuracy_score(labels, preds):.4f}")
        print(f"  Precision: {precision_score(labels, preds, zero_division=0):.4f}")
        print(f"  Recall:    {recall_score(labels, preds, zero_division=0):.4f}")
        print(f"  F1:        {f1_score(labels, preds, zero_division=0):.4f}")
        print(f"  Uncertain: {uncertain_n}/{len(scored)}")
        tp = sum(t==1 and p==1 for t,p in zip(labels,preds))
        tn = sum(t==0 and p==0 for t,p in zip(labels,preds))
        fp = sum(t==0 and p==1 for t,p in zip(labels,preds))
        fn = sum(t==1 and p==0 for t,p in zip(labels,preds))
        print(f"  Confusion: TP={tp} TN={tn} FP={fp} FN={fn}")
    else:
        auroc = float("nan")

    report = {
        "yolo_success":    yolo_success,
        "yolo_fail":       yolo_fail,
        "total_test":      len(test_recs),
        "iou_mean":        round(float(np.mean(iou_scores)), 4) if iou_scores else None,
        "iou_median":      round(float(np.median(iou_scores)), 4) if iou_scores else None,
        "iou_above_0_5":   sum(1 for x in iou_scores if x >= 0.5) if iou_scores else None,
        "auroc":           round(auroc, 6) if not np.isnan(auroc) else None,
        "avg_total_ms":    round(total_time / len(test_recs) * 1000, 1),
        "per_image":       results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved → {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print("Phase L6.1 complete.")


if __name__ == "__main__":
    main()
