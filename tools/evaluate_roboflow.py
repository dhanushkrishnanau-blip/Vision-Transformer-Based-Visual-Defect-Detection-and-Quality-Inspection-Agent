#!/usr/bin/env python3
"""Phase L5 — Threshold calibration and evaluation on Roboflow bottle dataset.

Uses the separate Roboflow FAISS index (results/roboflow_bottle/index/).
Does NOT touch the MVTec index or thresholds.

Usage:
    .venv\\Scripts\\python.exe tools\\evaluate_roboflow.py
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from detector.features import extract_patch_features, DEVICE
from detector.config import IMAGE_SIZE, decision_for_score
from detector.bottle_roi import NoBottleDetectedError, MultipleBottlesDetectedError, select_bottle_roi

MANIFEST   = PROJECT_ROOT / "data" / "roboflow_bottle" / "dataset_manifest.json"
INDEX_DIR  = PROJECT_ROOT / "results" / "roboflow_bottle" / "index"
OUT_DIR    = PROJECT_ROOT / "results" / "roboflow_bottle"
HEATMAP_DIR = OUT_DIR / "heatmaps"
THRESHOLDS_PATH = OUT_DIR / "thresholds.json"
REPORT_PATH     = OUT_DIR / "evaluation_report.json"
READABLE_REPORT = OUT_DIR / "evaluation_summary.txt"


# ------------------------------------------------------------------ #
# Standalone scorer (independent of MVTec global index)
# ------------------------------------------------------------------ #

class RoboflowScorer:
    """Score a crop image against the Roboflow FAISS memory bank."""

    def __init__(self, index_dir: Path) -> None:
        index_path = index_dir / "patches.faiss"
        if not index_path.is_file():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        self._index = faiss.read_index(str(index_path))

    def score(self, image: Image.Image) -> tuple[float, np.ndarray]:
        """Return (max_patch_distance, anomaly_map) for the given PIL image."""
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

    def score_path(self, path: Path) -> tuple[float, np.ndarray]:
        with Image.open(path) as im:
            return self.score(im.convert("RGB"))


# ------------------------------------------------------------------ #
# Heatmap utilities
# ------------------------------------------------------------------ #

def save_heatmap(crop: Image.Image, anomaly_map: np.ndarray, out_path: Path,
                 high_threshold: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(anomaly_map, dtype="float32")
    clip_max = max(2.0 * high_threshold, float(values.max()) * 0.1, 1e-6)
    normed = np.clip(values / clip_max, 0.0, 1.0)
    W, H = crop.size
    normed_r = cv2.resize(normed, (W, H), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap((normed_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    heatmap_img = Image.fromarray(colored_rgb)
    blended = Image.blend(crop.convert("RGB"), heatmap_img, alpha=0.45)
    blended.save(out_path, quality=92)


# ------------------------------------------------------------------ #
# Auto-ROI evaluation helper
# ------------------------------------------------------------------ #

def auto_roi_crop(image_path: Path) -> tuple[Image.Image | None, str]:
    """Attempt to crop bottle ROI using contour-based auto-detection."""
    try:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
        roi = select_bottle_roi(rgb, None)
        x1, y1, x2, y2 = roi.bbox
        return rgb.crop((x1, y1, x2, y2)), "contour"
    except NoBottleDetectedError as e:
        return None, f"no_bottle: {e}"
    except MultipleBottlesDetectedError:
        return None, "multiple_bottles"
    except Exception as e:
        return None, f"error: {type(e).__name__}"


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    # Validate prerequisites
    for path, label in [(MANIFEST, "dataset_manifest.json"), (INDEX_DIR / "patches.faiss", "FAISS index")]:
        if not Path(path).is_file():
            print(f"ERROR: {label} not found. Run earlier phases first.", file=sys.stderr)
            sys.exit(1)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records  = manifest["records"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print("Loading Roboflow FAISS scorer…")
    scorer = RoboflowScorer(INDEX_DIR)
    print(f"  FAISS index loaded: {scorer._index.ntotal:,} vectors")
    print()

    # ---- Calibration: score all validation normal images ----
    val_normal = [r for r in records if r["split"] == "val" and r["binary_label"] == "normal"]
    print(f"Calibration: scoring {len(val_normal)} validation normal crops…")
    t0 = time.perf_counter()
    val_normal_scores = []
    for r in val_normal:
        s, _ = scorer.score_path(Path(r["crop_path"]))
        val_normal_scores.append(s)
    cal_time = time.perf_counter() - t0
    print(f"  Done in {cal_time:.1f}s")

    good = np.asarray(val_normal_scores)
    low_threshold  = float(np.percentile(good, 99))
    median = float(np.median(good))
    mad    = float(np.median(np.abs(good - median)))
    margin = max(3 * 1.4826 * mad, max(abs(low_threshold), 1.0) * 1e-6)
    high_threshold = max(low_threshold + margin, median + margin)

    print(f"  Low threshold  (99th pct of val-normal): {low_threshold:.6f}")
    print(f"  High threshold (robust upper bound):     {high_threshold:.6f}")

    # ---- Val-label-aware calibration: score all val images and use Youden's J ----
    # This is a better calibration when val has labeled defectives (which Roboflow does).
    # Youden's J = sensitivity + specificity - 1 → maximised at the optimal ROC point.
    val_all = [r for r in records if r["split"] == "val"]
    print(f"Val-label calibration: scoring {len(val_all)} validation images…")
    t0 = time.perf_counter()
    val_scored_items = []
    for r in val_all:
        s, _ = scorer.score_path(Path(r["crop_path"]))
        val_scored_items.append((r["binary_label"], s))
    print(f"  Done in {time.perf_counter()-t0:.1f}s")

    val_labels = [1 if lbl == "defective" else 0 for lbl, _ in val_scored_items]
    val_scores_arr = [s for _, s in val_scored_items]
    if len(set(val_labels)) >= 2:
        fpr_v, tpr_v, thr_v = roc_curve(val_labels, val_scores_arr)
        j_scores = tpr_v - fpr_v
        best_idx = int(np.argmax(j_scores))
        youden_thr = float(thr_v[best_idx])
        # Uncertain band: ±5% of Youden threshold
        margin_band = max(youden_thr * 0.05, 1e-4)
        low_threshold  = max(0.0, youden_thr - margin_band)
        high_threshold = youden_thr + margin_band
        print(f"  Youden's J optimal threshold: {youden_thr:.6f}  "
              f"(TPR={tpr_v[best_idx]:.3f}  FPR={fpr_v[best_idx]:.3f})")
        print(f"  Uncertain band: [{low_threshold:.6f}, {high_threshold:.6f}]")
    else:
        print("  WARNING: Val set single-class — keeping percentile thresholds.")

    thresholds = {"low_threshold": low_threshold, "high_threshold": high_threshold,
                  "calibration_method": "youden_j_on_val"}
    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(f"  Thresholds saved → {THRESHOLDS_PATH.relative_to(PROJECT_ROOT)}")
    print()

    # ---- Evaluation: score all test images ----
    test_records = [r for r in records if r["split"] == "test"]
    print(f"Evaluation: scoring {len(test_records)} test crops (annotation ROI)…")
    t0 = time.perf_counter()
    scored = []
    for rec in test_records:
        t_img = time.perf_counter()
        s, amap = scorer.score_path(Path(rec["crop_path"]))
        infer_t = time.perf_counter() - t_img
        decision = decision_for_score(s, low_threshold, high_threshold)
        scored.append({
            "filename":     rec["filename"],
            "split":        "test",
            "class_name":   rec["class_name"],
            "binary_label": rec["binary_label"],
            "score":        s,
            "decision":     decision,
            "anomaly_map":  amap,
            "infer_t":      infer_t,
            "crop_path":    rec["crop_path"],
            "image_path":   rec["image_path"],
        })
    eval_time = time.perf_counter() - t0
    avg_infer = np.mean([r["infer_t"] for r in scored])
    print(f"  Done in {eval_time:.1f}s  (avg {avg_infer:.3f}s/image)")
    print()

    # ---- Metrics ----
    labels = [1 if r["binary_label"] == "defective" else 0 for r in scored]
    scores = [r["score"] for r in scored]

    if len(set(labels)) < 2:
        print("WARNING: test set has only one class; AUROC undefined.")
        auroc = float("nan")
    else:
        auroc = float(roc_auc_score(labels, scores))

    # Uncertain → predicted normal (conservative)
    preds = [1 if r["decision"] == "defect" else 0 for r in scored]
    uncertain_count = sum(1 for r in scored if r["decision"] == "uncertain")
    accuracy   = float(accuracy_score(labels, preds))
    precision  = float(precision_score(labels, preds, zero_division=0))
    recall     = float(recall_score(labels, preds, zero_division=0))
    f1         = float(f1_score(labels, preds, zero_division=0))
    tp = sum(t == 1 and p == 1 for t, p in zip(labels, preds))
    tn = sum(t == 0 and p == 0 for t, p in zip(labels, preds))
    fp = sum(t == 0 and p == 1 for t, p in zip(labels, preds))
    fn = sum(t == 1 and p == 0 for t, p in zip(labels, preds))

    print("=== Evaluation Results (Annotation ROI) ===")
    print(f"  AUROC:          {auroc:.4f}")
    print(f"  Accuracy:       {accuracy:.4f}")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print(f"  F1-score:       {f1:.4f}")
    print(f"  Uncertain:      {uncertain_count} / {len(scored)}")
    print(f"  Confusion:      TP={tp} TN={tn} FP={fp} FN={fn}")
    print()

    # ---- Category-wise AUROC ----
    print("=== Category-wise Performance (test set) ===")
    class_names = manifest["class_names"]
    good_items = [r for r in scored if r["binary_label"] == "normal"]
    cat_results = {}
    for cls in class_names:
        cls_items = [r for r in scored if r["class_name"] == cls]
        if not cls_items:
            continue
        cat_preds = [1 if r["decision"] == "defect" else 0 for r in cls_items]
        cat_truth = [1 if r["binary_label"] == "defective" else 0 for r in cls_items]
        # Category AUROC: this class vs good
        paired = good_items + cls_items
        p_labels = [0] * len(good_items) + [1 if r["binary_label"] == "defective" else 0 for r in cls_items]
        p_scores = [r["score"] for r in paired]
        try:
            cat_auroc = float(roc_auc_score(p_labels, p_scores)) if len(set(p_labels)) > 1 else float("nan")
        except Exception:
            cat_auroc = float("nan")
        n_correct = sum(t == p for t, p in zip(cat_truth, cat_preds))
        cat_results[cls] = {
            "count":    len(cls_items),
            "auroc":    cat_auroc,
            "correct":  n_correct,
            "tp": sum(t == 1 and p == 1 for t, p in zip(cat_truth, cat_preds)),
            "tn": sum(t == 0 and p == 0 for t, p in zip(cat_truth, cat_preds)),
            "fp": sum(t == 0 and p == 1 for t, p in zip(cat_truth, cat_preds)),
            "fn": sum(t == 1 and p == 0 for t, p in zip(cat_truth, cat_preds)),
            "uncertain": sum(1 for r in cls_items if r["decision"] == "uncertain"),
        }
        auroc_str = f"{cat_auroc:.4f}" if not np.isnan(cat_auroc) else "  N/A "
        print(f"  {cls:<20}  n={len(cls_items):>2}  "
              f"auroc={auroc_str}  "
              f"correct={n_correct}/{len(cls_items)}  "
              f"uncertain={cat_results[cls]['uncertain']}")
    print()

    # ---- Generate heatmaps ----
    print("Generating sample heatmaps…")
    heatmap_records = {}
    # 2 normal, 2 from each defect class (or as many as available)
    normal_samples  = [r for r in scored if r["binary_label"] == "normal"][:2]
    defect_classes  = [c for c in class_names if c != manifest["normal_class"]]
    heatmap_samples = normal_samples
    for cls in defect_classes:
        cls_items = [r for r in scored if r["class_name"] == cls]
        heatmap_samples += cls_items[:2]

    for rec in heatmap_samples:
        label = "normal" if rec["binary_label"] == "normal" else rec["class_name"].replace(" ", "_").lower()
        fname = Path(rec["filename"]).stem
        out_path = HEATMAP_DIR / label / f"{fname}_heatmap.jpg"
        with Image.open(rec["crop_path"]) as im:
            crop = im.convert("RGB")
        save_heatmap(crop, rec["anomaly_map"], out_path, high_threshold)
        heatmap_records[rec["filename"]] = str(out_path.relative_to(PROJECT_ROOT))
    print(f"  Saved {len(heatmap_records)} heatmaps → {HEATMAP_DIR.relative_to(PROJECT_ROOT)}")
    print()

    # ---- Auto-ROI evaluation ----
    print("=== Auto-ROI Evaluation (contour-based, no annotation) ===")
    auto_scored = []
    auto_failures = []
    t0 = time.perf_counter()
    for rec in test_records:
        crop, roi_status = auto_roi_crop(Path(rec["image_path"]))
        if crop is None:
            auto_failures.append({"filename": rec["filename"], "reason": roi_status,
                                  "binary_label": rec["binary_label"]})
            continue
        t_img = time.perf_counter()
        s, amap = scorer.score(crop)
        infer_t = time.perf_counter() - t_img
        decision = decision_for_score(s, low_threshold, high_threshold)
        auto_scored.append({
            "filename":     rec["filename"],
            "binary_label": rec["binary_label"],
            "class_name":   rec["class_name"],
            "score":        s,
            "decision":     decision,
            "infer_t":      infer_t,
        })
    auto_eval_time = time.perf_counter() - t0

    print(f"  Auto-ROI successes: {len(auto_scored)} / {len(test_records)}")
    print(f"  Auto-ROI failures:  {len(auto_failures)} / {len(test_records)}")
    if auto_failures:
        print(f"  Failure breakdown:")
        fail_by_reason: dict[str, int] = defaultdict(int)
        for f in auto_failures:
            reason_key = f["reason"].split(":")[0]
            fail_by_reason[reason_key] += 1
        for reason, count in sorted(fail_by_reason.items(), key=lambda x: -x[1]):
            print(f"    {reason}: {count}")

    if auto_scored and len(set(1 if r["binary_label"]=="defective" else 0 for r in auto_scored)) > 1:
        a_labels = [1 if r["binary_label"] == "defective" else 0 for r in auto_scored]
        a_scores = [r["score"] for r in auto_scored]
        a_preds  = [1 if r["decision"] == "defect" else 0 for r in auto_scored]
        auto_auroc    = float(roc_auc_score(a_labels, a_scores))
        auto_accuracy = float(accuracy_score(a_labels, a_preds))
        auto_f1       = float(f1_score(a_labels, a_preds, zero_division=0))
        auto_recall   = float(recall_score(a_labels, a_preds, zero_division=0))
        print(f"\n  Auto-ROI metrics (on {len(auto_scored)} scored images):")
        print(f"    AUROC:    {auto_auroc:.4f}")
        print(f"    Accuracy: {auto_accuracy:.4f}")
        print(f"    F1:       {auto_f1:.4f}")
        print(f"    Recall:   {auto_recall:.4f}")
    else:
        auto_auroc = auto_accuracy = auto_f1 = auto_recall = float("nan")
        print("  Too few successes or single-class — auto-ROI metrics not computed.")
    print()

    # ---- Limitations ----
    limitations = []
    if auto_failures:
        pct_fail = len(auto_failures) / len(test_records) * 100
        limitations.append(
            f"Contour-based auto-ROI fails on {len(auto_failures)}/{len(test_records)} "
            f"({pct_fail:.0f}%) test images — requires bright/white background. "
            "YOLO detection (CUDA env) will improve this."
        )
    if uncertain_count > 0:
        limitations.append(
            f"{uncertain_count} uncertain predictions on test set. "
            "These are treated as normal (conservative) in binary metrics, "
            "which suppresses recall."
        )
    if auroc < 0.90:
        limitations.append(
            f"AUROC {auroc:.4f} is below 90% target. "
            "Consider: (1) more normal training images, (2) augmentation, "
            "(3) patch-level normalization tuning."
        )
    for lim in limitations:
        print(f"LIMITATION: {lim}")
    print()

    # ---- Build JSON report ----
    per_image_report = [
        {
            "filename":     r["filename"],
            "class_name":   r["class_name"],
            "binary_label": r["binary_label"],
            "score":        round(r["score"], 6),
            "decision":     r["decision"],
            "ground_truth": r["binary_label"],
            "correct":      (r["decision"] == "defect") == (r["binary_label"] == "defective"),
            "infer_t":      round(r["infer_t"], 4),
        }
        for r in scored
    ]

    report = {
        "dataset":          "Water Bottle Defects (Roboflow)",
        "model":            "DINOv2+FAISS (Roboflow)",
        "backbone":         "facebook/dinov2-small",
        "device":           str(DEVICE),
        "faiss_index":      str((INDEX_DIR / "patches.faiss").relative_to(PROJECT_ROOT)),
        "train_normal_images": len([r for r in records if r["split"]=="train" and r["binary_label"]=="normal"]),
        "val_normal_images": len(val_normal),
        "test_images":      len(scored),
        "low_threshold":    low_threshold,
        "high_threshold":   high_threshold,
        "uncertain_treatment": (
            "Uncertain predictions (score between low and high threshold) are treated as "
            "predicted-normal in binary classification metrics. AUROC uses raw anomaly "
            "scores and is threshold-independent."
        ),
        "annotation_roi": {
            "auroc":          round(auroc, 6),
            "accuracy":       round(accuracy, 6),
            "precision":      round(precision, 6),
            "recall":         round(recall, 6),
            "f1_score":       round(f1, 6),
            "uncertain_count": uncertain_count,
            "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
            "avg_infer_seconds": round(avg_infer, 4),
        },
        "auto_roi": {
            "successes":  len(auto_scored),
            "failures":   len(auto_failures),
            "failure_reasons": [{"filename": f["filename"], "reason": f["reason"],
                                  "binary_label": f["binary_label"]} for f in auto_failures],
            "auroc":    round(auto_auroc, 6) if not np.isnan(auto_auroc) else None,
            "accuracy": round(auto_accuracy, 6) if not np.isnan(auto_accuracy) else None,
            "f1_score": round(auto_f1, 6) if not np.isnan(auto_f1) else None,
            "recall":   round(auto_recall, 6) if not np.isnan(auto_recall) else None,
        },
        "category_results": cat_results,
        "limitations": limitations,
        "sample_heatmaps": heatmap_records,
        "per_image": per_image_report,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON report saved → {REPORT_PATH.relative_to(PROJECT_ROOT)}")

    # ---- Readable summary ----
    lines = [
        "=" * 68,
        "GeN AI PRO — Roboflow Bottle Evaluation Summary",
        "=" * 68,
        f"Dataset:            Water Bottle Defects (Roboflow)",
        f"Model:              DINOv2-small + FAISS (CPU)",
        f"Test images:        {len(scored)}",
        f"",
        "THRESHOLDS",
        f"  Low  (Youden band lower): {low_threshold:.6f}",
        f"  High (Youden band upper): {high_threshold:.6f}",
        f"",
        "ANNOTATION-ROI METRICS",
        f"  AUROC:        {auroc:.4f}",
        f"  Accuracy:     {accuracy:.4f}",
        f"  Precision:    {precision:.4f}",
        f"  Recall:       {recall:.4f}",
        f"  F1-score:     {f1:.4f}",
        f"  Uncertain:    {uncertain_count} / {len(scored)} "
            "(treated as normal in binary metrics)",
        f"  Confusion:    TP={tp}  TN={tn}  FP={fp}  FN={fn}",
        f"  Avg infer:    {avg_infer:.3f}s/image",
        f"",
        "CATEGORY-WISE (test set vs good)",
    ]
    for cls, cr in cat_results.items():
        auroc_str = f"{cr['auroc']:.4f}" if not np.isnan(cr["auroc"]) else "  N/A "
        lines.append(f"  {cls:<20}  n={cr['count']:>2}  auroc={auroc_str}  "
                     f"correct={cr['correct']}/{cr['count']}  uncertain={cr['uncertain']}")
    lines += [
        f"",
        "AUTO-ROI METRICS (contour fallback, .venv)",
        f"  Successes: {len(auto_scored)} / {len(test_records)}",
        f"  Failures:  {len(auto_failures)} / {len(test_records)}",
    ]
    if not np.isnan(auto_auroc):
        lines += [
            f"  AUROC:     {auto_auroc:.4f}",
            f"  Accuracy:  {auto_accuracy:.4f}",
            f"  F1:        {auto_f1:.4f}",
            f"  Recall:    {auto_recall:.4f}",
        ]
    lines += ["", "LIMITATIONS"]
    for lim in limitations:
        lines.append(f"  - {lim}")
    lines += [
        f"",
        f"Reports saved to: {OUT_DIR.relative_to(PROJECT_ROOT)}",
        "=" * 68,
    ]
    summary = "\n".join(lines)
    READABLE_REPORT.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nReadable summary → {READABLE_REPORT.relative_to(PROJECT_ROOT)}")
    print("\nPhase L5 complete.")


if __name__ == "__main__":
    main()
