#!/usr/bin/env python3
"""Phase L6.1 continued — YOLO-consistent FAISS: build + calibrate + evaluate.

Rebuilds the memory bank using YOLO-cropped normal training images so that
train and inference use the same crop style.  Runs in the CUDA environment.

Usage:
    E:\\GenAI-CUDA-Test\\Scripts\\python.exe tools\\build_and_evaluate_yolo_pipeline.py
"""

import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from detector.features import extract_patch_features, DEVICE
from detector.config import IMAGE_SIZE, decision_for_score

MANIFEST    = PROJECT_ROOT / "data" / "roboflow_bottle" / "dataset_manifest.json"
YOLO_IDX    = PROJECT_ROOT / "results" / "roboflow_bottle" / "yolo_index"
OUT_THRS    = PROJECT_ROOT / "results" / "roboflow_bottle" / "yolo_thresholds.json"
OUT_REPORT  = PROJECT_ROOT / "results" / "roboflow_bottle" / "yolo_evaluation_report.json"
OUT_SUMMARY = PROJECT_ROOT / "results" / "roboflow_bottle" / "yolo_evaluation_summary.txt"
YOLO_CROPS_DIR = PROJECT_ROOT / "data" / "roboflow_bottle" / "yolo_crops"

PADDING = 0.05   # match annotation crop padding

try:
    from detector.yolo_detector import YOLOBottleDetector, detect_bottle_yolo
    from detector.bottle_roi import NoBottleDetectedError
except ImportError:
    print("ERROR: Run from E:\\GenAI-CUDA-Test env.", file=sys.stderr)
    sys.exit(1)

BATCH_SIZE = 8


# ---- Scorer ----

class YOLOFAISSScorer:
    def __init__(self, index_dir: Path) -> None:
        self._index = faiss.read_index(str(index_dir / "patches.faiss"))

    def score(self, img: Image.Image) -> tuple[float, np.ndarray]:
        rgb = img.convert("RGB")
        W, H = rgb.size
        feats = extract_patch_features([rgb]).cpu().numpy()[0].astype("float32")
        dists, _ = self._index.search(feats, 1)
        pd = dists[:, 0]
        gs = int(np.sqrt(len(pd)))
        g = torch.from_numpy(pd).reshape(1, 1, gs, gs)
        r = F.interpolate(g, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
        am = gaussian_filter(r, sigma=max(1, IMAGE_SIZE / 56)).astype("float32")
        return float(pd.max()), am


def _yolo_crop(img: Image.Image, yolo: YOLOBottleDetector) -> tuple[Image.Image | None, str]:
    try:
        roi = detect_bottle_yolo(img, yolo)
        x1, y1, x2, y2 = roi.bbox
        return img.crop((x1, y1, x2, y2)), f"yolo:{roi.confidence:.2f}"
    except Exception as e:
        return None, f"failed:{type(e).__name__}"


def _build_index(crop_paths: list[Path]) -> faiss.Index:
    """Extract DINOv2 patch features and build a FlatL2 FAISS index."""
    batches = []
    for i in range(0, len(crop_paths), BATCH_SIZE):
        batch = []
        for p in crop_paths[i : i + BATCH_SIZE]:
            with Image.open(p) as im:
                batch.append(im.convert("RGB"))
        feats = extract_patch_features(batch).cpu().numpy()
        batches.append(feats.reshape(-1, feats.shape[-1]))
        done = min(i + BATCH_SIZE, len(crop_paths))
        print(f"  [{done:>3}/{len(crop_paths)}]  features extracted", end="\r", flush=True)
    patches = np.concatenate(batches).astype("float32")
    idx = faiss.IndexFlatL2(patches.shape[1])
    idx.add(patches)
    print()
    return idx, patches.shape


def main():
    if not MANIFEST.is_file():
        print("ERROR: Run prepare_roboflow_dataset.py first.")
        sys.exit(1)

    manifest   = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records    = manifest["records"]
    class_names = manifest["class_names"]

    print(f"Device: {DEVICE}")
    print("Loading YOLO detector…")
    yolo = YOLOBottleDetector()

    # ------------------------------------------------------------------ #
    # Phase 1: YOLO-crop all splits and save to disk
    # ------------------------------------------------------------------ #
    print("\n=== Phase 1: YOLO-crop all splits ===")
    YOLO_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    yolo_meta = []   # one entry per successfully cropped image

    for split in ["train", "val", "test"]:
        recs = [r for r in records if r["split"] == split]
        ok = fail = 0
        for rec in recs:
            with Image.open(rec["image_path"]) as im:
                img = im.convert("RGB")
            crop, status = _yolo_crop(img, yolo)
            if crop is None:
                yolo_meta.append({**rec, "yolo_status": status, "yolo_crop_path": None})
                fail += 1
                continue
            out_dir = YOLO_CROPS_DIR / split / rec["binary_label"] / rec["class_name"].replace(" ","_").lower()
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / rec["filename"]
            crop.save(out_path, quality=95)
            yolo_meta.append({**rec, "yolo_status": status, "yolo_crop_path": str(out_path)})
            ok += 1
        print(f"  {split}: {ok} detected, {fail} failed")

    # ------------------------------------------------------------------ #
    # Phase 2: Build YOLO-consistent FAISS from normal training crops
    # ------------------------------------------------------------------ #
    print("\n=== Phase 2: Build YOLO-consistent FAISS ===")
    train_normal_yolo = [r for r in yolo_meta
                         if r["split"] == "train"
                         and r["binary_label"] == "normal"
                         and r["yolo_crop_path"] is not None]
    if not train_normal_yolo:
        print("ERROR: No normal training YOLO crops available.")
        sys.exit(1)
    crop_paths = [Path(r["yolo_crop_path"]) for r in train_normal_yolo]
    print(f"  Building from {len(crop_paths)} normal training YOLO crops…")
    t0 = time.perf_counter()
    idx, patch_shape = _build_index(crop_paths)
    build_time = time.perf_counter() - t0
    print(f"  {patch_shape[0]:,} patches (dim={patch_shape[1]})  build_time={build_time:.1f}s")

    YOLO_IDX.mkdir(parents=True, exist_ok=True)
    faiss.write_index(idx, str(YOLO_IDX / "patches.faiss"))
    (YOLO_IDX / "metadata.json").write_text(json.dumps({
        "dataset":          "roboflow_bottle (yolo_consistent)",
        "model_name":       "facebook/dinov2-small",
        "image_size":       IMAGE_SIZE,
        "indexed_images":   len(train_normal_yolo),
        "indexed_patches":  int(patch_shape[0]),
        "feature_dim":      int(patch_shape[1]),
        "build_time_s":     round(build_time, 2),
    }, indent=2), encoding="utf-8")
    print(f"  FAISS saved → {(YOLO_IDX / 'patches.faiss').relative_to(PROJECT_ROOT)}")

    scorer = YOLOFAISSScorer(YOLO_IDX)

    # ------------------------------------------------------------------ #
    # Phase 3: Score val images → calibrate thresholds (Youden's J)
    # ------------------------------------------------------------------ #
    print("\n=== Phase 3: Calibrate thresholds on YOLO val images ===")
    val_all  = [r for r in yolo_meta if r["split"] == "val" and r["yolo_crop_path"] is not None]
    val_fail = sum(1 for r in yolo_meta if r["split"] == "val" and r["yolo_crop_path"] is None)
    print(f"  Val: {len(val_all)} scored, {val_fail} YOLO failures")

    t0 = time.perf_counter()
    val_scored = []
    for rec in val_all:
        with Image.open(rec["yolo_crop_path"]) as im:
            s, _ = scorer.score(im)
        val_scored.append((rec["binary_label"], s))
    print(f"  Done in {time.perf_counter()-t0:.1f}s")

    val_labels = [1 if lbl == "defective" else 0 for lbl, _ in val_scored]
    val_scores = [s for _, s in val_scored]
    fpr_v, tpr_v, thr_v = roc_curve(val_labels, val_scores)
    j_scores = tpr_v - fpr_v
    best_idx = int(np.argmax(j_scores))
    youden_thr = float(thr_v[best_idx])
    band = max(youden_thr * 0.05, 1e-4)
    low_thr  = max(0.0, youden_thr - band)
    high_thr = youden_thr + band
    val_auroc = float(roc_auc_score(val_labels, val_scores))
    print(f"  Val AUROC:       {val_auroc:.4f}")
    print(f"  Youden threshold: {youden_thr:.6f} (TPR={tpr_v[best_idx]:.3f} FPR={fpr_v[best_idx]:.3f})")
    print(f"  Low:  {low_thr:.6f}  High: {high_thr:.6f}")

    OUT_THRS.parent.mkdir(parents=True, exist_ok=True)
    OUT_THRS.write_text(json.dumps({
        "low_threshold":    low_thr,
        "high_threshold":   high_thr,
        "calibration_method": "youden_j_on_yolo_val",
        "youden_threshold": youden_thr,
        "val_auroc":        val_auroc,
    }, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ #
    # Phase 4: Evaluate test images
    # ------------------------------------------------------------------ #
    print("\n=== Phase 4: Evaluate YOLO test images ===")
    test_all  = [r for r in yolo_meta if r["split"] == "test"]
    test_ok   = [r for r in test_all  if r["yolo_crop_path"] is not None]
    test_fail = [r for r in test_all  if r["yolo_crop_path"] is None]
    print(f"  Test total: {len(test_all)}  YOLO-detected: {len(test_ok)}  failed: {len(test_fail)}")

    t0 = time.perf_counter()
    scored = []
    for rec in test_ok:
        t_i = time.perf_counter()
        with Image.open(rec["yolo_crop_path"]) as im:
            s, _ = scorer.score(im)
        scored.append({
            "filename":     rec["filename"],
            "binary_label": rec["binary_label"],
            "class_name":   rec["class_name"],
            "yolo_status":  rec.get("yolo_status", ""),
            "score":        round(s, 6),
            "decision":     decision_for_score(s, low_thr, high_thr),
            "infer_ms":     round((time.perf_counter()-t_i)*1000, 1),
        })
    eval_time = time.perf_counter() - t0
    avg_ms = eval_time / len(test_ok) * 1000 if test_ok else 0
    print(f"  Done in {eval_time:.1f}s  avg {avg_ms:.0f}ms/image")

    if not scored:
        print("ERROR: No test images successfully processed.")
        sys.exit(1)

    labels = [1 if r["binary_label"] == "defective" else 0 for r in scored]
    scores_arr = [r["score"] for r in scored]
    preds  = [1 if r["decision"] == "defect" else 0 for r in scored]
    uncertain_n = sum(1 for r in scored if r["decision"] == "uncertain")

    if len(set(labels)) > 1:
        auroc = float(roc_auc_score(labels, scores_arr))
    else:
        auroc = float("nan")

    acc = float(accuracy_score(labels, preds))
    prec = float(precision_score(labels, preds, zero_division=0))
    rec_m = float(recall_score(labels, preds, zero_division=0))
    f1_m = float(f1_score(labels, preds, zero_division=0))
    tp = sum(t==1 and p==1 for t,p in zip(labels,preds))
    tn = sum(t==0 and p==0 for t,p in zip(labels,preds))
    fp = sum(t==0 and p==1 for t,p in zip(labels,preds))
    fn = sum(t==1 and p==0 for t,p in zip(labels,preds))

    print(f"\n=== YOLO-Consistent Evaluation Results ===")
    print(f"  Test images total:   {len(test_all)}")
    print(f"  YOLO detected:       {len(test_ok)}/{len(test_all)} ({len(test_ok)/len(test_all)*100:.0f}%)")
    print(f"  YOLO failures:       {len(test_fail)}/{len(test_all)}")
    auroc_str = f"{auroc:.4f}" if not np.isnan(auroc) else "N/A"
    print(f"  AUROC:               {auroc_str}")
    print(f"  Accuracy:            {acc:.4f}")
    print(f"  Precision:           {prec:.4f}")
    print(f"  Recall:              {rec_m:.4f}")
    print(f"  F1-score:            {f1_m:.4f}")
    print(f"  Uncertain:           {uncertain_n}/{len(scored)}")
    print(f"  Confusion:           TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"  Avg infer:           {avg_ms:.0f}ms/image")
    if test_fail:
        print(f"\n  YOLO failures (would show 'no_bottle' in live inspection):")
        for r in test_fail:
            print(f"    {r['filename'][:55]}  [{r['binary_label']}: {r['class_name']}]  {r.get('yolo_status','')}")

    # Category-wise
    print(f"\n  Category-wise (test):")
    good_items = [r for r in scored if r["binary_label"] == "normal"]
    for cls in class_names:
        cls_items = [r for r in scored if r["class_name"] == cls]
        if not cls_items:
            continue
        cls_truth = [1 if r["binary_label"]=="defective" else 0 for r in cls_items]
        cls_preds  = [1 if r["decision"]=="defect"     else 0 for r in cls_items]
        # Category AUROC vs good
        paired = good_items + cls_items
        p_labels = [0]*len(good_items) + [1 if r["binary_label"]=="defective" else 0 for r in cls_items]
        p_scores = [r["score"] for r in paired]
        try:
            cat_auroc = f"{roc_auc_score(p_labels, p_scores):.4f}" if len(set(p_labels))>1 else "  N/A "
        except Exception:
            cat_auroc = "  N/A "
        n_ok = sum(t==p for t,p in zip(cls_truth, cls_preds))
        unc = sum(1 for r in cls_items if r["decision"]=="uncertain")
        print(f"    {cls:<20}  n={len(cls_items):>2}  auroc={cat_auroc}  "
              f"correct={n_ok}/{len(cls_items)}  uncertain={unc}")

    # ------------------------------------------------------------------ #
    # Save report
    # ------------------------------------------------------------------ #
    report = {
        "pipeline": "yolo_consistent",
        "train_yolo_crops": len(train_normal_yolo),
        "total_training_normals": sum(1 for r in records if r["split"]=="train" and r["binary_label"]=="normal"),
        "yolo_success_train": len([r for r in yolo_meta if r["split"]=="train" and r["binary_label"]=="normal" and r["yolo_crop_path"]]),
        "yolo_success_val":   len(test_ok),
        "yolo_fail_test":     len(test_fail),
        "low_threshold":  low_thr,
        "high_threshold": high_thr,
        "annotation_roi_auroc": 0.9318,   # from Phase L5
        "yolo_roi_auroc": round(auroc, 6) if not np.isnan(auroc) else None,
        "accuracy":  round(acc, 6),
        "precision": round(prec, 6),
        "recall":    round(rec_m, 6),
        "f1_score":  round(f1_m, 6),
        "uncertain_count": uncertain_n,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "avg_infer_ms": round(avg_ms, 1),
        "test_failures": [{"filename": r["filename"], "binary_label": r["binary_label"],
                           "class_name": r["class_name"], "reason": r.get("yolo_status","")}
                          for r in test_fail],
        "per_image": scored,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved → {OUT_REPORT.relative_to(PROJECT_ROOT)}")

    # Readable summary
    summary_lines = [
        "=" * 68,
        "GeN AI PRO — YOLO-Consistent Pipeline Evaluation",
        "=" * 68,
        f"Dataset:    Water Bottle Defects (Roboflow)",
        f"Pipeline:   YOLO crop (train + test) + DINOv2-small + FAISS",
        f"Device:     {DEVICE}",
        "",
        "FAISS INDEX",
        f"  Normal training YOLO crops indexed: {len(train_normal_yolo)}",
        f"  Patch vectors:  {patch_shape[0]:,}  (dim={patch_shape[1]})",
        "",
        "THRESHOLDS (Youden's J on YOLO val crops)",
        f"  Low:  {low_thr:.6f}",
        f"  High: {high_thr:.6f}",
        "",
        "TEST EVALUATION",
        f"  YOLO success rate:  {len(test_ok)}/{len(test_all)} ({len(test_ok)/len(test_all)*100:.0f}%)",
        f"  AUROC:              {auroc_str}",
        f"  Accuracy:           {acc:.4f}",
        f"  Precision:          {prec:.4f}",
        f"  Recall:             {rec_m:.4f}",
        f"  F1-score:           {f1_m:.4f}",
        f"  Uncertain:          {uncertain_n}/{len(scored)}",
        f"  Confusion:          TP={tp}  TN={tn}  FP={fp}  FN={fn}",
        f"  Avg infer:          {avg_ms:.0f}ms/image (CUDA DINOv2 + FAISS)",
        "",
        "COMPARISON",
        f"  Annotation-ROI AUROC (Phase L5): 0.9318",
        f"  YOLO-consistent AUROC:           {auroc_str}",
        "",
        "YOLO FAILURES (shown as 'no_bottle' in live inspection)",
    ]
    for r in test_fail:
        summary_lines.append(f"  {r['filename'][:55]}  [{r['class_name']}]")
    summary_lines.append("=" * 68)
    summary = "\n".join(summary_lines)
    OUT_SUMMARY.write_text(summary, encoding="utf-8")
    print(summary)
    print("\nPhase L6.1 (YOLO-consistent pipeline) complete.")


if __name__ == "__main__":
    main()
