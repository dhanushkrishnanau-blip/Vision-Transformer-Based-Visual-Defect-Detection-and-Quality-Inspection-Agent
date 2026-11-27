#!/usr/bin/env python3
"""Phase L8.3 + L8.4 — Full-image DINOv2+FAISS for Roboflow v5.

Builds a new memory bank from the 277 verified normal training images
(clean group-based split, zero leakage) using full-frame DINOv2 features.
Calibrates thresholds on val, evaluates on test.

Run from .venv (CPU):
    .venv\Scripts\python.exe tools/build_v5_fullimage_pipeline.py

Artifacts saved to results/roboflow_bottle_v5/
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
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from detector.features import extract_patch_features, DEVICE
from detector.config import IMAGE_SIZE, decision_for_score

SPLIT_MANIFEST = PROJECT_ROOT / "results" / "roboflow_bottle_v5_split.json"
OUT_DIR        = PROJECT_ROOT / "results" / "roboflow_bottle_v5"
INDEX_DIR      = OUT_DIR / "fullimage_index"
HEATMAP_DIR    = OUT_DIR / "heatmaps"
OUT_THRS       = OUT_DIR / "fullimage_thresholds.json"
OUT_REPORT     = OUT_DIR / "fullimage_evaluation_report.json"
OUT_SUMMARY    = OUT_DIR / "fullimage_evaluation_summary.txt"

BATCH_SIZE = 8

DEFECT_CLASS_NAMES = ["cap missing", "damaged plastic", "label missing"]


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class FullImageScorer:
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


# ---------------------------------------------------------------------------
# FAISS builder
# ---------------------------------------------------------------------------

def build_index(img_paths: list[Path]) -> tuple[faiss.Index, tuple]:
    batches = []
    for i in range(0, len(img_paths), BATCH_SIZE):
        batch_imgs = []
        for p in img_paths[i : i + BATCH_SIZE]:
            with Image.open(p) as im:
                batch_imgs.append(im.convert("RGB"))
        feats = extract_patch_features(batch_imgs).cpu().numpy()
        batches.append(feats.reshape(-1, feats.shape[-1]))
        done = min(i + BATCH_SIZE, len(img_paths))
        pct = 100 * done // len(img_paths)
        print(f"  [{done:>3}/{len(img_paths)}] {pct:>3}%  features extracted", end="\r", flush=True)
    patches = np.concatenate(batches).astype("float32")
    idx = faiss.IndexFlatL2(patches.shape[1])
    idx.add(patches)
    print()
    return idx, patches.shape


# ---------------------------------------------------------------------------
# Heatmap saver
# ---------------------------------------------------------------------------

def save_heatmap(img: Image.Image, amap: np.ndarray, out_path: Path,
                 low_thr: float, high_thr: float) -> None:
    rgb = np.array(img.convert("RGB"))
    clip_max = max(2.0 * high_thr, float(amap.max()) * 0.1, 1e-6)
    normed = np.clip(amap / clip_max, 0.0, 1.0)
    colored = cv2.applyColorMap((normed * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = Image.blend(img.convert("RGB"), Image.fromarray(colored_rgb), alpha=0.45)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Phase L8.3 + L8.4  Roboflow v5 Full-Image Pipeline")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    if not SPLIT_MANIFEST.is_file():
        print(f"ERROR: Split manifest not found: {SPLIT_MANIFEST}")
        sys.exit(1)

    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    records  = manifest["records"]   # dict: stem -> record
    print(f"\nLoaded manifest: {len(records)} total images")
    print(f"  Leakage check: {manifest['leakage']}")
    if any(v != 0 for v in manifest["leakage"].values()):
        print("ERROR: Leakage detected in split manifest. Abort.")
        sys.exit(1)
    print("  Zero leakage confirmed.")

    # Categorise records
    def recs(split, normal_only=False, defect_only=False, include_ambiguous=False):
        out = []
        for stem, r in records.items():
            if r["new_split"] != split:
                continue
            if normal_only and not r["is_reliable_normal"]:
                continue
            if defect_only and not r["has_defect"]:
                continue
            if not include_ambiguous and not r["is_reliable_normal"] and not r["has_defect"]:
                continue
            out.append((stem, r))
        return out

    train_normal = recs("train", normal_only=True)
    val_all      = recs("val",   include_ambiguous=True)
    val_binary   = recs("val")
    val_ambig    = [(s, r) for s, r in recs("val", include_ambiguous=True)
                   if not r["is_reliable_normal"] and not r["has_defect"]]
    test_all     = recs("test",  include_ambiguous=True)
    test_binary  = recs("test")
    test_ambig   = [(s, r) for s, r in recs("test", include_ambiguous=True)
                   if not r["is_reliable_normal"] and not r["has_defect"]]

    print(f"\n  Train normals (memory bank)  : {len(train_normal)}")
    print(f"  Val total / binary / ambig   : {len(val_all)} / {len(val_binary)} / {len(val_ambig)}")
    print(f"  Test total / binary / ambig  : {len(test_all)} / {len(test_binary)} / {len(test_ambig)}")

    # ------------------------------------------------------------------ #
    # Phase L8.3 — Build FAISS index
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("Phase L8.3  Build full-image FAISS index")

    # Check for existing index
    if (INDEX_DIR / "patches.faiss").is_file() and (INDEX_DIR / "metadata.json").is_file():
        meta = json.loads((INDEX_DIR / "metadata.json").read_text(encoding="utf-8"))
        print(f"\n  Existing index found: {meta['indexed_images']} images, {meta['indexed_patches']} patches")
        ans = "y"  # auto-reuse to avoid re-running (can be changed)
        print(f"  Using existing index.")
        scorer = FullImageScorer(INDEX_DIR)
        patch_shape = (meta["indexed_patches"], meta["feature_dim"])
        build_time = meta.get("build_time_s", 0)
    else:
        img_paths = []
        for stem, r in train_normal:
            if r["img_path"]:
                img_paths.append(Path(r["img_path"]))
        print(f"\n  Building from {len(img_paths)} normal training images (full 640x640)...")
        print(f"  Estimated time on CPU: {len(img_paths) * 3 // 60}–{len(img_paths) * 5 // 60} min")
        t0 = time.perf_counter()
        idx, patch_shape = build_index(img_paths)
        build_time = time.perf_counter() - t0
        print(f"\n  {patch_shape[0]:,} patches (dim={patch_shape[1]})  build_time={build_time:.1f}s")

        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(idx, str(INDEX_DIR / "patches.faiss"))
        (INDEX_DIR / "metadata.json").write_text(json.dumps({
            "dataset":         "roboflow_bottle_v5 (fullimage)",
            "model_name":      "facebook/dinov2-small",
            "image_size":      IMAGE_SIZE,
            "roi_method":      "full_image",
            "indexed_images":  len(img_paths),
            "indexed_patches": int(patch_shape[0]),
            "feature_dim":     int(patch_shape[1]),
            "build_time_s":    round(build_time, 2),
        }, indent=2), encoding="utf-8")
        print(f"  FAISS saved: {(INDEX_DIR / 'patches.faiss').relative_to(PROJECT_ROOT)}")
        scorer = FullImageScorer(INDEX_DIR)

    # ------------------------------------------------------------------ #
    # Phase L8.4 — Calibrate thresholds on val
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("Phase L8.4a  Score val images and calibrate thresholds")

    t0 = time.perf_counter()
    val_scored = []
    for i, (stem, r) in enumerate(val_binary):
        with Image.open(r["img_path"]) as im:
            img = im.convert("RGB")
        s, amap = scorer.score(img)
        label_int = 1 if r["has_defect"] else 0
        val_scored.append({
            "stem":        stem,
            "binary_label": "defective" if r["has_defect"] else "normal",
            "defect_classes": r["defect_classes"],
            "score":       round(s, 6),
            "label":       label_int,
        })
        done = i + 1
        print(f"  Val [{done:>2}/{len(val_binary)}]  score={s:.4f}  label={'D' if label_int else 'N'}", end="\r", flush=True)

    val_time = time.perf_counter() - t0
    print(f"\n  Val scoring: {val_time:.1f}s  avg {val_time/len(val_binary)*1000:.0f}ms/image")

    val_labels = [r["label"] for r in val_scored]
    val_scores = [r["score"] for r in val_scored]

    if len(set(val_labels)) < 2:
        print("ERROR: Val set is single-class — cannot compute AUROC or calibrate.")
        sys.exit(1)

    val_auroc = float(roc_auc_score(val_labels, val_scores))
    fpr_v, tpr_v, thr_v = roc_curve(val_labels, val_scores)
    j_scores  = tpr_v - fpr_v
    best_idx  = int(np.argmax(j_scores))
    youden_thr = float(thr_v[best_idx])
    band      = max(youden_thr * 0.05, 1e-4)
    low_thr   = max(0.0, youden_thr - band)
    high_thr  = youden_thr + band

    # Score stats on val
    normal_val_scores  = [r["score"] for r in val_scored if r["label"] == 0]
    defect_val_scores  = [r["score"] for r in val_scored if r["label"] == 1]

    print(f"\n  Val AUROC:         {val_auroc:.4f}")
    print(f"  Youden threshold:  {youden_thr:.6f} (TPR={tpr_v[best_idx]:.3f} FPR={fpr_v[best_idx]:.3f})")
    print(f"  Band:              +/-{band:.6f}")
    print(f"  Low threshold:     {low_thr:.6f}")
    print(f"  High threshold:    {high_thr:.6f}")
    print(f"  Val normal scores  mean={np.mean(normal_val_scores):.4f} std={np.std(normal_val_scores):.4f} "
          f"min={min(normal_val_scores):.4f} max={max(normal_val_scores):.4f}")
    print(f"  Val defect scores  mean={np.mean(defect_val_scores):.4f} std={np.std(defect_val_scores):.4f} "
          f"min={min(defect_val_scores):.4f} max={max(defect_val_scores):.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_THRS.write_text(json.dumps({
        "roi_method":          "full_image",
        "low_threshold":       round(low_thr, 6),
        "high_threshold":      round(high_thr, 6),
        "calibration_method":  "youden_j_on_val",
        "youden_threshold":    round(youden_thr, 6),
        "val_auroc":           round(val_auroc, 6),
        "val_normal_count":    len(normal_val_scores),
        "val_defect_count":    len(defect_val_scores),
        "val_ambiguous_count": len(val_ambig),
    }, indent=2), encoding="utf-8")
    print(f"\n  Thresholds saved: {OUT_THRS.relative_to(PROJECT_ROOT)}")

    # ------------------------------------------------------------------ #
    # Evaluate on test set
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("Phase L8.4b  Evaluate on test set")

    t0 = time.perf_counter()
    test_scored = []
    for i, (stem, r) in enumerate(test_binary):
        t_i = time.perf_counter()
        with Image.open(r["img_path"]) as im:
            img = im.convert("RGB")
        s, amap = scorer.score(img)
        decision = decision_for_score(s, low_thr, high_thr)
        test_scored.append({
            "stem":           stem,
            "binary_label":   "defective" if r["has_defect"] else "normal",
            "defect_classes": r["defect_classes"],
            "score":          round(s, 6),
            "decision":       decision,
            "infer_ms":       round((time.perf_counter() - t_i) * 1000, 1),
        })
        done = i + 1
        print(f"  Test [{done:>2}/{len(test_binary)}]  score={s:.4f}  "
              f"label={'D' if r['has_defect'] else 'N'}  dec={decision[:3]}", end="\r", flush=True)

    eval_time = time.perf_counter() - t0
    avg_ms = eval_time / len(test_binary) * 1000 if test_binary else 0
    print(f"\n  Test scoring: {eval_time:.1f}s  avg {avg_ms:.0f}ms/image")

    # Score ambiguous test images separately (not counted in metrics)
    ambig_scored = []
    for stem, r in test_ambig:
        with Image.open(r["img_path"]) as im:
            img = im.convert("RGB")
        s, _ = scorer.score(img)
        ambig_scored.append({"stem": stem, "score": round(s, 6),
                              "decision": decision_for_score(s, low_thr, high_thr)})

    # ------------------------------------------------------------------ #
    # Compute metrics
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("Phase L8.4b  Computing evaluation metrics")

    labels    = [1 if r["binary_label"] == "defective" else 0 for r in test_scored]
    scores_arr = [r["score"] for r in test_scored]
    preds     = [1 if r["decision"] == "defect" else 0 for r in test_scored]
    uncertain_n = sum(1 for r in test_scored if r["decision"] == "uncertain")

    if len(set(labels)) > 1:
        auroc = float(roc_auc_score(labels, scores_arr))
    else:
        auroc = float("nan")

    acc  = float(accuracy_score(labels, preds))
    prec = float(precision_score(labels, preds, zero_division=0))
    rec  = float(recall_score(labels, preds, zero_division=0))
    f1   = float(f1_score(labels, preds, zero_division=0))
    tp   = sum(t == 1 and p == 1 for t, p in zip(labels, preds))
    tn   = sum(t == 0 and p == 0 for t, p in zip(labels, preds))
    fp   = sum(t == 0 and p == 1 for t, p in zip(labels, preds))
    fn   = sum(t == 1 and p == 0 for t, p in zip(labels, preds))

    # Score stats on test
    normal_test_scores = [r["score"] for r in test_scored if r["binary_label"] == "normal"]
    defect_test_scores = [r["score"] for r in test_scored if r["binary_label"] == "defective"]

    print(f"\n  Test images total:    {len(test_all)}")
    print(f"  Binary eval images:   {len(test_binary)}")
    print(f"    Normal:             {len(normal_test_scores)}")
    print(f"    Defective:          {len(defect_test_scores)}")
    print(f"  Ambiguous (excluded): {len(test_ambig)}")
    print(f"  AUROC:                {auroc:.4f}" if not np.isnan(auroc) else "  AUROC: N/A")
    print(f"  Accuracy:             {acc:.4f}")
    print(f"  Precision:            {prec:.4f}")
    print(f"  Recall:               {rec:.4f}")
    print(f"  F1-score:             {f1:.4f}")
    print(f"  Uncertain:            {uncertain_n}/{len(test_binary)}")
    print(f"  Confusion:            TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"  Avg infer time:       {avg_ms:.0f}ms/image")
    print(f"\n  Test normal scores  mean={np.mean(normal_test_scores):.4f} "
          f"min={min(normal_test_scores):.4f} max={max(normal_test_scores):.4f}")
    print(f"  Test defect scores  mean={np.mean(defect_test_scores):.4f} "
          f"min={min(defect_test_scores):.4f} max={max(defect_test_scores):.4f}")

    # Per-defect breakdown
    print(f"\n  Per-defect detection rates (test):")
    normal_items  = [r for r in test_scored if r["binary_label"] == "normal"]
    per_defect = {}
    for dc in DEFECT_CLASS_NAMES:
        dc_items = [r for r in test_scored if dc in r["defect_classes"]]
        if not dc_items:
            per_defect[dc] = None
            continue
        dc_labels = [1] * len(dc_items)
        dc_preds  = [1 if r["decision"] == "defect" else 0 for r in dc_items]
        detected  = sum(dc_preds)
        unc_dc    = sum(1 for r in dc_items if r["decision"] == "uncertain")
        dc_scores = [r["score"] for r in dc_items]
        # AUROC of this defect class vs all normals
        paired_scores = [r["score"] for r in normal_items] + dc_scores
        paired_labels = [0] * len(normal_items) + [1] * len(dc_items)
        try:
            dc_auroc = roc_auc_score(paired_labels, paired_scores) if len(set(paired_labels)) > 1 else float("nan")
        except Exception:
            dc_auroc = float("nan")
        per_defect[dc] = {
            "n": len(dc_items),
            "detected": detected,
            "uncertain": unc_dc,
            "missed": len(dc_items) - detected - unc_dc,
            "detection_rate": round(detected / len(dc_items), 4) if dc_items else 0,
            "auroc_vs_normal": round(dc_auroc, 4),
            "mean_score": round(np.mean(dc_scores), 4),
        }
        dc_auroc_str = f"{dc_auroc:.4f}" if not np.isnan(dc_auroc) else "  N/A"
        print(f"    {dc:<22}  n={len(dc_items):>2}  "
              f"detected={detected}/{len(dc_items)}  "
              f"uncertain={unc_dc}  "
              f"auroc={dc_auroc_str}  "
              f"mean_score={np.mean(dc_scores):.4f}")

    # ------------------------------------------------------------------ #
    # Heatmaps
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("Phase L8.4c  Generating representative heatmaps")

    # Lowest-scoring normals from test_scored (most confidently normal)
    normal_scored = [(r["score"], r["stem"], r) for r in test_scored if r["binary_label"] == "normal"]
    normal_scored.sort()

    # Highest-scoring defect per class from test_scored
    defect_examples = {}
    for dc in DEFECT_CLASS_NAMES:
        candidates = [(r["score"], r["stem"], r) for r in test_scored if dc in r["defect_classes"]]
        if candidates:
            candidates.sort(reverse=True)
            defect_examples[dc] = candidates[0]  # highest score

    heatmap_records = []
    # 3 normal examples
    for score, stem, sr in normal_scored[:3]:
        orig = records[stem]
        with Image.open(orig["img_path"]) as im:
            img = im.convert("RGB")
        _, amap = scorer.score(img)
        fname = f"normal_{stem[:30]}_score{score:.3f}.png"
        out = HEATMAP_DIR / "normal" / fname
        save_heatmap(img, amap, out, low_thr, high_thr)
        heatmap_records.append({"type": "normal", "stem": stem, "score": score, "file": str(out)})
        print(f"  Saved: heatmaps/normal/{fname}")

    # 1 defect example per class
    for dc, (score, stem, sr) in defect_examples.items():
        orig = records[stem]
        with Image.open(orig["img_path"]) as im:
            img = im.convert("RGB")
        _, amap = scorer.score(img)
        dc_slug = dc.replace(" ", "_")
        fname = f"defect_{dc_slug}_{stem[:25]}_score{score:.3f}.png"
        out = HEATMAP_DIR / "defect" / fname
        save_heatmap(img, amap, out, low_thr, high_thr)
        heatmap_records.append({"type": dc, "stem": stem, "score": score, "file": str(out)})
        print(f"  Saved: heatmaps/defect/{fname}")

    # ------------------------------------------------------------------ #
    # Save full report
    # ------------------------------------------------------------------ #
    print(f"\n{'='*70}")
    print("Saving report...")

    report = {
        "pipeline":           "v5_fullimage",
        "roi_method":         "full_image",
        "device":             str(DEVICE),
        "split_manifest":     str(SPLIT_MANIFEST),
        "index": {
            "images":         int(patch_shape[0] // 256),
            "patches":        int(patch_shape[0]),
            "feature_dim":    int(patch_shape[1]),
            "build_time_s":   round(build_time, 2),
        },
        "thresholds": {
            "low":            round(low_thr, 6),
            "high":           round(high_thr, 6),
            "youden":         round(youden_thr, 6),
            "val_auroc":      round(val_auroc, 6),
        },
        "val_set": {
            "total":          len(val_all),
            "binary":         len(val_binary),
            "ambiguous":      len(val_ambig),
            "normal_count":   len(normal_val_scores),
            "defect_count":   len(defect_val_scores),
        },
        "test_set": {
            "total":          len(test_all),
            "binary":         len(test_binary),
            "ambiguous":      len(test_ambig),
            "normal_count":   len(normal_test_scores),
            "defect_count":   len(defect_test_scores),
        },
        "metrics": {
            "auroc":          round(auroc, 6) if not np.isnan(auroc) else None,
            "accuracy":       round(acc, 6),
            "precision":      round(prec, 6),
            "recall":         round(rec, 6),
            "f1_score":       round(f1, 6),
            "uncertain_count":uncertain_n,
            "uncertain_pct":  round(100 * uncertain_n / len(test_binary), 1),
            "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
            "avg_infer_ms":   round(avg_ms, 1),
        },
        "per_defect":        per_defect,
        "score_stats": {
            "normal_mean":    round(np.mean(normal_test_scores), 4),
            "normal_std":     round(np.std(normal_test_scores), 4),
            "defect_mean":    round(np.mean(defect_test_scores), 4),
            "defect_std":     round(np.std(defect_test_scores), 4),
            "normal_min":     round(min(normal_test_scores), 4),
            "normal_max":     round(max(normal_test_scores), 4),
            "defect_min":     round(min(defect_test_scores), 4),
            "defect_max":     round(max(defect_test_scores), 4),
        },
        "heatmaps":           heatmap_records,
        "ambiguous_test":     ambig_scored,
        "per_image_test":     test_scored,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  Report: {OUT_REPORT.relative_to(PROJECT_ROOT)}")

    auroc_str = f"{auroc:.4f}" if not np.isnan(auroc) else "N/A"
    summary_lines = [
        "=" * 70,
        "GeN AI PRO  Phase L8.3+L8.4 — Roboflow v5 Full-Image Pipeline",
        "=" * 70,
        f"Dataset:    Roboflow v5 water bottles  (clean group-based split)",
        f"Pipeline:   Full image + DINOv2-small + FAISS  (no ROI crop)",
        f"Device:     {DEVICE}",
        "",
        "FAISS INDEX",
        f"  Normal training images indexed : {patch_shape[0] // 256}",
        f"  Patch vectors                  : {patch_shape[0]:,}  (dim={patch_shape[1]})",
        f"  Build time                     : {build_time:.1f}s",
        "",
        "SPLIT INTEGRITY",
        f"  Val/train source-group overlap : 0 (zero leakage)",
        f"  Test/train source-group overlap: 0 (zero leakage)",
        f"  Val/test source-group overlap  : 0 (zero leakage)",
        "",
        "THRESHOLDS  (Youden's J on val set)",
        f"  Low  threshold: {low_thr:.6f}",
        f"  High threshold: {high_thr:.6f}",
        f"  Val AUROC     : {val_auroc:.4f}",
        "",
        "TEST EVALUATION",
        f"  Test images total             : {len(test_all)}",
        f"  Binary evaluation images      : {len(test_binary)}  (normal={len(normal_test_scores)}, defect={len(defect_test_scores)})",
        f"  Ambiguous excluded            : {len(test_ambig)}",
        f"  AUROC                         : {auroc_str}",
        f"  Accuracy                      : {acc:.4f}",
        f"  Precision                     : {prec:.4f}",
        f"  Recall                        : {rec:.4f}",
        f"  F1-score                      : {f1:.4f}",
        f"  Uncertain                     : {uncertain_n}/{len(test_binary)}  ({100*uncertain_n//max(len(test_binary),1)}%)",
        f"  Confusion matrix              : TP={tp}  TN={tn}  FP={fp}  FN={fn}",
        f"  Avg inference time            : {avg_ms:.0f}ms/image ({DEVICE})",
        "",
        "SCORE STATISTICS",
        f"  Normal  mean={np.mean(normal_test_scores):.4f} std={np.std(normal_test_scores):.4f} "
            f"[{min(normal_test_scores):.4f}, {max(normal_test_scores):.4f}]",
        f"  Defect  mean={np.mean(defect_test_scores):.4f} std={np.std(defect_test_scores):.4f} "
            f"[{min(defect_test_scores):.4f}, {max(defect_test_scores):.4f}]",
        "",
        "PER-DEFECT DETECTION (test)",
    ]
    for dc, stats in per_defect.items():
        if stats:
            summary_lines.append(
                f"  {dc:<22}  n={stats['n']:>2}  detected={stats['detected']}/{stats['n']}  "
                f"uncertain={stats['uncertain']}  AUROC={stats['auroc_vs_normal']:.4f}"
            )
    summary_lines += [
        "",
        "NOTE: Water level detection is NOT claimed — no such annotations in dataset.",
        "      Ambiguous images excluded from all binary evaluation metrics.",
        "=" * 70,
    ]
    summary = "\n".join(summary_lines)
    OUT_SUMMARY.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nPhase L8.3+L8.4 complete.")


if __name__ == "__main__":
    main()
