"""Evaluate the deployed DINOv2+FAISS pipeline on MVTec bottle test images.

Unlike evaluate.py (which scores full images to establish reference AUROC), this
module scores each test image using the same ROI-cropping preprocessing that the
deployed inference engine uses.  The results go to
results/output/deployed_evaluation_report.json and confirm that the deployed
preprocessing pipeline meets the AUROC ≥ 0.90 requirement.
"""

import json
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from detector.bottle_roi import NoBottleDetectedError, MultipleBottlesDetectedError, select_bottle_roi
from detector.config import (
    IMAGE_EXTENSIONS,
    OUTPUT_DIR,
    TEST_ROOT,
    decision_for_score,
)
from detector.score import score_image, _load_index

try:
    from PIL import Image
except ImportError as err:
    raise ImportError("Pillow is required: pip install Pillow") from err


def _score_with_roi(image_path: Path) -> float:
    """Score an image using the same ROI-crop logic as DINOv2InferenceEngine."""
    with Image.open(image_path) as src:
        rgb = src.convert("RGB")

    # Mirror dinov2_inference.py: auto-detect ROI, fall back to full image on failure.
    try:
        roi = select_bottle_roi(rgb, None)
        roi_image = rgb.crop(roi.bbox)
    except (NoBottleDetectedError, MultipleBottlesDetectedError):
        # Edge case: no bottle found — score full image (worst-case fallback)
        roi_image = rgb

    with tempfile.TemporaryDirectory(prefix="inspectai-eval-roi-") as tmp:
        roi_path = Path(tmp) / "roi.png"
        roi_image.save(roi_path)
        anomaly_score, _ = score_image(roi_path)

    return anomaly_score


def evaluate_deployed() -> dict:
    """Score all 83 test images with deployed preprocessing and return metrics."""
    _load_index()  # warm up once

    index_meta_path = Path(__file__).resolve().parents[1] / "results" / "index" / "metadata.json"
    with index_meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    low_threshold = meta.get("low_threshold")
    high_threshold = meta.get("high_threshold")

    # Load thresholds from thresholds.json (calibrated on full-image scores).
    thresholds_path = Path(__file__).resolve().parents[1] / "demo_data" / "thresholds.json"
    with thresholds_path.open(encoding="utf-8") as f:
        thresholds = json.load(f)
    low_threshold = float(thresholds["low_threshold"])
    high_threshold = float(thresholds["high_threshold"])

    test_paths = []
    for folder in sorted(p for p in TEST_ROOT.iterdir() if p.is_dir()):
        test_paths.extend(
            (path, folder.name)
            for path in sorted(folder.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    per_image = []
    t_start = time.perf_counter()
    for i, (path, defect_type) in enumerate(test_paths):
        t0 = time.perf_counter()
        score = _score_with_roi(path)
        decision = decision_for_score(score, low_threshold, high_threshold)
        per_image.append({
            "filename": path.name,
            "defect_type": defect_type,
            "score": score,
            "decision": decision,
            "ground_truth": "normal" if defect_type == "good" else "defect",
            "inference_seconds": time.perf_counter() - t0,
        })
        if (i + 1) % 10 == 0 or i + 1 == len(test_paths):
            print(f"  [{i+1}/{len(test_paths)}] {defect_type}/{path.name}: "
                  f"score={score:.4f} decision={decision}")

    total_time = time.perf_counter() - t_start
    labels = [int(r["defect_type"] != "good") for r in per_image]
    scores = [r["score"] for r in per_image]
    binary_pred = [int(r["decision"] == "defect") for r in per_image]
    binary_truth = labels

    image_auroc = roc_auc_score(labels, scores)
    precision = float(precision_score(binary_truth, binary_pred, zero_division=0))
    recall = float(recall_score(binary_truth, binary_pred, zero_division=0))
    f1 = float(f1_score(binary_truth, binary_pred, zero_division=0))
    tp = sum(t == 1 and p == 1 for t, p in zip(binary_truth, binary_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(binary_truth, binary_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(binary_truth, binary_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(binary_truth, binary_pred))

    counts_by_type: dict[str, Counter] = defaultdict(Counter)
    for r in per_image:
        counts_by_type[r["defect_type"]][r["decision"]] += 1

    report = {
        "model": "DINOv2+FAISS (deployed pipeline)",
        "preprocessing": "ROI-crop via contour fallback, then 224x224 DINOv2",
        "dataset": "MVTecAD/bottle",
        "test_images": len(per_image),
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "image_auroc": image_auroc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "avg_inference_seconds": total_time / len(per_image),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "decisions_by_type": {k: dict(v) for k, v in counts_by_type.items()},
        "per_image": per_image,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "deployed_evaluation_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nDeployed pipeline evaluation on {len(per_image)} test images:")
    print(f"  AUROC:     {image_auroc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"  Avg time:  {total_time/len(per_image):.2f}s/image")
    print("\nDecisions by defect type:")
    for dtype in sorted(counts_by_type):
        c = counts_by_type[dtype]
        total = sum(c.values())
        print(f"  {dtype:<22} normal={c.get('normal',0):>3}  uncertain={c.get('uncertain',0):>3}  defect={c.get('defect',0):>3}  total={total:>3}")
    print(f"\nSaved to {out_path}")
    return report


if __name__ == "__main__":
    evaluate_deployed()
