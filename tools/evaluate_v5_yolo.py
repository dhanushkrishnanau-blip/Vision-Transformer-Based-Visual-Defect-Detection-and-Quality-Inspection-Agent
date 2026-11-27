#!/usr/bin/env python3
"""Phase L9.3 — Evaluate best.pt on the untouched test set.

Runs YOLO validation on the clean test split, then per-class breakdown
including cap missing / damaged plastic / label missing defect detection rates.

Run from CUDA env:
    E:\\GenAI-CUDA-Test\\Scripts\\python.exe tools\\evaluate_v5_yolo.py
"""

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

BEST_PT    = PROJECT_ROOT / "results" / "yolo_v5" / "yolov8n_clean" / "weights" / "best.pt"
DATA_YAML  = PROJECT_ROOT / "data" / "roboflow_bottle_v5_clean" / "data.yaml"
OUT_DIR    = PROJECT_ROOT / "results" / "yolo_v5"
REPORT_OUT = OUT_DIR / "yolov8n_test_evaluation.json"
SUMMARY_OUT = OUT_DIR / "yolov8n_test_evaluation_summary.txt"

CLASS_NAMES = ["bottle", "cap", "cap missing", "damaged plastic", "label", "label missing"]
DEFECT_CLASSES = ["cap missing", "damaged plastic", "label missing"]

try:
    import torch
    from ultralytics import YOLO
except ImportError as e:
    print(f"ERROR: {e}")
    sys.exit(1)


def main():
    print("=" * 65)
    print("Phase L9.3  YOLOv8n Test Evaluation  Roboflow v5 clean split")
    print("=" * 65)

    if not BEST_PT.is_file():
        print(f"ERROR: best.pt not found: {BEST_PT}")
        sys.exit(1)

    print(f"\n  Model:     {BEST_PT.relative_to(PROJECT_ROOT)}")
    print(f"  Test data: {DATA_YAML.relative_to(PROJECT_ROOT)} [split=test]")
    print(f"  Device:    {'cuda' if torch.cuda.is_available() else 'cpu'}")

    model = YOLO(str(BEST_PT))

    # --- Full validation on test split ---
    t0 = time.perf_counter()
    val_results = model.val(
        data   = str(DATA_YAML),
        split  = "test",
        imgsz  = 640,
        batch  = 8,
        device = 0 if torch.cuda.is_available() else "cpu",
        workers = 0,
        verbose = True,
        save_json = True,
        project = str(OUT_DIR),
        name    = "yolov8n_test_eval",
        exist_ok = True,
    )
    eval_time = time.perf_counter() - t0

    # Extract per-class metrics from YOLO results
    # val_results.box.maps  — per-class mAP50-95
    # val_results.box.p     — per-class precision
    # val_results.box.r     — per-class recall
    # val_results.box.ap50  — per-class AP@0.5

    nc = len(CLASS_NAMES)
    per_class = {}
    for i, cname in enumerate(CLASS_NAMES):
        try:
            per_class[cname] = {
                "precision":   round(float(val_results.box.p[i]),  4),
                "recall":      round(float(val_results.box.r[i]),   4),
                "ap50":        round(float(val_results.box.ap50[i]), 4),
                "ap50_95":     round(float(val_results.box.maps[i]), 4),
            }
        except (IndexError, AttributeError):
            per_class[cname] = None

    # Overall metrics
    mp    = float(val_results.box.mp)   # mean precision
    mr    = float(val_results.box.mr)   # mean recall
    map50 = float(val_results.box.map50)
    map   = float(val_results.box.map)  # mAP50-95

    # Inference speed
    speed = val_results.speed  # dict: preprocess, inference, postprocess ms

    print(f"\n{'='*65}")
    print(f"OVERALL RESULTS (test split, 74 images)")
    print(f"  mAP50:         {map50:.4f}")
    print(f"  mAP50-95:      {map:.4f}")
    print(f"  Mean Precision:{mp:.4f}")
    print(f"  Mean Recall:   {mr:.4f}")
    print(f"  Inference:     {speed.get('inference', 0):.1f}ms/image")
    print(f"  Total eval time: {eval_time:.1f}s")

    print(f"\n{'Per-Class Results':^65}")
    print(f"  {'Class':<22} {'P':>6} {'R':>6} {'AP50':>7} {'AP50-95':>8}")
    for cname, m in per_class.items():
        if m:
            flag = " [DEFECT]" if cname in DEFECT_CLASSES else ""
            print(f"  {cname:<22} {m['precision']:>6.3f} {m['recall']:>6.3f} "
                  f"{m['ap50']:>7.3f} {m['ap50_95']:>8.3f}{flag}")

    # Build report
    report = {
        "model":     str(BEST_PT),
        "data":      str(DATA_YAML),
        "split":     "test",
        "n_images":  74,
        "metrics": {
            "mAP50":          round(map50, 6),
            "mAP50_95":       round(map, 6),
            "mean_precision": round(mp, 6),
            "mean_recall":    round(mr, 6),
        },
        "speed_ms": {k: round(v, 2) for k, v in speed.items()},
        "per_class": per_class,
        "defect_summary": {
            cname: per_class.get(cname)
            for cname in DEFECT_CLASSES
        },
        "eval_time_s": round(eval_time, 2),
    }

    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  Report: {REPORT_OUT.relative_to(PROJECT_ROOT)}")

    # Write summary
    summary = [
        "=" * 65,
        "GeN AI PRO  Phase L9.3 — YOLOv8n Test Evaluation",
        "=" * 65,
        f"Model:   yolov8n fine-tuned on Roboflow v5 (clean split, 50 epochs)",
        f"Test set: 74 images (group-based split, zero leakage)",
        "",
        "OVERALL",
        f"  mAP50:          {map50:.4f}",
        f"  mAP50-95:       {map:.4f}",
        f"  Mean Precision: {mp:.4f}",
        f"  Mean Recall:    {mr:.4f}",
        f"  Inference time: {speed.get('inference', 0):.1f}ms/image",
        "",
        "PER-CLASS",
        f"  {'Class':<22} {'P':>6} {'R':>6} {'AP50':>7} {'AP50-95':>8}",
    ]
    for cname, m in per_class.items():
        if m:
            flag = " <-- DEFECT" if cname in DEFECT_CLASSES else ""
            summary.append(f"  {cname:<22} {m['precision']:>6.3f} {m['recall']:>6.3f} "
                            f"{m['ap50']:>7.3f} {m['ap50_95']:>8.3f}{flag}")
    summary += [
        "",
        "NOTE: Water level detection is NOT claimed — no such annotations.",
        "=" * 65,
    ]
    SUMMARY_OUT.write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nPhase L9.3 complete.")


if __name__ == "__main__":
    main()
