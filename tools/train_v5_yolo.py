#!/usr/bin/env python3
"""Phase L9.2 — Fine-tune YOLOv8n on clean Roboflow v5 dataset.

Uses the leakage-free group-based split.
Saves training artifacts to results/yolo_v5/yolov8n_clean/

Run from CUDA env:
    E:\\GenAI-CUDA-Test\\Scripts\\python.exe tools\\train_v5_yolo.py
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_YAML  = PROJECT_ROOT / "data" / "roboflow_bottle_v5_clean" / "data.yaml"
OUT_DIR    = PROJECT_ROOT / "results" / "yolo_v5"

try:
    import torch
    from ultralytics import YOLO
except ImportError as e:
    print(f"ERROR: {e}")
    print("Run with: E:\\GenAI-CUDA-Test\\Scripts\\python.exe tools\\train_v5_yolo.py")
    sys.exit(1)

def main():
    print("=" * 60)
    print("Phase L9.2  YOLOv8n Fine-Tune  Roboflow v5 clean split")
    print(f"CUDA: {torch.cuda.is_available()}  "
          f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)

    if not DATA_YAML.is_file():
        print(f"ERROR: data.yaml not found: {DATA_YAML}")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"\n  data: {DATA_YAML}")
    print(f"  model: yolov8n.pt (pretrained COCO)")
    print(f"  imgsz: 640  batch: 8  epochs: 50  patience: 20")
    print(f"  device: {device}")
    print(f"  save_dir: {OUT_DIR}/yolov8n_clean\n")

    model = YOLO("yolov8n.pt")

    t0 = time.perf_counter()
    results = model.train(
        data       = str(DATA_YAML),
        epochs     = 50,
        imgsz      = 640,
        batch      = 8,
        patience   = 20,
        device     = device,
        project    = str(OUT_DIR),
        name       = "yolov8n_clean",
        exist_ok   = False,
        verbose    = True,
        # Augmentation
        mosaic     = 1.0,
        close_mosaic = 10,
        # Optimizer
        optimizer  = "AdamW",
        lr0        = 0.001,
        lrf        = 0.01,
        # Reproducibility
        seed       = 42,
        # Dataloader — workers=0 avoids WinError 1455 (CUDA DLL page-file issue on Windows)
        workers    = 0,
        # Save
        save       = True,
        save_period = -1,
    )
    elapsed = time.perf_counter() - t0
    print(f"\nTraining complete in {elapsed/60:.1f} min")
    print(f"Best model: {OUT_DIR}/yolov8n_clean/weights/best.pt")

if __name__ == "__main__":
    main()
