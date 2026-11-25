#!/usr/bin/env python3
"""Phase L4 — Build DINOv2+FAISS memory bank from Roboflow normal training crops.

Reuses the existing DINOv2-small feature extractor.  Builds a separate
FAISS index that is completely independent of the MVTec index.

Usage:
    .venv\\Scripts\\python.exe tools\\build_roboflow_faiss.py
"""

import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from detector.features import extract_patch_features, DEVICE  # reuse existing
from detector.config import IMAGE_SIZE, MODEL_NAME

MANIFEST = PROJECT_ROOT / "data" / "roboflow_bottle" / "dataset_manifest.json"
INDEX_DIR = PROJECT_ROOT / "results" / "roboflow_bottle" / "index"
BATCH_SIZE = 8


def main():
    if not MANIFEST.is_file():
        print("ERROR: Run prepare_roboflow_dataset.py first.", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = manifest["records"]

    # Only normal training images go into the memory bank
    train_normal = [r for r in records if r["split"] == "train" and r["binary_label"] == "normal"]
    if not train_normal:
        print("ERROR: No normal training crops found in manifest.", file=sys.stderr)
        sys.exit(1)

    print(f"Device: {DEVICE}")
    print(f"Building FAISS index from {len(train_normal)} normal training crops")
    print(f"DINOv2 model: {MODEL_NAME}  (image_size={IMAGE_SIZE})")
    print()

    crop_paths = [Path(r["crop_path"]) for r in train_normal]
    # Verify all crops exist
    missing = [p for p in crop_paths if not p.is_file()]
    if missing:
        print(f"ERROR: {len(missing)} crop files missing.  Run prepare_roboflow_dataset.py first.")
        sys.exit(1)

    t_start = time.perf_counter()
    feature_batches = []
    for i in range(0, len(crop_paths), BATCH_SIZE):
        batch_paths = crop_paths[i : i + BATCH_SIZE]
        batch_imgs = []
        for p in batch_paths:
            with Image.open(p) as im:
                batch_imgs.append(im.convert("RGB"))
        features = extract_patch_features(batch_imgs).cpu().numpy()
        # features: [B, patches, dim]
        feature_batches.append(features.reshape(-1, features.shape[-1]))
        done = min(i + BATCH_SIZE, len(crop_paths))
        elapsed = time.perf_counter() - t_start
        print(f"  [{done:>3}/{len(crop_paths)}]  {elapsed:.1f}s", end="\r", flush=True)

    print()
    patches = np.concatenate(feature_batches).astype("float32")
    dim = patches.shape[1]
    print(f"Extracted {len(patches):,} patch vectors  (dim={dim})")

    index = faiss.IndexFlatL2(dim)
    index.add(patches)
    print(f"FAISS index built: {index.ntotal:,} vectors")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "patches.faiss"))

    metadata = {
        "dataset":         "roboflow_bottle",
        "model_name":      MODEL_NAME,
        "image_size":      IMAGE_SIZE,
        "normal_class":    manifest["normal_class"],
        "normal_class_id": manifest["normal_class_id"],
        "indexed_images":  len(train_normal),
        "indexed_patches": int(patches.shape[0]),
        "feature_dim":     int(dim),
        "build_time_s":    round(time.perf_counter() - t_start, 2),
        "index_path":      str(INDEX_DIR / "patches.faiss"),
        "source_crops": [r["crop_path"] for r in train_normal],
    }
    (INDEX_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nIndex saved → {(INDEX_DIR / 'patches.faiss').relative_to(PROJECT_ROOT)}")
    print(f"Metadata   → {(INDEX_DIR / 'metadata.json').relative_to(PROJECT_ROOT)}")
    total_time = time.perf_counter() - t_start
    print(f"Total build time: {total_time:.1f}s")
    print("\nPhase L4 complete.")


if __name__ == "__main__":
    main()
