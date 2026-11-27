#!/usr/bin/env python3
"""Phase L9.1 — Prepare clean YOLO dataset from group-based split manifest.

Copies images and labels into YOLO-compatible directory structure:
  data/roboflow_bottle_v5_clean/{train,val,test}/{images,labels}/

Uses the leakage-free split from results/roboflow_bottle_v5_split.json.
Includes all 6 classes (bottle, cap, cap missing, damaged plastic, label, label missing).

Run from .venv:
    .venv\\Scripts\\python.exe tools\\prepare_v5_clean_dataset.py
"""

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST     = PROJECT_ROOT / "results" / "roboflow_bottle_v5_split.json"
OUT_ROOT     = PROJECT_ROOT / "data" / "roboflow_bottle_v5_clean"

SPLITS = ("train", "val", "test")

CLASS_NAMES = ["bottle", "cap", "cap missing", "damaged plastic", "label", "label missing"]


def main():
    print("=" * 60)
    print("Phase L9.1  Prepare clean YOLO dataset")
    print("=" * 60)

    if not MANIFEST.is_file():
        print(f"ERROR: manifest not found: {MANIFEST}")
        sys.exit(1)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records  = manifest["records"]
    leakage  = manifest["leakage"]

    if any(v != 0 for v in leakage.values()):
        print(f"ERROR: leakage detected in manifest: {leakage}")
        sys.exit(1)

    # Create directories
    for split in SPLITS:
        (OUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    counts = {s: {"images": 0, "labels": 0} for s in SPLITS}
    skipped = 0

    for stem, r in records.items():
        split = r["new_split"]
        if split not in SPLITS:
            continue

        img_src = Path(r["img_path"]) if r.get("img_path") else None
        lbl_src = Path(r["label_path"]) if r.get("label_path") else None

        if not img_src or not img_src.is_file():
            skipped += 1
            continue

        img_dst = OUT_ROOT / split / "images" / img_src.name
        if not img_dst.exists():
            shutil.copy2(img_src, img_dst)
        counts[split]["images"] += 1

        if lbl_src and lbl_src.is_file():
            lbl_dst = OUT_ROOT / split / "labels" / lbl_src.name
            if not lbl_dst.exists():
                shutil.copy2(lbl_src, lbl_dst)
            counts[split]["labels"] += 1

    for split in SPLITS:
        print(f"  {split:<8} images={counts[split]['images']:>4}  "
              f"labels={counts[split]['labels']:>4}")
    if skipped:
        print(f"  Skipped (missing source): {skipped}")

    # Write data.yaml
    yaml_path = OUT_ROOT / "data.yaml"
    yaml_path.write_text(
        f"train: {(OUT_ROOT / 'train' / 'images').as_posix()}\n"
        f"val:   {(OUT_ROOT / 'val'   / 'images').as_posix()}\n"
        f"test:  {(OUT_ROOT / 'test'  / 'images').as_posix()}\n"
        f"\nnc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n",
        encoding="utf-8",
    )
    print(f"\n  data.yaml written: {yaml_path.relative_to(PROJECT_ROOT)}")
    print(f"  Total leakage: {leakage}")
    print("\nPhase L9.1 complete.")

    # Print final counts for verification
    total_train = counts["train"]["images"]
    total_val   = counts["val"]["images"]
    total_test  = counts["test"]["images"]
    print(f"\n  Train: {total_train}  Val: {total_val}  Test: {total_test}  "
          f"Total: {total_train + total_val + total_test}")


if __name__ == "__main__":
    main()
