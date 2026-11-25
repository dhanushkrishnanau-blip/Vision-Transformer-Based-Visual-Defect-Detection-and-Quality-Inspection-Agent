#!/usr/bin/env python3
"""Phase L3 — Roboflow Water Bottle Defects: extract, validate, crop.

Extracts the ZIP, validates images and YOLO annotations, checks for
duplicates and cross-split data leakage, crops bottle ROIs, and writes
a dataset manifest.

Usage:
    .venv\\Scripts\\python.exe tools\\prepare_roboflow_dataset.py
"""

import hashlib
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ZIP_PATH = Path(r"E:\bottle\Water Bottle Defects.v1-roboflow-instant-1--eval-.yolov8.zip")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DEST_ROOT = PROJECT_ROOT / "data" / "roboflow_bottle"
RAW_DIR   = DEST_ROOT / "raw"
CROPS_DIR = DEST_ROOT / "crops"
MANIFEST  = DEST_ROOT / "dataset_manifest.json"

NEAR_DUP_HIST_THRESHOLD = 0.985   # histogram correlation

# YOLO class 0 = Good → normal; classes 1,2,3 → defective
NORMAL_CLASS_ID = 0
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}

PADDING = 0.05   # fractional bbox padding when cropping ROI


# ------------------------------------------------------------------ #

def _parse_data_yaml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    result = {"names": [], "nc": 0, "train": "", "val": "", "test": ""}
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
        result.update({
            "names": data.get("names", []),
            "nc":    int(data.get("nc", 0)),
            "train": str(data.get("train", "")),
            "val":   str(data.get("val", data.get("valid", ""))),
            "test":  str(data.get("test", "")),
        })
    except ImportError:
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("nc:"):
                result["nc"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("names:"):
                raw = line.split(":", 1)[1].strip()
                if raw.startswith("["):
                    result["names"] = [n.strip().strip("'\"") for n in raw.strip("[]").split(",")]
            elif line.startswith("train:"):
                result["train"] = line.split(":", 1)[1].strip()
            elif line.startswith("val:"):
                result["val"] = line.split(":", 1)[1].strip()
            elif line.startswith("test:"):
                result["test"] = line.split(":", 1)[1].strip()
    return result


def _image_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _image_hist(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h = cv2.calcHist([img], [0], None, [64], [0, 256])
    cv2.normalize(h, h)
    return h


def _crop_roi(img: Image.Image, cx: float, cy: float, bw: float, bh: float) -> Image.Image:
    W, H = img.size
    bw_p = min(bw * (1 + PADDING), 1.0)
    bh_p = min(bh * (1 + PADDING), 1.0)
    x1 = max(0, int((cx - bw_p / 2) * W))
    y1 = max(0, int((cy - bh_p / 2) * H))
    x2 = min(W, int((cx + bw_p / 2) * W))
    y2 = min(H, int((cy + bh_p / 2) * H))
    if x2 > x1 and y2 > y1:
        return img.crop((x1, y1, x2, y2))
    return img   # fallback: full image


def _parse_labels(label_path: Path) -> list[dict]:
    rows = []
    if not label_path.exists():
        return rows
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cid, cx, cy, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            rows.append({"class_id": cid, "cx": cx, "cy": cy, "bw": bw, "bh": bh})
    return rows


# ------------------------------------------------------------------ #

def main():
    # 1. Extract ZIP
    if not ZIP_PATH.is_file():
        print(f"ERROR: ZIP not found at {ZIP_PATH}", file=sys.stderr)
        sys.exit(1)

    print(f"Extracting ZIP → {RAW_DIR}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = zf.namelist()
        print(f"  ZIP contains {len(members)} entries")
        zf.extractall(RAW_DIR)
    print("  Extraction complete.")

    # 2. Locate data.yaml
    yaml_candidates = list(RAW_DIR.rglob("data.yaml"))
    if not yaml_candidates:
        print("ERROR: data.yaml not found in extracted dataset.", file=sys.stderr)
        sys.exit(1)
    yaml_path = yaml_candidates[0]
    dataset_root = yaml_path.parent
    print(f"\ndata.yaml: {yaml_path.relative_to(PROJECT_ROOT)}")

    cfg = _parse_data_yaml(yaml_path)
    print(f"  nc = {cfg['nc']}")
    print(f"  names = {cfg['names']}")
    print(f"  train = {cfg['train']}")
    print(f"  val   = {cfg['val']}")
    print(f"  test  = {cfg['test']}")

    # 3. Discover split directories
    splits: dict[str, dict] = {}  # split_key → {images_dir, labels_dir}
    raw_split_dirs = {}
    for raw_key, canonical in SPLIT_MAP.items():
        img_dir = dataset_root / raw_key / "images"
        lbl_dir = dataset_root / raw_key / "labels"
        if not img_dir.is_dir():
            # Sometimes the zip root IS the split (Roboflow quirk)
            img_dir = RAW_DIR / raw_key / "images"
            lbl_dir = RAW_DIR / raw_key / "labels"
        if img_dir.is_dir():
            splits[canonical] = {"images": img_dir, "labels": lbl_dir}
            raw_split_dirs[raw_key] = img_dir

    if not splits:
        print("ERROR: No train/valid/test image directories found.", file=sys.stderr)
        sys.exit(1)

    # 4. Collect and validate all images
    print("\n--- Image & Annotation Validation ---")
    all_records = []  # list of dicts with per-image info
    validation_issues = []
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for split_key, dirs in splits.items():
        img_dir = dirs["images"]
        lbl_dir = dirs["labels"]
        img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in image_exts)
        print(f"  {split_key}: {len(img_paths)} images in {img_dir.relative_to(PROJECT_ROOT)}")

        for img_path in img_paths:
            rec = {
                "split": split_key,
                "filename": img_path.name,
                "image_path": str(img_path),
                "valid": True,
                "issues": [],
                "annotations": [],
                "md5": None,
                "width": None,
                "height": None,
            }

            # Validate image
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    rec["width"], rec["height"] = im.size
            except (UnidentifiedImageError, OSError) as e:
                rec["valid"] = False
                rec["issues"].append(f"corrupt_image: {e}")
                validation_issues.append((img_path.name, str(e)))

            # Parse annotations
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            annotations = _parse_labels(lbl_path)
            if not annotations:
                rec["issues"].append("no_annotation")
                validation_issues.append((img_path.name, "no annotation file"))
            else:
                for ann in annotations:
                    # Validate bbox values
                    if not (0 <= ann["cx"] <= 1 and 0 <= ann["cy"] <= 1 and
                            0 < ann["bw"] <= 1 and 0 < ann["bh"] <= 1):
                        rec["issues"].append(f"invalid_bbox: {ann}")
                        validation_issues.append((img_path.name, f"invalid bbox: {ann}"))
                    if ann["class_id"] >= cfg["nc"]:
                        rec["issues"].append(f"unknown_class_id: {ann['class_id']}")

            rec["annotations"] = annotations
            rec["md5"] = _image_md5(img_path) if rec["valid"] else None
            all_records.append(rec)

    total = len(all_records)
    valid_count = sum(1 for r in all_records if r["valid"])
    print(f"\n  Total images: {total}")
    print(f"  Valid images: {valid_count}")
    print(f"  Images with issues: {total - valid_count + sum(1 for r in all_records if r['issues'])}")
    if validation_issues:
        print(f"  Validation issues ({len(validation_issues)}):")
        for name, issue in validation_issues[:20]:
            print(f"    {name}: {issue}")

    # 5. Class distribution
    print("\n--- Class Distribution ---")
    dist: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec in all_records:
        if not rec["valid"]:
            continue
        for ann in rec["annotations"]:
            class_name = cfg["names"][ann["class_id"]] if ann["class_id"] < len(cfg["names"]) else f"class_{ann['class_id']}"
            dist[rec["split"]][class_name] += 1
    print(f"  {'Class':<20} {'train':>8} {'val':>8} {'test':>8}")
    all_classes = sorted({c for s in dist.values() for c in s.keys()})
    for c in all_classes:
        row = {s: dist[s].get(c, 0) for s in ["train", "val", "test"]}
        print(f"  {c:<20} {row['train']:>8} {row['val']:>8} {row['test']:>8}")
    totals = {s: sum(dist[s].values()) for s in ["train", "val", "test"]}
    print(f"  {'Total':<20} {totals['train']:>8} {totals['val']:>8} {totals['test']:>8}")

    # 6. Duplicate detection
    print("\n--- Duplicate Detection ---")
    # Exact duplicates by MD5
    md5_map: dict[str, list] = defaultdict(list)
    for rec in all_records:
        if rec["md5"]:
            md5_map[rec["md5"]].append(rec)

    exact_dups = [(h, recs) for h, recs in md5_map.items() if len(recs) > 1]
    print(f"  Exact duplicate groups: {len(exact_dups)}")
    leakage_flags = []
    for h, recs in exact_dups:
        splits_seen = {r["split"] for r in recs}
        if len(splits_seen) > 1:
            leakage_flags.append((h, recs))
            print(f"  DATA LEAKAGE: {recs[0]['filename']} appears in splits: {splits_seen}")
        else:
            print(f"  Within-split dup: {[r['filename'] for r in recs]} (split={recs[0]['split']})")

    # Near-duplicate cross-split check (histogram similarity)
    print("  Checking near-duplicates across splits (this may take a moment)…")
    split_hists: dict[str, list] = defaultdict(list)
    for rec in all_records:
        if rec["valid"]:
            h = _image_hist(Path(rec["image_path"]))
            if h is not None:
                split_hists[rec["split"]].append((rec, h))

    near_dup_cross = []
    train_hists = split_hists.get("train", [])
    for check_split in ["val", "test"]:
        for rec2, h2 in split_hists.get(check_split, []):
            for rec1, h1 in train_hists:
                sim = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
                if sim > NEAR_DUP_HIST_THRESHOLD:
                    near_dup_cross.append({
                        "train_file": rec1["filename"],
                        "other_file": rec2["filename"],
                        "other_split": check_split,
                        "similarity": round(sim, 4),
                    })
    print(f"  Near-duplicate cross-split pairs (sim>{NEAR_DUP_HIST_THRESHOLD}): {len(near_dup_cross)}")
    for nd in near_dup_cross[:10]:
        print(f"    train/{nd['train_file']} ↔ {nd['other_split']}/{nd['other_file']}  sim={nd['similarity']:.4f}")

    if not exact_dups and not near_dup_cross:
        print("  No data leakage detected. Original splits preserved.")

    # 7. Extract ROI crops
    print("\n--- Extracting ROI Crops ---")
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    crop_records = []
    crop_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    skipped = 0

    for rec in all_records:
        if not rec["valid"]:
            skipped += 1
            continue

        anns = rec["annotations"]
        if not anns:
            # No annotation: use full image, infer binary label from filename convention
            # We can't reliably label these; skip them
            skipped += 1
            rec["crop_skipped"] = "no_annotation"
            continue

        # Pick the largest bbox if multiple objects
        anns_sorted = sorted(anns, key=lambda a: a["bw"] * a["bh"], reverse=True)
        ann = anns_sorted[0]
        class_id = ann["class_id"]
        class_name = cfg["names"][class_id] if class_id < len(cfg["names"]) else f"class_{class_id}"
        is_normal = (class_id == NORMAL_CLASS_ID)
        binary_label = "normal" if is_normal else "defective"

        # Directory: crops/{split}/{binary_label}/{class_name}/
        out_dir = CROPS_DIR / rec["split"] / binary_label / class_name.replace(" ", "_").lower()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / rec["filename"]

        try:
            with Image.open(rec["image_path"]) as img:
                crop = _crop_roi(img.convert("RGB"), ann["cx"], ann["cy"], ann["bw"], ann["bh"])
            crop.save(out_path, quality=95)
        except Exception as e:
            skipped += 1
            rec["crop_skipped"] = str(e)
            continue

        crop_rec = {
            "filename": rec["filename"],
            "split": rec["split"],
            "class_name": class_name,
            "class_id": class_id,
            "binary_label": binary_label,
            "image_path": str(Path(rec["image_path"])),
            "crop_path": str(out_path),
            "bbox": {"cx": ann["cx"], "cy": ann["cy"], "bw": ann["bw"], "bh": ann["bh"]},
            "multi_object": len(anns) > 1,
        }
        crop_records.append(crop_rec)
        crop_counts[rec["split"]][binary_label] += 1

    print(f"  Crops saved: {len(crop_records)}")
    print(f"  Skipped: {skipped}")
    print(f"\n  {'Split':<8} {'Normal':>8} {'Defective':>10} {'Total':>8}")
    for split in ["train", "val", "test"]:
        n = crop_counts[split].get("normal", 0)
        d = crop_counts[split].get("defective", 0)
        print(f"  {split:<8} {n:>8} {d:>10} {n+d:>8}")

    # 8. Save manifest
    manifest = {
        "dataset": "Water Bottle Defects (Roboflow)",
        "zip_source": str(ZIP_PATH),
        "data_yaml": str(yaml_path),
        "class_names": cfg["names"],
        "nc": cfg["nc"],
        "normal_class": cfg["names"][NORMAL_CLASS_ID] if cfg["names"] else "Good",
        "normal_class_id": NORMAL_CLASS_ID,
        "total_images": total,
        "valid_images": valid_count,
        "skipped_crops": skipped,
        "exact_duplicate_groups": len(exact_dups),
        "near_duplicate_cross_split_pairs": len(near_dup_cross),
        "data_leakage_detected": len(leakage_flags) > 0,
        "leakage_details": [{"md5": h, "files": [r["filename"] for r in recs]} for h, recs in leakage_flags],
        "near_duplicates": near_dup_cross[:50],
        "split_counts": {
            split: {
                "normal": crop_counts[split].get("normal", 0),
                "defective": crop_counts[split].get("defective", 0),
                "total": sum(crop_counts[split].values()),
            }
            for split in ["train", "val", "test"]
        },
        "crops_dir": str(CROPS_DIR),
        "records": crop_records,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest saved → {MANIFEST.relative_to(PROJECT_ROOT)}")
    print("\nPhase L3 complete.")


if __name__ == "__main__":
    main()
