#!/usr/bin/env python3
"""GeN AI PRO — Custom Bottle Dataset Collector

Collects physical bottle images for a custom DINOv2+FAISS memory bank.
Saves originals and ROI crops to data/custom_bottle/.

Usage (YOLO support — preferred):
    E:\\GenAI-CUDA-Test\\Scripts\\python.exe tools\\dataset_collector.py

Usage (contour fallback, requires bright background):
    .venv\\Scripts\\python.exe tools\\dataset_collector.py

Directory structure written:
    data/custom_bottle/
        images/{split}/{category}/{bottle_id}_{session}_{n:04d}.jpg
        roi/{split}/{category}/{bottle_id}_{session}_{n:04d}.jpg
        metadata.json
"""

import json
import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from PIL import Image, ImageTk
except ImportError:
    print("ERROR: Pillow not installed. Run: pip install Pillow", file=sys.stderr)
    sys.exit(1)

# Optional YOLO (only in CUDA env — E:\GenAI-CUDA-Test)
_yolo_detector = None
_HAS_YOLO = False
try:
    from detector.yolo_detector import YOLOBottleDetector, detect_bottle_yolo
    _yolo_detector = YOLOBottleDetector()
    _HAS_YOLO = True
except Exception:
    pass

from detector.bottle_roi import (
    NoBottleDetectedError,
    MultipleBottlesDetectedError,
    select_bottle_roi,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATA_ROOT = _PROJECT_ROOT / "data" / "custom_bottle"
METADATA_FILE = DATA_ROOT / "metadata.json"

SPLITS = ("train", "val", "test")
CATEGORIES = ("normal", "defective")
INTERVALS = (1.0, 2.0, 3.0, 5.0, 10.0)
PREVIEW_W, PREVIEW_H = 640, 480
BLUR_DEFAULT = 100.0
DUP_THRESHOLD = 0.985
YOLO_EVERY = 5          # run YOLO every N frames; use cached result between runs
MAX_CAM_INDEX = 6       # search camera indices 0 … MAX_CAM_INDEX-1

# ------------------------------------------------------------------ #
# Camera enumeration (called in background thread on startup)
# ------------------------------------------------------------------ #

def _enum_cameras() -> list[int]:
    found = []
    for idx in range(MAX_CAM_INDEX):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append(idx)
        cap.release()
    return found or [0]


# ------------------------------------------------------------------ #
# Main application
# ------------------------------------------------------------------ #

class CollectorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("GeN AI PRO — Dataset Collector")
        root.resizable(False, False)

        # Session & counts
        self._session_id = uuid4().hex[:12]
        self._counts: dict[tuple[str, str], int] = {}
        self._metadata: list[dict] = []
        self._load_metadata()

        # Thread-shared frame state (protected by _lock)
        self._lock = threading.Lock()
        self._latest_bgr: np.ndarray | None = None
        self._latest_roi: tuple[int, int, int, int] | None = None
        self._latest_roi_source: str = "—"
        self._frame_idx = 0
        self._cached_roi: tuple[int, int, int, int] | None = None
        self._cached_roi_src: str = "—"

        # Capture / auto state
        self._cap: cv2.VideoCapture | None = None
        self._cap_thread: threading.Thread | None = None
        self._cap_running = False
        self._last_capture_time: float = 0.0
        self._last_hist: np.ndarray | None = None
        self._auto_active = False
        self._auto_paused = False
        self._tk_img = None             # keep reference so GC doesn't collect it

        self._build_ui()
        # Enumerate cameras in background, then start default camera
        threading.Thread(target=self._async_enum, daemon=True).start()
        # UI loops
        self.root.after(33, self._update_preview)
        self.root.after(500, self._check_auto_capture)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ #
    # UI
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        BG = "#1a1a2e"
        CTRL_BG = "#16213e"
        FG = "#c8c8e0"
        ACCENT = "#7eaaff"

        root = self.root
        root.configure(bg=BG)

        outer = tk.Frame(root, bg=BG)
        outer.pack(fill=tk.BOTH, expand=True)

        # ---- Left: camera preview ----
        cam_frame = tk.Frame(outer, bg="black", width=PREVIEW_W, height=PREVIEW_H)
        cam_frame.pack(side=tk.LEFT)
        cam_frame.pack_propagate(False)
        self._canvas = tk.Canvas(cam_frame, width=PREVIEW_W, height=PREVIEW_H,
                                 bg="#0a0a0a", highlightthickness=0)
        self._canvas.pack()

        # ---- Right: controls ----
        ctrl = tk.Frame(outer, bg=CTRL_BG, padx=14, pady=12)
        ctrl.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def hdr(text):
            tk.Label(ctrl, text=text, bg=CTRL_BG, fg=ACCENT,
                     font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 1))

        def lbl(text, **kw):
            kw.setdefault("font", ("Segoe UI", 9))
            kw.setdefault("fg", FG)
            return tk.Label(ctrl, text=text, bg=CTRL_BG, **kw)

        # Session
        hdr("Session")
        lbl(f"ID: {self._session_id}", font=("Consolas", 8)).pack(anchor="w")

        # Bottle ID
        hdr("Bottle ID")
        lbl("Unique label per physical bottle (prevents data leakage).").pack(anchor="w")
        self._bottle_id_var = tk.StringVar(value="bottle_001")
        tk.Entry(ctrl, textvariable=self._bottle_id_var, width=24,
                 font=("Segoe UI", 9), bg="#0f3460", fg="white",
                 insertbackground="white").pack(anchor="w")

        # Camera selector
        hdr("Camera Source")
        self._camera_var = tk.StringVar(value="0")
        self._cam_combo = ttk.Combobox(ctrl, textvariable=self._camera_var,
                                        values=["0"], width=22, state="readonly")
        self._cam_combo.pack(anchor="w")
        self._cam_combo.bind("<<ComboboxSelected>>", self._on_camera_change)

        detect_text = ("Detection: YOLO + contour fallback" if _HAS_YOLO
                       else "Detection: Contour (use CUDA env for YOLO)")
        detect_fg = "#70d070" if _HAS_YOLO else "#f0a040"
        lbl(detect_text, fg=detect_fg).pack(anchor="w", pady=(2, 0))

        # Category
        hdr("Category")
        self._cat_var = tk.StringVar(value="normal")
        for cat in CATEGORIES:
            tk.Radiobutton(ctrl, text=cat.capitalize(), variable=self._cat_var,
                           value=cat, bg=CTRL_BG, fg=FG, selectcolor="#0f3460",
                           activebackground=CTRL_BG, activeforeground="white",
                           font=("Segoe UI", 9),
                           command=self._on_split_change).pack(anchor="w")

        # Split
        hdr("Split")
        self._split_var = tk.StringVar(value="train")
        self._split_combo = ttk.Combobox(ctrl, textvariable=self._split_var,
                                          values=list(SPLITS), width=10, state="readonly")
        self._split_combo.pack(anchor="w")
        self._split_combo.bind("<<ComboboxSelected>>", self._on_split_change)
        self._split_note = lbl("")
        self._split_note.pack(anchor="w")
        self._on_split_change()

        # Interval
        hdr("Auto-capture Interval (seconds)")
        self._interval_var = tk.DoubleVar(value=2.0)
        ttk.Combobox(ctrl, textvariable=self._interval_var,
                     values=[str(v) for v in INTERVALS],
                     width=8, state="readonly").pack(anchor="w")

        # Blur threshold
        hdr("Blur Reject Threshold (Laplacian variance)")
        self._blur_var = tk.DoubleVar(value=BLUR_DEFAULT)
        tk.Spinbox(ctrl, from_=10, to=500, increment=10, textvariable=self._blur_var,
                   width=8, bg="#0f3460", fg="white",
                   buttonbackground="#0f3460",
                   font=("Segoe UI", 9)).pack(anchor="w")

        # Require ROI checkbox
        self._require_roi_var = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl, text="Require bottle detection before capture",
                       variable=self._require_roi_var, bg=CTRL_BG, fg=FG,
                       selectcolor="#0f3460", activebackground=CTRL_BG,
                       activeforeground="white",
                       font=("Segoe UI", 9)).pack(anchor="w", pady=(6, 0))

        # Buttons
        hdr("Capture Controls")
        btn_row = tk.Frame(ctrl, bg=CTRL_BG)
        btn_row.pack(anchor="w", pady=(2, 0))

        def btn(parent, text, cmd, bg, state=tk.NORMAL):
            return tk.Button(parent, text=text, command=cmd, bg=bg, fg="white",
                             font=("Segoe UI", 9, "bold"), relief=tk.FLAT,
                             padx=8, pady=4, cursor="hand2", state=state)

        self._btn_start = btn(btn_row, "▶ Start", self._start_auto, "#1a5a1a")
        self._btn_start.pack(side=tk.LEFT, padx=(0, 4))
        self._btn_pause = btn(btn_row, "⏸ Pause", self._pause_auto, "#7a4a00", tk.DISABLED)
        self._btn_pause.pack(side=tk.LEFT, padx=(0, 4))
        self._btn_stop = btn(btn_row, "■ Stop", self._stop_auto, "#5a1a1a", tk.DISABLED)
        self._btn_stop.pack(side=tk.LEFT)

        btn(ctrl, "📷  Capture Now", self._manual_capture, "#1a2a5a").pack(
            anchor="w", pady=(6, 0))

        # Status
        hdr("Status")
        self._status_var = tk.StringVar(value="Enumerating cameras…")
        self._status_lbl = tk.Label(ctrl, textvariable=self._status_var,
                                    bg=CTRL_BG, fg=FG, font=("Segoe UI", 9),
                                    wraplength=220, justify=tk.LEFT)
        self._status_lbl.pack(anchor="w")

        # Counts
        hdr("Image Counts")
        count_frame = tk.Frame(ctrl, bg=CTRL_BG)
        count_frame.pack(anchor="w")
        self._count_lbls: dict[tuple[str, str], tk.Label] = {}
        for split in SPLITS:
            for cat in CATEGORIES:
                if split == "train" and cat == "defective":
                    continue
                key = (split, cat)
                lbl_inst = tk.Label(count_frame,
                                    text=f"{split}/{cat}: {self._counts.get(key, 0)}",
                                    bg=CTRL_BG, fg=FG, font=("Consolas", 8))
                lbl_inst.pack(anchor="w")
                self._count_lbls[key] = lbl_inst

    # ------------------------------------------------------------------ #
    # Camera management
    # ------------------------------------------------------------------ #

    def _async_enum(self) -> None:
        cameras = _enum_cameras()
        values = [str(i) for i in cameras]
        self.root.after(0, lambda: self._cam_combo.configure(values=values))
        self.root.after(0, lambda: self._start_camera(cameras[0]))

    def _start_camera(self, index: int) -> None:
        # Stop old capture thread
        old_running = self._cap_running
        self._cap_running = False
        if self._cap_thread and self._cap_thread.is_alive():
            self._cap_thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)

        if not cap.isOpened():
            self._status_var.set(f"Could not open camera {index}.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self._cap = cap
        self._cap_running = True
        self._cap_thread = threading.Thread(target=self._cap_loop, daemon=True)
        self._cap_thread.start()
        self._status_var.set(f"Camera {index} active. Ready to capture.")

    def _on_camera_change(self, _=None) -> None:
        try:
            self._start_camera(int(self._camera_var.get()))
        except (ValueError, TypeError):
            pass

    # ------------------------------------------------------------------ #
    # Capture loop (background thread)
    # ------------------------------------------------------------------ #

    def _cap_loop(self) -> None:
        idx = 0
        while self._cap_running:
            if self._cap is None or not self._cap.isOpened():
                time.sleep(0.1)
                continue
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue
            idx += 1
            should_detect = not _HAS_YOLO or (idx % YOLO_EVERY == 0)
            if should_detect:
                roi, roi_src = self._detect_roi(frame)
            else:
                with self._lock:
                    roi, roi_src = self._cached_roi, self._cached_roi_src
            with self._lock:
                self._latest_bgr = frame.copy()
                self._latest_roi = roi
                self._latest_roi_source = roi_src
                self._frame_idx = idx
                if should_detect:
                    self._cached_roi = roi
                    self._cached_roi_src = roi_src
            time.sleep(0.03)

    def _detect_roi(self, frame_bgr: np.ndarray) -> tuple:
        try:
            pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if _HAS_YOLO and _yolo_detector is not None:
                try:
                    r = detect_bottle_yolo(pil, _yolo_detector)
                    return r.bbox, f"YOLO {r.confidence:.0%}"
                except (NoBottleDetectedError, MultipleBottlesDetectedError):
                    pass
            r = select_bottle_roi(pil)
            return r.bbox, "Contour"
        except NoBottleDetectedError as exc:
            short = str(exc)[:50]
            return None, f"No bottle ({short})"
        except MultipleBottlesDetectedError:
            return None, "Multiple bottles"
        except Exception as exc:
            return None, f"Error: {type(exc).__name__}"

    # ------------------------------------------------------------------ #
    # Preview (main thread, 30 fps)
    # ------------------------------------------------------------------ #

    def _update_preview(self) -> None:
        with self._lock:
            frame = self._latest_bgr
            roi = self._latest_roi
            roi_src = self._latest_roi_source

        if frame is not None:
            display = frame.copy()
            h, w = display.shape[:2]
            if roi is not None:
                x1, y1, x2, y2 = roi
                cv2.rectangle(display, (x1, y1), (x2, y2), (30, 220, 60), 2)
                cv2.putText(display, roi_src, (x1, max(y1 - 6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 220, 60), 1,
                            cv2.LINE_AA)
            else:
                cv2.putText(display, roi_src, (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 230), 2,
                            cv2.LINE_AA)
            scale = min(PREVIEW_W / w, PREVIEW_H / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            display = cv2.resize(display, (nw, nh))
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            self._tk_img = ImageTk.PhotoImage(image=pil_img)
            self._canvas.create_image(PREVIEW_W // 2, PREVIEW_H // 2,
                                      anchor=tk.CENTER, image=self._tk_img)
        self.root.after(33, self._update_preview)

    # ------------------------------------------------------------------ #
    # Capture logic
    # ------------------------------------------------------------------ #

    def _is_blurry(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return lap < self._blur_var.get(), lap

    def _hist(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h = cv2.calcHist([gray], [0], None, [64], [0, 256])
        cv2.normalize(h, h)
        return h

    def _is_dup(self, frame_bgr: np.ndarray) -> bool:
        if self._last_hist is None:
            return False
        sim = float(cv2.compareHist(self._hist(frame_bgr), self._last_hist,
                                    cv2.HISTCMP_CORREL))
        return sim > DUP_THRESHOLD

    def _do_capture(self) -> bool:
        with self._lock:
            frame = self._latest_bgr
            roi = self._latest_roi

        if frame is None:
            self._status_var.set("No camera frame — check connection.")
            return False

        # ROI check
        roi_warning = ""
        if roi is None:
            if self._require_roi_var.get():
                self._status_var.set(
                    "No bottle detected. Reposition or uncheck 'Require bottle detection'."
                )
                return False
            roi_warning = " (full frame — no ROI)"

        # Blur
        blurry, lap = self._is_blurry(frame)
        if blurry:
            self._status_var.set(
                f"Blurry (Laplacian={lap:.0f} < {self._blur_var.get():.0f}) — keep camera steady."
            )
            return False

        # Near-duplicate
        if self._is_dup(frame):
            self._status_var.set("Near-duplicate skipped — rotate or move bottle slightly.")
            return False

        # Validate split + category
        split = self._split_var.get()
        cat = self._cat_var.get()
        if split == "train" and cat == "defective":
            messagebox.showwarning(
                "Invalid combination",
                "Training split only allows normal images.\n"
                "Switch split to val or test for defective images.",
            )
            return False

        bottle_id = self._bottle_id_var.get().strip() or "bottle"
        safe_id = "".join(c if c.isalnum() or c in "_-" else "_"
                          for c in bottle_id)[:20]

        key = (split, cat)
        n = self._counts.get(key, 0) + 1
        self._counts[key] = n
        stem = f"{safe_id}_{self._session_id}_{n:04d}"

        # Create dirs
        orig_dir = DATA_ROOT / "images" / split / cat
        roi_dir = DATA_ROOT / "roi" / split / cat
        orig_dir.mkdir(parents=True, exist_ok=True)
        roi_dir.mkdir(parents=True, exist_ok=True)

        # Save original
        cv2.imwrite(str(orig_dir / f"{stem}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Save ROI crop
        has_roi = False
        if roi is not None:
            x1, y1, x2, y2 = roi
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                cv2.imwrite(str(roi_dir / f"{stem}.jpg"), crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                has_roi = True

        # Update histogram
        self._last_hist = self._hist(frame)

        # Metadata
        self._metadata.append({
            "filename": f"{stem}.jpg",
            "split": split,
            "category": cat,
            "bottle_id": safe_id,
            "session_id": self._session_id,
            "roi": ({"x1": roi[0], "y1": roi[1], "x2": roi[2], "y2": roi[3]}
                    if roi else None),
            "has_roi": has_roi,
            "captured_at": datetime.now(timezone.utc).isoformat(),
        })
        self._save_metadata()

        # Update count label
        if key in self._count_lbls:
            self._count_lbls[key].configure(
                text=f"{split}/{cat}: {n}")

        self._status_var.set(
            f"Saved {stem}.jpg — {split}/{cat} #{n}{roi_warning}"
        )
        logger.info("Captured %s/%s #%d → %s", split, cat, n, stem)
        return True

    # ------------------------------------------------------------------ #
    # Auto-capture
    # ------------------------------------------------------------------ #

    def _start_auto(self) -> None:
        split, cat = self._split_var.get(), self._cat_var.get()
        if split == "train" and cat == "defective":
            messagebox.showwarning("Invalid", "Training split: normal images only.")
            return
        self._auto_active = True
        self._auto_paused = False
        self._last_capture_time = 0.0
        self._btn_start.configure(state=tk.DISABLED)
        self._btn_pause.configure(state=tk.NORMAL)
        self._btn_stop.configure(state=tk.NORMAL)
        self._status_var.set(
            f"Auto-capture started — every {self._interval_var.get():.0f}s."
        )

    def _pause_auto(self) -> None:
        self._auto_paused = not self._auto_paused
        self._btn_pause.configure(
            text="▶ Resume" if self._auto_paused else "⏸ Pause"
        )
        self._status_var.set(
            "Paused." if self._auto_paused else "Resumed."
        )

    def _stop_auto(self) -> None:
        self._auto_active = False
        self._auto_paused = False
        self._btn_start.configure(state=tk.NORMAL)
        self._btn_pause.configure(state=tk.DISABLED, text="⏸ Pause")
        self._btn_stop.configure(state=tk.DISABLED)
        self._status_var.set("Auto-capture stopped.")

    def _check_auto_capture(self) -> None:
        if self._auto_active and not self._auto_paused:
            now = time.monotonic()
            if now - self._last_capture_time >= self._interval_var.get():
                self._do_capture()
                self._last_capture_time = time.monotonic()
        self.root.after(200, self._check_auto_capture)

    def _manual_capture(self) -> None:
        self._do_capture()

    # ------------------------------------------------------------------ #
    # Handlers
    # ------------------------------------------------------------------ #

    def _on_split_change(self, _=None) -> None:
        split, cat = self._split_var.get(), self._cat_var.get()
        if split == "train" and cat == "defective":
            self._split_note.configure(
                text="⚠  Train split: normal images only.",
                fg="#f07070",
            )
        else:
            self._split_note.configure(text="", fg="#c8c8e0")

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #

    def _load_metadata(self) -> None:
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        if not METADATA_FILE.exists():
            return
        try:
            data = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
            self._metadata = data.get("images", [])
            for rec in self._metadata:
                key = (rec.get("split"), rec.get("category"))
                if key[0] and key[1]:
                    self._counts[key] = self._counts.get(key, 0) + 1
        except Exception as exc:
            logger.warning("Could not load metadata: %s", exc)
            self._metadata = []

    def _save_metadata(self) -> None:
        try:
            METADATA_FILE.write_text(
                json.dumps(
                    {
                        "collector_version": "1.0",
                        "project": "GeN AI PRO",
                        "data_root": str(DATA_ROOT),
                        "total_images": len(self._metadata),
                        "counts": {
                            f"{k[0]}/{k[1]}": v
                            for k, v in self._counts.items()
                        },
                        "images": self._metadata,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Could not save metadata: %s", exc)

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #

    def _on_close(self) -> None:
        self._cap_running = False
        self._auto_active = False
        if self._cap_thread and self._cap_thread.is_alive():
            self._cap_thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
        self.root.destroy()


# ------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------ #

def main() -> None:
    root = tk.Tk()
    CollectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
