#!/usr/bin/env python3
"""Phase L10 — Physical camera testing with fine-tuned YOLOv8n.

Live inference from webcam using best.pt (Roboflow v5, 50 epochs, 6 classes).
Classes: 0=bottle, 1=cap, 2=cap_missing[DEFECT], 3=damaged_plastic[DEFECT],
         4=label, 5=label_missing[DEFECT]

Detection states:
  NO BOTTLE  — no bottle or defect class detected above threshold
  PASS       — bottle present, zero defect classes fired
  REVIEW     — defect class in [CONF_LOW, HIGH_CONF) — borderline confidence
  DEFECT     — defect class >= HIGH_CONF — high-confidence defect

Controls:
  Q / ESC   — quit
  S         — save screenshot to results/yolo_v5/screenshots/
  + / =     — raise confidence threshold (+0.05)
  - / _     — lower confidence threshold (-0.05)
  R         — reset confidence to default (0.25)
  0–4       — switch to camera index N
  SPACE     — pause / resume

Run with:
  E:\\GenAI-CUDA-Test\\Scripts\\python.exe -I "e:\\GeN AI PRO\\tools\\test_v5_live.py"
"""

import sys
import time
import datetime
from collections import deque
from pathlib import Path

PROJECT_ROOT   = Path(__file__).resolve().parents[1]
BEST_PT        = PROJECT_ROOT / "results" / "yolo_v5" / "yolov8n_clean" / "weights" / "best.pt"
SCREENSHOT_DIR = PROJECT_ROOT / "results" / "yolo_v5" / "screenshots"

# ── Class map (verified against data.yaml and training report) ────────────────
CLASS_NAMES = ["bottle", "cap", "cap missing", "damaged plastic", "label", "label missing"]
DEFECT_IDS  = {2, 3, 5}   # cap missing, damaged plastic, label missing
NORMAL_IDS  = {0, 1, 4}   # bottle, cap, label

# ── Confidence thresholds ─────────────────────────────────────────────────────
CONF_DEFAULT = 0.25   # standard YOLO detection floor (mAP baseline)
HIGH_CONF    = 0.50   # above → DEFECT; in [CONF_DEFAULT, HIGH_CONF) → REVIEW
CONF_MIN     = 0.10
CONF_MAX     = 0.90
CONF_STEP    = 0.05

# ── Display colours (BGR) ─────────────────────────────────────────────────────
COL_DEFECT  = (0,   30, 220)   # red
COL_NORMAL  = (200, 130,  0)   # blue-ish
COL_REVIEW  = (0,  200, 240)   # amber
COL_WHITE   = (255, 255, 255)
COL_BLACK   = (0,   0,   0)
COL_GRAY    = (120, 120, 120)

STATE_STYLE = {
    "NO BOTTLE": {"bg": (80,  80, 80),  "text": COL_WHITE},
    "PASS":      {"bg": (20, 160, 40),  "text": COL_WHITE},
    "REVIEW":    {"bg": (0,  170, 220), "text": COL_BLACK},
    "DEFECT":    {"bg": (0,   30, 200), "text": COL_WHITE},
}


def probe_cameras(max_idx: int = 5) -> list[int]:
    """Return indices of cameras that can be opened."""
    import cv2
    available = []
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(i)
        cap.release()
    return available


def open_camera(idx: int):
    """Open camera; return VideoCapture or None."""
    import cv2
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_FPS,           30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,     1)
    return cap


def classify_state(boxes, confs, cls_ids, conf_low: float) -> str:
    """Return one of: NO BOTTLE / PASS / REVIEW / DEFECT."""
    defect_confs = [c for c, ci in zip(confs, cls_ids) if ci in DEFECT_IDS and c >= conf_low]
    bottle_seen  = any(ci in NORMAL_IDS | DEFECT_IDS for ci in cls_ids)

    if defect_confs:
        return "DEFECT" if max(defect_confs) >= HIGH_CONF else "REVIEW"
    if bottle_seen:
        return "PASS"
    return "NO BOTTLE"


def draw_banner(frame, state: str, conf: float, fps: float, inf_ms: float, paused: bool):
    """Draw state banner at top and HUD overlay at bottom-left."""
    import cv2
    h, w = frame.shape[:2]
    style = STATE_STYLE[state]
    bh    = 52

    # State banner
    cv2.rectangle(frame, (0, 0), (w, bh), style["bg"], -1)
    label = f"{'[PAUSED]  ' if paused else ''}{state}"
    cv2.putText(frame, label, (14, 36),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, style["text"], 2, cv2.LINE_AA)

    # HUD — bottom left
    hud_lines = [
        f"Conf thr : {conf:.2f}  (HIGH >= {HIGH_CONF:.2f})",
        f"FPS      : {fps:5.1f}",
        f"Inference: {inf_ms:5.1f} ms",
        "S=screenshot  +/-=conf  R=reset  0-4=cam  SPACE=pause  Q=quit",
    ]
    y0 = h - len(hud_lines) * 22 - 8
    cv2.rectangle(frame, (0, y0 - 6), (w, h), (0, 0, 0), -1)
    for i, line in enumerate(hud_lines):
        cv2.putText(frame, line, (10, y0 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL_WHITE, 1, cv2.LINE_AA)


def draw_boxes(frame, boxes, confs, cls_ids, conf_low: float):
    """Draw bounding boxes with class label and confidence."""
    import cv2
    for box, conf, ci in zip(boxes, confs, cls_ids):
        if conf < conf_low:
            continue
        x1, y1, x2, y2 = map(int, box)
        is_defect = ci in DEFECT_IDS
        color     = COL_DEFECT if is_defect else COL_NORMAL
        thickness = 3 if is_defect else 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        tag   = f"{CLASS_NAMES[ci]}  {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 1)
        ty    = max(y1 - 6, th + 4)
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(frame, tag, (x1 + 2, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, COL_WHITE, 1, cv2.LINE_AA)


def save_screenshot(frame, state: str):
    """Save frame to screenshots directory; return path string."""
    import cv2
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:21]
    name = f"L10_{state.replace(' ', '_')}_{ts}.jpg"
    out  = SCREENSHOT_DIR / name
    cv2.imwrite(str(out), frame)
    return str(out)


def main():
    import cv2
    import torch
    from ultralytics import YOLO

    # ── Verify checkpoint ─────────────────────────────────────────────────────
    if not BEST_PT.is_file():
        print(f"ERROR: best.pt not found at {BEST_PT}")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu    = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device : {gpu}")
    print(f"Model  : {BEST_PT.relative_to(PROJECT_ROOT)}")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Defect IDs: {DEFECT_IDS} → {[CLASS_NAMES[i] for i in sorted(DEFECT_IDS)]}")

    # ── Probe cameras ─────────────────────────────────────────────────────────
    print("\nProbing cameras ...", end=" ", flush=True)
    available = probe_cameras()
    print(f"found: {available if available else 'none'}")
    if not available:
        print("ERROR: No camera detected. Connect a webcam and retry.")
        sys.exit(1)

    cam_idx = available[0]
    print(f"Opening camera {cam_idx} ...")
    cap = open_camera(cam_idx)
    if cap is None:
        print(f"ERROR: Could not open camera {cam_idx}.")
        sys.exit(1)

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading YOLOv8n ...")
    model  = YOLO(str(BEST_PT))
    conf   = CONF_DEFAULT
    paused = False
    fps_q  : deque = deque(maxlen=30)
    inf_ms = 0.0
    last_frame = None   # used while paused

    cv2.namedWindow("GeN AI PRO — Live Inspection (L10)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("GeN AI PRO — Live Inspection (L10)", 1280, 720)

    print("\nLive inspection started.")
    print(f"Confidence: {conf:.2f}   DEFECT threshold: {HIGH_CONF:.2f}")
    print("Press Q or ESC to quit, S to screenshot.\n")

    t_prev = time.perf_counter()

    while True:
        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):       # Q / ESC
            break
        elif key == ord('s') or key == ord('S'):   # screenshot
            if last_frame is not None:
                path = save_screenshot(last_frame, "SCREENSHOT")
                print(f"Screenshot: {path}")
        elif key in (ord('+'), ord('=')):
            conf = min(conf + CONF_STEP, CONF_MAX)
            print(f"Confidence → {conf:.2f}")
        elif key in (ord('-'), ord('_')):
            conf = max(conf - CONF_STEP, CONF_MIN)
            print(f"Confidence → {conf:.2f}")
        elif key == ord('r') or key == ord('R'):
            conf = CONF_DEFAULT
            print(f"Confidence reset → {conf:.2f}")
        elif key == ord(' '):
            paused = not paused
            print("Paused." if paused else "Resumed.")
        elif ord('0') <= key <= ord('4'):
            new_idx = key - ord('0')
            if new_idx != cam_idx and new_idx in available:
                cap.release()
                cap = open_camera(new_idx)
                if cap:
                    cam_idx = new_idx
                    print(f"Switched to camera {cam_idx}")
                else:
                    print(f"Camera {new_idx} failed; staying on {cam_idx}")
                    cap = open_camera(cam_idx)

        # ── Capture ───────────────────────────────────────────────────────────
        if paused:
            if last_frame is not None:
                display = last_frame.copy()
                draw_banner(display, "NO BOTTLE", conf,
                            fps_q[-1] if fps_q else 0.0, inf_ms, paused=True)
                cv2.imshow("GeN AI PRO — Live Inspection (L10)", display)
            continue

        ret, frame = cap.read()
        if not ret:
            print("WARNING: Frame capture failed — retrying ...")
            time.sleep(0.05)
            continue

        # ── Inference ─────────────────────────────────────────────────────────
        t0  = time.perf_counter()
        res = model.predict(frame, device=device, conf=CONF_MIN,
                            verbose=False, stream=False)[0]
        inf_ms = (time.perf_counter() - t0) * 1000

        # ── Parse detections ──────────────────────────────────────────────────
        boxes    = res.boxes.xyxy.cpu().numpy()  if len(res.boxes) else []
        confs_np = res.boxes.conf.cpu().numpy()  if len(res.boxes) else []
        cls_ids  = [int(c) for c in res.boxes.cls.cpu().numpy()] if len(res.boxes) else []

        state = classify_state(boxes, confs_np, cls_ids, conf)

        # ── Overlay ───────────────────────────────────────────────────────────
        display = frame.copy()
        draw_boxes(display, boxes, confs_np, cls_ids, conf)

        t_now = time.perf_counter()
        fps_q.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now

        draw_banner(display, state, conf, sum(fps_q) / len(fps_q), inf_ms, paused=False)
        last_frame = display.copy()

        cv2.imshow("GeN AI PRO — Live Inspection (L10)", display)

    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")


if __name__ == "__main__":
    try:
        import cv2
    except ImportError:
        print("ERROR: opencv-python not found in this environment.")
        print("Install with:  pip install opencv-python")
        sys.exit(1)
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        print(f"ERROR: {e}")
        print("Run with: E:\\GenAI-CUDA-Test\\Scripts\\python.exe -I tools\\test_v5_live.py")
        sys.exit(1)
    main()
