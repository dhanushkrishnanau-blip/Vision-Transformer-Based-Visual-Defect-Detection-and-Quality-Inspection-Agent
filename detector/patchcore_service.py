"""Persistent local HTTP service for PatchCore inference."""

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
import time
from urllib.parse import urlparse

from detector.patchcore_inference import (
    PatchcoreInferenceEngine,
    PatchcoreInferenceError,
    UPLOAD_ROOT,
)


HOST = "127.0.0.1"
PORT = 8001
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _json_bytes(value: dict, status: int = 200) -> tuple[int, bytes]:
    return status, json.dumps(value, allow_nan=False).encode("utf-8")


class PatchcoreRequestHandler(BaseHTTPRequestHandler):
    server_version = "InspectAIPatchCore/1.0"
    engine: PatchcoreInferenceEngine
    inference_lock = Lock()

    def _send_json(self, status: int, value: dict) -> None:
        body = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/health":
            self._send_json(404, {"detail": "Endpoint was not found."})
            return
        self._send_json(200, self.engine.health())

    def _handle_roi(self, payload: dict) -> None:
        """YOLO bottle ROI detection — returns bbox or no_bottle."""
        image_path = payload.get("image_path")
        if not isinstance(image_path, str):
            self._send_json(400, {"detail": "image_path is required."})
            return
        try:
            source = Path(image_path).resolve()
        except (OSError, ValueError):
            self._send_json(400, {"detail": "Invalid image_path."})
            return
        project_root = Path(__file__).resolve().parents[1]
        try:
            source.relative_to(project_root)
        except ValueError:
            self._send_json(403, {"detail": "Image path is outside the project directory."})
            return
        if not source.is_file():
            self._send_json(404, {"detail": "Image file not found."})
            return
        try:
            from PIL import Image as _Image
            from detector.yolo_detector import YOLOBottleDetector, detect_bottle_yolo
            from detector.bottle_roi import NoBottleDetectedError
            if not hasattr(PatchcoreRequestHandler, "_yolo") or PatchcoreRequestHandler._yolo is None:
                PatchcoreRequestHandler._yolo = YOLOBottleDetector()
            with _Image.open(source) as _im:
                _img = _im.convert("RGB")
            roi = detect_bottle_yolo(_img, PatchcoreRequestHandler._yolo)
            x1, y1, x2, y2 = roi.bbox
            self._send_json(200, {
                "roi_status":  "detected",
                "bbox":        {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "confidence":  float(roi.confidence),
                "source":      "yolo",
            })
        except Exception as e:
            self._send_json(200, {"roi_status": "no_bottle", "reason": str(e)[:120]})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/roi":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            except Exception:
                self._send_json(400, {"detail": "Invalid JSON."})
                return
            self._handle_roi(payload)
            return
        if path != "/predict":
            self._send_json(404, {"detail": "Endpoint was not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"detail": "Invalid content length."})
            return
        if length < 1 or length > 1_048_576:
            self._send_json(400, {"detail": "Prediction request is invalid."})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"detail": "Prediction request must contain valid JSON."})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"detail": "Prediction request must be an object."})
            return

        image_path = payload.get("image_path")
        inspection_id = payload.get("inspection_id")
        if not isinstance(image_path, str) or not isinstance(inspection_id, str):
            self._send_json(400, {"detail": "image_path and inspection_id are required."})
            return
        roi_bbox = payload.get("roi_bbox")
        if roi_bbox is not None and not isinstance(roi_bbox, dict):
            self._send_json(400, {"detail": "roi_bbox must be an object."})
            return
        if not inspection_id.replace("-", "").replace("_", "").isalnum():
            self._send_json(400, {"detail": "inspection_id is invalid."})
            return

        try:
            source = Path(image_path).resolve()
        except (OSError, RuntimeError, ValueError):
            self._send_json(400, {"detail": "Image path is invalid."})
            return
        try:
            source.relative_to(UPLOAD_ROOT)
        except ValueError:
            self._send_json(403, {"detail": "Image path is outside the upload folder."})
            return
        expected_root = (UPLOAD_ROOT / inspection_id).resolve()
        try:
            source.relative_to(expected_root)
        except ValueError:
            self._send_json(
                403,
                {"detail": "Image path does not belong to this inspection."},
            )
            return

        if not self.inference_lock.acquire(blocking=False):
            self._send_json(429, {"detail": "PatchCore is processing another frame."})
            return

        started = time.perf_counter()
        logger.info("inspection_id=%s stage=inference_started", inspection_id)
        try:
            try:
                result = self.engine.predict(source, inspection_id, roi_bbox)
                if result.get("roi_status") in {"no_bottle", "multiple_bottles"}:
                    logger.info(
                        "inspection_id=%s stage=roi_rejected status=%s",
                        inspection_id,
                        result["roi_status"],
                    )
                    self._send_json(200, result)
                    return
                result["heatmap_path"] = str(
                    Path(result["heatmap_path"]).resolve().relative_to(
                        Path(__file__).resolve().parents[1]
                    )
                )
                result["overlay_path"] = str(
                    Path(result["overlay_path"]).resolve().relative_to(
                        Path(__file__).resolve().parents[1]
                    )
                )
                result["roi_path"] = str(
                    Path(result["roi_path"]).resolve().relative_to(
                        Path(__file__).resolve().parents[1]
                    )
                )
                result["roi_heatmap_path"] = str(
                    Path(result["roi_heatmap_path"]).resolve().relative_to(
                        Path(__file__).resolve().parents[1]
                    )
                )
                result["image_path"] = str(source)
                self._send_json(200, result)
                logger.info(
                    "inspection_id=%s stage=inference_completed decision=%s elapsed_seconds=%.3f",
                    inspection_id,
                    result.get("decision", "unknown"),
                    time.perf_counter() - started,
                )
            except FileNotFoundError as error:
                logger.warning(
                    "inspection_id=%s stage=inference_failed error_type=%s",
                    inspection_id,
                    type(error).__name__,
                )
                self._send_json(404, {"detail": str(error)})
            except ValueError as error:
                logger.warning(
                    "inspection_id=%s stage=inference_failed error_type=%s",
                    inspection_id,
                    type(error).__name__,
                )
                self._send_json(400, {"detail": str(error)})
            except PatchcoreInferenceError as error:
                logger.error(
                    "inspection_id=%s stage=inference_failed error_type=%s",
                    inspection_id,
                    type(error).__name__,
                )
                self._send_json(500, {"detail": str(error)})
            except OSError as error:
                logger.error(
                    "inspection_id=%s stage=artifact_io_failed error_type=%s",
                    inspection_id,
                    type(error).__name__,
                )
                self._send_json(
                    500,
                    {"detail": "Prediction artifacts could not be saved."},
                )
            except Exception as error:
                logger.error(
                    "inspection_id=%s stage=inference_failed error_type=%s",
                    inspection_id,
                    type(error).__name__,
                )
                self._send_json(
                    500,
                    {"detail": "PatchCore prediction could not be completed."},
                )
        finally:
            self.inference_lock.release()

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    engine = PatchcoreInferenceEngine()
    PatchcoreRequestHandler.engine = engine
    server = ThreadingHTTPServer((HOST, PORT), PatchcoreRequestHandler)
    print(
        f"PatchCore inference service listening on http://{HOST}:{PORT}",
        flush=True,
    )
    print(
        f"Device: {engine.device}; checkpoint: {engine.checkpoint_path}",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
