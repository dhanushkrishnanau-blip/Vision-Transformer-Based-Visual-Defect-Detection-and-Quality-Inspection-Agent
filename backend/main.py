"""FastAPI endpoints for the React quality dashboard."""

import csv
import html
import json
import logging
import math
import mimetypes
import os
import shutil
import time
from datetime import datetime, timezone
from base64 import b64encode
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from agent.db import InMemoryDB, SupabaseDB, SupabaseError
from agent.graph import run_detection
from agent.run_agent import _clean_path
from agent.tools import classify_defect, create_ticket, fetch_procedure, log_decision
from backend.auditor import run_audit
from backend.assistant import answer_question
from backend.inference_dinov2 import call_dinov2_inference
from backend.inference_hybrid import call_hybrid_inference
from backend.inference_roboflow import call_roboflow_inference
from backend.inference_upload import (
    UPLOAD_ROOT,
    call_patchcore_inference,
    save_upload,
)
from backend.inference_yolo import call_yolo_inference

_ALLOWED_DETECTORS         = {"dinov2", "patchcore"}
_ALLOWED_LIVE_DETECTORS    = {"patchcore", "roboflow", "yolo", "hybrid"}
_LIVE_DETECTOR_DEFAULT     = "hybrid"

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = PROJECT_ROOT / "demo_data"
DATA_ROOT = PROJECT_ROOT / "data" / "mvtec"
HEATMAP_ROOT = DEMO_ROOT / "heatmaps"
THRESHOLDS_PATH = DEMO_ROOT / "thresholds.json"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
LIVE_INFERENCE_READ_TIMEOUT_SECONDS = 45
MAX_LIVE_VISUALIZATION_BYTES = 8 * 1024 * 1024


class TicketStatusUpdate(BaseModel):
    """A ticket status accepted by the update endpoint."""

    status: Literal["open", "in_progress", "closed"]


class ReviewResolution(BaseModel):
    """A human reviewer decision and optional notes."""

    reviewer_label: Literal["defect", "normal"]
    notes: str = Field(default="", max_length=4000)


class ChatMessage(BaseModel):
    """A question for the AI Quality Assistant."""

    question:      str      = Field(..., min_length=1, max_length=2000)
    inspection_id: str | None = Field(default=None)


def _seed_offline_database(inspection_id: str | None = None) -> InMemoryDB:
    """Replay the existing demo CSV through the agent into memory."""
    started = time.perf_counter()
    log_id = inspection_id or "-"
    logger.info("inspection_id=%s stage=offline_seed_started", log_id)
    database = InMemoryDB()
    csv_path = DEMO_ROOT / "detections.csv"
    if not csv_path.is_file():
        raise FileNotFoundError("Offline detections file is missing.")
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"image_path", "heatmap_path", "score", "decision"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError("Offline detections file is missing required columns.")
        for row in reader:
            detection = {
                "image_path": _clean_path(row["image_path"], "data/mvtec"),
                "heatmap_path": _clean_path(row["heatmap_path"], "heatmaps"),
                "score": row["score"],
                "decision": row["decision"].strip().lower(),
                "timestamp": row.get("timestamp", ""),
            }
            run_detection(database, detection, use_llm=False)
    logger.info(
        "inspection_id=%s stage=offline_seed_completed rows=%d elapsed_seconds=%.3f",
        log_id,
        len(database.inspections),
        time.perf_counter() - started,
    )
    return database


def _get_database(request: Request) -> Any:
    """Return the app's configured database, creating it once when needed."""
    database = request.app.state.database
    if database is None:
        if os.getenv("DASHBOARD_OFFLINE", "").strip() == "1":
            database = _seed_offline_database(
                getattr(request.state, "inspection_id", None)
            )
        else:
            database = SupabaseDB()
        request.app.state.database = database
    return database


def _same_id(left: Any, right: Any) -> bool:
    return str(left) == str(right)


def _find_inspection(database: Any, inspection_id: Any) -> dict[str, Any]:
    for row in database.list_inspections():
        if _same_id(row.get("id"), inspection_id):
            return row
    raise HTTPException(status_code=404, detail="Inspection was not found.")


def _find_review(database: Any, review_id: Any) -> dict[str, Any]:
    for row in database.list_reviews():
        if _same_id(row.get("id"), review_id):
            return row
    raise HTTPException(status_code=404, detail="Review was not found.")


def _parse_roi_bbox(value: str | None, *, required: bool = False) -> dict[str, float] | None:
    """Validate a normalized ROI sent by the browser."""
    if value is None:
        if required:
            raise HTTPException(
                status_code=422,
                detail="Capture a frame and select the full bottle region first.",
            )
        return None
    try:
        bbox = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        raise HTTPException(status_code=422, detail="ROI selection is invalid.") from None
    if not isinstance(bbox, dict) or set(bbox) != {"x1", "y1", "x2", "y2"}:
        raise HTTPException(status_code=422, detail="ROI selection is invalid.")

    coordinates: dict[str, float] = {}
    for key in ("x1", "y1", "x2", "y2"):
        raw_value = bbox[key]
        if isinstance(raw_value, bool):
            raise HTTPException(status_code=422, detail="ROI selection is invalid.")
        try:
            coordinate = float(raw_value)
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="ROI selection is invalid.") from None
        if not math.isfinite(coordinate) or not 0 <= coordinate <= 1:
            raise HTTPException(status_code=422, detail="ROI selection is invalid.")
        coordinates[key] = coordinate
    if coordinates["x2"] <= coordinates["x1"] or coordinates["y2"] <= coordinates["y1"]:
        raise HTTPException(status_code=422, detail="ROI selection must have positive area.")
    return coordinates


def _find_ticket(database: Any, ticket_id: Any) -> dict[str, Any]:
    for row in database.list_tickets():
        if _same_id(row.get("id"), ticket_id):
            return row
    raise HTTPException(status_code=404, detail="Ticket was not found.")


def _rows_for_inspection(rows: list[dict[str, Any]], inspection_id: Any) -> list[dict[str, Any]]:
    return [row for row in rows if _same_id(row.get("inspection_id"), inspection_id)]


def _is_pending_review(review: dict[str, Any]) -> bool:
    """Include blank labels and the old unreviewed agent placeholder."""
    reviewer_label = str(review.get("reviewer_label") or "").strip().lower()
    if not reviewer_label:
        return True
    # Older agent versions wrote this placeholder before a human reviewed it.
    return reviewer_label == "quality_control" and not review.get("reviewed_at")


def _relative_asset_path(stored_path: str, marker: tuple[str, ...]) -> Path:
    """Extract a relative asset path and reject traversal or outside absolute paths."""
    normalized = stored_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    lowered = [part.lower() for part in parts]
    marker_lower = [part.lower() for part in marker]

    marker_index = next(
        (
            index
            for index in range(len(parts) - len(marker) + 1)
            if lowered[index : index + len(marker)] == marker_lower
        ),
        None,
    )
    if marker_index is not None:
        parts = parts[marker_index + len(marker) :]
    elif normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        raise HTTPException(status_code=404, detail="Image path is outside the allowed folder.")

    if not parts or any(part == ".." for part in parts):
        raise HTTPException(status_code=404, detail="Image path is outside the allowed folder.")

    base = DATA_ROOT if marker == ("data", "mvtec") else HEATMAP_ROOT
    candidate = (base / Path(*parts)).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        raise HTTPException(status_code=404, detail="Image path is outside the allowed folder.") from None
    return candidate


def _original_path(inspection: dict[str, Any]) -> Path:
    return _relative_asset_path(str(inspection.get("image_path", "")), ("data", "mvtec"))


def _heatmap_path(inspection: dict[str, Any]) -> Path:
    return _relative_asset_path(
        str(inspection.get("heatmap_path", "")),
        ("demo_data", "heatmaps"),
    ) if "demo_data/heatmaps" in str(inspection.get("heatmap_path", "")).replace("\\", "/") else _relative_asset_path(
        str(inspection.get("heatmap_path", "")),
        ("heatmaps",),
    )


def _overlay_path(inspection: dict[str, Any]) -> Path:
    heatmap_path = _heatmap_path(inspection)
    return heatmap_path.with_name("overlay.png")


def _roi_path(inspection: dict[str, Any]) -> Path:
    heatmap_path = _heatmap_path(inspection)
    return heatmap_path.with_name("roi.png")


def _read_thresholds() -> dict[str, float]:
    try:
        with THRESHOLDS_PATH.open(encoding="utf-8") as file:
            values = json.load(file)
        return {
            "low_threshold": float(values["low_threshold"]),
            "high_threshold": float(values["high_threshold"]),
        }
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(status_code=503, detail="Detector thresholds are unavailable.") from None


def _live_visualization_data_url(
    asset_path: str,
    inspection_id: str,
    expected_name: str,
) -> str:
    """Encode only a generated image inside this frame's temporary folder."""
    candidate = Path(asset_path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = candidate.resolve()
    expected_root = (HEATMAP_ROOT / "inspections" / inspection_id).resolve()
    try:
        relative = candidate.relative_to(expected_root)
    except ValueError:
        raise HTTPException(
            status_code=502,
            detail="Inference returned an invalid visualization path.",
        ) from None
    if relative.parts != (expected_name,) or not candidate.is_file():
        raise HTTPException(
            status_code=502,
            detail="Inference visualization was not found.",
        )
    if candidate.stat().st_size > MAX_LIVE_VISUALIZATION_BYTES:
        raise HTTPException(
            status_code=502,
            detail="Inference visualization exceeded the response size limit.",
        )
    content_type = mimetypes.guess_type(candidate.name)[0]
    if content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(
            status_code=502,
            detail="Inference returned an unsupported visualization format.",
        )
    encoded = b64encode(candidate.read_bytes()).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


def _cleanup_live_frame(inspection_id: str) -> None:
    """Remove only the uniquely named upload and visualization folders for a frame."""
    if not inspection_id.startswith("live_") or not inspection_id[5:].isalnum():
        raise ValueError("Invalid live frame identifier.")
    for root in (UPLOAD_ROOT, HEATMAP_ROOT / "inspections"):
        base = root.resolve()
        temporary = (base / inspection_id).resolve()
        if temporary.parent != base or temporary.name != inspection_id:
            raise ValueError("Live frame cleanup path escaped its storage folder.")
        if temporary.is_dir():
            shutil.rmtree(temporary)


def _report_data(database: Any, ticket_id: Any) -> dict[str, Any]:
    ticket = _find_ticket(database, ticket_id)
    inspection = _find_inspection(database, ticket.get("inspection_id"))
    logs = _rows_for_inspection(
        database.list_log(), inspection.get("id")
    )
    logs.sort(key=lambda row: (str(row.get("created_at", "")), str(row.get("id", ""))))
    return {
        "inspection_id": inspection.get("id"),
        "inspection": inspection,
        "ticket": ticket,
        "decision_log": logs,
    }


def _embedded_image(path: Path, label: str) -> str:
    """Embed a safe image as a data URL for downloadable standalone reports."""
    if not path.is_file():
        return f'<div class="missing">{html.escape(label)} is unavailable.</div>'
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<img alt="{html.escape(label, quote=True)}" '
        f'src="data:{media_type};base64,{encoded}" '
        'style="max-width:48%;max-height:520px;object-fit:contain">'
    )


def _report_html(report: dict[str, Any]) -> str:
    inspection = report["inspection"]
    ticket = report["ticket"]
    images = (
        _embedded_image(_original_path(inspection), "Original inspection image")
        + _embedded_image(_heatmap_path(inspection), "Anomaly heatmap")
    )
    logs = "".join(
        "<tr>"
        f"<td>{html.escape(str(row.get('created_at', '')))}</td>"
        f"<td>{html.escape(str(row.get('step', '')))}</td>"
        f"<td>{html.escape(str(row.get('tool_name', '')))}</td>"
        f"<td>{html.escape(str(row.get('input_summary', '')))}</td>"
        f"<td>{html.escape(str(row.get('output_summary', '')))}</td></tr>"
        for row in report["decision_log"]
    ) or '<tr><td colspan="5">No decision log entries.</td></tr>'
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Inspection report {html.escape(str(report['inspection_id']))}</title>
<style>body{{font:16px Arial;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;width:100%;margin-top:1rem}}th,td{{border:1px solid #bbb;padding:.5rem;text-align:left;overflow-wrap:anywhere}}
.images{{display:flex;gap:1rem;align-items:flex-start}}.missing{{border:1px dashed #888;padding:2rem}}</style></head>
<body><h1>Quality inspection report</h1>
<p><strong>Inspection ID:</strong> {html.escape(str(report['inspection_id']))}</p>
<p><strong>Image path:</strong> {html.escape(str(inspection.get('image_path', '')))}</p>
<p><strong>Score:</strong> {html.escape(str(inspection.get('score', '')))}</p>
<p><strong>Decision:</strong> {html.escape(str(inspection.get('decision', '')))}</p>
<p><strong>Defect type:</strong> {html.escape(str(ticket.get('defect_type', '')))}</p>
<p><strong>Severity:</strong> {html.escape(str(ticket.get('severity', '')))}</p>
<h2>Images</h2><div class="images">{images}</div>
<h2>Corrective procedure</h2><pre>{html.escape(str(ticket.get('procedure_text', '')))}</pre>
<h2>Decision log</h2><p>All entries belong to inspection ID {html.escape(str(report['inspection_id']))}.</p>
<table><thead><tr><th>Time</th><th>Step</th><th>Tool</th><th>Input</th><th>Output</th></tr></thead>
<tbody>{logs}</tbody></table><button onclick="window.print()">Print</button></body></html>"""


def create_app(database: Any = None) -> FastAPI:
    """Create the API and optionally inject an in-memory database for tests."""
    application = FastAPI(title="InspectAI Dashboard API", version="1.0")
    application.state.database    = database
    application.state.audit_cache = {}  # inspection_id → audit result dict

    @application.middleware("http")
    async def upload_request_context(request: Request, call_next):
        if (
            request.method == "POST"
            and request.url.path == "/api/inspections/upload"
        ):
            request.state.inspection_id = uuid4().hex
            logger.info(
                "inspection_id=%s stage=request_received",
                request.state.inspection_id,
            )
            response = await call_next(request)
            logger.info(
                "inspection_id=%s stage=request_completed status=%d",
                request.state.inspection_id,
                response.status_code,
            )
            return response
        return await call_next(request)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(SupabaseError)
    async def supabase_error_handler(_request: Request, _error: SupabaseError):
        return JSONResponse(
            status_code=503,
            content={"detail": "Database request failed. Check Supabase configuration and access."},
        )

    @application.exception_handler(Exception)
    async def safe_error_handler(_request: Request, _error: Exception):
        # Do not expose internal exceptions, request headers, or secrets to clients.
        return JSONResponse(
            status_code=500,
            content={"detail": "The server could not complete this request."},
        )

    @application.get("/api/health")
    def health():
        return {
            "status": "ok",
            "offline": os.getenv("DASHBOARD_OFFLINE", "").strip() == "1",
        }

    @application.get("/api/overview")
    def overview(db: Any = Depends(_get_database)):
        inspections = db.list_inspections()
        tickets = db.list_tickets()
        reviews = db.list_reviews()
        pending = [
            row for row in reviews
            if _is_pending_review(row)
        ]
        decisions = {
            name: sum(str(row.get("decision", "")).lower() == name for row in inspections)
            for name in ("normal", "uncertain", "defect")
        }
        reviewed_inspection_ids = {
            str(row.get("inspection_id")) for row in reviews
        }
        return {
            "total_inspections": len(inspections),
            **decisions,
            "open_tickets": sum(row.get("status") == "open" for row in tickets),
            "pending_reviews": len(pending),
            "cases_sent_to_review": len(reviewed_inspection_ids),
            "share_sent_to_review": (
                len(reviewed_inspection_ids) / len(inspections) if inspections else 0
            ),
            "thresholds": _read_thresholds(),
        }

    @application.get("/api/inspections")
    def inspections(
        decision: Literal["normal", "uncertain", "defect"] | None = None,
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        db: Any = Depends(_get_database),
    ):
        rows = db.list_inspections(status=decision)
        rows.sort(key=lambda row: (str(row.get("created_at", "")), str(row.get("id", ""))))
        return {"items": rows[offset : offset + limit], "total": len(rows)}

    @application.post("/api/inspections/upload")
    async def upload_inspection(
        request: Request,
        file: UploadFile = File(...),
        roi_bbox: str | None = Form(default=None),
        detector: str = Form(default="dinov2"),
        db: Any = Depends(_get_database),
    ):
        if detector not in _ALLOWED_DETECTORS:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown detector '{detector}'. Choose 'dinov2' or 'patchcore'.",
            )
        normalized_roi = _parse_roi_bbox(roi_bbox)
        inspection_id = getattr(request.state, "inspection_id", None) or uuid4().hex
        timestamp = datetime.now(timezone.utc).isoformat()
        logger.info(
            "inspection_id=%s stage=upload_validation_started detector=%s",
            inspection_id,
            detector,
        )
        try:
            original_path = await save_upload(file, inspection_id)
            logger.info("inspection_id=%s stage=upload_saved", inspection_id)
            if detector == "patchcore":
                inference = await run_in_threadpool(
                    call_patchcore_inference,
                    original_path,
                    inspection_id,
                    roi_bbox=normalized_roi,
                )
            else:
                inference = await run_in_threadpool(
                    call_dinov2_inference,
                    original_path,
                    inspection_id,
                    roi_bbox=normalized_roi,
                )
            if inference.get("roi_status", "detected") != "detected":
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "No safe ROI was found. Use a bright plain background or select the bottle manually."
                        if inference["roi_status"] == "no_bottle"
                        else "Multiple foreground objects were detected; select the bottle manually."
                    ),
                )
            logger.info(
                "inspection_id=%s stage=inference_completed decision=%s cuda=%s",
                inspection_id,
                inference["decision"],
                inference.get("cuda", "unknown"),
            )
        except HTTPException as error:
            logger.warning(
                "inspection_id=%s stage=upload_or_inference_failed status=%d",
                inspection_id,
                error.status_code,
            )
            inspection_root = original_path.parent if "original_path" in locals() else None
            if inspection_root is not None:
                for file_path in inspection_root.iterdir():
                    if file_path.is_file():
                        file_path.unlink(missing_ok=True)
                inspection_root.rmdir()
            raise

        try:
            original_relative = original_path.resolve().relative_to(DATA_ROOT.resolve()).as_posix()
            heatmap_relative = (
                Path(inference["heatmap_path"]).resolve().relative_to(PROJECT_ROOT)
                .as_posix()
            )
        except ValueError:
            raise HTTPException(
                status_code=502,
                detail="Inference returned an invalid asset path.",
            ) from None

        detection = {
            "image_path": original_relative,
            "heatmap_path": heatmap_relative,
            "score": str(inference["anomaly_score"]),
            "decision": inference["decision"],
            "timestamp": timestamp,
        }
        logger.info("inspection_id=%s stage=agent_started", inspection_id)
        agent_started = time.perf_counter()
        try:
            agent_state = await run_in_threadpool(run_detection, db, detection)
        except Exception as error:
            logger.error(
                "inspection_id=%s stage=agent_failed error_type=%s",
                inspection_id,
                type(error).__name__,
            )
            raise
        logger.info(
            "inspection_id=%s stage=agent_completed elapsed_seconds=%.3f",
            inspection_id,
            time.perf_counter() - agent_started,
        )

        return {
            "inspection_id": agent_state.get("inspection_id", inspection_id),
            "filename": Path(file.filename or "uploaded-image").name,
            "timestamp": timestamp,
            "detector": detector,
            "model_name": inference.get("model_name", "Anomalib PatchCore"),
            "model_version": inference.get("model_version", "Patchcore/MVTecAD/bottle/v0"),
            "checkpoint_id": inference.get("checkpoint_id", "model.ckpt"),
            "anomaly_score": inference["anomaly_score"],
            "predicted_label": inference["predicted_label"],
            "decision": inference["decision"],
            "decision_source": inference.get(
                "decision_source",
                "checkpoint_predicted_label",
            ),
            "checkpoint_image_threshold": inference.get("checkpoint_image_threshold"),
            "threshold_usage": inference.get(
                "threshold_usage",
                "not_used_for_decision",
            ),
            "original_url": f"/api/images/original/{agent_state.get('inspection_id', inspection_id)}",
            "heatmap_url": f"/api/images/heatmap/{agent_state.get('inspection_id', inspection_id)}",
            "overlay_url": f"/api/images/overlay/{agent_state.get('inspection_id', inspection_id)}",
            "roi_url": f"/api/images/roi/{agent_state.get('inspection_id', inspection_id)}",
            "roi_bbox": inference.get("roi_bbox"),
            "roi_source": inference.get("roi_source"),
            "processing_time_seconds": inference["_processing_time_seconds"],
            "status": "completed",
            "agent_status": "error" if agent_state.get("error") else "completed",
            "error": agent_state.get("error") or None,
        }

    @application.post("/api/live-inspections/frame")
    async def inspect_live_frame(
        file: UploadFile = File(...),
        roi_bbox: str | None = Form(default=None),
        detector: str = Form(default=_LIVE_DETECTOR_DEFAULT),
    ):
        if detector not in _ALLOWED_LIVE_DETECTORS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unknown live detector '{detector}'. "
                    "Choose 'hybrid', 'yolo', 'roboflow', or 'patchcore'."
                ),
            )
        normalized_roi = _parse_roi_bbox(roi_bbox)
        inspection_id  = f"live_{uuid4().hex}"
        started        = time.perf_counter()
        logger.info(
            "inspection_id=%s stage=live_frame_received detector=%s",
            inspection_id, detector,
        )
        try:
            original_path = await save_upload(file, inspection_id)
            logger.info("inspection_id=%s stage=live_frame_saved", inspection_id)

            if detector == "roboflow":
                inference = await run_in_threadpool(
                    call_roboflow_inference,
                    original_path,
                    inspection_id,
                    normalized_roi,
                )
            elif detector == "yolo":
                inference = await run_in_threadpool(
                    call_yolo_inference,
                    original_path,
                    inspection_id,
                )
            elif detector == "hybrid":
                inference = await run_in_threadpool(
                    call_hybrid_inference,
                    original_path,
                    inspection_id,
                    normalized_roi,
                )
            else:  # patchcore
                inference = await run_in_threadpool(
                    call_patchcore_inference,
                    original_path,
                    inspection_id,
                    roi_bbox=normalized_roi,
                    read_timeout_seconds=LIVE_INFERENCE_READ_TIMEOUT_SECONDS,
                )

            roi_status = inference.get("roi_status", "detected")

            if roi_status == "error":
                raise HTTPException(
                    status_code=503,
                    detail=inference.get("error", "Live inference service is unavailable."),
                )

            if roi_status != "detected":
                logger.info(
                    "inspection_id=%s stage=live_no_bottle status=%s",
                    inspection_id, roi_status,
                )
                return {
                    "roi_status":   roi_status,
                    "roi_candidates": inference.get("roi_candidates", []),
                    "detector":     detector,
                    "yolo_state":   inference.get("yolo_state"),
                    "detections":   inference.get("detections", []),
                    "frame_size":   inference.get("frame_size"),
                }

            # ── Encode visualization images as data URLs (optional per detector) ──
            result: dict = {
                "roi_status":              "detected",
                "roi_bbox":                inference.get("roi_bbox"),
                "roi_source":              inference.get("roi_source"),
                "roi_confidence":          inference.get("roi_confidence"),
                "frame_size":              inference.get("frame_size"),
                "anomaly_score":           inference.get("anomaly_score", 0.0),
                "predicted_label":         inference.get("predicted_label", False),
                "decision":                inference["decision"],
                "processing_time_seconds": inference["_processing_time_seconds"],
                "detector":                detector,
                "model_name":              inference.get("model_name", ""),
                "yolo_state":              inference.get("yolo_state"),
                "detections":              inference.get("detections", []),
                "inference_ms":            inference.get("inference_ms"),
            }

            for field, filename in (
                ("heatmap_path", "heatmap.png"),
                ("overlay_path", "overlay.png"),
                ("roi_path",     "roi.png"),
            ):
                if inference.get(field):
                    url_key = field.replace("_path", "_data_url")
                    result[url_key] = await run_in_threadpool(
                        _live_visualization_data_url,
                        inference[field],
                        inspection_id,
                        filename,
                    )

            logger.info(
                "inspection_id=%s stage=live_frame_completed decision=%s detector=%s elapsed_seconds=%.3f",
                inspection_id,
                inference["decision"],
                detector,
                time.perf_counter() - started,
            )
            return result
        except HTTPException as error:
            logger.warning(
                "inspection_id=%s stage=live_frame_failed status=%d",
                inspection_id,
                error.status_code,
            )
            raise
        except Exception as error:
            logger.error(
                "inspection_id=%s stage=live_frame_failed error_type=%s",
                inspection_id,
                type(error).__name__,
            )
            raise HTTPException(
                status_code=500,
                detail="Live frame inspection could not be completed.",
            ) from None
        finally:
            await run_in_threadpool(_cleanup_live_frame, inspection_id)

    @application.get("/api/inspections/{inspection_id}")
    def inspection_detail(inspection_id: str, db: Any = Depends(_get_database)):
        row = _find_inspection(db, inspection_id)
        tickets = _rows_for_inspection(db.list_tickets(), row.get("id"))
        reviews = _rows_for_inspection(db.list_reviews(), row.get("id"))
        logs = _rows_for_inspection(db.list_log(), row.get("id"))
        logs.sort(key=lambda item: (str(item.get("created_at", "")), str(item.get("id", ""))))
        return {
            "inspection": row,
            "ticket": tickets[0] if tickets else None,
            "review": reviews[0] if reviews else None,
            "tickets": tickets,
            "reviews": reviews,
            "decision_log": logs,
            "roi_available": _roi_path(row).is_file(),
        }

    @application.get("/api/tickets")
    def tickets(
        status: Literal["open", "in_progress", "closed"] | None = None,
        severity: str | None = None,
        defect_type: str | None = None,
        db: Any = Depends(_get_database),
    ):
        rows = db.list_tickets(status=status)
        return [
            row for row in rows
            if (severity is None or row.get("severity") == severity)
            and (defect_type is None or row.get("defect_type") == defect_type)
        ]

    @application.patch("/api/tickets/{ticket_id}")
    def update_ticket(
        ticket_id: str,
        update: TicketStatusUpdate,
        db: Any = Depends(_get_database),
    ):
        ticket = _find_ticket(db, ticket_id)
        return db.update_ticket_status(ticket["id"], update.status)

    @application.get("/api/reviews")
    def reviews(
        pending: bool = False,
        db: Any = Depends(_get_database),
    ):
        rows = db.list_reviews()
        if pending:
            rows = [row for row in rows if _is_pending_review(row)]
        return rows

    @application.post("/api/reviews/{review_id}/resolve")
    def resolve_review(
        review_id: str,
        resolution: ReviewResolution,
        db: Any = Depends(_get_database),
    ):
        review = _find_review(db, review_id)
        inspection = _find_inspection(db, review.get("inspection_id"))

        ticket = None
        if resolution.reviewer_label == "defect":
            # Use the agent's classification and procedure tools, not folder labels.
            heatmap = _heatmap_path(inspection)
            classification = classify_defect(
                db,
                float(inspection.get("score", 0)),
                heatmap if heatmap.is_file() else None,
            )
            procedure = fetch_procedure(db, classification["defect_type"])
            ticket, _ = create_ticket(
                db,
                inspection["id"],
                classification["defect_type"],
                classification["severity"],
                procedure,
            )

        resolved = db.resolve_review(
            review["id"],
            resolution.reviewer_label,
            resolution.notes,
        )
        log_decision(
            db,
            inspection["id"],
            step="manual_review",
            tool_name="reviewer",
            input_summary=f"review_id={review['id']}",
            output_summary=f"{resolution.reviewer_label}: {resolution.notes}",
        )
        return {"review": resolved, "ticket": ticket}

    @application.get("/api/reports/{ticket_id}")
    def report(ticket_id: str, db: Any = Depends(_get_database)):
        return _report_data(db, ticket_id)

    @application.get("/api/reports/{ticket_id}/html", response_class=HTMLResponse)
    def report_html(ticket_id: str, db: Any = Depends(_get_database)):
        report_content = _report_html(_report_data(db, ticket_id))
        return HTMLResponse(report_content)

    # ── AI Quality Auditor ────────────────────────────────────────────────────

    @application.post("/api/audit/{inspection_id}")
    async def run_audit_endpoint(inspection_id: str, request: Request, db: Any = Depends(_get_database)):
        """Run the LangGraph AI audit workflow on a saved inspection."""
        iid = inspection_id.strip()
        if not iid or "/" in iid or ".." in iid:
            raise HTTPException(status_code=422, detail="Invalid inspection ID.")
        logger.info("inspection_id=%s stage=audit_started", iid)
        try:
            result = await run_in_threadpool(run_audit, db, iid)
        except Exception as exc:
            logger.error("inspection_id=%s stage=audit_failed error=%s", iid, type(exc).__name__)
            raise HTTPException(status_code=500, detail="AI audit could not be completed.") from None
        if result.get("error"):
            raise HTTPException(status_code=404, detail=result["error"])
        request.app.state.audit_cache[iid] = result
        logger.info(
            "inspection_id=%s stage=audit_completed recommendation=%s source=%s",
            iid, result.get("audit_recommendation"), result.get("audit_source"),
        )
        return result

    @application.get("/api/audit/{inspection_id}")
    def get_audit_result(inspection_id: str, request: Request):
        """Return a previously cached audit result for this session."""
        iid = inspection_id.strip()
        result = request.app.state.audit_cache.get(iid)
        if not result:
            raise HTTPException(
                status_code=404,
                detail="No audit result found. Run the AI Audit first.",
            )
        return result

    @application.post("/api/assistant/chat")
    async def chat(message: ChatMessage, db: Any = Depends(_get_database)):
        """Answer a natural language quality question using DB data + LLM."""
        q = message.question.strip()
        iid = (message.inspection_id or "").strip() or None
        logger.info("stage=assistant_chat question_len=%d inspection_id=%s", len(q), iid)
        try:
            result = await run_in_threadpool(answer_question, db, q, iid)
        except Exception as exc:
            logger.error("stage=assistant_failed error=%s", type(exc).__name__)
            raise HTTPException(status_code=500, detail="Assistant could not answer the question.") from None
        return result

    # ── Image serving ─────────────────────────────────────────────────────────

    def _image_response(inspection_id: str, heatmap: bool, db: Any):
        row = _find_inspection(db, inspection_id)
        path = _heatmap_path(row) if heatmap else _original_path(row)
        if not path.is_file():
            label = "Heatmap" if heatmap else "Original image"
            raise HTTPException(status_code=404, detail=f"{label} file was not found.")
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type)

    @application.get("/api/images/original/{inspection_id}")
    def original_image(inspection_id: str, db: Any = Depends(_get_database)):
        return _image_response(inspection_id, False, db)

    @application.get("/api/images/heatmap/{inspection_id}")
    def heatmap_image(inspection_id: str, db: Any = Depends(_get_database)):
        return _image_response(inspection_id, True, db)

    @application.get("/api/images/overlay/{inspection_id}")
    def overlay_image(inspection_id: str, db: Any = Depends(_get_database)):
        row = _find_inspection(db, inspection_id)
        path = _overlay_path(row)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Overlay image file was not found.")
        media_type = mimetypes.guess_type(path.name)[0] or "image/png"
        return FileResponse(path, media_type=media_type)

    @application.get("/api/images/roi/{inspection_id}")
    def roi_image(inspection_id: str, db: Any = Depends(_get_database)):
        row = _find_inspection(db, inspection_id)
        path = _roi_path(row)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Bottle ROI image was not found.")
        media_type = mimetypes.guess_type(path.name)[0] or "image/png"
        return FileResponse(path, media_type=media_type)

    if FRONTEND_DIST.is_dir():
        @application.get("/", include_in_schema=False)
        def frontend_index():
            index_file = FRONTEND_DIST / "index.html"
            if not index_file.is_file():
                raise HTTPException(status_code=404, detail="Frontend build is missing index.html.")
            return FileResponse(index_file)

        @application.get("/{frontend_path:path}", include_in_schema=False)
        def frontend_fallback(frontend_path: str):
            if frontend_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint was not found.")
            root = FRONTEND_DIST.resolve()
            target = (root / frontend_path).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                raise HTTPException(status_code=404, detail="Frontend file was not found.") from None
            if target.is_file():
                return FileResponse(target)
            index_file = root / "index.html"
            if index_file.is_file():
                return FileResponse(index_file)
            raise HTTPException(status_code=404, detail="Frontend build was not found.")
    else:
        @application.get("/", include_in_schema=False)
        def frontend_not_built():
            return JSONResponse(
                status_code=404,
                content={"detail": "React frontend build not found. Start Vite on port 5173."},
            )

    return application


app = create_app()
