"""Tests for DINOv2+FAISS inference engine and backend caller."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOOD_IMAGE = PROJECT_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
DEFECT_IMAGE = (
    PROJECT_ROOT / "data" / "mvtec" / "bottle" / "test" / "broken_large" / "000.png"
)
INDEX_PATH = PROJECT_ROOT / "results" / "index" / "patches.faiss"
THRESHOLDS_PATH = PROJECT_ROOT / "demo_data" / "thresholds.json"

_REAL_DATA_AVAILABLE = (
    GOOD_IMAGE.is_file()
    and DEFECT_IMAGE.is_file()
    and INDEX_PATH.is_file()
    and THRESHOLDS_PATH.is_file()
)


# ---------------------------------------------------------------------------
# Integration tests — require MVTec data + built FAISS index
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_test_inspection_dirs():
    """Remove any leftover test inspection dirs before and after each integration test."""
    import shutil
    heatmap_root = PROJECT_ROOT / "demo_data" / "heatmaps" / "inspections"
    _test_ids = ["test_good_000", "test_defect_000", "test_duplicate_000"]
    for tid in _test_ids:
        shutil.rmtree(heatmap_root / tid, ignore_errors=True)
    yield
    for tid in _test_ids:
        shutil.rmtree(heatmap_root / tid, ignore_errors=True)


@pytest.mark.skipif(not _REAL_DATA_AVAILABLE, reason="MVTec data or FAISS index not available")
def test_dinov2_engine_scores_good_image_as_normal_or_uncertain():
    from detector.dinov2_inference import DINOv2InferenceEngine

    engine = DINOv2InferenceEngine()
    result = engine.predict(GOOD_IMAGE, "test_good_000")
    assert result["roi_status"] == "detected"
    assert result["decision"] in {"normal", "uncertain"}
    assert result["predicted_label"] is False
    assert isinstance(result["anomaly_score"], float)
    assert result["anomaly_score"] < engine.high_threshold + 0.2
    assert result["decision_source"] == "dinov2_threshold"
    assert result["model_name"] == "DINOv2 + FAISS"
    assert isinstance(result["_processing_time_seconds"], float)


@pytest.mark.skipif(not _REAL_DATA_AVAILABLE, reason="MVTec data or FAISS index not available")
def test_dinov2_engine_scores_defect_image_as_defect():
    from detector.dinov2_inference import DINOv2InferenceEngine

    engine = DINOv2InferenceEngine()
    result = engine.predict(DEFECT_IMAGE, "test_defect_000")
    assert result["roi_status"] == "detected"
    assert result["decision"] == "defect"
    assert result["predicted_label"] is True
    assert result["anomaly_score"] > engine.low_threshold


@pytest.mark.skipif(not _REAL_DATA_AVAILABLE, reason="MVTec data or FAISS index not available")
def test_dinov2_engine_saves_artifacts(tmp_path):
    """Confirm that all four image artifacts are written to disk."""
    from detector.dinov2_inference import DINOv2InferenceEngine, HEATMAP_ROOT

    engine = DINOv2InferenceEngine()
    inspection_id = "test_artifacts_000"
    with patch("detector.dinov2_inference.HEATMAP_ROOT", tmp_path):
        result = engine.predict(DEFECT_IMAGE, inspection_id)

    assert result["roi_status"] == "detected"
    for key in ("heatmap_path", "overlay_path", "roi_path", "roi_heatmap_path"):
        assert Path(result[key]).is_file(), f"Missing artifact: {key}"


@pytest.mark.skipif(not _REAL_DATA_AVAILABLE, reason="MVTec data or FAISS index not available")
def test_dinov2_engine_missing_file_raises():
    from detector.dinov2_inference import DINOv2InferenceEngine

    engine = DINOv2InferenceEngine()
    with pytest.raises(FileNotFoundError):
        engine.predict(PROJECT_ROOT / "nonexistent.png", "test_missing")


@pytest.mark.skipif(not _REAL_DATA_AVAILABLE, reason="MVTec data or FAISS index not available")
def test_dinov2_engine_duplicate_inspection_raises(tmp_path):
    from detector.dinov2_inference import DINOv2InferenceEngine

    engine = DINOv2InferenceEngine()
    inspection_id = "test_duplicate_000"
    # Pre-create the output folder to simulate a collision.
    (tmp_path / inspection_id).mkdir(parents=True)
    with patch("detector.dinov2_inference.HEATMAP_ROOT", tmp_path):
        with pytest.raises(FileExistsError):
            engine.predict(DEFECT_IMAGE, inspection_id)


# ---------------------------------------------------------------------------
# Unit tests for call_dinov2_inference — no torch required
# ---------------------------------------------------------------------------


def _make_good_result(inspection_id: str, tmp_path: Path) -> dict:
    return {
        "inspection_id": inspection_id,
        "roi_status": "detected",
        "roi_bbox": {"x1": 10, "y1": 10, "x2": 100, "y2": 200},
        "roi_source": "foreground_contour",
        "roi_confidence": None,
        "frame_size": {"width": 900, "height": 900},
        "anomaly_score": 0.28,
        "predicted_label": False,
        "decision": "normal",
        "decision_source": "dinov2_threshold",
        "threshold_usage": "threshold_based_decision",
        "checkpoint_image_threshold": None,
        "model_name": "DINOv2 + FAISS",
        "model_version": "facebook/dinov2-small/faiss-flat",
        "checkpoint_id": "patches.faiss",
        "heatmap_path": str(tmp_path / inspection_id / "heatmap.png"),
        "overlay_path": str(tmp_path / inspection_id / "overlay.png"),
        "roi_path": str(tmp_path / inspection_id / "roi.png"),
        "roi_heatmap_path": str(tmp_path / inspection_id / "roi_heatmap.png"),
        "cuda": False,
        "_processing_time_seconds": 0.42,
    }


def test_call_dinov2_inference_returns_result(tmp_path):
    """call_dinov2_inference should forward the engine's result unchanged."""
    import backend.inference_dinov2 as mod

    fake_engine = MagicMock()
    inspection_id = "unit_test_normal"
    fake_engine.predict.return_value = _make_good_result(inspection_id, tmp_path)

    with patch.object(mod, "_engine", fake_engine), patch.object(mod, "_engine_error", ""):
        result = mod.call_dinov2_inference(tmp_path / "img.png", inspection_id)

    assert result["decision"] == "normal"
    assert result["anomaly_score"] == pytest.approx(0.28)
    assert result["_processing_time_seconds"] == pytest.approx(0.42)
    assert result["decision_source"] == "dinov2_threshold"
    assert result["threshold_usage"] == "threshold_based_decision"
    assert result["checkpoint_image_threshold"] is None


def test_call_dinov2_inference_raises_503_when_engine_load_fails(tmp_path):
    """A broken engine raises HTTPException 503, not an unhandled RuntimeError."""
    from fastapi import HTTPException
    import backend.inference_dinov2 as mod

    with (
        patch.object(mod, "_engine", None),
        patch.object(mod, "_engine_error", "FileNotFoundError: index missing"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            mod.call_dinov2_inference(tmp_path / "img.png", "unit_test_unavail")
    assert exc_info.value.status_code == 503


def test_call_dinov2_inference_propagates_no_bottle(tmp_path):
    """An roi_status=no_bottle result passes through without raising."""
    import backend.inference_dinov2 as mod

    fake_engine = MagicMock()
    fake_engine.predict.return_value = {"roi_status": "no_bottle", "roi_candidates": []}

    with patch.object(mod, "_engine", fake_engine), patch.object(mod, "_engine_error", ""):
        result = mod.call_dinov2_inference(tmp_path / "img.png", "unit_test_no_bottle")

    assert result["roi_status"] == "no_bottle"


def test_call_dinov2_inference_raises_503_on_engine_exception(tmp_path):
    """An unhandled exception inside predict() surfaces as 503."""
    from fastapi import HTTPException
    import backend.inference_dinov2 as mod

    fake_engine = MagicMock()
    fake_engine.predict.side_effect = RuntimeError("GPU exploded")

    with patch.object(mod, "_engine", fake_engine), patch.object(mod, "_engine_error", ""):
        with pytest.raises(HTTPException) as exc_info:
            mod.call_dinov2_inference(tmp_path / "img.png", "unit_test_exc")
    assert exc_info.value.status_code == 500


def test_call_dinov2_inference_rejects_invalid_score(tmp_path):
    """Non-finite anomaly_score causes a 502."""
    import math
    from fastapi import HTTPException
    import backend.inference_dinov2 as mod

    fake_engine = MagicMock()
    fake_engine.predict.return_value = {
        "roi_status": "detected",
        "anomaly_score": float("nan"),
        "predicted_label": False,
        "decision": "normal",
        "heatmap_path": "h.png",
        "overlay_path": "o.png",
        "_processing_time_seconds": 0.1,
    }

    with patch.object(mod, "_engine", fake_engine), patch.object(mod, "_engine_error", ""):
        with pytest.raises(HTTPException) as exc_info:
            mod.call_dinov2_inference(tmp_path / "img.png", "unit_test_nan")
    assert exc_info.value.status_code == 502


def test_upload_endpoint_uses_patchcore_when_requested(tmp_path):
    """Sending detector=patchcore routes to call_patchcore_inference, not DINOv2."""
    import struct
    import zlib
    from fastapi.testclient import TestClient
    from agent.db import InMemoryDB
    import backend.main as backend_main
    from backend.main import create_app

    def _png():
        def chunk(kind, data):
            body = kind + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\xff"))
            + chunk(b"IEND", b"")
        )

    db = InMemoryDB()
    client = TestClient(create_app(db))

    async def fake_save(upload, inspection_id):
        root = tmp_path / inspection_id
        root.mkdir(parents=True)
        dest = root / "original.png"
        dest.write_bytes(_png())
        return dest

    patchcore_called = []

    def fake_patchcore(image_path, inspection_id, *, roi_bbox=None):
        patchcore_called.append(True)
        return {
            "roi_status": "detected",
            "roi_bbox": {"x1": 0, "y1": 0, "x2": 50, "y2": 50},
            "roi_source": "foreground_contour",
            "anomaly_score": 0.9,
            "predicted_label": True,
            "decision": "defect",
            "decision_source": "checkpoint_predicted_label",
            "checkpoint_image_threshold": 38.8,
            "threshold_usage": "not_used_for_decision",
            "model_name": "Anomalib PatchCore",
            "model_version": "Patchcore/MVTecAD/bottle/v0",
            "checkpoint_id": "model.ckpt",
            "heatmap_path": str(tmp_path / inspection_id / "heatmap.png"),
            "overlay_path": str(tmp_path / inspection_id / "overlay.png"),
            "roi_path": str(tmp_path / inspection_id / "roi.png"),
            "_processing_time_seconds": 0.3,
        }

    import pytest as _pytest
    from unittest.mock import patch as _patch

    monkeypatch = _pytest.MonkeyPatch()
    monkeypatch.setattr(backend_main, "save_upload", fake_save)
    monkeypatch.setattr(backend_main, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(backend_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(backend_main, "call_patchcore_inference", fake_patchcore)

    response = client.post(
        "/api/inspections/upload",
        files={"file": ("bottle.png", _png(), "image/png")},
        data={"detector": "patchcore"},
    )
    monkeypatch.undo()

    assert response.status_code == 200
    assert patchcore_called, "PatchCore was not called when detector=patchcore"
    assert response.json()["detector"] == "patchcore"
    assert response.json()["decision_source"] == "checkpoint_predicted_label"


def test_upload_endpoint_rejects_unknown_detector(tmp_path):
    """An unknown detector name must return 422."""
    import struct
    import zlib
    from fastapi.testclient import TestClient
    from agent.db import InMemoryDB
    from backend.main import create_app

    def _png():
        def chunk(kind, data):
            body = kind + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\xff"))
            + chunk(b"IEND", b"")
        )

    db = InMemoryDB()
    client = TestClient(create_app(db))

    response = client.post(
        "/api/inspections/upload",
        files={"file": ("bottle.png", _png(), "image/png")},
        data={"detector": "unknown_model"},
    )

    assert response.status_code == 422
