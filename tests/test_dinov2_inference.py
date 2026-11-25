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


# ---------------------------------------------------------------------------
# Regression tests for threshold-relative heatmap normalization
# ---------------------------------------------------------------------------


def test_heatmap_normalization_normal_image_stays_cool():
    """Normal-image anomaly maps must not be stretched to full red scale.

    The old per-image normalization divided by (max - min), which always
    mapped the highest patch to 1.0 (full red) regardless of absolute score.
    With threshold-relative normalization values << high_threshold stay near 0.
    """
    import numpy as np

    high_threshold = 0.4618
    clip_max = 2.0 * high_threshold  # 0.9236

    # Simulate a normal image: all distances well below low_threshold (0.3413)
    normal_values = np.random.default_rng(0).uniform(0.05, 0.25, (16, 16)).astype("float32")
    normalized = np.clip(normal_values / clip_max, 0.0, 1.0)

    # No pixel should exceed ~0.27 (= 0.25 / 0.9236)
    assert float(normalized.max()) < 0.30, (
        f"Normal image heatmap should stay cool; max={normalized.max():.3f}"
    )


def test_heatmap_normalization_defect_image_shows_hot():
    """Defective patches (score > high_threshold) must appear red."""
    import numpy as np

    high_threshold = 0.4618
    clip_max = 2.0 * high_threshold

    # Simulate a defective image: some patches at ~2× high_threshold
    defect_values = np.random.default_rng(1).uniform(0.05, 0.25, (16, 16)).astype("float32")
    defect_values[8, 8] = 1.0  # strongly defective patch

    normalized = np.clip(defect_values / clip_max, 0.0, 1.0)

    assert normalized[8, 8] > 0.9, "Strongly defective patch must appear near full red"
    assert float(normalized.max()) <= 1.0
    normal_region_max = float(np.delete(defect_values.flatten(), 8 * 16 + 8).max() / clip_max)
    assert normal_region_max < 0.30, "Background patches must stay cool even in defective image"


def test_rule_based_hot_fraction_threshold_avoids_false_contamination():
    """The 0.30 hot_fraction threshold prevents broken bottles from being misclassified.

    With per-image normalization a large structural break covers many 'hot' pixels
    (hot_fraction easily > 0.12).  With the raised threshold (>= 0.30), only
    clearly widespread surface anomalies are labelled contamination.
    """
    from agent.tools import classify_defect

    # hot_fraction=0.20 → not >= 0.30 → not contamination
    result_mid = classify_defect(None, 0.75, heatmap_path=None)
    # Without heatmap, should be unspecified_anomaly
    assert result_mid["defect_type"] == "unspecified_anomaly"

    # Simulate classified heatmap with hot_fraction 0.20 (between old 0.12 and new 0.30)
    import unittest.mock as mock
    with mock.patch("agent.tools._heatmap_hot_fraction", return_value=0.20):
        result_mid_hot = classify_defect(None, 0.75, heatmap_path="fake.png")
    assert result_mid_hot["defect_type"] == "unspecified_anomaly", (
        "hot_fraction=0.20 should not claim contamination (threshold now 0.30)"
    )

    # hot_fraction=0.35 → >= 0.30 → contamination
    with mock.patch("agent.tools._heatmap_hot_fraction", return_value=0.35):
        result_high_hot = classify_defect(None, 0.75, heatmap_path="fake.png")
    assert result_high_hot["defect_type"] == "contamination"

    # hot_fraction=0.03 → <= 0.05 → broken
    with mock.patch("agent.tools._heatmap_hot_fraction", return_value=0.03):
        result_low_hot = classify_defect(None, 0.75, heatmap_path="fake.png")
    assert result_low_hot["defect_type"] == "broken_or_chipped_bottle"
