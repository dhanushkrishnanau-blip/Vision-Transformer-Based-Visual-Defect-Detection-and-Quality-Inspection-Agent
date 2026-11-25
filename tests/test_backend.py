"""FastAPI endpoint tests using only the in-memory database."""

import struct
import zlib
from base64 import b64decode

import pytest
from fastapi.testclient import TestClient

from agent.db import InMemoryDB
from backend import inference_dinov2, inference_upload
import backend.main as backend_main
from backend.main import create_app


@pytest.fixture(autouse=True)
def mock_ollama_for_backend_tests(monkeypatch) -> None:
    from agent import graph

    monkeypatch.setattr(
        graph,
        "classify_inspection",
        lambda metadata: {
            "defect_type": metadata["rule_defect_type"],
            "rationale": "Mocked subtype refinement.",
        },
    )


def _png_fixture() -> bytes:
    """Build a minimal valid PNG for isolated image-response tests."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\xff"))
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def database() -> InMemoryDB:
    db = InMemoryDB()
    broken = db.upsert_inspection(
        {
            "image_path": "bottle/test/good/000.png",
            "heatmap_path": "good/000.png",
            "score": 0.8,
            "decision": "defect",
        }
    )
    pending = db.upsert_inspection(
        {
            "image_path": "bottle/test/good/001.png",
            "heatmap_path": "good/001.png",
            "score": 0.6,
            "decision": "uncertain",
        }
    )
    unsafe = db.upsert_inspection(
        {
            "image_path": "../../README.md",
            "heatmap_path": "../thresholds.json",
            "score": 0.9,
            "decision": "defect",
        }
    )
    db.create_ticket(
        {
            "inspection_id": broken["id"],
            "defect_type": "broken_or_chipped_bottle",
            "severity": "high",
            "procedure_text": "Hold and inspect safely.",
            "status": "open",
        }
    )
    db.add_review(
        {
            "inspection_id": pending["id"],
            "reason": "Manual confirmation needed.",
            "reviewer_label": "",
            "notes": "",
            "reviewed_at": None,
        }
    )
    db.add_review(
        {
            "inspection_id": unsafe["id"],
            "reason": "Unsafe path fixture.",
            "reviewer_label": "",
            "notes": "",
            "reviewed_at": None,
        }
    )
    db.log(
        {
            "inspection_id": broken["id"],
            "step": "classify",
            "tool_name": "agent",
            "input_summary": "score",
            "output_summary": "defect",
            "created_at": "2026-01-01T00:00:00Z",
        }
    )
    db.log(
        {
            "inspection_id": broken["id"],
            "step": "ticket",
            "tool_name": "agent",
            "input_summary": "procedure",
            "output_summary": "created",
            "created_at": "2026-01-02T00:00:00Z",
        }
    )
    return db


@pytest.fixture
def client(database: InMemoryDB) -> TestClient:
    return TestClient(create_app(database))


def test_health_and_overview(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHBOARD_OFFLINE", raising=False)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "offline": False}

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    assert overview.json()["total_inspections"] == 3
    assert overview.json()["normal"] == 0
    assert overview.json()["uncertain"] == 1
    assert overview.json()["defect"] == 2
    assert overview.json()["open_tickets"] == 1
    assert overview.json()["pending_reviews"] == 2
    assert "low_threshold" in overview.json()["thresholds"]


def test_legacy_unreviewed_agent_placeholder_is_pending() -> None:
    db = InMemoryDB()
    inspection = db.upsert_inspection(
        {
            "image_path": "bottle/test/good/002.png",
            "heatmap_path": "good/002.png",
            "score": 0.6,
            "decision": "uncertain",
        }
    )
    db.add_review(
        {
            "inspection_id": inspection["id"],
            "reason": "Needs manual review.",
            "reviewer_label": "quality_control",
            "notes": "",
            "reviewed_at": None,
        }
    )
    client = TestClient(create_app(db))

    assert len(client.get("/api/reviews?pending=true").json()) == 1
    assert client.get("/api/overview").json()["pending_reviews"] == 1

    # The same legacy label is not pending after a reviewer timestamp exists.
    db.reviews[0]["reviewed_at"] = "2026-11-10T00:00:00Z"
    assert client.get("/api/reviews?pending=true").json() == []
    assert client.get("/api/overview").json()["pending_reviews"] == 0


def test_offline_mode_seeds_database_from_demo_csv(monkeypatch) -> None:
    monkeypatch.setenv("DASHBOARD_OFFLINE", "1")
    application = create_app()
    client = TestClient(application)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "offline": True}
    assert application.state.database is None
    assert client.get("/api/overview").json()["total_inspections"] == 83
    assert isinstance(application.state.database, InMemoryDB)


def test_offline_seed_does_not_call_ollama(monkeypatch) -> None:
    from agent import graph

    def fail_if_called(_metadata):
        raise AssertionError("Offline demo seeding must not call Ollama.")

    monkeypatch.setenv("DASHBOARD_OFFLINE", "1")
    monkeypatch.setattr(graph, "classify_inspection", fail_if_called)
    client = TestClient(create_app())

    response = client.get("/api/overview")

    assert response.status_code == 200
    assert response.json()["total_inspections"] == 83
    assert response.json()["open_tickets"] > 0


def test_upload_inspection_mocked_inference(
    client: TestClient,
    database: InMemoryDB,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(backend_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(backend_main, "DATA_ROOT", tmp_path / "data" / "mvtec")

    async def fake_save_upload(upload, inspection_id):
        upload_root = tmp_path / "data" / "mvtec" / "bottle" / "inspections" / inspection_id
        upload_root.mkdir(parents=True)
        destination = upload_root / "original.png"
        destination.write_bytes(_png_fixture())
        return destination

    monkeypatch.setattr(backend_main, "save_upload", fake_save_upload)
    monkeypatch.setattr(
        backend_main,
        "call_dinov2_inference",
        lambda image_path, inspection_id, *, roi_bbox=None: {
            "inspection_id": inspection_id,
            "anomaly_score": 0.512,
            "predicted_label": True,
            "decision": "defect",
            "decision_source": "dinov2_threshold",
            "checkpoint_image_threshold": None,
            "threshold_usage": "threshold_based_decision",
            "model_name": "DINOv2 + FAISS",
            "model_version": "facebook/dinov2-small/faiss-flat",
            "checkpoint_id": "patches.faiss",
            "heatmap_path": str(
                tmp_path / "demo_data" / "heatmaps" / "inspections" / inspection_id / "heatmap.png"
            ),
            "overlay_path": str(
                tmp_path / "demo_data" / "heatmaps" / "inspections" / inspection_id / "overlay.png"
            ),
            "roi_path": str(
                tmp_path / "demo_data" / "heatmaps" / "inspections" / inspection_id / "roi.png"
            ),
            "roi_heatmap_path": str(
                tmp_path / "demo_data" / "heatmaps" / "inspections" / inspection_id / "roi_heatmap.png"
            ),
            "roi_status": "detected",
            "roi_bbox": {"x1": 10, "y1": 20, "x2": 30, "y2": 50},
            "roi_source": "foreground_contour",
            "roi_confidence": None,
            "_processing_time_seconds": 0.25,
        },
    )

    response = client.post(
        "/api/inspections/upload",
        files={"file": ("bottle.png", _png_fixture(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "bottle.png"
    assert body["anomaly_score"] == 0.512
    assert body["predicted_label"] is True
    assert body["decision"] == "defect"
    assert body["detector"] == "dinov2"
    assert body["status"] == "completed"
    assert body["original_url"].startswith("/api/images/original/")
    assert body["heatmap_url"].startswith("/api/images/heatmap/")
    assert body["overlay_url"].startswith("/api/images/overlay/")
    assert body["roi_url"].startswith("/api/images/roi/")
    assert body["roi_bbox"] == {"x1": 10, "y1": 20, "x2": 30, "y2": 50}
    assert body["checkpoint_image_threshold"] is None
    assert body["threshold_usage"] == "threshold_based_decision"
    assert body["decision_source"] == "dinov2_threshold"
    assert body["processing_time_seconds"] == 0.25
    assert len(database.list_inspections()) == 4


def test_upload_returns_service_unavailable(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    async def fake_save_upload(upload, inspection_id):
        upload_root = tmp_path / "bottle" / "inspections" / inspection_id
        upload_root.mkdir(parents=True)
        destination = upload_root / "original.png"
        destination.write_bytes(_png_fixture())
        return destination

    def unavailable(image_path, inspection_id, **_kwargs):
        raise backend_main.HTTPException(
            status_code=503,
            detail="DINOv2 inference is unavailable.",
        )

    monkeypatch.setattr(backend_main, "save_upload", fake_save_upload)
    monkeypatch.setattr(backend_main, "call_dinov2_inference", unavailable)

    response = client.post(
        "/api/inspections/upload",
        files={"file": ("bottle.png", _png_fixture(), "image/png")},
    )

    assert response.status_code == 503


def test_live_frame_without_roi_bbox_reaches_patchcore_for_auto_detection(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Omitting roi_bbox triggers YOLO auto-detection — inference must be called."""
    monkeypatch.setattr(backend_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        backend_main,
        "UPLOAD_ROOT",
        tmp_path / "data" / "mvtec" / "bottle" / "inspections",
    )
    monkeypatch.setattr(
        backend_main,
        "HEATMAP_ROOT",
        tmp_path / "demo_data" / "heatmaps",
    )
    received_roi: list = []

    async def fake_save_upload(_upload, inspection_id):
        source_folder = backend_main.UPLOAD_ROOT / inspection_id
        source_folder.mkdir(parents=True)
        source = source_folder / "original.jpg"
        source.write_bytes(_png_fixture())
        return source

    def fake_inference(image_path, inspection_id, *, roi_bbox, read_timeout_seconds):
        received_roi.append(roi_bbox)
        output_folder = backend_main.HEATMAP_ROOT / "inspections" / inspection_id
        output_folder.mkdir(parents=True)
        for name in ("heatmap.png", "overlay.png", "roi.png"):
            (output_folder / name).write_bytes(_png_fixture())
        return {
            "roi_status": "detected",
            "roi_bbox": {"x1": 50, "y1": 50, "x2": 850, "y2": 850},
            "roi_source": "yolo_detection",
            "roi_confidence": 0.87,
            "frame_size": {"width": 900, "height": 900},
            "anomaly_score": 0.21,
            "predicted_label": False,
            "decision": "normal",
            "heatmap_path": str(
                backend_main.HEATMAP_ROOT / "inspections" / inspection_id / "heatmap.png"
            ),
            "overlay_path": str(
                backend_main.HEATMAP_ROOT / "inspections" / inspection_id / "overlay.png"
            ),
            "roi_path": str(
                backend_main.HEATMAP_ROOT / "inspections" / inspection_id / "roi.png"
            ),
            "_processing_time_seconds": 0.18,
        }

    monkeypatch.setattr(backend_main, "save_upload", fake_save_upload)
    monkeypatch.setattr(backend_main, "call_patchcore_inference", fake_inference)

    response = client.post(
        "/api/live-inspections/frame",
        files={"file": ("live-frame.jpg", _png_fixture(), "image/jpeg")},
        # No roi_bbox field — auto-detect mode
    )

    assert response.status_code == 200
    assert received_roi == [None], "Auto-detect mode must pass roi_bbox=None to PatchCore"
    body = response.json()
    assert body["roi_source"] == "yolo_detection"
    assert body["roi_confidence"] == pytest.approx(0.87)
    assert body["decision"] == "normal"


def test_live_frame_rejects_malformed_roi_bbox_json(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """An invalid roi_bbox string must be rejected before inference."""
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(backend_main, "UPLOAD_ROOT", upload_root)

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("Malformed roi_bbox must not reach PatchCore.")

    monkeypatch.setattr(backend_main, "save_upload", should_not_run)
    monkeypatch.setattr(backend_main, "call_patchcore_inference", should_not_run)

    response = client.post(
        "/api/live-inspections/frame",
        files={"file": ("live-frame.jpg", _png_fixture(), "image/jpeg")},
        data={"roi_bbox": "not-valid-json"},
    )

    assert response.status_code == 422
    assert not upload_root.exists()


def test_live_frame_returns_images_without_creating_inspection_records(
    client: TestClient,
    database: InMemoryDB,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(backend_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        backend_main,
        "UPLOAD_ROOT",
        tmp_path / "data" / "mvtec" / "bottle" / "inspections",
    )
    monkeypatch.setattr(
        backend_main,
        "HEATMAP_ROOT",
        tmp_path / "demo_data" / "heatmaps",
    )
    before = (
        len(database.list_inspections()),
        len(database.list_tickets()),
        len(database.list_reviews()),
        len(database.list_log()),
    )

    async def fake_save_upload(_upload, inspection_id):
        source_folder = backend_main.UPLOAD_ROOT / inspection_id
        source_folder.mkdir(parents=True)
        source = source_folder / "original.jpg"
        source.write_bytes(_png_fixture())
        return source

    def fake_inference(
        image_path,
        inspection_id,
        *,
        roi_bbox,
        read_timeout_seconds,
    ):
        assert image_path.is_file()
        assert roi_bbox == {"x1": 0.1, "y1": 0.2, "x2": 0.8, "y2": 0.9}
        assert read_timeout_seconds == backend_main.LIVE_INFERENCE_READ_TIMEOUT_SECONDS
        output_folder = backend_main.HEATMAP_ROOT / "inspections" / inspection_id
        output_folder.mkdir(parents=True)
        heatmap = output_folder / "heatmap.png"
        overlay = output_folder / "overlay.png"
        roi = output_folder / "roi.png"
        heatmap.write_bytes(_png_fixture())
        overlay.write_bytes(_png_fixture())
        roi.write_bytes(_png_fixture())
        return {
            "roi_status": "detected",
            "roi_bbox": {"x1": 0, "y1": 0, "x2": 1, "y2": 1},
            "roi_source": "manual",
            "frame_size": {"width": 1, "height": 1},
            "anomaly_score": 0.83,
            "predicted_label": True,
            "decision": "defect",
            "heatmap_path": heatmap.relative_to(tmp_path).as_posix(),
            "overlay_path": overlay.relative_to(tmp_path).as_posix(),
            "roi_path": roi.relative_to(tmp_path).as_posix(),
            "_processing_time_seconds": 0.42,
        }

    monkeypatch.setattr(backend_main, "save_upload", fake_save_upload)
    monkeypatch.setattr(backend_main, "call_patchcore_inference", fake_inference)

    response = client.post(
        "/api/live-inspections/frame",
        files={"file": ("live-frame.jpg", _png_fixture(), "image/jpeg")},
        data={"roi_bbox": '{"x1":0.1,"y1":0.2,"x2":0.8,"y2":0.9}'},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["anomaly_score"] == 0.83
    assert body["predicted_label"] is True
    assert body["decision"] == "defect"
    assert body["processing_time_seconds"] == 0.42
    assert b64decode(body["heatmap_data_url"].split(",", 1)[1]) == _png_fixture()
    assert b64decode(body["overlay_data_url"].split(",", 1)[1]) == _png_fixture()
    assert b64decode(body["roi_data_url"].split(",", 1)[1]) == _png_fixture()
    assert body["roi_bbox"] == {"x1": 0, "y1": 0, "x2": 1, "y2": 1}
    assert body["roi_source"] == "manual"
    assert before == (
        len(database.list_inspections()),
        len(database.list_tickets()),
        len(database.list_reviews()),
        len(database.list_log()),
    )
    assert list(backend_main.UPLOAD_ROOT.iterdir()) == []
    assert list((backend_main.HEATMAP_ROOT / "inspections").iterdir()) == []


@pytest.mark.parametrize(
    "roi_status",
    ["no_bottle", "multiple_bottles"],
)
def test_live_frame_reports_roi_rejection_without_stopping_as_http_error(
    client: TestClient,
    database: InMemoryDB,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    roi_status: str,
) -> None:
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(inference_upload, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(backend_main, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(backend_main, "HEATMAP_ROOT", tmp_path / "heatmaps")
    before = len(database.list_inspections())

    async def fake_save_upload(_upload, inspection_id):
        frame_root = upload_root / inspection_id
        frame_root.mkdir(parents=True)
        frame = frame_root / "original.jpg"
        frame.write_bytes(_png_fixture())
        return frame

    monkeypatch.setattr(backend_main, "save_upload", fake_save_upload)
    monkeypatch.setattr(
        backend_main,
        "call_patchcore_inference",
        lambda *_args, **_kwargs: {
            "roi_status": roi_status,
            "roi_candidates": [],
        },
    )

    response = client.post(
        "/api/live-inspections/frame",
        files={"file": ("live-frame.jpg", _png_fixture(), "image/jpeg")},
        data={"roi_bbox": '{"x1":0.1,"y1":0.2,"x2":0.8,"y2":0.9}'},
    )

    assert response.status_code == 200
    assert response.json()["roi_status"] == roi_status
    assert response.json()["roi_candidates"] == []
    assert len(database.list_inspections()) == before
    assert list(upload_root.iterdir()) == []


def test_uploaded_image_with_no_bottle_is_rejected_and_cleaned(
    client: TestClient,
    database: InMemoryDB,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(inference_upload, "UPLOAD_ROOT", upload_root)

    async def fake_save_upload(_upload, inspection_id):
        frame_root = upload_root / inspection_id
        frame_root.mkdir(parents=True)
        frame = frame_root / "original.png"
        frame.write_bytes(_png_fixture())
        return frame

    monkeypatch.setattr(backend_main, "save_upload", fake_save_upload)
    monkeypatch.setattr(
        backend_main,
        "call_dinov2_inference",
        lambda *_args, **_kwargs: {
            "roi_status": "no_bottle",
            "roi_candidates": [],
        },
    )
    before = len(database.list_inspections())

    response = client.post(
        "/api/inspections/upload",
        files={"file": ("frame.png", _png_fixture(), "image/png")},
    )

    assert response.status_code == 422
    assert "No safe ROI" in response.json()["detail"]
    assert len(database.list_inspections()) == before
    assert list(upload_root.iterdir()) == []


def test_live_frame_rejects_unsupported_image_before_inference(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(inference_upload, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(backend_main, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(backend_main, "HEATMAP_ROOT", tmp_path / "heatmaps")

    def inference_should_not_run(*_args, **_kwargs):
        raise AssertionError("Invalid live frame must not reach PatchCore.")

    monkeypatch.setattr(
        backend_main,
        "call_patchcore_inference",
        inference_should_not_run,
    )

    response = client.post(
        "/api/live-inspections/frame",
        files={"file": ("frame.gif", b"GIF89a", "image/gif")},
        data={"roi_bbox": '{"x1":0.1,"y1":0.2,"x2":0.8,"y2":0.9}'},
    )

    assert response.status_code == 415
    assert not upload_root.exists()


def test_live_frame_rejects_visualization_path_escape_and_cleans_upload(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    project_root = tmp_path / "project"
    upload_root = project_root / "data" / "mvtec" / "bottle" / "inspections"
    heatmap_root = project_root / "demo_data" / "heatmaps"
    outside_image = tmp_path / "outside.png"
    outside_image.write_bytes(_png_fixture())
    monkeypatch.setattr(backend_main, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(backend_main, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(backend_main, "HEATMAP_ROOT", heatmap_root)

    async def fake_save_upload(_upload, inspection_id):
        source_folder = upload_root / inspection_id
        source_folder.mkdir(parents=True)
        source = source_folder / "original.jpg"
        source.write_bytes(_png_fixture())
        return source

    def fake_inference(_image_path, inspection_id, **_kwargs):
        output_folder = heatmap_root / "inspections" / inspection_id
        output_folder.mkdir(parents=True)
        overlay = output_folder / "overlay.png"
        overlay.write_bytes(_png_fixture())
        return {
            "anomaly_score": 0.5,
            "predicted_label": False,
            "decision": "normal",
            "heatmap_path": str(outside_image),
            "overlay_path": overlay.relative_to(project_root).as_posix(),
            "_processing_time_seconds": 0.1,
        }

    monkeypatch.setattr(backend_main, "save_upload", fake_save_upload)
    monkeypatch.setattr(backend_main, "call_patchcore_inference", fake_inference)

    response = client.post(
        "/api/live-inspections/frame",
        files={"file": ("live-frame.jpg", _png_fixture(), "image/jpeg")},
        data={"roi_bbox": '{"x1":0.1,"y1":0.2,"x2":0.8,"y2":0.9}'},
    )

    assert response.status_code == 502
    assert outside_image.read_bytes() == _png_fixture()
    assert list(upload_root.iterdir()) == []
    assert list((heatmap_root / "inspections").iterdir()) == []


@pytest.mark.parametrize(
    ("offline_value", "expected_offline"),
    [(None, False), ("1", True)],
)
def test_health_does_not_initialize_database(
    monkeypatch: pytest.MonkeyPatch,
    offline_value: str | None,
    expected_offline: bool,
) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Health must not initialize the database.")

    monkeypatch.setattr(backend_main, "_get_database", fail_if_called)
    monkeypatch.setattr(backend_main, "_seed_offline_database", fail_if_called)
    if offline_value is None:
        monkeypatch.delenv("DASHBOARD_OFFLINE", raising=False)
    else:
        monkeypatch.setenv("DASHBOARD_OFFLINE", offline_value)

    client = TestClient(create_app())
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "offline": expected_offline}


def test_inspections_list_filter_detail_and_pagination(client: TestClient) -> None:
    filtered = client.get("/api/inspections?decision=uncertain&limit=1&offset=0")
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert len(filtered.json()["items"]) == 1

    detail = client.get("/api/inspections/1")
    assert detail.status_code == 200
    assert detail.json()["ticket"]["id"] == detail.json()["tickets"][0]["id"]
    assert len(detail.json()["tickets"]) == 1
    assert [row["step"] for row in detail.json()["decision_log"]] == ["classify", "ticket"]
    assert client.get("/api/inspections/9999").status_code == 404


def test_roi_image_is_available_for_saved_inspections(
    client: TestClient,
    database: InMemoryDB,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(backend_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        backend_main,
        "HEATMAP_ROOT",
        tmp_path / "demo_data" / "heatmaps",
    )
    inspection = database.upsert_inspection(
        {
            "image_path": "bottle/test/good/roi-route.png",
            "heatmap_path": "demo_data/heatmaps/inspections/roi-route/heatmap.png",
            "score": 0.1,
            "decision": "normal",
        }
    )
    roi_path = backend_main.HEATMAP_ROOT / "inspections" / "roi-route" / "roi.png"
    roi_path.parent.mkdir(parents=True)
    roi_path.write_bytes(_png_fixture())

    detail = client.get(f"/api/inspections/{inspection['id']}")
    response = client.get(f"/api/images/roi/{inspection['id']}")

    assert detail.status_code == 200
    assert detail.json()["roi_available"] is True
    assert response.status_code == 200
    assert response.content == _png_fixture()


def test_ticket_filters_and_status_update(client: TestClient) -> None:
    tickets = client.get(
        "/api/tickets?status=open&severity=high&defect_type=broken_or_chipped_bottle"
    )
    assert tickets.status_code == 200
    assert len(tickets.json()) == 1

    updated = client.patch("/api/tickets/4", json={"status": "in_progress"})
    assert updated.status_code == 200
    assert updated.json()["status"] == "in_progress"
    assert client.patch("/api/tickets/4", json={"status": "invalid"}).status_code == 422


def test_reviews_pending_and_resolve_defect_without_duplicate_ticket(
    client: TestClient,
    database: InMemoryDB,
) -> None:
    pending = client.get("/api/reviews?pending=true")
    assert pending.status_code == 200
    assert len(pending.json()) == 2

    first = client.post(
        "/api/reviews/5/resolve",
        json={"reviewer_label": "defect", "notes": "Confirmed on the line."},
    )
    assert first.status_code == 200
    assert first.json()["review"]["reviewer_label"] == "defect"
    assert first.json()["review"]["reviewed_at"]
    assert first.json()["ticket"] is not None
    ticket_count = len(database.list_tickets())

    second = client.post(
        "/api/reviews/5/resolve",
        json={"reviewer_label": "defect", "notes": "Confirmed again."},
    )
    assert second.status_code == 200
    assert len(database.list_tickets()) == ticket_count
    assert client.get("/api/reviews?pending=true").json().__len__() == 1

    normal = client.post(
        "/api/reviews/6/resolve",
        json={"reviewer_label": "normal", "notes": "Looks acceptable."},
    )
    assert normal.status_code == 200
    assert normal.json()["ticket"] is None
    assert client.post(
        "/api/reviews/999/resolve",
        json={"reviewer_label": "normal", "notes": ""},
    ).status_code == 404


def test_report_json_and_html_include_inspection_id(client: TestClient) -> None:
    report = client.get("/api/reports/4")
    assert report.status_code == 200
    inspection_id = report.json()["inspection_id"]

    html_report = client.get("/api/reports/4/html")
    assert html_report.status_code == 200
    assert html_report.headers["content-type"].startswith("text/html")
    assert f"Inspection ID:</strong> {inspection_id}" in html_report.text
    assert "data:image/png;base64," in html_report.text
    assert "Corrective procedure" in html_report.text
    assert "Decision log" in html_report.text


def test_image_streams_and_path_traversal_is_rejected(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    image_root = tmp_path
    image_path = image_root / "bottle" / "test" / "good" / "000.png"
    image_path.parent.mkdir(parents=True)
    image_bytes = _png_fixture()
    image_path.write_bytes(image_bytes)
    monkeypatch.setattr(backend_main, "DATA_ROOT", image_root)

    original = client.get("/api/images/original/1")
    heatmap = client.get("/api/images/heatmap/1")
    assert original.status_code == 200
    assert original.headers["content-type"] == "image/png"
    assert original.content == image_bytes
    assert heatmap.status_code == 200
    assert heatmap.headers["content-type"] == "image/png"

    unsafe_original = client.get("/api/images/original/3")
    unsafe_heatmap = client.get("/api/images/heatmap/3")
    assert unsafe_original.status_code == 404
    assert unsafe_heatmap.status_code == 404


def test_backend_serves_frontend_index_and_fallback(monkeypatch, tmp_path) -> None:
    (tmp_path / "index.html").write_text(
        "<!doctype html><title>InspectAI test frontend</title>",
        encoding="utf-8",
    )
    monkeypatch.setattr(backend_main, "FRONTEND_DIST", tmp_path)
    client = TestClient(create_app(InMemoryDB()))

    assert "InspectAI test frontend" in client.get("/").text
    assert "InspectAI test frontend" in client.get("/inspections").text
