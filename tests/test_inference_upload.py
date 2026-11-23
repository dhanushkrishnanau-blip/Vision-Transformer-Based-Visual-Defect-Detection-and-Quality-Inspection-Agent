"""Tests for validated upload storage and the PatchCore HTTP boundary."""

import asyncio
import io
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from fastapi import HTTPException, UploadFile

import backend.inference_upload as inference_upload


def _png_fixture() -> bytes:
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


def _inference_response(**overrides) -> requests.Response:
    body = {
        "anomaly_score": 0.934,
        "predicted_label": True,
        "decision": "defect",
        "heatmap_path": "demo_data/heatmaps/inspections/test/heatmap.png",
        "overlay_path": "demo_data/heatmaps/inspections/test/overlay.png",
        **overrides,
    }
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(body).encode("utf-8")
    return response


def test_call_patchcore_sends_absolute_path_and_separate_timeouts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    image_path = tmp_path / "original.png"
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _inference_response()

    monkeypatch.setattr(inference_upload.requests, "post", fake_post)
    result = inference_upload.call_patchcore_inference(image_path, "inspection-123")

    assert len(calls) == 1
    url, options = calls[0]
    assert url == "http://127.0.0.1:8001/predict"
    assert options["json"] == {
        "image_path": str(image_path.resolve()),
        "inspection_id": "inspection-123",
    }
    assert options["timeout"] == (
        inference_upload.INFERENCE_CONNECT_TIMEOUT_SECONDS,
        inference_upload.INFERENCE_READ_TIMEOUT_SECONDS,
    )
    assert result["anomaly_score"] == 0.934
    assert result["_processing_time_seconds"] >= 0


def test_call_patchcore_sends_manual_roi_when_provided(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    received = []
    monkeypatch.setattr(
        inference_upload.requests,
        "post",
        lambda _url, **options: (received.append(options["json"]) or _inference_response()),
    )
    roi_bbox = {"x1": 0.1, "y1": 0.2, "x2": 0.8, "y2": 0.9}

    inference_upload.call_patchcore_inference(
        tmp_path / "frame.png",
        "inspection-123",
        roi_bbox=roi_bbox,
    )

    assert received == [
        {
            "image_path": str((tmp_path / "frame.png").resolve()),
            "inspection_id": "inspection-123",
            "roi_bbox": roi_bbox,
        }
    ]


@pytest.mark.parametrize("roi_status", ["no_bottle", "multiple_bottles"])
def test_call_patchcore_accepts_roi_rejection_without_prediction_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    roi_status: str,
) -> None:
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(
        {"roi_status": roi_status, "roi_candidates": []}
    ).encode("utf-8")
    monkeypatch.setattr(
        inference_upload.requests,
        "post",
        lambda *_args, **_kwargs: response,
    )

    result = inference_upload.call_patchcore_inference(
        tmp_path / "frame.png",
        "inspection-123",
    )

    assert result["roi_status"] == roi_status


def test_call_patchcore_rejects_unknown_roi_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        inference_upload.requests,
        "post",
        lambda *_args, **_kwargs: _inference_response(roi_status="unknown"),
    )

    with pytest.raises(HTTPException) as error:
        inference_upload.call_patchcore_inference(
            tmp_path / "frame.png",
            "inspection-123",
        )

    assert error.value.status_code == 502


def test_call_patchcore_over_local_http_with_stubbed_prediction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            received.append(json.loads(self.rfile.read(length)))
            body = json.dumps(
                {
                    "anomaly_score": 0.2218,
                    "predicted_label": False,
                    "decision": "normal",
                    "heatmap_path": "demo_data/heatmaps/inspections/test/heatmap.png",
                    "overlay_path": "demo_data/heatmaps/inspections/test/overlay.png",
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(
        "PATCHCORE_INFERENCE_URL",
        f"http://127.0.0.1:{server.server_port}",
    )
    image_path = tmp_path / "original.png"
    try:
        result = inference_upload.call_patchcore_inference(
            image_path,
            "inspection-http-test",
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert received == [
        {
            "image_path": str(image_path.resolve()),
            "inspection_id": "inspection-http-test",
        }
    ]
    assert result["anomaly_score"] == 0.2218
    assert result["predicted_label"] is False
    assert result["decision"] == "normal"


@pytest.mark.parametrize(
    ("failure", "expected_status"),
    [
        (requests.ConnectTimeout("connection timed out"), 503),
        (requests.ReadTimeout("inference timed out"), 504),
        (requests.ConnectionError("service unavailable"), 503),
    ],
)
def test_call_patchcore_maps_http_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    failure: requests.RequestException,
    expected_status: int,
) -> None:
    def fail_request(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(inference_upload.requests, "post", fail_request)

    with pytest.raises(HTTPException) as error:
        inference_upload.call_patchcore_inference(
            tmp_path / "original.png",
            "inspection-123",
        )

    assert error.value.status_code == expected_status


def test_call_patchcore_rejects_non_finite_scores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        inference_upload.requests,
        "post",
        lambda *_args, **_kwargs: _inference_response(anomaly_score=float("inf")),
    )

    with pytest.raises(HTTPException) as error:
        inference_upload.call_patchcore_inference(
            tmp_path / "original.png",
            "inspection-123",
        )

    assert error.value.status_code == 502


def test_call_patchcore_preserves_inference_busy_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    response = requests.Response()
    response.status_code = 429
    response._content = b'{"detail":"PatchCore is processing another frame."}'
    monkeypatch.setattr(
        inference_upload.requests,
        "post",
        lambda *_args, **_kwargs: response,
    )

    with pytest.raises(HTTPException) as error:
        inference_upload.call_patchcore_inference(
            tmp_path / "original.png",
            "inspection-123",
        )

    assert error.value.status_code == 429


def test_save_upload_validates_image_and_rejects_traversal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    if inference_upload.Image is None:
        pytest.skip("Optional Pillow image validation is unavailable.")
    upload_root = tmp_path / "uploads"
    monkeypatch.setattr(inference_upload, "UPLOAD_ROOT", upload_root)

    destination = asyncio.run(
        inference_upload.save_upload(
            UploadFile(filename="bottle.png", file=io.BytesIO(_png_fixture())),
            "inspection-123",
        )
    )
    assert destination == upload_root / "inspection-123" / "original.png"
    assert destination.read_bytes() == _png_fixture()

    with pytest.raises(HTTPException) as error:
        asyncio.run(
            inference_upload.save_upload(
                UploadFile(filename="bottle.png", file=io.BytesIO(_png_fixture())),
                "..\\..\\outside",
            )
        )
    assert error.value.status_code == 400
    assert not (tmp_path / "outside").exists()
