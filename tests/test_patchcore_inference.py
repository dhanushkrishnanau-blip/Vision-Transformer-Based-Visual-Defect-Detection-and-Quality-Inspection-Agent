"""Optional GPU integration test for PatchCore inference.

Ordinary pytest runs skip this test. Run it only in E:\\GenAI-CUDA-Test
with RUN_PATCHCORE_GPU_TEST=1 after the implementation is already loaded.
"""

import os
from pathlib import Path

import pytest


def test_real_cuda_checkpoint_prediction(tmp_path: Path) -> None:
    if os.getenv("RUN_PATCHCORE_GPU_TEST") != "1":
        pytest.skip("Set RUN_PATCHCORE_GPU_TEST=1 only in the CUDA environment.")

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    from detector.patchcore_inference import (
        PatchcoreInferenceEngine,
        PatchcoreInferenceError,
        _as_bool,
        _as_float,
        _tensor_or_array,
    )

    source = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "mvtec"
        / "bottle"
        / "test"
        / "broken_large"
        / "000.png"
    )
    if not source.is_file():
        pytest.skip("MVTec bottle test image is unavailable.")

    try:
        _as_float(float("nan"))
    except PatchcoreInferenceError:
        pass
    else:
        pytest.fail("_as_float accepted a non-finite score.")

    assert _as_bool(True) is True
    assert _as_bool(False) is False

    engine = PatchcoreInferenceEngine(use_cuda=True)
    assert engine.health()["cuda"] is True
    assert engine.image_threshold is not None

    inspection_id = f"audit-{tmp_path.name}"
    result = engine.predict(source, inspection_id)

    assert isinstance(result["anomaly_score"], float)
    assert isinstance(result["predicted_label"], bool)
    assert result["cuda"] is True
    assert isinstance(result["anomaly_mask"], (list, type(None)))
    heatmap = Path(result["heatmap_path"])
    overlay = Path(result["overlay_path"])
    assert heatmap.is_file()
    assert overlay.is_file()

    anomaly_map = _tensor_or_array(
        pytest.importorskip("numpy").zeros((2, 2), dtype="float32")
    )
    assert anomaly_map.shape == (2, 2)


@pytest.mark.skipif(
    os.getenv("RUN_PATCHCORE_GPU_TEST") != "1",
    reason="Set RUN_PATCHCORE_GPU_TEST=1 only in the CUDA environment.",
)
def test_real_cuda_checkpoint_prediction(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    from detector.patchcore_inference import PatchcoreInferenceEngine

    source = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "mvtec"
        / "bottle"
        / "test"
        / "broken_large"
        / "000.png"
    )
    if not source.is_file():
        pytest.skip("MVTec bottle test image is unavailable.")

    inspection_id = f"audit-{tmp_path.name}"
    engine = PatchcoreInferenceEngine(use_cuda=True)
    result = engine.predict(source, inspection_id)

    assert isinstance(result["anomaly_score"], float)
    assert isinstance(result["predicted_label"], bool)
    assert result["cuda"] is True
    assert isinstance(result["anomaly_mask"], (list, type(None)))
    heatmap = Path(result["heatmap_path"])
    overlay = Path(result["overlay_path"])
    assert heatmap.is_file()
    assert overlay.is_file()
