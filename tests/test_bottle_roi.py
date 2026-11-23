"""Tests for manual ROI validation and contour-box geometry."""

from types import SimpleNamespace

import pytest

from detector.bottle_roi import (
    expand_bbox,
    normalized_bbox_to_pixels,
    select_bottle_roi,
)


def test_normalized_bbox_maps_to_pixel_coordinates() -> None:
    assert normalized_bbox_to_pixels(
        {"x1": 0.1, "y1": 0.2, "x2": 0.8, "y2": 0.9},
        (200, 100),
    ) == (20, 20, 160, 90)


@pytest.mark.parametrize(
    "bbox",
    [
        {"x1": -0.1, "y1": 0, "x2": 0.8, "y2": 1},
        {"x1": 0, "y1": 0, "x2": 1.1, "y2": 1},
        {"x1": 0.5, "y1": 0, "x2": 0.5, "y2": 1},
        {"x1": 0, "y1": 0, "x2": float("nan"), "y2": 1},
        {"x1": 0, "y1": 0, "x2": True, "y2": 1},
    ],
)
def test_normalized_bbox_rejects_invalid_coordinates(
    bbox: dict[str, float],
) -> None:
    with pytest.raises(ValueError):
        normalized_bbox_to_pixels(bbox, (100, 100))


def test_expand_bbox_adds_margin_and_clips_to_image() -> None:
    assert expand_bbox(
        (100, 50, 300, 450),
        (640, 480),
        padding_fraction=0.1,
    ) == (80, 10, 320, 480)


def test_manual_selection_uses_validated_source_box() -> None:
    image = SimpleNamespace(size=(640, 480))
    selected = select_bottle_roi(
        image,
        {"x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.8},
    )

    assert selected.bbox == (64, 96, 576, 384)
    assert selected.source == "manual"
