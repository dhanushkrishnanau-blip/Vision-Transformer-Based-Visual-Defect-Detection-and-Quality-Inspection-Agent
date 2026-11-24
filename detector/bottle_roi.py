"""Manual and bright-background ROI extraction for bottle inspection."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class BottleROI:
    """A selected bottle region in the original image's pixel coordinates."""

    bbox: tuple[int, int, int, int]
    source: str
    confidence: float | None = None

    def as_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.bbox
        return {
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "source": self.source,
            "confidence": self.confidence,
        }


class NoBottleDetectedError(ValueError):
    """Raised when a safe ROI cannot be identified."""


class MultipleBottlesDetectedError(ValueError):
    """Raised when foreground segmentation finds multiple large objects."""

    def __init__(self, rois: Sequence[BottleROI]) -> None:
        self.rois = tuple(rois)
        super().__init__("Multiple foreground objects were detected.")


def normalized_bbox_to_pixels(
    bbox: Mapping[str, Any],
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Validate a normalized rectangle and convert it to source-image pixels."""
    image_width, image_height = image_size
    if image_width < 1 or image_height < 1:
        raise ValueError("Image dimensions must be positive.")
    if not isinstance(bbox, Mapping) or set(bbox) != {"x1", "y1", "x2", "y2"}:
        raise ValueError("ROI must contain x1, y1, x2 and y2.")

    coordinates = []
    for key in ("x1", "y1", "x2", "y2"):
        value = bbox[key]
        if isinstance(value, bool):
            raise ValueError("ROI coordinates must be finite numbers.")
        try:
            coordinate = float(value)
        except (TypeError, ValueError):
            raise ValueError("ROI coordinates must be finite numbers.") from None
        if not isfinite(coordinate) or not 0 <= coordinate <= 1:
            raise ValueError("ROI coordinates must be between zero and one.")
        coordinates.append(coordinate)

    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROI must have positive width and height.")
    return (
        max(0, floor(x1 * image_width)),
        max(0, floor(y1 * image_height)),
        min(image_width, ceil(x2 * image_width)),
        min(image_height, ceil(y2 * image_height)),
    )


def expand_bbox(
    bbox: Sequence[float],
    image_size: tuple[int, int],
    padding_fraction: float = 0.025,
) -> tuple[int, int, int, int]:
    """Add a small clipped margin around a contour-derived object box."""
    if len(bbox) != 4:
        raise ValueError("A bottle box must contain four coordinates.")
    image_width, image_height = image_size
    if image_width < 1 or image_height < 1:
        raise ValueError("Image dimensions must be positive.")
    if not isfinite(padding_fraction) or padding_fraction < 0:
        raise ValueError("ROI padding must be a finite non-negative value.")

    coordinates = tuple(float(value) for value in bbox)
    if not all(isfinite(value) for value in coordinates):
        raise ValueError("Bottle box coordinates must be finite.")
    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bottle box must have positive width and height.")

    padding_x = (x2 - x1) * padding_fraction
    padding_y = (y2 - y1) * padding_fraction
    left = max(0, floor(x1 - padding_x))
    top = max(0, floor(y1 - padding_y))
    right = min(image_width, ceil(x2 + padding_x))
    bottom = min(image_height, ceil(y2 + padding_y))
    if right <= left or bottom <= top:
        raise ValueError("Bottle box does not overlap the image.")
    return left, top, right, bottom


def _foreground_roi(image: Any) -> BottleROI:
    import cv2
    import numpy as np

    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    edge_width = max(1, round(min(width, height) * 0.05))
    edges = (
        gray[:edge_width, :],
        gray[-edge_width:, :],
        gray[:, :edge_width],
        gray[:, -edge_width:],
    )
    if min(float(np.mean(edge >= 245)) for edge in edges) < 0.85:
        raise NoBottleDetectedError(
            "Automatic ROI needs a bright, unobstructed background; select the bottle manually."
        )

    _, foreground = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contours = list(contours)
    if not contours:
        raise NoBottleDetectedError("No foreground object was found.")

    contours.sort(key=cv2.contourArea, reverse=True)
    largest_area = cv2.contourArea(contours[0])
    significant = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= largest_area * 0.2
    ]
    if len(significant) > 1:
        rois = []
        for contour in significant:
            x, y, box_width, box_height = cv2.boundingRect(contour)
            rois.append(
                BottleROI(
                    expand_bbox(
                        (x, y, x + box_width, y + box_height),
                        (width, height),
                    ),
                    "foreground_contour",
                )
            )
        raise MultipleBottlesDetectedError(rois)

    x, y, box_width, box_height = cv2.boundingRect(contours[0])
    bbox = expand_bbox(
        (x, y, x + box_width, y + box_height),
        (width, height),
    )
    roi_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    if roi_area < width * height * 0.02 or roi_area >= width * height * 0.98:
        raise NoBottleDetectedError("Foreground segmentation did not isolate a safe ROI.")
    return BottleROI(bbox, "foreground_contour")


def select_bottle_roi(
    image: Any,
    normalized_bbox: Mapping[str, Any] | None = None,
) -> BottleROI:
    """Use a supplied user selection or a validated bright-background contour."""
    if normalized_bbox is not None:
        return BottleROI(
            normalized_bbox_to_pixels(normalized_bbox, image.size),
            "manual",
        )
    return _foreground_roi(image)
