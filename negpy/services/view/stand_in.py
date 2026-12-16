from typing import NamedTuple, Optional, Tuple

from negpy.domain.types import ROI
from negpy.features.geometry.logic import crop_roi
from negpy.features.geometry.models import GeometryConfig
from negpy.kernel.system.config import render_scale_factor


class StandIn(NamedTuple):
    """Where a small render lies in the full one it stands in for. Each rounds its crop to its own
    pixels, so the two hold slightly different parts of the frame."""

    size: Tuple[int, int]  # (width, height) of the full render
    covers: Tuple[float, float, float, float]  # the small one's left, top, right and bottom in it, 0 to 1


def stand_in(
    geometry: GeometryConfig,
    shape: Tuple[int, int],
    full_shape: Tuple[int, int],
    roi: Optional[ROI],
    size: Tuple[int, int],
) -> Optional[StandIn]:
    """The ``StandIn`` for the render of a ``shape`` buffer, of crop ``roi`` and (width, height) ``size``,
    where a ``full_shape`` one follows. None when it holds more or less than its crop: a border, or an
    Auto Crop that each render finds on its own."""
    if shape == full_shape:
        return None
    if geometry.rotation % 2:
        shape, full_shape = shape[::-1], full_shape[::-1]
    (top, bottom, left, right), full = (crop_roi(geometry, *s, render_scale_factor(s)) for s in (shape, full_shape))
    if size != (right - left, bottom - top) or (roi is not None and tuple(roi) != (top, bottom, left, right)):
        return None
    (h, w), (full_h, full_w) = shape, full_shape
    y, x, height, width = full[0] / full_h, full[2] / full_w, (full[1] - full[0]) / full_h, (full[3] - full[2]) / full_w
    if width <= 0 or height <= 0:
        return None
    return StandIn(
        (full[3] - full[2], full[1] - full[0]),
        ((left / w - x) / width, (top / h - y) / height, (right / w - x) / width, (bottom / h - y) / height),
    )
