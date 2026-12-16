"""A small render is drawn where the full one that replaces it goes, though each rounds its crop to its own pixels."""

from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest
import wgpu
from PyQt6.QtGui import QImage

from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.gpu_widget import GPUCanvasWidget
from negpy.desktop.view.canvas.overlay import CanvasOverlay
from negpy.domain.interfaces import PipelineContext
from negpy.features.geometry.models import GeometryConfig
from negpy.features.geometry.processor import CropProcessor, GeometryProcessor
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.kernel.system.config import render_scale_factor
from negpy.services.view.stand_in import StandIn, stand_in

FULL, SMALL = (2003, 3001), (1067, 1600)
RECT = (0.40123, 0.3517, 0.6231, 0.6011)
VIEW_W, VIEW_H = 600, 400


def _render(geometry, shape, frame):
    """(crop, its ROI) of ``frame(x, y)``, x and y from 0 to 1 over a ``shape`` buffer."""
    h, w = shape
    y, x = np.meshgrid((np.arange(h, dtype=np.float32) + 0.5) / h, (np.arange(w, dtype=np.float32) + 0.5) / w, indexing="ij")
    context = PipelineContext(original_size=shape, scale_factor=render_scale_factor(shape), process_mode="C41")
    out = CropProcessor(geometry).process(GeometryProcessor(geometry).process(frame(x, y), context), context)
    return np.ascontiguousarray(out), context.active_roi


def _placed(geometry, small, roi):
    return stand_in(geometry, SMALL, FULL, roi, (small.shape[1], small.shape[0]))


@pytest.mark.parametrize(
    "geometry",
    [
        GeometryConfig(),
        GeometryConfig(crop_rect=RECT),
        GeometryConfig(crop_rect=RECT, rotation=1, flip_horizontal=True),
        GeometryConfig(crop_rect=RECT, autocrop_offset=9),
        GeometryConfig(fine_rotation=2.0, crop_to_valid=True),
        GeometryConfig(autocrop_offset=7, rotation=3),
    ],
)
def test_a_small_pixel_lands_on_the_same_spot_of_the_full_render(geometry):
    def position(x, y):
        return np.dstack([x * FULL[1], y * FULL[0], x])

    (full, _), (small, roi) = (_render(geometry, shape, position) for shape in (FULL, SMALL))
    placed = _placed(geometry, small, roi)
    assert placed.size == (full.shape[1], full.shape[0])
    left, top, right, bottom = placed.covers
    for i, j in ((0.2, 0.3), (0.5, 0.5), (0.8, 0.9)):
        row, col = int(i * small.shape[0]), int(j * small.shape[1])
        x = (left + (col + 0.5) / small.shape[1] * (right - left)) * full.shape[1] - 0.5
        y = (top + (row + 0.5) / small.shape[0] * (bottom - top)) * full.shape[0] - 0.5
        x0, y0 = int(x), int(y)
        corners, (fx, fy) = full[y0 : y0 + 2, x0 : x0 + 2, :2], (x - x0, y - y0)
        there = (corners[0, 0] * (1 - fx) + corners[0, 1] * fx) * (1 - fy) + (corners[1, 0] * (1 - fx) + corners[1, 1] * fx) * fy
        np.testing.assert_allclose(small[row, col, :2], there, atol=0.2)


def test_nothing_is_placed_that_is_not_the_crop_alone():
    crop = GeometryConfig(crop_rect=RECT)
    small, roi = _render(crop, SMALL, lambda x, y: np.dstack([x, y, x]))
    h, w = small.shape[:2]
    assert stand_in(crop, SMALL, FULL, roi, (w, h)) is not None
    assert stand_in(crop, SMALL, FULL, roi, (w + 20, h + 20)) is None, "a border"
    assert stand_in(crop, SMALL, SMALL, roi, (w, h)) is None, "the full render itself"
    assert stand_in(crop, SMALL, FULL, tuple(v + 1 for v in roi), (w, h)) is None, "another crop of that size"
    assert stand_in(replace(crop, crop_rect=None), SMALL, FULL, roi, (w, h)) is None, "a crop found during the render"


# ---- the canvas ----


def _waves(x, y):
    return np.dstack([0.5 + 0.4 * np.sin(x * 260), 0.5 + 0.4 * np.sin(y * 190), np.ones_like(x)])


def _qt_view(zoom):
    overlay = CanvasOverlay(AppState())
    overlay.resize(VIEW_W, VIEW_H)
    overlay._draw_ui = lambda _painter: None
    overlay.zoom_level = zoom

    def draw(buffer, placed):
        overlay.update_buffer(buffer, "sRGB", stand_in=placed)
        image = QImage(VIEW_W, VIEW_H, QImage.Format.Format_RGBA8888)
        image.fill(0)
        overlay.render(image)
        return np.frombuffer(image.constBits().asstring(image.sizeInBytes()), np.uint8).reshape(VIEW_H, VIEW_W, 4)[..., :3].astype(int)

    return draw


def _gpu_view(zoom):
    gpu = GPUDevice.get()
    if not gpu.is_available:
        pytest.skip("GPU not available")
    widget = GPUCanvasWidget()
    widget.canvas.request_draw = lambda *_args: None
    target = gpu.device.create_texture(
        size=(VIEW_W, VIEW_H, 1), format="rgba8unorm", usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
    )
    context = MagicMock(get_current_texture=lambda: target, get_preferred_format=lambda _adapter: "rgba8unorm")
    widget.canvas.get_context = lambda _kind: context
    widget.initialize_gpu(gpu.device, None)
    widget.zoom = zoom

    def draw(buffer, placed):
        texture = GPUTexture(buffer.shape[1], buffer.shape[0])
        texture.upload(buffer)
        widget.update_texture(texture, placed)
        widget._draw_frame()
        layout = {"offset": 0, "bytes_per_row": VIEW_W * 4, "rows_per_image": VIEW_H}
        data = gpu.device.queue.read_texture({"texture": target}, layout, (VIEW_W, VIEW_H, 1))
        return np.frombuffer(data, np.uint8).reshape(VIEW_H, VIEW_W, 4)[..., :3].astype(int)

    return draw


@pytest.mark.parametrize("zoom", [1.0, 2.5])
@pytest.mark.parametrize("view", [_qt_view, _gpu_view])
def test_the_picture_stays_still_when_the_full_render_replaces_the_small_one(qapp, view, zoom):
    crop = GeometryConfig(crop_rect=RECT)
    (full, _), (small, roi) = (_render(crop, shape, _waves) for shape in (FULL, SMALL))
    draw = view(zoom)
    want, fitted, placed = draw(full, None), draw(small, None), draw(small, _placed(crop, small, roi))

    def change(drawn):
        return np.abs(drawn - want)[..., :2].mean()

    assert change(placed) < 0.2 * change(fitted)
    np.testing.assert_array_equal(placed[..., 2] > 127, want[..., 2] > 127, "the outline moved")


def test_tools_and_masks_take_the_place_of_the_full_render(qapp):
    overlay = CanvasOverlay(AppState())
    overlay.resize(VIEW_W, VIEW_H)
    overlay.update_buffer(np.zeros((300, 500, 3), np.float32), "sRGB")
    want = overlay._view_rect
    overlay.update_buffer(np.zeros((79, 131, 3), np.float32), "sRGB", stand_in=StandIn((500, 300), (0.0, 0.0, 0.99, 1.01)))
    assert overlay._view_rect == want
    overlay.update_buffer(np.zeros((79, 131, 3), np.float32), "sRGB")
    assert overlay._view_rect != want


@pytest.mark.parametrize("border", [0.0, 0.05])
def test_the_window_hands_the_placement_of_a_borderless_picture_to_the_canvas(border):
    from negpy.desktop.view.main_window import MainWindow

    state = AppState()
    state.uploaded_files, state.gpu_enabled = [{}], False
    state.config = replace(state.config, finish=replace(state.config.finish, border_size=border))
    buffer, placed = np.zeros((20, 30, 3), np.float32), StandIn((300, 200), (0.0, 0.0, 1.0, 1.0))
    state.last_metrics = {"base_positive": buffer, "stand_in": placed}
    window = MagicMock(state=state)
    window.controller.display_transform_params.return_value = ("Adobe RGB", None, None)
    MainWindow._on_image_updated(window)
    call = window.canvas.update_buffer.call_args
    assert (call.args[0].shape != buffer.shape) == bool(border)
    assert call.kwargs["stand_in"] is (None if border else placed)
