"""The render thread's part of a drag frame: when it is asked for its draw, and what it draws and reads."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from negpy.desktop.view.canvas.drag_picture import DragPicture, Drawing
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.rendering.gpu_engine import GPUEngine

_DRAWING = Drawing((8, 4), b"", None, (0.0, 0.0, 0.0))


class _Surface:
    def __init__(self) -> None:
        self.drawn: list = []

    def draw(self, view, drawing) -> None:
        self.drawn.append(view)

    def read(self, into):
        return into


def _texture(width=30, height=20):
    return SimpleNamespace(width=width, height=height, view=object(), draw_lock=threading.Lock())


@pytest.mark.parametrize("size, rect, drawn", [((30, 20), (1, 1, 9, 9), True), ((31, 20), (1, 1, 9, 9), False), ((30, 20), None, False)])
def test_a_frame_laid_out_otherwise_is_left_to_the_canvas(size, rect, drawn):
    surface, memory, texture = _Surface(), np.zeros(1), _texture(*size)
    picture = DragPicture(surface, _DRAWING, (30, 20, (1, 1, 9, 9)), memory)
    picture.draw(texture, rect)
    picture.fetch()
    assert surface.drawn == ([texture.view] if drawn else [])
    assert (picture.texture is texture) is drawn and (picture.bitmap is memory) is drawn
    assert picture.memory is memory, "the canvas gets it back either way"


def test_a_destroy_waits_for_the_draw():
    held, texture = [], _texture()
    surface = _Surface()
    surface.draw = lambda *_: held.append(texture.draw_lock.locked())
    DragPicture(surface, _DRAWING, (30, 20, None), None).draw(texture, None)
    assert held == [True] and not texture.draw_lock.locked()


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
def test_the_engine_hands_out_its_output_before_it_waits(monkeypatch):
    engine, order = GPUEngine(), []
    wait = engine._readback_metrics
    monkeypatch.setattr(engine, "_readback_metrics", lambda *a, **kw: (order.append("wait"), wait(*a, **kw))[1])
    image = np.random.default_rng(1).random((60, 90, 3), np.float32)
    try:
        texture, metrics = engine.process_to_texture(image, WorkspaceConfig(), on_output=lambda *output: order.append(output))
        assert order[-2:] == [(texture, metrics["content_rect"]), "wait"] and order.count("wait") >= 1
    finally:
        engine.cleanup()
