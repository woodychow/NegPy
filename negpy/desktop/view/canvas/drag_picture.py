"""A drag's frames, drawn as the canvas shows them by the thread that renders them.

A draw the canvas starts itself comes late in a drag: the next render is on the GPU by then, and the
draw waits behind it. The histogram does not, so the photo trails it."""

from typing import Any, NamedTuple, Optional, Tuple

import numpy as np
import wgpu  # type: ignore

from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

UNIFORM_FLOATS = 56


class Drawing(NamedTuple):
    """All that decides a draw's pixels apart from the picture: two equal ones look the same."""

    size: Tuple[int, int]
    uniforms: bytes
    lut: Any
    background: Tuple[float, float, float]


class CanvasPainter:
    """The canvas's shader and what it binds. No Qt in it: the render thread uses it too."""

    def __init__(self, device: Any, pipeline: Any, layout: Any, sampler: Any, no_picture: Any, no_frame: Any) -> None:
        self.device = device
        self._pipeline = pipeline
        self._layout = layout
        self._sampler = sampler
        self.no_picture = no_picture
        self._no_frame = no_frame

    def bind(self, picture: Any, before: Any, uniforms: Any, lut: Any) -> Any:
        """An image comes as a texture view or, from an RgbFrame, as a buffer. The other binding takes a dummy."""
        frame, before_frame = (isinstance(view, wgpu.GPUBuffer) for view in (picture, before))
        return self.device.create_bind_group(
            layout=self._layout,
            entries=[
                {"binding": 0, "resource": self.no_picture if frame else picture},
                {"binding": 1, "resource": {"buffer": uniforms, "offset": 0, "size": 4 * UNIFORM_FLOATS}},
                {"binding": 2, "resource": lut},
                {"binding": 3, "resource": self._sampler},
                {"binding": 4, "resource": self.no_picture if before_frame else before},
                {"binding": 5, "resource": picture if frame else self._no_frame},
                {"binding": 6, "resource": before if before_frame else self._no_frame},
            ],
        )

    def encode(self, target: Any, background: Tuple[float, float, float], bind_group: Optional[Any]) -> Any:
        """An encoder with the draw in it, or with the background alone."""
        encoder = self.device.create_command_encoder()
        render_pass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": target.create_view(),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                    "clear_value": (*background, 1),
                }
            ]
        )
        if bind_group is not None:
            render_pass.set_pipeline(self._pipeline)
            render_pass.set_bind_group(0, bind_group)
            render_pass.draw(4, 1, 0, 0)
        render_pass.end()
        return encoder


class DragSurface:
    """What the render thread draws into and reads back. Its renders run one at a time, so their pictures share it."""

    def __init__(self, painter: CanvasPainter, texture_format: str) -> None:
        self.painter = painter
        self._format = texture_format
        self._size = (0, 0)
        self._target: Any = None
        self._staging: Any = None
        self._stride = 0
        self._uniforms = painter.device.create_buffer(size=4 * UNIFORM_FLOATS, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)

    def _fit(self, size: Tuple[int, int]) -> None:
        if size == self._size:
            return
        self._size = (0, 0)  # until both are there
        device, (w, h) = self.painter.device, size
        self._target = device.create_texture(
            size=(w, h, 1), format=self._format, usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
        )
        self._stride = (w * 4 + 255) & ~255
        self._staging = device.create_buffer(size=self._stride * h, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        self._size = size

    def draw(self, picture: Any, drawing: Drawing) -> None:
        self._fit(drawing.size)
        w, h = drawing.size
        queue = self.painter.device.queue
        queue.write_buffer(self._uniforms, 0, drawing.uniforms)
        encoder = self.painter.encode(
            self._target, drawing.background, self.painter.bind(picture, self.painter.no_picture, self._uniforms, drawing.lut)
        )
        encoder.copy_texture_to_buffer(
            {"texture": self._target}, {"buffer": self._staging, "bytes_per_row": self._stride, "rows_per_image": h}, (w, h, 1)
        )
        queue.submit([encoder.finish()])

    def read(self, into: Optional[np.ndarray]) -> np.ndarray:
        w, h = self._size
        if into is None or into.shape != (h, w, 4):
            into = np.empty((h, w, 4), np.uint8)
        self._staging.map_sync(wgpu.MapMode.READ)
        try:
            rows = np.frombuffer(self._staging.read_mapped(copy=False), np.uint8, count=self._stride * h)
            np.copyto(into, rows.reshape(h, self._stride)[:, : w * 4].reshape(h, w, 4))
        finally:
            self._staging.unmap()
        return into


class DragPicture:
    """One frame of a drag on its way to the canvas. The canvas makes it before the render, the render thread
    fills it, and the canvas shows it if its view is still the same then."""

    def __init__(self, surface: DragSurface, drawing: Drawing, picture: Tuple[int, int, Any], memory: Optional[np.ndarray]) -> None:
        self.drawing = drawing
        self.texture: Any = None
        self.bitmap: Optional[np.ndarray] = None
        self._surface = surface
        # Width, height and content rect the drawing is for.
        self._picture = picture
        self.memory = memory

    def draw(self, texture: Any, content_rect: Any) -> None:
        """Queue the draw behind the passes that make *texture*. Without one the canvas draws the frame itself."""
        if (texture.width, texture.height, content_rect) != self._picture:
            return
        try:
            with texture.draw_lock:
                self._surface.draw(texture.view, self.drawing)
            self.texture = texture
        except Exception:
            logger.debug("a drag frame was not drawn ahead", exc_info=True)

    def fetch(self) -> None:
        """Wait for the draw and copy it out."""
        if self.texture is None:
            return
        try:
            self.bitmap = self.memory = self._surface.read(self.memory)
        except Exception:
            logger.debug("a drag frame was not read back", exc_info=True)
