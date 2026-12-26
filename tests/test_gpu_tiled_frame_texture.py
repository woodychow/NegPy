"""A tiled preview can stay on the GPU: its tiles go into one packed RGB frame, which the canvas draws."""

import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import negpy_core
import numpy as np
import pytest

from negpy.desktop.workers.render import RenderTask, RenderWorker
from negpy.domain.models import WorkspaceConfig
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, RgbFrame, UploadRing
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.rendering import gpu_engine
from negpy.services.rendering.gpu_engine import GPUEngine

needs_gpu = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

H, W = 300, 420
IMG = np.random.default_rng(0).uniform(0.2, 0.6, (H, W, 3)).astype(np.float32)
PLAIN = WorkspaceConfig()
CROPPED = replace(PLAIN, geometry=replace(PLAIN.geometry, rotation=1, crop_rect=(0.06, 0.05, 0.93, 0.96)))
BORDER = replace(CROPPED, finish=replace(PLAIN.finish, border_size=1.5, border_bottom_weight=1.6, border_color="#3366cc"))
PAPER = replace(BORDER, export=replace(PLAIN.export, paper_aspect_ratio="5:4"))


@pytest.fixture
def engine():
    engine = GPUEngine()
    with patch.object(gpu_engine, "TILE_SIZE_LOW_VRAM", 128), patch.object(gpu_engine, "TILING_THRESHOLD_PX", 1):
        yield engine
    engine.destroy_all()


def _frame(pixels):
    """``pixels`` as an RgbFrame."""
    frame = RgbFrame(pixels.shape[1], pixels.shape[0])
    GPUDevice.get().device.queue.write_buffer(frame.view, 0, np.ascontiguousarray(pixels, np.float32))
    return frame


def _render(engine, settings=PLAIN, img=IMG, **kwargs):
    return engine.process(img, settings, memory_bounded=True, render_size_ref=float(max(img.shape)), **kwargs)


@needs_gpu
@pytest.mark.parametrize(("settings", "tolerance"), [(PLAIN, 0.0), (CROPPED, 0.0), (BORDER, 1e-6), (PAPER, 1e-6)])
def test_the_frame_holds_the_pixels_host_memory_would(engine, settings, tolerance):
    host, host_metrics = _render(engine, settings)
    frame, metrics = _render(engine, settings, tiled_to_texture=True)
    assert isinstance(host, np.ndarray) and isinstance(frame, RgbFrame)
    np.testing.assert_allclose(frame.read_rgb(), host, rtol=0, atol=tolerance)
    assert frame.view.size == host.nbytes
    assert metrics["base_positive"] is frame
    assert not frame.pooled
    assert all(tex.pooled for tex in engine._tex_cache.values())
    assert metrics["content_rect"] == host_metrics["content_rect"]


@needs_gpu
def test_a_border_shows_on_a_square_frame_too(engine):
    """Its paper is as large as the frame, so the sizes alone do not tell that there is a border."""
    settings = replace(PLAIN, finish=replace(PLAIN.finish, border_size=1.5, border_color="#3366cc"))
    host, _ = _render(engine, settings, IMG[:, :H])
    frame, _ = _render(engine, settings, IMG[:, :H], tiled_to_texture=True)
    assert host.shape == (H, H, 3)
    np.testing.assert_allclose(frame.read_rgb(), host, rtol=0, atol=1e-6)


@needs_gpu
def test_a_later_render_leaves_the_shown_frame_alone_and_its_last_reference_frees_it(engine):
    shown, metrics = _render(engine, tiled_to_texture=True)
    before = shown.read_rgb()
    darker = replace(PLAIN, exposure=replace(PLAIN.exposure, density=PLAIN.exposure.density + 0.3))
    after, _ = _render(engine, darker, tiled_to_texture=True)
    engine.cleanup()
    assert not np.array_equal(after.read_rgb(), before)
    np.testing.assert_array_equal(shown.read_rgb(), before)

    gone = weakref.ref(shown)
    gc.disable()
    try:
        del shown, metrics
        assert gone() is None
    finally:
        gc.enable()


@needs_gpu
@pytest.mark.parametrize("to_texture", [True, False])
def test_a_few_upload_buffers_serve_the_tiles_and_go_with_the_textures_of_unpadded_ones(engine, to_texture):
    order = []
    pool, ring = engine._release_texture_pool, UploadRing.release
    with (
        patch.object(engine, "_release_texture_pool", lambda *args: (order.append("textures"), pool(*args))),
        patch.object(UploadRing, "release", lambda self: (order.append(len(self._buffers)), ring(self))),
    ):
        _render(engine, tiled_to_texture=to_texture)
        assert order.count("textures") > 2
        assert [step for step in order if step != "textures"] == [gpu_engine.SMALL_TILES_IN_FLIGHT - 1]
        order.clear()
        # Glow tiles are not padded to one shape.
        _render(engine, replace(PLAIN, lab=replace(PLAIN.lab, glow_amount=0.3)), tiled_to_texture=to_texture)
    held = [i for i, step in enumerate(order) if step != "textures"]
    assert len(held) > 4 and all(order[i - 1] == "textures" for i in held)
    assert max(order[i] for i in held) < gpu_engine.SMALL_TILES_IN_FLIGHT


@needs_gpu
def test_a_tile_waits_for_its_upload_buffer_before_it_takes_a_source_texture(engine):
    order = []
    wait, texture = UploadRing.wait, engine._get_intermediate_texture

    def take(*args):
        if args[3] == "source":
            order.append("source")
        return texture(*args)

    with (
        patch.object(UploadRing, "wait", lambda self: (order.append("wait"), wait(self))),
        patch.object(engine, "_get_intermediate_texture", take),
        patch.object(engine, "_submit_copy", side_effect=lambda *args: order.append("tile")),
    ):
        _render(engine, tiled_to_texture=True)
    tiles = order.count("tile")
    # The reference pass has no ring; the upload's own wait finds the buffer mapped.
    assert tiles > 1 and order == ["source"] + ["wait", "source", "wait", "tile"] * tiles


@needs_gpu
def test_the_gpu_is_done_with_the_tiles_before_their_textures_go(engine):
    order = []
    wait, release = engine._wait_for_gpu, engine._release_texture_pool
    with (
        patch.object(engine, "_wait_for_gpu", lambda: (order.append("wait"), wait())),
        patch.object(engine, "_release_texture_pool", lambda *args: (order.append("release"), release(*args))),
        patch.object(engine, "_submit_copy", side_effect=lambda *args: order.append("tile")),
    ):
        _render(engine, tiled_to_texture=True)
    first, last = order.index("tile"), len(order) - 1 - order[::-1].index("tile")
    assert order[last + 1 :] == ["wait", "release"]
    assert all(order[i - 1] == "wait" for i, step in enumerate(order) if step == "release" and i > first)


@needs_gpu
def test_the_wait_for_the_gpu_maps_a_buffer_its_last_work_writes(engine):
    engine._init_resources()
    device, made, seen = engine.gpu.device, [], []
    create = device.create_buffer

    def marked(**kwargs):
        buffer = create(**kwargs)
        device.queue.write_buffer(buffer, 0, b"\x01" * 4)
        device.queue.submit([])
        buffer.map_sync = lambda mode, map_sync=buffer.map_sync: (map_sync(mode), seen.append(bytes(buffer.read_mapped())))
        made.append(buffer)
        return buffer

    with patch.object(device, "create_buffer", marked):
        engine._wait_for_gpu()
    assert seen == [bytes(4)]
    assert [buffer.map_state for buffer in made] == ["unmapped"]


@needs_gpu
@pytest.mark.parametrize("reason", ["not asked", "low memory setting", "over the size limit", "over a buffer limit", "no memory"])
def test_otherwise_the_frame_is_assembled_in_host_memory(engine, reason):
    host, _ = _render(engine, BORDER)
    change = {
        "not asked": patch.object(gpu_engine, "FRAME_MAX_PX", 1 << 30),
        "low memory setting": patch.object(APP_CONFIG, "low_vram_export_tiling", True),
        "over the size limit": patch.object(gpu_engine, "FRAME_MAX_PX", 100_000),
        "over a buffer limit": patch.object(engine.gpu, "limits", {**engine.gpu.limits, "max-buffer-size": 1_200_000}),
        "no memory": patch.object(gpu_engine, "RgbFrame", side_effect=RuntimeError("out of memory")),
    }[reason]
    with change:
        out, _ = _render(engine, BORDER, tiled_to_texture=reason != "not asked")
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, host)


@needs_gpu
@pytest.mark.parametrize("name", ["max-buffer-size", "max-storage-buffer-binding-size"])
def test_a_frame_may_fill_a_buffer_up_to_its_limits(engine, name):
    engine._init_resources()
    size = (420, 300)
    for limit, kept in ((420 * 300 * 12, True), (420 * 300 * 12 - 1, False)):
        with patch.object(engine.gpu, "limits", {**engine.gpu.limits, name: limit}):
            assert (engine._frame_buffers(size, size, size) is not None) is kept
            # A crop shrunk onto a smaller paper has to fit too.
            assert (engine._frame_buffers(size, (42, 30), (42, 30)) is not None) is kept


@needs_gpu
@pytest.mark.parametrize("size", [(420, 300), (419, 299), (331, 257), (210, 150), (105, 75), (100, 7), (1, 1)])
def test_the_paper_pass_averages_like_the_host(engine, size):
    engine._init_resources()
    source = _frame(IMG)
    paper, offset, color = (size[0] + 12, size[1] + 21), (5, 9), (0.2, 0.5, 0.9)
    frame = RgbFrame(*paper)
    engine._place_on_paper(source, size, frame, offset, color)
    content = IMG if size == (W, H) else negpy_core.resize_area(IMG, size)
    want = negpy_core.place_on_paper(np.ascontiguousarray(content), paper[::-1], offset[::-1], color)
    np.testing.assert_allclose(frame.read_rgb(), want, rtol=0, atol=1e-6)


@needs_gpu
@pytest.mark.parametrize("packed", [True, False])
def test_a_thumbnail_reads_a_large_frame_back_small_and_a_small_one_whole(engine, packed):
    engine._init_resources()
    if packed:
        frame = _frame(IMG)
    else:
        frame = GPUTexture(W, H)
        frame.upload(IMG)
    np.testing.assert_array_equal(engine.read_shrunk(frame, W), IMG)
    np.testing.assert_allclose(engine.read_shrunk(frame, 200), negpy_core.resize_area(IMG, (200, 143)), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(frame.read_rgb(), IMG)


@needs_gpu
def test_reading_rgb_matches_a_readback_and_a_destroyed_frame_reads_black():
    # 421 px do not fill the 256-byte rows of the copy.
    frame = GPUTexture(421, 9)
    frame.upload(np.random.default_rng(1).random((9, 421, 3), np.float32))
    np.testing.assert_array_equal(frame.read_rgb(), frame.readback()[:, :, :3])
    frame.destroy()
    assert not frame.read_rgb().any()


@needs_gpu
def test_a_thumbnail_of_a_texture_makes_no_packed_copy_of_it(engine):
    engine._init_resources()
    texture = GPUTexture(W, H)
    texture.upload(IMG)
    with patch.object(RgbFrame, "__init__", autospec=True, side_effect=RgbFrame.__init__) as made:
        engine.read_shrunk(texture, 100)
    assert [call.args[1:] for call in made.call_args_list] == [(100, round(H * 100 / W))]


@needs_gpu
def test_a_packed_frame_reads_back_whole_and_in_part():
    frame = _frame(IMG)
    np.testing.assert_array_equal(frame.read_rgb(), IMG)
    np.testing.assert_array_equal(frame.readback(), IMG)
    for x, y, w, h in ((0, 0, 1, 1), (W - 1, H - 1, 1, 1), (37, 21, 9, 8), (0, 5, W, 3), (W - 4, H - 3, 8, 8)):
        np.testing.assert_array_equal(frame.readback_region(x, y, w, h), IMG[y : y + h, x : x + w])
    frame.destroy()
    assert frame.view is None
    assert not frame.read_rgb().any() and not frame.readback_region(3, 4, 2, 2).any()
    frame.destroy()


@pytest.mark.parametrize(("on_gpu", "compare", "keeps"), [(True, False, True), (True, True, True), (False, False, False)])
def test_the_worker_keeps_the_frame_on_the_gpu_only_for_the_gpu_canvas(on_gpu, compare, keeps):
    worker = RenderWorker.__new__(RenderWorker)
    super(RenderWorker, worker).__init__()
    run = MagicMock(return_value=(np.zeros((8, 8, 3), np.float32), {}))
    worker._processor = SimpleNamespace(run_pipeline=run)
    worker.process(RenderTask(np.zeros((8, 8, 3), np.float32), PLAIN, "h", 8.0, canvas_on_gpu=on_gpu, compare=compare))
    assert run.call_args.kwargs["tiled_to_texture"] is keeps
