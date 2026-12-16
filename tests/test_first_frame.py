"""A newly loaded frame is painted from its drag-size copy before the full render."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.workers.render import FirstFrame, RenderTask, RenderWorker
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.services.rendering.preview_manager import PreviewManager

FULL, SMALL = (90, 120), (30, 40)


class _FakeTexture:
    def __init__(self, shape):
        self._array = np.full((*shape, 4), 0.5, np.float32)

    def readback(self):
        return self._array


def _task(load=7, **kwargs):
    first = FirstFrame(np.zeros((*SMALL, 3), np.float32), None, np.zeros(SMALL, np.float32))
    return RenderTask(
        buffer=np.zeros((*FULL, 3), np.float32),
        config=DEFAULT_WORKSPACE_CONFIG,
        source_hash="h",
        preview_size=120.0,
        memo_key="k",
        first_frame=first,
        load=load,
        **kwargs,
    )


def _run(task, pipeline, generation=7):
    """What the worker emits for `task`, in order, with `pipeline(worker, img)` as the render."""
    worker = RenderWorker.__new__(RenderWorker)
    super(RenderWorker, worker).__init__()
    worker.load_generation = generation
    worker.on_first_frame_out = lambda: None
    calls, emitted = [], []

    def run_pipeline(img, *args, **kwargs):
        calls.append((img.shape[:2], kwargs))
        return pipeline(worker, img), {}

    worker._processor = MagicMock(run_pipeline=run_pipeline)
    worker.first_frame.connect(lambda m: emitted.append(("first", m)))
    worker.finished.connect(lambda _r, m: emitted.append(("full", m)))
    with patch("negpy.desktop.workers.render.GPUTexture", _FakeTexture):
        worker.process(task)
    return calls, emitted


def test_the_small_frame_is_emitted_before_the_full_one():
    calls, emitted = _run(_task(), lambda _w, img: np.zeros_like(img))
    assert [shape for shape, _ in calls] == [SMALL, FULL]
    assert calls[0][1]["detect_buffer"].shape == SMALL and calls[0][1]["render_size_ref"] == 40.0
    assert [kind for kind, _ in emitted] == ["first", "full"]
    first, full = (m for _, m in emitted)
    assert first["base_positive"].shape == (*SMALL, 3) and full["base_positive"].shape == (*FULL, 3)
    assert (first["source_hash"], first["memo_key"], first["render_long_edge"]) == ("h", "k", 40)
    # Neither the disk thumbnail nor the filmstrip may take it for the render of the edit.
    assert first["render_identity"] is None and first["thumbnail_source"] is None
    assert full["render_identity"] is not None


def test_the_small_frame_leaves_the_gpu():
    """The full render frees the engine's pool, which its texture belongs to."""
    _, emitted = _run(_task(), lambda _w, img: _FakeTexture(img.shape[:2]))
    assert isinstance(emitted[0][1]["base_positive"], np.ndarray)
    assert emitted[0][1]["base_positive"].shape == (*SMALL, 3)


def test_a_frame_left_before_its_render_is_not_rendered():
    calls, emitted = _run(_task(load=7), lambda _w, img: np.zeros_like(img), generation=8)
    assert calls == [] and emitted == [("full", {"abandoned": True})]


def test_a_frame_left_during_its_first_render_gets_no_full_one():
    def pipeline(worker, img):
        worker.load_generation += 1
        return np.zeros_like(img)

    calls, emitted = _run(_task(), pipeline)
    assert [shape for shape, _ in calls] == [SMALL]
    assert emitted[-1] == ("full", {"abandoned": True})


def test_a_failing_first_frame_does_not_cost_the_full_one():
    def pipeline(_worker, img):
        if img.shape[:2] == SMALL:
            raise RuntimeError("no")
        return np.zeros_like(img)

    _, emitted = _run(_task(), pipeline)
    assert [kind for kind, _ in emitted] == ["full"] and "abandoned" not in emitted[0][1]


def test_the_full_frame_does_not_depend_on_the_first():
    from negpy.services.rendering.image_processor import ImageProcessor

    rng = np.random.default_rng(0)
    full = np.repeat(np.repeat(rng.uniform(0.2, 0.6, (30, 40, 3)), 8, 0), 8, 1).astype(np.float32)
    full[100:104, 60:64] = 0.02
    small, config = full[::4, ::4].copy(), DEFAULT_WORKSPACE_CONFIG
    config = replace(config, retouch=replace(config.retouch, dust_remove=True))

    def render(processor, img):
        out, _ = processor.run_pipeline(img, config, "h", render_size_ref=float(img.shape[1]), detect_buffer=img, prefer_gpu=False)
        return np.array(out)

    after_first = ImageProcessor(use_gpu=False)
    render(after_first, small)
    np.testing.assert_array_equal(render(after_first, full), render(ImageProcessor(use_gpu=False), full))


@pytest.fixture
def controller():
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = MagicMock()
    session.asset_model = MagicMock()
    with (
        patch("negpy.desktop.controller.RenderWorker") as worker,
        patch("negpy.desktop.controller.PreviewManager") as previews,
    ):
        worker.return_value = MagicMock()
        previews.return_value = MagicMock(spec=PreviewManager)
        c = AppController(session)
    c.state.uploaded_files = [{"name": "a.arw", "path": "/a.arw", "hash": "ha"}, {"name": "b.arw", "path": "/b.arw", "hash": "hb"}]
    c.state.current_file_hash = "ha"
    c.preview_load_requested.disconnect()  # the files do not exist
    c.tasks, c.paints = [], []
    c.render_requested.connect(c.tasks.append)
    c.image_updated.connect(lambda: c.paints.append(c.state.last_metrics.get("base_positive")))
    yield c
    threads = (c.render_thread, c.export_thread, c.thumb_thread, c.norm_thread, c.discovery_thread)
    for thread in (*threads, c.preview_load_thread, c.prefetch_load_thread, c.scan_thread):
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()


def _load(c, proxy=True, **kwargs):
    """Load /a.arw and hand over its decode; returns the render it asks for."""
    c.tasks.clear()
    c._is_rendering = False
    c.load_file("/a.arw", **kwargs)
    c.state.preview_raw = np.zeros((*FULL, 3), np.float32)
    c.state.preview_proxy = np.zeros((*SMALL, 3), np.float32) if proxy else None
    c.state.current_file_path = "/a.arw"
    c.request_render()
    return c.tasks[-1]


def _metrics(c, **extra):
    return {"source_hash": "ha", "memo_key": c._expected_render_key, "base_positive": np.zeros((*SMALL, 3), np.float32), **extra}


def test_the_first_render_of_a_load_asks_for_a_first_frame(controller):
    task = _load(controller)
    assert task.first_frame is not None and task.first_frame.buffer.shape[:2] == SMALL
    assert task.load == controller._prefetch_gen == controller.render_worker.load_generation


def test_no_first_frame_without_a_drag_size_copy(controller):
    assert _load(controller, proxy=False).first_frame is None


def test_no_first_frame_over_this_file_s_own_render(controller):
    """A frame served from the memo, or a reload, would go back from sharp to soft."""
    with patch.object(controller._render_memo, "get", return_value={"base_positive": np.zeros((*FULL, 3), np.float32)}):
        assert _load(controller).first_frame is None
    _load(controller)
    controller._on_render_finished(None, _metrics(controller))
    controller._render_memo.clear()
    assert _load(controller, preserve_zoom=True).first_frame is None


def test_an_edit_after_a_full_render_asks_for_none(controller):
    """Also when the first frame failed, so that only the full one was painted."""
    _load(controller)
    controller._on_render_finished(None, _metrics(controller))
    controller.request_render()
    assert controller.tasks[-1].first_frame is None


def test_a_reload_before_anything_was_painted_still_asks_for_one(controller):
    _load(controller)
    assert _load(controller, preserve_zoom=True).first_frame is not None


def test_edits_and_tools_ask_for_none(controller):
    _load(controller)
    controller._on_first_frame(_metrics(controller))
    for kwargs in ({}, {"readback_metrics": False}, {"config_override": controller.state.config}):
        controller._is_rendering = False
        controller.request_render(**kwargs)
        assert controller.tasks[-1].first_frame is None, kwargs


def test_the_first_frame_is_painted_once_and_replaced(controller):
    _load(controller)
    controller.paints.clear()
    small = _metrics(controller, render_identity=None)
    controller._on_first_frame(small)
    assert len(controller.paints) == 1 and controller.paints[0] is small["base_positive"]
    assert controller.state.last_metrics["splash"] is False and controller._is_rendering
    full = _metrics(controller)
    controller._on_render_finished(None, full)
    assert controller.paints[-1] is full["base_positive"] and not controller._is_rendering
    # A first frame delivered late must not cover the full one.
    controller._on_first_frame(_metrics(controller))
    assert len(controller.paints) == 2


@pytest.mark.parametrize("change", [{"source_hash": "hb"}, {"memo_key": "another edit"}])
def test_the_first_frame_of_another_file_or_edit_is_not_painted(controller, change):
    _load(controller)
    controller.paints.clear()
    controller._on_first_frame(_metrics(controller) | change)
    assert controller.paints == [] and controller._awaits_first_frame


def test_the_first_frame_does_not_cover_a_peek(controller):
    _load(controller)
    controller.paints.clear()
    controller.state.peek_frame = {"base_positive": np.zeros((2, 2, 3), np.float32)}
    controller._on_first_frame(_metrics(controller))
    assert controller.paints == []


def test_an_abandoned_render_paints_nothing_and_starts_the_next(controller):
    _load(controller)
    controller.paints.clear()
    queued = _load(controller)
    controller.tasks.clear()
    controller._pending_render_task = queued
    controller._is_rendering = True
    controller._on_render_finished(None, {"abandoned": True})
    assert controller.paints == [] and controller.tasks == [queued]
    assert controller._is_rendering and controller._awaits_first_frame


# ---- where the canvas puts it ----


def test_the_worker_places_a_small_render_and_fits_a_full_one():
    (_, first), (_, full) = _run(_task(full_shape=FULL), lambda _worker, img: np.zeros_like(img))[1]
    assert first["stand_in"].size == FULL[::-1] and full["stand_in"] is None
    drag = replace(_task(full_shape=FULL, interactive=True), buffer=np.zeros((*SMALL, 3), np.float32), first_frame=None)
    ((_, metrics),) = _run(drag, lambda _worker, img: np.zeros_like(img))[1]
    assert metrics["stand_in"].size == FULL[::-1]


def test_a_render_is_placed_by_the_size_of_the_loaded_frame(controller):
    assert _load(controller).full_shape == FULL
    controller._is_rendering = False
    controller.request_render(readback_metrics=False)
    assert controller.tasks[-1].buffer.shape[:2] == SMALL and controller.tasks[-1].full_shape == FULL


def _placed(c):
    return c.state.canvas_value("stand_in")


def test_a_placement_goes_with_the_pixels_it_was_made_for(controller):
    c = controller
    _load(c)
    c._on_first_frame(_metrics(c, stand_in="here"))
    assert _placed(c) == "here"
    c._store_peek_frame(np.zeros((2, 2, 3), np.float32), splash=False, crop_preview_full=False)
    assert _placed(c) is None
    c.state.peek_frame = None
    c._on_splash_preview("/a.arw", np.zeros((2, 2, 3), np.float32), (2, 2), c._prefetch_gen)
    assert _placed(c) == "here", "a late splash covers nothing"
    c.state.last_metrics["source_hash"] = "hb"
    c._on_splash_preview("/a.arw", np.zeros((2, 2, 3), np.float32), (2, 2), c._prefetch_gen)
    assert _placed(c) is None
    c.state.last_metrics["stand_in"] = "here"
    c._render_memo.store("ha", c._render_memo_key(), {"base_positive": np.zeros((*FULL, 3), np.float32)})
    c.load_file("/a.arw")
    assert c.state.last_metrics["base_positive"].shape[:2] == FULL and _placed(c) is None
