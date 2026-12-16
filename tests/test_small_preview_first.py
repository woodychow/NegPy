"""A full-resolution load paints its small preview while the file is open and its full decode waits."""

import threading
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from test_ahd_parity import CFA, mosaic, write_cfa_dng
from test_first_frame import controller  # noqa: F401

from negpy.desktop.session import ToolMode
from negpy.desktop.workers import render as workers
from negpy.desktop.workers.render import FirstFrame, PreviewLoadState, PreviewLoadTask, PreviewLoadWorker, RenderTask, RenderWorker
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.services.rendering.preview_manager import PreviewManager

SPACE = "Adobe RGB"


@pytest.fixture(scope="module")
def dng(tmp_path_factory):
    """Wider than a preview at full size, narrower at half size."""
    path = tmp_path_factory.mktemp("raw") / "frame.dng"
    write_cfa_dng(path, mosaic("edges", 1202, 2000), CFA["RGGB"])
    return str(path)


def _load(path, before_decode=None, **kwargs):
    return PreviewManager().load_linear_preview(
        path, SPACE, use_camera_wb=True, full_resolution=True, before_decode=before_decode, **kwargs
    )


# ---- the quick decodes ----


def test_the_quick_decodes_are_the_usual_ones_and_leave_the_full_one_alone(dng):
    got = []

    def before_decode(quick):
        got.append((quick.small_preview(), quick.detection_scan()))

    full, dims, meta = _load(dng, before_decode)
    ((small, small_dims, small_meta), scan) = got[0]
    assert len(got) == 1

    want, want_dims, want_meta = PreviewManager().load_linear_preview(dng, SPACE, use_camera_wb=True)
    np.testing.assert_array_equal(small, want)
    assert small_dims == want_dims and small_meta["cam_xyz"] == want_meta["cam_xyz"] and small_meta["camera_wb"] == want_meta["camera_wb"]
    np.testing.assert_array_equal(scan, PreviewManager().decode_for_detection(dng))

    alone, alone_dims, alone_meta = _load(dng)
    np.testing.assert_array_equal(full, alone)
    assert dims == alone_dims and meta.keys() == alone_meta.keys()
    assert meta["cam_xyz"] == alone_meta["cam_xyz"] and meta["camera_wb"] == alone_meta["camera_wb"]


@pytest.mark.parametrize("kwargs", [{"highlight_mode": 5}, {"demosaic": "VNG"}])
def test_no_quick_decodes_where_libraw_would_make_them(dng, kwargs):
    got = []
    _load(dng, got.append, **kwargs)
    assert got == [None]


def test_no_quick_decodes_where_the_black_levels_are_hidden(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 300, 400), CFA["RGGB"], black=(200, 260, 310, 290))
    got = []
    _load(str(path), got.append)
    assert got == [None]


def test_a_load_left_before_its_decode_stops_there(dng):
    left = []
    with patch("negpy.services.rendering.preview_manager.postprocess") as decode, pytest.raises(InterruptedError):
        _load(dng, lambda _quick: left.append(1), should_cancel=lambda: bool(left))
    decode.assert_not_called()


# ---- taking turns ----


def test_the_decode_waits_for_the_first_frame_only(monkeypatch):
    monkeypatch.setattr(workers, "_FIRST_FRAME_WAIT_S", 60)
    state = PreviewLoadState()
    state.expect_generation(1)
    state.wait_for_first_frame()  # nothing is on its way
    for release in (state.end_first_frame, lambda: state.expect_generation(2)):
        state.expect_generation(1)
        state.begin_first_frame(1)
        waiter = threading.Thread(target=state.wait_for_first_frame)
        waiter.start()
        waiter.join(0.05)
        assert waiter.is_alive()
        release()
        waiter.join(5)
        assert not waiter.is_alive()


def test_a_superseded_load_cannot_make_the_next_one_wait():
    state = PreviewLoadState()
    state.expect_generation(2)
    state.begin_first_frame(1)
    assert state._first_frame_out.is_set()


def test_the_wait_is_bounded(monkeypatch):
    monkeypatch.setattr(workers, "_FIRST_FRAME_WAIT_S", 0.01)
    state = PreviewLoadState()
    state.begin_first_frame(0)
    state.wait_for_first_frame()


# ---- the load worker ----


def _loaded(path, service=None, **kwargs):
    """The worker's signals for one load, in order."""
    state = PreviewLoadState()
    state.expect_generation(3, path)
    worker = PreviewLoadWorker(service or PreviewManager(), state)
    events = []
    worker.small_ready.connect(lambda p, buffer, meta, generation: (events.append(("small", buffer, meta)), state.end_first_frame()))
    worker.finished.connect(lambda *args: events.append(("full", args[1], args)))
    task = dict(file_path=path, workspace_color_space=SPACE, use_camera_wb=True, full_resolution=True, use_splash=True, generation=3)
    worker.process(PreviewLoadTask(**(task | kwargs)))
    return events


def test_the_small_preview_comes_first(dng):
    events = _loaded(dng)
    assert [kind for kind, *_ in events] == ["small", "full"]
    small, full = events[0][1], events[1][1]
    assert max(small.shape[:2]) < max(full.shape[:2]) and events[0][2]["full_shape"] == full.shape[:2]
    np.testing.assert_array_equal(small, PreviewManager().load_linear_preview(dng, SPACE, use_camera_wb=True)[0])
    np.testing.assert_array_equal(full, _load(dng)[0])


def test_a_preloaded_small_preview_needs_no_file(dng):
    service = PreviewManager()
    cached, _, _ = service.load_linear_preview(dng, SPACE, use_camera_wb=True, file_hash="h")
    order = []
    real = service.load_linear_preview
    service.load_linear_preview = lambda *a, **k: (order.append("open"), real(*a, **k))[1]
    with patch.object(workers.PreviewLoadState, "begin_first_frame", lambda *_: order.append("small")):
        events = _loaded(dng, service, file_hash="h")
    assert order == ["small", "open"]
    assert events[0][1] is cached and [kind for kind, *_ in events] == ["small", "full"]


@pytest.mark.parametrize("kwargs", [{"full_resolution": False}, {"use_splash": False}])
def test_no_small_preview_where_none_is_due(dng, kwargs):
    assert [kind for kind, *_ in _loaded(dng, **kwargs)] == ["full"]


@pytest.mark.parametrize("full_resolution", [True, False])
def test_the_film_type_is_read_from_the_open_file(dng, full_resolution):
    from negpy.features.process.logic import detect_process_and_source

    service = PreviewManager()
    want = service.decode_for_detection(dng)
    with (
        patch.object(service, "decode_for_detection") as reopen,
        patch("negpy.features.process.logic.detect_process_and_source", wraps=detect_process_and_source) as detect,
    ):
        args = _loaded(dng, service, full_resolution=full_resolution, detect_mode=True, detect_source=True)[-1][2]
    reopen.assert_not_called()
    np.testing.assert_array_equal(detect.call_args[0][0], want)
    mode, source_color = detect_process_and_source(want)
    assert (args[5], args[9]) == (str(mode), source_color)


# ---- the render worker ----


def _first_only(pipeline, generation=7):
    worker = RenderWorker.__new__(RenderWorker)
    super(RenderWorker, worker).__init__()
    worker.load_generation = generation
    events = []
    worker.on_first_frame_out = lambda: events.append("out")
    worker._processor = MagicMock(run_pipeline=pipeline)
    worker.first_frame.connect(lambda _m: events.append("painted"))
    worker.finished.connect(lambda _r, m: events.append(m))
    buffer = np.zeros((30, 40, 3), np.float32)
    worker.process(
        RenderTask(
            buffer=buffer,
            config=DEFAULT_WORKSPACE_CONFIG,
            source_hash="h",
            preview_size=40.0,
            first_frame=FirstFrame(buffer),
            first_frame_only=True,
            load=7,
        )
    )
    return events


def test_the_decode_is_let_go_before_the_first_frame_is_painted():
    calls = []
    events = _first_only(lambda img, *a, **k: (calls.append(1), (np.zeros_like(img), {}))[1])
    assert events[:2] == ["out", "painted"] and events[-1] == {"abandoned": True} and len(calls) == 1


@pytest.mark.parametrize("generation", [7, 8])
def test_the_decode_is_let_go_when_the_first_frame_fails_or_is_not_wanted(generation):
    def pipeline(*_args, **_kwargs):
        raise RuntimeError("no")

    events = _first_only(pipeline, generation)
    assert "out" in events and events[-1] == {"abandoned": True} and "painted" not in events


# ---- leaving a frame ----


@pytest.mark.parametrize("stop_at", range(4))
def test_a_render_stops_between_its_steps_once_the_frame_is_left(stop_at):
    """And leaves nothing behind that changes the next render."""
    from negpy.services.rendering.image_processor import ImageProcessor, RenderAbandoned

    rng = np.random.default_rng(0)
    img = np.repeat(np.repeat(rng.uniform(0.2, 0.6, (30, 40, 3)), 8, 0), 8, 1).astype(np.float32)
    img[100:104, 60:64] = 0.02
    config = replace(DEFAULT_WORKSPACE_CONFIG, retouch=replace(DEFAULT_WORKSPACE_CONFIG.retouch, dust_remove=True))

    def render(processor, abandoned=None):
        out, _ = processor.run_pipeline(img, config, "h", render_size_ref=320.0, detect_buffer=img, prefer_gpu=False, abandoned=abandoned)
        return np.array(out)

    asked = []
    processor = ImageProcessor(use_gpu=False)
    with pytest.raises(RenderAbandoned):
        render(processor, lambda: asked.append(1) or len(asked) > stop_at)
    assert len(asked) == stop_at + 1
    np.testing.assert_array_equal(render(processor), render(ImageProcessor(use_gpu=False)))


def test_the_worker_reports_a_render_it_stopped():
    from negpy.services.rendering.image_processor import RenderAbandoned

    worker = RenderWorker.__new__(RenderWorker)
    super(RenderWorker, worker).__init__()
    worker.load_generation, errors, done = 7, [], []

    def run_pipeline(*_args, abandoned, **_kwargs):
        assert not abandoned()
        worker.load_generation = 8
        assert abandoned()
        raise RenderAbandoned

    worker._processor = MagicMock(run_pipeline=run_pipeline)
    worker.error.connect(errors.append)
    worker.finished.connect(lambda _r, m: done.append(m))
    buffer = np.zeros((30, 40, 3), np.float32)
    worker.process(RenderTask(buffer=buffer, config=DEFAULT_WORKSPACE_CONFIG, source_hash="h", preview_size=40.0, load=7))
    assert done == [{"abandoned": True}] and errors == []


# ---- the controller ----


def _start_load(c):
    c.tasks.clear()
    c._is_rendering = False
    c.load_file("/a.arw")
    c.preview_load_state.begin_first_frame(c._prefetch_gen)


def _small(c, generation=None):
    meta = {
        "cam_xyz": [[1.0, 0, 0]] * 3,
        "camera_wb": [2.0, 1.0, 1.5],
        "orientation": 6,
        "detect_preview": np.zeros((30, 40), np.float32),
        "full_shape": (90, 120),
    }
    c._on_small_preview("/a.arw", np.zeros((30, 40, 3), np.float32), meta, c._prefetch_gen if generation is None else generation)


def test_the_small_preview_is_rendered_as_a_first_frame(controller):  # noqa: F811
    _start_load(controller)
    _small(controller)
    (task,) = controller.tasks
    assert task.first_frame_only and task.load == controller._prefetch_gen
    assert task.memo_key == controller._expected_render_key and task.source_hash == "ha"
    assert task.source_orientation == 6 and task.camera_wb == [2.0, 1.0, 1.5]
    assert task.first_frame.detect_buffer is not None and task.full_shape == (90, 120)
    assert controller._is_rendering and not controller.preview_load_state._first_frame_out.is_set()


@pytest.mark.parametrize(
    "change",
    [
        lambda c: setattr(c, "_is_rendering", True),
        lambda c: setattr(c, "_awaits_first_frame", False),
        lambda c: setattr(c, "_requested_file_path", "/b.arw"),
        lambda c: setattr(c.state, "active_tool", ToolMode.CROP_MANUAL),
        lambda c: setattr(c.state, "average_peek", True),
        lambda c: setattr(c, "active_diptych", lambda: ({}, (None, None))),
        lambda c: setattr(c, "_prefetch_gen", c._prefetch_gen + 1),
    ],
)
def test_a_small_preview_that_cannot_be_shown_holds_nothing_up(controller, change):  # noqa: F811
    _start_load(controller)
    generation = controller._prefetch_gen
    change(controller)
    _small(controller, generation)
    assert controller.tasks == [] and controller.preview_load_state._first_frame_out.is_set()


def _hq_loaded(c):
    raw = np.random.default_rng(0).random((1100, 1700, 3), dtype=np.float32)
    c.load_file("/a.arw")
    c._awaits_first_frame = False
    c.request_render = MagicMock()
    c._on_preview_loaded("/a.arw", raw, (1100, 1700), "", None, "", detect_preview=raw.copy(), generation=c._prefetch_gen)
    del c.request_render
    return raw


def test_the_loader_makes_the_drag_copies_after_the_first_full_render(controller):  # noqa: F811
    asked = []
    controller.drag_copies_requested.disconnect()
    controller.drag_copies_requested.connect(lambda *args: asked.append(args))
    raw = _hq_loaded(controller)
    assert controller.state.preview_proxy is None and asked == []
    for _ in range(2):
        controller._is_rendering = True
        controller._on_render_finished(None, {"source_hash": "ha", "base_positive": raw})
    assert len(asked) == 1 and asked[0][0] is raw

    copies = workers.drag_size_copies(*asked[0])
    controller._on_drag_copies(raw.copy(), copies)
    assert controller.state.preview_proxy is None, "copies of another buffer"
    controller._on_drag_copies(raw, copies)
    assert controller.state.preview_proxy is copies[0] and controller.state.preview_detect_proxy is copies[2]


@pytest.mark.parametrize("tool", [ToolMode.NONE, ToolMode.CROP_MANUAL])
def test_a_drag_or_a_tool_before_that_gets_its_copies_at_once(controller, tool):  # noqa: F811
    raw = _hq_loaded(controller)
    controller.tasks.clear()
    controller._is_rendering = False
    controller.state.active_tool = tool
    controller.request_render(readback_metrics=tool != ToolMode.NONE)
    want = workers.drag_size_copies(raw, None, controller.state.preview_detect)
    np.testing.assert_array_equal(controller.tasks[-1].buffer, want[0])
    np.testing.assert_array_equal(controller.tasks[-1].detect_buffer, want[2])


def test_a_small_preview_gets_no_drag_copies(controller):  # noqa: F811
    controller.drag_copies_requested.disconnect()
    asked = []
    controller.drag_copies_requested.connect(lambda *args: asked.append(args))
    controller.state.preview_raw = np.zeros((100, 160, 3), np.float32)
    controller._request_drag_copies()
    controller._ensure_drag_copies()
    assert asked == [] and controller.state.preview_proxy is None
