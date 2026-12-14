"""A held card eye shows the frame without that card, then gives the compare view back."""

from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG


def _controller(**state) -> MagicMock:
    ctrl = MagicMock()
    ctrl.state = AppState(preview_raw=np.zeros((2, 2, 3), np.float32), **state)
    ctrl._card_compare_saved = None
    ctrl._compare_before_key.return_value = "k"
    for name in ("begin_compare_hold", "end_compare_hold", "_restore_card_compare"):
        setattr(ctrl, name, getattr(AppController, name).__get__(ctrl))
    return ctrl


def test_holding_a_card_borrows_the_reference_and_gives_it_back():
    step = replace(DEFAULT_WORKSPACE_CONFIG)
    ctrl = _controller(compare_reference=step, compare_reference_label="STEP 2")
    card_off = replace(DEFAULT_WORKSPACE_CONFIG)

    AppController.begin_card_compare(ctrl, card_off, "WITHOUT TONE")
    assert ctrl.state.compare_hold is True
    assert ctrl.state.compare_reference is card_off
    assert ctrl.state.compare_reference_label == "WITHOUT TONE"
    ctrl._request_compare_baseline.assert_called_once()

    ctrl.state.compare_before = np.zeros((2, 2, 3), np.float32)
    AppController.end_card_compare(ctrl)
    assert ctrl.state.compare_hold is False
    assert ctrl.state.compare_reference is step
    assert ctrl.state.compare_reference_label == "STEP 2"
    assert ctrl.state.compare_before is None


def test_a_refused_hold_leaves_the_reference_alone():
    ctrl = _controller(negative_peek=True)
    AppController.begin_card_compare(ctrl, replace(DEFAULT_WORKSPACE_CONFIG), "WITHOUT TONE")
    assert ctrl.state.compare_hold is False
    assert ctrl.state.compare_reference is None
    assert ctrl._card_compare_saved is None
    AppController.end_card_compare(ctrl)
    assert ctrl.state.compare_reference is None


def test_ending_a_card_hold_in_the_split_renders_its_baseline_again():
    ctrl = _controller(compare_mode=True)
    AppController.begin_card_compare(ctrl, replace(DEFAULT_WORKSPACE_CONFIG), "WITHOUT TONE")
    ctrl._request_compare_baseline.reset_mock()
    AppController.end_card_compare(ctrl)
    ctrl._request_compare_baseline.assert_called_once()


def test_a_card_eye_turns_off_its_own_card_alone(qapp):
    from negpy.desktop.view.sidebar.controls_panel import ControlsPanel

    controller = MagicMock()
    controller.state = AppState()
    controller.active_diptych.return_value = None
    panel = ControlsPanel(controller)
    cfg = DEFAULT_WORKSPACE_CONFIG
    controller.state.config = replace(
        cfg,
        exposure=replace(cfg.exposure, density=cfg.exposure.density + 0.3, grade=cfg.exposure.grade + 1.0),
        lab=replace(cfg.lab, sharpen=cfg.lab.sharpen + 0.5),
    )
    edit = controller.state.config

    tone_off = panel._card_off_config("tone")
    assert tone_off.lab == edit.lab
    assert (tone_off.exposure.density, tone_off.exposure.grade) == (cfg.exposure.density, cfg.exposure.grade)

    lab_off = panel._card_off_config("lab")
    assert lab_off.lab == cfg.lab
    assert lab_off.exposure == edit.exposure

    eye = panel.lab_section.compare_btn
    eye.pressed.emit()
    controller.begin_card_compare.assert_called_once()
    assert controller.begin_card_compare.call_args.args[0].lab == cfg.lab
    eye.released.emit()
    controller.end_card_compare.assert_called_once()


def test_repeated_card_hold_reuses_cached_frame_without_rerendering():
    ctrl = _controller(current_file_hash="h1")
    ctrl._card_compare_cache = None
    ctrl._render_memo = None
    card_off = replace(DEFAULT_WORKSPACE_CONFIG)
    buf = np.full((4, 6, 3), 0.25, dtype=np.float32)

    AppController.begin_card_compare(ctrl, card_off, "WITHOUT RETOUCH")
    ctrl._request_compare_baseline.assert_called_once()
    AppController._capture_compare_before(
        ctrl,
        {"base_positive": buf, "content_rect": (0, 0, 6, 4), "compare_before_qimage": ("q",)},
    )
    AppController.end_card_compare(ctrl)
    assert ctrl.state.compare_before is None

    ctrl._request_compare_baseline.reset_mock()
    AppController.begin_card_compare(ctrl, card_off, "WITHOUT RETOUCH")
    ctrl._request_compare_baseline.assert_not_called()
    assert ctrl.state.compare_before is buf
    assert ctrl.state.compare_before_qimage == ("q",)
    AppController.end_card_compare(ctrl)


def test_compare_capture_skips_redundant_edit_render_when_host_buffer_is_live():
    ctrl = _controller(current_file_hash="h1", compare_hold=True)
    ctrl._card_compare_cache = None
    ctrl._pending_render_task = None
    ctrl._renders_another_frame.return_value = False
    ctrl.state.last_metrics["base_positive"] = np.full((4, 6, 3), 0.5, dtype=np.float32)
    buf = np.full((4, 6, 3), 0.25, dtype=np.float32)
    ctrl._capture_compare_before = getattr(AppController, "_capture_compare_before").__get__(ctrl)

    AppController._on_render_finished(
        ctrl,
        buf,
        {"compare": True, "compare_key": "k", "base_positive": buf, "content_rect": (0, 0, 6, 4)},
    )
    ctrl.request_render.assert_not_called()
    assert ctrl.state.compare_before is buf


def test_overlay_reuses_previous_and_precomputed_qimage_with_identical_pixels(qapp):
    from unittest.mock import patch

    from negpy.desktop.converters import ImageConverter
    from negpy.desktop.view.canvas.overlay import CanvasOverlay

    state = AppState()
    overlay = CanvasOverlay(state)
    unretouched = np.full((8, 12, 3), 0.3, dtype=np.float32)
    retouched = np.full((8, 12, 3), 0.6, dtype=np.float32)
    expected = ImageConverter.to_qimage(unretouched, "sRGB", None, None)

    overlay.update_buffer(unretouched, "sRGB")
    overlay.update_buffer(retouched, "sRGB")
    state.compare_before = unretouched

    with patch.object(ImageConverter, "to_qimage", wraps=ImageConverter.to_qimage) as spy:
        got = overlay._compare_before_qimage()
        assert spy.call_count == 0
    assert got is not None
    assert got.bits().asstring(got.sizeInBytes()) == expected.bits().asstring(expected.sizeInBytes())
