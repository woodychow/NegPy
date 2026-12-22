"""While a gesture is live, the UI thread must not handle a full-resolution frame.

Qt runs widget input and painting on one thread, so "decoupled" can only mean that
nothing expensive runs on that thread while the user is dragging. Interactive frames
render against a preview-resolution proxy and skip every consumer that only has to be
right once the gesture settles.
"""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from negpy.desktop.controller import _interactive_ir_proxy, _interactive_proxy
from negpy.kernel.system.config import APP_CONFIG


class TestInteractiveProxy(unittest.TestCase):
    def test_hq_buffer_gets_a_preview_sized_proxy(self):
        raw = np.zeros((4000, 6000, 3), dtype=np.float32)
        proxy = _interactive_proxy(raw)
        self.assertIsNotNone(proxy)
        self.assertEqual(max(proxy.shape[:2]), APP_CONFIG.preview_render_size)
        self.assertAlmostEqual(proxy.shape[1] / proxy.shape[0], 6000 / 4000, places=2)

    def test_preview_sized_buffer_needs_no_proxy(self):
        raw = np.zeros((1066, APP_CONFIG.preview_render_size, 3), dtype=np.float32)
        self.assertIsNone(_interactive_proxy(raw), "a proxy of the same size would be pure copying")

    def test_non_array_buffers_are_ignored(self):
        self.assertIsNone(_interactive_proxy(None))
        self.assertIsNone(_interactive_proxy(object()))


class TestIrFollowsTheProxy(unittest.TestCase):
    """The pipeline reads the IR plane against the image it is handed.

    Proxying one without the other does not raise — it silently applies the wrong
    dust correction, which is why this is pinned rather than left to a shape check.
    """

    def setUp(self):
        rng = np.random.default_rng(0)
        self.raw = rng.random((2000, 3000, 3), dtype=np.float32).astype(np.float32)
        self.ir = np.full((2000, 3000), 0.9, dtype=np.float32)
        self.ir[500:520, 700:720] = 0.2  # a defect: a minimum in transmittance

    def test_ir_proxy_matches_the_image_proxy(self):
        proxy = _interactive_proxy(self.raw)
        ir_proxy = _interactive_ir_proxy(self.ir, proxy)
        self.assertIsNotNone(ir_proxy)
        self.assertEqual(ir_proxy.shape[:2], proxy.shape[:2])

    def test_defect_minimum_survives_the_downsample(self):
        """A defect is a minimum; averaging it away would hide dust from the drag preview."""
        proxy = _interactive_proxy(self.raw)
        ir_proxy = _interactive_ir_proxy(self.ir, proxy)
        self.assertLess(ir_proxy.min(), 0.4)

    def test_no_ir_proxy_without_an_image_proxy(self):
        self.assertIsNone(_interactive_ir_proxy(self.ir, None))

    def test_no_ir_proxy_without_ir(self):
        self.assertIsNone(_interactive_ir_proxy(None, _interactive_proxy(self.raw)))

    def test_already_matching_ir_is_passed_through(self):
        proxy = _interactive_proxy(self.raw)
        matched = np.full(proxy.shape[:2], 0.9, dtype=np.float32)
        self.assertIs(_interactive_ir_proxy(matched, proxy), matched)


class TestSettleOnlyWorkIsSkipped(unittest.TestCase):
    def _render_finished_stub(self):
        from negpy.desktop.controller import AppController

        stub = SimpleNamespace(
            _is_rendering=True,
            _clear_busy_toast=MagicMock(),
            _first_render_t0=None,
            _pending_render_task=None,
            _thumb_config=object(),
            _render_memo=MagicMock(),
            _gpu_fallback_notified=True,
            _freeze_resolved_auto_crop=MagicMock(),
            _freeze_resolved_meter=MagicMock(),
            state=SimpleNamespace(
                config=object(),
                metrics_lock=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None),
                last_metrics={},
                auto_meters={},
                current_file_hash="h1",
                compare_mode=False,
                negative_peek=False,
                embedded_peek=False,
                flatfield_peek=False,
                export_size_view=False,
            ),
            image_updated=MagicMock(),
            _schedule_export_view=MagicMock(),
            _update_thumbnail_from_state=MagicMock(),
            set_status=MagicMock(),
            render_requested=MagicMock(),
        )
        stub._renders_another_frame = partial(AppController._renders_another_frame, stub)
        stub._dispatch_pending_render = partial(AppController._dispatch_pending_render, stub)
        return stub

    def test_thumbnail_is_not_refreshed_mid_gesture(self):
        from negpy.desktop.controller import AppController

        stub = self._render_finished_stub()
        AppController._on_render_finished(stub, None, {"interactive": True, "source_hash": "h1"})
        stub._update_thumbnail_from_state.assert_not_called()

        stub._thumb_config = object()
        AppController._on_render_finished(stub, None, {"interactive": False, "source_hash": "h1"})
        stub._update_thumbnail_from_state.assert_called_once()

    def test_thumbnail_is_not_refreshed_from_the_crop_tools_uncropped_preview(self):
        from negpy.desktop.controller import AppController

        stub = self._render_finished_stub()
        AppController._on_render_finished(stub, None, {"crop_preview_full": True, "source_hash": "h1"})
        stub._update_thumbnail_from_state.assert_not_called()
        self.assertIsNot(stub._thumb_config, stub.state.config)

        AppController._on_render_finished(stub, None, {"crop_preview_full": False, "source_hash": "h1"})
        stub._update_thumbnail_from_state.assert_called_once()

    def test_bounds_are_not_persisted_mid_gesture(self):
        from negpy.desktop.controller import AppController

        stub = SimpleNamespace(
            state=SimpleNamespace(
                metrics_lock=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None),
                last_metrics={},
                ir_degenerate=False,
                current_file_hash="h1",
                config=MagicMock(),
            ),
            metrics_available=MagicMock(),
            session=MagicMock(),
        )
        stub._renders_another_frame = partial(AppController._renders_another_frame, stub)
        AppController._on_metrics_updated(stub, {"interactive": True, "log_bounds": object(), "source_hash": "h1"})
        stub.session.update_config.assert_not_called()

    def test_interactive_proxies_build_lazily_and_only_for_active_planes(self):
        from negpy.desktop.controller import AppController

        rng = np.random.default_rng(7)
        raw = rng.random((2000, 3000, 3), dtype=np.float32)
        detect = rng.random((1200, 1800, 3), dtype=np.float32)
        ir = rng.random((2000, 3000), dtype=np.float32)

        stub = SimpleNamespace(
            state=SimpleNamespace(
                preview_raw=raw,
                preview_proxy=None,
                preview_ir=ir,
                preview_ir_proxy=None,
                preview_detect=detect,
                preview_detect_proxy=None,
            ),
            _proxy_raw_src=None,
            _proxy_ir_src=None,
            _proxy_detect_src=None,
        )

        # Plain interactive drag without dust removal or IR repair skips both auxiliary proxies.
        proxy = AppController._ensure_interactive_proxy(stub, needs_ir=False, needs_detect=False)
        self.assertIsNotNone(proxy)
        self.assertIsNone(stub.state.preview_ir_proxy)
        self.assertIsNone(stub.state.preview_detect_proxy)

        # Enabling dust detection materializes `preview_detect_proxy` while reusing `preview_proxy`.
        same_proxy = AppController._ensure_interactive_proxy(stub, needs_ir=False, needs_detect=True)
        self.assertIs(same_proxy, proxy)
        self.assertIsNotNone(stub.state.preview_detect_proxy)
        self.assertEqual(stub.state.preview_detect_proxy.shape[:2], proxy.shape[:2])
        self.assertIsNone(stub.state.preview_ir_proxy)

        # Enabling IR dust repair materializes `preview_ir_proxy` on demand.
        AppController._ensure_interactive_proxy(stub, needs_ir=True, needs_detect=True)
        self.assertIsNotNone(stub.state.preview_ir_proxy)
        self.assertEqual(stub.state.preview_ir_proxy.shape[:2], proxy.shape[:2])

        # Clearing `preview_ir` drops `preview_ir_proxy` on the next ensure call instead of keeping stale data.
        stub.state.preview_ir = None
        AppController._ensure_interactive_proxy(stub, needs_ir=True, needs_detect=True)
        self.assertIsNone(stub.state.preview_ir_proxy)

        # Session reset clears all cached proxy references.
        AppController._clear_interactive_proxies(stub)
        self.assertIsNone(stub.state.preview_proxy)
        self.assertIsNone(stub.state.preview_detect_proxy)
        self.assertIsNone(stub._proxy_raw_src)
        self.assertIsNone(stub._proxy_detect_src)

    def test_uncapped_hq_interactive_drag_min_pools_from_raw_without_poisoning_settled_render(self):
        from dataclasses import replace

        from negpy.desktop.controller import AppController
        from negpy.domain.models import WorkspaceConfig
        from negpy.features.retouch.models import RetouchConfig
        from negpy.services.rendering.image_processor import ImageProcessor

        # 1600x2400 uncapped HQ buffer (`preview_detect=None`) with 2px dust specks: its settled
        # detection grid (`ir_detect_target(2400, 1600) == 1600`) has the exact same shape as `preview_proxy`.
        rng = np.random.default_rng(19)
        raw = np.clip(rng.normal(0.55, 0.015, (1600, 2400, 3)), 0.05, 0.95).astype(np.float32)
        for y in range(200, 1400, 150):
            for x in range(300, 2100, 200):
                raw[y : y + 2, x : x + 2] = 0.04

        stub = SimpleNamespace(
            state=SimpleNamespace(
                preview_raw=raw,
                preview_proxy=None,
                preview_ir=None,
                preview_ir_proxy=None,
                preview_detect=None,
                preview_detect_proxy=None,
            ),
            _proxy_raw_src=None,
            _proxy_ir_src=None,
            _proxy_detect_src=None,
        )
        proxy = AppController._ensure_interactive_proxy(stub, needs_ir=False, needs_detect=True)
        self.assertIsNotNone(proxy)
        self.assertIsNotNone(stub.state.preview_detect_proxy)

        cfg = replace(WorkspaceConfig(), retouch=RetouchConfig(dust_remove=True, dust_threshold=0.5))
        baseline_proc = ImageProcessor(use_gpu=False)
        want_score, _ = baseline_proc._detect_luma(cfg, raw, "scan1", detect_buffer=None)
        self.assertIsNotNone(want_score)
        want_specks = int((want_score < 1.0).sum())
        self.assertGreater(want_specks, 50)

        # Drag render first, then settled full-res render on the same ImageProcessor instance.
        proc = ImageProcessor(use_gpu=False)
        drag_score, _ = proc._detect_luma(cfg, proxy, "scan1", detect_buffer=stub.state.preview_detect_proxy)
        settled_score, _ = proc._detect_luma(cfg, raw, "scan1", detect_buffer=None)
        self.assertIsNotNone(drag_score)
        self.assertIsNotNone(settled_score)
        np.testing.assert_array_equal(settled_score, want_score)

    def test_chart_fit_source_short_circuits_diptych_before_building_proxy(self):
        from negpy.desktop.controller import AppController

        stub = SimpleNamespace(
            state=SimpleNamespace(preview_raw=np.zeros((2000, 3000, 3), dtype=np.float32)),
            active_diptych=lambda: ({"path": "/a.dng"}, (object(), object())),
            _ensure_interactive_proxy=MagicMock(),
        )
        self.assertIsNone(AppController.chart_fit_source(stub))
        stub._ensure_interactive_proxy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
