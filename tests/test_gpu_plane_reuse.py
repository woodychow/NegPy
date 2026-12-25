"""The Contrast Mask and Diffusion planes are reused only between renders of one photo: by a slider drag, and by the
reference pass of a tiled render, which sets the CLAHE table every tile reads. A contact sheet frame names no photo."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.rendering import gpu_engine
from negpy.services.rendering.gpu_engine import GPUEngine

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

LOCKED = {"locked_floors": (-2.0, -2.1, -2.2), "locked_ceils": (-0.3, -0.5, -0.8), "use_luma_average": True, "use_color_average": True}
PLANES = pytest.mark.parametrize("plane", [{"diffusion": 0.6}, {"contrast_mask_strength": 1.0}], ids=["diffusion", "contrast mask"])


def _negative(seed, h=300, w=2400):
    """Blocks of random color density, wider than one tile: two seeds are two photos of one size."""
    density = np.random.default_rng(seed).uniform(0.3, 2.0, (3, 12, 3)).astype(np.float32)
    return np.ascontiguousarray(10.0 ** -np.kron(density, np.ones((h // 3, w // 12, 1), dtype=np.float32)))


def _config(plane, **process):
    s = WorkspaceConfig()
    return replace(
        s,
        process=replace(s.process, process_mode=ProcessMode.C41, **LOCKED, **process),
        exposure=replace(s.exposure, **plane),
        lab=replace(s.lab, clahe_strength=0.5),
    )


def _last(render, *frames):
    """The last of these (image, config) frames, rendered in turn on one new engine."""
    engine = GPUEngine()
    try:
        for img, config in frames:
            out, _ = render(engine, img, config)
        return np.array(out)
    finally:
        engine.destroy_all()


DIFFUSION = {"diffusion": 0.6}


def _named(name):
    """Renders under a source hash: every photo's own size suffices to tile it."""

    def render(engine, img, config):
        with patch.object(gpu_engine, "TILING_THRESHOLD_PX", 1):
            return engine.process(img, config, analysis_source_hash=name or f"photo {img[0, 0, 0]}")

    return render


def _unnamed(engine, img, config):
    return engine._process_tiled(img, config, scale_factor=1.0)


@pytest.mark.parametrize("render", [_unnamed, _named(None)], ids=["no hash", "hash"])
def test_a_tiled_render_does_not_depend_on_the_photo_before(render):
    before, img, config = _negative(1), _negative(2), _config(DIFFUSION)
    np.testing.assert_array_equal(_last(render, (before, config), (img, config)), _last(render, (img, config)))


@pytest.mark.parametrize("render", [_unnamed, _named("photo")], ids=["no hash", "hash"])
def test_a_crosstalk_move_reaches_a_tiled_render(render):
    img, off, on = _negative(2), _config(DIFFUSION), _config(DIFFUSION, crosstalk_strength=1.0)
    np.testing.assert_array_equal(_last(render, (img, off), (img, on)), _last(render, (img, on)))


@PLANES
def test_a_crosstalk_move_reaches_the_preview(plane):
    img, off, on = _negative(2), _config(plane), _config(plane, crosstalk_strength=1.0)

    def preview(engine, img, config):
        texture, metrics = engine.process_to_texture(img, config, source_hash="photo", analysis_source_hash="photo")
        return texture.readback(), metrics

    np.testing.assert_array_equal(_last(preview, (img, off), (img, on)), _last(preview, (img, on)))


def test_a_tiled_edit_keeps_the_reference_grid():
    """The tiles take a grid of the whole photo per render; only the reference pass keeps its own."""
    img, config, engine = _negative(2), _config(DIFFUSION), GPUEngine()
    calls = []
    try:
        for density in (1.0, 1.1, 1.2):
            edit = replace(config, exposure=replace(config.exposure, density=density))
            with patch.object(gpu_engine, "diffusion_grid", wraps=gpu_engine.diffusion_grid) as grids:
                _named("photo")(engine, img, edit)
            calls.append(grids.call_count)
    finally:
        engine.destroy_all()
    assert calls == [2, 1, 1]


@PLANES
def test_a_render_without_a_source_hash_does_not_depend_on_the_photo_before(plane):
    before, img, config = _negative(1), _negative(2), _config(plane)
    bounds = LogNegativeBounds(LOCKED["locked_floors"], LOCKED["locked_ceils"])

    def direct(engine, img, config):
        return engine.process(img, config, bounds_override=bounds, readback_metrics=False)

    np.testing.assert_array_equal(_last(direct, (before, config), (img, config)), _last(direct, (img, config)))
