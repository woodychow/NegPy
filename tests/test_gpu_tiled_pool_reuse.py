"""A memory-bounded tiled render keeps one tile shape pooled, not one tile."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.lab.models import SharpenMethod
from negpy.infrastructure.gpu.device import GPUDevice

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")


def test_tiles_of_one_shape_share_the_pool_and_the_pixels_do_not_move():
    from negpy.services.rendering import gpu_engine
    from negpy.services.rendering.gpu_engine import GPUEngine

    img = np.random.default_rng(0).uniform(0.2, 0.6, (300, 1000, 3)).astype(np.float32)
    engine = GPUEngine()
    try:
        with patch.object(gpu_engine, "TILE_SIZE_LOW_VRAM", 128), patch.object(gpu_engine, "TILE_SIZE", 128):
            reference, _ = engine._process_tiled(img, WorkspaceConfig(), scale_factor=1.0)
            with patch.object(GPUEngine, "_release_texture_pool", autospec=True, side_effect=GPUEngine._release_texture_pool) as release:
                bounded, _ = engine._process_tiled(img, WorkspaceConfig(), scale_factor=1.0, memory_bounded=True)
    finally:
        engine.destroy_all()
    tiles = 3 * 8
    assert release.call_count < tiles // 2
    np.testing.assert_array_equal(bounded, reference)


def test_tiles_in_flight_do_not_change_the_pixels():
    """One engine, so that the readback buffers of one frame and shape serve the next."""
    from negpy.services.rendering import gpu_engine
    from negpy.services.rendering.gpu_engine import GPUEngine

    rng = np.random.default_rng(1)
    images = [rng.uniform(0.2, 0.6, shape).astype(np.float32) for shape in ((300, 1001, 3), (517, 333, 3), (140, 150, 3))]
    engine = GPUEngine()
    try:
        with patch.object(gpu_engine, "TILE_SIZE_LOW_VRAM", 128):
            renders = []
            for in_flight in (1, 2, 4, 7):
                with patch.object(gpu_engine, "SMALL_TILES_IN_FLIGHT", in_flight):
                    renders.append([engine._process_tiled(i, WorkspaceConfig(), scale_factor=1.0, memory_bounded=True)[0] for i in images])
                assert len(engine._downsample_staging) == in_flight
    finally:
        engine.destroy_all()
    for render in renders[1:]:
        for a, b in zip(renders[0], render, strict=True):
            np.testing.assert_array_equal(a, b)


def _tile_calls(config, shape=(380, 1001, 3)):
    """(size of the image, `tile_padding`, offset in the frame) of every tile of one bounded render."""
    from negpy.services.rendering import gpu_engine
    from negpy.services.rendering.gpu_engine import GPUEngine

    img = np.random.default_rng(2).uniform(0.2, 0.6, shape).astype(np.float32)
    calls = []

    def spy(self, tile, *args, **kwargs):
        if kwargs.get("tiling_mode"):
            calls.append((tile.shape[:2], kwargs["tile_padding"], kwargs["global_offset"]))
        return render(self, tile, *args, **kwargs)

    render = GPUEngine.process_to_texture
    engine = GPUEngine()
    try:
        with patch.object(gpu_engine, "TILE_SIZE_LOW_VRAM", 128), patch.object(GPUEngine, "process_to_texture", spy):
            engine._process_tiled(img, config, scale_factor=1.0, memory_bounded=True)
    finally:
        engine.destroy_all()
    return calls


def test_edge_tiles_are_padded_to_the_size_of_the_others():
    frame_h, frame_w = 380, 1001
    calls = _tile_calls(WorkspaceConfig(), (frame_h, frame_w, 3))
    assert len({size for size, _, _ in calls}) > 1
    assert len({padding[2:] for _, padding, _ in calls}) == 1
    for (h, w), (x, y, full_w, full_h), (left, top) in calls:
        assert 0 <= x <= full_w - w and 0 <= y <= full_h - h
        assert 0 <= left <= frame_w - full_w and 0 <= top <= frame_h - full_h


def test_a_sliver_is_not_padded():
    widths = {padding[2] for _, padding, _ in _tile_calls(WorkspaceConfig(), (380, 1030, 3))}
    assert len(widths) == 2  # 1030 leaves a last column of 6 px


@pytest.mark.parametrize("lab", [{"sharpen_method": SharpenMethod.RL}, {"sharpen_auto_masking": True}])
def test_no_padding_under_a_stage_that_reads_the_whole_tile(lab):
    config = WorkspaceConfig()
    for (h, w), padding, _ in _tile_calls(replace(config, lab=replace(config.lab, sharpen=0.5, **lab))):
        assert padding == (0, 0, w, h)


@pytest.mark.parametrize("place", [(0, 0), (37, 0), (0, 21), (37, 21)])
def test_padding_does_not_change_a_tile(place):
    from negpy.services.rendering.gpu_engine import TILE_HALO, GPUEngine

    h, w = 150, 211
    (x, y), (full_w, full_h), (left, top) = place, (w + 37, h + 21), (120, 90)
    tile = np.random.default_rng(3).uniform(0.2, 0.6, (h, w, 3)).astype(np.float32)
    config = WorkspaceConfig()
    config = replace(
        config,
        lab=replace(config.lab, clahe_strength=0.5, sharpen=0.5),
        finish=replace(config.finish, vignette_stops=0.5, vignette_size=0.6),
    )
    engine = GPUEngine()
    engine.process_to_texture(tile, config)
    cdfs = engine._readback_clahe_cdf()

    def render(img, origin, **kwargs):
        texture, _ = engine.process_to_texture(
            img,
            config,
            tiling_mode=True,
            bounds_override=LogNegativeBounds((-0.8,) * 3, (-0.1,) * 3),
            metered_anchor_override=0.5,
            textural_range_override=0.6,
            global_offset=origin,
            full_dims=(700, 500),
            apply_layout=False,
            vignette_full_crop=(700, 500, *origin),
            clahe_cdf_override=cdfs,
            **kwargs,
        )
        return texture.readback()[:, :, :3]

    try:
        plain = render(tile, (left, top))
        padded = render(tile, (left - x, top - y), tile_padding=(x, y, full_w, full_h))
    finally:
        engine.destroy_all()
    assert padded.shape == (full_h, full_w, 3)
    inner = slice(TILE_HALO, h - TILE_HALO), slice(TILE_HALO, w - TILE_HALO)
    np.testing.assert_array_equal(padded[y : y + h, x : x + w][inner], plain[inner])
