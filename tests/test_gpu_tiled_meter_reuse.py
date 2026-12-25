"""A tiled preview keeps what it metered, so an edit that moves no meter prints with the readings of the last render."""

from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure import models as exposure_models
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.geometry.models import GeometryConfig
from negpy.features.process.models import ProcessConfig, ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering import gpu_engine
from negpy.services.rendering.base_read import NOT_READ
from negpy.services.rendering.gpu_engine import _AFTER_METERS, _TILED_READINGS_KEPT, GPUEngine, _tiled_meter_key
from negpy.services.rendering.image_processor import ImageProcessor

needs_gpu = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

BASE_LOG = (-0.2, -0.4, -0.8)
CAM_XYZ = [[0.7, 0.2, 0.1], [0.3, 0.8, -0.1], [0.05, 0.1, 0.9]]
CAM_WB = [2.1, 1.0, 1.5, 1.0]


def _negative(seed=0, h=300, w=420):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = (xx / w) * 0.4 + (yy / h) * 0.2
    img = np.dstack([0.45 - ramp * 0.5, 0.3 - ramp * 0.35, 0.16 - ramp * 0.18])
    return np.clip(img * np.exp(np.random.default_rng(seed).normal(0.0, 0.35, img.shape)), 1e-5, 1.0).astype(np.float32)


IMG = _negative()


def _config(**sections):
    config = WorkspaceConfig()
    return replace(config, **{name: replace(getattr(config, name), **values) for name, values in sections.items()})


def _edited(config, section, **values):
    return replace(config, **{section: replace(getattr(config, section), **values)})


def _brighter(config):
    return _edited(config, "exposure", density=config.exposure.density + 0.2)


SLIDE = {"process_mode": ProcessMode.E6}
FADED = {**SLIDE, "fade_ratio_r": 0.9, "fade_ratio_g": 0.8, "fade_ratio_b": 0.7, "fade_white_anchor": True, "fade_crossover": 0.6}
CONFIGS = {
    "color": _config(),
    "no neutral": _config(geometry={"rotation": 1, "crop_rect": (0.06, 0.05, 0.93, 0.96), "fine_rotation": 1.2}),
    "bw": _config(process={"process_mode": ProcessMode.BW}),
    "slide": _config(process=SLIDE),
    "faded slide": _config(process=FADED),
    "roll baseline": _config(
        process={"locked_floors": (-2.0, -2.1, -2.2), "locked_ceils": (-0.3, -0.5, -0.8), "use_luma_average": True},
    ),
    "saved bounds": _config(process={"local_floors": (-1.8, -1.9, -2.0), "local_ceils": (-0.3, -0.5, -0.7)}),
    "nothing left to the tiles": _config(
        process={"local_floors": (-1.8, -1.9, -2.0), "local_ceils": (-0.3, -0.5, -0.7)},
        exposure={"auto_exposure": False, "auto_normalize_contrast": False, "cast_removal_strength": 0.0},
    ),
    "local contrast and mask": _config(lab={"clahe_strength": 0.5}, exposure={"contrast_mask_strength": 0.5, "diffusion": 0.4}),
}


@pytest.fixture
def engine():
    engine = GPUEngine()
    with patch.object(gpu_engine, "TILE_SIZE_LOW_VRAM", 256), patch.object(gpu_engine, "TILING_THRESHOLD_PX", 1):
        yield engine
    engine.destroy_all()


def _plain(value):
    """``value`` in a form that compares by its numbers."""
    if isinstance(value, LogNegativeBounds):
        return (*value.floors, *value.ceils)
    if isinstance(value, np.ndarray):
        return (value.shape, value.tobytes())
    if isinstance(value, (tuple, list)):
        return tuple(_plain(v) for v in value)
    return "texture" if isinstance(value, GPUTexture) else repr(value)


def _shrinks():
    """Counts the shrunk copies of the photo that the meters read."""
    return patch.object(gpu_engine, "_downsample_for_analysis", wraps=gpu_engine._downsample_for_analysis)


def _render(engine, config, source="photo", img=IMG, **kwargs):
    """The pixels, the metrics and how often the photo was shrunk for a meter."""
    options = {"source_base_log": BASE_LOG, "cam_xyz": CAM_XYZ, "camera_wb": CAM_WB, **kwargs}
    with _shrinks() as grids:
        out, metrics = engine.process(img, config, memory_bounded=True, analysis_source_hash=source, render_size_ref=420.0, **options)
    return np.array(out), {k: _plain(v) for k, v in metrics.items() if k != "base_positive"}, grids.call_count


def _assert_same(got, expected):
    np.testing.assert_array_equal(got[0], expected[0])
    assert got[1] == expected[1]


@needs_gpu
@pytest.mark.parametrize("name", CONFIGS)
def test_an_edit_after_the_meters_prints_with_the_kept_readings(engine, name):
    config = CONFIGS[name]
    first = _render(engine, config)
    kept = _render(engine, _brighter(config))
    fresh = _render(engine, _brighter(config), source=None)
    assert first[2] == fresh[2] > 0 == kept[2]
    _assert_same(kept, fresh)
    assert not np.array_equal(kept[0], first[0])


@needs_gpu
@pytest.mark.parametrize("name", ["color", "slide"])
@pytest.mark.parametrize("field", sorted(_AFTER_METERS))
def test_the_sliders_after_the_meters_move_no_reading(engine, name, field):
    config = _edited(CONFIGS[name], "process", **{field: 20.0 if field == "hue_trim" else 0.08})
    _render(engine, CONFIGS[name])
    kept = _render(engine, config)
    assert kept[2] == 0
    _assert_same(kept, _render(engine, config, source=None))


@needs_gpu
def test_a_base_read_by_the_render_itself_is_kept(engine):
    config = CONFIGS["color"]
    _render(engine, config, source_base_log=NOT_READ)
    kept = _render(engine, _brighter(config), source_base_log=NOT_READ)
    assert kept[2] == 0 and "film_base_density" in kept[1]
    _assert_same(kept, _render(engine, _brighter(config), source=None, source_base_log=NOT_READ))


@needs_gpu
def test_the_reference_pass_takes_every_kept_reading(engine):
    _render(engine, CONFIGS["color"])
    with patch.object(engine, "process_to_texture", wraps=engine.process_to_texture) as passes:
        _render(engine, _brighter(CONFIGS["color"]))
    given, (_, readings, _) = passes.call_args_list[0].kwargs, engine._tiled_readings[-1]
    assert given["metered"] is True
    for name in ("metered_anchor", "textural_range", "shadow_point", "highlight_point"):
        assert given[f"{name}_override"] == readings[name] is not None
    assert given["bounds_override"] is readings["log_bounds"]
    assert given["neutral_axis_override"] is readings["neutral_axis_refs"] is not None


@needs_gpu
def test_a_render_of_an_unnamed_source_keeps_nothing(engine):
    assert [_render(engine, CONFIGS["color"], source=None)[2] for _ in range(2)] == [2, 2]
    assert not engine._tiled_readings


def _with(config, section, field, value):
    """``config`` with a value its section would not let in."""
    changed = replace(getattr(config, section))
    object.__setattr__(changed, field, value)
    return replace(config, **{section: changed})


@pytest.mark.parametrize(
    ("section", "field"),
    [("process", f.name) for f in fields(ProcessConfig)] + [("geometry", f.name) for f in fields(GeometryConfig)],
)
def test_every_film_and_geometry_setting_counts_unless_it_is_listed(section, field):
    config = WorkspaceConfig()
    same = _tiled_meter_key(_with(config, section, field, "another value")) == _tiled_meter_key(config)
    assert same is (field in _AFTER_METERS)


def test_the_listed_sliders_exist():
    assert _AFTER_METERS <= {f.name for f in fields(ProcessConfig)}


@pytest.mark.parametrize("change", [{"cast_removal_strength": 0.0}, {"auto_exposure": False}, {"auto_normalize_contrast": False}])
def test_switching_a_meter_changes_the_key(change):
    config = WorkspaceConfig()
    assert _tiled_meter_key(_edited(config, "exposure", **change)) != _tiled_meter_key(config)


@pytest.mark.parametrize(("owner", "name"), [(exposure_models, "TARGETS_REVISION"), (gpu_engine.APP_CONFIG, "preview_render_size")])
def test_new_targets_and_another_meter_size_change_the_key(owner, name):
    before = _tiled_meter_key(WorkspaceConfig())
    with patch.object(owner, name, getattr(owner, name) + 1):
        assert _tiled_meter_key(WorkspaceConfig()) != before


OTHER_SOURCES = {
    "photo": {"source": "another photo", "img": _negative(1)},
    "size": {"img": _negative(1, 280, 400)},
    "scale": {"scale_factor": 1.7},
    "bounds": {"bounds_override": LogNegativeBounds((-1.7, -1.8, -1.9), (-0.3, -0.4, -0.6))},
    "camera matrix": {"cam_xyz": [[0.6, 0.3, 0.1], [0.2, 0.9, -0.1], [0.05, 0.2, 0.8]]},
    "white balance": {"camera_wb": [1.4, 1.0, 2.2, 1.0]},
    "picked base": {"film_base": (-0.1, -0.3, -0.7)},
    "read base": {"source_base_log": (-0.15, -0.35, -0.75)},
    "no readouts": {"readback_metrics": False},
}


@needs_gpu
@pytest.mark.parametrize("change", OTHER_SOURCES)
def test_another_source_is_metered(engine, change):
    config = CONFIGS["faded slide" if change in ("camera matrix", "white balance") else "color"]
    _render(engine, config)
    other = _render(engine, config, **OTHER_SOURCES[change])
    fresh = _render(engine, config, **{**OTHER_SOURCES[change], "source": None})
    assert other[2] == fresh[2] > 0
    _assert_same(other, fresh)


@needs_gpu
def test_the_least_recently_used_readings_go_first(engine):
    new = _TILED_READINGS_KEPT
    # A setting used again counts once, so it pushes nothing out; the new one then replaces the first unused.
    order = [*range(new), 5, 5, 5, 0, new, 0, 1]
    grids = [_render(engine, _config(process={"luma_range_clip": 0.01 * i}))[2] for i in order]
    assert grids == [2] * new + [0, 0, 0, 0, 2, 0, 2]
    assert len(engine._tiled_readings) == _TILED_READINGS_KEPT


@needs_gpu
def test_a_drag_and_a_tiled_render_keep_their_own_readings(engine):
    """A slider drag renders a small copy between two tiled renders."""
    config, small = CONFIGS["color"], np.ascontiguousarray(IMG[::2, ::2])

    def drag(settings):
        with _shrinks() as grids:
            engine.process_to_texture(small, settings, source_hash="small", analysis_source_hash="small", source_base_log=BASE_LOG)
        return grids.call_count

    grids = [_render(engine, config)[2], drag(config)]
    for _ in range(2):
        config = _brighter(config)
        grids += [drag(config), _render(engine, config)[2]]
    assert grids == [2, 1, 0, 0, 0, 0]


@needs_gpu
def test_a_preview_edit_reuses_the_readings():
    processor = ImageProcessor()
    config = CONFIGS["color"]
    grids = []
    with patch.object(gpu_engine, "TILING_THRESHOLD_PX", 1):
        for settings in (config, _brighter(config), _edited(config, "geometry", rotation=1)):
            with _shrinks() as made:
                processor.run_pipeline(IMG, settings, "photo", render_size_ref=420.0)
            grids.append(made.call_count)
    processor.destroy_all()
    assert grids == [2, 0, 2]


@needs_gpu
@pytest.mark.parametrize("threshold", [1, 10**9], ids=["tiled", "untiled"])
@pytest.mark.parametrize("change", ["cut", "orientation"])
def test_other_pixels_of_the_same_size_are_metered(threshold, change):
    """The crop box of a half-frame split can move without a change of size, under the same file hash."""
    renders = []
    first, moved = (
        {"gain_slices": ((1, 0.5, (0.1, 0.1, 0.8, 0.9), 0.0, "x"),)},
        {"gain_slices": ((1, 0.5, (0.2, 0.1, 0.9, 0.9), 0.0, "x"),)},
    )
    if change == "orientation":
        first, moved = {"source_orientation": 1}, {"source_orientation": 3}
    with patch.object(gpu_engine, "TILING_THRESHOLD_PX", threshold):
        for before in ([(IMG, first)], []):
            processor = ImageProcessor()
            for img, source in [*before, (_negative(1) * 0.6, moved)]:
                frame, metrics = processor.run_pipeline(img, CONFIGS["bw"], "photo#1", render_size_ref=420.0, **source)
            renders.append((frame if isinstance(frame, np.ndarray) else frame.readback()[:, :, :3].copy(), _plain(metrics["log_bounds"])))
            processor.destroy_all()
    np.testing.assert_array_equal(renders[0][0], renders[1][0])
    assert renders[0][1] == renders[1][1]
