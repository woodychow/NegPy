"""Same-pixel color floor refs: the color bounds pass must read the dense
(highlight) endpoint from one shared, chroma-gated pixel set instead of
independent per-channel percentiles — colored highlight content (sunset sky,
red car) is scene content, not film cast. The thin end stays percentile-based:
nothing on real film is thinner than base, so per-channel ceils are physically
anchored. When the dense end holds no trustworthy neutrals, the pass falls back
to the percentile method bit-exact.

Images stay under the analysis grid so the block-median prefilter is a no-op and
in-test replications of the percentile pass are exact.
"""

import numpy as np
import pytest

from negpy.features.exposure.normalization import (
    _sample_log_bounds,
    analyze_log_exposure_bounds_from_log,
)

_H, _W = 400, 300
_BASE = (-0.10, -0.22, -0.32)
_GAMMA = 0.7


def _ramp() -> np.ndarray:
    E = np.linspace(0.0, 1.0, _H, dtype=np.float32)
    log = np.empty((_H, _W, 3), np.float32)
    for ch in range(3):
        log[:, :, ch] = (_BASE[ch] - _GAMMA * E)[:, None]
    return log


def _percentile_recombined(img_log: np.ndarray, color_clip: float = 1.0):
    """The recombination on independent per-channel percentiles at both ends."""
    from negpy.features.exposure.models import EXPOSURE_CONSTANTS

    floors, ceils = _sample_log_bounds(img_log, 0.0, float(EXPOSURE_CONSTANTS["base_luma_clip"]))
    c_floors, c_ceils = _sample_log_bounds(img_log, color_clip, 0.0)
    spans = [c_floors[ch] - c_ceils[ch] for ch in range(3)]
    total = sum(spans)
    reach_f = sum(floors[ch] - c_floors[ch] for ch in range(3)) / total
    reach_c = sum(ceils[ch] - c_ceils[ch] for ch in range(3)) / total
    return (
        [c_floors[ch] + reach_f * spans[ch] for ch in range(3)],
        [c_ceils[ch] + reach_c * spans[ch] for ch in range(3)],
    )


def _dev(vals) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    return v - v.mean()


def test_colored_dense_content_no_longer_reads_as_cast():
    # A red content block denser in R than any neutral highlight owns red's
    # dense percentile; the luma-band same-pixel refs must ignore it.
    log = _ramp()
    block = slice(0, int(0.08 * _W))
    log[:, block, 0] = _BASE[0] - 0.95
    log[:, block, 1] = _BASE[1] - 0.20
    log[:, block, 2] = _BASE[2] - 0.20

    bounds = analyze_log_exposure_bounds_from_log(log, color_clip=1.0)
    truth = _dev(_BASE)  # equal gammas: floor deviations = base (mask) deviations
    new_err = np.abs(_dev(bounds.floors) - truth).max()
    assert new_err < 0.02, f"same-pixel floors polluted (err={new_err:.3f})"

    pct_floors, _ = _percentile_recombined(log)
    pct_err = np.abs(_dev(pct_floors) - truth).max()
    assert pct_err > 0.10, "fixture must actually break the percentile pass"


def test_neutral_frame_matches_percentile_pass():
    # With neutral extremes both estimators must agree (no invented tint).
    log = _ramp()
    bounds = analyze_log_exposure_bounds_from_log(log, color_clip=1.0)
    pct_floors, _ = _percentile_recombined(log)
    np.testing.assert_allclose(_dev(bounds.floors), _dev(pct_floors), atol=5e-3)


def test_no_neutral_dense_end_falls_back_bit_exact():
    # Dense end made ONLY of strongly split R/B content: the chroma cap rejects
    # the band and the whole color pass reproduces the percentile method.
    log = _ramp()
    dense = slice(int(0.90 * _H), _H)
    log[dense, 0::2, 0] -= 0.65
    log[dense, 0::2, 2] += 0.65
    log[dense, 1::2, 0] += 0.65
    log[dense, 1::2, 2] -= 0.65

    bounds = analyze_log_exposure_bounds_from_log(log, color_clip=1.0)
    pct_floors, pct_ceils = _percentile_recombined(log)
    np.testing.assert_allclose(bounds.floors, pct_floors, atol=1e-9)
    np.testing.assert_allclose(bounds.ceils, pct_ceils, atol=1e-9)


def test_thin_end_stays_percentile_based():
    # The ceiling color refs are the percentile ones (base is anchored); the dense refs reach
    # the ceiling only through the span that scales its luma reach.
    log = _ramp()
    block = slice(0, int(0.08 * _W))
    log[:, block, 0] = _BASE[0] - 0.95
    bounds = analyze_log_exposure_bounds_from_log(log, color_clip=1.0)
    _, pct_ceils = _percentile_recombined(log)
    np.testing.assert_allclose(bounds.ceils, pct_ceils, atol=5e-3)


def _graded(gammas: tuple) -> np.ndarray:
    """One gray scale per channel at its own density range, with speculars past it."""
    E = np.linspace(0.0, 1.0, _H, dtype=np.float32)
    log = np.empty((_H, _W, 3), np.float32)
    for ch in range(3):
        log[:, :, ch] = (_BASE[ch] - gammas[ch] * E)[:, None]
        log[-1, :8, ch] = _BASE[ch] - gammas[ch] * 1.6
    return log


def test_unequal_channel_ranges_keep_a_gray_scale_neutral():
    # A film whose channels differ in density range: every gray step must normalize to the
    # same value in all three channels.
    log = _graded((0.3, 0.65, 0.2))
    bounds = analyze_log_exposure_bounds_from_log(log, color_clip=1.0)
    norm = np.stack(
        [(log[: _H - 1, 0, ch] - bounds.floors[ch]) / (bounds.ceils[ch] - bounds.floors[ch]) for ch in range(3)],
        axis=-1,
    )
    assert np.ptp(norm, axis=1).max() < 5e-3


def test_headroom_margin_widens_every_channel_alike():
    # A negative Luma Range Clip widens each window by one fraction of its own span, and by the
    # margin on average in log units, even with one channel near flat.
    log = _graded((0.6, 0.65, 0.05))
    margin = 0.1
    at_zero = analyze_log_exposure_bounds_from_log(log, percentile_clip=0.0, color_clip=1.0)
    widened = analyze_log_exposure_bounds_from_log(log, percentile_clip=-margin, color_clip=1.0)
    w0 = np.subtract(at_zero.ceils, at_zero.floors)
    w1 = np.subtract(widened.ceils, widened.floors)
    growth = w1 / w0
    assert np.ptp(growth) < 1e-6
    assert np.mean(w1 - w0) == pytest.approx(2 * margin, abs=1e-6)


_FILM = np.array((0.55, 0.70, 0.90))  # density range per channel: what a gray scale must measure
_WHITE, _HAZE, _BLUE = (1.0, 1.0, 1.0), (0.945, 1.015, 1.07), (0.45, 0.65, 0.85)
_CLOUD = (0.9, 0.9, 0.9)
_FLOWERS = tuple((r, g, b) for r, g in ((1.2, 1.05), (1.25, 0.95), (1.3, 0.95)) for b in (0.55, 0.65, 0.75))


def _landscape(horizon=_HAZE, zenith=_BLUE, highlights=(_WHITE,), h=480, w=320, sky=0.55, cover=4, rough=0.0) -> np.ndarray:
    """A smooth sky, a third of it at its horizon color, over textured gray ground. In a strip of the
    ground, one patch in `cover` is one of `highlights`. `rough` patches the upper half of the sky by
    that much. Colors are per-channel exposure, 1 at white."""
    rng = np.random.default_rng(3)
    sky_rows, patch = int(h * sky), max(1, h // 60)
    tile = np.ones((patch, patch))
    fall = np.linspace(0.0, 1.5, sky_rows).clip(max=1.0)[:, None, None]
    exposure = np.empty((h, w, 3))
    exposure[:sky_rows] = (1.0 - fall) * np.array(zenith) + fall * np.array(horizon)
    if rough:
        signs = np.random.default_rng(4).choice((-rough, rough), (sky_rows // patch + 1, w // patch + 1))
        exposure[: sky_rows // 2] += np.kron(signs, tile)[: sky_rows // 2, :w, None]
    ground = rng.uniform(0.1, 0.7, ((h - sky_rows) // patch + 1, w // patch + 1))
    exposure[sky_rows:] = np.kron(ground, tile)[: h - sky_rows, :w, None]
    picked = np.kron(rng.integers((1 - cover) * len(highlights), len(highlights), (10, w // patch + 1)), tile)[:, :w]
    strip = exposure[h - 14 * patch : h - 4 * patch]
    for i, color in enumerate(highlights):
        strip[picked == i] = color
    exposure += rng.normal(0.0, 0.004, exposure.shape)
    return np.ascontiguousarray(np.array(_BASE) - _FILM * exposure, dtype=np.float32)


def _measure(log, luma_clip=0.0) -> np.ndarray:
    """Each channel's measured density range against green's, over the film's own: 1 is correct."""
    b = analyze_log_exposure_bounds_from_log(np.ascontiguousarray(log), percentile_clip=luma_clip, color_clip=1.0)
    spans = np.subtract(b.ceils, b.floors)
    return (spans / spans[1]) / (_FILM / _FILM[1])


def _error(log) -> float:
    return float(np.abs(_measure(log) - 1.0).max())


@pytest.fixture
def without_sky_rule(monkeypatch):
    from negpy.features.exposure.models import EXPOSURE_CONSTANTS

    def call(fn, *args):
        with monkeypatch.context() as m:
            m.setitem(EXPOSURE_CONSTANTS, "color_bounds_sky_share", (2.0, 3.0))
            return fn(*args)

    return call


def test_horizon_haze_is_not_white_under_a_clear_sky(without_sky_rule):
    log = _landscape()
    assert without_sky_rule(_error, log) > 0.05, "the scene must read its haze as white without the rule"
    assert _error(log) < 0.03


@pytest.mark.parametrize(
    "scene",
    [
        pytest.param(dict(horizon=_WHITE, zenith=_CLOUD, highlights=((1.03, 1.0, 0.93),)), id="cloud over warm patches"),
        pytest.param(dict(zenith=(0.85, 0.65, 0.45)), id="smooth warm wall"),
        pytest.param(dict(sky=0.05), id="little sky"),
        pytest.param(dict(highlights=((0.92, 1.05, 0.82),), cover=8), id="patches yellower than daylight"),
        pytest.param(dict(highlights=((1.12, 0.99, 1.06),)), id="patches pinker than daylight"),
        pytest.param(dict(horizon=(1.01, 1.01, 1.08)), id="haze more violet than daylight"),
        pytest.param(dict(highlights=_FLOWERS, cover=8), id="flowers"),
    ],
)
def test_the_sky_rule_leaves_these_frames_bit_exact(without_sky_rule, scene):
    log = _landscape(**scene)
    np.testing.assert_array_equal(_measure(log), without_sky_rule(_measure, log))


def test_a_few_pale_flowers_among_many_are_not_white(without_sky_rule):
    log = _landscape(highlights=(*_FLOWERS, (1.05, 1.02, 0.95)))
    assert np.abs(_measure(log) - without_sky_rule(_measure, log)).max() < 0.02


def test_a_rough_blue_surface_is_not_sky(without_sky_rule):
    log = _landscape(rough=0.1)
    assert np.abs(_measure(log) - without_sky_rule(_measure, log)).max() < 0.02


def test_a_small_white_patch_moves_the_white_less_than_a_large_one(without_sky_rule):
    log = _landscape(highlights=((0.6, 0.6, 0.6),))
    log[:264] = log[263::-1].copy()  # the haze away from the ground, which would give it texture
    moved = []
    for side in (0, 8, 16, 24):
        log[400 : 400 + side, 150 : 150 + side] = np.array(_BASE) - _FILM
        moved.append(np.abs(_measure(log) - without_sky_rule(_measure, log)).max())
    assert moved[0] == 0.0 and moved[1] < 0.02 and moved[2] < 0.055 and moved[3] > 0.06


def test_more_sky_moves_the_white_step_by_step(without_sky_rule):
    moved = [
        np.abs(_measure(log) - without_sky_rule(_measure, log)).max() for log in (_landscape(sky=s) for s in np.arange(0.06, 0.61, 0.02))
    ]
    assert moved[0] == 0.0 and moved[-1] > 0.05
    assert max(np.abs(np.diff(moved))) < 0.03


def test_a_small_crop_or_a_coarser_grid_barely_changes_the_color():
    log = _landscape(h=960, w=640)
    crops = np.array([_measure(log[i:, i // 2 :]) for i in range(0, 48, 3)])
    assert np.abs(np.diff(crops, axis=0)).max() < 0.004
    half = log.reshape(480, 2, 320, 2, 3).mean((1, 3))
    np.testing.assert_allclose(_measure(half), _measure(log), atol=0.01)


@pytest.mark.parametrize("highlights", [(_WHITE,), (_WHITE, (1.3, 1.0, 0.6))], ids=["white", "white and orange"])
def test_luma_range_clip_does_not_change_what_the_sky_rule_does(without_sky_rule, highlights):
    log = _landscape(highlights=highlights)
    drift = [_measure(log, clip) - without_sky_rule(_measure, log, clip) for clip in (0.0, 0.3, 1.0, 3.0, 5.0)]
    np.testing.assert_allclose(drift, [drift[0]] * len(drift), atol=0.01)


@pytest.mark.parametrize("shape", [(480, 320), (481, 327), (487, 330)])
def test_the_sky_rule_does_not_depend_on_orientation(shape):
    log = _landscape(h=shape[0], w=shape[1])
    results = [_measure(v) for k in range(4) for v in (np.rot90(log, k), np.rot90(log, k)[:, ::-1])]
    np.testing.assert_allclose(results, [results[0]] * len(results), atol=1e-6)
