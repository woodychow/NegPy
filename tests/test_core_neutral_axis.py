"""The neutral axis and the channel sort against NumPy."""

import numpy as np
import pytest

import negpy_core
from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R
from negpy.features.exposure import normalization as N
from negpy.features.exposure.models import EXPOSURE_CONSTANTS as C

FLOORS, CEILS = np.array([-2.6, -2.4, -2.9]), np.array([-0.5, -0.4, -0.7])
BOUNDS = N.LogNegativeBounds(tuple(FLOORS), tuple(CEILS))


def _chroma(v):
    r, g, b = v[:, 0], v[:, 1], v[:, 2]
    return np.sqrt(((r - g) ** 2 + (g - b) ** 2 + (r - b) ** 2) / 3.0)


def _subjects(norm):
    dr, db = norm[:, 0] - norm[:, 1], norm[:, 2] - norm[:, 1]
    t, s = (dr + db) / 2.0, (dr - db) / 2.0
    hue, chroma = np.degrees(np.arctan2(-s, t)), np.hypot(t, s)
    sectors = [(C[f"neutral_axis_{name}_chroma"], *C[f"neutral_axis_{name}_hue"]) for name in ("foliage", "sky")]
    return np.logical_or.reduce([(chroma > floor) & (hue > lo) & (hue < hi) for floor, lo, hi in sectors])


def _band(log, norm, luma, limits, chroma, cap):
    inside = np.nonzero((luma >= limits[0]) & (luma <= limits[1]))[0]
    if inside.size < C["neutral_axis_min_pixels"]:
        return None
    # Python floats keep the arithmetic in float32.
    picked = inside[chroma[inside] <= float(np.quantile(chroma[inside], C["neutral_axis_chroma_quantile"]))]
    near = float(np.median(chroma[picked]))
    if picked.size < C["neutral_axis_min_pixels"] or near > cap:
        return None
    green = float(np.median(log[picked, 1]))
    red, blue = (green + float(np.median(log[picked, ch] - log[picked, 1])) for ch in (0, 2))
    offsets = (norm[picked][:, (0, 2)] - norm[picked][:, 1:2]).astype(np.float64)
    p10, p90 = np.percentile(offsets, (10.0, 90.0), axis=0)
    return np.array([red, green, blue]), near, picked.size, float(np.max(p90 - p10))


def _numpy_axis(log, exclude_subjects):
    norm = N.normalize_log_image(log, BOUNDS).reshape(-1, 3)
    luma = LUMA_R * norm[:, 0] + LUMA_G * norm[:, 1] + LUMA_B * norm[:, 2]
    log = log.reshape(-1, 3)
    if exclude_subjects:
        keep = ~_subjects(norm)
        log, norm, luma = log[keep], norm[keep], luma[keep]
    mid_band, shadow_band, highlight_band = (C[f"neutral_axis_{name}_band"] for name in ("mid", "shadow", "highlight"))
    first = [_band(log, norm, luma, band, _chroma(norm), C["neutral_axis_first_pass_cap"]) for band in (mid_band, shadow_band)]
    if None in [f and True for f in first]:
        return None
    nm, ns = ((refs - FLOORS) / (CEILS - FLOORS) for refs, *_ in first)
    graded = norm.copy()
    for ch in (0, 2):
        a = float((nm[1] - ns[1]) / (nm[ch] - ns[ch]))
        graded[:, ch] = a * norm[:, ch] + float(nm[1] - a * nm[ch])
    cap = C["neutral_axis_chroma_cap"]
    mid, shadow, highlight = (_band(log, norm, luma, band, _chroma(graded), cap) for band in (mid_band, shadow_band, highlight_band))
    if mid is None or shadow is None:
        return None
    dm, ds = ((refs - FLOORS) / (CEILS - FLOORS) for refs in (mid[0], shadow[0]))
    spread = max(abs((dm[ch] - dm[1]) - (ds[ch] - ds[1])) for ch in (0, 2))
    agree = 1.0 - min(max(spread - C["neutral_axis_agreement_deadzone"], 0.0) / C["neutral_axis_agreement_scale"], 1.0)
    single = 1.0 - min(max(max(mid[3], shadow[3]) - C["neutral_axis_width_deadzone"], 0.0) / C["neutral_axis_width_scale"], 1.0)
    size = mid[2] / (mid[2] + C["neutral_axis_confidence_n0"])
    confidence = float(np.clip((1.0 - max(mid[1], shadow[1]) / cap) * size * agree * single, 0.0, 1.0))
    return tuple(mid[0]), tuple(shadow[0]), None if highlight is None else tuple(highlight[0]), confidence


def _scene(seed, shape, spread, high=1.05):
    """A log grid of every tone, `spread` from gray, under a cast."""
    rng = np.random.default_rng(seed)
    tone = rng.uniform(-0.05, high, (*shape, 1))
    norm = tone * (1.04, 1.0, 0.95) + (0.02, 0.0, -0.03) + rng.normal(0.0, spread, (*shape, 3))
    return (norm * (CEILS - FLOORS) + FLOORS).astype(np.float32)


@pytest.mark.parametrize("exclude_subjects", [True, False])
@pytest.mark.parametrize(
    ("seed", "shape", "spread", "high"),
    [
        (1, (211, 307), 0.03, 1.05),
        (2, (400, 600), 0.09, 1.05),
        (3, (331, 257), 0.2, 1.05),
        (4, (90, 40), 0.05, 1.05),
        (5, (200, 200), 0.04, 0.6),
    ],
)
def test_neutral_axis_matches_numpy(monkeypatch, seed, shape, spread, high, exclude_subjects):
    monkeypatch.setattr(N, "_block_median_grid", lambda grid: grid)
    log = _scene(seed, shape, spread, high)
    got = N.measure_neutral_axis_from_log(log, BOUNDS, exclude_subjects=exclude_subjects)
    assert got == _numpy_axis(log, exclude_subjects)
    assert (got is None) is (high < 0.7)


def test_neutral_axis_leaves_out_nan_cells():
    log = _scene(6, (300, 400), 0.04)
    log[::7, ::5, 1] = np.nan
    valid = log[np.isfinite(log).all(axis=2)][None]
    consts = (
        0.3,
        0.29,
        0.55,
        64,
        (0.1, 0.3),
        (0.4, 0.6),
        (0.72, 0.92),
        (0.03, -25.0, 80.0),
        (0.06, -150.0, -60.0),
        256.0,
        (0.1, 0.2),
        (0.15, 0.3),
    )
    got, want = (negpy_core.neutral_axis(np.ascontiguousarray(g), tuple(FLOORS), tuple(CEILS), True, consts) for g in (log, valid))
    assert got is not None and got == want


@pytest.mark.parametrize("cells", [1, 5, 65535, 65536, 65537, 200_001])
def test_sorted_channels_match_numpy(cells):
    grid = np.random.default_rng(cells).normal(0.0, 1.0, (cells, 1, 3)).astype(np.float32)
    grid[::97, 0, 1] = np.nan
    grid[::89, 0, 2] = np.inf
    grid[::83, 0, 0] = -np.inf
    np.testing.assert_array_equal(N.sorted_channel_grid(grid).reshape(-1, 3), np.sort(grid.reshape(-1, 3), axis=0))
