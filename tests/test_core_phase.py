"""Quality gate for negpy_core.phase_correlate, the float64 port of cv2.phaseCorrelate."""

import cv2
import numpy as np
import pytest
from core_oracle import cv2_oracle

import negpy_core

SHIFTS = [(3.0, -2.0), (0.4, 1.7), (-12.3, 5.5), (0.0, 0.0), (7.75, -0.25)]


def _texture(seed, shape):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.uniform(0, 1, shape).astype(np.float32), (0, 0), 2.5)


def _shifted(img, dx, dy):
    h, w = img.shape
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize("shape", [(300, 400), (257, 361), (512, 1024)])
@pytest.mark.parametrize("dx,dy", SHIFTS)
def test_recovers_the_true_shift(shape, dx, dy):
    """Within the bias of the 5x5 peak centroid, which cv2 shares."""
    base = _texture(sum(shape), shape)
    (gx, gy), response = negpy_core.phase_correlate(base, _shifted(base, dx, dy))
    assert abs(gx - dx) < 0.2 and abs(gy - dy) < 0.2
    assert response > 0.5


@pytest.mark.parametrize("shape", [(257, 361), (300, 401), (375, 270)])
def test_an_odd_padded_size_reads_no_shift_as_zero(shape):
    base = _texture(3, shape)
    (gx, gy), _ = negpy_core.phase_correlate(base, base.copy())
    assert abs(gx) < 1e-6 and abs(gy) < 1e-6


@cv2_oracle
@pytest.mark.parametrize("shape", [(300, 400), (257, 361)])
@pytest.mark.parametrize("dx,dy", SHIFTS)
def test_stays_near_cv2(shape, dx, dy):
    """cv2 measures from n / 2.0, half a pixel off along an odd padded axis."""
    h, w = shape
    base = _texture(7, shape)
    mov = _shifted(base, dx, dy)
    (cx, cy), _ = cv2.phaseCorrelate(base, mov, cv2.createHanningWindow((w, h), cv2.CV_32F))
    cx -= 0.5 * (cv2.getOptimalDFTSize(w) % 2)
    cy -= 0.5 * (cv2.getOptimalDFTSize(h) % 2)
    (gx, gy), _ = negpy_core.phase_correlate(base, mov)
    assert abs(gx - cx) < 0.05 and abs(gy - cy) < 0.05


def test_recovers_the_shift_at_16_bit_scale():
    base = _texture(11, (684, 1024)) * 65535
    (gx, gy), _ = negpy_core.phase_correlate(base, _shifted(base, 3.0, -2.0))
    assert abs(gx - 3.0) < 0.5 and abs(gy + 2.0) < 0.5


def test_rejects_mismatched_planes():
    with pytest.raises(ValueError):
        negpy_core.phase_correlate(np.zeros((4, 4), np.float32), np.zeros((4, 5), np.float32))


@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (0.5, -0.5), (0.27, 1.71), (-19.4, 13.3)])
def test_window_shifts_reads_between_pixels(dx, dy):
    base = _texture(5, (400, 500)) + 0.2
    mov = cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, dy]]), (500, 400), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    got = negpy_core.window_shifts(base, mov, 256, [(30, 40, 30, 40), (100, 200, 100, 200)], 1e-3)
    assert got.shape == (2, 3)
    np.testing.assert_allclose(got[:, :2], [[dx, dy]] * 2, atol=0.05)
    assert (got[:, 2] > 0.3).all()


def test_window_shifts_counts_from_the_first_corner():
    base = _texture(5, (400, 500)) + 0.2
    mov = np.roll(base, (30, -25), axis=(0, 1))
    got = negpy_core.window_shifts(base, mov, 128, [(100, 200, 128, 176), (60, 90, 95, 60)], 1e-3)
    np.testing.assert_allclose(got[:, :2], [(-25, 30)] * 2, atol=0.05)


def test_window_shifts_reads_the_grain_and_not_the_picture():
    """Below the band lies the picture, with the fringes of the lens that took it. It has no say in a window."""
    grain = 0.1 * np.random.default_rng(1).standard_normal((600, 600))
    spectrum = np.fft.rfft2(np.random.default_rng(2).standard_normal(grain.shape))
    coarse = np.hypot(np.fft.fftfreq(600)[:, None], np.fft.rfftfreq(600)) < 0.065
    picture = np.fft.irfft2(np.where(coarse, spectrum, 0), grain.shape)
    a, b = (np.exp(picture + g).astype(np.float32) for g in (grain, np.roll(grain, (4, -3), axis=(0, 1))))
    got = negpy_core.window_shifts(a, b, 256, [(y, x, y, x) for y in (30, 300) for x in (30, 300)], 1e-6)
    np.testing.assert_allclose(got[:, :2], [(-3, 4)] * 4, atol=0.02)
    assert (got[:, 2] > 0.98).all()


def test_window_shifts_reads_nothing_in_a_flat_window():
    ripple = 0.5 * (1 + 7e-4 * np.linspace(0, 1, 300, dtype=np.float32))
    flat = np.repeat(ripple[:, None], 300, axis=1)
    grain = _texture(5, (300, 300)) + 0.2
    for a, b in ((flat, flat), (flat, grain), (grain, flat)):
        assert np.array_equal(negpy_core.window_shifts(a, b, 256, [(0, 0, 0, 0)], 1e-3), np.zeros((1, 3)))


def test_window_shifts_reads_the_faintest_grain():
    faint = 0.5 * (1 + 3e-3 * np.random.default_rng(1).standard_normal((300, 300), dtype=np.float32))
    dx, dy, strength = negpy_core.window_shifts(faint, np.roll(faint, 3, axis=1), 256, [(0, 0, 0, 0)], 1e-3)[0]
    np.testing.assert_allclose((dx, dy), (3, 0), atol=0.01)
    assert strength > 0.9


def test_window_shifts_reads_black_through_the_floor():
    """Noise in the black goes below zero, which counts as zero. The floor decides how much of the rest counts."""
    grain = _texture(5, (300, 300)) - 0.5
    noise = 1e-4 * np.random.default_rng(1).standard_normal((2, 300, 300), dtype=np.float32)
    a, b = (np.where(grain > 0, grain, n) for n in noise)
    low, high = (negpy_core.window_shifts(a, b, 256, [(0, 0, 0, 0)], floor)[0] for floor in (1e-6, 1e-2))
    np.testing.assert_allclose(high[:2], 0, atol=0.02)
    assert high[2] > 0.95 and low[2] < 0.75
    assert np.array_equal(low, negpy_core.window_shifts(a.clip(0), b.clip(0), 256, [(0, 0, 0, 0)], 1e-6)[0])


def test_window_shifts_refuses_what_it_cannot_read():
    a = np.zeros((300, 300), np.float32)
    for args in (
        (a, np.zeros((300, 299), np.float32), 128, [(0, 0, 0, 0)]),
        (a, a, 100, [(0, 0, 0, 0)]),
        (a, a, 128, [(173, 0, 0, 0)]),
        (a, a, 128, [(0, 0, 0, 173)]),
        (a, a, 128, [(2**64 - 1, 0, 0, 0)]),
        (a, a, 512, [(0, 0, 0, 0)]),
        (a, a, 512, []),
        (a[::2], a[::2], 32, [(0, 0, 0, 0)]),
        (np.asfortranarray(a), np.asfortranarray(a), 128, [(0, 0, 0, 0)]),
    ):
        with pytest.raises(ValueError):
            negpy_core.window_shifts(*args, 1e-3)
    assert negpy_core.window_shifts(a, a, 128, [], 1e-3).shape == (0, 3)
