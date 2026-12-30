import os
from dataclasses import replace

import negpy_core
import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
import cv2

from negpy.features.rgbscan.logic import (
    BLUE,
    GREEN,
    RED,
    _registration,
    estimate_registration,
    estimate_shift,
    assemble_rgb,
    classify_channel,
    frame_affinity,
    capture_ordered,
    capture_seconds,
    MIN_TRIPLET_AFFINITY,
    group_triplets,
    merge_rgb_triplet,
    probe_channel_means,
    rgbscan_token,
    triplet_affinity,
)
from negpy.features.rgbscan.models import RgbScanConfig

_SAMPLES = {"DSC00448.ARW": 0, "DSC00449.ARW": 1, "DSC00450.ARW": 2}  # file -> expected channel


def test_classify_channel_dominant():
    assert classify_channel([500, 80, 20]) == 0
    assert classify_channel([76, 710, 173]) == 1
    assert classify_channel([40, 360, 867]) == 2


def test_merge_picks_matching_channel():
    # Each "exposure" is dominant in its own channel; merge must pick the right one.
    red = np.zeros((2, 2, 3), np.float32)
    green = np.zeros((2, 2, 3), np.float32)
    blue = np.zeros((2, 2, 3), np.float32)
    red[..., 0] = 1.0
    green[..., 1] = 2.0
    blue[..., 2] = 3.0
    decode = {"r": red, "g": green, "b": blue}.__getitem__
    out = merge_rgb_triplet(decode, "r", "g", "b", align=False)
    assert np.all(out[..., 0] == 1.0)
    assert np.all(out[..., 1] == 2.0)
    assert np.all(out[..., 2] == 3.0)


def test_merge_rejects_shape_mismatch():
    decode = {"r": np.zeros((2, 2, 3)), "g": np.zeros((3, 2, 3)), "b": np.zeros((2, 2, 3))}.__getitem__
    with pytest.raises(ValueError):
        merge_rgb_triplet(decode, "r", "g", "b", align=False)


def _texture(h=128, w=128, seed=0):
    """Textured scene with enough edges for phase correlation to lock."""
    rng = np.random.default_rng(seed)
    base = rng.random((h, w), dtype=np.float32)
    return cv2.GaussianBlur(base, (0, 0), 1.5)


def _shift(img, dx, dy):
    m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def test_estimate_shift_recovers_subpixel_translation():
    ref = _texture()
    dx, dy = 2.5, -1.25
    mov = _shift(ref, dx, dy)
    est_dx, est_dy = estimate_shift(ref, mov)
    assert abs(est_dx - dx) < 0.3
    assert abs(est_dy - dy) < 0.3


def _scene_triplet(dx, dy):
    base = _texture()
    r = np.zeros((*base.shape, 3), np.float32)
    g = np.zeros_like(r)
    b = np.zeros_like(r)
    g[..., 1] = base
    r[..., 0] = _shift(base, dx, dy)  # red drifted relative to green
    b[..., 2] = _shift(base, -dx, dy)
    return base, r, g, b


def test_assemble_rgb_alignment_reduces_misregistration():
    base, r, g, b = _scene_triplet(3.0, 2.0)
    aligned = assemble_rgb(r, g, b, align=True)
    raw = assemble_rgb(r, g, b, align=False)
    # Ignore the warp border where REPLICATE/REFLECT differ; compare the interior.
    sl = (slice(8, -8), slice(8, -8))
    for ch in (0, 2):
        err_aligned = np.abs(aligned[..., ch][sl] - base[sl]).mean()
        err_raw = np.abs(raw[..., ch][sl] - base[sl]).mean()
        assert err_aligned < err_raw * 0.5


def test_assemble_rgb_leaves_the_green_exposure_unresampled():
    _base, r, g, b = _scene_triplet(0.5, 0.5)
    assert np.array_equal(assemble_rgb(r, g, b, align=True)[..., 1], g[..., 1])


def _grain(h=900, w=1200, seed=3):
    """Film grain over a soft picture, as transmittance."""
    rng = np.random.default_rng(seed)
    picture = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 40)
    picture = 0.1 + 0.5 * (picture - picture.min()) / np.ptp(picture)
    grain = cv2.GaussianBlur(rng.standard_normal((h, w), dtype=np.float32), (0, 0), 1.0)
    return picture * np.exp(0.25 * grain)


def _drawn(img, grow=0.0, turn=0.0, dx=0.0, dy=0.0):
    """`img` as another exposure shows it: grown and turned about its middle, then shifted."""
    h, w = img.shape
    mid = np.array([(w - 1) / 2, (h - 1) / 2])
    linear = np.array([[1 + grow, -turn], [turn, 1 + grow]])
    m = np.column_stack((linear, np.array([dx, dy]) + mid - linear @ mid))
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT), m


def _corner_gap(found, true, shape):
    h, w = shape
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], dtype=np.float64)
    return float(np.abs(corners @ (found - true).T).max())


def _moved(dx=0.0, dy=0.0):
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])


@pytest.mark.parametrize("grow,turn,dx,dy", [(0, 0, 0.37, -1.62), (1e-3, 0, 0.4, 0.2), (0, 8e-4, -0.3, 0.7), (-7e-4, 5e-4, 12.4, -9.3)])
def test_registration_finds_shift_size_and_turn(grow, turn, dx, dy):
    ref = _grain()
    mov, true = _drawn(ref, grow, turn, dx, dy)
    [(found, share)] = estimate_registration(ref, mov, _moved(dx + 1.5, dy - 1.5), 5e-4)
    assert _corner_gap(found, true, ref.shape) < 0.05 and share > 0.9


@pytest.mark.parametrize("grow,turn,dx,dy", [(4e-3, 0, 5, 3), (0, 3e-3, -8, 4), (0, 0, 90, -60), (-3e-3, 2e-3, 40, 30)])
def test_registration_of_a_large_change_starts_from_a_small_copy(grow, turn, dx, dy):
    """One shift for all windows would leave the outer ones out of reach."""
    ref = _grain(1800, 2700)
    mov, true = _drawn(ref, grow, turn, dx, dy)
    assert _corner_gap(_registration(ref, mov, 100.0, 5e-4), true, ref.shape) < 0.1


def test_registration_reads_the_grain_not_the_scene_edges():
    """The lens that took the photo leaves its own fringes on the scene's edges, and those are not the scan's."""
    ref = _grain()
    scene = np.ones(ref.shape, np.float32)
    rng = np.random.default_rng(1)
    for x, y in rng.integers(20, 860, (60, 2)):
        cv2.rectangle(scene, (int(x * 1.3), int(y)), (int(x * 1.3) + 90, int(y) + 60), float(rng.uniform(0.3, 1.0)), -1)
    scene = cv2.GaussianBlur(scene, (0, 0), 2.0)
    fringed, _ = _drawn(scene, 3e-3)
    mov, true = _drawn(ref * fringed, 0, 0, 0.6, -0.4)
    [(found, _share)] = estimate_registration(ref * scene, mov, _moved(), 5e-4)
    assert _corner_gap(found, true, ref.shape) < 0.15


def test_registration_past_a_holder_bare_light_and_sensor_dust():
    """The holder and bare light hold no grain, and dust on the sensor stays where it is while the film moves."""
    ref = _grain(1400, 2100)
    ref[:200] = 0.0
    ref[:, :300] = 0.9
    mov, true = _drawn(ref, 1e-3, 5e-4, 0.8, -0.6)
    mov = mov.clip(0)
    for x, y in np.random.default_rng(4).integers(50, 1350, (12, 2)):
        for img in (ref, mov):
            cv2.circle(img, (int(x * 1.5), int(y)), 5, 0.02, -1)
    [(found, _share)] = estimate_registration(ref, mov, _moved(), 5e-4)
    assert _corner_gap(found, true, ref.shape) < 0.05


def _noisy(img, seed):
    """`img` with noise of its own, so a window of grain reads as weak as on a real scan."""
    return (img * np.exp(0.35 * np.random.default_rng(seed).standard_normal(img.shape, dtype=np.float32))).astype(np.float32)


def test_a_sharp_thing_beside_the_film_does_not_outvote_it():
    """A holder in focus stays put while the film slips, and its windows agree far better than grain does."""
    ref = _grain(1800, 2700)
    mov, true = _drawn(ref, 0, 0, 1.7, 1.4)
    ref, mov = _noisy(ref, 1), _noisy(mov, 2)
    ref[:, :600] = mov[:, :600] = _grain(1800, 600, seed=8)
    found = estimate_registration(ref, mov, _moved(), 5e-4)[0][0]
    assert _corner_gap(found, true, ref.shape) < 0.3


def _half_frame_in_a_holder(grow, dx, dy):
    """Half frame or 110 film: more windows show the holder than the film. Only the film moved between the shots."""
    ref, holder = _grain(1800, 2700), 0.05 * _grain(1800, 2700, seed=8)
    mov, moved = _drawn(ref, grow, 0, dx, dy)
    still, held = _drawn(holder, grow)
    film = np.zeros(ref.shape, bool)
    film[200:1600, 850:1850] = True
    return np.where(film, ref, holder), np.where(film, mov, still), held, moved


@pytest.mark.parametrize("grow", [0, 1.5e-3])
def test_a_holder_and_the_film_get_a_fit_each(grow):
    """The film's windows span too little of the frame to tell a size, but one lens drew both parts.
    The holder fills more windows, but the film fills the middle."""
    ref, mov, held, moved = _half_frame_in_a_holder(grow, 8.0, -5.0)
    (inner, fewer), (outer, most) = estimate_registration(ref, mov, _moved(), 5e-4)
    assert _corner_gap(outer, held, ref.shape) < 0.05 and most >= 1 / 3
    assert _corner_gap(inner, moved, ref.shape) < 0.05 and fewer < most


@pytest.mark.parametrize("grow,dx,dy", [(0, 8.0, -5.0), (0, 1.0, -0.7), (1e-3, 8.0, -5.0)])
def test_a_holder_that_fills_most_of_the_view_does_not_hold_the_film(grow, dx, dy):
    """The whole frame saw which part moved."""
    ref, mov, _held, moved = _half_frame_in_a_holder(grow, dx, dy)
    assert _corner_gap(_registration(ref, mov, 54.0, 5e-4), moved, ref.shape) < 0.05


def test_a_holder_does_not_hold_film_that_moved_past_the_first_search():
    """No window reads the film at first, so the holder is the only fit."""
    ref, mov, held, moved = _half_frame_in_a_holder(0, 45.0, -30.0)
    [(only, share)] = estimate_registration(ref, mov, _moved(), 5e-4)
    assert _corner_gap(only, held, ref.shape) < 0.05 and share >= 1 / 3
    assert _corner_gap(_registration(ref, mov, 54.0, 5e-4), moved, ref.shape) < 0.05


def test_a_holder_does_not_hold_film_with_too_few_windows_of_its_own():
    """A preview has few windows. The holder is the only fit, and the whole frame's shift moves the channel."""
    ref, mov, _held, _moved_film = _half_frame_in_a_holder(0, 9.0, -6.0)
    ref, mov = (negpy_core.resize_area(img, (1350, 900)) for img in (ref, mov))
    [(only, share)] = estimate_registration(ref, mov, _moved(), 5e-4)
    assert _corner_gap(only, _moved(), ref.shape) < 0.05 and share >= 1 / 3
    found = _registration(ref, mov, 54.0, 5e-4)
    assert np.array_equal(found, _moved(*estimate_shift(ref, mov)))
    assert _corner_gap(found, _moved(4.5, -3.0), ref.shape) < 0.5


def _small_in_a_wide_view(dx, dy, box=np.s_[500:1300, 750:1950]):
    """A small piece of film; the rest of the frame holds only sensor noise."""
    noise = np.random.default_rng(2)
    ref = _grain(1800, 2700)
    mov, true = _drawn(ref, 0, 0, dx, dy)
    film = np.zeros(ref.shape, bool)
    film[box] = True
    ref, mov = (np.where(film, img, noise.normal(0.5, 0.02, ref.shape)).astype(np.float32) for img in (ref, mov))
    return ref, mov, true


def test_registration_of_a_small_frame_in_a_wide_view(monkeypatch):
    from negpy.features.rgbscan import logic

    ref, mov, true = _small_in_a_wide_view(1.3, -0.7)
    [(found, share)] = estimate_registration(ref, mov, _moved(), 5e-4)
    assert _corner_gap(found, true, ref.shape) < 0.05 and share < 1 / 3
    # The whole frame's shift confirms it, so no window is read again.
    widths = []
    monkeypatch.setattr(logic, "estimate_registration", lambda *a: (widths.append(a[0].shape[1]), estimate_registration(*a))[1])
    assert np.array_equal(_registration(ref, mov, 54.0, 5e-4), found)
    assert widths == [2700]


@pytest.mark.parametrize("box", [np.s_[:, 1000:1700], np.s_[600:1200, :]])
def test_a_strip_of_film_gives_a_shift_only(box):
    """Windows on one side of the frame cannot tell size and turn for the other."""
    ref, mov, true = _small_in_a_wide_view(1.3, -0.7, box)
    [(found, _share)] = estimate_registration(ref, mov, _moved(), 5e-4)
    assert np.array_equal(found[:, :2], np.eye(2)) and _corner_gap(found, true, ref.shape) < 0.05


def test_registration_gives_up_without_shared_grain():
    assert estimate_registration(_grain(seed=1), _grain(seed=2), _moved(), 5e-4) == []
    assert estimate_registration(np.full((900, 1200), 0.5, np.float32), _grain(), _moved(), 5e-4) == []
    small = _grain(100, 150)
    assert estimate_registration(small, small, _moved(), 5e-4) == []


def _read_as(monkeypatch, rows):
    """`estimate_registration` of a frame whose 96 windows read `rows`: (dx, dy, strength) each."""
    monkeypatch.setattr(negpy_core, "window_shifts", lambda *a: np.array(rows, dtype=np.float64))
    blank = np.zeros((2100, 3200), np.float32)
    return estimate_registration(blank, blank, _moved(), 5e-4)


def _mixed(rows):
    """The rows spread over the frame, so that no group of windows sits on one side."""
    return [rows[i * 37 % 96] for i in range(96)]


def test_windows_that_move_apart_give_two_fits(monkeypatch):
    rows = _mixed([(0.3, 0.2, 0.5)] * 56 + [(9.0, 9.0, 0.5)] * 32 + [(0.0, 0.0, 0.0)] * 8)
    (first, most), (second, fewer) = _read_as(monkeypatch, rows)
    np.testing.assert_allclose([first, second], [_moved(0.3, 0.2), _moved(9.0, 9.0)], atol=1e-9)
    assert (most, fewer) == (56 / 96, 32 / 96)


@pytest.mark.parametrize("part,comes_first", [(np.s_[3:5, :], True), (np.s_[:, 4:8], True), (np.s_[2:5, 6:9], False)])
def test_the_fit_that_fills_the_middle_comes_first(monkeypatch, part, comes_first):
    """A film strip or a half frame in a larger holder does. A few windows near the middle do not."""
    shift = np.full((8, 12), 9.0)
    shift[part] = 0.3
    (first, _), (second, _) = _read_as(monkeypatch, [(s, s, 0.5) for s in shift.ravel()])
    want = [_moved(0.3, 0.3), _moved(9.0, 9.0)]
    np.testing.assert_allclose([first, second], want if comes_first else want[::-1], atol=1e-9)


@pytest.mark.parametrize("agree,scattered", [(8, 0), (8, 12), (20, 76)])
def test_registration_gives_up_when_few_windows_agree(monkeypatch, agree, scattered):
    """Too few in all, or too few of those that read something."""
    far = np.random.default_rng(0).uniform(-25, 25, (scattered, 2))
    rows = [(0.0, 0.0, 0.5)] * agree + [(*xy, 0.5) for xy in far] + [(0.0, 0.0, 0.0)] * (96 - agree - scattered)
    assert _read_as(monkeypatch, _mixed(rows)) == []


def test_windows_at_the_edge_of_the_fit_are_no_second_group(monkeypatch):
    close = np.random.default_rng(0).normal(0, 0.1, (96, 2)) + np.where(np.arange(96) < 84, 0.0, 0.45)[:, None]
    assert len(_read_as(monkeypatch, _mixed([(*xy, 0.5) for xy in close]))) == 1


def test_registration_gives_up_when_the_agreement_is_loose(monkeypatch):
    rng = np.random.default_rng(0)
    assert len(_read_as(monkeypatch, [(*rng.normal(0, 0.15, 2), 0.5) for _ in range(96)])) == 1
    assert _read_as(monkeypatch, [(*rng.uniform(-1.5, 1.5, 2), 0.5) for _ in range(96)]) == []


def test_registration_gives_up_when_the_windows_scatter():
    ref = _grain(1800, 2700)
    rng = np.random.default_rng(6)
    mov = np.empty_like(ref)
    for y in range(0, 1800, 100):
        for x in range(0, 2700, 100):
            dx, dy = rng.integers(-2, 3, 2)
            mov[y : y + 100, x : x + 100] = np.roll(ref, (dy, dx), (0, 1))[y : y + 100, x : x + 100]
    assert estimate_registration(ref, mov, _moved(), 5e-4) == []


def _exposures(ref, red, blue, dtype=np.float32):
    out = []
    for ch, plane in ((0, red), (1, ref), (2, blue)):
        frame = np.zeros((*ref.shape, 3), np.float32)
        frame[..., ch] = plane
        out.append(frame if dtype == np.float32 else (frame.clip(0, 1) * 65535).round().astype(dtype))
    return out


@pytest.mark.parametrize("dtype,scale", [(np.float32, 1.0), (np.uint16, 65535.0)])
def test_assemble_rgb_lines_up_the_corners(dtype, scale):
    """A shift alone leaves the corners of a larger blue exposure off."""
    ref = _grain()
    blue, _ = _drawn(ref, 1e-3, 0, 0.3, 0.2)
    red, _ = _drawn(ref, 0, 0, -0.4, 0.5)
    out = assemble_rgb(*_exposures(ref, red, blue, dtype), align=True) / scale
    for part in (np.s_[20:200, 20:260], np.s_[-200:-20, -260:-20]):
        for ch in (0, 2):
            assert np.corrcoef(out[part][..., ch].ravel(), ref[part].ravel())[0, 1] > 0.999


def test_dust_that_stays_put_does_not_hold_a_moved_film():
    """The film moved past the first search, so only the dust on the sensor lines up there, at no shift."""
    ref = _grain(1800, 2700)
    red, true = _drawn(ref, 0, 0, 45.0, -38.0)
    for x, y in np.random.default_rng(4).integers(50, 1750, (26, 2)):
        for img in (ref, red):
            cv2.circle(img, (int(x * 1.5), int(y)), 9, 0.02, -1)
    [(still, share)] = estimate_registration(ref, red, _moved(), 5e-4)
    assert _corner_gap(still, _moved(), ref.shape) < 0.5 and share < 1 / 3
    assert _corner_gap(_registration(ref, red, 54.0, 5e-4), true, ref.shape) < 0.05


@pytest.mark.parametrize("guess", [(3000.0, 0.0), (float("nan"), 0.0)])
def test_an_implausible_whole_frame_shift_does_not_move_a_channel(monkeypatch, guess):
    """The whole-frame estimate can fail where few windows hold film. The grain still lines up."""
    from negpy.features.rgbscan import logic

    ref, mov, true = _small_in_a_wide_view(1.3, -0.7)
    asked = []
    monkeypatch.setattr(logic, "estimate_shift", lambda *a: asked.append(a) or guess)
    assert _corner_gap(_registration(ref, mov, 54.0, 5e-4), true, ref.shape) < 0.05
    assert len(asked) == 1
    monkeypatch.setattr(logic, "estimate_registration", lambda *a: [(true, 0.2), (_moved(), 0.7)])
    assert np.array_equal(_registration(ref, mov, 54.0, 5e-4), true)


@pytest.mark.parametrize("guess,moves", [((53.0, 0.0), True), ((55.0, 0.0), False), ((0.0, -55.0), False), ((float("nan"), 0.0), False)])
def test_the_whole_frame_shift_has_a_limit(monkeypatch, guess, moves):
    """A blank frame has no grain that could prove a shift."""
    from negpy.features.rgbscan import logic

    blank = np.full((1800, 2700), 0.5, np.float32)
    monkeypatch.setattr(logic, "estimate_shift", lambda *a: guess)
    found = _registration(blank, blank, 54.0, 5e-4)
    assert found is None if not moves else np.array_equal(found, _moved(*guess))


def test_clipped_light_does_not_hold_a_moved_film():
    """Shrinking a clipped area leaves the same faint ripple in every exposure, which must not read as grain."""
    ref = _grain(2100, 3150)
    mov, _ = _drawn(ref, 0, 0, 9.0, -6.0)
    for img in (ref, mov):
        img[:600] = img[1500:] = 1.0
    size = (1536, 1024)
    ref, mov = (negpy_core.resize_area(img, size) for img in (ref, mov))
    want = _moved(9.0 * 1536 / 3150, -6.0 * 1024 / 2100)
    assert _corner_gap(_registration(ref, mov, 54.0, 5e-4), want, ref.shape) < 0.1


def test_a_still_holder_does_not_hold_film_too_noisy_to_read():
    """Only the holder's windows agree, at no shift. The whole frame saw the film move, and it decides."""
    ref = _grain(1800, 2700)
    mov, true = _drawn(ref, 0, 0, 10.0, -5.0)
    noise = np.random.default_rng(9)
    ref, mov = ((p * np.exp(0.7 * noise.standard_normal(p.shape, dtype=np.float32))).astype(np.float32) for p in (ref, mov))
    ref[:, :560] = mov[:, :560] = 0.3 * _grain(1800, 560, seed=8)
    [(still, share)] = estimate_registration(ref, mov, _moved(), 5e-4)
    assert _corner_gap(still, _moved(), ref.shape) < 0.1 and share < 1 / 3
    assert _corner_gap(_registration(ref, mov, 54.0, 5e-4), true, ref.shape) < 1.0


_FRAME = (2049, 3072)
_WHOLE = _moved(8.0, -4.0)


def _about(size, dx, dy):
    """Grown by `size` about the middle of the frame, which moves by (dx, dy)."""
    h, w = _FRAME
    return np.array([[1 + size, 0.0, dx - size * (w - 1) / 2], [0.0, 1 + size, dy - size * (h - 1) / 2]])


@pytest.mark.parametrize(
    "still,coarse,again,want",
    [
        # A sure fit counts within 0.9 px of the whole frame's shift mid-frame, at any size.
        ([(_about(5e-3, 8.8, -4.8), 0.34)], [], [], _about(5e-3, 8.8, -4.8)),
        ([(_about(0, 9.0, -4.0), 0.9)], [], [], _WHOLE),
        ([(_about(0, 8.0, -5.0), 0.9)], [], [], _WHOLE),
        # A minority must also lie within 2 px at the corners.
        ([(_about(1e-3, 8.4, -4.0), 0.33)], [], [], _about(1e-3, 8.4, -4.0)),
        ([(_about(1e-3, 8.6, -4.0), 0.33)], [], [], _WHOLE),
        # Two parts of the view moved apart, the film's fit first: the whole frame may read nearer to the holder's.
        ([(_about(0, 8.6, -4.0), 0.4), (_about(0, 8.2, -4.0), 0.5)], [], [], _about(0, 8.6, -4.0)),
        ([(_moved(), 0.4), (_about(0, 8.2, -4.0), 0.5)], [], [], _about(0, 8.2, -4.0)),
        # When the first one fails only at the corners, the other is no better proof.
        ([(_about(1e-3, 8.6, -4.0), 0.33), (_about(0, 8.2, -4.0), 0.5)], [], [], _WHOLE),
        # Mid-frame counts. At the corners the size of the film's fit adds to its distance from a plain shift.
        ([(_about(1e-3, 8.3, -4.0), 0.8), (_about(0, 7.2, -4.0), 0.1)], [], [], _about(1e-3, 8.3, -4.0)),
        ([(_moved(), 0.9)], [], [(_about(2e-3, 8.1, -4.1), 0.4)], _about(2e-3, 8.1, -4.1)),
        ([(_moved(), 0.9)], [], [(_about(2e-3, 8.1, -4.1), 0.2)], _WHOLE),
        # The small copy only gives a start: a blurred exposure looks larger there than it is.
        ([], [(_about(2e-3, 8.0, -4.0), 0.9)], [], _WHOLE),
    ],
)
def test_the_whole_frame_must_confirm_a_fit(monkeypatch, still, coarse, again, want):
    from negpy.features.rgbscan import logic

    blank = np.zeros(_FRAME, np.float32)
    answers = [still, coarse, again]
    monkeypatch.setattr(logic, "estimate_shift", lambda *a: (8.0, -4.0))
    monkeypatch.setattr(logic, "estimate_registration", lambda *a: answers.pop(0))
    np.testing.assert_allclose(_registration(blank, blank, 60.0, 5e-4), want, atol=1e-9)


@pytest.mark.parametrize("dx,kept", [(8.28, True), (8.32, False)])
def test_a_small_frame_keeps_the_whole_limit(monkeypatch, dx, kept):
    """The whole frame's shift is read at the frame's own size there, not on a smaller copy."""
    from negpy.features.rgbscan import logic

    blank, fit = np.zeros((400, 600), np.float32), _moved(dx, -4.0)
    monkeypatch.setattr(logic, "estimate_shift", lambda *a: (8.0, -4.0))
    monkeypatch.setattr(logic, "estimate_registration", lambda *a: [(fit, 0.9)])
    assert np.array_equal(_registration(blank, blank, 60.0, 5e-4), fit if kept else _WHOLE)


@pytest.mark.parametrize("share,want", [(0.9, np.array([[1.002, 0, 7.5], [0, 1.002, -3.0]])), (0.2, _WHOLE)])
def test_the_small_copy_gives_a_start_only_when_most_of_it_agrees(monkeypatch, share, want):
    from negpy.features.rgbscan import logic

    blank = np.zeros(_FRAME, np.float32)
    starts = []
    coarse = [(np.array([[1.002, 0.0, 2.5], [0.0, 1.002, -1.0]]), share), (_moved(), 0.3)]
    monkeypatch.setattr(logic, "estimate_shift", lambda *a: (8.0, -4.0))
    monkeypatch.setattr(
        logic, "estimate_registration", lambda ref, mov, start, floor: starts.append(start) or (coarse if ref.shape[1] == 1024 else [])
    )
    _registration(blank, blank, 60.0, 5e-4)
    np.testing.assert_allclose(starts, [_moved(), _moved(8.0 / 3, -4.0 / 3), want], atol=1e-9)


def test_the_log_floor_follows_the_sample_scale(monkeypatch):
    from negpy.features.rgbscan import logic

    floors = []
    monkeypatch.setattr(logic, "estimate_registration", lambda ref, mov, start, floor: floors.append(floor) or [])
    for dtype in (np.float32, np.uint16):
        assemble_rgb(*_exposures(_texture(), _texture(), _texture(), dtype), align=True)
    half = len(floors) // 2
    assert set(floors[:half]) == {5e-4} and set(floors[half:]) == {5e-4 * 65535}


def test_assemble_rgb_no_align_is_plain_stack():
    base, r, g, b = _scene_triplet(3.0, 2.0)
    out = assemble_rgb(r, g, b, align=False)
    assert np.array_equal(out[..., 0], r[..., 0])
    assert np.array_equal(out[..., 1], g[..., 1])
    assert np.array_equal(out[..., 2], b[..., 2])


def test_align_skips_implausible_shift():
    # max_shift guard: a wildly shifted exposure is left untouched rather than warped.
    base = _texture()
    r = np.zeros((*base.shape, 3), np.float32)
    g = np.zeros_like(r)
    g[..., 1] = base
    r[..., 0] = _shift(base, 60.0, 0.0)  # > max_shift (0.02*128 -> floored to 16)
    out = assemble_rgb(r, g, g, align=True)
    assert np.array_equal(out[..., 0], r[..., 0])


def test_rgbscan_token_changes_with_align(tmp_path):
    g = tmp_path / "g.raw"
    b = tmp_path / "b.raw"
    g.write_bytes(b"g")
    b.write_bytes(b"b")
    on = rgbscan_token(RgbScanConfig(enabled=True, green_path=str(g), blue_path=str(b), align=True))
    off = rgbscan_token(RgbScanConfig(enabled=True, green_path=str(g), blue_path=str(b), align=False))
    assert on != off


def test_group_triplets_scrambled_order():
    # Capture order G, R, B — classification must place them correctly regardless.
    items = [("f1", 1), ("f2", 0), ("f3", 2), ("f4", 2), ("f5", 0), ("f6", 1)]
    triplets = group_triplets(items)
    assert len(triplets) == 2
    assert (triplets[0].red, triplets[0].green, triplets[0].blue) == ("f2", "f1", "f3")
    assert triplets[0].ok
    assert (triplets[1].red, triplets[1].green, triplets[1].blue) == ("f5", "f6", "f4")
    assert triplets[1].ok


def _scene_sig(seed, channel_gain=1.0, h=48, w=72):
    """A z-scored scene signature, as _scene_signature would produce.

    ``seed`` is the scene: two exposures of one frame share it. ``channel_gain`` stands
    in for a narrowband channel seeing the same scene at a different strength.
    """
    rng = np.random.default_rng(seed)
    scene = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 1.5) * channel_gain
    gy, gx = np.gradient(scene)
    mag = np.hypot(gx, gy)
    mag = mag - mag.mean()
    sd = float(mag.std())
    return (mag / sd if sd > 0 else mag).astype(np.float32)


def _triplet_sigs(scene_seed):
    """One frame's three exposures: same scene, different channel strengths."""
    return {
        f"r{scene_seed}": _scene_sig(scene_seed, 1.0),
        f"g{scene_seed}": _scene_sig(scene_seed, 0.6),
        f"b{scene_seed}": _scene_sig(scene_seed, 0.3),
    }


def _exposure(density, contrast, gain, black=256.0, scale=4000.0):
    """One narrowband exposure of a scene, as raw levels.

    ``density`` is the scene in density units; a channel sees it through its own
    ``contrast`` and ``gain``, which is what makes two exposures of one frame differ
    by more than a scale factor.
    """
    return (gain * scale * 10.0 ** (-contrast * density) + black).astype(np.float32)


def _density_scene(seed, h=384, w=512):
    """A scene spanning the full density range, so the channels really do land at
    different levels. Blurred noise on its own varies too little to tell the two
    signatures apart."""
    rng = np.random.default_rng(seed)
    scene = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 8.0)
    scene -= scene.min()
    return scene / scene.max()


def test_scene_signature_survives_a_channel_density_difference():
    """One scene through two channel transfers differs by a scale factor in density,
    which the z-score removes, so two exposures agree however far apart their levels
    sit. A gradient on the levels themselves weights each edge by the local signal
    and cannot.
    """
    from negpy.features.rgbscan.logic import _scene_signature

    scene = _density_scene(1)
    red = _scene_signature(_exposure(scene, contrast=0.5, gain=1.0), 256.0)
    blue = _scene_signature(_exposure(scene, contrast=1.9, gain=0.05), 256.0)
    assert frame_affinity(red, blue) > 0.95


def test_scene_signature_still_separates_two_scenes():
    """The density signature must not agree with everything it is shown."""
    from negpy.features.rgbscan.logic import _scene_signature

    one = _scene_signature(_exposure(_density_scene(1), contrast=0.6, gain=1.0), 256.0)
    two = _scene_signature(_exposure(_density_scene(2), contrast=1.8, gain=0.08), 256.0)
    assert frame_affinity(one, two) < MIN_TRIPLET_AFFINITY


def test_scene_signature_dark_exposure_clears_the_floor():
    """A whole triplet, weakest pair included, on a scene whose blue exposure lands
    several stops below its red: the shape of every C-41 trichrome frame."""
    from negpy.features.rgbscan.logic import _scene_signature

    scene = _density_scene(3)
    sigs = {
        "r": _scene_signature(_exposure(scene, contrast=0.5, gain=1.0), 256.0),
        "g": _scene_signature(_exposure(scene, contrast=1.1, gain=0.3), 256.0),
        "b": _scene_signature(_exposure(scene, contrast=1.9, gain=0.05), 256.0),
    }
    items = [("r", RED), ("g", GREEN), ("b", BLUE)]
    assert group_triplets(items, sigs)[0].ok


def test_frame_affinity_separates_same_scene_from_different():
    same = frame_affinity(_scene_sig(1, 1.0), _scene_sig(1, 0.4))
    different = frame_affinity(_scene_sig(1), _scene_sig(2))
    assert same > 0.9
    assert different < 0.3


def test_frame_affinity_handles_missing_and_mismatched():
    assert frame_affinity(None, _scene_sig(1)) == 0.0
    assert frame_affinity(_scene_sig(1, h=48), _scene_sig(1, h=32)) == 0.0


def test_group_triplets_rejects_chunk_built_from_two_frames():
    """The off-by-one that a membership-only check cannot see: a shifted list still
    yields one of each channel, taken from two different frames."""
    sigs = {**_triplet_sigs(1), **_triplet_sigs(2)}
    # Chunk holds frame 1's red and green with frame 2's blue: one of each channel.
    items = [("r1", RED), ("g1", GREEN), ("b2", BLUE)]

    assert group_triplets(items)[0].ok, "membership alone accepts the mispairing"
    assert not group_triplets(items, sigs)[0].ok


def test_group_triplets_accepts_a_genuine_triplet():
    sigs = _triplet_sigs(7)
    items = [("r7", RED), ("g7", GREEN), ("b7", BLUE)]
    triplet = group_triplets(items, sigs)[0]
    assert triplet.ok
    assert (triplet.red, triplet.green, triplet.blue) == ("r7", "g7", "b7")


def test_group_triplets_keeps_membership_verdict_when_signatures_missing():
    """A file whose probe failed must not take the chunk down with it."""
    sigs = {"r1": _scene_sig(1), "g1": _scene_sig(1, 0.6)}  # no signature for b1
    items = [("r1", RED), ("g1", GREEN), ("b1", BLUE)]
    assert group_triplets(items, sigs)[0].ok


def test_triplet_affinity_is_the_weakest_pair():
    sigs = {**_triplet_sigs(3), "b9": _scene_sig(9)}
    good = group_triplets([("r3", RED), ("g3", GREEN), ("b3", BLUE)], sigs)[0]
    intruded = group_triplets([("r3", RED), ("g3", GREEN), ("b9", BLUE)], sigs)[0]
    assert triplet_affinity(good, sigs) > triplet_affinity(intruded, sigs)


def test_mutual_best_rejects_a_chunk_whose_partner_is_elsewhere():
    """The case a floor alone cannot catch: a chunk that scores respectably, while the
    member's real partner sits elsewhere in the folder and scores better."""
    sigs = {**_triplet_sigs(1), **_triplet_sigs(2)}
    # Frame 2's blue is a passable match for frame 1 -- but frame 1's own blue is better.
    sigs["b2"] = _scene_sig(1, 0.3) * 0.55 + _scene_sig(2, 0.3) * 0.45
    items = [("r1", RED), ("g1", GREEN), ("b2", BLUE), ("r2", RED), ("g2", GREEN), ("b1", BLUE)]

    intruded = group_triplets(items[:3], {k: sigs[k] for k in ("r1", "g1", "b2")})[0]
    assert intruded.ok, "on its own the chunk clears the floor"

    assert not group_triplets(items, sigs)[0].ok, "b1 is the better blue for frame 1"


def _lookalike_roll():
    """Two frames whose exposures rank each other's above their own: the ranking rejects frame 1."""
    sigs = {**_triplet_sigs(1), **_triplet_sigs(2)}
    sigs["b2"] = _scene_sig(1, 0.3) * 0.55 + _scene_sig(2, 0.3) * 0.45
    items = [("r1", RED), ("g1", GREEN), ("b2", BLUE), ("r2", RED), ("g2", GREEN), ("b1", BLUE)]
    return sigs, items


def test_a_burst_apart_from_its_neighbors_skips_the_ranking():
    sigs, items = _lookalike_roll()
    seconds = {"r1": 0, "g1": 5, "b2": 10, "r2": 300, "g2": 305, "b1": 310}
    assert not group_triplets(items, sigs)[0].ok
    assert group_triplets(items, sigs, seconds=seconds)[0].ok


def test_a_chunk_spread_over_time_still_needs_the_ranking():
    sigs, items = _lookalike_roll()
    seconds = {"r1": 0, "g1": 5, "b2": 200, "r2": 300, "g2": 305, "b1": 310}
    assert not group_triplets(items, sigs, seconds=seconds)[0].ok


def test_a_burst_without_a_gap_to_its_neighbors_still_needs_the_ranking():
    sigs, items = _lookalike_roll()
    same_second = dict.fromkeys(("r1", "g1", "b2", "r2", "g2", "b1"), 0)
    assert not group_triplets(items, sigs, seconds=same_second)[0].ok


def _identical_roll(frames, drop=()):
    """Frames that look the same: every chunk clears the floor and only the first wins the ranking."""
    items = [(f"{c}{n}", ch) for n in range(1, frames + 1) for c, ch in (("r", RED), ("g", GREEN), ("b", BLUE))]
    items = [item for item in items if item[0] not in drop]
    return items, {path: _scene_sig(1) for path, _ in items}


def _shot_seconds(frames, exposure_gap=5, advance=100):
    return {f"{c}{n}": (n - 1) * advance + k * exposure_gap for n in range(1, frames + 1) for k, c in enumerate("rgb")}


def test_time_rescues_middle_and_last_chunks_of_a_lookalike_roll():
    items, sigs = _identical_roll(3)
    assert [t.ok for t in group_triplets(items, sigs)] == [True, False, False]
    assert all(t.ok for t in group_triplets(items, sigs, seconds=_shot_seconds(3)))


def test_time_rejects_a_chunk_shifted_by_a_missing_exposure():
    items, sigs = _identical_roll(3, drop={"g1"})
    shifted = group_triplets(items, sigs, seconds=_shot_seconds(3))[1]
    assert (shifted.red, shifted.green, shifted.blue) == ("r3", "g2", "b2")
    assert not shifted.ok


def test_time_rejects_a_shifted_chunk_that_whole_second_stamps_make_look_tight():
    """A sub-second film advance: rounded stamps put no gap inside the wrong chunk and one second around it."""
    items, sigs = _identical_roll(3, drop={"g1"})
    seconds = {"r1": 0, "b1": 1, "r2": 3, "g2": 4, "b2": 4, "r3": 4, "g3": 5, "b3": 6}
    assert not group_triplets(items, sigs, seconds=seconds)[1].ok


def test_time_never_rescues_a_chunk_below_the_floor():
    sigs = {"r1": _scene_sig(1), "g2": _scene_sig(2, 0.6), "b3": _scene_sig(3, 0.3)}
    items = [("r1", RED), ("g2", GREEN), ("b3", BLUE)]
    assert not group_triplets(items, sigs, seconds={"r1": 0, "g2": 5, "b3": 10})[0].ok


def test_capture_seconds_parses_a_stamp_and_refuses_junk():
    assert capture_seconds("2026-11-20 14:56:44") - capture_seconds("2026-11-20 14:56:34") == 10
    assert capture_seconds("1970-01-01 00:00:05") == 5, "the camera's clock, with no timezone"
    assert capture_seconds("") is None
    assert capture_seconds("not a time") is None


def test_floor_still_rejects_when_the_pool_is_too_small_to_rank():
    """One candidate per channel makes every member trivially its own best match, so
    the floor is all that stands between three unrelated files and a triplet."""
    sigs = {"r1": _scene_sig(1), "g2": _scene_sig(2, 0.6), "b3": _scene_sig(3, 0.3)}
    items = [("r1", RED), ("g2", GREEN), ("b3", BLUE)]
    assert not group_triplets(items, sigs)[0].ok


def test_mutual_best_accepts_a_genuine_triplet_among_many():
    """A real triplet must survive both tests with other frames present to rank against."""
    sigs = {}
    for seed in (1, 2, 3, 4):
        sigs.update(_triplet_sigs(seed))
    items = [(f"{c}{seed}", ch) for seed in (1, 2, 3, 4) for c, ch in (("r", RED), ("g", GREEN), ("b", BLUE))]
    triplets = group_triplets(items, sigs)
    assert len(triplets) == 4
    assert all(t.ok for t in triplets)


def test_affinity_lookup_matches_pairwise():
    """The matrix shortcut and the pairwise path must agree."""
    from negpy.features.rgbscan.logic import _affinity_lookup

    sigs = {**_triplet_sigs(1), **_triplet_sigs(2)}
    paths = sorted(sigs)
    lookup = _affinity_lookup(paths, sigs)
    for a in paths:
        for b in paths:
            assert lookup(a, b) == pytest.approx(frame_affinity(sigs[a], sigs[b]), abs=1e-5)


def test_affinity_lookup_falls_back_on_mixed_shapes():
    """Two cameras in one folder have no common matrix; pairwise still works."""
    from negpy.features.rgbscan.logic import _affinity_lookup

    sigs = {"a": _scene_sig(1, h=48, w=72), "b": _scene_sig(1, h=32, w=48)}
    lookup = _affinity_lookup(sorted(sigs), sigs)
    assert lookup("a", "b") == 0.0
    assert lookup("a", "a") == pytest.approx(1.0, abs=1e-5)


def test_capture_ordered_sorts_by_the_clock_not_the_name():
    """The reported bug: a constant frame token puts the color word above the only
    part of the name that changes, so the roll sorts by color instead of by frame."""
    names = ["F1_Blue_39", "F1_Blue_49", "F1_Green_39", "F1_Green_49", "F1_Red_39", "F1_Red_49"]
    times = {
        "F1_Red_39": "2026-08-18 15:33:13",
        "F1_Green_39": "2026-08-18 15:33:16",
        "F1_Blue_39": "2026-08-18 15:33:20",
        "F1_Red_49": "2026-08-18 15:37:17",
        "F1_Green_49": "2026-08-18 15:37:22",
        "F1_Blue_49": "2026-08-18 15:37:27",
    }
    assert capture_ordered(names, times) == [
        "F1_Red_39",
        "F1_Green_39",
        "F1_Blue_39",
        "F1_Red_49",
        "F1_Green_49",
        "F1_Blue_49",
    ]


def test_capture_ordered_keeps_given_order_when_a_stamp_is_missing():
    """All or nothing: one undated file must not interleave two orderings."""
    names = ["b", "a", "c"]
    assert capture_ordered(names, {"a": "2026-01-01 00:00:01", "b": "2026-01-01 00:00:02"}) == names
    assert capture_ordered(names, {}) == names


def test_capture_ordered_breaks_ties_on_filename():
    """A whole-second stamp cannot separate a burst, so the order stays deterministic."""
    tied = {"c": "2026-01-01 00:00:01", "a": "2026-01-01 00:00:01", "b": "2026-01-01 00:00:00"}
    assert capture_ordered(["c", "a", "b"], tied) == ["b", "a", "c"]


def test_looks_narrowband_separates_trichrome_from_ordinary_scans():
    """The dialog asks for opposite things in the two cases, so the split has to hold.
    Values are the measured shape: white light leaves the channels close, a narrowband
    exposure puts one several times ahead."""
    from negpy.features.rgbscan.logic import looks_narrowband

    white_light = [[136.3, 231.1, 272.0], [134.9, 237.6, 282.9], [140.8, 245.3, 289.3]]
    trichrome = [[168.0, 20.4, 5.3], [35.4, 308.5, 90.0], [6.5, 56.6, 169.3]]
    assert not looks_narrowband(white_light)
    assert looks_narrowband(trichrome)
    assert not looks_narrowband([])


def test_looks_narrowband_tolerates_odd_frames():
    """A median, so one blank or unusual frame does not flip a whole folder."""
    from negpy.features.rgbscan.logic import looks_narrowband

    mostly_trichrome = [[168.0, 20.4, 5.3], [35.4, 308.5, 90.0], [6.5, 56.6, 169.3], [100.0, 99.0, 98.0]]
    assert looks_narrowband(mostly_trichrome)


def test_nothing_matched_message_offers_to_turn_the_mode_off():
    """An ordinary folder needs the mode off, not a lesson in triplet requirements."""
    from negpy.desktop.workers.render import rgb_nothing_matched_message

    title, body = rgb_nothing_matched_message({"loose": 36, "narrowband": False, "by_time": True})
    assert "Turn Trichrome Mode off" in body
    assert "one frame at a time" not in body
    assert title == "Nothing to assemble"


def test_nothing_matched_message_states_the_capture_requirement():
    """The constraint that positional chunking really imposes, and that a reader would
    otherwise get wrong: the three exposures have to be consecutive."""
    from negpy.desktop.workers.render import rgb_nothing_matched_message

    _, body = rgb_nothing_matched_message({"loose": 36, "narrowband": True, "by_time": True})
    assert "taken back to back before you move on to the next frame" in body
    assert "filenames do not matter" in body


def test_nothing_matched_message_does_not_promise_filenames_are_free_without_times():
    """Undated files are ordered by name, so the message must not say names are ignored."""
    from negpy.desktop.workers.render import rgb_nothing_matched_message

    _, body = rgb_nothing_matched_message({"loose": 36, "narrowband": True, "by_time": False})
    assert "filenames do not matter" not in body
    assert "sort into the order the shots were taken" in body


def test_grouping_notice_is_silent_on_a_clean_folder():
    from negpy.desktop.workers.render import rgb_grouping_notice

    assert rgb_grouping_notice(12, 0, 0, 0, True) == ""


def test_grouping_notice_names_the_reason():
    """The two failures need different things from the user, so the message separates
    them: a folder without whole triplets, versus shots that could not be ordered."""
    from negpy.desktop.workers.render import rgb_grouping_notice

    incomplete = rgb_grouping_notice(10, 6, 2, 0, True)
    assert "2 sets not one of each color" in incomplete
    assert "showing different frames" not in incomplete

    mismatched = rgb_grouping_notice(10, 6, 0, 2, True)
    assert "2 sets showing different frames" in mismatched
    assert "not one of each color" not in mismatched


def test_grouping_notice_reports_the_filename_fallback():
    """Undated files are grouped by name, which the user should not have to infer."""
    from negpy.desktop.workers.render import rgb_grouping_notice

    assert "state no capture time" in rgb_grouping_notice(0, 50, 16, 1, False)
    assert "capture time" not in rgb_grouping_notice(0, 50, 16, 1, True)


def test_grouping_notice_omits_the_count_when_nothing_assembled():
    from negpy.desktop.workers.render import rgb_grouping_notice

    assert rgb_grouping_notice(0, 6, 2, 0, True).startswith("Trichrome Mode: 6 files left separate")


def test_group_triplets_flags_bad_chunks():
    # Trailing short chunk and a chunk with a duplicate channel are flagged.
    items = [("f1", 0), ("f2", 0), ("f3", 2), ("f4", 1)]
    triplets = group_triplets(items)
    assert len(triplets) == 2
    assert not triplets[0].ok  # two reds, no green
    assert not triplets[1].ok  # only one file


def test_rgbscan_token_disabled():
    assert rgbscan_token(RgbScanConfig()) == ""
    assert rgbscan_token(RgbScanConfig(enabled=True)) == ""  # no paths


def test_rgbscan_token_changes_with_files(tmp_path):
    g = tmp_path / "g.raw"
    b = tmp_path / "b.raw"
    g.write_bytes(b"g")
    b.write_bytes(b"b")
    cfg = RgbScanConfig(enabled=True, green_path=str(g), blue_path=str(b))
    tok = rgbscan_token(cfg)
    assert tok.startswith("|rgb:")
    assert str(g) in tok and str(b) in tok


@pytest.mark.parametrize("fname,expected", _SAMPLES.items())
def test_real_sample_classification(fname, expected):
    """Narrowband ARW samples classify unambiguously by dominant channel (no demosaic)."""
    path = os.path.join("samples", fname)
    if not os.path.exists(path):
        pytest.skip(f"sample {fname} not present")
    assert classify_channel(probe_channel_means(path)) == expected


_TRIPLET_SAMPLES = {  # frame -> its three exposures, one C-41 trichrome capture each
    "Frame007": (
        "2026-08-r35s-5161_Frame007_R.ORF",
        "2026-08-r35s-5161_Frame007_G.ORF",
        "2026-08-r35s-5161_Frame007_B.ORF",
    ),
    "Frame026": (
        "2026-08-r35s-5161_Frame026_R.ORF",
        "2026-08-r35s-5161_Frame026_G.ORF",
        "2026-08-r35s-5161_Frame026_B.ORF",
    ),
}


@pytest.mark.parametrize("frame,files", _TRIPLET_SAMPLES.items())
def test_real_trichrome_triplet_groups(frame, files):
    """Real C-41 trichrome frames whose blue exposure sits several stops below their
    red: the weakest pair a genuine triplet has to clear."""
    paths = [os.path.join("samples", f) for f in files]
    if not all(os.path.exists(p) for p in paths):
        pytest.skip(f"trichrome samples for {frame} not present")
    from negpy.features.rgbscan.logic import probe_frame

    probes = {p: probe_frame(p) for p in paths}
    items = [(p, classify_channel(probes[p].means)) for p in paths]
    assert {ch for _, ch in items} == {RED, GREEN, BLUE}
    assert group_triplets(items, {p: probes[p].signature for p in paths})[0].ok


def test_preview_merge_pulls_green_blue_from_their_files():
    """Preview path must merge the triplet, not show the red exposure alone (color, not gray)."""
    if not all(os.path.exists(os.path.join("samples", f)) for f in _SAMPLES):
        pytest.skip("samples not present")
    from negpy.services.rendering.preview_manager import PreviewManager

    pm = PreviewManager()
    r, g, b = (os.path.join("samples", f) for f in _SAMPLES)
    merged, _, _ = pm.load_linear_preview_rgb(r, RgbScanConfig(enabled=True, green_path=g, blue_path=b), "Adobe RGB", use_camera_wb=True)
    # The merge decodes every exposure neutral, so the red-only reference must too.
    red_only, _, _ = pm.load_linear_preview(r, "Adobe RGB", use_camera_wb=False)
    # Red-only has near-zero G/B (narrowband); the merge fills them from the other shots.
    assert merged[..., 1].mean() > red_only[..., 1].mean() * 3
    assert merged[..., 2].mean() > red_only[..., 2].mean() * 3
    # Red channel is unchanged (comes from the same red file).
    assert abs(float(merged[..., 0].mean()) - float(red_only[..., 0].mean())) < 1e-3


def test_attach_restored_triplets_rebuilds_asset(tmp_path):
    """Session restore must rebuild a triplet from saved green/blue paths, not re-classify."""
    from negpy.desktop.workers.render import AssetDiscoveryWorker

    r = tmp_path / "DSC1.raw"
    g = tmp_path / "DSC2.raw"
    b = tmp_path / "DSC3.raw"
    for f in (r, g, b):
        f.write_bytes(b"x")
    assets = [{"name": "DSC1.raw", "path": str(r), "hash": "h"}]
    triplets = {str(r): [str(g), str(b)]}
    out = AssetDiscoveryWorker()._attach_restored_triplets(assets, triplets)
    assert out[0]["green_path"] == str(g)
    assert out[0]["blue_path"] == str(b)
    assert out[0]["name"].endswith("(RGB)")


def _fake_probes(monkeypatch, channels):
    """Stand in for the raw read: ``channels`` maps basename -> R/G/B, and every file
    of one frame (same basename prefix before the last "_") shares a signature."""
    from negpy.features.rgbscan import logic

    def probe(path):
        name = os.path.basename(path)
        scene = name.rsplit("_", 1)[0]
        return logic.FrameProbe(
            means=tuple(3.0 if i == channels[name] else 1.0 for i in range(3)),
            signature=_scene_sig(sum(ord(c) for c in scene)),
        )

    monkeypatch.setattr(logic, "probe_frame", probe)
    monkeypatch.setattr(logic, "capture_timestamp", lambda path: "")


def test_restored_session_still_groups_the_files_it_did_not_know_about(tmp_path, monkeypatch):
    """A restore re-attaches the triplets it saved; anything else in the manifest is
    still grouped, or a file left loose in one session could never come back."""
    from negpy.desktop.workers.render import AssetDiscoveryTask, AssetDiscoveryWorker

    names = ["f1_r.raw", "f1_g.raw", "f1_b.raw", "f2_r.raw", "f2_g.raw", "f2_b.raw"]
    for n in names:
        (tmp_path / n).write_bytes(n.encode() * 64)
    _fake_probes(monkeypatch, {n: {"r": RED, "g": GREEN, "b": BLUE}[n[-5]] for n in names})

    # Frame 1 was assembled last session, so only its red is in the manifest. Frame 2
    # was left loose, so all three of its exposures are.
    paths = [str(tmp_path / n) for n in ("f1_r.raw", "f2_r.raw", "f2_g.raw", "f2_b.raw")]
    triplets = {str(tmp_path / "f1_r.raw"): [str(tmp_path / "f1_g.raw"), str(tmp_path / "f1_b.raw")]}

    worker = AssetDiscoveryWorker()
    seen: list = []
    worker.finished.connect(seen.append)
    worker.process(AssetDiscoveryTask(paths=paths, supported_extensions=(".raw",), rgb_scan=True, restore_triplets=triplets))

    out = sorted(seen.pop(), key=lambda a: a["name"])
    assert [a["name"] for a in out] == ["f1_r (RGB)", "f2_r (RGB)"]
    assert out[0]["green_path"].endswith("f1_g.raw"), "the restored triplet keeps its saved exposures"
    assert out[1]["green_path"].endswith("f2_g.raw"), "the loose exposures were grouped"


def test_restored_triplet_consumes_its_exposures_from_the_roll(tmp_path):
    """Where the green and blue files are in the list too -- a capture, or a stitch
    dissolved back into triplet parts -- they belong to the frame, not to the roll."""
    from negpy.desktop.workers.render import AssetDiscoveryWorker

    names = ["f1_r.raw", "f1_g.raw", "f1_b.raw"]
    for n in names:
        (tmp_path / n).write_bytes(n.encode())
    assets = [{"name": n, "path": str(tmp_path / n), "hash": n} for n in names]
    triplets = {str(tmp_path / "f1_r.raw"): [str(tmp_path / "f1_g.raw"), str(tmp_path / "f1_b.raw")]}

    out = AssetDiscoveryWorker()._attach_restored_triplets(assets, triplets)
    assert [a["name"] for a in out] == ["f1_r (RGB)"]


def test_a_captured_triplet_assembles_even_with_nothing_to_match_on(tmp_path, monkeypatch):
    """A frame with no structure -- clear leader, an unexposed frame, a lens cap --
    gives the content test nothing to correlate, so no floor can admit it. The capture
    knows the three files are one frame, so it says so instead of asking."""
    from negpy.desktop.workers.render import AssetDiscoveryTask, AssetDiscoveryWorker
    from negpy.features.rgbscan import logic

    names = ["f1_r.raw", "f1_g.raw", "f1_b.raw"]
    for n in names:
        (tmp_path / n).write_bytes(n.encode() * 64)
    flat = np.zeros((40, 60), dtype=np.float32)  # a uniform frame z-scores to nothing
    monkeypatch.setattr(logic, "probe_frame", lambda path: logic.FrameProbe(means=(1.0, 1.0, 1.0), signature=flat))
    monkeypatch.setattr(logic, "capture_timestamp", lambda path: "")
    paths = [str(tmp_path / n) for n in names]

    worker = AssetDiscoveryWorker()
    seen: list = []
    worker.finished.connect(seen.append)

    def discover(restore_triplets):
        worker.process(
            AssetDiscoveryTask(paths=list(paths), supported_extensions=(".raw",), rgb_scan=True, restore_triplets=restore_triplets)
        )
        return seen.pop()

    assert len(discover(None)) == 3, "derived from the pixels, a blank frame cannot be grouped"

    out = discover({paths[0]: [paths[1], paths[2]]})
    assert [a["name"] for a in out] == ["f1_r (RGB)"]


def test_grouping_leaves_an_assembled_asset_alone(tmp_path, monkeypatch):
    """An asset that already carries green and blue is not re-examined: its exposures
    are not in the file list, so chunking would mix it into its neighbours."""
    from negpy.desktop.workers.render import AssetDiscoveryWorker

    names = ["f2_r.raw", "f2_g.raw", "f2_b.raw"]
    _fake_probes(monkeypatch, {n: {"r": RED, "g": GREEN, "b": BLUE}[n[-5]] for n in names})
    assembled = {"name": "f1_r (RGB)", "path": "/f1_r.raw", "hash": "h1", "green_path": "/f1_g.raw", "blue_path": "/f1_b.raw"}
    loose = [{"name": n, "path": str(tmp_path / n), "hash": n} for n in names]

    out = AssetDiscoveryWorker()._group_rgb_triplets([assembled, *loose])
    assert [a["name"] for a in out] == ["f1_r (RGB)", "f2_r (RGB)"]
    assert out[0] is assembled


def test_grouping_passes_over_a_merged_triplet_tiff(tmp_path, monkeypatch):
    from negpy.desktop.workers.render import AssetDiscoveryWorker
    from negpy.services.export.frame_merge import write_merged_frame

    names = ["f2_r.raw", "f2_g.raw", "f2_b.raw"]
    _fake_probes(monkeypatch, {n: {"r": RED, "g": GREEN, "b": BLUE}[n[-5]] for n in names})
    merged_path = str(tmp_path / "f1_r_RGB.tif")
    cfg = replace(WorkspaceConfig(), rgbscan=RgbScanConfig(enabled=True, green_path="/g.raw", blue_path="/b.raw"))
    write_merged_frame(np.full((4, 6, 3), 0.5, dtype=np.float32), str(tmp_path / "f1_r.raw"), merged_path, cfg)
    merged = {"name": "f1_r_RGB.tif", "path": merged_path, "hash": "m"}
    loose = [{"name": n, "path": str(tmp_path / n), "hash": n} for n in names]

    worker = AssetDiscoveryWorker()
    reports: list = []
    worker.rgb_grouped.connect(reports.append)
    out = worker._group_rgb_triplets([merged, *loose])
    assert [a["name"] for a in out] == ["f1_r_RGB.tif", "f2_r (RGB)"]
    assert reports == []


def test_config_roundtrip_preserves_rgbscan():
    cfg = WorkspaceConfig()
    cfg = type(cfg)(**{**cfg.__dict__, "rgbscan": RgbScanConfig(enabled=True, green_path="/g", blue_path="/b")})
    restored = WorkspaceConfig.from_flat_dict(cfg.to_dict())
    assert restored.rgbscan == cfg.rgbscan


def test_resolve_asset_rgbscan_injects_from_asset():
    """Batch export must use the asset dict's own green/blue, overriding a stale DB config."""
    from negpy.desktop.session import resolve_asset_rgbscan

    stale = replace(WorkspaceConfig(), rgbscan=RgbScanConfig(enabled=True, green_path="/old_g", blue_path="/old_b"))
    asset = {"path": "/r", "green_path": "/g", "blue_path": "/b"}
    out = resolve_asset_rgbscan(stale, asset)
    assert out.rgbscan == RgbScanConfig(enabled=True, green_path="/g", blue_path="/b", align=True)


def test_resolve_asset_rgbscan_honors_align():
    from negpy.desktop.session import resolve_asset_rgbscan

    asset = {"green_path": "/g", "blue_path": "/b", "align": False}
    out = resolve_asset_rgbscan(WorkspaceConfig(), asset)
    assert out.rgbscan.align is False


def test_resolve_asset_rgbscan_resets_when_not_triplet():
    """A non-triplet frame must not inherit a leaked/enabled triplet config."""
    from negpy.desktop.session import resolve_asset_rgbscan

    leaked = replace(WorkspaceConfig(), rgbscan=RgbScanConfig(enabled=True, green_path="/g", blue_path="/b"))
    out = resolve_asset_rgbscan(leaked, {"path": "/r"})
    assert out.rgbscan == RgbScanConfig()


def _with_bounds(config, **rgbscan_kwargs):
    return replace(
        config,
        rgbscan=RgbScanConfig(**rgbscan_kwargs) if rgbscan_kwargs else RgbScanConfig(),
        process=replace(config.process, local_floors=(-1.3, -1.4, -1.5), local_ceils=(-0.2, -0.3, -0.4)),
    )


def test_resolve_asset_rgbscan_drops_bounds_when_becoming_a_triplet():
    """The lone red exposure's bounds measured G/B on sensor leak alone; on the composite
    they invert both channels to black and leave a solid red frame."""
    from negpy.desktop.session import resolve_asset_rgbscan

    lone = _with_bounds(WorkspaceConfig())
    out = resolve_asset_rgbscan(lone, {"path": "/r", "green_path": "/g", "blue_path": "/b"})
    assert out.process.is_local_initialized is False


def test_resolve_asset_rgbscan_drops_bounds_when_leaving_a_triplet():
    from negpy.desktop.session import resolve_asset_rgbscan

    triplet = _with_bounds(WorkspaceConfig(), enabled=True, green_path="/g", blue_path="/b")
    out = resolve_asset_rgbscan(triplet, {"path": "/r"})
    assert out.process.is_local_initialized is False


def test_resolve_asset_rgbscan_drops_bounds_when_members_change():
    from negpy.desktop.session import resolve_asset_rgbscan

    triplet = _with_bounds(WorkspaceConfig(), enabled=True, green_path="/g", blue_path="/b")
    out = resolve_asset_rgbscan(triplet, {"path": "/r", "green_path": "/g2", "blue_path": "/b2"})
    assert out.process.is_local_initialized is False


def test_resolve_asset_rgbscan_keeps_bounds_on_unchanged_composition():
    """Reopening the same triplet must not throw away its analysis, and align is not a
    composition change."""
    from negpy.desktop.session import resolve_asset_rgbscan

    triplet = _with_bounds(WorkspaceConfig(), enabled=True, green_path="/g", blue_path="/b")
    out = resolve_asset_rgbscan(triplet, {"path": "/r", "green_path": "/g", "blue_path": "/b", "align": False})
    assert out.process.local_floors == triplet.process.local_floors
    assert out.process.local_ceils == triplet.process.local_ceils
    assert out.rgbscan.align is False


def test_resolve_asset_rgbscan_keeps_bounds_on_a_plain_frame():
    """The overwhelmingly common case: no triplet either side, nothing to invalidate."""
    from negpy.desktop.session import resolve_asset_rgbscan

    plain = _with_bounds(WorkspaceConfig())
    out = resolve_asset_rgbscan(plain, {"path": "/r"})
    assert out.process.local_floors == plain.process.local_floors


def test_resolve_asset_rgbscan_respects_locked_bounds():
    """lock_bounds is the user pinning the stretch by hand; invalidate_local_bounds no-ops."""
    from negpy.desktop.session import resolve_asset_rgbscan

    lone = _with_bounds(WorkspaceConfig())
    lone = replace(lone, process=replace(lone.process, lock_bounds=True))
    out = resolve_asset_rgbscan(lone, {"path": "/r", "green_path": "/g", "blue_path": "/b"})
    assert out.process.local_floors == lone.process.local_floors


def test_thumbnail_cache_key_namespaces_triplets():
    """Batch and rendered paths must derive the same triplet key so they share a cache slot."""
    from negpy.services.assets.thumbnails import thumbnail_cache_key

    assert thumbnail_cache_key("h", False).startswith("h")
    assert thumbnail_cache_key("h", True) != thumbnail_cache_key("h", False)
    assert "-rgb" in thumbnail_cache_key("h", True)


def test_thumbnail_decode_routes_triplet_to_merge(monkeypatch):
    """With green/blue paths, the thumbnail must merge the triplet, not decode red alone."""
    from negpy.services.assets import thumbnails

    calls = {}
    monkeypatch.setattr(thumbnails, "_decode_triplet_preview", lambda r, g, b: calls.setdefault("args", (r, g, b)))
    thumbnails.decode_source_image("r", "g", "b")
    assert calls["args"] == ("r", "g", "b")


def test_thumbnail_worker_namespaces_triplet_cache(monkeypatch):
    """A triplet caches under a distinct key so it never collides with the red file scanned plain."""
    from PIL import Image

    from negpy.services.assets import thumbnails

    saved: dict = {}

    class Store:
        def get_thumbnail(self, key):
            return saved.get(key)

        def save_thumbnail(self, key, img, fingerprint=None):
            saved[key] = img

        def get_thumbnail_fingerprint(self, key):
            return None

    img = Image.new("RGB", (4, 4))
    monkeypatch.setattr(thumbnails, "decode_bounded_source_preview", lambda *a, **k: img)
    monkeypatch.setattr(thumbnails, "prepare_thumbnail", lambda i, ts: i)

    store = Store()
    thumbnails.get_thumbnail_worker("r", "hash", store, 0, 0.5, "g", "b")
    triplet_key = thumbnails.thumbnail_cache_key("hash", True)
    assert triplet_key in saved and thumbnails.thumbnail_cache_key("hash", False) not in saved

    thumbnails.get_thumbnail_worker("r2", "hash2", store)
    assert thumbnails.thumbnail_cache_key("hash2", False) in saved


def test_triplet_ignores_stale_plain_hash_cache(monkeypatch):
    """A red-only thumb cached under the plain hash (pre-fix) must not be served for a triplet."""
    from PIL import Image

    from negpy.services.assets import thumbnails

    stale = Image.new("RGB", (4, 4), (255, 0, 0))
    merged = Image.new("RGB", (4, 4), (0, 255, 0))
    saved: dict = {thumbnails.thumbnail_cache_key("hash", False): stale}

    class Store:
        def get_thumbnail(self, key):
            return saved.get(key)

        def save_thumbnail(self, key, img, fingerprint=None):
            saved[key] = img

        def get_thumbnail_fingerprint(self, key):
            return None

    monkeypatch.setattr(thumbnails, "decode_bounded_source_preview", lambda *a, **k: merged)
    monkeypatch.setattr(thumbnails, "prepare_thumbnail", lambda i, ts: i)

    # The worker inverts the decoded negative, so identity is not the check — provenance is.
    out = thumbnails.get_thumbnail_worker("r", "hash", Store(), 0, 0.5, "g", "b")
    assert out is not stale
    assert saved[thumbnails.thumbnail_cache_key("hash", True)] is out


def test_export_triplet_keeps_an_aligned_overshoot_saturated(tmp_path, monkeypatch):
    """The align's cubic warp rings past the sensor ceiling at a clipped edge. The export
    merge must keep that pixel saturated, never wrap it through uint16 to black."""
    from negpy.features.rgbscan import logic
    from negpy.services.rendering.image_processor import ImageProcessor

    red, green, blue = (str(tmp_path / f"{c}.nef") for c in "rgb")
    for p in (red, green, blue):
        open(p, "wb").close()

    processor = ImageProcessor()
    processor._decode_sensor_rgb = lambda path, *a, **k: (np.full((4, 4, 3), 65535, dtype=np.uint16), {})
    monkeypatch.setattr(logic, "_align_to", lambda ref, mov, ch, max_shift: np.asarray(mov[..., ch], dtype=np.float32) * 1.004)

    cfg = replace(WorkspaceConfig(), rgbscan=RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=True))
    f32, _ir, _cs = processor._decode_oriented_f32(red, cfg)

    assert f32.dtype == np.float32
    assert f32.min() >= 1.0


def test_load_linear_preview_rgb_decodes_three_exposures_concurrently_without_double_caching_red(tmp_path):
    """All three narrowband exposures enter load_linear_preview concurrently with file_hash=None,
    so only the merged `(RGB)` entry occupies a preview cache slot."""
    import threading
    from negpy.services.rendering.preview_manager import PreviewManager

    red, green, blue = (tmp_path / f"{c}.arw" for c in "rgb")
    for p in (red, green, blue):
        p.write_bytes(b"x")

    barrier = threading.Barrier(3, timeout=3.0)
    pm = PreviewManager()
    file_hashes_seen: list = []

    def concurrent_decode(path, color_space=None, use_camera_wb=False, full_resolution=False, file_hash=None, **_k):
        barrier.wait()
        file_hashes_seen.append(file_hash)
        val = {str(red): 0.2, str(green): 0.5, str(blue): 0.8}[path]
        return np.full((8, 8, 3), val, dtype=np.float32), (8, 8), {"color_space": "Adobe RGB"}

    pm.load_linear_preview = concurrent_decode
    rgbscan = RgbScanConfig(enabled=True, green_path=str(green), blue_path=str(blue), align=False)
    merged, dims, _meta = pm.load_linear_preview_rgb(str(red), rgbscan, "Adobe RGB", file_hash="h1")

    assert dims == (8, 8)
    assert np.allclose(merged[..., 0], 0.2)
    assert np.allclose(merged[..., 1], 0.5)
    assert np.allclose(merged[..., 2], 0.8)
    assert file_hashes_seen == [None, None, None]
    assert pm._cache.usage().entries == 1


def test_tile_channel_means_and_uint16_signature_match_float32_oracle():
    """Direct uint16 mosaic probing must match the full float32 + raw_colors_visible path."""
    from negpy.features.rgbscan.logic import _channel_means, _scene_signature, _tile_channel_means

    rng = np.random.default_rng(19)
    h, w = 513, 769  # odd dimensions so partial trailing CFA tiles are exercised too
    u16 = rng.integers(300, 18000, size=(h, w), dtype=np.uint16)
    tile = np.array([[0, 1], [3, 2]], dtype=np.uint8)
    colors = np.tile(tile, (h // 2 + 1, w // 2 + 1))[:h, :w]
    black = 512.0

    f32 = u16.astype(np.float32)
    assert _tile_channel_means(u16, tile, black) == pytest.approx(_channel_means(f32, colors, black), abs=1e-2)
    sig_u16 = _scene_signature(u16, black)
    sig_f32 = _scene_signature(f32, black)
    assert frame_affinity(sig_u16, sig_f32) > 0.999999
    assert np.allclose(sig_u16, sig_f32, atol=1e-4)


def test_bounded_triplet_thumbnail_decodes_one_exposure_at_a_time(monkeypatch):
    import threading
    from PIL import Image
    from negpy.services.assets import thumbnails

    threads = set()

    def bounded(path, max_edge, **_kw):
        threads.add(threading.get_ident())
        return Image.new("RGB", (16, 16), {"r.arw": (200, 10, 10), "g.arw": (10, 210, 10), "b.arw": (10, 10, 220)}[path])

    monkeypatch.setattr(thumbnails.loader_factory, "load_bounded_preview", bounded)
    out = thumbnails.decode_bounded_source_preview("r.arw", "g.arw", "b.arw", max_edge=64)
    assert out is not None
    assert tuple(np.asarray(out)[0, 0]) == (200, 210, 220)
    assert threads == {threading.get_ident()}


def test_assemble_rgb_aligns_on_the_calling_thread(monkeypatch):
    """negpy_core's background mark is per thread, so a pool would take every core in a background decode."""
    import threading
    from negpy.features.rgbscan import logic

    threads = []
    for name in ("estimate_shift", "estimate_registration"):
        real = getattr(logic, name)
        monkeypatch.setattr(logic, name, lambda *a, _real=real: (threads.append(threading.get_ident()), _real(*a))[1])
    frame = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)
    assemble_rgb(frame, frame, frame, align=True)
    assert threads == [threading.get_ident()] * 6
    threads.clear()
    assemble_rgb(*_exposures(_grain(), _grain(), _grain()), align=True)
    assert threads == [threading.get_ident()] * 4


def test_assemble_rgb_aligned_uint16_promotes_to_float32_without_integer_wrap():
    """Bicubic shift on integer inputs can overshoot (<0 or >max); promoting to float32 prevents wraparound."""
    g = np.zeros((64, 64, 3), dtype=np.uint16)
    g[20:44, 20:44, GREEN] = 50000
    r = np.zeros_like(g)
    r[20:44, 22:46, RED] = 50000  # shifted +2px in x
    b = np.zeros_like(g)
    b[21:45, 20:44, BLUE] = 50000  # shifted +1px in y

    merged = assemble_rgb(r, g, b, align=True)
    assert merged.dtype == np.float32
    assert float(merged.max()) < 60000.0, "negative bicubic ringing must not wrap to 65535"


def test_load_linear_preview_rgb_sequential_on_background_workers_and_probe_cap():
    from concurrent.futures import ThreadPoolExecutor
    import runpy
    import threading
    from unittest.mock import patch

    import negpy_core

    from negpy.desktop.workers import render as render_workers
    from negpy.desktop.workers.render import AssetDiscoveryWorker
    from negpy.features.rgbscan.logic import FrameProbe
    from negpy.features.rgbscan.models import RgbScanConfig
    from negpy.kernel.system.config import APP_CONFIG
    from negpy.services.rendering.preview_manager import PreviewManager

    pm = PreviewManager()
    vals = {"/r.arw": 0.2, "/g.arw": 0.5, "/b.arw": 0.8}
    seen_bg: set[int] = set()
    bg_cores: list[int] = []

    def fake_decode(path, *_a, **_kw):
        seen_bg.add(threading.get_ident())
        bg_cores.append(negpy_core.pool_threads())
        return np.full((8, 8, 3), vals[path], dtype=np.float32), (8, 8), {"color_space": "Adobe RGB"}

    pm.load_linear_preview = fake_decode
    rgb = RgbScanConfig(enabled=True, green_path="/g.arw", blue_path="/b.arw", align=False)
    with ThreadPoolExecutor(max_workers=1, initializer=render_workers._init_background_worker) as bg_pool:
        merged, _, _ = bg_pool.submit(pm.load_linear_preview_rgb, "/r.arw", rgb, "Adobe RGB").result()
    fg = negpy_core.pool_threads()
    assert len(seen_bg) == 1 and seen_bg != {threading.get_ident()}
    assert bg_cores == [min(fg, max(2, fg // 4))] * 3
    assert np.allclose(merged[0, 0], (0.2, 0.5, 0.8))

    with patch.object(APP_CONFIG, "max_workers", 32):
        assert runpy.run_path(render_workers.__file__)["_HASH_WORKERS"] == 8

    worker = AssetDiscoveryWorker.__new__(AssetDiscoveryWorker)
    worker.progress = worker.rgb_grouped = type("_Sig", (), {"emit": lambda self, *a: None})()
    sig = _texture(64, 64).astype(np.float32)
    probes = {
        "/tmp/01_r.arw": FrameProbe((900.0, 80.0, 20.0), sig),
        "/tmp/02_g.arw": FrameProbe((70.0, 850.0, 90.0), sig),
        "/tmp/03_b.arw": FrameProbe((40.0, 90.0, 880.0), sig),
    }
    batch = [
        {"name": "01_r.arw", "path": "/tmp/01_r.arw", "hash": "hr"},
        {"name": "02_g.arw", "path": "/tmp/02_g.arw", "hash": "hg"},
        {"name": "03_b.arw", "path": "/tmp/03_b.arw", "hash": "hb"},
        {"name": "04_ir.arw", "path": "/tmp/04_ir.arw", "hash": "hir"},
    ]
    with (
        patch("negpy.features.rgbscan.logic.capture_timestamp", side_effect=OSError("bad exif")),
        patch("negpy.features.rgbscan.logic.probe_frame", side_effect=lambda p: probes[p]),
    ):
        grouped = worker._group_rgb_triplets(batch)
    assert len(grouped) == 2 and grouped[0]["green_path"] == "/tmp/02_g.arw" and grouped[1]["path"] == "/tmp/04_ir.arw"
