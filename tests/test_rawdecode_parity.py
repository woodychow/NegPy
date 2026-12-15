"""negpy_core.decode_raw against rawpy: same LibRaw, with AHD on Bayer run by negpy_core's Rust
port through LibRaw's interpolate_bayer_cb hook. The output must be identical, every value.

Inputs are synthetic Bayer DNGs written here (all four CFA phases, sizes on both sides of AHD's
512-pixel tiles, and content that exercises the interpolation, clamps and highlights), so the test
runs anywhere. Set NEGPY_RAW_CORPUS to a folder of camera raws to check those as well.
"""

import os
from pathlib import Path

import negpy_core
import numpy as np
import pytest
import rawpy
import tifffile

AHD = rawpy.DemosaicAlgorithm.AHD
NEGPY = dict(
    gamma=(1, 1),
    no_auto_bright=True,
    adjust_maximum_thr=0.0,
    output_bps=16,
    output_color=rawpy.ColorSpace.raw,
    user_flip=0,
    demosaic_algorithm=AHD,
)
SETTINGS = {
    "negpy camera wb": dict(NEGPY, use_camera_wb=True),
    "negpy unit wb, user_sat": dict(NEGPY, user_wb=[1, 1, 1, 1], user_sat=12000),
    "negpy blend highlights": dict(NEGPY, use_camera_wb=True, highlight_mode=2, bright=0.8),
    "rawpy defaults": dict(demosaic_algorithm=AHD),
}
CFA = {"RGGB": (0, 1, 1, 2), "BGGR": (2, 1, 1, 0), "GRBG": (1, 0, 2, 1), "GBRG": (1, 2, 0, 1)}


def _rational(x: float) -> tuple[int, int]:
    return int(round(x * 10000)), 10000


def write_cfa_dng(path: Path, mosaic: np.ndarray, cfa: tuple[int, int, int, int], black: int = 256, white: int = 16383) -> None:
    """A minimal Bayer DNG that LibRaw decodes: 2x2 CFA, black and white level, a colour matrix
    and an as-shot white balance."""
    xyz_to_cam = [0.6, -0.1, -0.05, -0.4, 1.3, 0.1, -0.05, 0.2, 0.6]
    tags = [
        (271, "s", 0, "NegPy", True),
        (272, "s", 0, "Synthetic", True),
        (50706, "B", 4, (1, 4, 0, 0), True),
        (50707, "B", 4, (1, 1, 0, 0), True),
        (50708, "s", 0, "NegPy Synthetic", True),
        (33421, "H", 2, (2, 2), True),
        (33422, "B", 4, cfa, True),
        (50710, "B", 3, (0, 1, 2), True),
        (50711, "H", 1, 1, True),
        (50714, "I", 1, black, True),
        (50717, "I", 1, white, True),
        (50721, "2i", 9, tuple(v for x in xyz_to_cam for v in _rational(x)), True),
        (50778, "H", 1, 21, True),
        (50728, "2I", 3, tuple(v for x in (0.5, 1.0, 0.7) for v in _rational(x)), True),
    ]
    tifffile.imwrite(path, mosaic, photometric=32803, extratags=tags, subfiletype=0)


def mosaic(content: str, h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(h * 7919 + w)
    if content == "random":
        # Full range, below black and above white included: every clamp and wrap is reached.
        return rng.integers(0, 16384, size=(h, w), dtype=np.uint16)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    smooth = 256 + 15000 * (0.5 + 0.5 * np.sin(xx / 37.0) * np.cos(yy / 23.0))
    img = smooth + rng.normal(0, 40, size=(h, w))
    # Hard edges and clipped blocks, where the two AHD directions disagree.
    img[h // 4 : h // 2, :] = np.where((xx[h // 4 : h // 2, :] // 9) % 2 == 0, 16383, 300)
    img[:, w // 3 : w // 3 + 5] = 16383
    return np.clip(img, 0, 16383).astype(np.uint16)


def compare(path: Path, kw: dict) -> bool:
    with rawpy.imread(str(path)) as r:
        want = r.postprocess(**kw)
    got, rust_used = negpy_core.decode_raw(str(path), vars(rawpy.Params(**kw)))
    assert got.dtype == want.dtype and got.shape == want.shape
    diff = np.argwhere(got != want)
    assert diff.size == 0, f"{len(diff)} values differ, first at {diff[0].tolist()}: {got[tuple(diff[0])]} vs {want[tuple(diff[0])]}"
    return rust_used


@pytest.mark.parametrize("cfa", list(CFA))
@pytest.mark.parametrize("size", [(37, 53), (600, 700), (1030, 517)])
@pytest.mark.parametrize("content", ["random", "edges"])
def test_synthetic_bayer_matches_rawpy(tmp_path, cfa, size, content):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic(content, *size), CFA[cfa])
    for kw in SETTINGS.values():
        assert compare(path, kw), "the Rust AHD did not run"


def test_plain_libraw_build_matches_rawpy(tmp_path):
    """Without the hook, NegPy's LibRaw build alone gives rawpy's output: the same LibRaw."""
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 600, 700), CFA["GRBG"])
    for kw in SETTINGS.values():
        with rawpy.imread(str(path)) as r:
            want = r.postprocess(**kw)
        got, rust_used = negpy_core.decode_raw(str(path), vars(rawpy.Params(**kw)), rust_ahd=False)
        assert not rust_used
        np.testing.assert_array_equal(got, want)


def test_other_demosaic_and_half_size_skip_rust(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 64), CFA["RGGB"])
    for kw in (dict(NEGPY, demosaic_algorithm=rawpy.DemosaicAlgorithm.VNG), dict(NEGPY, half_size=True)):
        with rawpy.imread(str(path)) as r:
            want = r.postprocess(**kw)
        got, rust_used = negpy_core.decode_raw(str(path), vars(rawpy.Params(**kw)))
        assert not rust_used
        np.testing.assert_array_equal(got, want)


def test_unreadable_file_raises(tmp_path):
    path = tmp_path / "not-a-raw.dng"
    path.write_bytes(b"not a raw file")
    with pytest.raises(RuntimeError, match="libraw"):
        negpy_core.decode_raw(str(path), vars(rawpy.Params(**NEGPY)))


CORPUS = os.environ.get("NEGPY_RAW_CORPUS")


@pytest.mark.skipif(not CORPUS, reason="set NEGPY_RAW_CORPUS to a folder of camera raws")
def test_camera_raws_match_rawpy():
    files = sorted(p for p in Path(CORPUS or ".").iterdir() if p.is_file())
    assert files, "NEGPY_RAW_CORPUS has no files"
    for p in files:
        for name, kw in SETTINGS.items():
            try:
                compare(p, kw)
            except AssertionError as e:
                raise AssertionError(f"{p.name}, {name}: {e}") from None
