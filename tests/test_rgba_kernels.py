import numpy as np
import pytest

from negpy.kernel.image.logic import rgb_to_rgba_into, rgba_to_rgb_into


def test_rgb_to_rgba_matches_numpy():
    rng = np.random.default_rng(1)
    src = rng.random((37, 53, 3), dtype=np.float32)
    dst = np.zeros((37, 53, 4), dtype=np.float32)
    rgb_to_rgba_into(src, dst)
    assert np.array_equal(dst[:, :, :3], src)
    assert np.all(dst[:, :, 3] == 1.0)


def test_rgb_to_rgba_reads_a_tile_of_a_larger_frame():
    rng = np.random.default_rng(3)
    frame = rng.random((300, 400, 3), dtype=np.float32)
    tile = frame[11:290, 17:380]
    assert not tile.flags.c_contiguous
    dst = np.zeros((*tile.shape[:2], 4), dtype=np.float32)
    rgb_to_rgba_into(tile, dst)
    assert np.array_equal(dst[:, :, :3], tile)
    assert np.all(dst[:, :, 3] == 1.0)


def test_rgb_to_rgba_leaves_the_rest_of_wider_rows_alone():
    src = np.random.default_rng(4).random((130, 300, 3), dtype=np.float32)
    for part in (src, src[7:101, 5:258]):
        h, w = part.shape[:2]
        dst = np.full((h, w + 9, 4), 7.0, dtype=np.float32)
        rgb_to_rgba_into(part, dst)
        assert np.array_equal(dst[:, :w, :3], part)
        assert np.all(dst[:, :w, 3] == 1.0)
        assert np.all(dst[:, w:] == 7.0)


@pytest.mark.parametrize("shape", [(37, 52, 4), (36, 53, 4), (38, 53, 4), (37, 53, 3)])
def test_rgb_to_rgba_refuses_a_destination_that_does_not_fit(shape):
    with pytest.raises(ValueError):
        rgb_to_rgba_into(np.zeros((37, 53, 3), dtype=np.float32), np.zeros(shape, dtype=np.float32))


def test_rgba_to_rgb_crops_like_numpy():
    rng = np.random.default_rng(2)
    src = rng.random((40, 60, 4), dtype=np.float32)
    dst = np.empty((30, 45, 3), dtype=np.float32)
    rgba_to_rgb_into(src, dst, 5, 7)
    assert np.array_equal(dst, src[5:35, 7:52, :3])
