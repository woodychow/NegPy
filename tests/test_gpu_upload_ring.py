"""The upload ring puts the same pixels into a texture as the texture's own upload."""

import numpy as np
import pytest

from negpy.infrastructure.gpu import resources
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, UploadRing

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

FRAME = np.random.default_rng(0).uniform(-1.0, 2.0, (260, 400, 3)).astype(np.float32)


@pytest.mark.parametrize("slots", [1, 3])
def test_each_upload_matches_the_textures_own(slots):
    # Rows of 16-byte pixels that do and do not fill the 256 bytes a copy asks for, some smaller than the ring.
    windows = [(0, 128, 0, 160), (7, 135, 33, 188), (3, 4, 9, 10), (100, 228, 201, 361), (131, 259, 239, 399), (5, 100, 0, 16)]
    with UploadRing(slots, 160, 128) as ring:
        for top, bottom, left, right in windows:
            tile = FRAME[top:bottom, left:right]
            got, want = (GPUTexture(right - left, bottom - top) for _ in range(2))
            ring.upload(got, tile)
            want.upload(tile)
            np.testing.assert_array_equal(got.readback(), want.readback())
            got.destroy()
            want.destroy()


def test_waiting_uploads_keep_their_own_pixels():
    tiles = [FRAME[i : i + 90, 2 * i : 2 * i + 130] for i in range(9)]
    textures = [GPUTexture(130, 90) for _ in tiles]
    with UploadRing(2, 130, 90) as ring:
        for texture, tile in zip(textures, tiles):
            ring.upload(texture, tile)
    for texture, tile in zip(textures, tiles):
        np.testing.assert_array_equal(texture.readback()[:, :, :3], tile)
        texture.destroy()


def test_a_failed_upload_leaves_no_buffer_mapped(monkeypatch):
    """Submitting a mapped buffer aborts the process."""
    texture = GPUTexture(130, 90)
    with UploadRing(1, 130, 90) as ring:
        with monkeypatch.context() as patched, pytest.raises(RuntimeError, match="no"):
            patched.setattr(resources, "rgb_to_rgba_into", lambda *_: (_ for _ in ()).throw(RuntimeError("no")))
            ring.upload(texture, FRAME[:90, :130])
        assert [buffer.map_state for buffer in ring._buffers] == ["unmapped"]
        ring.upload(texture, FRAME[:90, :130])
    np.testing.assert_array_equal(texture.readback()[:, :, :3], FRAME[:90, :130])
    texture.destroy()


def test_a_ring_left_after_a_wait_unmaps_and_destroys_its_buffers():
    texture = GPUTexture(130, 90)
    with UploadRing(2, 130, 90) as ring:
        ring.upload(texture, FRAME[:90, :130])
        ring.wait()
        ring.wait()
        buffers = list(ring._buffers)
        assert [buffer.map_state for buffer in buffers] == ["unmapped", "mapped"]
        destroyed = []
        for buffer in buffers:
            buffer.destroy = lambda buffer=buffer, destroy=buffer.destroy: (destroyed.append(buffer.map_state), destroy())
    assert destroyed == ["unmapped"] * 2
    texture.destroy()


def test_a_released_ring_destroys_its_buffers_and_makes_new_ones():
    texture, destroyed = GPUTexture(130, 90), []
    with UploadRing(2, 130, 90) as ring:
        for made in (2, 1):
            for _ in range(made):
                ring.upload(texture, FRAME[:90, :130])
            for buffer in ring._buffers:
                buffer.destroy = lambda buffer=buffer, destroy=buffer.destroy: (destroyed.append(buffer.map_state), destroy())
            assert len(ring._buffers) == made
            if made == 2:
                ring.release()
                assert destroyed == ["unmapped"] * 2
    assert destroyed == ["unmapped"] * 3
    np.testing.assert_array_equal(texture.readback()[:, :, :3], FRAME[:90, :130])
    texture.destroy()
