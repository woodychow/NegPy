"""The grid from preview pixels to the scan against NumPy, bit for bit."""

import negpy_core
import numpy as np
import pytest

from negpy.kernel.image.logic import apply_geometry_orientation
from negpy.services.view.coordinate_mapping import CoordinateMapping, _invert_affine


def _numpy_uv_grid(rh, rw, rotation, fine_rot, flip_h, flip_v):
    u, v = np.meshgrid(np.linspace(0, 1, rw, dtype=np.float32), np.linspace(0, 1, rh, dtype=np.float32))
    g = apply_geometry_orientation(np.stack([u, v], axis=-1), rotation, flip_h, flip_v)
    if fine_rot == 0.0:
        return g
    h_r, w_r = g.shape[:2]
    m_inv = _invert_affine(negpy_core.rotation_matrix((w_r / 2.0, h_r / 2.0), fine_rot, 1.0))
    o = g[0, 0].astype(np.float64)
    du = (g[0, -1] - o) / max(w_r - 1, 1)
    dv = (g[-1, 0] - o) / max(h_r - 1, 1)
    ys, xs = np.mgrid[0:h_r, 0:w_r].astype(np.float64)
    sx = m_inv[0, 0] * xs + m_inv[0, 1] * ys + m_inv[0, 2]
    sy = m_inv[1, 0] * xs + m_inv[1, 1] * ys + m_inv[1, 2]
    return (o + sx[..., None] * du + sy[..., None] * dv).astype(np.float32)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (2, 7), (33, 47), (240, 320), (301, 457)])
@pytest.mark.parametrize("fine_rot", [-44.9, -1.3, 0.0, 0.01, 2.7, 90.0])
@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
@pytest.mark.parametrize("flips", [(False, False), (True, False), (False, True), (True, True)])
def test_turned_uv_grid_matches_numpy(shape, fine_rot, rotation, flips):
    got = CoordinateMapping.create_uv_grid(*shape, rotation, fine_rot, *flips)
    want = _numpy_uv_grid(*shape, rotation, fine_rot, *flips)
    assert got.dtype == np.float32 and got.flags.c_contiguous
    assert got.tobytes() == want.tobytes()
