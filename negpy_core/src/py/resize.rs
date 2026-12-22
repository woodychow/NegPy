use numpy::{
    PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::resize;

fn empty_f32<'py>(py: Python<'py>, shape: &[usize]) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    Ok(py
        .import("numpy")?
        .getattr("empty")?
        .call1((shape.to_vec(), "float32"))?
        .cast_into::<PyArrayDyn<f32>>()?)
}

fn empty3_f32<'py>(
    py: Python<'py>,
    shape: (usize, usize, usize),
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    Ok(py
        .import("numpy")?
        .getattr("empty")?
        .call1((shape, "float32"))?
        .cast_into::<PyArray3<f32>>()?)
}

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_AREA)` of a contiguous float32 image.
#[pyfunction]
fn resize_area<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    dsize: (usize, usize),
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_area needs a 2-D or 3-D array",
            ));
        }
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_area needs a contiguous array"))?;
    let (dw, dh) = dsize;
    if h == 0 || w == 0 || cn == 0 || dh == 0 || dw == 0 {
        return Err(PyValueError::new_err(
            "resize_area needs a non-empty image and size",
        ));
    }
    if !resize::area_supported(h, w, cn, dh, dw) {
        return Err(PyValueError::new_err(
            "resize_area does not cover a 2x2 two-channel downscale",
        ));
    }
    let dims: Vec<usize> = if shape.len() == 2 {
        vec![dh, dw]
    } else {
        vec![dh, dw, cn]
    };
    let out = empty_f32(py, &dims)?;
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, data.len().max(dst.len()), || {
            resize::resize_area_into(data, h, w, cn, dh, dw, dst)
        })
        .ok_or_else(|| {
            PyValueError::new_err("resize_area does not cover a 2x2 two-channel downscale")
        })?;
    }
    Ok(out)
}

type F32Pair<'py> = (Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>);

/// Fused single-pass preview downsampler: `(preview_raw, detect_preview)` in float32 from an
/// unoriented contiguous `HxWx3` `float32` or `uint16` buffer.
#[pyfunction]
#[pyo3(signature = (src, preview_dsize, detect_dsize, detect_kernel=None, orientation=1))]
fn preview_downsample<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    preview_dsize: (usize, usize),
    detect_dsize: (usize, usize),
    detect_kernel: Option<PyReadonlyArray2<'py, u8>>,
    orientation: u8,
) -> PyResult<F32Pair<'py>> {
    fn run<'py, S: numpy::Element + resize::PreviewSample>(
        py: Python<'py>,
        arr: PyReadonlyArray3<'py, S>,
        (pw, ph): (usize, usize),
        (dw, dh): (usize, usize),
        kopt: Option<(&[u8], usize)>,
        orientation: u8,
    ) -> PyResult<F32Pair<'py>> {
        let (raw_h, raw_w, cn) = arr.as_array().dim();
        if cn != 3 {
            return Err(PyValueError::new_err(
                "preview_downsample needs an HxWx3 source",
            ));
        }
        let k_cells =
            resize::preview_supported((raw_h, raw_w), orientation, (pw, ph), (dw, dh), kopt)
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "preview_downsample received invalid dimensions or kernel",
                    )
                })?;
        let data = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("preview_downsample needs a contiguous source"))?;
        let p_arr = empty3_f32(py, (ph, pw, 3))?;
        let d_arr = empty3_f32(py, (dh, dw, 3))?;
        {
            let mut p_rw = p_arr.readwrite();
            let mut d_rw = d_arr.readwrite();
            let p_dst = p_rw
                .as_slice_mut()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let d_dst = d_rw
                .as_slice_mut()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let work = data
                .len()
                .saturating_mul(k_cells)
                .max(p_dst.len().saturating_add(d_dst.len()));
            super::detach(py, work, || {
                resize::preview_downsample(
                    data,
                    (raw_h, raw_w),
                    orientation,
                    (pw, ph),
                    (dw, dh),
                    kopt,
                    p_dst,
                    d_dst,
                )
            })
            .ok_or_else(|| {
                PyValueError::new_err("preview_downsample received invalid dimensions or kernel")
            })?;
        }
        Ok((p_arr, d_arr))
    }

    let kopt = match &detect_kernel {
        Some(k) => {
            let [kh, kw] = k.shape()[..] else {
                return Err(PyValueError::new_err("detect_kernel must be 2-D"));
            };
            if kh != kw || kh == 0 || kh % 2 == 0 {
                return Err(PyValueError::new_err(
                    "detect_kernel must be an odd square matrix",
                ));
            }
            let mask = k
                .as_slice()
                .map_err(|_| PyValueError::new_err("detect_kernel must be contiguous"))?;
            Some((mask, kh))
        }
        None => None,
    };

    if let Ok(a) = src.extract::<PyReadonlyArray3<'py, f32>>() {
        run::<f32>(py, a, preview_dsize, detect_dsize, kopt, orientation)
    } else if let Ok(a) = src.extract::<PyReadonlyArray3<'py, u16>>() {
        run::<u16>(py, a, preview_dsize, detect_dsize, kopt, orientation)
    } else {
        Err(PyTypeError::new_err(
            "preview_downsample needs a float32 or uint16 HxWx3 array",
        ))
    }
}

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_LINEAR)` of a contiguous float32 image, as
/// OpenCV computes it without IPP.
#[pyfunction]
fn resize_linear<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    dsize: (usize, usize),
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_linear needs a 2-D or 3-D array",
            ));
        }
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_linear needs a contiguous array"))?;
    let (dw, dh) = dsize;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    // NumPy's allocator asks for huge pages, so the output faults in far fewer pages.
    let out = PyArrayDyn::<f32>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::resize_linear(data, (h, w, cn), (dh, dw), false, dst)
        })
        .ok_or_else(|| {
            PyValueError::new_err(
                "resize_linear needs a non-empty size and covers no 2x2 two-channel halving",
            )
        })?;
    }
    Ok(out)
}

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_NEAREST)` of a contiguous uint8 image.
#[pyfunction]
fn resize_nearest<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, u8>,
    dsize: (usize, usize),
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_nearest needs a 2-D or 3-D array",
            ));
        }
    };
    let (dw, dh) = dsize;
    if h == 0 || w == 0 || cn == 0 || dh == 0 || dw == 0 {
        return Err(PyValueError::new_err(
            "resize_nearest needs a non-empty size",
        ));
    }
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_nearest needs a contiguous array"))?;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    let out = PyArrayDyn::<u8>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::resize_nearest(data, (h, w, cn), (dh, dw), dst)
        });
    }
    Ok(out)
}

/// `expand_mask_plane(plane, (h, w), roi)` times `scale` for a float32 plane and a clamped,
/// non-empty roi (y1, y2, x1, x2).
#[pyfunction]
fn expand_plane<'py>(
    py: Python<'py>,
    plane: PyReadonlyArrayDyn<'py, f32>,
    out_shape: (usize, usize),
    roi: (usize, usize, usize, usize),
    scale: f32,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let [ph, pw] = plane.shape()[..] else {
        return Err(PyValueError::new_err("expand_plane needs a 2-D plane"));
    };
    let src = plane
        .as_slice()
        .map_err(|_| PyValueError::new_err("expand_plane needs a contiguous plane"))?;
    let (h, w) = out_shape;
    let out = PyArrayDyn::<f32>::zeros(py, vec![h, w], false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::expand_plane(src, (ph, pw), (h, w), roi, scale, dst)
        })
        .ok_or_else(|| {
            PyValueError::new_err("expand_plane needs a non-empty roi inside the output")
        })?;
    }
    Ok(out)
}

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_CUBIC)` (`lanczos=False`) or
/// `cv2.INTER_LANCZOS4` of a contiguous float32 image.
#[pyfunction]
#[pyo3(signature = (src, dsize, lanczos=false))]
fn resize_kernel<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    dsize: (usize, usize),
    lanczos: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_kernel needs a 2-D or 3-D array",
            ));
        }
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_kernel needs a contiguous array"))?;
    let (dw, dh) = dsize;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    let kernel = if lanczos {
        resize::Kernel::Lanczos4
    } else {
        resize::Kernel::Cubic
    };
    let out = PyArrayDyn::<f32>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::resize_kernel(data, (h, w, cn), (dh, dw), kernel, dst)
        })
        .ok_or_else(|| PyValueError::new_err("resize_kernel needs a non-empty image and size"))?;
    }
    Ok(out)
}

/// `cv2.resize(src, dsize, interpolation=...)` of a contiguous uint8 image: `cubic` False is
/// INTER_AREA, True INTER_CUBIC as OpenCV computes it without IPP.
#[pyfunction]
#[pyo3(signature = (src, dsize, cubic=false))]
fn resize_u8<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, u8>,
    dsize: (usize, usize),
    cubic: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => return Err(PyValueError::new_err("resize_u8 needs a 2-D or 3-D array")),
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_u8 needs a contiguous array"))?;
    let (dw, dh) = dsize;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    let out = PyArrayDyn::<u8>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, data.len().max(dst.len()), || {
            if cubic {
                resize::resize_cubic_u8(data, (h, w, cn), (dh, dw), dst)
            } else {
                resize::resize_area_u8(data, (h, w, cn), (dh, dw), dst)
            }
        })
        .ok_or_else(|| PyValueError::new_err("resize_u8 needs a non-empty image and size"))?;
    }
    Ok(out)
}

type RowResize<T> = fn(&[T], (usize, usize, usize), usize, &mut [T]) -> Option<()>;

/// `cv2.resize(src, (w, dh), interpolation=cv2.INTER_LINEAR)` of a contiguous uint8 or uint16
/// image whose width stays, as OpenCV computes it without IPP.
#[pyfunction]
fn resize_rows_linear<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    dh: usize,
) -> PyResult<Bound<'py, PyAny>> {
    fn run<'py, T: numpy::Element + Copy + Send + Sync + Default>(
        py: Python<'py>,
        src: &Bound<'py, PyAny>,
        dh: usize,
        f: RowResize<T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let a: PyReadonlyArrayDyn<'py, T> = src.extract()?;
        let shape = a.shape().to_vec();
        let (h, w, cn) = match shape.as_slice() {
            [h, w] => (*h, *w, 1),
            [h, w, c] => (*h, *w, *c),
            _ => {
                return Err(PyValueError::new_err(
                    "resize_rows_linear needs a 2-D or 3-D array",
                ));
            }
        };
        let data = a
            .as_slice()
            .map_err(|_| PyValueError::new_err("resize_rows_linear needs a contiguous array"))?;
        let mut dims = shape.clone();
        dims[0] = dh;
        let out = PyArrayDyn::<T>::zeros(py, dims, false);
        {
            let mut rw = out.readwrite();
            let dst = rw
                .as_slice_mut()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            super::detach(py, dst.len(), || f(data, (h, w, cn), dh, dst)).ok_or_else(|| {
                PyValueError::new_err("resize_rows_linear needs a non-empty image and size")
            })?;
        }
        Ok(out.into_any())
    }
    if src.extract::<PyReadonlyArrayDyn<u8>>().is_ok() {
        run::<u8>(py, src, dh, resize::resize_rows_linear_u8)
    } else if src.extract::<PyReadonlyArrayDyn<u16>>().is_ok() {
        run::<u16>(py, src, dh, resize::resize_rows_linear_u16)
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "resize_rows_linear needs uint8 or uint16",
        ))
    }
}

/// `area_rows_into(src, dst, top, source_top, scale_y, full_h)`: the vertical INTER_AREA rows
/// `top..top + len(dst)` of `_erode_resize_bounded`, from a block's horizontally resized rows.
#[pyfunction]
fn area_rows_into(
    py: Python<'_>,
    src: PyReadonlyArrayDyn<'_, f32>,
    mut dst: numpy::PyReadwriteArrayDyn<'_, f32>,
    top: usize,
    source_top: usize,
    scale_y: f64,
    full_h: usize,
) -> PyResult<()> {
    let len: usize = src.shape()[1..].iter().product();
    if src.ndim() < 2 || dst.shape()[1..].iter().product::<usize>() != len || len == 0 {
        return Err(PyValueError::new_err(
            "needs src and dst rows of one length",
        ));
    }
    let rows = src.shape()[0];
    let n = dst.shape()[0];
    let first_needed = (top as f64 * scale_y).floor() as usize;
    let last_needed =
        (((top + n).saturating_sub(1) as f64 * scale_y + scale_y).ceil() as usize).min(full_h);
    if n > 0 && (first_needed < source_top || last_needed > source_top + rows) {
        return Err(PyValueError::new_err("rows outside the block"));
    }
    let s = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous src"))?;
    let d = dst
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("needs a contiguous dst"))?;
    super::detach(py, s.len().max(d.len()), || {
        resize::area_rows(s, len, source_top, top, scale_y, full_h, d)
    });
    Ok(())
}

fn box_into<T: numpy::Element + Copy + Into<u32>>(
    py: Python<'_>,
    src: &PyReadonlyArrayDyn<'_, T>,
    dst: &mut numpy::PyReadwriteArray3<'_, u8>,
    lut: Option<(&[u8], usize)>,
) -> PyResult<()> {
    let (h, w, cn) = match src.shape()[..] {
        [h, w] => (h, w, 1),
        [h, w, c] if c >= 1 => (h, w, c),
        _ => {
            return Err(PyValueError::new_err(
                "box_into needs an HxW or HxWxC source",
            ));
        }
    };
    let s = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous source"))?;
    let (oh, ow, oc) = dst.as_array().dim();
    if oc != 3 || h == 0 || w == 0 {
        return Err(PyValueError::new_err("box_into needs an HxWx3 destination"));
    }
    let mut buf = vec![0u8; oh * ow * 3];
    super::detach(py, 0, || {
        resize::box_into_u8(s, h, w, cn, lut, &mut buf, oh, ow, ow * 3)
    });
    for (mut row, packed) in dst
        .as_array_mut()
        .outer_iter_mut()
        .zip(buf.chunks_exact(ow * 3))
    {
        for (mut px, p) in row.outer_iter_mut().zip(packed.as_chunks::<3>().0) {
            for c in 0..3 {
                px[c] = p[c];
            }
        }
    }
    Ok(())
}

/// `box_into(src, dst, lut=None)`: a uint8 or uint16 image area-averaged into the uint8 HxWx3
/// view `dst`, uint16 samples read through `lut` (k x 65536 uint8, one row per channel or one).
#[pyfunction]
#[pyo3(signature = (src, dst, lut=None))]
fn box_into_u8(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    mut dst: numpy::PyReadwriteArray3<'_, u8>,
    lut: Option<numpy::PyReadonlyArray2<'_, u8>>,
) -> PyResult<()> {
    let table = match &lut {
        Some(t) => {
            let k = t.shape()[0];
            if t.shape()[1] != 65536 || k == 0 {
                return Err(PyValueError::new_err("the LUT must be k x 65536"));
            }
            Some((
                t.as_slice()
                    .map_err(|_| PyValueError::new_err("needs a contiguous LUT"))?,
                k,
            ))
        }
        None => None,
    };
    if let Ok(a) = src.extract::<PyReadonlyArrayDyn<u16>>() {
        if table.is_none() {
            return Err(PyValueError::new_err("a uint16 source needs a LUT"));
        }
        return box_into(py, &a, &mut dst, table);
    }
    let a = src.extract::<PyReadonlyArrayDyn<u8>>()?;
    box_into(py, &a, &mut dst, None)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(box_into_u8, m)?)?;
    m.add_function(wrap_pyfunction!(area_rows_into, m)?)?;
    m.add_function(wrap_pyfunction!(resize_rows_linear, m)?)?;
    m.add_function(wrap_pyfunction!(resize_u8, m)?)?;
    m.add_function(wrap_pyfunction!(resize_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(expand_plane, m)?)?;
    m.add_function(wrap_pyfunction!(resize_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(resize_area, m)?)?;
    m.add_function(wrap_pyfunction!(preview_downsample, m)?)?;
    m.add_function(wrap_pyfunction!(resize_linear, m)?)
}
