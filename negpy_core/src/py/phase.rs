use numpy::{PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// `cv2.phaseCorrelate(a, b, cv2.createHanningWindow(...))` of two same-size HxW float32
/// planes: ((dx, dy), response).
#[pyfunction]
fn phase_correlate(
    py: Python<'_>,
    a: PyReadonlyArrayDyn<'_, f32>,
    b: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<((f64, f64), f64)> {
    let [h, w] = a.shape()[..] else {
        return Err(PyValueError::new_err("phase_correlate needs 2-D arrays"));
    };
    if b.shape() != a.shape() || h < 2 || w < 2 {
        return Err(PyValueError::new_err(
            "phase_correlate needs two same-size planes of at least 2x2",
        ));
    }
    let (Ok(a), Ok(b)) = (a.as_slice(), b.as_slice()) else {
        return Err(PyValueError::new_err("needs contiguous arrays"));
    };
    let (dx, dy, r) = super::detach(py, h * w * 8, || crate::phase::phase_correlate(a, b, h, w));
    Ok(((dx, dy), r))
}

/// The shift of `b` against `a` in each `size` x `size` window, as (dx, dy, strength) rows; see
/// `crate::phase::window_shifts`. A row of `corners` is a window's (y, x) in `a`, then in `b`.
#[pyfunction]
fn window_shifts<'py>(
    py: Python<'py>,
    a: PyReadonlyArrayDyn<'py, f32>,
    b: PyReadonlyArrayDyn<'py, f32>,
    size: usize,
    corners: Vec<[usize; 4]>,
    floor: f32,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let [h, w] = a.shape()[..] else {
        return Err(PyValueError::new_err("window_shifts needs 2-D arrays"));
    };
    if b.shape() != a.shape() {
        return Err(PyValueError::new_err(
            "window_shifts needs two same-size planes",
        ));
    }
    if size < 32 || !size.is_power_of_two() {
        return Err(PyValueError::new_err(
            "the window size must be a power of two from 32",
        ));
    }
    let inside = |v: usize, len: usize| v.checked_add(size).is_some_and(|end| end <= len);
    if size > h.min(w)
        || !corners.iter().all(|&[ya, xa, yb, xb]| {
            inside(ya, h) && inside(xa, w) && inside(yb, h) && inside(xb, w)
        })
    {
        return Err(PyValueError::new_err("a window leaves the plane"));
    }
    if !a.is_c_contiguous() || !b.is_c_contiguous() {
        return Err(PyValueError::new_err("needs contiguous arrays"));
    }
    let (a, b) = (a.as_slice()?, b.as_slice()?);
    let rows = super::detach(py, corners.len() * size * size, || {
        crate::phase::window_shifts((a, b), w, size, &corners, floor)
    });
    let out = PyArray2::zeros(py, [rows.len(), 3], false);
    // A new array: nothing else holds it, and it is contiguous.
    out.readwrite()
        .as_slice_mut()?
        .copy_from_slice(rows.as_flattened());
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(window_shifts, m)?)?;
    m.add_function(wrap_pyfunction!(phase_correlate, m)?)
}
