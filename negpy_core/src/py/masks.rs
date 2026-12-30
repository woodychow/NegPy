use numpy::{PyArray3, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::contours::int_points;
use crate::masks::{self, Ramp, Shape};

/// A mask drawn for one frame, for `local_maps`.
#[pyclass(frozen)]
struct MaskAlpha(masks::MaskAlpha);

/// Draws a mask for an (h, w) frame: a "fill" of its Nx2 int32 outline with (sigma, ...), a
/// "ramp" with (0, ax, ay, kx, ky), or "empty".
#[pyfunction]
fn draw_mask(
    py: Python<'_>,
    shape: (usize, usize),
    kind: &str,
    outline: Option<PyReadonlyArrayDyn<'_, i32>>,
    params: (f64, f32, f32, f32, f32),
) -> PyResult<MaskAlpha> {
    let (sigma, ax, ay, kx, ky) = params;
    let mask = match kind {
        "fill" => {
            let pts = outline.ok_or_else(|| PyValueError::new_err("a fill needs its outline"))?;
            let outline = int_points(&pts)?
                .iter()
                .map(|&(x, y)| (x as i64, y as i64))
                .collect();
            Shape::Fill { outline, sigma }
        }
        "ramp" => Shape::Ramp(Ramp { ax, ay, kx, ky }),
        _ => Shape::Empty,
    };
    super::detach(py, shape.0 * shape.1, || {
        masks::MaskAlpha::draw(&mask, shape)
    })
    .map(MaskAlpha)
    .ok_or_else(|| PyValueError::new_err("invalid mask"))
}

/// (alpha, invert, [(plane, what a full alpha adds)]).
type Weighted<'py> = (Bound<'py, MaskAlpha>, bool, Vec<(usize, f32)>);

/// The masks summed over the window (y, x, h, w) of their frame, as h x w x planes float32.
#[pyfunction]
fn local_maps<'py>(
    py: Python<'py>,
    window: (usize, usize, usize, usize),
    planes: usize,
    masks: Vec<Weighted<'py>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let masks: Vec<_> = masks
        .iter()
        .map(|(mask, invert, weights)| (&mask.get().0, *invert, weights.clone()))
        .collect();
    let out = PyArray3::<f32>::zeros(py, [window.2, window.3, planes], false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            masks::local_maps(&masks, window, planes, dst)
        })
        .ok_or_else(|| PyValueError::new_err("window or plane out of range"))?;
    }
    Ok(out)
}

/// Whether two same-shape float32 alphas both exceed `threshold` at any pixel.
#[pyfunction]
fn alphas_overlap(
    a: PyReadonlyArrayDyn<'_, f32>,
    b: PyReadonlyArrayDyn<'_, f32>,
    threshold: f32,
) -> PyResult<bool> {
    if a.shape() != b.shape() {
        return Err(PyValueError::new_err("alphas differ in shape"));
    }
    let (Ok(a), Ok(b)) = (a.as_slice(), b.as_slice()) else {
        return Err(PyValueError::new_err("needs contiguous arrays"));
    };
    Ok(masks::alphas_overlap(a, b, threshold))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MaskAlpha>()?;
    m.add_function(wrap_pyfunction!(draw_mask, m)?)?;
    m.add_function(wrap_pyfunction!(local_maps, m)?)?;
    m.add_function(wrap_pyfunction!(alphas_overlap, m)?)
}
