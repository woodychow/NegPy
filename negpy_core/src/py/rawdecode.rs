use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::rawdecode::{self, RawParams};

fn item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing parameter {key}")))
}

macro_rules! get {
    ($d:expr, $key:expr, $t:ty) => {
        item($d, $key)?.extract::<$t>()?
    };
}

/// Reads the attributes rawpy's `apply_params()` reads, from a `rawpy.Params` turned into a
/// dict (`vars(rawpy.Params(...))`), so the mapping from keyword arguments is rawpy's own.
fn params(d: &Bound<'_, PyDict>, rust_ahd: bool) -> PyResult<RawParams> {
    let user_mul = get!(d, "user_mul", Vec<f32>);
    let user_cblack = get!(d, "user_cblack", Option<Vec<i32>>);
    let gamm = get!(d, "gamm", (f64, f64));
    let aber = get!(d, "aber", (f64, f64));
    if user_mul.len() != 4 || user_cblack.as_ref().is_some_and(|c| c.len() != 4) {
        return Err(PyValueError::new_err(
            "user_mul and user_cblack take 4 values",
        ));
    }
    let bad_pixels = get!(d, "bad_pixels", Option<String>);
    if bad_pixels.is_some() {
        return Err(PyValueError::new_err("bad_pixels_path is not supported"));
    }
    Ok(RawParams {
        user_qual: get!(d, "user_qual", i32),
        half_size: get!(d, "half_size", bool) as i32,
        four_color_rgb: get!(d, "four_color_rgb", bool) as i32,
        dcb_iterations: get!(d, "dcb_iterations", i32),
        dcb_enhance_fl: get!(d, "dcb_enhance_fl", bool) as i32,
        fbdd_noiserd: get!(d, "fbdd_noiserd", i32),
        threshold: get!(d, "threshold", f32),
        med_passes: get!(d, "med_passes", i32),
        use_camera_wb: get!(d, "use_camera_wb", bool) as i32,
        use_auto_wb: get!(d, "use_auto_wb", bool) as i32,
        // rawpy copies user_mul only when it is truthy (a non-empty list).
        has_user_mul: 1,
        user_mul: [user_mul[0], user_mul[1], user_mul[2], user_mul[3]],
        output_color: get!(d, "output_color", i32),
        output_bps: get!(d, "output_bps", i32),
        user_flip: get!(d, "user_flip", i32),
        user_black: get!(d, "user_black", i32),
        has_user_cblack: user_cblack.is_some() as i32,
        user_cblack: user_cblack.map_or([0; 4], |c| [c[0], c[1], c[2], c[3]]),
        user_sat: get!(d, "user_sat", i32),
        no_auto_bright: get!(d, "no_auto_bright", bool) as i32,
        no_auto_scale: get!(d, "no_auto_scale", bool) as i32,
        auto_bright_thr: get!(d, "auto_bright_thr", f32),
        adjust_maximum_thr: get!(d, "adjust_maximum_thr", f32),
        bright: get!(d, "bright", f32),
        highlight: get!(d, "highlight", i32),
        exp_correc: get!(d, "exp_correc", i32),
        exp_shift: get!(d, "exp_shift", f32),
        exp_preser: get!(d, "exp_preser", f32),
        gamm0: gamm.0,
        gamm1: gamm.1,
        aber0: aber.0,
        aber2: aber.1,
        rust_ahd: rust_ahd as i32,
    })
}

/// `RawPy.postprocess()` through NegPy's LibRaw build: (HxWxC uint16 or uint8 array, whether
/// the Rust AHD ran). `params` is `vars(rawpy.Params(...))`. Raises RuntimeError("libraw:
/// <code>: ...") where LibRaw fails, so the caller can fall back to rawpy.
#[pyfunction]
#[pyo3(signature = (path, params, rust_ahd = true))]
fn decode_raw<'py>(
    py: Python<'py>,
    path: &str,
    params: &Bound<'py, PyDict>,
    rust_ahd: bool,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let p = self::params(params, rust_ahd)?;
    let path = path.to_owned();
    let decoded = super::detach(py, usize::MAX, move || rawdecode::decode(&path, &p))
        .map_err(|e| PyRuntimeError::new_err(format!("libraw: {}: {}", e.code, e.message)))?;
    let shape = [decoded.height, decoded.width, decoded.colors];
    let arr = if decoded.bits == 16 {
        PyArray1::from_vec(py, decoded.data16)
            .reshape(shape)?
            .into_any()
    } else {
        PyArray1::from_vec(py, decoded.data8)
            .reshape(shape)?
            .into_any()
    };
    Ok((arr, decoded.rust_ahd_used))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_raw, m)?)
}
