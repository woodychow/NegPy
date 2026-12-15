//! Raw decoding through NegPy's own LibRaw build (`cpp/negpy_libraw.cpp`), the same LibRaw
//! version and parameter handling as rawpy, with AHD on standard Bayer run by `crate::ahd`.

use std::ffi::{CStr, CString, c_char, c_int};

/// The fields rawpy's `apply_params()` sets on `libraw_output_params_t`. Layout matches
/// `negpy_raw_params` in the shim.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct RawParams {
    pub user_qual: c_int,
    pub half_size: c_int,
    pub four_color_rgb: c_int,
    pub dcb_iterations: c_int,
    pub dcb_enhance_fl: c_int,
    pub fbdd_noiserd: c_int,
    pub threshold: f32,
    pub med_passes: c_int,
    pub use_camera_wb: c_int,
    pub use_auto_wb: c_int,
    pub has_user_mul: c_int,
    pub user_mul: [f32; 4],
    pub output_color: c_int,
    pub output_bps: c_int,
    pub user_flip: c_int,
    pub user_black: c_int,
    pub has_user_cblack: c_int,
    pub user_cblack: [c_int; 4],
    pub user_sat: c_int,
    pub no_auto_bright: c_int,
    pub no_auto_scale: c_int,
    pub auto_bright_thr: f32,
    pub adjust_maximum_thr: f32,
    pub bright: f32,
    pub highlight: c_int,
    pub exp_correc: c_int,
    pub exp_shift: f32,
    pub exp_preser: f32,
    pub gamm0: f64,
    pub gamm1: f64,
    pub aber0: f64,
    pub aber2: f64,
    pub rust_ahd: c_int,
}

/// libraw_processed_image_t (libraw_types.h); `data` runs past the struct.
#[repr(C)]
struct ProcessedImage {
    kind: c_int,
    height: u16,
    width: u16,
    colors: u16,
    bits: u16,
    data_size: u32,
    data: [u8; 1],
}

#[repr(C)]
struct RawImage {
    img: *mut ProcessedImage,
    rust_ahd_used: c_int,
}

unsafe extern "C" {
    fn negpy_raw_decode(path: *const c_char, params: *const RawParams, out: *mut RawImage)
    -> c_int;
    fn negpy_raw_free(img: *mut RawImage);
    fn negpy_raw_strerror(code: c_int) -> *const c_char;
}

/// LIBRAW_IMAGE_BITMAP.
const IMAGE_BITMAP: c_int = 2;

/// A decoded image: `height x width x colors` samples of `bits` (8 or 16) bits.
pub struct Decoded {
    pub width: usize,
    pub height: usize,
    pub colors: usize,
    pub bits: usize,
    /// 16-bit samples (empty for an 8-bit image).
    pub data16: Vec<u16>,
    /// 8-bit samples (empty for a 16-bit image).
    pub data8: Vec<u8>,
    /// Whether the Rust AHD ran (false: LibRaw demosaiced, or none was needed).
    pub rust_ahd_used: bool,
}

#[derive(Debug)]
pub struct DecodeError {
    pub code: i32,
    pub message: String,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.message, self.code)
    }
}

/// Opens, unpacks and processes `path` as `RawPy.postprocess()` would with these parameters.
pub fn decode(path: &str, params: &RawParams) -> Result<Decoded, DecodeError> {
    let cpath = CString::new(path).map_err(|_| DecodeError {
        code: -1,
        message: "path contains a NUL byte".into(),
    })?;
    let mut out = RawImage {
        img: std::ptr::null_mut(),
        rust_ahd_used: 0,
    };
    // SAFETY: valid pointers for the call; the shim fills `out` and owns nothing after a failure.
    let rc = unsafe { negpy_raw_decode(cpath.as_ptr(), params, &mut out) };
    if rc != 0 {
        let message = match rc {
            1 => "Data error or unsupported file format".to_string(),
            2 => "Rust AHD failed".to_string(),
            // SAFETY: libraw_strerror returns a static string for any code.
            _ => unsafe { CStr::from_ptr(negpy_raw_strerror(rc)) }
                .to_string_lossy()
                .into_owned(),
        };
        return Err(DecodeError { code: rc, message });
    }
    // SAFETY: on success out.img is a valid libraw_processed_image_t until negpy_raw_free.
    let result = unsafe {
        let img = &*out.img;
        if img.kind != IMAGE_BITMAP || (img.bits != 8 && img.bits != 16) {
            Err(DecodeError {
                code: -1,
                message: "unexpected image type".into(),
            })
        } else {
            let (w, h, c, bits) = (
                img.width as usize,
                img.height as usize,
                img.colors as usize,
                img.bits as usize,
            );
            let n = w * h * c;
            let data = img.data.as_ptr();
            let (data16, data8) = if bits == 16 {
                (
                    std::slice::from_raw_parts(data as *const u16, n).to_vec(),
                    Vec::new(),
                )
            } else {
                (Vec::new(), std::slice::from_raw_parts(data, n).to_vec())
            };
            Ok(Decoded {
                width: w,
                height: h,
                colors: c,
                bits,
                data16,
                data8,
                rust_ahd_used: out.rust_ahd_used != 0,
            })
        }
    };
    // SAFETY: frees what negpy_raw_decode allocated, once.
    unsafe { negpy_raw_free(&mut out) };
    result
}

/// Called by the shim from LibRaw's interpolate_bayer_cb. Returns 0 on success.
///
/// # Safety
/// `image` points to `width * height` pixels, `cbrt` to 0x10000 floats and `xyz_cam` to
/// three rows of four floats, all valid for the call (LibRaw's own buffers).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn negpy_ahd_bayer(
    image: *mut [u16; 4],
    width: c_int,
    height: c_int,
    filters: u32,
    cbrt: *const f32,
    xyz_cam: *const [f32; 4],
) -> c_int {
    if image.is_null() || cbrt.is_null() || xyz_cam.is_null() || width <= 0 || height <= 0 {
        return 1;
    }
    if !crate::ahd::is_standard_bayer(filters) {
        return 1;
    }
    let (w, h) = (width as usize, height as usize);
    // SAFETY: per the function's contract.
    let (image, cbrt, xyz_cam) = unsafe {
        (
            std::slice::from_raw_parts_mut(image, w * h),
            std::slice::from_raw_parts(cbrt, 0x10000),
            &*(xyz_cam as *const [[f32; 4]; 3]),
        )
    };
    // A panic must not unwind into C++.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ahd::ahd_bayer(image, w, h, filters, cbrt, xyz_cam)
    })) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}
