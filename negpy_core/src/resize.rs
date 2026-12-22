use multiversion::multiversion;
use rayon::prelude::*;

use crate::filter::Border;
use crate::morph::{ErodeRowPlan, ErodeRowScratch, Kernel as MorphKernel};
use crate::orient::oriented_dims;

/// One source-to-destination contribution of OpenCV's area table (`DecimateAlpha`).
#[derive(Clone, Copy)]
struct Tap {
    di: usize,
    si: usize,
    alpha: f32,
}

/// OpenCV's `computeResizeAreaTab`, in its f64 arithmetic.
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<Tap> {
    let mut tab = Vec::with_capacity(ssize * 2);
    for dx in 0..dsize {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell = scale.min(ssize as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(ssize as i64 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f64 - fsx1 > 1e-3 {
            tab.push(Tap {
                di: dx,
                si: (sx1 - 1) as usize,
                alpha: ((sx1 as f64 - fsx1) / cell) as f32,
            });
        }
        for sx in sx1..sx2 {
            tab.push(Tap {
                di: dx,
                si: sx as usize,
                alpha: (1.0 / cell) as f32,
            });
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            tab.push(Tap {
                di: dx,
                si: sx2 as usize,
                alpha: ((fsx2 - sx2 as f64).min(1.0).min(cell) / cell) as f32,
            });
        }
    }
    tab
}

/// Packed horizontal `INTER_AREA` table: each destination pixel reads `len` consecutive source
/// pixels starting at `si0`, weighted by `&alphas[off..off + len]`.
struct XPlan {
    spans: Vec<(u32, u32, u32)>,
    alphas: Vec<f32>,
}

impl XPlan {
    fn new(w: usize, dw: usize, scale_x: f64) -> Self {
        let xtab = area_tab(w, dw, scale_x);
        let xspans = spans(&xtab, dw);
        let mut packed = Vec::with_capacity(dw);
        let mut alphas = Vec::with_capacity(xtab.len());
        for dx in 0..dw {
            let taps = &xtab[xspans[dx]..xspans[dx + 1]];
            debug_assert!(!taps.is_empty());
            debug_assert!(taps.windows(2).all(|pair| pair[1].si == pair[0].si + 1));
            let si0 = taps.first().map_or(0, |t| t.si) as u32;
            let off = alphas.len() as u32;
            let len = taps.len() as u32;
            for t in taps {
                alphas.push(t.alpha);
            }
            packed.push((si0, off, len));
        }
        Self {
            spans: packed,
            alphas,
        }
    }

    #[inline]
    fn apply(&self, row: &[f32], cn: usize, out: &mut [f32]) {
        match cn {
            1 => hrow_area::<1>(row, &self.spans, &self.alphas, out),
            3 => hrow_area::<3>(row, &self.spans, &self.alphas, out),
            4 => hrow_area::<4>(row, &self.spans, &self.alphas, out),
            _ => hrow_area_any(row, cn, &self.spans, &self.alphas, out),
        }
    }
}

/// Whether `resize_area_into` supports resizing `(h, w, cn)` to `(dh, dw)`.
pub fn area_supported(h: usize, w: usize, cn: usize, dh: usize, dw: usize) -> bool {
    if h == 0 || w == 0 || dh == 0 || dw == 0 || cn == 0 {
        return false;
    }
    let scale_x = 1.0 / (dw as f64 / w as f64);
    let scale_y = 1.0 / (dh as f64 / h as f64);
    if scale_x < 1.0 || scale_y < 1.0 || (dh == h && dw == w) {
        return true;
    }
    let int_x = (scale_x - scale_x.round()).abs() < f64::EPSILON;
    let int_y = (scale_y - scale_y.round()).abs() < f64::EPSILON;
    if int_x && int_y {
        let (sx, sy) = (scale_x.round() as usize, scale_y.round() as usize);
        return (sx, sy, cn) != (2, 2, 2);
    }
    true
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)` written directly into `dst`.
pub fn resize_area_into(
    src: &[f32],
    h: usize,
    w: usize,
    cn: usize,
    dh: usize,
    dw: usize,
    dst: &mut [f32],
) -> Option<()> {
    if !area_supported(h, w, cn, dh, dw) || src.len() != h * w * cn || dst.len() != dh * dw * cn {
        return None;
    }
    // OpenCV computes inv_scale = dsize / ssize, then scale = 1 / inv_scale.
    let scale_x = 1.0 / (dw as f64 / w as f64);
    let scale_y = 1.0 / (dh as f64 / h as f64);
    if scale_x < 1.0 || scale_y < 1.0 {
        return resize_linear(src, (h, w, cn), (dh, dw), true, dst);
    }
    if dh == h && dw == w {
        crate::par_zip(dst, src, move |d, &s| *d = s);
        return Some(());
    }
    let int_x = (scale_x - scale_x.round()).abs() < f64::EPSILON;
    let int_y = (scale_y - scale_y.round()).abs() < f64::EPSILON;
    if int_x && int_y {
        return resize_area_fast_into(
            src,
            w,
            cn,
            dw,
            scale_x.round() as usize,
            scale_y.round() as usize,
            dst,
        );
    }

    let xplan = XPlan::new(w, dw, scale_x);
    let ytab = area_tab(h, dh, scale_y);
    let yspans = spans(&ytab, dh);
    let swidth = w * cn;
    let dwidth = dw * cn;
    const BAND: usize = 16;

    // Bands of output rows share a 2-row horizontal L1 buffer so boundary source rows touched by
    // both `dy` and `dy + 1` are decimated once while preserving OpenCV's exact float32 tap order.
    dst.par_chunks_mut(BAND * dwidth)
        .enumerate()
        .for_each(|(bi, band)| {
            let dy0 = bi * BAND;
            let mut prev_hrow = vec![0f32; dwidth];
            let mut cur_hrow = vec![0f32; dwidth];
            let mut prev_si = usize::MAX;
            for (r, out) in band.chunks_exact_mut(dwidth).enumerate() {
                let dy = dy0 + r;
                let taps = &ytab[yspans[dy]..yspans[dy + 1]];
                for (k, t) in taps.iter().enumerate() {
                    let hrow = if t.si == prev_si {
                        &prev_hrow
                    } else {
                        let srow = &src[t.si * swidth..(t.si + 1) * swidth];
                        xplan.apply(srow, cn, &mut cur_hrow);
                        if k + 1 == taps.len() {
                            std::mem::swap(&mut prev_hrow, &mut cur_hrow);
                            prev_si = t.si;
                            &prev_hrow
                        } else {
                            &cur_hrow
                        }
                    };
                    if k == 0 {
                        scale_row(out, hrow, t.alpha);
                    } else {
                        axpy_row(out, hrow, t.alpha);
                    }
                }
            }
        });
    Some(())
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)` of a float32 image. `src` is
/// row-major with `cn` channels interleaved. An axis that grows makes it OpenCV's bilinear
/// variant. None for a 2x2 two-channel image.
pub fn resize_area(
    src: &[f32],
    h: usize,
    w: usize,
    cn: usize,
    dh: usize,
    dw: usize,
) -> Option<Vec<f32>> {
    if !area_supported(h, w, cn, dh, dw) || src.len() != h * w * cn {
        return None;
    }
    let mut dst = vec![0f32; dh * dw * cn];
    resize_area_into(src, h, w, cn, dh, dw, &mut dst)?;
    Some(dst)
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_NEAREST)`: each output pixel copies the
/// source pixel at floor(d * ssize / dsize), as OpenCV's `resizeNN` rounds it.
pub fn resize_nearest<T: Copy + Send + Sync>(
    src: &[T],
    (h, w, cn): (usize, usize, usize),
    (dh, dw): (usize, usize),
    dst: &mut [T],
) {
    let ofs = |s: usize, d: usize, i: usize| {
        ((i as f64 * (1.0 / (d as f64 / s as f64))).floor() as usize).min(s - 1)
    };
    // u32 offsets keep a wide row's table in L1.
    let xs: Vec<u32> = (0..dw).map(|x| (ofs(w, dw, x) * cn) as u32).collect();
    let dwidth = dw * cn;
    const ROWS: usize = 16;
    dst.par_chunks_mut(ROWS * dwidth)
        .enumerate()
        .for_each(|(block, out)| {
            let mut prev = usize::MAX;
            for i in 0..out.len() / dwidth {
                let sy = ofs(h, dh, block * ROWS + i);
                let (done, rest) = out.split_at_mut(i * dwidth);
                let o = &mut rest[..dwidth];
                // An upscale repeats a source row: copy the output row it gave.
                if sy == prev {
                    o.copy_from_slice(&done[(i - 1) * dwidth..]);
                    continue;
                }
                prev = sy;
                let row = &src[sy * w * cn..][..w * cn];
                match cn {
                    1 => nearest_row::<T, 1>(row, &xs, o),
                    3 => nearest_row::<T, 3>(row, &xs, o),
                    4 => nearest_row::<T, 4>(row, &xs, o),
                    _ => {
                        for (o, &x) in o.chunks_exact_mut(cn).zip(&xs) {
                            o.copy_from_slice(&row[x as usize..][..cn]);
                        }
                    }
                }
            }
        });
}

fn nearest_row<T: Copy, const CN: usize>(row: &[T], xs: &[u32], out: &mut [T]) {
    let (pixels, _) = row.as_chunks::<CN>();
    let last = pixels.len() - 1;
    for (o, &x) in out.as_chunks_mut::<CN>().0.iter_mut().zip(xs) {
        *o = pixels[(x as usize / CN).min(last)];
    }
}

/// One axis of OpenCV's bilinear resize (`hal::resize`): per destination index, the first
/// source index and the float32 weight of the next one. `area` takes INTER_AREA's upscale
/// fractions. Without `clamp` (the y axis) a fraction outside the source stays and both rows
/// clip to the edge.
fn linear_axis(ssize: usize, dsize: usize, area: bool, clamp: bool) -> Vec<(i64, f32)> {
    let inv = dsize as f64 / ssize as f64;
    let scale = 1.0 / inv;
    (0..dsize)
        .map(|d| {
            let (mut s, mut f) = if area {
                let s = (d as f64 * scale).floor() as i64;
                let f = ((d + 1) as f64 - (s + 1) as f64 * inv) as f32;
                (s, if f <= 0.0 { 0.0 } else { f - f.floor() })
            } else {
                let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let s = f.floor();
                (s as i64, f - s)
            };
            if clamp && s < 0 {
                (s, f) = (0, 0.0);
            }
            if clamp && s >= ssize as i64 - 1 {
                (s, f) = (ssize as i64 - 1, 0.0);
            }
            (s, f)
        })
        .collect()
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LINEAR)` of a float32 image, or with
/// `area` INTER_AREA where either axis grows, as OpenCV runs it without IPP: a row pass then a
/// column pass, each `a * (1 - f) + b * f` in float32. An exact halving is INTER_AREA's mean.
pub fn resize_linear(
    src: &[f32],
    (h, w, cn): (usize, usize, usize),
    (dh, dw): (usize, usize),
    area: bool,
    dst: &mut [f32],
) -> Option<()> {
    if h == 0 || w == 0 || dh == 0 || dw == 0 || cn == 0 || src.len() != h * w * cn {
        return None;
    }
    if dst.len() != dh * dw * cn {
        return None;
    }
    if !area && dw * 2 == w && dh * 2 == h {
        return resize_area_into(src, h, w, cn, dh, dw, dst);
    }
    let xs = linear_axis(w, dw, area, true);
    let ys = linear_axis(h, dh, area, false);
    // From xmax on, OpenCV reads one source pixel (weight 1) instead of two.
    let xmax = xs
        .iter()
        .position(|&(s, _)| s + 1 >= w as i64)
        .unwrap_or(dw);
    let xs: Vec<(usize, f32, f32)> = xs.iter().map(|&(s, f)| (s as usize, 1.0 - f, f)).collect();
    let row_pass = |sy: usize, out: &mut [f32]| {
        let row = &src[sy * w * cn..][..w * cn];
        match cn {
            1 => linear_row::<1>(row, &xs, xmax, out),
            3 => linear_row::<3>(row, &xs, xmax, out),
            4 => linear_row::<4>(row, &xs, xmax, out),
            _ => linear_row_any(row, cn, &xs, xmax, out),
        }
    };
    let dwidth = dw * cn;
    let clip = |v: i64| v.clamp(0, h as i64 - 1) as usize;
    // A block of output rows reuses each row pass; a few blocks per thread keep the
    // repeated passes at block starts rare.
    let block = dh.div_ceil(4 * rayon::current_num_threads()).max(16);
    dst.par_chunks_mut(block * dwidth)
        .zip(ys.par_chunks(block))
        .for_each(|(out, ys)| {
            let mut cache = [
                (usize::MAX, vec![0f32; dwidth]),
                (usize::MAX, vec![0f32; dwidth]),
            ];
            for (o, &(sy, fy)) in out.chunks_exact_mut(dwidth).zip(ys) {
                let (r0, r1) = (clip(sy), clip(sy + 1));
                if cache[0].0 != r0 && cache[1].0 == r0 {
                    cache.swap(0, 1);
                }
                let (c0, c1) = cache.split_at_mut(1);
                let (c0, c1) = (&mut c0[0], &mut c1[0]);
                if c0.0 != r0 {
                    c0.0 = r0;
                    row_pass(r0, &mut c0.1);
                }
                if c1.0 != r1 {
                    c1.0 = r1;
                    if r1 == r0 {
                        c1.1.copy_from_slice(&c0.1);
                    } else {
                        row_pass(r1, &mut c1.1);
                    }
                }
                blend_rows(&c0.1, &c1.1, (1.0 - fy, fy), o);
            }
        });
    Some(())
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn blend_rows(r0: &[f32], r1: &[f32], (b0, b1): (f32, f32), out: &mut [f32]) {
    for ((o, &a), &b) in out.iter_mut().zip(r0).zip(r1) {
        *o = a * b0 + b * b1;
    }
}

/// One row of the bilinear row pass; from `xmax` on, OpenCV weights one source pixel.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn linear_row<const CN: usize>(
    row: &[f32],
    xs: &[(usize, f32, f32)],
    xmax: usize,
    out: &mut [f32],
) {
    let last = row.len() - CN;
    let (two, one) = out.split_at_mut(xmax * CN);
    for (o, &(sx, a0, a1)) in two.as_chunks_mut::<CN>().0.iter_mut().zip(&xs[..xmax]) {
        let i = (sx * CN).min(last - CN);
        let (p, q) = (&row[i..][..CN], &row[i + CN..][..CN]);
        for k in 0..CN {
            o[k] = p[k] * a0 + q[k] * a1;
        }
    }
    for (o, &(sx, a0, _)) in one.as_chunks_mut::<CN>().0.iter_mut().zip(&xs[xmax..]) {
        let p = &row[(sx * CN).min(last)..][..CN];
        for k in 0..CN {
            o[k] = p[k] * a0;
        }
    }
}

fn linear_row_any(row: &[f32], cn: usize, xs: &[(usize, f32, f32)], xmax: usize, out: &mut [f32]) {
    for (dx, (o, &(sx, a0, a1))) in out.chunks_exact_mut(cn).zip(xs).enumerate() {
        let p = &row[sx * cn..];
        for (k, o) in o.iter_mut().enumerate() {
            *o = if dx < xmax {
                p[k] * a0 + p[cn + k] * a1
            } else {
                p[k] * a0
            };
        }
    }
}

/// OpenCV's `resizeAreaFast_` for an integer scale. A 2x2 one- or four-channel image takes its
/// SIMD order, ((a + b) + (c + d)) * 0.25, over the columns the 4-lane vector loop reaches; the
/// rest sums each cell row by row, four at a time: sum + (((a + b) + c) + d).
#[allow(clippy::too_many_arguments)]
fn resize_area_fast_into(
    src: &[f32],
    w: usize,
    cn: usize,
    dw: usize,
    sx: usize,
    sy: usize,
    dst: &mut [f32],
) -> Option<()> {
    let simd_cols = match (sx, sy, cn) {
        (2, 2, 1) => dw / 4 * 4,
        (2, 2, 4) => dw,
        (2, 2, 2) => return None,
        _ => 0,
    };
    let row_len = w * cn;
    dst.par_chunks_mut(dw * cn)
        .enumerate()
        .for_each(|(dy, out)| {
            let base = dy * sy;
            area_fast_row(
                |ry| &src[(base + ry) * row_len..(base + ry + 1) * row_len],
                cn,
                dw,
                sx,
                sy,
                simd_cols,
                out,
            );
        });
    Some(())
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn area_fast_row<'a>(
    row_at: impl Fn(usize) -> &'a [f32],
    cn: usize,
    dw: usize,
    sx: usize,
    sy: usize,
    simd_cols: usize,
    out: &mut [f32],
) {
    let area = sx * sy;
    let scale = 1.0f32 / area as f32;
    if simd_cols > 0 && sx == 2 && sy == 2 {
        let (r0, r1) = (row_at(0), row_at(1));
        for dx in 0..simd_cols {
            let s0 = dx * 2 * cn;
            for c in 0..cn {
                let (a, b) = (r0[s0 + c], r0[s0 + cn + c]);
                let (p, q) = (r1[s0 + c], r1[s0 + cn + c]);
                out[dx * cn + c] = ((a + b) + (p + q)) * 0.25;
            }
        }
    }
    if simd_cols == dw {
        return;
    }
    let rows: Vec<&[f32]> = (0..sy).map(row_at).collect();
    if cn == 3 && sx == 2 && sy == 2 {
        let (r0, r1) = (rows[0].as_chunks::<3>().0, rows[1].as_chunks::<3>().0);
        for (dx, px) in out
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
            .skip(simd_cols)
        {
            let (p0, p1) = (r0[dx * 2], r0[dx * 2 + 1]);
            let (p2, p3) = (r1[dx * 2], r1[dx * 2 + 1]);
            *px = std::array::from_fn(|c| (0.0f32 + (((p0[c] + p1[c]) + p2[c]) + p3[c])) * 0.25);
        }
        return;
    }
    let taps: Vec<(usize, usize)> = (0..sy)
        .flat_map(|y| (0..sx).map(move |x| (y, x * cn)))
        .collect();
    for dx in simd_cols..dw {
        let base_x = dx * sx * cn;
        for c in 0..cn {
            let mut sum = 0f32;
            let mut k = 0;
            while k + 4 <= area {
                let (y0, x0) = taps[k];
                let (y1, x1) = taps[k + 1];
                let (y2, x2) = taps[k + 2];
                let (y3, x3) = taps[k + 3];
                sum += ((rows[y0][base_x + x0 + c] + rows[y1][base_x + x1 + c])
                    + rows[y2][base_x + x2 + c])
                    + rows[y3][base_x + x3 + c];
                k += 4;
            }
            for &(y, x) in &taps[k..] {
                sum += rows[y][base_x + x + c];
            }
            out[dx * cn + c] = sum * scale;
        }
    }
}

/// Start index in `tab` of each destination index's taps, plus the end.
fn spans(tab: &[Tap], dsize: usize) -> Vec<usize> {
    let mut starts = vec![tab.len(); dsize + 1];
    for (j, t) in tab.iter().enumerate().rev() {
        starts[t.di] = j;
    }
    starts
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn scale_row(out: &mut [f32], src: &[f32], beta: f32) {
    for (o, &s) in out.iter_mut().zip(src) {
        *o = beta * s;
    }
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn axpy_row(out: &mut [f32], src: &[f32], beta: f32) {
    for (o, &s) in out.iter_mut().zip(src) {
        *o += beta * s;
    }
}

/// One source row's horizontal `INTER_AREA` pass in OpenCV's tap summation order.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn hrow_area<const CN: usize>(
    row: &[f32],
    spans: &[(u32, u32, u32)],
    alphas: &[f32],
    out: &mut [f32],
) {
    let px = row.as_chunks::<CN>().0;
    for (o, &(si0, off, len)) in out.as_chunks_mut::<CN>().0.iter_mut().zip(spans) {
        let (si0, off, len) = (si0 as usize, off as usize, len as usize);
        let s = &px[si0..si0 + len];
        let a = &alphas[off..off + len];
        *o = match len {
            1 => {
                let (p0, a0) = (s[0], a[0]);
                std::array::from_fn(|c| 0.0f32 + p0[c] * a0)
            }
            2 => {
                let (p0, p1, a0, a1) = (s[0], s[1], a[0], a[1]);
                std::array::from_fn(|c| (0.0f32 + p0[c] * a0) + p1[c] * a1)
            }
            3 => {
                let (p0, p1, p2, a0, a1, a2) = (s[0], s[1], s[2], a[0], a[1], a[2]);
                std::array::from_fn(|c| ((0.0f32 + p0[c] * a0) + p1[c] * a1) + p2[c] * a2)
            }
            4 => {
                let (p0, p1, p2, p3) = (s[0], s[1], s[2], s[3]);
                let (a0, a1, a2, a3) = (a[0], a[1], a[2], a[3]);
                std::array::from_fn(|c| {
                    (((0.0f32 + p0[c] * a0) + p1[c] * a1) + p2[c] * a2) + p3[c] * a3
                })
            }
            _ => {
                let mut acc = [0f32; CN];
                let mut k = 0;
                while k + 4 <= len {
                    let (p0, p1, p2, p3) = (s[k], s[k + 1], s[k + 2], s[k + 3]);
                    let (a0, a1, a2, a3) = (a[k], a[k + 1], a[k + 2], a[k + 3]);
                    for c in 0..CN {
                        acc[c] = (((acc[c] + p0[c] * a0) + p1[c] * a1) + p2[c] * a2) + p3[c] * a3;
                    }
                    k += 4;
                }
                for (p, &ak) in s[k..].iter().zip(&a[k..]) {
                    for c in 0..CN {
                        acc[c] += p[c] * ak;
                    }
                }
                acc
            }
        };
    }
}

fn hrow_area_any(
    row: &[f32],
    cn: usize,
    spans: &[(u32, u32, u32)],
    alphas: &[f32],
    out: &mut [f32],
) {
    for (px, &(si0, off, len)) in out.chunks_exact_mut(cn).zip(spans) {
        let (si0, off, len) = (si0 as usize, off as usize, len as usize);
        let s = &row[si0 * cn..(si0 + len) * cn];
        let a = &alphas[off..off + len];
        for (c, p) in px.iter_mut().enumerate() {
            let mut acc = 0f32;
            for (k, &ak) in a.iter().enumerate() {
                acc += s[k * cn + c] * ak;
            }
            *p = acc;
        }
    }
}

mod preview_sealed {
    pub trait Sealed: Copy + Send + Sync + 'static {
        const IS_F32: bool;
        fn to_unit_f32(self) -> f32;
        fn as_f32_slice(slice: &[Self]) -> Option<&[f32]>;
        fn convert_row(src: &[Self], rev_pixels: bool, dst: &mut [f32]);
    }
}

/// Source sample type for `preview_downsample`: normalized `f32` or 16-bit `u16`.
pub trait PreviewSample: preview_sealed::Sealed {}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn convert_u16_row(src: &[u16], rev_pixels: bool, dst: &mut [f32]) {
    let inv = 1.0 / 65535.0;
    if rev_pixels {
        for (d, s) in dst
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<3>().0.iter().rev())
        {
            *d = std::array::from_fn(|c| (s[c] as f32 as f64 * inv) as f32);
        }
    } else {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = (v as f32 as f64 * inv) as f32;
        }
    }
}

impl preview_sealed::Sealed for f32 {
    const IS_F32: bool = true;
    #[inline(always)]
    fn to_unit_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn as_f32_slice(slice: &[Self]) -> Option<&[f32]> {
        Some(slice)
    }
    fn convert_row(src: &[Self], rev_pixels: bool, dst: &mut [f32]) {
        if rev_pixels {
            for (d, &s) in dst
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<3>().0.iter().rev())
            {
                *d = s;
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
}

impl PreviewSample for f32 {}

impl preview_sealed::Sealed for u16 {
    const IS_F32: bool = false;
    #[inline(always)]
    fn to_unit_f32(self) -> f32 {
        (self as f32 as f64 * (1.0 / 65535.0)) as f32
    }
    #[inline(always)]
    fn as_f32_slice(_slice: &[Self]) -> Option<&[f32]> {
        None
    }
    fn convert_row(src: &[Self], rev_pixels: bool, dst: &mut [f32]) {
        convert_u16_row(src, rev_pixels, dst);
    }
}

impl PreviewSample for u16 {}

enum DownscaleAxis {
    Identity,
    Fast {
        sx: usize,
        sy: usize,
    },
    Area {
        xplan: XPlan,
        ytab: Vec<Tap>,
        yspans: Vec<usize>,
    },
}

impl DownscaleAxis {
    fn new(oh: usize, ow: usize, dh: usize, dw: usize) -> Option<Self> {
        if dh == 0 || dw == 0 || dh > oh || dw > ow {
            return None;
        }
        if dh == oh && dw == ow {
            return Some(Self::Identity);
        }
        let scale_x = 1.0 / (dw as f64 / ow as f64);
        let scale_y = 1.0 / (dh as f64 / oh as f64);
        if scale_x < 1.0 || scale_y < 1.0 {
            return None;
        }
        let int_x = (scale_x - scale_x.round()).abs() < f64::EPSILON;
        let int_y = (scale_y - scale_y.round()).abs() < f64::EPSILON;
        if int_x && int_y {
            return Some(Self::Fast {
                sx: scale_x.round() as usize,
                sy: scale_y.round() as usize,
            });
        }
        let ytab = area_tab(oh, dh, scale_y);
        let yspans = spans(&ytab, dh);
        Some(Self::Area {
            xplan: XPlan::new(ow, dw, scale_x),
            ytab,
            yspans,
        })
    }

    /// Inclusive `[oy_lo, oy_hi]` oriented row interval needed for output rows `y0..y1`.
    fn row_span(&self, y0: usize, y1: usize, oh: usize) -> (usize, usize) {
        debug_assert!(y0 < y1);
        match self {
            Self::Identity => (y0, (y1 - 1).min(oh - 1)),
            Self::Fast { sy, .. } => (y0 * sy, ((y1 * sy) - 1).min(oh - 1)),
            Self::Area { ytab, yspans, .. } => {
                let slice = &ytab[yspans[y0]..yspans[y1]];
                let lo = slice.first().map_or(0, |t| t.si);
                let hi = slice.last().map_or(0, |t| t.si);
                (lo, hi.min(oh - 1))
            }
        }
    }

    fn run_band<'a>(
        &self,
        y0: usize,
        dw: usize,
        row_at: impl Fn(usize) -> &'a [f32],
        prev_hrow: &mut Vec<f32>,
        cur_hrow: &mut Vec<f32>,
        out_band: &mut [f32],
    ) {
        let dwidth = dw * 3;
        match self {
            Self::Identity => {
                for (r, out) in out_band.chunks_exact_mut(dwidth).enumerate() {
                    out.copy_from_slice(row_at(y0 + r));
                }
            }
            Self::Fast { sx, sy } => {
                for (r, out) in out_band.chunks_exact_mut(dwidth).enumerate() {
                    let base = (y0 + r) * sy;
                    area_fast_row(|ry| row_at(base + ry), 3, dw, *sx, *sy, 0, out);
                }
            }
            Self::Area {
                xplan,
                ytab,
                yspans,
            } => {
                prev_hrow.resize(dwidth, 0.0);
                cur_hrow.resize(dwidth, 0.0);
                let mut prev_si = usize::MAX;
                for (r, out) in out_band.chunks_exact_mut(dwidth).enumerate() {
                    let dy = y0 + r;
                    let taps = &ytab[yspans[dy]..yspans[dy + 1]];
                    for (k, t) in taps.iter().enumerate() {
                        let hrow = if t.si == prev_si {
                            prev_hrow.as_slice()
                        } else {
                            xplan.apply(row_at(t.si), 3, cur_hrow);
                            if k + 1 == taps.len() {
                                std::mem::swap(prev_hrow, cur_hrow);
                                prev_si = t.si;
                                prev_hrow.as_slice()
                            } else {
                                cur_hrow.as_slice()
                            }
                        };
                        if k == 0 {
                            scale_row(out, hrow, t.alpha);
                        } else {
                            axpy_row(out, hrow, t.alpha);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct BandWork {
    strip: Vec<f32>,
    tile: Vec<[f32; 3]>,
    prev_hrow: Vec<f32>,
    cur_hrow: Vec<f32>,
    eroded_row: Vec<f32>,
    erows: Vec<f32>,
    erode_scratch: ErodeRowScratch,
}

thread_local! {
    /// Per-thread scratch for `preview_downsample`, reused across bands instead of allocating per
    /// Rayon work-stealing split.
    static PREVIEW_WORK: std::cell::Cell<Option<Box<BandWork>>> = const { std::cell::Cell::new(None) };
}

/// Materialize oriented RGB float32 rows `oy_lo..=oy_hi` from `src` (`raw_h x raw_w x 3`) into
/// `strip` (`(oy_hi - oy_lo + 1) * ow * 3` floats), reading `src` row-major for all orientations.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn materialize_oriented_strip<S: PreviewSample>(
    src: &[S],
    (raw_h, raw_w): (usize, usize),
    orientation: u8,
    (oy_lo, oy_hi): (usize, usize),
    tile_buf: &mut Vec<[f32; 3]>,
    strip: &mut [f32],
) {
    let (oh, ow) = oriented_dims(raw_h, raw_w, orientation);
    let count = oy_hi - oy_lo + 1;
    let ostride = ow * 3;
    debug_assert_eq!(strip.len(), count * ostride);

    if orientation < 5 {
        let flip_y = orientation == 3 || orientation == 4;
        let rev_x = orientation == 2 || orientation == 3;
        for (i, dst_row) in strip.chunks_exact_mut(ostride).enumerate() {
            let oy = oy_lo + i;
            let sy = if flip_y { oh - 1 - oy } else { oy };
            let srow = &src[sy * ostride..(sy + 1) * ostride];
            S::convert_row(srow, rev_x, dst_row);
        }
        return;
    }

    // Orientations 5-8: oriented rows [oy_lo..=oy_hi] correspond to `count` adjacent source
    // columns [sx0..sx0 + count) across all `raw_h` source rows. Stage 32 source rows at a time in
    // L1 with an odd row stride (`count | 1`) to avoid cache-bank conflicts on power-of-two strips.
    let flip_sx = orientation == 7 || orientation == 8;
    let sx0 = if flip_sx { raw_w - 1 - oy_hi } else { oy_lo };
    let flip_sy = orientation == 6 || orientation == 7;
    const TILE_R: usize = 32;
    let tstride = count | 1;
    tile_buf.resize(TILE_R * tstride, [0f32; 3]);
    let tile = &mut tile_buf[..TILE_R * tstride];

    for ry0 in (0..raw_h).step_by(TILE_R) {
        let tr = (raw_h - ry0).min(TILE_R);
        for r in 0..tr {
            let srow = &src[(ry0 + r) * raw_w * 3 + sx0 * 3..][..count * 3];
            let slot = &mut tile[r * tstride..r * tstride + count];
            for (dst_px, spx) in slot.iter_mut().zip(srow.as_chunks::<3>().0) {
                *dst_px = [
                    spx[0].to_unit_f32(),
                    spx[1].to_unit_f32(),
                    spx[2].to_unit_f32(),
                ];
            }
        }
        let ox0 = if flip_sy { ow - ry0 - tr } else { ry0 };
        for i in 0..count {
            let col = if flip_sx { count - 1 - i } else { i };
            let out = &mut strip[i * ostride + ox0 * 3..][..tr * 3];
            let out_px = out.as_chunks_mut::<3>().0;
            if flip_sy {
                for r in 0..tr {
                    out_px[r] = tile[(tr - 1 - r) * tstride + col];
                }
            } else {
                for r in 0..tr {
                    out_px[r] = tile[r * tstride + col];
                }
            }
        }
    }
}

/// Whether `preview_downsample` accepts the given dimensions, orientation, and kernel.
pub fn preview_supported(
    (raw_h, raw_w): (usize, usize),
    orientation: u8,
    (pw, ph): (usize, usize),
    (dw, dh): (usize, usize),
    detect_kernel: Option<(&[u8], usize)>,
) -> Option<usize> {
    if raw_h == 0 || raw_w == 0 || !(1..=8).contains(&orientation) {
        return None;
    }
    let (oh, ow) = oriented_dims(raw_h, raw_w, orientation);
    let _ = DownscaleAxis::new(oh, ow, ph, pw)?;
    let _ = DownscaleAxis::new(oh, ow, dh, dw)?;
    let cells = match detect_kernel {
        Some((mask, k)) if k > 1 => {
            if k % 2 == 0 || mask.len() != k * k {
                return None;
            }
            mask.iter().filter(|&&v| v != 0).count().max(1)
        }
        Some((mask, 1)) if mask.len() == 1 => 1,
        None => 1,
        Some(_) => return None,
    };
    Some(cells)
}

/// Fused single-pass preview loader downsampler: converts `u16 -> f32` (when `S = u16`), applies
/// EXIF `orientation` (1-8), area-downsamples to `preview_dst` (`(pw, ph)`), and min-pools
/// (morphological erosion by `detect_kernel` + `INTER_AREA`) to `detect_dst` (`(dw, dh)`).
#[allow(clippy::too_many_arguments)]
pub fn preview_downsample<S: PreviewSample>(
    src: &[S],
    (raw_h, raw_w): (usize, usize),
    orientation: u8,
    (pw, ph): (usize, usize),
    (dw, dh): (usize, usize),
    detect_kernel: Option<(&[u8], usize)>,
    preview_dst: &mut [f32],
    detect_dst: &mut [f32],
) -> Option<()> {
    let _ = preview_supported(
        (raw_h, raw_w),
        orientation,
        (pw, ph),
        (dw, dh),
        detect_kernel,
    )?;
    if src.len() != raw_h * raw_w * 3
        || preview_dst.len() != ph * pw * 3
        || detect_dst.len() != dh * dw * 3
    {
        return None;
    }
    let (oh, ow) = oriented_dims(raw_h, raw_w, orientation);
    let p_axis = DownscaleAxis::new(oh, ow, ph, pw)?;
    let d_axis = DownscaleAxis::new(oh, ow, dh, dw)?;
    let erode_plan = match detect_kernel {
        Some((mask, k)) if k > 1 => Some(ErodeRowPlan::new(
            ow,
            3,
            MorphKernel { mask, w: k, h: k },
            Border::Constant,
        )?),
        Some((_, 1)) | None => None,
        Some(_) => return None,
    };

    // Partition by fixed source-row strips so small `ph` or `dh` never collapses parallelism or
    // inflates a worker's oriented-row strip; wider strips on 90-degree turns halve source row walks.
    let src_band = if orientation >= 5 { 64 } else { 32 };
    const MAX_STRIP_ROWS: usize = 96;
    let num_bands = oh.div_ceil(src_band).max(1);
    let mut bands = Vec::with_capacity(num_bands);
    let mut p_rem = preview_dst;
    let mut d_rem = detect_dst;
    let (mut p_prev, mut d_prev) = (0usize, 0usize);
    for b in 0..num_bands {
        let py1 = (b + 1) * ph / num_bands;
        let dy1 = (b + 1) * dh / num_bands;
        let (p_take, p_rest) = p_rem.split_at_mut((py1 - p_prev) * pw * 3);
        let (d_take, d_rest) = d_rem.split_at_mut((dy1 - d_prev) * dw * 3);
        if py1 > p_prev || dy1 > d_prev {
            bands.push((p_prev, py1, d_prev, dy1, p_take, d_take));
        }
        p_rem = p_rest;
        d_rem = d_rest;
        p_prev = py1;
        d_prev = dy1;
    }

    let direct_f32 = S::as_f32_slice(src).filter(|_| orientation == 1 || orientation == 4);
    let ostride = ow * 3;
    let kh = erode_plan.as_ref().map_or(1, |p| p.kernel_height());
    let chunk_cap = MAX_STRIP_ROWS.max(kh + 16);

    bands
        .into_par_iter()
        .for_each(|(py0, py1, dy0, dy1, p_out, d_out)| {
            let mut work = PREVIEW_WORK
                .with(|cell| cell.take())
                .unwrap_or_else(|| Box::new(BandWork::default()));
            work.erode_scratch.reset_band();

            let p_span = (py0 < py1).then(|| p_axis.row_span(py0, py1, oh));
            let e_span = (dy0 < dy1).then(|| d_axis.row_span(dy0, dy1, oh));
            let d_span = e_span.map(|(e_lo, e_hi)| match &erode_plan {
                Some(plan) => plan.source_span(e_lo, e_hi + 1, oh).unwrap_or((e_lo, e_hi)),
                None => (e_lo, e_hi),
            });
            let (oy_lo, oy_hi) = match (p_span, d_span) {
                (Some((a, b)), Some((c, d))) => (a.min(c), b.max(d)),
                (Some(s), None) | (None, Some(s)) => s,
                (None, None) => {
                    PREVIEW_WORK.with(|cell| cell.set(Some(work)));
                    return;
                }
            };

            let fits_in_one_strip = direct_f32.is_some() || (oy_hi - oy_lo + 1) <= chunk_cap;
            if fits_in_one_strip {
                if direct_f32.is_none() {
                    let needed = (oy_hi - oy_lo + 1) * ostride;
                    work.strip.resize(needed, 0.0);
                    let bw = &mut *work;
                    materialize_oriented_strip(
                        src,
                        (raw_h, raw_w),
                        orientation,
                        (oy_lo, oy_hi),
                        &mut bw.tile,
                        &mut bw.strip[..needed],
                    );
                }
                let bw = &mut *work;
                let strip_ref = bw.strip.as_slice();
                let get_row = |oy: usize| -> &[f32] {
                    if let Some(f32_src) = direct_f32 {
                        let sy = if orientation == 4 { oh - 1 - oy } else { oy };
                        &f32_src[sy * ostride..(sy + 1) * ostride]
                    } else {
                        let idx = oy - oy_lo;
                        &strip_ref[idx * ostride..(idx + 1) * ostride]
                    }
                };

                if py0 < py1 {
                    p_axis.run_band(py0, pw, get_row, &mut bw.prev_hrow, &mut bw.cur_hrow, p_out);
                }
                if dy0 < dy1 {
                    run_detect_band(
                        &d_axis,
                        erode_plan.as_ref(),
                        (dy0, dw, oh, ostride),
                        get_row,
                        &mut bw.prev_hrow,
                        &mut bw.cur_hrow,
                        &mut bw.eroded_row,
                        &mut bw.erows,
                        &mut bw.erode_scratch,
                        d_out,
                    );
                }
            } else {
                // Extreme vertical downscale (e.g. `dh = 1` spanning thousands of source rows):
                // stream bounded `MAX_STRIP_ROWS` windows so memory never grows with `oh`.
                if py0 < py1 {
                    run_axis_chunked::<S>(
                        &p_axis,
                        None,
                        src,
                        (raw_h, raw_w, oh, ostride),
                        orientation,
                        (py0, pw),
                        MAX_STRIP_ROWS,
                        &mut work,
                        p_out,
                    );
                }
                if dy0 < dy1 {
                    work.erode_scratch.reset_band();
                    run_axis_chunked::<S>(
                        &d_axis,
                        erode_plan.as_ref(),
                        src,
                        (raw_h, raw_w, oh, ostride),
                        orientation,
                        (dy0, dw),
                        MAX_STRIP_ROWS,
                        &mut work,
                        d_out,
                    );
                }
            }

            PREVIEW_WORK.with(|cell| cell.set(Some(work)));
        });

    Some(())
}

#[allow(clippy::too_many_arguments)]
fn run_detect_band<'a>(
    d_axis: &DownscaleAxis,
    erode_plan: Option<&ErodeRowPlan>,
    (dy0, dw, oh, ostride): (usize, usize, usize, usize),
    get_row: impl Fn(usize) -> &'a [f32] + Copy,
    prev_hrow: &mut Vec<f32>,
    cur_hrow: &mut Vec<f32>,
    eroded_row_buf: &mut Vec<f32>,
    erows_buf: &mut Vec<f32>,
    erode_scratch: &mut ErodeRowScratch,
    d_out: &mut [f32],
) {
    let Some(plan) = erode_plan else {
        d_axis.run_band(dy0, dw, get_row, prev_hrow, cur_hrow, d_out);
        return;
    };
    eroded_row_buf.resize(ostride, 0.0);
    let eroded_row = &mut eroded_row_buf[..ostride];
    match d_axis {
        DownscaleAxis::Identity => {
            for (r, out) in d_out.chunks_exact_mut(dw * 3).enumerate() {
                plan.erode_row(dy0 + r, oh, get_row, erode_scratch, out);
            }
        }
        DownscaleAxis::Fast { sx, sy } => {
            let need = *sy * ostride;
            erows_buf.resize(need, 0.0);
            let erows = &mut erows_buf[..need];
            for (r, out) in d_out.chunks_exact_mut(dw * 3).enumerate() {
                let base = (dy0 + r) * sy;
                for (ry, er) in erows.chunks_exact_mut(ostride).enumerate() {
                    plan.erode_row(base + ry, oh, get_row, erode_scratch, er);
                }
                area_fast_row(
                    |ry| &erows[ry * ostride..(ry + 1) * ostride],
                    3,
                    dw,
                    *sx,
                    *sy,
                    0,
                    out,
                );
            }
        }
        DownscaleAxis::Area {
            xplan,
            ytab,
            yspans,
        } => {
            let dwidth = dw * 3;
            prev_hrow.resize(dwidth, 0.0);
            cur_hrow.resize(dwidth, 0.0);
            let mut prev_si = usize::MAX;
            for (r, out) in d_out.chunks_exact_mut(dwidth).enumerate() {
                let dy = dy0 + r;
                let taps = &ytab[yspans[dy]..yspans[dy + 1]];
                for (k, t) in taps.iter().enumerate() {
                    let hrow = if t.si == prev_si {
                        &prev_hrow[..dwidth]
                    } else {
                        plan.erode_row(t.si, oh, get_row, erode_scratch, eroded_row);
                        xplan.apply(eroded_row, 3, &mut cur_hrow[..dwidth]);
                        if k + 1 == taps.len() {
                            std::mem::swap(prev_hrow, cur_hrow);
                            prev_si = t.si;
                            &prev_hrow[..dwidth]
                        } else {
                            &cur_hrow[..dwidth]
                        }
                    };
                    if k == 0 {
                        scale_row(out, hrow, t.alpha);
                    } else {
                        axpy_row(out, hrow, t.alpha);
                    }
                }
            }
        }
    }
}

/// Bounded-memory fallback for extreme vertical downscales (`scale_y >> MAX_STRIP_ROWS`): streams
/// source rows in `step`-row windows while keeping identical `INTER_AREA` float32 tap accumulation.
#[allow(clippy::too_many_arguments)]
fn run_axis_chunked<S: PreviewSample>(
    axis: &DownscaleAxis,
    erode_plan: Option<&ErodeRowPlan>,
    src: &[S],
    (raw_h, raw_w, oh, ostride): (usize, usize, usize, usize),
    orientation: u8,
    (y0, dw): (usize, usize),
    step: usize,
    work: &mut BandWork,
    out_band: &mut [f32],
) {
    let dwidth = dw * 3;
    work.cur_hrow.resize(dwidth, 0.0);
    work.eroded_row.resize(ostride, 0.0);

    let load_window = |lo: usize, hi: usize, bw: &mut BandWork| {
        let needed = (hi - lo + 1) * ostride;
        bw.strip.resize(needed, 0.0);
        materialize_oriented_strip(
            src,
            (raw_h, raw_w),
            orientation,
            (lo, hi),
            &mut bw.tile,
            &mut bw.strip[..needed],
        );
    };

    match axis {
        DownscaleAxis::Identity => {
            for (r, out) in out_band.chunks_exact_mut(dwidth).enumerate() {
                let ey = y0 + r;
                let (lo, hi) = match erode_plan {
                    Some(p) => p.source_span(ey, ey + 1, oh).unwrap_or((ey, ey)),
                    None => (ey, ey),
                };
                load_window(lo, hi, work);
                let strip_ref = work.strip.as_slice();
                let get_row = |oy: usize| &strip_ref[(oy - lo) * ostride..(oy - lo + 1) * ostride];
                match erode_plan {
                    Some(p) => p.erode_row(ey, oh, get_row, &mut work.erode_scratch, out),
                    None => out.copy_from_slice(get_row(ey)),
                }
            }
        }
        DownscaleAxis::Fast { sx, sy } => {
            let area = *sx * *sy;
            let scale = 1.0f32 / area as f32;
            for (r, out) in out_band.chunks_exact_mut(dwidth).enumerate() {
                let base = (y0 + r) * *sy;
                let mut sums = vec![0f32; dwidth];
                let mut rem = vec![[0f32; 4]; dwidth];
                let mut rem_n = 0usize;
                for c_lo in (0..*sy).step_by(step) {
                    let c_hi = (c_lo + step).min(*sy) - 1;
                    let (e0, e1) = (base + c_lo, base + c_hi);
                    let (lo, hi) = match erode_plan {
                        Some(p) => p.source_span(e0, e1 + 1, oh).unwrap_or((e0, e1)),
                        None => (e0, e1),
                    };
                    load_window(lo, hi, work);
                    let bw = &mut *work;
                    let strip_ref = bw.strip.as_slice();
                    for ey in e0..=e1 {
                        let row_slice: &[f32] = if let Some(p) = erode_plan {
                            let get_row = |oy: usize| {
                                &strip_ref[(oy - lo) * ostride..(oy - lo + 1) * ostride]
                            };
                            p.erode_row(
                                ey,
                                oh,
                                get_row,
                                &mut bw.erode_scratch,
                                &mut bw.eroded_row[..ostride],
                            );
                            &bw.eroded_row[..ostride]
                        } else {
                            &strip_ref[(ey - lo) * ostride..(ey - lo + 1) * ostride]
                        };
                        for kx in 0..*sx {
                            for dx in 0..dw {
                                for ch in 0..3 {
                                    let idx = dx * 3 + ch;
                                    rem[idx][rem_n] = row_slice[(dx * *sx + kx) * 3 + ch];
                                }
                            }
                            rem_n += 1;
                            if rem_n == 4 {
                                for i in 0..dwidth {
                                    let q = rem[i];
                                    sums[i] += ((q[0] + q[1]) + q[2]) + q[3];
                                }
                                rem_n = 0;
                            }
                        }
                    }
                }
                for (s, q) in sums.iter_mut().zip(&rem) {
                    for &v in &q[..rem_n] {
                        *s += v;
                    }
                }
                for (o, s) in out.iter_mut().zip(sums) {
                    *o = s * scale;
                }
            }
        }
        DownscaleAxis::Area {
            xplan,
            ytab,
            yspans,
        } => {
            for (r, out) in out_band.chunks_exact_mut(dwidth).enumerate() {
                let dy = y0 + r;
                let taps = &ytab[yspans[dy]..yspans[dy + 1]];
                let mut idx = 0;
                while idx < taps.len() {
                    let e0 = taps[idx].si;
                    let max_e = e0 + step - 1;
                    let mut end = idx + 1;
                    while end < taps.len() && taps[end].si <= max_e {
                        end += 1;
                    }
                    let e1 = taps[end - 1].si;
                    let (lo, hi) = match erode_plan {
                        Some(p) => p.source_span(e0, e1 + 1, oh).unwrap_or((e0, e1)),
                        None => (e0, e1),
                    };
                    load_window(lo, hi, work);
                    let bw = &mut *work;
                    let strip_ref = bw.strip.as_slice();
                    for (off, t) in taps[idx..end].iter().enumerate() {
                        let k = idx + off;
                        if let Some(p) = erode_plan {
                            let get_row = |oy: usize| {
                                &strip_ref[(oy - lo) * ostride..(oy - lo + 1) * ostride]
                            };
                            p.erode_row(
                                t.si,
                                oh,
                                get_row,
                                &mut bw.erode_scratch,
                                &mut bw.eroded_row[..ostride],
                            );
                            xplan.apply(&bw.eroded_row[..ostride], 3, &mut bw.cur_hrow[..dwidth]);
                        } else {
                            let srow = &strip_ref[(t.si - lo) * ostride..(t.si - lo + 1) * ostride];
                            xplan.apply(srow, 3, &mut bw.cur_hrow[..dwidth]);
                        }
                        if k == 0 {
                            scale_row(out, &bw.cur_hrow[..dwidth], t.alpha);
                        } else {
                            axpy_row(out, &bw.cur_hrow[..dwidth], t.alpha);
                        }
                    }
                    idx = end;
                }
            }
        }
    }
}

/// The kernels of `cv2.INTER_CUBIC` and `cv2.INTER_LANCZOS4`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Cubic,
    Lanczos4,
}

impl Kernel {
    fn taps(self) -> usize {
        match self {
            Kernel::Cubic => 4,
            Kernel::Lanczos4 => 8,
        }
    }

    /// OpenCV's `interpolateCubic` and `interpolateLanczos4` in their float arithmetic.
    fn weights(self, x: f32) -> [f32; 8] {
        let mut c = [0f32; 8];
        match self {
            Kernel::Cubic => {
                let a = -0.75f32;
                c[0] = ((a * (x + 1.0) - 5.0 * a) * (x + 1.0) + 8.0 * a) * (x + 1.0) - 4.0 * a;
                c[1] = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
                c[2] = ((a + 2.0) * (1.0 - x) - (a + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
                c[3] = 1.0 - c[0] - c[1] - c[2];
            }
            Kernel::Lanczos4 => {
                let s45 = std::f64::consts::FRAC_1_SQRT_2;
                let cs = [
                    (1.0, 0.0),
                    (-s45, -s45),
                    (0.0, 1.0),
                    (s45, -s45),
                    (-1.0, 0.0),
                    (s45, s45),
                    (0.0, -1.0),
                    (-s45, s45),
                ];
                let y0 = -(x as f64 + 3.0) * std::f64::consts::PI * 0.25;
                let (s0, c0) = (libm::sin(y0), libm::cos(y0));
                let mut sum = 0f32;
                for (i, (k, &(a, b))) in c.iter_mut().zip(&cs).enumerate() {
                    let t = x + 3.0 - i as f32;
                    *k = if t.abs() >= 1e-6 {
                        let y = -t as f64 * std::f64::consts::PI * 0.25;
                        ((a * s0 + b * c0) / (y * y)) as f32
                    } else {
                        1e30
                    };
                    sum += *k;
                }
                let inv = 1.0 / sum;
                for k in &mut c {
                    *k *= inv;
                }
            }
        }
        c
    }
}

/// Per output position along one axis: the first source tap (before clamping) and its weights.
fn kernel_axis(src: usize, dst: usize, kernel: Kernel) -> Vec<(i64, [f32; 8])> {
    let scale = 1.0 / (dst as f64 / src as f64);
    let back = (kernel.taps() / 2 - 1) as i64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            (s as i64 - back, kernel.weights(f - s))
        })
        .collect()
}

/// One output row of the vertical pass: per element the float32 sum of its taps in order.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn column_pass<const N: usize>(out: &mut [f32], rows: [&[f32]; N], wt: [f32; N]) {
    for (i, d) in out.iter_mut().enumerate() {
        let mut v = rows[0][i] * wt[0];
        for k in 1..N {
            v += rows[k][i] * wt[k];
        }
        *d = v;
    }
}

/// One row of the horizontal pass for `C` channels and `N` taps: each output the float32 sum of
/// its taps in order.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn row_pass<const C: usize, const N: usize>(
    s: &[f32],
    taps: &[usize],
    wts: &[f32],
    out: &mut [f32],
) {
    let px = s.as_chunks::<C>().0;
    let (taps, wts) = (taps.as_chunks::<N>().0, wts.as_chunks::<N>().0);
    for ((o, t), wt) in out.as_chunks_mut::<C>().0.iter_mut().zip(taps).zip(wts) {
        let p = px[t[0]];
        let mut acc: [f32; C] = std::array::from_fn(|c| p[c] * wt[0]);
        for k in 1..N {
            let p = px[t[k]];
            for c in 0..C {
                acc[c] += p[c] * wt[k];
            }
        }
        *o = acc;
    }
}

fn row_pass_any(s: &[f32], taps: &[usize], wts: &[f32], n: usize, cn: usize, out: &mut [f32]) {
    for ((o, t), wt) in out
        .chunks_exact_mut(cn)
        .zip(taps.chunks_exact(n))
        .zip(wts.chunks_exact(n))
    {
        o.fill(0.0);
        for (&sx, &wk) in t.iter().zip(wt) {
            for (d, &v) in o.iter_mut().zip(&s[sx * cn..][..cn]) {
                *d += v * wk;
            }
        }
    }
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_CUBIC or cv2.INTER_LANCZOS4)` of a float32
/// image: OpenCV's taps and weights, edges replicated, each pass summed in float32 tap by tap.
pub fn resize_kernel(
    src: &[f32],
    dims: (usize, usize, usize),
    dsize: (usize, usize),
    kernel: Kernel,
    dst: &mut [f32],
) -> Option<()> {
    resize_kernel_as(src, dims, dsize, kernel, dst, |v| v, |v| v)
}

/// The kernel resize, reading `S` and writing `D` through float32 inside one parallel pass.
fn resize_kernel_as<S: Copy + Sync, D: Copy + Send>(
    src: &[S],
    (h, w, cn): (usize, usize, usize),
    (dh, dw): (usize, usize),
    kernel: Kernel,
    dst: &mut [D],
    load: impl Fn(S) -> f32 + Sync,
    store: impl Fn(f32) -> D + Sync,
) -> Option<()> {
    if h == 0
        || w == 0
        || dh == 0
        || dw == 0
        || cn == 0
        || src.len() != h * w * cn
        || dst.len() != dh * dw * cn
    {
        return None;
    }
    let n = kernel.taps();
    let (xs, ys) = (kernel_axis(w, dw, kernel), kernel_axis(h, dh, kernel));
    let clamp = |i: i64, len: usize| i.clamp(0, len as i64 - 1) as usize;
    // Source column of every tap, clamped once: replicated edges.
    let taps: Vec<usize> = xs
        .iter()
        .flat_map(|&(x0, _)| (0..n).map(move |k| clamp(x0 + k as i64, w)))
        .collect();
    let wts: Vec<f32> = xs
        .iter()
        .flat_map(|(_, wt)| wt[..n].iter().copied())
        .collect();
    let hrow = |y: usize, line: &mut Vec<f32>, out: &mut [f32]| {
        line.clear();
        line.extend(src[y * w * cn..][..w * cn].iter().map(|&v| load(v)));
        let s = line.as_slice();
        match (cn, n) {
            (1, 4) => row_pass::<1, 4>(s, &taps, &wts, out),
            (3, 4) => row_pass::<3, 4>(s, &taps, &wts, out),
            (4, 4) => row_pass::<4, 4>(s, &taps, &wts, out),
            (1, 8) => row_pass::<1, 8>(s, &taps, &wts, out),
            (3, 8) => row_pass::<3, 8>(s, &taps, &wts, out),
            (4, 8) => row_pass::<4, 8>(s, &taps, &wts, out),
            _ => row_pass_any(s, &taps, &wts, n, cn, out),
        }
    };
    // Bands of output rows; each filters the source rows it reads into its own buffer, so a
    // band's halo is filtered twice: bands as wide as the thread count allows.
    let band = (dh / (4 * rayon::current_num_threads())).clamp(16, 128);
    let row_len = dw * cn;
    dst.par_chunks_mut(band * row_len)
        .zip(ys.par_chunks(band))
        .for_each(|(band, ys)| {
            let lo = clamp(ys[0].0, h);
            let hi = clamp(ys[ys.len() - 1].0 + n as i64 - 1, h);
            let mut rows = vec![0f32; (hi - lo + 1) * row_len];
            let mut line = Vec::with_capacity(w * cn);
            for (i, r) in rows.chunks_mut(row_len).enumerate() {
                hrow(lo + i, &mut line, r);
            }
            let mut out = vec![0f32; row_len];
            for (o, (y0, wt)) in band.chunks_mut(row_len).zip(ys) {
                let r = |k: usize| &rows[(clamp(y0 + k as i64, h) - lo) * row_len..][..row_len];
                if n == 4 {
                    column_pass(
                        &mut out,
                        [r(0), r(1), r(2), r(3)],
                        [wt[0], wt[1], wt[2], wt[3]],
                    );
                } else {
                    column_pass(&mut out, std::array::from_fn::<_, 8, _>(r), *wt);
                }
                for (d, &v) in o.iter_mut().zip(&out) {
                    *d = store(v);
                }
            }
        });
    Some(())
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)` of a uint8 image: OpenCV's area
/// weights in float32, rounded half to even and saturated to uint8.
pub fn resize_area_u8(
    src: &[u8],
    (h, w, cn): (usize, usize, usize),
    (dh, dw): (usize, usize),
    dst: &mut [u8],
) -> Option<()> {
    let mut f = vec![0f32; src.len()];
    crate::par_zip(&mut f, src, |d, &v| *d = v as f32);
    let out = resize_area(&f, h, w, cn, dh, dw)?;
    // Adding 1.5 * 2^23 rounds half to even into the low mantissa bits.
    crate::par_zip(dst, &out, |d, &v| {
        *d = ((v.clamp(-1.0, 256.0) + 12_582_912.0).to_bits() as i32 - 0x4b40_0000).clamp(0, 255)
            as u8;
    });
    Some(())
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_CUBIC)` of a uint8 image, as OpenCV
/// computes it without IPP: 11-bit fixed-point weights, integer rows, and a column pass that
/// runs in float32 over blocks of 8 values of each row and in fixed point over the rest.
pub fn resize_cubic_u8(
    src: &[u8],
    (h, w, cn): (usize, usize, usize),
    (dh, dw): (usize, usize),
    dst: &mut [u8],
) -> Option<()> {
    if h == 0
        || w == 0
        || dh == 0
        || dw == 0
        || cn == 0
        || src.len() != h * w * cn
        || dst.len() != dh * dw * cn
    {
        return None;
    }
    // saturate_cast<short> of the float weight: round half to even.
    let fixed = |wt: [f32; 8]| {
        std::array::from_fn::<i16, 4, _>(|k| (wt[k] * 2048.0).round_ties_even() as i16)
    };
    let xs = kernel_axis(w, dw, Kernel::Cubic);
    let ys: Vec<(i64, [i16; 4])> = kernel_axis(h, dh, Kernel::Cubic)
        .into_iter()
        .map(|(y, wt)| (y, fixed(wt)))
        .collect();
    // A row padded with PAD replicated pixels each side holds every tap window: x0 >= -2, x0 + 3 <= w + 1.
    let starts: Vec<u32> = xs.iter().map(|&(x0, _)| (x0 + PAD as i64) as u32).collect();
    // Each pixel's four weights repeated per channel lane group, as the AVX2 row pass loads them.
    let wts: Vec<[i16; 16]> = xs
        .iter()
        .map(|&(_, wt)| {
            let a = fixed(wt);
            std::array::from_fn(|i| a[i % 4])
        })
        .collect();
    let padded_len = (w + 2 * PAD) * cn + SLACK;
    let windows_fit = starts
        .iter()
        .all(|&s| (s as usize + 4) * cn + 16 <= padded_len);
    let clamp = |i: i64, len: usize| i.clamp(0, len as i64 - 1) as usize;
    let row_len = dw * cn;
    let vec_len = row_len / 8 * 8;
    let band = dh
        .div_ceil(BANDS_PER_THREAD * rayon::current_num_threads())
        .max(8);
    dst.par_chunks_mut(band * row_len)
        .zip(ys.par_chunks(band))
        .for_each(|(band, ys)| {
            let lo = clamp(ys[0].0, h);
            let hi = clamp(ys[ys.len() - 1].0 + 3, h);
            BUFFERS.with_borrow_mut(|(rows, padded)| {
                rows.resize((hi - lo + 1) * row_len, 0);
                padded.resize(padded_len, 0);
                for (r, out) in rows.chunks_mut(row_len).enumerate() {
                    let s = &src[(lo + r) * w * cn..][..w * cn];
                    padded[PAD * cn..][..w * cn].copy_from_slice(s);
                    for p in 0..PAD {
                        padded[p * cn..][..cn].copy_from_slice(&s[..cn]);
                        padded[(PAD + w + p) * cn..][..cn].copy_from_slice(&s[(w - 1) * cn..]);
                    }
                    cubic_row_u8(padded, cn, &starts, &wts, out, windows_fit);
                }
                for (o, (y0, b)) in band.chunks_mut(row_len).zip(ys) {
                    let r = |k: usize| &rows[(clamp(y0 + k as i64, h) - lo) * row_len..][..row_len];
                    cubic_column_u8(o, [r(0), r(1), r(2), r(3)], *b, vec_len);
                }
            });
        });
    Some(())
}

thread_local! {
    /// Each worker's row buffers, kept across calls: a fresh large buffer page-faults on every call.
    static BUFFERS: std::cell::RefCell<(Vec<i32>, Vec<u8>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

const PAD: usize = 2;
const BANDS_PER_THREAD: usize = 4;
const SLACK: usize = 16;

/// `HResizeCubic` of one padded row: output (dx, c) is the integer dot product of channel c of
/// the four pixels from `starts[dx]` with the weights of dx. `windows_fit` says each 16-byte
/// load at a window start lies inside `padded`.
fn cubic_row_u8(
    padded: &[u8],
    cn: usize,
    starts: &[u32],
    wts: &[[i16; 16]],
    out: &mut [i32],
    windows_fit: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if windows_fit && (cn == 3 || cn == 4) && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present, and every 16-byte load at a window start lies inside `padded`.
        let done = unsafe { cubic_row_u8_avx2(padded, cn, starts, wts, out) };
        cubic_row_u8_scalar(
            padded,
            cn,
            &starts[done..],
            &wts[done..],
            &mut out[done * cn..],
        );
        return;
    }
    let _ = windows_fit;
    cubic_row_u8_scalar(padded, cn, starts, wts, out);
}

fn cubic_row_u8_scalar(
    padded: &[u8],
    cn: usize,
    starts: &[u32],
    wts: &[[i16; 16]],
    out: &mut [i32],
) {
    for ((o, &s), a) in out.chunks_exact_mut(cn).zip(starts).zip(wts) {
        let p = &padded[s as usize * cn..][..4 * cn];
        for (c, d) in o.iter_mut().enumerate() {
            *d = (0..4).map(|k| p[k * cn + c] as i32 * a[k] as i32).sum();
        }
    }
}

/// Two pixels per step: `pshufb` sorts each 16-byte window by channel, `pmaddwd` multiplies the
/// four taps pairwise and `phaddd` adds the pairs. Returns how many pixels it wrote; a pixel whose
/// 8-lane store would pass the end of `out` is left to the caller.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cubic_row_u8_avx2(
    padded: &[u8],
    cn: usize,
    starts: &[u32],
    wts: &[[i16; 16]],
    out: &mut [i32],
) -> usize {
    use std::arch::x86_64::*;
    // Channel-major order of a window's bytes; 3 channels leave the last four lanes zero.
    let order: [i8; 16] = if cn == 3 {
        [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1]
    } else {
        [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    };
    // Lanes of [p.c0, p.c1, q.c0, q.c1 | p.c2, p.c3, q.c2, q.c3] in pixel order.
    let lanes = if cn == 3 {
        [0, 1, 4, 2, 3, 6, 7, 7]
    } else {
        [0, 1, 4, 5, 2, 3, 6, 7]
    };
    let n = starts.len();
    let mut dx = 0;
    // SAFETY: every load at a window start is inside `padded` (the caller's check), and each
    // store writes 8 lanes at dx * cn with (dx + 2) * cn + 8 - 2 * cn <= out.len() checked below.
    unsafe {
        let shuf = _mm_loadu_si128(order.as_ptr() as *const __m128i);
        let perm = _mm256_loadu_si256(lanes.as_ptr() as *const __m256i);
        let pixel = |d: usize| {
            let v = _mm_loadu_si128(padded.as_ptr().add(starts[d] as usize * cn) as *const __m128i);
            let taps = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(v, shuf));
            let wv = _mm256_loadu_si256(wts[d].as_ptr() as *const __m256i);
            _mm256_madd_epi16(taps, wv)
        };
        while dx + 2 <= n && dx * cn + 8 <= out.len() {
            let sums = _mm256_hadd_epi32(pixel(dx), pixel(dx + 1));
            let ordered = _mm256_permutevar8x32_epi32(sums, perm);
            _mm256_storeu_si256(out.as_mut_ptr().add(dx * cn) as *mut __m256i, ordered);
            dx += 2;
        }
    }
    dx
}

/// `VResizeCubic` with `VResizeCubicVec_32s8u` at 128-bit lanes for one plane: the first `split`
/// values in float32 (weights scaled by 2^-22, the last product added first, rounded half to
/// even), the rest `(sum + 2^21) >> 22`. Both saturate to uint8.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2",
    "aarch64+neon"
))]
fn cubic_column_u8(out: &mut [u8], r: [&[i32]; 4], b: [i16; 4], split: usize) {
    let scale = 1.0f32 / (2048.0 * 2048.0);
    let bf = b.map(|v| v as f32 * scale);
    let n = out.len();
    let r = r.map(|x| &x[..n]);
    #[cfg(target_arch = "x86_64")]
    let done = if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present; the kernel reads and writes only below `split <= n`.
        unsafe { cubic_column_u8_avx2(&mut out[..split], r, bf) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let (vec, rest) = out.split_at_mut(split);
    let vec = &mut vec[done..];
    let rows = r[0].iter().zip(r[1]).zip(r[2]).zip(r[3]);
    for (d, (((&s0, &s1), &s2), &s3)) in vec.iter_mut().zip(rows.clone().skip(done)) {
        let v = s3 as f32 * bf[3];
        let v = s2 as f32 * bf[2] + v;
        let v = s1 as f32 * bf[1] + v;
        let v = s0 as f32 * bf[0] + v;
        // 1.5 * 2^23 rounds half to even into the low mantissa bits for |v| < 2^22.
        let q = (v.clamp(-1.0, 256.0) + 12_582_912.0).to_bits() as i32 - 0x4b40_0000;
        *d = q.clamp(0, 255) as u8;
    }
    let b = b.map(i32::from);
    for (d, (((&s0, &s1), &s2), &s3)) in rest.iter_mut().zip(rows.skip(split)) {
        let s = s0 * b[0] + s1 * b[1] + s2 * b[2] + s3 * b[3];
        *d = ((s + (1 << 21)) >> 22).clamp(0, 255) as u8;
    }
}

/// The float32 part of the column pass, 16 values per step: `cvtps2dq` rounds half to even as
/// `v_round` does, and the saturating packs clamp to uint8 as `v_pack` and `v_pack_u_store` do.
/// Returns how many values it wrote.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cubic_column_u8_avx2(out: &mut [u8], r: [&[i32]; 4], bf: [f32; 4]) -> usize {
    use std::arch::x86_64::*;
    let n = out.len() / 16 * 16;
    // SAFETY: each step reads 16 values of every row and writes 16 bytes below n <= out.len()
    // and n <= r[k].len().
    unsafe {
        let b = bf.map(|v| _mm256_set1_ps(v));
        let sum = |i: usize| {
            let ld = |k: usize| {
                _mm256_cvtepi32_ps(_mm256_loadu_si256(r[k].as_ptr().add(i) as *const __m256i))
            };
            let v = _mm256_mul_ps(ld(3), b[3]);
            let v = _mm256_add_ps(_mm256_mul_ps(ld(2), b[2]), v);
            let v = _mm256_add_ps(_mm256_mul_ps(ld(1), b[1]), v);
            _mm256_cvtps_epi32(_mm256_add_ps(_mm256_mul_ps(ld(0), b[0]), v))
        };
        for i in (0..n).step_by(16) {
            let words =
                _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(sum(i), sum(i + 8)));
            let bytes = _mm256_packus_epi16(words, words);
            let low = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b10_00_10_00>(bytes));
            _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, low);
        }
    }
    n
}

/// Per output row of OpenCV's linear axis: the two clipped source rows and the fraction toward the second.
fn linear_rows(h: usize, dh: usize) -> Vec<(usize, usize, f32)> {
    let scale = 1.0 / (dh as f64 / h as f64);
    (0..dh)
        .map(|dy| {
            let f = ((dy as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            let clip = |y: i64| y.clamp(0, h as i64 - 1) as usize;
            (clip(s as i64), clip(s as i64 + 1), f - s)
        })
        .collect()
}

/// `cv2.resize(src, (w, dh), interpolation=cv2.INTER_LINEAR)` of a uint8 image whose width stays,
/// as OpenCV computes it without IPP: 11-bit weights and `VResizeLinear`'s integer arithmetic.
pub fn resize_rows_linear_u8(
    src: &[u8],
    (h, w, cn): (usize, usize, usize),
    dh: usize,
    dst: &mut [u8],
) -> Option<()> {
    let row = w * cn;
    if h == 0 || row == 0 || dh == 0 || src.len() != h * row || dst.len() != dh * row {
        return None;
    }
    let rows = linear_rows(h, dh);
    dst.par_chunks_mut(row)
        .zip(&rows)
        .for_each(|(out, &(r0, r1, f))| {
            // saturate_cast<short>: round half to even.
            let b0 = ((1.0 - f) * 2048.0).round_ties_even() as i32;
            let b1 = (f * 2048.0).round_ties_even() as i32;
            let (s0, s1) = (&src[r0 * row..][..row], &src[r1 * row..][..row]);
            for ((d, &p0), &p1) in out.iter_mut().zip(s0).zip(s1) {
                // A row holds pixel * 2048; the vertical pass takes it >> 4.
                let v = ((b0 * (p0 as i32 * 128)) >> 16) + ((b1 * (p1 as i32 * 128)) >> 16);
                *d = ((v + 2) >> 2).clamp(0, 255) as u8;
            }
        });
    Some(())
}

/// The uint16 counterpart: float32 weights, `S0 * b0 + S1 * b1` rounded half to even, saturated.
pub fn resize_rows_linear_u16(
    src: &[u16],
    (h, w, cn): (usize, usize, usize),
    dh: usize,
    dst: &mut [u16],
) -> Option<()> {
    let row = w * cn;
    if h == 0 || row == 0 || dh == 0 || src.len() != h * row || dst.len() != dh * row {
        return None;
    }
    let rows = linear_rows(h, dh);
    dst.par_chunks_mut(row)
        .zip(&rows)
        .for_each(|(out, &(r0, r1, f))| {
            let (b0, b1) = (1.0 - f, f);
            let (s0, s1) = (&src[r0 * row..][..row], &src[r1 * row..][..row]);
            for ((d, &p0), &p1) in out.iter_mut().zip(s0).zip(s1) {
                let v = p0 as f32 * b0 + p1 as f32 * b1;
                *d = v.round_ties_even().clamp(0.0, 65535.0) as u16;
            }
        });
    Some(())
}

/// `expand_mask_plane` times `scale`: a ph x pw plane resized bilinearly onto rows y1..y2 and
/// columns x1..x2 of an oh x ow plane, the edges replicated outside, each value times `scale`
/// in float32.
pub fn expand_plane(
    plane: &[f32],
    (ph, pw): (usize, usize),
    (oh, ow): (usize, usize),
    (y1, y2, x1, x2): (usize, usize, usize, usize),
    scale: f32,
    dst: &mut [f32],
) -> Option<()> {
    let (ih, iw) = (y2.checked_sub(y1)?, x2.checked_sub(x1)?);
    if ih == 0 || iw == 0 || y2 > oh || x2 > ow || dst.len() != oh * ow {
        return None;
    }
    let mut inner = vec![0f32; ih * iw];
    resize_linear(plane, (ph, pw, 1), (ih, iw), false, &mut inner)?;
    dst.par_chunks_mut(ow).enumerate().for_each(|(y, row)| {
        let src = &inner[(y.clamp(y1, y2 - 1) - y1) * iw..][..iw];
        for (x, d) in row.iter_mut().enumerate() {
            *d = src[x.clamp(x1, x2 - 1) - x1] * scale;
        }
    });
    Some(())
}

/// The vertical INTER_AREA pass of `retouch.logic._erode_resize_bounded` on one block: output
/// rows `top..top + dst rows` of a `full_h`-row image shrunk by `scale_y`, from the block's
/// horizontally resized rows `src` (row `source_top` first, `len` floats per row). Weights in
/// float64 then float32; each product in float32, summed down the rows in order, as NumPy does.
pub fn area_rows(
    src: &[f32],
    len: usize,
    source_top: usize,
    top: usize,
    scale_y: f64,
    full_h: usize,
    dst: &mut [f32],
) {
    use rayon::prelude::*;
    let src_rows = src.len() / len;
    dst.par_chunks_mut(len).enumerate().for_each(|(r, out)| {
        let start = (top + r) as f64 * scale_y;
        let end = start + scale_y;
        let first = start.floor() as usize;
        let last = (end.ceil() as usize).min(full_h);
        let norm = scale_y.min(full_h as f64 - start);
        out.fill(0.0);
        for (k, i) in (first..last).enumerate() {
            let overlap = ((i + 1) as f64).min(end) - (i as f64).max(start);
            let w = ((if overlap > 1e-3 { overlap } else { 0.0 }) / norm) as f32;
            let row = i - source_top;
            debug_assert!(row < src_rows);
            let vals = &src[row * len..(row + 1) * len];
            if k == 0 {
                for (o, &v) in out.iter_mut().zip(vals) {
                    *o = v * w;
                }
            } else {
                for (o, &v) in out.iter_mut().zip(vals) {
                    *o += v * w;
                }
            }
        }
    });
}

/// The overlap of source pixels with output pixel `o` of `n_out` along an axis of `n_in`:
/// (first source index, weights summing to 1).
fn box_weights(o: usize, n_in: usize, n_out: usize) -> (usize, Vec<f64>) {
    let scale = n_in as f64 / n_out as f64;
    let (a, b) = (o as f64 * scale, (o + 1) as f64 * scale);
    let first = a.floor() as usize;
    let last = (b.ceil() as usize).min(n_in);
    let mut w: Vec<f64> = (first..last)
        .map(|i| ((i + 1) as f64).min(b) - (i as f64).max(a))
        .collect();
    let sum: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= sum);
    (first, w)
}

/// An (h, w, cn) uint8 or uint16 image area-averaged into the (oh, ow, 3) uint8 `dst`, each
/// sample read through `lut` (`k` tables of 65536 codes, one per channel or one shared) when
/// given. One channel fills all three; a fourth is dropped. Rounded to nearest.
#[allow(clippy::too_many_arguments)]
pub fn box_into_u8<T: Copy + Into<u32>>(
    src: &[T],
    h: usize,
    w: usize,
    cn: usize,
    lut: Option<(&[u8], usize)>,
    dst: &mut [u8],
    oh: usize,
    ow: usize,
    dst_row: usize,
) {
    let cols: Vec<(usize, Vec<f64>)> = (0..ow).map(|x| box_weights(x, w, ow)).collect();
    let value = |y: usize, x: usize, c: usize| -> f64 {
        let sc = c.min(cn - 1);
        let v: u32 = src[(y * w + x) * cn + sc].into();
        match lut {
            Some((t, k)) => t[(c.min(k - 1)) * 65536 + v as usize] as f64,
            None => v as f64,
        }
    };
    for oy in 0..oh {
        let (y0, wy) = box_weights(oy, h, oh);
        let row = &mut dst[oy * dst_row..oy * dst_row + ow * 3];
        for (ox, (x0, wx)) in cols.iter().enumerate() {
            let mut acc = [0f64; 3];
            for (dy, &fy) in wy.iter().enumerate() {
                for (dx, &fx) in wx.iter().enumerate() {
                    let f = fy * fx;
                    for (c, a) in acc.iter_mut().enumerate() {
                        *a += f * value(y0 + dy, x0 + dx, c);
                    }
                }
            }
            for c in 0..3 {
                row[ox * 3 + c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_into_u8_averages_through_the_lut() {
        let src: Vec<u16> = vec![0, 2, 4, 6];
        let lut: Vec<u8> = (0..65536).map(|v| (v * 10).min(255) as u8).collect();
        let mut dst = [0u8; 3];
        box_into_u8(&src, 2, 2, 1, Some((&lut, 1)), &mut dst, 1, 1, 3);
        assert_eq!(dst, [30, 30, 30]);
        let rgb: Vec<u8> = vec![10, 20, 30, 255, 30, 40, 50, 255];
        let mut out = [0u8; 3];
        box_into_u8(&rgb, 1, 2, 4, None, &mut out, 1, 1, 3);
        assert_eq!(out, [20, 30, 40]);
    }

    #[test]
    fn flat_image_stays_flat() {
        let src = vec![0.25f32; 37 * 53 * 3];
        let out = resize_area(&src, 37, 53, 3, 11, 17).unwrap();
        assert!(out.iter().all(|&v| (v - 0.25).abs() < 1e-6));
    }

    #[test]
    fn upscale_of_a_flat_image_stays_flat() {
        let src = vec![0.5f32; 40 * 40];
        let out = resize_area(&src, 40, 40, 1, 80, 30).unwrap();
        assert!(out.iter().all(|&v| v == 0.5));
        let mut lin = vec![0f32; 90 * 70 * 3];
        resize_linear(
            &vec![0.5f32; 40 * 40 * 3],
            (40, 40, 3),
            (90, 70),
            false,
            &mut lin,
        )
        .unwrap();
        assert!(lin.iter().all(|&v| v == 0.5));
    }

    #[test]
    fn taps_cover_each_destination_with_unit_weight() {
        let tab = area_tab(1600, 1059, 1600.0 / 1059.0);
        let mut total = vec![0f64; 1059];
        for t in &tab {
            total[t.di] += t.alpha as f64;
        }
        // OpenCV drops a fragment under 1e-3 of a source pixel, so a cell can fall short by that much.
        assert!(total.iter().all(|&s| (s - 1.0).abs() < 2e-3));
    }

    #[test]
    fn preview_downsample_matches_separate_orient_erode_and_resize_to_the_bit() {
        let (raw_h, raw_w) = (71, 97);
        let src_u16: Vec<u16> = (0..raw_h * raw_w * 3)
            .map(|i| ((i * 2573 + 19) % 65536) as u16)
            .collect();
        let mut src_f32 = vec![0f32; src_u16.len()];
        crate::convert::uint16_to_float32(&src_u16, &mut src_f32);

        for orient in 1..=8u8 {
            let (oh, ow) = oriented_dims(raw_h, raw_w, orient);
            let mut oriented_bytes = vec![0u8; oh * ow * 12];
            let src_bytes = bytemuck_or_bytes(&src_f32);
            crate::orient::orient(&src_bytes, raw_h, raw_w, 12, orient, &mut oriented_bytes);
            let oriented_f32 = bytes_to_f32(&oriented_bytes);

            for &((pw, ph), (dw, dh), k) in &[
                ((53, 41), (31, 23), 3usize),
                ((ow / 2, oh / 2), (29, 19), 5usize),
                ((ow, oh), (ow / 3, oh / 3), 7usize),
                ((47, 37), (47, 37), 1usize),
            ] {
                let want_prev = resize_area(&oriented_f32, oh, ow, 3, ph, pw).unwrap();
                let mask = crate::morph::ellipse_kernel(k, k);
                let eroded = if k > 1 {
                    let mut e = vec![0f32; oriented_f32.len()];
                    crate::morph::morphology_mask(
                        &oriented_f32,
                        &mut e,
                        (oh, ow, 3),
                        crate::morph::Op::Erode,
                        MorphKernel {
                            mask: &mask,
                            w: k,
                            h: k,
                        },
                        1,
                        Border::Constant,
                    )
                    .unwrap();
                    e
                } else {
                    oriented_f32.clone()
                };
                let want_det = resize_area(&eroded, oh, ow, 3, dh, dw).unwrap();

                let kopt = (k > 1).then_some((mask.as_slice(), k));
                let mut got_prev_u16 = vec![0f32; ph * pw * 3];
                let mut got_det_u16 = vec![0f32; dh * dw * 3];
                preview_downsample(
                    &src_u16,
                    (raw_h, raw_w),
                    orient,
                    (pw, ph),
                    (dw, dh),
                    kopt,
                    &mut got_prev_u16,
                    &mut got_det_u16,
                )
                .unwrap();

                let mut got_prev_f32 = vec![0f32; ph * pw * 3];
                let mut got_det_f32 = vec![0f32; dh * dw * 3];
                preview_downsample(
                    &src_f32,
                    (raw_h, raw_w),
                    orient,
                    (pw, ph),
                    (dw, dh),
                    kopt,
                    &mut got_prev_f32,
                    &mut got_det_f32,
                )
                .unwrap();

                assert_eq!(
                    f32_bits(&got_prev_u16),
                    f32_bits(&want_prev),
                    "u16 preview mismatch orient={orient} ({pw},{ph})"
                );
                assert_eq!(
                    f32_bits(&got_det_u16),
                    f32_bits(&want_det),
                    "u16 detect mismatch orient={orient} ({dw},{dh}) k={k}"
                );
                assert_eq!(
                    f32_bits(&got_prev_f32),
                    f32_bits(&want_prev),
                    "f32 preview mismatch orient={orient} ({pw},{ph})"
                );
                assert_eq!(
                    f32_bits(&got_det_f32),
                    f32_bits(&want_det),
                    "f32 detect mismatch orient={orient} ({dw},{dh}) k={k}"
                );
            }
        }
    }

    fn bytemuck_or_bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }

    fn bytes_to_f32(bs: &[u8]) -> Vec<f32> {
        bs.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect()
    }

    fn f32_bits(xs: &[f32]) -> Vec<u32> {
        xs.iter().map(|v| v.to_bits()).collect()
    }
}
