//! `cv2.phaseCorrelate` with a `cv2.createHanningWindow` window, through rustfft and realfft.

use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use realfft::RealFftPlanner;

use crate::mathf::log10f;

/// `cv2.getOptimalDFTSize`: the smallest 2^a 3^b 5^c at least `n`.
pub fn optimal_dft_size(n: usize) -> usize {
    (n.max(1)..)
        .find(|&m| {
            let mut k = m;
            for p in [2, 3, 5] {
                while k % p == 0 {
                    k /= p;
                }
            }
            k == 1
        })
        .unwrap_or(n)
}

/// `cv2.createHanningWindow((w, h), cv2.CV_32F)` for h, w >= 2.
pub fn hanning_window(h: usize, w: usize) -> Vec<f32> {
    let tau = 2.0 * std::f64::consts::PI;
    let (c0, c1) = (tau / (w - 1) as f64, tau / (h - 1) as f64);
    let wc: Vec<f64> = (0..w)
        .map(|j| 0.5 * (1.0 - (c0 * j as f64).cos()))
        .collect();
    let mut out = vec![0f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
        let wr = 0.5 * (1.0 - (c1 * i as f64).cos());
        for (d, &c) in row.iter_mut().zip(&wc) {
            *d = ((wr * c) as f32).sqrt();
        }
    });
    out
}

type C32 = Complex32;

/// One planner of each kind for every call: they keep the plans they have made.
fn plan(len: usize, inverse: bool) -> Arc<dyn Fft<f32>> {
    static PLANNER: OnceLock<Mutex<FftPlanner<f32>>> = OnceLock::new();
    let mut planner = PLANNER
        .get_or_init(|| Mutex::new(FftPlanner::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if inverse {
        planner.plan_fft_inverse(len)
    } else {
        planner.plan_fft_forward(len)
    }
}

fn real_planner() -> MutexGuard<'static, RealFftPlanner<f32>> {
    static PLANNER: OnceLock<Mutex<RealFftPlanner<f32>>> = OnceLock::new();
    PLANNER
        .get_or_init(|| Mutex::new(RealFftPlanner::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn fft_rows(data: &mut [C32], len: usize, fft: &Arc<dyn Fft<f32>>) {
    data.par_chunks_mut(len).with_min_len(16).for_each_init(
        || vec![C32::default(); fft.get_inplace_scratch_len()],
        |scratch, row| fft.process_with_scratch(row, scratch),
    );
}

/// `src` (rows x cols) transposed, in 32 x 32 tiles.
fn transpose(src: &[C32], rows: usize, cols: usize) -> Vec<C32> {
    const T: usize = 32;
    let mut dst = vec![C32::default(); src.len()];
    dst.par_chunks_mut(rows * T)
        .enumerate()
        .for_each(|(bx, band)| {
            let x0 = bx * T;
            let bw = band.len() / rows;
            for y0 in (0..rows).step_by(T) {
                for x in 0..bw {
                    for y in y0..(y0 + T).min(rows) {
                        band[x * rows + y] = src[y * cols + x0 + x];
                    }
                }
            }
        });
    dst
}

/// The 2-D DFT of the windowed h x w plane zero-padded to m x n, as its n / 2 + 1 columns
/// (a real plane's spectrum holds the rest as conjugates), stored column after column.
fn forward(img: &[f32], win: &[f32], (h, w): (usize, usize), (m, n): (usize, usize)) -> Vec<C32> {
    let k = n / 2 + 1;
    let r2c = real_planner().plan_fft_forward(n);
    let mut spec = vec![C32::default(); m * k];
    spec.par_chunks_mut(k).take(h).enumerate().for_each_init(
        || (r2c.make_input_vec(), r2c.make_scratch_vec()),
        |(input, scratch), (y, out)| {
            let (src, wv) = (&img[y * w..][..w], &win[y * w..][..w]);
            for (d, (&p, &q)) in input.iter_mut().zip(src.iter().zip(wv)) {
                *d = p * q;
            }
            input[w..].fill(0.0);
            // Fails only on buffer lengths, which make_*_vec sets.
            let _ = r2c.process_with_scratch(input, out, scratch);
        },
    );
    let mut cols = transpose(&spec, m, k);
    fft_rows(&mut cols, m, &plan(m, false));
    cols
}

/// The real m x n inverse DFT, unscaled, of n / 2 + 1 spectrum columns stored column after column.
fn inverse(mut cols: Vec<C32>, (m, n): (usize, usize)) -> Vec<f32> {
    let k = n / 2 + 1;
    fft_rows(&mut cols, m, &plan(m, true));
    let mut spec = transpose(&cols, k, m);
    let c2r = real_planner().plan_fft_inverse(n);
    let mut out = vec![0f32; m * n];
    out.par_chunks_mut(n)
        .zip(spec.par_chunks_mut(k))
        .for_each_init(
            || c2r.make_scratch_vec(),
            |scratch, (o, s)| {
                // Rounding leaves the DC and Nyquist bins a trace of imaginary part; theirs is 0.
                s[0].im = 0.0;
                if n % 2 == 0 {
                    s[k - 1].im = 0.0;
                }
                let _ = c2r.process_with_scratch(s, o, scratch);
            },
        );
    out
}

/// `cv2.phaseCorrelate(a, b, window)` of two h x w float32 planes with the Hanning window:
/// the shift of `b` against `a` as (dx, dy), and the peak response. cv2's is half a pixel off
/// along an axis whose padded size is odd.
pub fn phase_correlate(a: &[f32], b: &[f32], h: usize, w: usize) -> (f64, f64, f64) {
    let win = hanning_window(h, w);
    let (m, n) = (optimal_dft_size(h), optimal_dft_size(w));
    let (mut fa, fb) = rayon::join(
        || forward(a, &win, (h, w), (m, n)),
        || forward(b, &win, (h, w), (m, n)),
    );
    fa.par_chunks_mut(m)
        .zip(fb.par_chunks(m))
        .for_each(|(p, q)| {
            for (p, q) in p.iter_mut().zip(q) {
                // In f64: at 16-bit scale |v|^2 of the DC bin passes f32::MAX.
                let v = *p * q.conj();
                let (re, im) = (v.re as f64, v.im as f64);
                let sq = re * re + im * im;
                let k = sq.sqrt() / (sq + f32::EPSILON as f64);
                *p = C32::new((re * k) as f32, (im * k) as f32);
            }
        });
    let corr = inverse(fa, (m, n));

    // fftShift rolls by (n / 2, m / 2). cv2 then measures from (n / 2.0, m / 2.0), half a pixel
    // off on an odd padded size; the roll's own origin is the true zero shift.
    let (xm, ym) = (n / 2, m / 2);
    let mut c = vec![0f64; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(y, row)| {
        let src = &corr[((y + m - ym) % m) * n..][..n];
        let (head, tail) = row.split_at_mut(xm);
        for (d, &v) in head.iter_mut().zip(&src[n - xm..]) {
            *d = v as f64;
        }
        for (d, &v) in tail.iter_mut().zip(src) {
            *d = v as f64;
        }
    });

    let peak = c
        .iter()
        .enumerate()
        .fold(0, |best, (i, &v)| if v > c[best] { i } else { best });
    let (py, px) = ((peak / n) as i64, (peak % n) as i64);
    let (y0, y1) = (
        (py - 2).max(0) as usize,
        (py + 2).min(m as i64 - 1) as usize,
    );
    let (x0, x1) = (
        (px - 2).max(0) as usize,
        (px + 2).min(n as i64 - 1) as usize,
    );
    let (mut cx, mut cy, mut sum) = (0f64, 0f64, 0f64);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let v = c[y * n + x];
            cx += x as f64 * v;
            cy += y as f64 * v;
            sum += v;
        }
    }
    let response = sum / (m * n) as f64;
    let sum = sum + f64::EPSILON;
    (xm as f64 - cx / sum, ym as f64 - cy / sum, response)
}

/// The frequencies `window_shifts` reads, in cycles per pixel. Lower ones hold the picture, with the
/// color fringes of the lens that took it. In higher ones a demosaiced channel is interpolated.
const GRAIN_BAND: (f64, f64) = (0.08, 0.3);
/// `window_shifts` looks for the peak this far from the given corner: a window's size over this.
const SEARCH: usize = 10;
const NEWTON_STEPS: usize = 5;
/// A window whose logarithms stay this close to their mean is flat. `resize_area` leaves such a ripple
/// on clipped light, alike in every exposure.
const FLAT: f32 = 1e-3;

/// Per window of `n` x `n` pixels (`n` a power of two), the shift (dx, dy) of `b` against `a` and the share
/// of the grain band's phase that agrees with it: 0 in a flat window, or with no peak in reach. A row of
/// `corners` is a window's (y, x) in `a`, then where to look for it in `b`. The logarithm evens out the
/// grain of thin and dense film, and `floor` keeps it finite.
pub fn window_shifts(
    (a, b): (&[f32], &[f32]),
    w: usize,
    n: usize,
    corners: &[[usize; 4]],
    floor: f32,
) -> Vec<[f64; 3]> {
    let k = n / 2 + 1;
    let win = {
        let mut v = hanning_window(n, n);
        v.iter_mut().for_each(|v| *v *= *v);
        v
    };
    let freq: Vec<f64> = (0..n)
        .map(|i| if i < k { i as f64 } else { i as f64 - n as f64 } / n as f64)
        .collect();
    // Column after column, as `forward` stores the spectrum. A column inside the half spectrum
    // stands for its conjugate too.
    let mut bins = Vec::new();
    for x in 0..k {
        for y in 0..n {
            let f = (freq[x] * freq[x] + freq[y] * freq[y]).sqrt();
            if f >= GRAIN_BAND.0 && f <= GRAIN_BAND.1 {
                bins.push((x, y, if x == 0 { 1.0 } else { 2.0 }));
            }
        }
    }
    let total: f64 = bins.iter().map(|b| b.2).sum();
    let window = |p: &[f32], y0: usize, x0: usize| {
        let mut v = Vec::with_capacity(n * n);
        for y in y0..y0 + n {
            v.extend(
                p[y * w + x0..][..n]
                    .iter()
                    .map(|&q| log10f(q.max(0.0) + floor)),
            );
        }
        let mean = (v.iter().map(|&q| q as f64).sum::<f64>() / v.len() as f64) as f32;
        v.iter_mut().for_each(|q| *q -= mean);
        let flat = v.iter().all(|q| q.abs() < FLAT);
        (!flat).then(|| forward(&v, &win, (n, n), (n, n)))
    };
    corners
        .par_iter()
        .map(|&[ya, xa, yb, xb]| {
            let (Some(fa), Some(fb)) = (window(a, ya, xa), window(b, yb, xb)) else {
                return [0.0; 3];
            };
            // The unit phases of the band, zero elsewhere.
            let mut cross = vec![C32::default(); fa.len()];
            for &(x, y, _) in &bins {
                let v = fa[x * n + y] * fb[x * n + y].conj();
                let (re, im) = (v.re as f64, v.im as f64);
                let size = (re * re + im * im).sqrt();
                if size > 0.0 {
                    cross[x * n + y] = C32::new((re / size) as f32, (im / size) as f32);
                }
            }
            let corr = inverse(cross.clone(), (n, n));
            let wrap = |d: isize| d.rem_euclid(n as isize) as usize;
            let reach = (n / SEARCH) as isize;
            let (mut best, mut peak) = ((0, 0), f32::MIN);
            for dy in -reach - 1..=reach + 1 {
                for dx in -reach - 1..=reach + 1 {
                    let v = corr[wrap(-dy) * n + wrap(-dx)];
                    if v > peak {
                        (best, peak) = ((dy, dx), v);
                    }
                }
            }
            if best.0.abs() > reach || best.1.abs() > reach {
                return [0.0; 3];
            }
            let tau = 2.0 * std::f64::consts::PI;
            let (mut dy, mut dx) = (best.0 as f64, best.1 as f64);
            let mut strength = 0.0;
            for step in 0..=NEWTON_STEPS {
                let turn = |d: f64| -> Vec<(f64, f64)> {
                    freq.iter()
                        .map(|f| {
                            let t = -tau * f * d;
                            (libm::cos(t), libm::sin(t))
                        })
                        .collect()
                };
                let (tx, ty) = (turn(dx), turn(dy));
                let (mut sum, mut gx, mut gy) = (0.0, 0.0, 0.0);
                let (mut hxx, mut hxy, mut hyy) = (0.0, 0.0, 0.0);
                for &(x, y, weight) in &bins {
                    let q = cross[x * n + y];
                    let (qr, qi) = (q.re as f64 * weight, q.im as f64 * weight);
                    let ((cx, sx), (cy, sy)) = (tx[x], ty[y]);
                    let (c, s) = (cx * cy - sx * sy, cx * sy + sx * cy);
                    let (re, im) = (qr * c - qi * s, qr * s + qi * c);
                    let (fx, fy) = (tau * freq[x], tau * freq[y]);
                    sum += re;
                    gx += im * fx;
                    gy += im * fy;
                    hxx += re * fx * fx;
                    hxy += re * fx * fy;
                    hyy += re * fy * fy;
                }
                strength = sum / total;
                let det = hxx * hyy - hxy * hxy;
                if step == NEWTON_STEPS || hxx <= 0.0 || det <= 0.0 {
                    break;
                }
                dx += ((hyy * gx - hxy * gy) / det).clamp(-0.5, 0.5);
                dy += ((hxx * gy - hxy * gx) / det).clamp(-0.5, 0.5);
            }
            [
                dx + xb as f64 - xa as f64,
                dy + yb as f64 - ya as f64,
                strength.max(0.0),
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn optimal_sizes() {
        assert_eq!(optimal_dft_size(1024), 1024);
        assert_eq!(optimal_dft_size(1025), 1080);
        assert_eq!(optimal_dft_size(7), 8);
        assert_eq!(optimal_dft_size(361), 375);
    }

    /// Smooth noise read at a shift, so that the shift is exact between pixels too.
    fn waves(h: usize, w: usize, dx: f64, dy: f64) -> Vec<f32> {
        let mut out = vec![0f32; h * w];
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64
        };
        let waves: Vec<[f64; 3]> = (0..120)
            .map(|_| [next() * 0.5 - 0.25, next() * 0.25, next() * TAU])
            .collect();
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f64 - dx, y as f64 - dy);
                out[y * w + x] = waves
                    .iter()
                    .map(|[fx, fy, p]| (TAU * (fx * u + fy * v) + p).cos())
                    .sum::<f64>() as f32
                    * 0.002
                    + 0.4;
            }
        }
        out
    }

    #[test]
    fn window_shifts_reads_between_pixels() {
        let (h, w) = (160, 170);
        let a = waves(h, w, 0.0, 0.0);
        for (dx, dy, y, x) in [(0.37, -1.62, 16, 20), (-9.25, 7.5, 24, 11)] {
            let b = waves(h, w, dx, dy);
            let got = window_shifts((&a, &b), w, 128, &[[16, 20, y, x]], 1e-3);
            let [gx, gy, strength] = got[0];
            assert!(
                (gx - dx).abs() < 0.02 && (gy - dy).abs() < 0.02 && strength > 0.5,
                "{gx} {gy} {strength}"
            );
        }
    }

    #[test]
    fn window_shifts_is_silent_past_its_range() {
        let (h, w) = (160, 170);
        let (a, b) = (waves(h, w, 0.0, 0.0), waves(h, w, 20.0, 0.0));
        let got = window_shifts((&a, &b), w, 128, &[[16, 20, 16, 20]], 1e-3);
        assert!(got[0][2] < 0.2, "{:?}", got[0]);
        let flat = vec![0.5f32; h * w];
        let got = window_shifts((&flat, &flat), w, 128, &[[16, 20, 16, 20]], 1e-3);
        assert_eq!(got[0], [0.0; 3]);
    }

    #[test]
    fn finds_an_integer_shift() {
        let (h, w) = (64, 80);
        let mut seed = 12345u64;
        let mut noise = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let field: Vec<f32> = (0..(h + 8) * (w + 8)).map(|_| noise()).collect();
        let at = |x: usize, y: usize| field[y * (w + 8) + x];
        let a: Vec<f32> = (0..h * w).map(|i| at(i % w + 4, i / w + 4)).collect();
        let b: Vec<f32> = (0..h * w).map(|i| at(i % w + 1, i / w + 6)).collect();
        let (dx, dy, _) = phase_correlate(&a, &b, h, w);
        assert!(
            (dx - 3.0).abs() < 0.1 && (dy + 2.0).abs() < 0.1,
            "{dx} {dy}"
        );
    }
}
