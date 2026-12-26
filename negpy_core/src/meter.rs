//! The textured-cell meters of negpy/features/exposure/normalization.py: anchor, textural
//! range, shadow reach and highlight hold, read off the block-median grid.

use crate::stats::{np_median, np_percentiles, np_percentiles_f64, np_quantile, pairwise_sum_f32};
use rayon::prelude::*;

const LUMA_R: f32 = 0.2974;
const LUMA_G: f32 = 0.6273;
const LUMA_B: f32 = 0.0753;

/// One channel of `(grid - floor) / span`. A float64 operand (a NumPy float64 scalar) makes
/// NumPy compute that step in float64; a Python float joins the float32 math (NEP 50).
#[derive(Clone, Copy)]
pub struct ChannelNorm {
    pub floor: f64,
    pub floor_wide: bool,
    pub span: f64,
    pub span_wide: bool,
}

impl ChannelNorm {
    fn apply(&self, g: f32) -> f32 {
        if self.floor_wide || self.span_wide {
            let d = if self.floor_wide {
                g as f64 - self.floor
            } else {
                (g - self.floor as f32) as f64
            };
            (d / self.span) as f32
        } else {
            (g - self.floor as f32) / self.span as f32
        }
    }
}

/// The float32 luma of an HxWx3 grid, each channel normalized first when `norm` is given.
pub fn luma(grid: &[f32], norm: Option<&[ChannelNorm; 3]>) -> Vec<f32> {
    let px = grid.as_chunks::<3>().0;
    let mut out = vec![0f32; px.len()];
    let sum = |[r, g, b]: [f32; 3]| LUMA_R * r + LUMA_G * g + LUMA_B * b;
    match norm.copied() {
        Some(n) => crate::par_zip(&mut out, px, move |d, p| {
            *d = sum([n[0].apply(p[0]), n[1].apply(p[1]), n[2].apply(p[2])]);
        }),
        None => crate::par_zip(&mut out, px, move |d, p| *d = sum(*p)),
    }
    out
}

/// The activity gate: sectors of 2x2 blocks of `block` x `block` cells vote when their four
/// block means span more than `gate`.
#[derive(Clone, Copy)]
pub struct Activity {
    pub block: usize,
    pub gate: f32,
    pub min_fraction: f64,
}

/// `_textured_cells(lum)` of an HxW luma plane: the cells of the voting sectors in row order,
/// or every cell when fewer than `min_fraction` of the sectors vote.
pub fn textured_cells(lum: Vec<f32>, h: usize, w: usize, a: Activity) -> Vec<f32> {
    let b = a.block;
    let (hs, ws) = ((h / (2 * b)) * 2 * b, (w / (2 * b)) * 2 * b);
    if hs == 0 || ws == 0 {
        return lum;
    }
    let (bh, bw) = (hs / b, ws / b);
    // NumPy's block mean: each row of the block summed pairwise, the rows added in order.
    let mut means = vec![0f32; bh * bw];
    means.par_chunks_mut(bw).enumerate().for_each(|(by, row)| {
        for (bx, m) in row.iter_mut().enumerate() {
            let mut sum = 0f32;
            for y in by * b..(by + 1) * b {
                sum += pairwise_sum_f32(&lum[y * w + bx * b..y * w + (bx + 1) * b]);
            }
            *m = sum / (b * b) as f32;
        }
    });
    let (sh, sw) = (bh / 2, bw / 2);
    let active: Vec<bool> = (0..sh * sw)
        .map(|i| {
            let (sy, sx) = (i / sw, i % sw);
            let quad = [
                means[2 * sy * bw + 2 * sx],
                means[2 * sy * bw + 2 * sx + 1],
                means[(2 * sy + 1) * bw + 2 * sx],
                means[(2 * sy + 1) * bw + 2 * sx + 1],
            ];
            let (lo, hi) = quad
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &v| {
                    (np_min(l, v), np_max(h, v))
                });
            hi - lo > a.gate
        })
        .collect();
    let voting = active.iter().filter(|&&v| v).count();
    if (voting as f64 / active.len() as f64) < a.min_fraction {
        return lum;
    }
    let mut out = Vec::with_capacity(voting * 4 * b * b);
    for y in 0..hs {
        let row = &active[y / (2 * b) * sw..][..sw];
        for (sx, _) in row.iter().enumerate().filter(|&(_, &votes)| votes) {
            out.extend_from_slice(&lum[y * w + sx * 2 * b..][..2 * b]);
        }
    }
    out
}

/// np.min / np.max with NaN propagation.
fn np_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.min(b)
    }
}

fn np_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// `np.percentile(lum, q)` for a Python float q: float32 interpolation.
pub fn percentile(lum: &[f32], q: f64) -> f32 {
    np_percentiles(lum, &[q]).map_or(f32::NAN, |p| p[0])
}

/// The anchor meter's measurement: the mean of the cells inside the `clip` percentile trim
/// (float32) averaged with the trim's midpoint.
pub fn anchor_measure(lum: &[f32], clip: f64) -> f64 {
    let p = np_percentiles_f64(lum, &[clip, 100.0 - clip]);
    let (lo, hi) = (p[0], p[1]);
    let inner: Vec<f32> = lum
        .iter()
        .copied()
        .filter(|&v| v as f64 >= lo && v as f64 <= hi)
        .collect();
    let mean = pairwise_sum_f32(&inner) / inner.len() as f32;
    0.5 * (mean as f64 + 0.5 * (lo + hi))
}

/// The textural range: the spread between the `clip` and `100 - clip` percentiles.
pub fn textural_range(lum: &[f32], clip: f64) -> f64 {
    let p = np_percentiles_f64(lum, &[clip, 100.0 - clip]);
    (p[1] - p[0]).abs()
}

/// The constants of `measure_neutral_axis_from_log`. Bands and subject sectors compare in
/// float32, as NumPy compares a float32 array with a Python float.
pub struct NeutralConsts {
    pub quantile: f64,
    pub cap: f64,
    pub first_pass_cap: f64,
    pub min_pixels: usize,
    pub highlight: (f32, f32),
    pub mid: (f32, f32),
    pub shadow: (f32, f32),
    /// Foliage and sky: (chroma floor, hue low, hue high) in degrees.
    pub subjects: [(f32, f32, f32); 2],
    pub n0: f64,
    /// (dead zone, scale) of the mid/shadow agreement and of the offset width.
    pub agreement: (f64, f64),
    pub width: (f64, f64),
}

pub type Refs = [f64; 3];

pub struct NeutralAxis {
    pub mid: Refs,
    pub shadow: Refs,
    pub highlight: Option<Refs>,
    pub confidence: f64,
}

struct BandRefs {
    refs: Refs,
    chroma: f64,
    size: usize,
    width: f64,
}

/// `_rms_chroma` of one normalized triplet, in float32.
fn rms_chroma(n: [f32; 3]) -> f32 {
    let [r, g, b] = n;
    ((((r - g) * (r - g) + (g - b) * (g - b)) + (r - b) * (r - b)) / 3.0).sqrt()
}

/// Foliage and sky: the cells whose hue and chroma lie in one of two sectors.
struct Subjects {
    sectors: [(f32, f32, f32); 2],
    /// The unit vectors along each sector's two edges; `None` where cross products can't tell.
    edges: Option<[[f64; 4]; 2]>,
}

impl Subjects {
    fn new(sectors: [(f32, f32, f32); 2]) -> Self {
        let plain = |&(_, lo, hi): &(f32, f32, f32)| {
            lo >= -179.0 && hi <= 179.0 && hi - lo > 1.0 && hi - lo < 179.0
        };
        let edges = sectors.iter().all(plain).then(|| {
            sectors.map(|(_, lo, hi)| {
                let (lo, hi) = ((lo as f64).to_radians(), (hi as f64).to_radians());
                [libm::cos(lo), libm::sin(lo), libm::cos(hi), libm::sin(hi)]
            })
        });
        Self { sectors, edges }
    }

    #[inline(always)]
    fn holds(&self, n: [f32; 3]) -> bool {
        let (dr, db) = (n[0] - n[1], n[2] - n[1]);
        let (t, s) = ((dr + db) / 2.0, (dr - db) / 2.0);
        // np.hypot of float32 rounds the exact hypotenuse once.
        let (x, y) = (t as f64, -s as f64);
        let long = (x * x + y * y).sqrt();
        let chroma = long as f32;
        let Some(edges) = &self.edges else {
            return self.by_angle(chroma, s, t);
        };
        // Clear of the sector's edges the cross products give the side without the angle.
        let near = 1e-4 * long;
        let (mut hit, mut close) = (false, false);
        for ((c, _, _), [lx, ly, hx, hy]) in self.sectors.iter().zip(edges) {
            let (past_lo, before_hi) = (lx * y - ly * x, x * hy - y * hx);
            hit |= (chroma > *c) & (past_lo > 0.0) & (before_hi > 0.0);
            close |= (chroma > *c) & ((past_lo.abs() <= near) | (before_hi.abs() <= near));
        }
        if close {
            return self.by_angle(chroma, s, t);
        }
        hit
    }

    #[cold]
    fn by_angle(&self, chroma: f32, s: f32, t: f32) -> bool {
        let hue = crate::mathf::atan2f(-s, t) * (180.0f32 / std::f32::consts::PI);
        self.sectors
            .iter()
            .any(|&(c, lo, hi)| chroma > c && hue > lo && hue < hi)
    }
}

/// The items `keep` accepts, in order, without a branch per item.
fn compact<T: Copy + Default>(items: &[T], keep: impl Fn(usize) -> bool) -> Vec<T> {
    let mut out = vec![T::default(); items.len() + 1];
    let mut n = 0;
    for (i, &v) in items.iter().enumerate() {
        out[n] = v;
        n += keep(i) as usize;
    }
    out.truncate(n);
    out
}

/// The cells whose luma lies in each band, in order.
fn band_cells(lum: &[f32], bands: [(f32, f32); 3]) -> [Vec<u32>; 3] {
    const CHUNK: usize = 1 << 15;
    let parts: Vec<[Vec<u32>; 3]> = lum
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(k, part)| {
            let mut out = [(); 3].map(|_| vec![0u32; part.len() + 1]);
            let mut n = [0usize; 3];
            for (i, &v) in part.iter().enumerate() {
                for ((out, n), (lo, hi)) in out.iter_mut().zip(&mut n).zip(bands) {
                    out[*n] = (k * CHUNK + i) as u32;
                    *n += ((v >= lo) & (v <= hi)) as usize;
                }
            }
            for (out, n) in out.iter_mut().zip(n) {
                out.truncate(n);
            }
            out
        })
        .collect();
    std::array::from_fn(|b| parts.iter().flat_map(|p| &p[b]).copied().collect())
}

/// `measure_neutral_axis_from_log` over a block-median grid (HxWx3 raw log), after its crop.
/// `floors32`/`ceils32` are the bounds as `normalize_log_image` reads them, `floors`/`ceils`
/// as Python floats.
pub fn neutral_axis(
    grid: &[f32],
    (floors32, ceils32): ([f32; 3], [f32; 3]),
    (floors, ceils): (Refs, Refs),
    exclude_subjects: bool,
    c: &NeutralConsts,
) -> Option<NeutralAxis> {
    let mut norm = vec![0f32; grid.len()];
    crate::analysis::normalize_log_image(grid, floors32, ceils32, &mut norm);
    let (norm, log) = (norm.as_chunks::<3>().0, grid.as_chunks::<3>().0);
    let subjects = Subjects::new(c.subjects);
    // NaN keeps a subject's cell out of every band.
    let mut lum = vec![0f32; norm.len()];
    crate::par_zip(&mut lum, norm, move |out, n| {
        *out = if exclude_subjects && subjects.holds(*n) {
            f32::NAN
        } else {
            LUMA_R * n[0] + LUMA_G * n[1] + LUMA_B * n[2]
        };
    });
    let [mid_cells, shadow_cells, highlight_cells] =
        band_cells(&lum, [c.mid, c.shadow, c.highlight]);

    let band_refs = |band: &[u32],
                     chroma_of: &(dyn Fn([f32; 3]) -> f32 + Sync),
                     cap: f64,
                     with_width: bool|
     -> Option<BandRefs> {
        if band.len() < c.min_pixels {
            return None;
        }
        let chroma: Vec<f32> = band.iter().map(|&i| chroma_of(norm[i as usize])).collect();
        let thr = np_quantile(&chroma, c.quantile)?;
        let idx = compact(band, |k| chroma[k] <= thr);
        let near_neutral = if idx.is_empty() {
            cap
        } else {
            np_median(&mut compact(&chroma, |k| chroma[k] <= thr)) as f64
        };
        if idx.len() < c.min_pixels || near_neutral > cap {
            return None;
        }
        // The median offset from green in the log grid, and the offset's spread in the normalized one.
        let median_of = |f: &(dyn Fn(&[f32; 3]) -> f32 + Sync)| {
            np_median(&mut idx.iter().map(|&i| f(&log[i as usize])).collect::<Vec<_>>()) as f64
        };
        let width_of = |ch: usize| {
            if !with_width {
                return 0.0;
            }
            let off: Vec<f32> = idx
                .iter()
                .map(|&i| norm[i as usize][ch] - norm[i as usize][1])
                .collect();
            let p = np_percentiles_f64(&off, &[10.0, 90.0]);
            p[1] - p[0]
        };
        let side = |ch: usize| rayon::join(|| median_of(&|v| v[ch] - v[1]), || width_of(ch));
        let (green, ((red, w0), (blue, w2))) = rayon::join(
            || median_of(&|v| v[1]),
            || rayon::join(|| side(0), || side(2)),
        );
        Some(BandRefs {
            refs: [green + red, green, green + blue],
            chroma: near_neutral,
            size: idx.len(),
            // np.max propagates NaN.
            width: if w0.is_nan() || w2.is_nan() {
                f64::NAN
            } else {
                w0.max(w2)
            },
        })
    };
    let norm_ref = |refs: Refs| -> Refs {
        std::array::from_fn(|ch| {
            let mut denom = ceils[ch] - floors[ch];
            if denom.abs() < 1e-6 {
                denom = if denom >= 0.0 { 1e-6 } else { -1e-6 };
            }
            (refs[ch] - floors[ch]) / denom
        })
    };

    let (mid1, sh1) = rayon::join(
        || band_refs(&mid_cells, &rms_chroma, c.first_pass_cap, false),
        || band_refs(&shadow_cells, &rms_chroma, c.first_pass_cap, false),
    );
    let (mid1, sh1) = (mid1?, sh1?);
    let (nm, ns) = (norm_ref(mid1.refs), norm_ref(sh1.refs));
    let mut gain = [(1.0f32, 0.0f32); 3];
    for ch in [0, 2] {
        let du = nm[ch] - ns[ch];
        let (a, b) = if du.abs() < 1e-6 {
            (1.0, nm[1] - nm[ch])
        } else {
            let a = (nm[1] - ns[1]) / du;
            (a, nm[1] - a * nm[ch])
        };
        gain[ch] = (a as f32, b as f32);
    }
    let regraded = |n: [f32; 3]| {
        rms_chroma([
            gain[0].0 * n[0] + gain[0].1,
            n[1],
            gain[2].0 * n[2] + gain[2].1,
        ])
    };
    let (mid, (shadow, highlight)) = rayon::join(
        || band_refs(&mid_cells, &regraded, c.cap, true),
        || {
            rayon::join(
                || band_refs(&shadow_cells, &regraded, c.cap, true),
                || band_refs(&highlight_cells, &regraded, c.cap, true),
            )
        },
    );
    let (mid, shadow) = (mid?, shadow?);

    let tight = (1.0 - mid.chroma.max(shadow.chroma) / c.cap).clamp(0.0, 1.0);
    let size_term = mid.size as f64 / (mid.size as f64 + c.n0);
    let (dm, ds) = (norm_ref(mid.refs), norm_ref(shadow.refs));
    let spread = [0, 2]
        .map(|ch| ((dm[ch] - dm[1]) - (ds[ch] - ds[1])).abs())
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let agree = 1.0 - ((spread - c.agreement.0).max(0.0) / c.agreement.1).min(1.0);
    let width = mid.width.max(shadow.width);
    let single = 1.0 - ((width - c.width.0).max(0.0) / c.width.1).min(1.0);
    Some(NeutralAxis {
        mid: mid.refs,
        shadow: shadow.refs,
        highlight: highlight.map(|h| h.refs),
        confidence: (tight * size_term * agree * single).clamp(0.0, 1.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The angle alone.
    fn by_angle(s: &Subjects, n: [f32; 3]) -> bool {
        let (dr, db) = (n[0] - n[1], n[2] - n[1]);
        let (t, d) = ((dr + db) / 2.0, (dr - db) / 2.0);
        let chroma = ((t as f64).powi(2) + (d as f64).powi(2)).sqrt() as f32;
        s.by_angle(chroma, d, t)
    }

    #[test]
    fn subjects_are_told_without_the_angle() {
        let film = Subjects::new([(0.03, -25.0, 80.0), (0.06, -150.0, -60.0)]);
        assert!(film.edges.is_some());
        // Too wide, too narrow, or across the half turn: the angle decides every cell.
        let [wide, narrow, across] = [(-100.0, 100.0), (10.0, 10.5), (170.0, 190.0)]
            .map(|(lo, hi)| Subjects::new([(0.03, lo, hi), (0.06, 10.0, 80.0)]));
        let mut held = 0;
        for subjects in [&film, &wide, &narrow, &across] {
            assert!(subjects.edges.is_none() || std::ptr::eq(subjects, &film));
            // Every direction, and close steps over each edge of a sector.
            let sweep = (0..36_000).map(|i| i as f64 * 0.01 - 180.0);
            let edges = subjects.sectors.iter().flat_map(|s| [s.1, s.2]);
            let close = edges.flat_map(|e| (-3000..3000).map(move |i| e as f64 + i as f64 * 4e-6));
            for hue in sweep.chain(close) {
                for chroma in [0.0, 0.02, 0.0300001, 0.05, 0.0600001, 0.4, 7.0] {
                    let (sin, cos) = hue.to_radians().sin_cos();
                    let (t, s) = (chroma * cos, -chroma * sin);
                    let n = [(0.5 + t + s) as f32, 0.5, (0.5 + t - s) as f32];
                    assert_eq!(subjects.holds(n), by_angle(subjects, n), "{hue} {chroma}");
                    held += subjects.holds(n) as usize;
                }
            }
            assert!(!subjects.holds([f32::NAN, 0.5, 0.2]) && !subjects.holds([0.5; 3]));
        }
        assert!(held > 10_000);
    }

    #[test]
    fn band_cells_keep_their_order() {
        let lum: Vec<f32> = (0..70_000).map(|i| (i % 101) as f32 / 100.0).collect();
        let bands = [(0.4, 0.6), (0.6, 0.9), (2.0, 3.0)];
        let got = band_cells(&lum, bands);
        for (cells, (lo, hi)) in got.iter().zip(bands) {
            let want: Vec<u32> = (0..lum.len() as u32)
                .filter(|&i| (lo..=hi).contains(&lum[i as usize]))
                .collect();
            assert_eq!(cells, &want);
        }
        assert!(band_cells(&[], bands).iter().all(Vec::is_empty));
    }
}
