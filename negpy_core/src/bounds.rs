//! The density bounds sampling of negpy/features/exposure/normalization.py.

use rayon::prelude::*;

use crate::meter::{hue, offsets_from_green};
use crate::stats::np_percentiles_f64;

const LUMA_R: f64 = 0.2974;
const LUMA_G: f64 = 0.6273;
const LUMA_B: f64 = 0.0753;
const EPSILON: f64 = 1e-6;

/// `np.percentile(grid[:, :, ch], qs)` for each channel of an HxWx3 float32 grid, with float64
/// interpolation (an `np.float64` or sequence q).
pub fn channel_percentiles(grid: &[f32], qs: &[f64]) -> [Vec<f64>; 3] {
    std::array::from_fn(|ch| {
        let plane: Vec<f32> = grid.iter().skip(ch).step_by(3).copied().collect();
        np_percentiles_f64(&plane, qs)
    })
}

/// NumPy's linear quantile of float64 values at a virtual index of `(n - 1) * q`, the far half
/// counted back from the upper sample; NaN when any value is NaN. Reorders `values`.
fn quantile_at(values: &mut [f64], virtual_index: f64) -> f64 {
    let n = values.len();
    if n == 0 || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let lo = (virtual_index.floor().max(0.0) as usize).min(n - 1);
    let t = virtual_index - lo as f64;
    let a = *values.select_nth_unstable_by(lo, f64::total_cmp).1;
    let b = if lo + 1 < n {
        values[lo + 1..]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    } else {
        a
    };
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

fn np_quantile(values: &mut [f64], q: f64) -> f64 {
    let n = values.len();
    quantile_at(values, n.saturating_sub(1) as f64 * q)
}

fn np_percentile(values: &mut [f64], q: f64) -> f64 {
    let n = values.len();
    quantile_at(values, n.saturating_sub(1) as f64 * (q / 100.0))
}

/// `np.median` of float64 values: the middle one, or the mean of the two middle ones.
fn np_median(values: &mut [f64]) -> f64 {
    let n = values.len();
    if n == 0 || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let hi = *values.select_nth_unstable_by(n / 2, f64::total_cmp).1;
    if n % 2 == 1 {
        return hi;
    }
    let lo = values[..n / 2]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    (lo + hi) / 2.0
}

/// `_rms_chroma` of one triplet.
fn rms_chroma([r, g, b]: [f64; 3]) -> f64 {
    (((r - g) * (r - g) + (g - b) * (g - b) + (r - b) * (r - b)) / 3.0).sqrt()
}

/// What marks a clear sky, and the whites that replace its haze. A `Ramp` runs from none to all, so
/// the rule fades in rather than switches on.
#[derive(Clone, Copy)]
pub struct ClearSky {
    /// Texture blocks along the grid's long edge, and the log density the blocks around a cell span.
    pub texture: (f64, Ramp),
    /// Chroma of a sky cell, its hue range, and the share of the grid the sky covers.
    pub sky: (Ramp, (f32, f32), Ramp),
    /// Chroma where a textured cell stops counting, and the share that counts: of the band, and of
    /// its textured cells.
    pub white: (f64, Ramp, Ramp),
    /// Hue of the haze against the textured white: into and out of the range daylight explains.
    pub shift_hue: (Ramp, Ramp),
}

pub type Ramp = (f64, f64);

fn ramp(v: f64, (none, all): Ramp) -> f64 {
    if v <= none {
        0.0
    } else if v >= all {
        1.0
    } else {
        (v - none) / (all - none)
    }
}

/// The constants of the same-pixel color pass.
#[derive(Clone, Copy)]
pub struct ColorPass {
    pub chroma_quantile: f64,
    pub chroma_cap: f64,
    pub first_pass_cap: f64,
    pub min_pixels: usize,
    pub band_width: f64,
    pub sky: ClearSky,
}

/// Per-channel medians of the lowest-chroma rows of `d` (offsets from the base), chroma read with
/// `spans` as each channel's span and once more with the first medians. None when that set is too
/// small or too chromatic.
fn near_neutral_median(d: &[[f64; 3]], spans: [f64; 3], c: &ColorPass) -> Option<[f64; 3]> {
    if d.len() < c.min_pixels {
        return None;
    }
    // The lowest-chroma quantile, chroma read with `gamma` as each channel's span: the selected
    // rows and their median chroma.
    let select = |gamma: [f64; 3]| -> Option<(Vec<usize>, f64)> {
        let g = gamma.map(|v| if v.abs() < EPSILON { EPSILON } else { v });
        let chroma: Vec<f64> = d
            .iter()
            .map(|p| rms_chroma(std::array::from_fn(|ch| p[ch] / g[ch])))
            .collect();
        let thr = np_quantile(&mut chroma.clone(), c.chroma_quantile);
        let sel: Vec<usize> = (0..chroma.len()).filter(|&i| chroma[i] <= thr).collect();
        if sel.len() < c.min_pixels {
            return None;
        }
        let mut picked: Vec<f64> = sel.iter().map(|&i| chroma[i]).collect();
        Some((sel, np_median(&mut picked)))
    };
    let column_medians = |rows: &[usize]| -> [f64; 3] {
        std::array::from_fn(|ch| np_median(&mut rows.iter().map(|&i| d[i][ch]).collect::<Vec<_>>()))
    };

    let (first, first_chroma) = select(spans)?;
    // A loose first cap: pass 2 would self-normalize a homogeneous colored cluster to zero
    // chroma and read it as neutral.
    if first_chroma > c.first_pass_cap {
        return None;
    }
    let provisional = column_medians(&first);
    if provisional.iter().any(|v| v.abs() < EPSILON) {
        return None;
    }
    let (second, second_chroma) = select(provisional)?;
    if second_chroma > c.chroma_cap {
        return None;
    }
    Some(column_medians(&second))
}

/// `_same_pixel_color_floor_refs`: the dense-end color refs from the luma band's lowest-chroma
/// pixels, or None when that set is too small or too chromatic. `neutral_floors` are the luma
/// floors at no clip, so the clip does not change what counts as neutral under a clear sky.
#[allow(clippy::too_many_arguments)]
pub fn same_pixel_color_floor_refs(
    grid: &[f32],
    (h, w): (usize, usize),
    luma_floors: [f64; 3],
    luma_ceils: [f64; 3],
    neutral_floors: [f64; 3],
    base: [f64; 3],
    color_clip: f64,
    c: ColorPass,
) -> Option<[f64; 3]> {
    let flat: Vec<[f64; 3]> = grid
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| p.map(|v| v as f64))
        .collect();
    let denom: [f64; 3] = std::array::from_fn(|ch| {
        let d = luma_ceils[ch] - luma_floors[ch];
        if d.abs() < EPSILON {
            if d >= 0.0 { EPSILON } else { -EPSILON }
        } else {
            d
        }
    });
    let luma: Vec<f64> = flat
        .iter()
        .map(|p| {
            let n: [f64; 3] = std::array::from_fn(|ch| (p[ch] - luma_floors[ch]) / denom[ch]);
            LUMA_R * n[0] + LUMA_G * n[1] + LUMA_B * n[2]
        })
        .collect();

    let clip = 0.00001f64.max((50.0 - c.band_width).min(color_clip));
    let (lo, hi) = {
        let mut v = luma.clone();
        (
            np_percentile(&mut v, clip),
            np_percentile(&mut v, clip + c.band_width),
        )
    };
    let offset = |i: usize| -> [f64; 3] { std::array::from_fn(|ch| flat[i][ch] - base[ch]) };
    let band: Vec<usize> = (0..flat.len())
        .filter(|&i| luma[i] >= lo && luma[i] <= hi)
        .collect();
    let spans: [f64; 3] = std::array::from_fn(|ch| luma_floors[ch] - base[ch]);
    let rows: Vec<[f64; 3]> = band.iter().map(|&i| offset(i)).collect();
    let white = near_neutral_median(&rows, spans, &c)?;
    let neutral: [f64; 3] = std::array::from_fn(|ch| neutral_floors[ch] - base[ch]);
    let m = clear_sky_white(grid, (h, w), &offset, &band, neutral, white, &c.sky).unwrap_or(white);
    Some(std::array::from_fn(|ch| base[ch] + m[ch]))
}

/// How textured each cell is, 0 to 1: the span of the means of the four blocks that meet at the
/// cell, through `gate`. Centered on the cell, so a crop does not change it.
fn texture(grid: &[f32], (h, w): (usize, usize), (blocks, gate): (f64, Ramp)) -> Vec<f64> {
    let block = ((h.max(w) as f64 / blocks).round() as usize).max(1);
    let mut out = vec![0f64; h * w];
    if h.min(w) <= 2 * block {
        return out;
    }
    // sums[y * (w + 1) + x] is the luma of every cell above y and left of x.
    let mut sums = vec![0f64; (h + 1) * (w + 1)];
    sums[w + 1..]
        .par_chunks_mut(w + 1)
        .zip(grid.par_chunks(w * 3))
        .for_each(|(row, cells)| {
            let mut sum = 0.0;
            for (s, p) in row[1..].iter_mut().zip(cells.as_chunks::<3>().0) {
                sum += LUMA_R * p[0] as f64 + LUMA_G * p[1] as f64 + LUMA_B * p[2] as f64;
                *s = sum;
            }
        });
    for i in w + 1..sums.len() {
        sums[i] += sums[i - w - 1];
    }
    let line = |y: usize| &sums[y * (w + 1)..][..w + 1];
    let area = (block * block) as f64;
    out.par_chunks_mut(w)
        .enumerate()
        .skip(block)
        .take(h - 2 * block)
        .for_each(|(y, row)| {
            let above = (line(y - block), line(y));
            let below = (line(y + 1), line(y + 1 + block));
            let sum = |(top, bottom): (&[f64], &[f64]), x: usize| {
                bottom[x + block] - bottom[x] - top[x + block] + top[x]
            };
            for (x, out) in row.iter_mut().enumerate().take(w - block).skip(block) {
                let (left, right) = (x - block, x + 1);
                let four = [(above, left), (above, right), (below, left), (below, right)]
                    .map(|(lines, x)| sum(lines, x) / area);
                let hi = four.into_iter().fold(f64::NEG_INFINITY, f64::max);
                let lo = four.into_iter().fold(f64::INFINITY, f64::min);
                *out = ramp(hi - lo, gate);
            }
        });
    out
}

/// `white` moved toward the band's textured near-neutrals (surf, a wall, a cloud's edge) in a frame
/// with a clear sky: its horizon haze is the band's lowest-chroma set and reads as white.
/// `neutral` is the offset per channel that the chroma of those cells is read against. None keeps
/// `white`.
fn clear_sky_white(
    grid: &[f32],
    (h, w): (usize, usize),
    offset: &(impl Fn(usize) -> [f64; 3] + Sync),
    band: &[usize],
    neutral: [f64; 3],
    white: [f64; 3],
    c: &ClearSky,
) -> Option<[f64; 3]> {
    if white.iter().chain(&neutral).any(|v| v.abs() < EPSILON) {
        return None;
    }
    // An offset on the print's scale where `reference` is white: 0 is white, 1 the film base.
    let printed = |d: [f64; 3], reference: [f64; 3]| -> [f32; 3] {
        std::array::from_fn(|ch| (1.0 - d[ch] / reference[ch]) as f32)
    };
    let (sky_chroma, (hue_lo, hue_hi), sky_share) = c.sky;
    let mut sky = vec![0f64; h * w];
    sky.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            let (t, s, chroma) = offsets_from_green(printed(offset(y * w + x), white));
            let weight = ramp(chroma as f64, sky_chroma);
            if weight != 0.0 && (hue_lo..hue_hi).contains(&hue(t, s)) {
                *out = weight;
            }
        }
    });
    // Summed row by row, then in row order: the thread count does not change the sum.
    let mean = |cell: &(dyn Fn(usize) -> f64 + Sync)| -> f64 {
        let rows: Vec<f64> = (0..h)
            .into_par_iter()
            .map(|y| (y * w..(y + 1) * w).map(cell).sum())
            .collect();
        rows.iter().sum::<f64>() / (h * w) as f64
    };
    // Texture only lowers the share: a frame with too little blue does not need it.
    if ramp(mean(&|i| sky[i]), sky_share) == 0.0 {
        return None;
    }
    let texture = texture(grid, (h, w), c.texture);
    let mut weight = ramp(mean(&|i| (1.0 - texture[i]) * sky[i]), sky_share);
    if weight == 0.0 {
        return None;
    }

    // A weighted mean, not a median: between two groups of cells a median jumps.
    let (chroma_limit, of_band, of_textured) = c.white;
    let (mut textured, mut total, mut sum) = (0.0, 0.0, [0.0; 3]);
    for &i in band {
        let d = offset(i);
        let chroma = rms_chroma(std::array::from_fn(|ch| d[ch] / neutral[ch])) / chroma_limit;
        let k = texture[i] * (1.0 - chroma * chroma).max(0.0).powi(2);
        textured += texture[i];
        total += k;
        for ch in 0..3 {
            sum[ch] += k * d[ch];
        }
    }
    weight *= ramp(total / band.len() as f64, of_band) * ramp(total / textured, of_textured);
    let solid = sum.map(|v| v / total);
    let (t, s, _) = offsets_from_green(printed(white, solid));
    let shift = hue(t, s) as f64;
    let (into, out_of) = c.shift_hue;
    weight *= ramp(shift, into) * (1.0 - ramp(shift, out_of));
    if weight.is_nan() || weight == 0.0 {
        return None;
    }
    Some(std::array::from_fn(|ch| {
        white[ch] + weight * (solid[ch] - white[ch])
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: (f64, Ramp) = (100.0, (0.03, 0.07));

    /// A grid of vertical stripes, `period` cells wide, that alternate by `contrast` in every channel.
    fn stripes(h: usize, w: usize, period: usize, contrast: f32) -> Vec<f32> {
        (0..h * w)
            .flat_map(|i| [-0.5 - contrast * ((i % w) / period % 2) as f32; 3])
            .collect()
    }

    #[test]
    fn texture_rises_with_contrast() {
        let (h, w) = (200, 120);
        let at_edge =
            |contrast| texture(&stripes(h, w, 20, contrast), (h, w), LIMITS)[100 * w + 60];
        assert_eq!(at_edge(0.02), 0.0);
        let half = at_edge(0.05);
        assert!((0.2..0.8).contains(&half), "{half}");
        assert_eq!(at_edge(0.12), 1.0);
    }

    #[test]
    fn texture_covers_the_same_share_of_a_finer_grid() {
        let share = |scale: usize| {
            let (h, w) = (200 * scale, 120 * scale);
            let t = texture(&stripes(h, w, 20 * scale, 0.12), (h, w), LIMITS);
            t.iter().sum::<f64>() / t.len() as f64
        };
        let (coarse, fine) = (share(1), share(4));
        assert!(
            coarse > 0.05 && (fine / coarse - 1.0).abs() < 0.3,
            "{coarse} {fine}"
        );
    }
}
