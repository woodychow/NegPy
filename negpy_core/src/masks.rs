//! The dodge and burn masks: each drawn once for a frame, then summed into the planes of any
//! window of it.

use multiversion::multiversion;
use rayon::prelude::*;

use crate::filter::{
    Border, MAX_GAUSSIAN_SIGMA, border_interpolate, gaussian_blur, gaussian_kernel,
};
use crate::shapes::fill_poly;

/// A mask's shape in pixels.
pub enum Shape {
    /// A filled outline, feathered by a Gaussian of this sigma.
    Fill {
        outline: Vec<(i64, i64)>,
        sigma: f64,
    },
    Ramp(Ramp),
    /// A ramp whose two points coincide.
    Empty,
}

/// 1 at (ax, ay), 0 at (ax + dx, ay + dy), the offsets over their squared length.
#[derive(Clone, Copy)]
pub struct Ramp {
    pub ax: f32,
    pub ay: f32,
    pub kx: f32,
    pub ky: f32,
}

/// Samples per sigma of a feathered alpha that is read as lines between its samples.
const NODES_PER_SIGMA: f64 = 16.0;

/// A mask drawn for one (h, w) frame, before `invert`.
pub struct MaskAlpha {
    size: (usize, usize),
    kind: Kind,
}

enum Kind {
    /// The pixels of the rows `top` on and the columns `left..left + width`. The rest is 0.
    Pixels {
        values: Vec<f32>,
        top: usize,
        left: usize,
        width: usize,
    },
    Nodes(Nodes),
    Ramp(Ramp),
    Empty,
}

/// The blur at every `ts.len()`-th row and column, one past the frame's end included, `across`
/// to a row. `ts` is how far each pixel of a cell lies to the next node.
struct Nodes {
    values: Vec<f32>,
    across: usize,
    ts: Vec<f32>,
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn row_nodes(padded: &[f32], k: &[f32], step: usize, out: &mut [f32]) {
    let (taps, rest) = k.as_chunks::<8>();
    for (i, o) in out.iter_mut().enumerate() {
        let p = &padded[i * step..][..k.len()];
        let mut sums = [0f32; 8];
        for (p, k) in p.as_chunks::<8>().0.iter().zip(taps) {
            for i in 0..8 {
                sums[i] = p[i].mul_add(k[i], sums[i]);
            }
        }
        let tail = &p[k.len() - rest.len()..];
        *o = tail
            .iter()
            .zip(rest)
            .fold(sums.iter().sum(), |s, (p, k)| p.mul_add(*k, s));
    }
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn add_row(out: &mut [f32], row: &[f32], k: f32) {
    for (o, &v) in out.iter_mut().zip(row) {
        *o = v.mul_add(k, *o);
    }
}

/// `out[i]`, `t` of the way from `a[i]` to `b[i]`.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn between_rows(out: &mut [f32], a: &[f32], b: &[f32], t: f32) {
    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *o = (b - a).mul_add(t, a);
    }
}

/// `out[i]`, `ts[i]` of the way from `a` to `b`.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn between(out: &mut [f32], a: f32, b: f32, ts: &[f32]) {
    let d = b - a;
    for (o, &t) in out.iter_mut().zip(ts) {
        *o = d.mul_add(t, a);
    }
}

impl Nodes {
    /// `gaussian_blur` of a filled mask, `ksize` wide.
    fn blur(
        filled: &[u8],
        (h, w): (usize, usize),
        sigma: f64,
        ksize: usize,
        step: usize,
    ) -> Option<Self> {
        let k = gaussian_kernel(ksize, sigma);
        let (across, down) = ((w - 1) / step + 2, (h - 1) / step + 2);
        // The frame's pixel under each tap, its edges mirrored.
        let under = |len: usize| -> Option<Vec<usize>> {
            (0..len + step + ksize)
                .map(|p| {
                    border_interpolate((p as isize) - (ksize / 2) as isize, len, Border::Reflect101)
                })
                .collect()
        };
        let (xs, ys) = (under(w)?, under(h)?);
        let mut rows = vec![0f32; h * across];
        rows.par_chunks_mut(across)
            .zip(filled.par_chunks(w))
            .for_each_init(
                || vec![0f32; xs.len()],
                |padded, (out, row)| {
                    if row.contains(&255) {
                        for (p, &x) in padded.iter_mut().zip(&xs) {
                            *p = row[x] as f32 / 255.0;
                        }
                        row_nodes(padded, &k, step, out);
                    }
                },
            );
        let mut values = vec![0f32; down * across];
        values
            .par_chunks_mut(across)
            .enumerate()
            .for_each(|(i, out)| {
                for (&k, &y) in k.iter().zip(&ys[i * step..]) {
                    add_row(out, &rows[y * across..][..across], k);
                }
            });
        Some(Self {
            values,
            across,
            ts: (0..step).map(|i| i as f32 / step as f32).collect(),
        })
    }

    /// Row `y` from column `x0` on; `line` is scratch.
    fn read_row(&self, y: usize, x0: usize, out: &mut [f32], line: &mut Vec<f32>) {
        let step = self.ts.len();
        let (above, below) = self.values[y / step * self.across..].split_at(self.across);
        let (from, first) = (x0 / step, x0 % step);
        let nodes = from..(x0 + out.len()).div_ceil(step) + 1;
        line.resize(nodes.len(), 0.0);
        between_rows(
            line,
            &above[nodes.clone()],
            &below[nodes],
            self.ts[y % step],
        );
        let mut cell = 0;
        let (head, rest) = out.split_at_mut((step - first).min(out.len()));
        between(head, line[cell], line[cell + 1], &self.ts[first..]);
        for part in rest.chunks_mut(step) {
            cell += 1;
            between(part, line[cell], line[cell + 1], &self.ts);
        }
    }
}

impl MaskAlpha {
    pub fn draw(shape: &Shape, (h, w): (usize, usize)) -> Option<Self> {
        let kind = match shape {
            Shape::Fill { outline, sigma } => {
                let mut filled = vec![0u8; h * w];
                fill_poly(&mut filled, w, h, outline, 255);
                let k = (sigma * 3.0) as usize | 1;
                let step = (sigma / NODES_PER_SIGMA) as usize;
                if step > 1 && k <= h.min(w) && *sigma <= MAX_GAUSSIAN_SIGMA {
                    Kind::Nodes(Nodes::blur(&filled, (h, w), *sigma, k, step)?)
                } else {
                    let soft = if *sigma > 1e-3 {
                        let hard: Vec<f32> = filled.par_iter().map(|&v| v as f32 / 255.0).collect();
                        let mut soft = vec![0f32; h * w];
                        gaussian_blur(
                            &hard,
                            &mut soft,
                            (h, w, 1),
                            (k, k),
                            (*sigma, *sigma),
                            Border::Reflect101,
                        )?;
                        Some(soft)
                    } else {
                        None
                    };
                    let span = |axis: fn(&(i64, i64)) -> i64, len: usize| {
                        let reach = k as i64 / 2;
                        let within = |p: i64| p.clamp(0, len as i64) as usize;
                        let from = outline.iter().map(axis).min().unwrap_or(0);
                        let to = outline.iter().map(axis).max().unwrap_or(0);
                        within(from - reach)..within(to + reach + 1)
                    };
                    let (rows, columns) = (span(|p| p.1, h), span(|p| p.0, w));
                    let (top, left, width) = (rows.start, columns.start, columns.len());
                    if width == 0 {
                        return Some(Self {
                            size: (h, w),
                            kind: Kind::Empty,
                        });
                    }
                    let mut values = vec![0f32; rows.len() * width];
                    values
                        .par_chunks_mut(width)
                        .enumerate()
                        .for_each(|(i, out)| {
                            let at = (top + i) * w + left;
                            match &soft {
                                Some(soft) => out.copy_from_slice(&soft[at..][..width]),
                                None => {
                                    for (o, &v) in out.iter_mut().zip(&filled[at..]) {
                                        *o = v as f32 / 255.0;
                                    }
                                }
                            }
                        });
                    Kind::Pixels {
                        values,
                        top,
                        left,
                        width,
                    }
                }
            }
            Shape::Ramp(ramp) => Kind::Ramp(*ramp),
            Shape::Empty => Kind::Empty,
        };
        Some(Self { size: (h, w), kind })
    }

    /// Row `y` from column `x0` on; `line` is scratch.
    fn read_row(&self, y: usize, x0: usize, invert: bool, out: &mut [f32], line: &mut Vec<f32>) {
        match &self.kind {
            Kind::Pixels {
                values,
                top,
                left,
                width,
            } => {
                out.fill(0.0);
                let (from, to) = (x0.max(*left), (x0 + out.len()).min(left + width));
                if y >= *top && (y - top + 1) * width <= values.len() && from < to {
                    let row = &values[(y - top) * width..][..*width];
                    out[from - x0..to - x0].copy_from_slice(&row[from - left..to - left]);
                }
            }
            Kind::Nodes(nodes) => nodes.read_row(y, x0, out, line),
            Kind::Ramp(r) => {
                let yv = (y as f32 - r.ay) * r.ky;
                for (x, a) in out.iter_mut().enumerate() {
                    let t = ((x0 + x) as f32 - r.ax) * r.kx + yv;
                    let t = if t.is_nan() || t > 0.0 { t } else { 0.0 };
                    let t = if t.is_nan() || t < 1.0 { t } else { 1.0 };
                    *a = 1.0 - t * t * (3.0 - 2.0 * t);
                }
            }
            Kind::Empty => out.fill(0.0),
        }
        if invert {
            out.iter_mut().for_each(|a| *a = 1.0 - *a);
        }
    }
}

/// A mask of `local_maps`: its alpha, whether to invert it, and what a full alpha adds to which
/// planes.
pub type Weighted<'a> = (&'a MaskAlpha, bool, Vec<(usize, f32)>);

/// The masks summed over the window (y, x, h, w) of their frame into `maps`, h x w x planes. None
/// where a window or a plane is out of range.
pub fn local_maps(
    masks: &[Weighted],
    (y0, x0, h, w): (usize, usize, usize, usize),
    planes: usize,
    maps: &mut [f32],
) -> Option<()> {
    let fits = |(alpha, _, weights): &Weighted| {
        y0 + h <= alpha.size.0
            && x0 + w <= alpha.size.1
            && weights.iter().all(|&(plane, _)| plane < planes)
    };
    if maps.len() != h * w * planes || !masks.iter().all(fits) {
        return None;
    }
    if maps.is_empty() {
        return Some(());
    }
    maps.par_chunks_mut(w * planes).enumerate().for_each_init(
        || (vec![0f32; w], Vec::new()),
        |(alpha, line), (y, row)| {
            row.fill(0.0);
            for (mask, invert, weights) in masks {
                mask.read_row(y0 + y, x0, *invert, alpha, line);
                for &(plane, weight) in weights {
                    for (p, &a) in row.chunks_exact_mut(planes).zip(&*alpha) {
                        p[plane] += weight * a;
                    }
                }
            }
        },
    );
    Some(())
}

/// `overlapping_masks`' test: whether any pixel has both alphas above `threshold`.
pub fn alphas_overlap(a: &[f32], b: &[f32], threshold: f32) -> bool {
    a.iter()
        .zip(b)
        .any(|(&p, &q)| p > threshold && q > threshold)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(mask: &MaskAlpha, window: (usize, usize, usize, usize)) -> Vec<f32> {
        let mut out = vec![0f32; window.2 * window.3];
        local_maps(&[(mask, false, vec![(0, 1.0)])], window, 1, &mut out).unwrap();
        out
    }

    /// A shape that reaches past the top left corner of the frame, feathered by `sigma`.
    fn corner((h, w): (usize, usize), sigma: f64) -> MaskAlpha {
        let (h, w) = (h as i64, w as i64);
        let outline = vec![
            (-9, -5),
            (w / 2, h / 9),
            (w * 2 / 3, h / 2),
            (w / 4, h * 2 / 3),
        ];
        MaskAlpha::draw(&Shape::Fill { outline, sigma }, (h as usize, w as usize)).unwrap()
    }

    #[test]
    fn nodes_follow_the_blur() {
        for (size, sigma) in [((150, 211), 32.0), ((301, 257), 67.0), ((400, 163), 54.3)] {
            let (h, w) = size;
            let soft = corner(size, sigma);
            assert!(matches!(soft.kind, Kind::Nodes(_)));
            let hard = read(&corner(size, 0.0), (0, 0, h, w));
            let k = (sigma * 3.0) as usize | 1;
            let mut want = vec![0f32; h * w];
            let border = Border::Reflect101;
            gaussian_blur(&hard, &mut want, (h, w, 1), (k, k), (sigma, sigma), border).unwrap();
            let got = read(&soft, (0, 0, h, w));
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(worst < 0.004, "{size:?} {sigma}: {worst}");
        }
    }

    #[test]
    fn a_narrow_feather_is_the_blur_itself() {
        let (h, w) = (90, 121);
        for (sigma, outline) in [
            (0.0, [(30, 20), (70, 25), (50, 60)]),
            (5.0, [(30, 20), (70, 25), (50, 60)]),
            (9.0, [(-20, 40), (30, 50), (4, 200)]),
            (3.0, [(300, 20), (320, 25), (310, 60)]),
        ] {
            let mut filled = vec![0u8; h * w];
            fill_poly(&mut filled, w, h, &outline, 255);
            let hard: Vec<f32> = filled.iter().map(|&v| v as f32 / 255.0).collect();
            let mut want = hard.clone();
            if sigma > 0.0 {
                let k = (sigma * 3.0) as usize | 1;
                let border = Border::Reflect101;
                gaussian_blur(&hard, &mut want, (h, w, 1), (k, k), (sigma, sigma), border).unwrap();
            }
            let outline = outline.to_vec();
            let mask = MaskAlpha::draw(&Shape::Fill { outline, sigma }, (h, w)).unwrap();
            assert_eq!(read(&mask, (0, 0, h, w)), want, "{sigma}");
        }
    }

    #[test]
    fn a_window_reads_the_frame_there() {
        let (h, w) = (170, 230);
        let ramp = Shape::Ramp(Ramp {
            ax: 40.0,
            ay: 20.0,
            kx: 0.006,
            ky: 0.002,
        });
        let ramp = MaskAlpha::draw(&ramp, (h, w)).unwrap();
        for mask in [corner((h, w), 50.0), corner((h, w), 4.0), ramp] {
            let all = read(&mask, (0, 0, h, w));
            for (y, x, dh, dw) in [
                (0, 0, 1, 1),
                (3, 7, 60, 2),
                (100, 1, 70, 229),
                (169, 228, 1, 2),
            ] {
                let part = read(&mask, (y, x, dh, dw));
                for (i, row) in part.chunks(dw).enumerate() {
                    assert_eq!(row, &all[(y + i) * w + x..][..dw]);
                }
            }
            let mut out = [0f32; 4];
            let masks = [(&mask, false, vec![(0, 1.0)])];
            assert!(local_maps(&masks, (h - 1, 0, 2, 2), 1, &mut out).is_none());
            assert!(local_maps(&masks, (0, w - 1, 2, 2), 1, &mut out).is_none());
        }
    }
}
