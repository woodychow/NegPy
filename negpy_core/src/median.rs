//! `cv2.medianBlur` for single-channel uint8: the median of a `k` x `k` window, edges
//! replicated as OpenCV does. A median of integers is exact, so only the border rule matters.

// The steps index several per-column arrays of one row in step.
#![allow(clippy::needless_range_loop)]

use multiversion::multiversion;
use rayon::prelude::*;

pub fn median_blur_u8(src: &[u8], dst: &mut [u8], h: usize, w: usize, k: usize) -> Option<()> {
    if h == 0
        || w == 0
        || k == 0
        || k.is_multiple_of(2)
        || src.len() != h * w
        || dst.len() != src.len()
    {
        return None;
    }
    match k {
        1 => dst.copy_from_slice(src),
        3 => median3(src, dst, h, w),
        5 => small(src, dst, h, w, k),
        _ => histogram(src, dst, h, w, k),
    }
    Some(())
}

/// 3 x 3: each column's three values sorted, then the median of the nine as the middle of
/// (max of the lows, median of the middles, min of the highs) of three neighboring columns.
fn median3(src: &[u8], dst: &mut [u8], h: usize, w: usize) {
    dst.par_chunks_mut(w).enumerate().for_each_init(
        || vec![0u8; 3 * (w + 2)],
        |rows, (y, out)| {
            for (dy, padded) in rows.chunks_exact_mut(w + 2).enumerate() {
                let row = &src[(y + dy).saturating_sub(1).min(h - 1) * w..][..w];
                padded[1..=w].copy_from_slice(row);
                padded[0] = row[0];
                padded[w + 1] = row[w - 1];
            }
            median3_row(rows, out);
        },
    );
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn median3_row(rows: &[u8], out: &mut [u8]) {
    let w = out.len();
    let pw = w + 2;
    let (r0, rest) = rows.split_at(pw);
    let (r1, r2) = rest.split_at(pw);
    let (mut lo, mut mid, mut hi) = (vec![0u8; pw], vec![0u8; pw], vec![0u8; pw]);
    for x in 0..pw {
        let (a, b, c) = (r0[x], r1[x], r2[x]);
        let (a, b) = (a.min(b), a.max(b));
        let (b, c) = (b.min(c), b.max(c));
        let (a, b) = (a.min(b), a.max(b));
        lo[x] = a;
        mid[x] = b;
        hi[x] = c;
    }
    let med3 = |a: u8, b: u8, c: u8| a.min(b).max(a.max(b).min(c));
    for x in 0..w {
        let l = lo[x].max(lo[x + 1]).max(lo[x + 2]);
        let m = med3(mid[x], mid[x + 1], mid[x + 2]);
        let u = hi[x].min(hi[x + 1]).min(hi[x + 2]);
        out[x] = med3(l, m, u);
    }
}

/// Windows up to 5 x 5, a row at a time: the median is the largest t that at least k^2/2 + 1
/// of the window's values reach, found bit by bit, so every step is a flat loop over the row.
fn small(src: &[u8], dst: &mut [u8], h: usize, w: usize, k: usize) {
    let r = k / 2;
    dst.par_chunks_mut(w).enumerate().for_each_init(
        || vec![0u8; k * (w + 2 * r)],
        |rows, (y, out)| {
            // The k source rows, each padded by r replicated pixels on both sides.
            let pw = w + 2 * r;
            for (dy, padded) in rows.chunks_exact_mut(pw).enumerate() {
                let sy = (y + dy).saturating_sub(r).min(h - 1);
                let row = &src[sy * w..][..w];
                padded[r..r + w].copy_from_slice(row);
                padded[..r].fill(row[0]);
                padded[r + w..].fill(row[w - 1]);
            }
            small_row(rows, pw, k, out);
        },
    );
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn small_row(rows: &[u8], pw: usize, k: usize, out: &mut [u8]) {
    let w = out.len();
    let need = (k * k / 2 + 1) as u8;
    out.fill(0);
    let mut count = vec![0u8; w];
    for bit in (0..8).rev() {
        count.fill(0);
        for dy in 0..k {
            let row = &rows[dy * pw..][..pw];
            for dx in 0..k {
                let s = &row[dx..dx + w];
                for x in 0..w {
                    count[x] += (s[x] >= (out[x] | 1 << bit)) as u8;
                }
            }
        }
        for x in 0..w {
            if count[x] >= need {
                out[x] |= 1 << bit;
            }
        }
    }
}

/// Columns per stripe: a stripe's column histograms stay in cache.
const STRIPE: usize = 512;
/// Output rows per task: the fewer, the more often a task fills its first window.
const BAND: std::ops::RangeInclusive<usize> = 128..=256;

/// A count in a column histogram, at most the window height: u8 up to 255, which keeps a
/// stripe's histograms in the first-level cache, and u16 past it.
trait Count: Copy + Default + std::ops::AddAssign + std::ops::SubAssign + From<u8> + Into<u16> {}
impl Count for u8 {}
impl Count for u16 {}

/// Perreault and Hebert's constant-time median: column histograms slid down the rows, a 16-bin
/// coarse window histogram slid along each row, and each 16-bin fine segment brought up to date
/// only when the search enters it. Window counts fit u16 for any window OpenCV allows.
fn histogram(src: &[u8], dst: &mut [u8], h: usize, w: usize, k: usize) {
    let tile = if k < 256 {
        histogram_tile::<u8>
    } else {
        histogram_tile::<u16>
    };
    let stripes = w.div_ceil(STRIPE);
    // Two tasks per core, where the image has rows enough.
    let band = (h * stripes / (2 * rayon::current_num_threads())).clamp(*BAND.start(), *BAND.end());
    dst.par_chunks_mut(band * w)
        .enumerate()
        .for_each(|(b, dst)| {
            let rows = dst.len() / w;
            let parts: Vec<(usize, Vec<u8>)> = (0..stripes)
                .into_par_iter()
                .map(|s| {
                    let x0 = s * STRIPE;
                    let cols = STRIPE.min(w - x0);
                    let mut out = vec![0u8; rows * cols];
                    tile(src, (h, w), k, (b * band, x0), cols, &mut out);
                    (x0, out)
                })
                .collect();
            for (x0, out) in parts {
                let cols = STRIPE.min(w - x0);
                for (row, out) in dst.chunks_exact_mut(w).zip(out.chunks_exact(cols)) {
                    row[x0..x0 + cols].copy_from_slice(out);
                }
            }
        });
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn histogram_tile<C: Count>(
    src: &[u8],
    (h, w): (usize, usize),
    k: usize,
    (y0, x0): (usize, usize),
    cols: usize,
    out: &mut [u8],
) {
    let r = k / 2;
    let rank = (k * k / 2) as u16;
    let cy = |v: isize| v.clamp(0, h as isize - 1) as usize;
    // Column histograms for the stripe and r columns either side, replicated at the edges.
    // Fine ones by coarse bin, then column: the window slides along one contiguous run.
    let span = cols + 2 * r;
    let mut fine = vec![[C::default(); 16]; 16 * span];
    let mut coarse = vec![[C::default(); 16]; span];
    let mut padded = vec![0u8; span];
    let fill = |y: usize, padded: &mut [u8]| {
        let row = &src[y * w..][..w];
        for (i, p) in padded.iter_mut().enumerate() {
            *p = row[(x0 + i).saturating_sub(r).min(w - 1)];
        }
    };
    let add = |fine: &mut [[C; 16]], coarse: &mut [[C; 16]], padded: &[u8], up: bool| {
        for (i, (&v, c)) in padded.iter().zip(coarse.iter_mut()).enumerate() {
            let (hi, lo) = ((v >> 4) as usize, (v & 15) as usize);
            let f = &mut fine[hi * span + i][lo];
            if up {
                *f += C::from(1);
                c[hi] += C::from(1);
            } else {
                *f -= C::from(1);
                c[hi] -= C::from(1);
            }
        }
    };
    for dy in -(r as isize)..=r as isize {
        fill(cy(y0 as isize + dy), &mut padded);
        add(&mut fine, &mut coarse, &padded, true);
    }
    for (dy, out) in out.chunks_exact_mut(cols).enumerate() {
        let y = (y0 + dy) as isize;
        if dy > 0 {
            fill(cy(y - r as isize - 1), &mut padded);
            add(&mut fine, &mut coarse, &padded, false);
            fill(cy(y + r as isize), &mut padded);
            add(&mut fine, &mut coarse, &padded, true);
        }
        // Output column x reads histogram columns x ..= x + 2r.
        let mut win = [0u16; 16];
        for c in &coarse[..k] {
            for b in 0..16 {
                win[b] += c[b].into();
            }
        }
        let mut seg = [[0u16; 16]; 16];
        // The output column each fine segment was last summed for.
        let mut synced = [usize::MAX; 16];
        for (x, o) in out.iter_mut().enumerate() {
            let mut seen = 0u16;
            let mut b = 0;
            for (i, &c) in win.iter().enumerate() {
                b = i;
                if seen + c > rank {
                    break;
                }
                seen += c;
            }
            let run = &fine[b * span..][..span];
            let s = &mut seg[b];
            if synced[b] == usize::MAX || synced[b] + k <= x {
                *s = [0; 16];
                for col in &run[x..x + k] {
                    for i in 0..16 {
                        s[i] += col[i].into();
                    }
                }
            } else {
                for j in synced[b] + 1..=x {
                    let (gone, new) = (&run[j - 1], &run[j + 2 * r]);
                    for i in 0..16 {
                        s[i] = s[i]
                            .wrapping_add(new[i].into())
                            .wrapping_sub(gone[i].into());
                    }
                }
            }
            synced[b] = x;
            let mut v = 0;
            for (i, &c) in s.iter().enumerate() {
                v = i;
                if seen + c > rank {
                    break;
                }
                seen += c;
            }
            *o = ((b << 4) + v) as u8;
            if x + 1 < cols {
                let (gone, new) = (&coarse[x], &coarse[x + k]);
                for i in 0..16 {
                    win[i] = win[i]
                        .wrapping_add(new[i].into())
                        .wrapping_sub(gone[i].into());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both count widths (255 is the last window of u8 columns), against a sort.
    #[test]
    fn large_windows_take_the_median() {
        let mut seed = 3u64;
        let (h, w) = (61, 47);
        // The flat half fills single bins to the window's height.
        let src: Vec<u8> = (0..h * w)
            .map(|i| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if i % w < w / 2 {
                    77
                } else {
                    (seed >> 40) as u8
                }
            })
            .collect();
        let at = |y: isize, x: isize| {
            src[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize]
        };
        for k in [7, 31, 255] {
            let mut got = vec![0u8; src.len()];
            median_blur_u8(&src, &mut got, h, w, k).unwrap();
            let r = k as isize / 2;
            for i in (0..h * w).step_by(37) {
                let (y, x) = ((i / w) as isize, (i % w) as isize);
                let mut win: Vec<u8> = (-r..=r)
                    .flat_map(|dy| (-r..=r).map(move |dx| (dy, dx)))
                    .map(|(dy, dx)| at(y + dy, x + dx))
                    .collect();
                win.sort_unstable();
                assert_eq!(got[i], win[k * k / 2], "k {k} at {y}, {x}");
            }
            // The other count width gives the same.
            let mut wide = vec![0u8; src.len()];
            histogram_tile::<u16>(&src, (h, w), k, (0, 0), w, &mut wide);
            assert_eq!(got, wide, "k {k}");
        }
    }
}
