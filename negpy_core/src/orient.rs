//! `apply_exif_orientation`: an EXIF orientation (2-8) baked into the pixels, on any pixel size.

use rayon::prelude::*;

/// Output rows per parallel task, and the square L1 tile a 90-degree turn transposes at a time so
/// both source reads and destination writes are contiguous row slices.
const ROWS: usize = 32;
const TILE: usize = 32;

/// Output dimensions of an (h, w) image under `orientation` (1-8; anything else stays unswapped).
pub fn oriented_dims(h: usize, w: usize, orientation: u8) -> (usize, usize) {
    if (5..=8).contains(&orientation) {
        (w, h)
    } else {
        (h, w)
    }
}

/// The source (row, column) of output pixel (y, x), for an (h, w) source.
#[inline(always)]
pub(crate) fn source(orientation: u8, h: usize, w: usize, y: usize, x: usize) -> (usize, usize) {
    match orientation {
        2 => (y, w - 1 - x),
        3 => (h - 1 - y, w - 1 - x),
        4 => (h - 1 - y, x),
        5 => (x, y),
        6 => (h - 1 - x, y),
        7 => (h - 1 - x, w - 1 - y),
        8 => (x, w - 1 - y),
        _ => (y, x),
    }
}

fn orient_px<const N: usize>(src: &[u8], h: usize, w: usize, orientation: u8, dst: &mut [u8]) {
    let src = src.as_chunks::<N>().0;
    let (oh, ow) = oriented_dims(h, w, orientation);
    if oh == 0 || ow == 0 {
        return;
    }
    if orientation < 5 {
        // Orientations 1-4 keep each row intact: stream whole rows linearly without column tiling.
        dst.par_chunks_mut(ROWS * ow * N)
            .enumerate()
            .for_each(|(band, d)| {
                let d = d.as_chunks_mut::<N>().0;
                let y0 = band * ROWS;
                for (dy, out_row) in d.chunks_exact_mut(ow).enumerate() {
                    let y = y0 + dy;
                    let sy = if orientation == 3 || orientation == 4 {
                        h - 1 - y
                    } else {
                        y
                    };
                    let src_row = &src[sy * w..(sy + 1) * w];
                    if orientation == 2 || orientation == 3 {
                        for (o, &s) in out_row.iter_mut().zip(src_row.iter().rev()) {
                            *o = s;
                        }
                    } else {
                        out_row.copy_from_slice(src_row);
                    }
                }
            });
        return;
    }

    // Orientations 5-8 swap rows and columns. Stage each TILE x TILE block in an L1 buffer
    // (padded stride TILE + 1 avoids cache-bank conflicts) so global memory accesses on both
    // `src` and `dst` are contiguous row slices instead of full-width column strides.
    const STRIDE: usize = TILE + 1;
    dst.par_chunks_mut(TILE * ow * N)
        .enumerate()
        .for_each(|(band, d)| {
            let d = d.as_chunks_mut::<N>().0;
            let y0 = band * TILE;
            let bh = d.len() / ow;
            // Source column range [sx0, sx0 + bh) for output rows [y0, y0 + bh).
            let flip_sx = orientation == 7 || orientation == 8;
            let sx0 = if flip_sx { w - y0 - bh } else { y0 };
            let flip_sy = orientation == 6 || orientation == 7;

            let mut tile = [[[0u8; N]; STRIDE]; TILE];
            for x0 in (0..ow).step_by(TILE) {
                let bw = (ow - x0).min(TILE);
                let sy0 = if flip_sy { h - x0 - bw } else { x0 };
                for (iy, slot) in tile[..bw].iter_mut().enumerate() {
                    let row = &src[(sy0 + iy) * w + sx0..][..bh];
                    slot[..bh].copy_from_slice(row);
                }
                for dy in 0..bh {
                    let tx = if flip_sx { bh - 1 - dy } else { dy };
                    let out = &mut d[dy * ow + x0..][..bw];
                    if flip_sy {
                        for (dx, o) in out.iter_mut().enumerate() {
                            *o = tile[bw - 1 - dx][tx];
                        }
                    } else {
                        for (dx, o) in out.iter_mut().enumerate() {
                            *o = tile[dx][tx];
                        }
                    }
                }
            }
            debug_assert!(y0 + bh <= oh);
        });
}

/// `src`, an (h, w) image of `px`-byte pixels, turned by `orientation` into `dst`.
pub fn orient(src: &[u8], h: usize, w: usize, px: usize, orientation: u8, dst: &mut [u8]) {
    let o = if (1..=8).contains(&orientation) {
        orientation
    } else {
        1
    };
    let Some(expected) = h.checked_mul(w).and_then(|n| n.checked_mul(px)) else {
        return;
    };
    if expected == 0 || src.len() != expected || dst.len() != expected {
        return;
    }
    match px {
        1 => orient_px::<1>(src, h, w, o, dst),
        2 => orient_px::<2>(src, h, w, o, dst),
        3 => orient_px::<3>(src, h, w, o, dst),
        4 => orient_px::<4>(src, h, w, o, dst),
        6 => orient_px::<6>(src, h, w, o, dst),
        8 => orient_px::<8>(src, h, w, o, dst),
        12 => orient_px::<12>(src, h, w, o, dst),
        16 => orient_px::<16>(src, h, w, o, dst),
        _ => {
            let (_, ow) = oriented_dims(h, w, o);
            dst.par_chunks_mut(ow * px).enumerate().for_each(|(y, d)| {
                for (x, p) in d.chunks_exact_mut(px).enumerate() {
                    let (sy, sx) = source(o, h, w, y, x);
                    let ofs = (sy * w + sx) * px;
                    p.copy_from_slice(&src[ofs..ofs + px]);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_a_2x3_image() {
        // 0 1 2
        // 3 4 5
        let src: Vec<u8> = (0..6).collect();
        let run = |o, px: usize| {
            let mut dst = [0u8; 6];
            orient(&src, 2, 3, px, o, &mut dst);
            dst
        };
        assert_eq!(run(1, 1), [0, 1, 2, 3, 4, 5]);
        assert_eq!(run(2, 1), [2, 1, 0, 5, 4, 3]);
        assert_eq!(run(3, 1), [5, 4, 3, 2, 1, 0]);
        assert_eq!(run(4, 1), [3, 4, 5, 0, 1, 2]);
        assert_eq!(run(5, 1), [0, 3, 1, 4, 2, 5]);
        assert_eq!(run(6, 1), [3, 0, 4, 1, 5, 2]);
        assert_eq!(run(7, 1), [5, 2, 4, 1, 3, 0]);
        assert_eq!(run(8, 1), [2, 5, 1, 4, 0, 3]);
    }

    #[test]
    fn tiled_fast_paths_match_reference_across_edges_and_pixel_sizes() {
        for &(h, w) in &[(1, 1), (31, 33), (32, 64), (65, 97), (70, 50)] {
            for &px in &[1usize, 2, 3, 4, 5, 6, 8, 12, 16] {
                let src: Vec<u8> = (0..h * w * px)
                    .map(|i| ((i * 131 + 17) & 0xff) as u8)
                    .collect();
                for o in 1..=8u8 {
                    let (oh, ow) = oriented_dims(h, w, o);
                    let mut got = vec![0u8; oh * ow * px];
                    orient(&src, h, w, px, o, &mut got);
                    let mut want = vec![0u8; oh * ow * px];
                    for y in 0..oh {
                        for x in 0..ow {
                            let (sy, sx) = source(o, h, w, y, x);
                            let s0 = (sy * w + sx) * px;
                            let d0 = (y * ow + x) * px;
                            want[d0..d0 + px].copy_from_slice(&src[s0..s0 + px]);
                        }
                    }
                    assert_eq!(got, want, "mismatch for ({h}, {w}) px={px} orient={o}");
                }
            }
        }
    }

    #[test]
    fn odd_pixel_sizes_take_the_generic_path() {
        let src: Vec<u8> = (0..30).collect();
        let mut fast = [0u8; 18];
        let mut slow = [0u8; 30];
        orient(&src, 2, 3, 5, 6, &mut slow);
        let src3: Vec<u8> = (0..18).collect();
        orient(&src3, 2, 3, 3, 6, &mut fast);
        assert_eq!(&slow[..5], &src[15..20]);
        assert_eq!(&fast[..3], &src3[9..12]);
    }

    #[test]
    fn out_of_range_orientations_and_mismatched_buffers_do_not_panic() {
        let src: Vec<u8> = (0..30).collect();
        for px in [0usize, 1, 3, 5, 12] {
            for bad_o in [0u8, 9, 255] {
                let mut dst = vec![0u8; src.len()];
                orient(&src, 2, 3, px, bad_o, &mut dst);
                if px == 5 {
                    assert_eq!(dst, src);
                }
            }
        }
        let mut wrong = [0u8; 7];
        orient(&src, 2, 3, 5, 6, &mut wrong);
        assert_eq!(wrong, [0u8; 7]);
    }
}
