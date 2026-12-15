//! Port of LibRaw 0.22.1's AHD demosaic (`src/demosaic/ahd_demosaic.cpp`), run from LibRaw's
//! `interpolate_bayer_cb` hook (see `cpp/negpy_libraw.cpp`). It must give the same image as
//! LibRaw's own `ahd_interpolate()` bit for bit, so it follows that code step by step: the same
//! tiles, integer widths, shifts and clamps, and the same float operations in the same order.
//!
//! Adaptive Homogeneity-Directed interpolation is based on the work of Keigo Hirakawa, Thomas
//! Parks and Paul Lee. LibRaw's implementation derives from dcraw.c by Dave Coffin; LibRaw is
//! copyright LibRaw LLC and licensed LGPL-2.1 or CDDL-1.0.
//!
//! It is organised differently, which changes no value:
//! - LibRaw reads neighbours from `image`, which the combine step of earlier tiles overwrites.
//!   On a standard Bayer layout every read is of a pixel's own colour, which combine writes
//!   back unchanged, so this reads a copy of those values (`mosaic`) instead. That leaves each
//!   tile depending only on inputs nothing writes, so bands of tiles run in parallel.
//! - The tile starting at row `top` writes rows `top + 3 .. top + TS - 3`. A band is one row of
//!   tiles, so it owns its output rows.
//! - Tiles are smaller than LibRaw's, and their buffers hold planes, not interleaved pixels.
//!
//! So bands share nothing they write: each reads only `mosaic` (taken before any band starts)
//! and its own tile buffers, and writes only its own tiles and output rows, which it gets as
//! disjoint `&mut` slices. LibRaw's OpenMP build parallelises the same loop without this: its
//! tiles read `image` rows that the neighbouring band's combine step is writing.
//! `same_result_on_one_thread_and_many` checks the result does not depend on scheduling.
//!
//! On AArch64, `neon` does the rows in blocks of 8 or 16 pixels, and the scalar code what is too
//! narrow for a block. `neon_matches_scalar` checks that both give the same values.

use rayon::prelude::*;

#[cfg(target_arch = "aarch64")]
mod neon;

/// Tile size. LibRaw uses 512 (LIBRAW_AHD_TILE); the result does not depend on it, since each
/// tile computes the 3-pixel margin its own output needs. Small tiles stay in cache and give
/// more, evener bands to share between threads.
const TS: usize = 160;
/// Tiles overlap by those margins.
const STEP: usize = TS - 6;

/// LibRaw's FC(row, col): the colour of a pixel from the `filters` pattern.
#[inline(always)]
fn fc(filters: u32, row: usize, col: usize) -> usize {
    ((filters >> ((((row << 1) & 14) | (col & 1)) << 1)) & 3) as usize
}

/// True when `filters` is a regular 2x2 Bayer cell (R, G, B, G, greens on a diagonal) on every
/// row pair: the layouts on which LibRaw's AHD reads only each pixel's own colour.
pub fn is_standard_bayer(filters: u32) -> bool {
    if filters != (filters & 0xff).wrapping_mul(0x0101_0101) {
        return false;
    }
    let (a, b, c, d) = (
        fc(filters, 0, 0),
        fc(filters, 0, 1),
        fc(filters, 1, 0),
        fc(filters, 1, 1),
    );
    if a == 1 && d == 1 {
        return (b == 0 && c == 2) || (b == 2 && c == 0);
    }
    if b == 1 && c == 1 {
        return (a == 0 && d == 2) || (a == 2 && d == 0);
    }
    false
}

/// `a * b + c` the way the C++ compiler that built rawpy's LibRaw evaluates `c += a * b`:
/// fused on AArch64 (Clang and GCC contract it there), two roundings elsewhere (no FMA in the
/// baseline x86-64 target, so nothing to contract to). Rust itself never contracts.
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

/// LibRaw's CLIP: clamp to 0..65535.
#[inline(always)]
fn clip(x: i32) -> i32 {
    x.clamp(0, 65535)
}

/// LibRaw's ULIM(x, y, z): clamp x between y and z, in either order.
#[inline(always)]
fn ulim(x: i32, y: i32, z: i32) -> i32 {
    x.min(y.max(z)).max(y.min(z))
}

/// LibRaw's `cielab(rgb, lab)` after its table setup.
#[inline(always)]
fn cielab(rgb: [u16; 3], cbrt: &[f32], xyz_cam: &[[f32; 4]; 3]) -> [i16; 3] {
    let mut xyz = [0.5f32; 3];
    for (c, &v) in rgb.iter().enumerate() {
        let v = v as f32;
        for k in 0..3 {
            xyz[k] = madd(xyz_cam[k][c], v, xyz[k]);
        }
    }
    // (int)x truncates toward zero, as `as` does (in range here).
    let x = cbrt[clip(xyz[0] as i32) as usize];
    let y = cbrt[clip(xyz[1] as i32) as usize];
    let z = cbrt[clip(xyz[2] as i32) as usize];
    // short(64 * (116 * y - 16)): 116 * y - 16 contracts like `c += a * b` above.
    // 64 * 500 and 64 * 200 are int constants, so a and b are one multiply each.
    // short(float) truncates; the values are within i16 since cbrt[] lies in [16/116, 1].
    [
        (64.0 * madd(116.0, y, -16.0)) as i32 as i16,
        (32000.0 * (x - y)) as i32 as i16,
        (12800.0 * (y - z)) as i32 as i16,
    ]
}

/// Per-band scratch: LibRaw's 26 * TS * TS byte tile buffer, split by type.
struct Tile {
    /// The green step's output: LibRaw keeps it in channel 1 of `rgb`; a plane of its own is
    /// the same values, cheaper to read in the red/blue step.
    green: Vec<u16>, // [TS][2][TS]: row, direction, column (`gi`)
    /// LibRaw interleaves R, G, B (and L, a, b) per pixel; as planes they load and store without
    /// shuffles. Planes are interleaved by row, not stacked: planes TS * TS apart would share
    /// cache sets and evict each other.
    rgb: Vec<u16>, // [TS][2][3][TS]: row, direction, channel, column (`ri`)
    lab: Vec<i16>, // as rgb
    homo: Vec<u8>, // as green
}

/// Row stride of `Tile::green` and `Tile::homo`.
const GS: usize = 2 * TS;
/// Row stride of `Tile::rgb` and `Tile::lab`.
const RS: usize = 6 * TS;

/// Index of direction `d` at tile row `tr`, column `tc` in `Tile::green` and `Tile::homo`.
#[inline(always)]
fn gi(d: usize, tr: usize, tc: usize) -> usize {
    tr * GS + d * TS + tc
}

/// Index of channel `k` of direction `d` at tile row `tr`, column `tc` in `Tile::rgb`, `lab`.
#[inline(always)]
fn ri(d: usize, k: usize, tr: usize, tc: usize) -> usize {
    tr * RS + (d * 3 + k) * TS + tc
}

impl Tile {
    fn new() -> Self {
        Tile {
            // Padding: NEON blocks load whole vectors, so on the last row they read (but never
            // use) a couple of values past the last column.
            green: vec![0; 2 * TS * TS + 16],
            rgb: vec![0; 6 * TS * TS],
            lab: vec![0; 6 * TS * TS],
            homo: vec![0; 2 * TS * TS],
        }
    }
}

struct Ctx<'a> {
    mosaic: &'a [u16],
    width: usize,
    height: usize,
    filters: u32,
    cbrt: &'a [f32; 0x10000],
    xyz_cam: &'a [[f32; 4]; 3],
    /// Use the NEON code (AArch64 only); false runs everything in scalar code.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    simd: bool,
}

impl Ctx<'_> {
    /// image[row * width + col][own colour].
    #[inline(always)]
    fn m(&self, row: usize, col: usize) -> i32 {
        self.mosaic[row * self.width + col] as i32
    }

    #[inline(always)]
    fn fc(&self, row: usize, col: usize) -> usize {
        fc(self.filters, row, col)
    }

    /// ahd_interpolate_green_h_and_v.
    fn green(&self, top: usize, left: usize, t: &mut Tile) {
        let rowlimit = (top + TS).min(self.height - 2);
        let collimit = (left + TS).min(self.width - 2);
        for row in top..rowlimit {
            let mut col = left + (self.fc(row, left) & 1);
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                // SAFETY: NEON is always present on AArch64.
                let mut run =
                    |c| unsafe { self.green_row(row, left, c, collimit, row - top, &mut t.green) };
                let first = col;
                col = run(first);
                // Finish with one block overlapping the last (same red/blue columns, so the same
                // parity as `first`); see `neon` on why repeating pixels is safe.
                if col > first {
                    let last = collimit.min(left + TS - 1) - 15;
                    let last = last - (last - first) % 2;
                    if last + 16 > col {
                        col = run(last);
                    }
                }
            }
            while col < collimit {
                let (l, ctr, r) = (self.m(row, col - 1), self.m(row, col), self.m(row, col + 1));
                let val = ((l + ctr + r) * 2 - self.m(row, col - 2) - self.m(row, col + 2)) >> 2;
                let (tr, tc) = (row - top, col - left);
                t.green[gi(0, tr, tc)] = ulim(val, l, r) as u16;
                let (u, d) = (self.m(row - 1, col), self.m(row + 1, col));
                let val = ((u + ctr + d) * 2 - self.m(row - 2, col) - self.m(row + 2, col)) >> 2;
                t.green[gi(1, tr, tc)] = ulim(val, u, d) as u16;
                col += 2;
            }
        }
    }

    /// ahd_interpolate_r_and_b_in_rgb_and_convert_to_cielab, for both directions.
    fn r_and_b(&self, top: usize, left: usize, t: &mut Tile) {
        let rowlimit = (top + TS - 1).min(self.height - 3);
        let collimit = (left + TS - 1).min(self.width - 3);
        for row in top + 1..rowlimit {
            #[allow(unused_mut)]
            let mut start = left + 1;
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                // SAFETY: NEON is always present on AArch64.
                let mut run = |c| unsafe {
                    if self.fc(row, c) == 1 {
                        self.rb_row::<0>(row, row - top, left, c, collimit, t)
                    } else {
                        self.rb_row::<1>(row, row - top, left, c, collimit, t)
                    }
                };
                let first = start;
                start = run(first);
                if start > first && start < collimit {
                    start = run(collimit - 16); // one block overlapping the last
                }
            }
            for d in 0..2 {
                for col in start..collimit {
                    let (tr, tc) = (row - top, col - left);
                    // Green estimates from the green step, `dr` rows and `dc` columns away.
                    let i = gi(d, tr, tc) as isize;
                    let g =
                        |dr: isize, dc: isize| t.green[(i + dr * GS as isize + dc) as usize] as i32;
                    let own = self.fc(row, col);
                    let mut px = [0u16; 3];
                    if own == 1 {
                        // Green pixel: the colour beside it (t1) and the colour above and below (c).
                        let c = self.fc(row + 1, col);
                        let t1 = 2 - c;
                        let ctr = self.m(row, col);
                        let v = ctr
                            + ((self.m(row, col - 1) + self.m(row, col + 1) - g(0, -1) - g(0, 1))
                                >> 1);
                        px[t1] = clip(v) as u16;
                        let v = ctr
                            + ((self.m(row - 1, col) + self.m(row + 1, col) - g(-1, 0) - g(1, 0))
                                >> 1);
                        px[c] = clip(v) as u16;
                        px[1] = ctr as u16;
                    } else {
                        // Red or blue pixel: the other one, from the four diagonal neighbours.
                        let c = 2 - own;
                        let v = g(0, 0)
                            + ((self.m(row - 1, col - 1)
                                + self.m(row - 1, col + 1)
                                + self.m(row + 1, col - 1)
                                + self.m(row + 1, col + 1)
                                - g(-1, -1)
                                - g(-1, 1)
                                - g(1, -1)
                                - g(1, 1)
                                + 1)
                                >> 2);
                        px[c] = clip(v) as u16;
                        px[own] = self.m(row, col) as u16;
                        px[1] = g(0, 0) as u16;
                    }
                    let lab = cielab(px, self.cbrt, self.xyz_cam);
                    for k in 0..3 {
                        t.rgb[ri(d, k, tr, tc)] = px[k];
                        t.lab[ri(d, k, tr, tc)] = lab[k];
                    }
                }
            }
        }
    }

    /// ahd_interpolate_build_homogeneity_map.
    fn homogeneity(&self, top: usize, left: usize, t: &mut Tile) {
        // LibRaw clears the map first. Combine reads only entries this writes (rows top + 2 ..
        // rowlimit - 1, columns left + 2 .. collimit - 1), so the clear changes nothing it reads.
        let rowlimit = (top + TS - 2).min(self.height - 4);
        let collimit = (left + TS - 2).min(self.width - 4);
        let dir: [isize; 4] = [-1, 1, -(RS as isize), RS as isize];
        for row in top + 2..rowlimit {
            #[allow(unused_mut)]
            let mut start = left + 2;
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                let (first, limit) = (start - left, collimit - left);
                // SAFETY: NEON is always present on AArch64.
                let mut run =
                    |c| unsafe { neon::homo_row(&t.lab, &mut t.homo, row - top, c, limit) };
                let mut tc = run(first);
                if tc > first && tc < limit {
                    tc = run(limit - 8); // one block overlapping the last
                }
                start = left + tc;
            }
            for col in start..collimit {
                let (tr, tc) = (row - top, col - left);
                let mut ldiff = [[0u32; 4]; 2];
                let mut abdiff = [[0u32; 4]; 2];
                let lab = |d: usize, off: isize| {
                    [0, 1, 2].map(|k| t.lab[ri(d, k, tr, tc).wrapping_add_signed(off)])
                };
                for d in 0..2 {
                    let lix = lab(d, 0);
                    for k in 0..4 {
                        let adj = lab(d, dir[k]);
                        ldiff[d][k] = (lix[0] as i32 - adj[0] as i32).unsigned_abs();
                        // SQR in int: the sum can pass 2^31 and wraps (the C code's int math).
                        let da = lix[1] as i32 - adj[1] as i32;
                        let db = lix[2] as i32 - adj[2] as i32;
                        abdiff[d][k] = da.wrapping_mul(da).wrapping_add(db.wrapping_mul(db)) as u32;
                    }
                }
                let leps = ldiff[0][0]
                    .max(ldiff[0][1])
                    .min(ldiff[1][2].max(ldiff[1][3]));
                let abeps = abdiff[0][0]
                    .max(abdiff[0][1])
                    .min(abdiff[1][2].max(abdiff[1][3]));
                for d in 0..2 {
                    t.homo[gi(d, tr, tc)] = (0..4)
                        .filter(|&k| ldiff[d][k] <= leps && abdiff[d][k] <= abeps)
                        .count() as u8;
                }
            }
        }
    }

    /// ahd_interpolate_combine_homogeneous_pixels. `out` holds image rows from `out_row0`.
    fn combine(&self, top: usize, left: usize, t: &Tile, out: &mut [[u16; 4]], out_row0: usize) {
        let rowlimit = (top + TS - 3).min(self.height - 5);
        let collimit = (left + TS - 3).min(self.width - 5);
        for row in top + 3..rowlimit {
            let tr = row - top;
            #[allow(unused_mut)]
            let mut start = left + 3;
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                let o = (row - out_row0) * self.width + left;
                let (first, limit) = (start - left, collimit - left);
                // SAFETY: NEON is always present on AArch64.
                let mut run =
                    |c| unsafe { neon::combine_row(&t.rgb, &t.homo, tr, c, limit, &mut out[o..]) };
                let mut tc = run(first);
                if tc > first && tc < limit {
                    tc = run(limit - 8); // one block overlapping the last
                }
                start = left + tc;
            }
            for col in start..collimit {
                let tc = col - left;
                let mut hm = [0i32; 2];
                for (d, h) in hm.iter_mut().enumerate() {
                    for r in tr - 1..=tr + 1 {
                        for c in tc - 1..=tc + 1 {
                            *h += t.homo[gi(d, r, c)] as i32;
                        }
                    }
                }
                let (a, b) = (
                    [0, 1, 2].map(|k| t.rgb[ri(0, k, tr, tc)]),
                    [0, 1, 2].map(|k| t.rgb[ri(1, k, tr, tc)]),
                );
                let pix = &mut out[(row - out_row0) * self.width + col];
                if hm[0] != hm[1] {
                    let src = if hm[1] > hm[0] { b } else { a };
                    pix[..3].copy_from_slice(&src);
                } else {
                    for c in 0..3 {
                        pix[c] = ((a[c] as i32 + b[c] as i32) >> 1) as u16;
                    }
                }
            }
        }
    }
}

/// LibRaw's AHD tile loop on `image` (height x width pixels, 4 channels), after LibRaw has run
/// `cielab(0, 0)` and `border_interpolate(5)`. `cbrt` and `xyz_cam` are LibRaw's tables from
/// that `cielab(0, 0)` call. The caller checks `is_standard_bayer(filters)`.
pub fn ahd_bayer(
    image: &mut [[u16; 4]],
    width: usize,
    height: usize,
    filters: u32,
    cbrt: &[f32],
    xyz_cam: &[[f32; 4]; 3],
) {
    run(image, width, height, filters, cbrt, xyz_cam, true)
}

fn run(
    image: &mut [[u16; 4]],
    width: usize,
    height: usize,
    filters: u32,
    cbrt: &[f32],
    xyz_cam: &[[f32; 4]; 3],
    simd: bool,
) {
    assert_eq!(image.len(), width * height);
    assert!(cbrt.len() >= 0x10000);
    // LibRaw's loops `top < height - 5` and `left < width - 5`, from 2: nothing below 8.
    if width < 8 || height < 8 {
        return;
    }
    let mut mosaic = vec![0u16; width * height];
    mosaic
        .par_chunks_mut(width)
        .zip(image.par_chunks(width))
        .enumerate()
        .for_each(|(row, (m, px))| {
            let (c0, c1) = (fc(filters, row, 0), fc(filters, row, 1));
            // SAFETY: NEON is always present on AArch64.
            #[cfg(target_arch = "aarch64")]
            let done = unsafe { neon::mosaic_row(px, c0, c1, m) };
            #[cfg(not(target_arch = "aarch64"))]
            let done = 0;
            for (m, p) in m[done..].chunks_mut(2).zip(px[done..].chunks(2)) {
                m[0] = p[0][c0];
                if let (Some(m1), Some(p1)) = (m.get_mut(1), p.get(1)) {
                    *m1 = p1[c1];
                }
            }
        });
    let cbrt: &[f32; 0x10000] = cbrt[..0x10000]
        .try_into()
        .expect("cbrt has 0x10000 entries");
    let ctx = Ctx {
        mosaic: &mosaic,
        width,
        height,
        filters,
        cbrt,
        xyz_cam,
        simd,
    };

    // Band k is the tiles at `top = 2 + STEP * k`, which write rows top + 3 .. top + TS - 3.
    let (_, rows) = image.split_at_mut(5 * width);
    rows.par_chunks_mut(STEP * width)
        .enumerate()
        .for_each(|(k, out)| {
            let top = 2 + STEP * k;
            if top >= height - 5 {
                return;
            }
            let mut t = Tile::new();
            let mut left = 2;
            while left < width - 5 {
                ctx.green(top, left, &mut t);
                ctx.r_and_b(top, left, &mut t);
                ctx.homogeneity(top, left, &mut t);
                ctx.combine(top, left, &t, out, top + 3);
                left += STEP;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_bayer_layouts() {
        // RGGB, BGGR, GRBG, GBRG after G2 is merged into G.
        for f in [0x94949494u32, 0x16161616, 0x61616161, 0x49494949] {
            assert!(is_standard_bayer(f), "{f:08x}");
        }
        // G2 not merged, a pattern that changes over 8 rows, and an all-green cell.
        for f in [0xb4b4b4b4u32, 0x94949416, 0x55555555] {
            assert!(!is_standard_bayer(f), "{f:08x}");
        }
    }

    /// A Bayer image (noise, or a smooth scene with hard edges and clipped areas) and tables
    /// shaped like LibRaw's.
    fn input(
        w: usize,
        h: usize,
        filters: u32,
        noise: bool,
    ) -> (Vec<[u16; 4]>, Vec<f32>, [[f32; 4]; 3]) {
        let mut s = (w * 31 + h) as u64 | 1;
        let mut img = vec![[0u16; 4]; w * h];
        for (i, p) in img.iter_mut().enumerate() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let (r, c) = (i / w, i % w);
            p[fc(filters, r, c)] = if noise {
                (s >> 48) as u16
            } else if (c / 9 + r / 11) % 5 == 0 {
                65535
            } else {
                (r * 37 + c * 91) as u16 / 2 + (s >> 58) as u16
            };
        }
        let cbrt = (0..0x10000)
            .map(|i| (i as f32 / 65535.0).powf(1.0 / 3.0).max(0.138))
            .collect();
        let xc = [
            [0.4, 0.35, 0.18, 0.0],
            [0.21, 0.72, 0.07, 0.0],
            [0.02, 0.12, 0.95, 0.0],
        ];
        (img, cbrt, xc)
    }

    /// Bands share no data, so the result cannot depend on how many threads run them or in what
    /// order (LibRaw's own OpenMP AHD can: its tiles read rows a neighbouring band is writing).
    #[test]
    fn same_result_on_one_thread_and_many() {
        let (w, h, filters) = (1500, 1300, 0x6161_6161); // GRBG, several bands of several tiles
        let (img, cbrt, xc) = input(w, h, filters, true);
        let run = |threads: usize| {
            let mut a = img.clone();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| ahd_bayer(&mut a, w, h, filters, &cbrt, &xc));
            a
        };
        let one = run(1);
        assert!(one != img, "AHD changed nothing");
        for _ in 0..3 {
            assert!(run(8) == one);
        }
    }

    /// The NEON code against the scalar code, which other architectures run: all four layouts,
    /// and widths that leave every remainder after the blocks and tiles.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_scalar() {
        for filters in [0x9494_9494, 0x1616_1616, 0x6161_6161, 0x4949_4949] {
            for w in (8..44).chain(TS - 4..TS + 24).chain([STEP * 2 + 11]) {
                for noise in [true, false] {
                    let h = 8 + w % 37 + if w % 3 == 0 { TS } else { 0 };
                    let (img, cbrt, xc) = input(w, h, filters, noise);
                    let (mut a, mut b) = (img.clone(), img);
                    super::run(&mut a, w, h, filters, &cbrt, &xc, true);
                    super::run(&mut b, w, h, filters, &cbrt, &xc, false);
                    assert!(a == b, "{filters:08x} {w}x{h} noise {noise}");
                }
            }
        }
    }

    #[test]
    fn ulim_matches_libraw() {
        // ULIM(x, y, z) = y < z ? LIM(x, y, z) : LIM(x, z, y), LIM(x, lo, hi) = MAX(lo, MIN(x, hi)).
        let lim = |x: i32, lo: i32, hi: i32| lo.max(x.min(hi));
        for x in -3..70 {
            for y in [0, 5, 64] {
                for z in [0, 7, 64] {
                    let want = if y < z { lim(x, y, z) } else { lim(x, z, y) };
                    assert_eq!(ulim(x, y, z), want, "{x} {y} {z}");
                }
            }
        }
    }
}
