//! Port of LibRaw 0.22.1's AHD demosaic (`src/demosaic/ahd_demosaic.cpp`), run from LibRaw's
//! `interpolate_bayer_cb` hook (see `cpp/negpy_libraw.cpp`). It must give the same image as
//! LibRaw's own `ahd_interpolate()` bit for bit, so it follows that code step by step: the same
//! tiles, integer widths, shifts and clamps, and the same float operations in the same order.
//!
//! Adaptive Homogeneity-Directed interpolation is based on the work of Keigo Hirakawa, Thomas
//! Parks and Paul Lee. LibRaw's implementation derives from dcraw.c by Dave Coffin; LibRaw is
//! copyright LibRaw LLC and licensed LGPL-2.1 or CDDL-1.0.
//!
//! Two differences in how it is organised, neither of which changes a value:
//! - LibRaw reads neighbours from `image`, which the combine step of earlier tiles overwrites.
//!   On a standard Bayer layout every read is of a pixel's own colour, which combine writes
//!   back unchanged, so this reads a copy of those values (`mosaic`) instead. That leaves each
//!   tile depending only on inputs nothing writes, so the row bands run in parallel.
//! - Bands are rows `top + 3 .. top + TS - 3`, exactly the rows one `top` of LibRaw's tile loop
//!   writes, so each band owns its output rows.

use rayon::prelude::*;

/// LIBRAW_AHD_TILE.
const TS: usize = 512;
/// LibRaw's tile step: tiles overlap by 6.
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
    rgb: Vec<[u16; 3]>, // [2][TS][TS]
    lab: Vec<[i16; 3]>, // [2][TS][TS]
    homo: Vec<[u8; 2]>, // [TS][TS]
}

impl Tile {
    fn new() -> Self {
        Tile {
            rgb: vec![[0; 3]; 2 * TS * TS],
            lab: vec![[0; 3]; 2 * TS * TS],
            homo: vec![[0; 2]; TS * TS],
        }
    }
}

struct Ctx<'a> {
    mosaic: &'a [u16],
    width: usize,
    height: usize,
    filters: u32,
    cbrt: &'a [f32],
    xyz_cam: &'a [[f32; 4]; 3],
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
            while col < collimit {
                let (l, ctr, r) = (self.m(row, col - 1), self.m(row, col), self.m(row, col + 1));
                let val = ((l + ctr + r) * 2 - self.m(row, col - 2) - self.m(row, col + 2)) >> 2;
                let i = (row - top) * TS + (col - left);
                t.rgb[i][1] = ulim(val, l, r) as u16;
                let (u, d) = (self.m(row - 1, col), self.m(row + 1, col));
                let val = ((u + ctr + d) * 2 - self.m(row - 2, col) - self.m(row + 2, col)) >> 2;
                t.rgb[TS * TS + i][1] = ulim(val, u, d) as u16;
                col += 2;
            }
        }
    }

    /// ahd_interpolate_r_and_b_in_rgb_and_convert_to_cielab, for one direction.
    fn r_and_b(&self, top: usize, left: usize, rgb: &mut [[u16; 3]], lab: &mut [[i16; 3]]) {
        let rowlimit = (top + TS - 1).min(self.height - 3);
        let collimit = (left + TS - 1).min(self.width - 3);
        for row in top + 1..rowlimit {
            for col in left + 1..collimit {
                let i = (row - top) * TS + (col - left);
                // Green estimates from the green step; this step never writes [1] where it reads it.
                let g = |rgb: &[[u16; 3]], j: usize| rgb[j][1] as i32;
                let own = self.fc(row, col);
                let mut c = 2 - own as i32;
                let val = if c == 1 {
                    // Green pixel: the colour beside it (t1) and the colour above and below (c).
                    c = self.fc(row + 1, col) as i32;
                    let t1 = (2 - c) as usize;
                    let v = self.m(row, col)
                        + ((self.m(row, col - 1) + self.m(row, col + 1)
                            - g(rgb, i - 1)
                            - g(rgb, i + 1))
                            >> 1);
                    rgb[i][t1] = clip(v) as u16;
                    self.m(row, col)
                        + ((self.m(row - 1, col) + self.m(row + 1, col)
                            - g(rgb, i - TS)
                            - g(rgb, i + TS))
                            >> 1)
                } else {
                    // Red or blue pixel: the other one, from the four diagonal neighbours.
                    g(rgb, i)
                        + ((self.m(row - 1, col - 1)
                            + self.m(row - 1, col + 1)
                            + self.m(row + 1, col - 1)
                            + self.m(row + 1, col + 1)
                            - g(rgb, i - TS - 1)
                            - g(rgb, i - TS + 1)
                            - g(rgb, i + TS - 1)
                            - g(rgb, i + TS + 1)
                            + 1)
                            >> 2)
                };
                rgb[i][c as usize] = clip(val) as u16;
                rgb[i][own] = self.m(row, col) as u16;
                lab[i] = cielab(rgb[i], self.cbrt, self.xyz_cam);
            }
        }
    }

    /// ahd_interpolate_build_homogeneity_map.
    fn homogeneity(&self, top: usize, left: usize, t: &mut Tile) {
        t.homo.fill([0; 2]);
        let rowlimit = (top + TS - 2).min(self.height - 4);
        let collimit = (left + TS - 2).min(self.width - 4);
        let dir: [isize; 4] = [-1, 1, -(TS as isize), TS as isize];
        for row in top + 2..rowlimit {
            for col in left + 2..collimit {
                let i = (row - top) * TS + (col - left);
                let mut ldiff = [[0u32; 4]; 2];
                let mut abdiff = [[0u32; 4]; 2];
                for d in 0..2 {
                    let base = d * TS * TS;
                    let lix = t.lab[base + i];
                    for k in 0..4 {
                        let adj = t.lab[(base + i).wrapping_add_signed(dir[k])];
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
                    t.homo[i][d] = (0..4)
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
            for col in left + 3..collimit {
                let tc = col - left;
                let mut hm = [0i32; 2];
                for (d, h) in hm.iter_mut().enumerate() {
                    for r in tr - 1..=tr + 1 {
                        for c in tc - 1..=tc + 1 {
                            *h += t.homo[r * TS + c][d] as i32;
                        }
                    }
                }
                let i = tr * TS + tc;
                let (a, b) = (t.rgb[i], t.rgb[TS * TS + i]);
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
    assert_eq!(image.len(), width * height);
    assert!(cbrt.len() >= 0x10000);
    // LibRaw's loops `top < height - 5` and `left < width - 5`, from 2: nothing below 8.
    if width < 8 || height < 8 {
        return;
    }
    let mosaic: Vec<u16> = image
        .par_chunks(width)
        .enumerate()
        .flat_map_iter(|(row, px)| {
            px.iter()
                .enumerate()
                .map(move |(col, p)| p[fc(filters, row, col)])
        })
        .collect();
    let ctx = Ctx {
        mosaic: &mosaic,
        width,
        height,
        filters,
        cbrt,
        xyz_cam,
    };

    // Band k is LibRaw's `top = 2 + STEP * k`, which writes rows top + 3 .. top + TS - 3.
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
                let (rgb0, rgb1) = t.rgb.split_at_mut(TS * TS);
                let (lab0, lab1) = t.lab.split_at_mut(TS * TS);
                ctx.r_and_b(top, left, rgb0, lab0);
                ctx.r_and_b(top, left, rgb1, lab1);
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
