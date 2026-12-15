//! The mosaic AHD starts from: black level subtracted, white balance applied.

use rayon::prelude::*;

/// The visible image inside a sensor readout of `stride` values per row.
#[derive(Clone, Copy)]
pub struct Window {
    pub stride: usize,
    pub top: usize,
    pub left: usize,
    pub width: usize,
    pub height: usize,
}

/// The white balance gain of each colour index, as scale_colors() computes it without highlight
/// recovery: `multipliers` over their smallest, times 65535 over the white level (`maximum`,
/// above black).
pub fn gains(mut multipliers: [f32; 4], maximum: u32) -> [f32; 4] {
    if multipliers[1] == 0.0 {
        multipliers[1] = 1.0;
    }
    if multipliers[3] == 0.0 {
        multipliers[3] = multipliers[1];
    }
    let min = multipliers.into_iter().fold(f32::INFINITY, f32::min);
    if min as f64 > 0.00001 && maximum > 0 {
        multipliers.map(|m| m / min * 65535.0 / maximum as f32)
    } else {
        [1.0; 4]
    }
}

/// The mosaic from sensor values, as LibRaw's copy_bayer() and scale_colors() make it: the
/// colour's black level subtracted (not below 0), its gain applied, the result truncated and
/// clipped to 65535. `pattern[row & 1][col & 1]` is the colour index of a visible pixel.
///
/// None if no pixel is above black: LibRaw then takes another path.
pub fn from_sensor(
    sensor: &[u16],
    window: Window,
    pattern: [[u8; 2]; 2],
    black: [u16; 4],
    gains: [f32; 4],
) -> Option<Vec<u16>> {
    let Window {
        stride,
        top,
        left,
        width,
        height,
    } = window;
    assert!(left + width <= stride && (top + height) * stride <= sensor.len());
    let mut out = vec![0u16; width * height];
    let lit = out
        .par_chunks_mut(width)
        .enumerate()
        .map(|(row, out)| {
            let src = &sensor[(top + row) * stride + left..][..width];
            let c = pattern[row & 1].map(usize::from);
            scale_row(src, out, c.map(|c| black[c]), c.map(|c| gains[c]))
        })
        .reduce(|| false, |a, b| a | b);
    lit.then_some(out)
}

/// One row, whose even and odd pixels have the two black levels and gains. True if any pixel is
/// above black.
fn scale_row(src: &[u16], out: &mut [u16], black: [u16; 2], gain: [f32; 2]) -> bool {
    let scale = |v: u16, k: usize| {
        let v = v.saturating_sub(black[k]);
        // Clamped before the cast, so it truncates in range.
        (v, (v as f32 * gain[k]).min(65535.0) as i32 as u16)
    };
    let mut any = 0;
    let (pairs, last) = src.as_chunks::<2>();
    let (out_pairs, out_last) = out.as_chunks_mut::<2>();
    for (o, s) in out_pairs.iter_mut().zip(pairs) {
        let (a, b) = (scale(s[0], 0), scale(s[1], 1));
        any |= a.0 | b.0;
        *o = [a.1, b.1];
    }
    if let ([o], [s]) = (out_last, last) {
        let a = scale(*s, 0);
        any |= a.0;
        *o = a.1;
    }
    any != 0
}

/// The mosaic from 2x2 cells, `width.div_ceil(2)` per row, each holding its value of every
/// colour index.
pub fn from_cells(
    cells: &[[u16; 4]],
    width: usize,
    height: usize,
    pattern: [[u8; 2]; 2],
) -> Vec<u16> {
    let cell_width = width.div_ceil(2);
    assert_eq!(cells.len(), cell_width * height.div_ceil(2));
    let mut out = vec![0u16; width * height];
    out.par_chunks_mut(width)
        .enumerate()
        .for_each(|(row, out)| {
            let cells = &cells[row / 2 * cell_width..][..cell_width];
            let c = pattern[row & 1].map(usize::from);
            for (o, cell) in out.chunks_mut(2).zip(cells) {
                for (o, c) in o.iter_mut().zip(c) {
                    *o = cell[c];
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_values_scale_and_clip() {
        // 5 x 2 visible pixels inside a 7-wide readout, at (1, 1); colours 0 1 / 3 2.
        let mut sensor = vec![9999u16; 21];
        sensor[8..13].copy_from_slice(&[90, 100, 101, 300, 60000]);
        sensor[15..20].copy_from_slice(&[100, 110, 100, 120, 100]);
        let w = Window {
            stride: 7,
            top: 1,
            left: 1,
            width: 5,
            height: 2,
        };
        let got = from_sensor(
            &sensor,
            w,
            [[0, 1], [3, 2]],
            [100, 50, 110, 0],
            [2.5, 1.0, 3.0, 4.0],
        );
        assert_eq!(got.unwrap(), [0, 50, 2, 250, 65535, 400, 0, 400, 30, 400]);
        let dark = from_sensor(&sensor, w, [[0, 1], [3, 2]], [60000; 4], [1.0; 4]);
        assert_eq!(dark, None);
    }

    #[test]
    fn missing_greens_take_defaults() {
        assert_eq!(gains([2.0, 1.0, 1.5, 0.0], 65535), [2.0, 1.0, 1.5, 1.0]);
        assert_eq!(gains([2.0, 0.0, 4.0, 0.0], 65535), [2.0, 1.0, 4.0, 1.0]);
        assert_eq!(gains([2.0, 1.0, 1.5, 0.0], 0), [1.0; 4]);
    }

    #[test]
    fn cells_unfold_to_pixels() {
        let cells = [[1, 2, 3, 4], [5, 6, 7, 8]];
        assert_eq!(
            from_cells(&cells, 3, 2, [[0, 1], [3, 2]]),
            [1, 2, 5, 4, 3, 8]
        );
        assert_eq!(from_cells(&cells, 3, 1, [[2, 3], [1, 0]]), [3, 4, 7]);
    }
}
