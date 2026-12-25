//! Pixel-art LMFlow kernels:
//!   `StudioDownsample` -> `StudioPaletteQuantize` -> `StudioNearestUpscale`

use lmflow::packet::type_id;
use lmflow::{Kernel, KernelContract, KernelCtx, Result};

use crate::buffer::{clamp_u8, make_rgba, read_rgba};

/// 4x4 Bayer ordered dithering threshold matrix normalized to `[-0.5, 0.5)`.
const BAYER_4X4: [[f32; 4]; 4] = [
    [0.0 / 16.0 - 0.5, 8.0 / 16.0 - 0.5, 2.0 / 16.0 - 0.5, 10.0 / 16.0 - 0.5],
    [12.0 / 16.0 - 0.5, 4.0 / 16.0 - 0.5, 14.0 / 16.0 - 0.5, 6.0 / 16.0 - 0.5],
    [3.0 / 16.0 - 0.5, 11.0 / 16.0 - 0.5, 1.0 / 16.0 - 0.5, 9.0 / 16.0 - 0.5],
    [15.0 / 16.0 - 0.5, 7.0 / 16.0 - 0.5, 13.0 / 16.0 - 0.5, 5.0 / 16.0 - 0.5],
];

const PALETTE_GAMEBOY: &[[u8; 3]] = &[
    [15, 56, 15],
    [48, 98, 48],
    [139, 172, 15],
    [155, 188, 15],
];

const PALETTE_PICO8: &[[u8; 3]] = &[
    [0, 0, 0],
    [29, 43, 83],
    [126, 37, 83],
    [0, 135, 81],
    [171, 82, 54],
    [95, 87, 79],
    [194, 195, 199],
    [255, 241, 232],
    [255, 0, 77],
    [255, 163, 0],
    [255, 236, 39],
    [0, 228, 54],
    [41, 173, 255],
    [131, 118, 156],
    [255, 119, 168],
    [255, 204, 170],
];

const PALETTE_NES: &[[u8; 3]] = &[
    [12, 12, 12],
    [0, 62, 138],
    [118, 22, 14],
    [24, 108, 32],
    [156, 86, 18],
    [104, 68, 252],
    [216, 40, 0],
    [0, 168, 68],
    [60, 188, 252],
    [252, 152, 56],
    [248, 216, 120],
    [184, 248, 24],
    [248, 120, 248],
    [124, 124, 124],
    [188, 188, 188],
    [248, 248, 248],
];

const PALETTE_CYBERPUNK: &[[u8; 3]] = &[
    [11, 9, 24],
    [26, 20, 56],
    [59, 29, 104],
    [121, 30, 148],
    [224, 38, 138],
    [255, 94, 156],
    [255, 180, 71],
    [252, 238, 115],
    [18, 214, 223],
    [34, 139, 230],
    [166, 240, 255],
    [245, 246, 255],
];

const PALETTE_PASTEL: &[[u8; 3]] = &[
    [47, 45, 64],
    [95, 89, 122],
    [156, 137, 184],
    [240, 166, 202],
    [255, 200, 221],
    [255, 229, 217],
    [255, 214, 165],
    [253, 255, 182],
    [202, 255, 191],
    [155, 246, 255],
    [160, 196, 255],
    [250, 248, 245],
];

const PALETTE_VAPORWAVE: &[[u8; 3]] = &[
    [26, 16, 51],
    [67, 35, 113],
    [156, 54, 181],
    [255, 107, 157],
    [255, 184, 108],
    [100, 223, 223],
    [160, 231, 229],
    [255, 245, 247],
];

const PALETTE_WARM: &[[u8; 3]] = &[
    [28, 20, 18],
    [74, 46, 36],
    [138, 80, 52],
    [199, 125, 76],
    [234, 182, 118],
    [246, 226, 184],
    [253, 248, 236],
];

const PALETTE_MONO: &[[u8; 3]] = &[
    [16, 16, 20],
    [88, 90, 98],
    [172, 174, 180],
    [244, 242, 236],
];

/// Box-downsample RGBA8 image into a crisp pixel-art grid `[gh, gw, 4]`.
#[derive(Default)]
pub struct StudioDownsample {
    pixel_size: usize,
}

impl Kernel for StudioDownsample {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let bs = cc.option_i64("block_size", -1);
        let ps = if bs > 0 { bs } else { cc.option_i64("pixel_size", 8) };
        self.pixel_size = ps.clamp(2, 64) as usize;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioDownsample: missing input 0"))?;
        let (w, h, src) = read_rgba(pkt)?;
        let ps = self.pixel_size.min(w.max(1)).min(h.max(1)).max(1);
        let gw = w.div_ceil(ps);
        let gh = h.div_ceil(ps);
        let mut out = vec![0u8; gw * gh * 4];

        for gy in 0..gh {
            let y0 = gy * ps;
            let y1 = (y0 + ps).min(h);
            for gx in 0..gw {
                let x0 = gx * ps;
                let x1 = (x0 + ps).min(w);
                let mut sr = 0u64;
                let mut sg = 0u64;
                let mut sb = 0u64;
                let mut sa = 0u64;
                let mut count = 0u64;
                for y in y0..y1 {
                    let row = y * w * 4;
                    for x in x0..x1 {
                        let i = row + x * 4;
                        let a = src[i + 3] as u64;
                        sr += src[i] as u64;
                        sg += src[i + 1] as u64;
                        sb += src[i + 2] as u64;
                        sa += a;
                        count += 1;
                    }
                }
                let dst = (gy * gw + gx) * 4;
                out[dst] = (sr / count) as u8;
                out[dst + 1] = (sg / count) as u8;
                out[dst + 2] = (sb / count) as u8;
                out[dst + 3] = (sa / count) as u8;
            }
        }

        cc.emit(0, make_rgba(gw, gh, &out)?)
    }
}

/// Extract an adaptive N-color palette using Median-Cut on downsampled pixels.
fn median_cut_palette(rgba: &[u8], max_colors: usize) -> Vec<[u8; 3]> {
    let mut pixels: Vec<[u8; 3]> = rgba
        .chunks_exact(4)
        .filter(|px| px[3] > 16)
        .map(|px| [px[0], px[1], px[2]])
        .collect();

    if pixels.is_empty() {
        return vec![[0, 0, 0], [255, 255, 255]];
    }

    let mut boxes: Vec<Vec<[u8; 3]>> = vec![pixels.split_off(0)];
    let target = max_colors.clamp(2, 64);

    while boxes.len() < target {
        // Pick the bucket with largest weighted channel range & at least 2 pixels.
        let mut best_idx = None;
        let mut best_score = 0usize;
        let mut best_channel = 0usize;

        for (idx, b) in boxes.iter().enumerate() {
            if b.len() < 2 {
                continue;
            }
            let (mut rmin, mut rmax) = (255u8, 0u8);
            let (mut gmin, mut gmax) = (255u8, 0u8);
            let (mut bmin, mut bmax) = (255u8, 0u8);
            for p in b {
                rmin = rmin.min(p[0]);
                rmax = rmax.max(p[0]);
                gmin = gmin.min(p[1]);
                gmax = gmax.max(p[1]);
                bmin = bmin.min(p[2]);
                bmax = bmax.max(p[2]);
            }
            let rr = (rmax - rmin) as usize * 3;
            let gr = (gmax - gmin) as usize * 4;
            let br = (bmax - bmin) as usize * 2;
            let (ch, range) = if gr >= rr && gr >= br {
                (1, gr)
            } else if rr >= br {
                (0, rr)
            } else {
                (2, br)
            };
            let score = range * (b.len().ilog2() as usize + 1);
            if score > best_score {
                best_score = score;
                best_idx = Some(idx);
                best_channel = ch;
            }
        }

        let Some(idx) = best_idx else {
            break;
        };
        let mut bucket = boxes.swap_remove(idx);
        bucket.sort_unstable_by_key(|p| p[best_channel]);
        let mid = bucket.len() / 2;
        let right = bucket.split_off(mid);
        boxes.push(bucket);
        boxes.push(right);
    }

    boxes
        .into_iter()
        .map(|b| {
            let n = b.len().max(1) as u64;
            let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
            for p in b {
                sr += p[0] as u64;
                sg += p[1] as u64;
                sb += p[2] as u64;
            }
            [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8]
        })
        .collect()
}

#[inline]
fn nearest_palette_color(r: f32, g: f32, b: f32, palette: &[[u8; 3]]) -> [u8; 3] {
    let mut best = palette[0];
    let mut best_dist = f32::MAX;
    for &c in palette {
        let dr = r - c[0] as f32;
        let dg = g - c[1] as f32;
        let db = b - c[2] as f32;
        // Perceptual redmean-like weights
        let d = 2.0 * dr * dr + 4.0 * dg * dg + 3.0 * db * db;
        if d < best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

/// Quantize a downsampled pixel-art grid into an adaptive or retro palette with Bayer 4x4 dithering.
#[derive(Default)]
pub struct StudioPaletteQuantize {
    palette_name: String,
    colors: usize,
    dither: bool,
    dither_strength: f32,
}

impl Kernel for StudioPaletteQuantize {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.palette_name = cc.option_str("palette", "auto").to_lowercase();
        self.colors = cc.option_i64("colors", 16).clamp(2, 64) as usize;
        self.dither = cc.option_bool("dither", true);
        self.dither_strength = cc.option_f64("dither_strength", 0.35).clamp(0.0, 1.0) as f32;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioPaletteQuantize: missing input 0"))?;
        let (w, h, src) = read_rgba(pkt)?;

        let dynamic_palette: Vec<[u8; 3]>;
        let palette: &[[u8; 3]] = match self.palette_name.as_str() {
            "gameboy" => PALETTE_GAMEBOY,
            "pico8" => PALETTE_PICO8,
            "nes" => PALETTE_NES,
            "cyberpunk" => PALETTE_CYBERPUNK,
            "vaporwave" => PALETTE_VAPORWAVE,
            "warm" => PALETTE_WARM,
            "pastel" => PALETTE_PASTEL,
            "mono" => PALETTE_MONO,
            _ => {
                dynamic_palette = median_cut_palette(src, self.colors);
                &dynamic_palette
            }
        };

        // Adaptive dither amplitude scales gently with palette coarseness.
        let spread = if self.dither {
            let factor = (255.0 / (palette.len() as f32).cbrt().max(1.5)) * self.dither_strength;
            factor.clamp(0.0, 96.0)
        } else {
            0.0
        };

        let mut out = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let d = if spread > 0.0 {
                    BAYER_4X4[y & 3][x & 3] * spread
                } else {
                    0.0
                };
                let r = (src[i] as f32 + d).clamp(0.0, 255.0);
                let g = (src[i + 1] as f32 + d).clamp(0.0, 255.0);
                let b = (src[i + 2] as f32 + d).clamp(0.0, 255.0);
                let c = nearest_palette_color(r, g, b, palette);
                out[i] = c[0];
                out[i + 1] = c[1];
                out[i + 2] = c[2];
                out[i + 3] = src[i + 3];
            }
        }

        cc.emit(0, make_rgba(w, h, &out)?)
    }
}

/// Crisp nearest-neighbor upscale back to target resolution with optional subtle pixel grid lines.
#[derive(Default)]
pub struct StudioNearestUpscale {
    pixel_size: usize,
    target_width: usize,
    target_height: usize,
    grid_lines: f32,
}

impl Kernel for StudioNearestUpscale {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let bs = cc.option_i64("block_size", -1);
        let ps = if bs > 0 { bs } else { cc.option_i64("pixel_size", 8) };
        self.pixel_size = ps.clamp(2, 64) as usize;
        self.target_width = cc.option_i64("target_width", 0).max(0) as usize;
        self.target_height = cc.option_i64("target_height", 0).max(0) as usize;
        let gl_f = cc.option_f64("grid_lines", -1.0);
        self.grid_lines = if gl_f >= 0.0 {
            gl_f.clamp(0.0, 0.5) as f32
        } else if cc.option_bool("grid_lines", false) {
            0.22
        } else {
            0.0
        };
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioNearestUpscale: missing input 0"))?;
        let (gw, gh, src) = read_rgba(pkt)?;
        let ps = self.pixel_size.max(1);
        let out_w = if self.target_width > 0 {
            self.target_width
        } else {
            gw * ps
        };
        let out_h = if self.target_height > 0 {
            self.target_height
        } else {
            gh * ps
        };

        let mut out = vec![0u8; out_w * out_h * 4];
        let darken = 1.0 - self.grid_lines;
        let show_grid = self.grid_lines > 0.005 && ps >= 4;

        for y in 0..out_h {
            let gy = (y / ps).min(gh - 1);
            let y_border = show_grid && (y % ps == 0);
            for x in 0..out_w {
                let gx = (x / ps).min(gw - 1);
                let si = (gy * gw + gx) * 4;
                let di = (y * out_w + x) * 4;
                if y_border || (show_grid && x % ps == 0) {
                    out[di] = clamp_u8(src[si] as f32 * darken);
                    out[di + 1] = clamp_u8(src[si + 1] as f32 * darken);
                    out[di + 2] = clamp_u8(src[si + 2] as f32 * darken);
                    out[di + 3] = src[si + 3];
                } else {
                    out[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
        }

        cc.emit(0, make_rgba(out_w, out_h, &out)?)
    }
}
