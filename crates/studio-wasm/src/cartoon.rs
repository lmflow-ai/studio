//! Cartoonization branch-and-merge LMFlow DAG kernels:
//!
//!   rgba --+--> StudioEdgeSmooth --> StudioCelPosterize --+--> StudioCartoonMerge --> out
//!          +--> StudioRgbaToGray --> StudioEdgeInk -------+

use lmflow::packet::type_id;
use lmflow::{Kernel, KernelContract, KernelCtx, Result};

use crate::buffer::{clamp_u8, make_gray, make_rgba, parse_hex_rgb, read_gray, read_rgba};

/// Fast separable edge-preserving bilateral filter (O(W * H * radius) per pass).
#[derive(Default)]
pub struct StudioEdgeSmooth {
    radius: usize,
    sigma_color: f32,
    passes: usize,
}

impl Kernel for StudioEdgeSmooth {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.radius = cc.option_i64("radius", 4).clamp(1, 8) as usize;
        self.sigma_color = cc.option_f64("sigma_color", 32.0).clamp(6.0, 120.0) as f32;
        self.passes = cc.option_i64("passes", 2).clamp(1, 4) as usize;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioEdgeSmooth: missing input 0"))?;
        let (w, h, src) = read_rgba(pkt)?;
        let r = self.radius as isize;
        let sigma_s = (self.radius as f32 * 0.85).max(1.0);
        let inv_2s2 = 0.5 / (sigma_s * sigma_s);
        let inv_2c2 = 0.5 / (self.sigma_color * self.sigma_color);

        let spatial: Vec<f32> = (-r..=r)
            .map(|d| (-(d * d) as f32 * inv_2s2).exp())
            .collect();

        // Precompute range-weight LUT indexed by Manhattan RGB diff (0..=765).
        let mut range_lut = [0.0f32; 766];
        for (diff, slot) in range_lut.iter_mut().enumerate() {
            let df = diff as f32 * 0.577_350_3; // normalize ~Euclidean
            *slot = (-(df * df) * inv_2c2).exp();
        }

        let mut cur = src.to_vec();
        let mut tmp = vec![0u8; w * h * 4];
        let wi = w as isize;
        let hi = h as isize;

        for _ in 0..self.passes {
            // Horizontal pass: cur -> tmp
            for y in 0..h {
                let row = y * w * 4;
                for x in 0..w {
                    let ci = row + x * 4;
                    let cr = cur[ci] as i32;
                    let cg = cur[ci + 1] as i32;
                    let cb = cur[ci + 2] as i32;
                    let mut wr = 0.0f32;
                    let mut wg = 0.0f32;
                    let mut wb = 0.0f32;
                    let mut wsum = 0.0f32;
                    let xi = x as isize;
                    for (k, d) in (-r..=r).enumerate() {
                        let nx = (xi + d).clamp(0, wi - 1) as usize;
                        let ni = row + nx * 4;
                        let nr = cur[ni] as i32;
                        let ng = cur[ni + 1] as i32;
                        let nb = cur[ni + 2] as i32;
                        let diff = ((cr - nr).abs() + (cg - ng).abs() + (cb - nb).abs()) as usize;
                        let wt = spatial[k] * range_lut[diff];
                        wr += nr as f32 * wt;
                        wg += ng as f32 * wt;
                        wb += nb as f32 * wt;
                        wsum += wt;
                    }
                    let inv = 1.0 / wsum.max(1e-6);
                    tmp[ci] = clamp_u8(wr * inv);
                    tmp[ci + 1] = clamp_u8(wg * inv);
                    tmp[ci + 2] = clamp_u8(wb * inv);
                    tmp[ci + 3] = cur[ci + 3];
                }
            }

            // Vertical pass: tmp -> cur
            for y in 0..h {
                let yi = y as isize;
                for x in 0..w {
                    let ci = (y * w + x) * 4;
                    let cr = tmp[ci] as i32;
                    let cg = tmp[ci + 1] as i32;
                    let cb = tmp[ci + 2] as i32;
                    let mut wr = 0.0f32;
                    let mut wg = 0.0f32;
                    let mut wb = 0.0f32;
                    let mut wsum = 0.0f32;
                    for (k, d) in (-r..=r).enumerate() {
                        let ny = (yi + d).clamp(0, hi - 1) as usize;
                        let ni = (ny * w + x) * 4;
                        let nr = tmp[ni] as i32;
                        let ng = tmp[ni + 1] as i32;
                        let nb = tmp[ni + 2] as i32;
                        let diff = ((cr - nr).abs() + (cg - ng).abs() + (cb - nb).abs()) as usize;
                        let wt = spatial[k] * range_lut[diff];
                        wr += nr as f32 * wt;
                        wg += ng as f32 * wt;
                        wb += nb as f32 * wt;
                        wsum += wt;
                    }
                    let inv = 1.0 / wsum.max(1e-6);
                    cur[ci] = clamp_u8(wr * inv);
                    cur[ci + 1] = clamp_u8(wg * inv);
                    cur[ci + 2] = clamp_u8(wb * inv);
                    cur[ci + 3] = tmp[ci + 3];
                }
            }
        }

        cc.emit(0, make_rgba(w, h, &cur)?)
    }
}

/// Smooth cel-shading posterization + saturation boost for anime / comic fills.
#[derive(Default)]
pub struct StudioCelPosterize {
    levels: f32,
    saturation: f32,
    softness: f32,
}

impl Kernel for StudioCelPosterize {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.levels = cc.option_i64("levels", 6).clamp(3, 16) as f32;
        self.saturation = cc.option_f64("saturation", 1.28).clamp(0.5, 2.2) as f32;
        self.softness = cc.option_f64("softness", 0.22).clamp(0.02, 0.5) as f32;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioCelPosterize: missing input 0"))?;
        let (w, h, src) = read_rgba(pkt)?;
        let mut out = vec![0u8; w * h * 4];
        let step = 1.0 / (self.levels - 1.0).max(1.0);

        for (spx, dpx) in src.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
            let mut r = spx[0] as f32 / 255.0;
            let mut g = spx[1] as f32 / 255.0;
            let mut b = spx[2] as f32 / 255.0;

            // Boost saturation around perceptual luminance
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            r = (luma + (r - luma) * self.saturation).clamp(0.0, 1.0);
            g = (luma + (g - luma) * self.saturation).clamp(0.0, 1.0);
            b = (luma + (b - luma) * self.saturation).clamp(0.0, 1.0);

            // Soft-stepped cel luminance quantization (avoids harsh noisy staircasing)
            let new_luma = (0.299 * r + 0.587 * g + 0.114 * b).clamp(1e-4, 1.0);
            let scaled = new_luma / step;
            let floor_v = scaled.floor();
            let frac = scaled - floor_v;
            // Smoothstep near band center so bands stay flat while edges transition cleanly
            let edge = ((frac - (0.5 - self.softness)) / (2.0 * self.softness)).clamp(0.0, 1.0);
            let smooth = edge * edge * (3.0 - 2.0 * edge);
            let q_luma = ((floor_v + smooth) * step).clamp(0.0, 1.0);

            let ratio = q_luma / new_luma;
            dpx[0] = clamp_u8((r * ratio).clamp(0.0, 1.0) * 255.0);
            dpx[1] = clamp_u8((g * ratio).clamp(0.0, 1.0) * 255.0);
            dpx[2] = clamp_u8((b * ratio).clamp(0.0, 1.0) * 255.0);
            dpx[3] = spx[3];
        }

        cc.emit(0, make_rgba(w, h, &out)?)
    }
}

/// Convert RGBA8 to single-channel perceptual grayscale `[H, W]`.
#[derive(Default)]
pub struct StudioRgbaToGray;

impl Kernel for StudioRgbaToGray {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioRgbaToGray: missing input 0"))?;
        let (w, h, src) = read_rgba(pkt)?;
        let mut gray = vec![0u8; w * h];
        for (px, dst) in src.chunks_exact(4).zip(gray.iter_mut()) {
            let y = (77 * px[0] as u32 + 150 * px[1] as u32 + 29 * px[2] as u32) >> 8;
            *dst = y as u8;
        }
        cc.emit(0, make_gray(w, h, &gray)?)
    }
}

/// Extract clean anti-aliased ink edges from grayscale via 3x3 Gaussian blur + Sobel + dilation.
/// Output mask: `255` = clean paper, `0` = full ink line.
#[derive(Default)]
pub struct StudioEdgeInk {
    threshold: f32,
    edge_strength: f32,
    ink_width: usize,
}

impl Kernel for StudioEdgeInk {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.threshold = cc.option_f64("threshold", 28.0).clamp(5.0, 140.0) as f32;
        self.edge_strength = cc.option_f64("edge_strength", 0.9).clamp(0.0, 2.0) as f32;
        self.ink_width = cc.option_i64("ink_width", 1).clamp(1, 3) as usize;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioEdgeInk: missing input 0"))?;
        let (w, h, src) = read_gray(pkt)?;

        // Step 1: Light 3x3 Gaussian denoise
        let mut blurred = vec![0.0f32; w * h];
        let wi = w as isize;
        let hi = h as isize;
        for y in 0..h {
            let ym = (y as isize - 1).max(0) as usize;
            let yp = (y as isize + 1).min(hi - 1) as usize;
            for x in 0..w {
                let xm = (x as isize - 1).max(0) as usize;
                let xp = (x as isize + 1).min(wi - 1) as usize;
                let sum = src[ym * w + xm] as f32
                    + 2.0 * src[ym * w + x] as f32
                    + src[ym * w + xp] as f32
                    + 2.0 * src[y * w + xm] as f32
                    + 4.0 * src[y * w + x] as f32
                    + 2.0 * src[y * w + xp] as f32
                    + src[yp * w + xm] as f32
                    + 2.0 * src[yp * w + x] as f32
                    + src[yp * w + xp] as f32;
                blurred[y * w + x] = sum * (1.0 / 16.0);
            }
        }

        // Step 2: Sobel gradient magnitude -> ink darkness in [0, 1]
        let mut ink = vec![0.0f32; w * h];
        let low = self.threshold * 0.55;
        let high = (self.threshold * 2.1).max(low + 8.0);
        let inv_span = 1.0 / (high - low);

        for y in 0..h {
            let ym = (y as isize - 1).max(0) as usize;
            let yp = (y as isize + 1).min(hi - 1) as usize;
            for x in 0..w {
                let xm = (x as isize - 1).max(0) as usize;
                let xp = (x as isize + 1).min(wi - 1) as usize;
                let tl = blurred[ym * w + xm];
                let tc = blurred[ym * w + x];
                let tr = blurred[ym * w + xp];
                let ml = blurred[y * w + xm];
                let mr = blurred[y * w + xp];
                let bl = blurred[yp * w + xm];
                let bc = blurred[yp * w + x];
                let br = blurred[yp * w + xp];

                let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
                let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
                let mag = (gx * gx + gy * gy).sqrt() * 0.25;
                let t = ((mag - low) * inv_span).clamp(0.0, 1.0);
                // Smoothstep ramp for clean anti-aliased ink edges
                let smooth = t * t * (3.0 - 2.0 * t);
                ink[y * w + x] = (smooth * self.edge_strength).clamp(0.0, 1.0);
            }
        }

        // Step 3: Optional ink thickening (max-filter dilation)
        if self.ink_width > 1 {
            let rad = (self.ink_width - 1) as isize;
            let mut dilated = vec![0.0f32; w * h];
            for y in 0..h {
                let yi = y as isize;
                for x in 0..w {
                    let xi = x as isize;
                    let mut mx = 0.0f32;
                    for dy in -rad..=rad {
                        let ny = (yi + dy).clamp(0, hi - 1) as usize;
                        for dx in -rad..=rad {
                            let nx = (xi + dx).clamp(0, wi - 1) as usize;
                            mx = mx.max(ink[ny * w + nx]);
                        }
                    }
                    dilated[y * w + x] = mx;
                }
            }
            ink = dilated;
        }

        // Encode paper=255, full_ink=0
        let mut mask = vec![255u8; w * h];
        for (dst, &v) in mask.iter_mut().zip(ink.iter()) {
            *dst = clamp_u8((1.0 - v) * 255.0);
        }

        cc.emit(0, make_gray(w, h, &mask)?)
    }
}

/// Two-input LMFlow merge kernel: blends cel-shaded color (port 0) with ink edges (port 1).
#[derive(Default)]
pub struct StudioCartoonMerge {
    ink_opacity: f32,
    ink_rgb: [f32; 3],
}

impl Kernel for StudioCartoonMerge {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.ink_opacity = cc.option_f64("ink_opacity", 0.92).clamp(0.0, 1.0) as f32;
        let rgb = parse_hex_rgb(cc.option_str("ink_color", "#18181f"), [24, 24, 31]);
        self.ink_rgb = [rgb[0] as f32, rgb[1] as f32, rgb[2] as f32];
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let cel_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioCartoonMerge: missing cel input 0"))?;
        let edge_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioCartoonMerge: missing edge input 1"))?;
        let (w, h, cel) = read_rgba(cel_pkt)?;
        let (ew, eh, edges) = read_gray(edge_pkt)?;
        if w != ew || h != eh {
            return Err(cc.fail(&format!(
                "StudioCartoonMerge: dimension mismatch cel={}x{} vs edges={}x{}",
                w, h, ew, eh
            )));
        }

        let mut out = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            let p = i * 4;
            let ink_amt = (1.0 - edges[i] as f32 / 255.0) * self.ink_opacity;
            let keep = 1.0 - ink_amt;
            out[p] = clamp_u8(cel[p] as f32 * keep + self.ink_rgb[0] * ink_amt);
            out[p + 1] = clamp_u8(cel[p + 1] as f32 * keep + self.ink_rgb[1] * ink_amt);
            out[p + 2] = clamp_u8(cel[p + 2] as f32 * keep + self.ink_rgb[2] * ink_amt);
            out[p + 3] = cel[p + 3];
        }

        cc.emit(0, make_rgba(w, h, &out)?)
    }
}
