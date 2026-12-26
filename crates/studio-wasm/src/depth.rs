//! Monocular Depth-of-Field (Depth Bokeh) LMFlow kernels:
//!   - StudioDepthNormalize: percentile normalize raw AI depth + bilinear upsample + GuidedFilter edge alignment
//!   - StudioDepthBokeh: multi-layer Circle-of-Confusion optical bokeh + portrait pop + depth fog + tilt-shift

use lmflow::packet::type_id;
use lmflow::{Kernel, KernelContract, KernelCtx, Result};

use crate::buffer::{
    clamp_u8, make_gray, make_rgba, parse_hex_rgb, read_f32_tensor, read_gray, read_rgba,
};
use crate::matting::box_mean;

/// Normalize raw Depth Anything V2 disparity ([1, 1, dh, dw] F32) into edge-aligned [H, W] U8 depth map.
pub struct StudioDepthNormalize {
    target_w: usize,
    target_h: usize,
    guided_radius: usize,
    eps: f32,
    invert: bool,
}

impl Default for StudioDepthNormalize {
    fn default() -> Self {
        Self {
            target_w: 0,
            target_h: 0,
            guided_radius: 4,
            eps: 0.002,
            invert: false,
        }
    }
}

impl Kernel for StudioDepthNormalize {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.target_w = cc.option_i64("target_width", 0).max(0) as usize;
        self.target_h = cc.option_i64("target_height", 0).max(0) as usize;
        self.guided_radius = cc.option_i64("guided_radius", 4).clamp(0, 12) as usize;
        self.eps = cc.option_f64("eps", 0.002).clamp(1e-5, 0.2) as f32;
        self.invert = cc.option_bool("invert", false);
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let rgba_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioDepthNormalize: missing input 0 (rgba)"))?;
        let depth_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioDepthNormalize: missing input 1 (raw depth)"))?;
        let ts = rgba_pkt.timestamp();

        let (rw, rh, rgba) = read_rgba(rgba_pkt)?;
        let (dims, raw) = read_f32_tensor(depth_pkt)?;
        let dh = dims[2];
        let dw = dims[3];
        let tw = if self.target_w > 0 { self.target_w } else { rw };
        let th = if self.target_h > 0 { self.target_h } else { rh };

        // 1. Robust [p1, p99] percentile normalization on raw depth
        let raw_len = (dw * dh).min(raw.len());
        let step = (raw_len / 4096).max(1);
        let mut samples = Vec::with_capacity((raw_len + step - 1) / step);
        let mut idx = 0usize;
        while idx < raw_len {
            let v = raw[idx];
            if v.is_finite() {
                samples.push(v);
            }
            idx += step;
        }
        let (lo, hi) = if samples.len() >= 16 {
            samples.sort_by(|a, b| a.total_cmp(b));
            let p1 = samples[(samples.len() as f32 * 0.01) as usize];
            let p99 = samples[((samples.len() - 1) as f32 * 0.99) as usize];
            if (p99 - p1).abs() > 1e-6 {
                (p1, p99)
            } else {
                (*samples.first().unwrap_or(&0.0), *samples.last().unwrap_or(&1.0))
            }
        } else {
            (0.0f32, 1.0f32)
        };
        let inv_span = if (hi - lo).abs() > 1e-6 {
            1.0 / (hi - lo)
        } else {
            1.0
        };

        let mut norm_small = vec![0.0f32; dw * dh];
        for i in 0..raw_len {
            let mut v = ((raw[i] - lo) * inv_span).clamp(0.0, 1.0);
            if self.invert {
                v = 1.0 - v;
            }
            norm_small[i] = v;
        }

        // 2. Bilinear upsample to target resolution (tw, th)
        let n = tw * th;
        let mut depth_f = vec![0.0f32; n];
        let sx = dw as f32 / tw as f32;
        let sy = dh as f32 / th as f32;
        for y in 0..th {
            let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (dh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(dh - 1);
            let wy = fy - y0 as f32;
            let row0 = y0 * dw;
            let row1 = y1 * dw;
            let dst_row = y * tw;
            for x in 0..tw {
                let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (dw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(dw - 1);
                let wx = fx - x0 as f32;
                let v00 = norm_small[row0 + x0];
                let v10 = norm_small[row0 + x1];
                let v01 = norm_small[row1 + x0];
                let v11 = norm_small[row1 + x1];
                let top = v00 + (v10 - v00) * wx;
                let bot = v01 + (v11 - v01) * wx;
                depth_f[dst_row + x] = top + (bot - top) * wy;
            }
        }

        // 3. Edge-preserving GuidedFilter using luminance of RGBA so depth snaps cleanly to edges
        if self.guided_radius > 0 && rw == tw && rh == th {
            let mut guide = vec![0.0f32; n];
            let mut ii = vec![0.0f32; n];
            let mut ip = vec![0.0f32; n];
            for i in 0..n {
                let p4 = i * 4;
                let g = (0.299 * rgba[p4] as f32
                    + 0.587 * rgba[p4 + 1] as f32
                    + 0.114 * rgba[p4 + 2] as f32)
                    * (1.0 / 255.0);
                guide[i] = g;
                ii[i] = g * g;
                ip[i] = g * depth_f[i];
            }
            let r = self.guided_radius;
            let mut tmp = vec![0.0f32; n];
            let mut mean_i = vec![0.0f32; n];
            let mut mean_p = vec![0.0f32; n];
            let mut mean_ii = vec![0.0f32; n];
            let mut mean_ip = vec![0.0f32; n];
            box_mean(&guide, tw, th, r, &mut tmp, &mut mean_i);
            box_mean(&depth_f, tw, th, r, &mut tmp, &mut mean_p);
            box_mean(&ii, tw, th, r, &mut tmp, &mut mean_ii);
            box_mean(&ip, tw, th, r, &mut tmp, &mut mean_ip);

            let mut a = vec![0.0f32; n];
            let mut b = vec![0.0f32; n];
            for i in 0..n {
                let var_i = (mean_ii[i] - mean_i[i] * mean_i[i]).max(0.0);
                let cov_ip = mean_ip[i] - mean_i[i] * mean_p[i];
                let ai = cov_ip / (var_i + self.eps);
                a[i] = ai;
                b[i] = mean_p[i] - ai * mean_i[i];
            }
            let mut mean_a = vec![0.0f32; n];
            let mut mean_b = vec![0.0f32; n];
            box_mean(&a, tw, th, r, &mut tmp, &mut mean_a);
            box_mean(&b, tw, th, r, &mut tmp, &mut mean_b);
            for i in 0..n {
                depth_f[i] = (mean_a[i] * guide[i] + mean_b[i]).clamp(0.0, 1.0);
            }
        }

        let mut depth_u8 = vec![0u8; n];
        for i in 0..n {
            depth_u8[i] = clamp_u8(depth_f[i] * 255.0);
        }

        cc.emit(0, make_gray(tw, th, &depth_u8)?.at(ts))?;
        Ok(())
    }
}

/// Multi-layer Circle-of-Confusion optical depth-of-field composer.
pub struct StudioDepthBokeh {
    focus_depth: f32,
    focus_range: f32,
    aperture: f32,
    bokeh_mode: String,
    highlight_boost: f32,
    fog_rgb: [f32; 3],
}

impl Default for StudioDepthBokeh {
    fn default() -> Self {
        Self {
            focus_depth: 0.78,
            focus_range: 0.14,
            aperture: 14.0,
            bokeh_mode: "optical".to_string(),
            highlight_boost: 0.35,
            fog_rgb: [219.0, 234.0, 254.0],
        }
    }
}

fn blur_rgb_2pass(
    r_ch: &[f32],
    g_ch: &[f32],
    b_ch: &[f32],
    w: usize,
    h: usize,
    radius: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    if radius == 0 {
        return (r_ch.to_vec(), g_ch.to_vec(), b_ch.to_vec());
    }
    let n = w * h;
    let mut tmp = vec![0.0f32; n];
    let mut mid = vec![0.0f32; n];
    let mut br = vec![0.0f32; n];
    let mut bg = vec![0.0f32; n];
    let mut bb = vec![0.0f32; n];
    box_mean(r_ch, w, h, radius, &mut tmp, &mut mid);
    box_mean(&mid, w, h, radius, &mut tmp, &mut br);
    box_mean(g_ch, w, h, radius, &mut tmp, &mut mid);
    box_mean(&mid, w, h, radius, &mut tmp, &mut bg);
    box_mean(b_ch, w, h, radius, &mut tmp, &mut mid);
    box_mean(&mid, w, h, radius, &mut tmp, &mut bb);
    (br, bg, bb)
}

impl Kernel for StudioDepthBokeh {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.focus_depth = cc.option_f64("focus_depth", 0.78).clamp(0.0, 1.0) as f32;
        self.focus_range = cc.option_f64("focus_range", 0.14).clamp(0.02, 0.45) as f32;
        self.aperture = cc.option_f64("aperture", 14.0).clamp(0.0, 28.0) as f32;
        self.bokeh_mode = cc.option_str("bokeh_mode", "optical").to_lowercase();
        self.highlight_boost = cc.option_f64("highlight_boost", 0.35).clamp(0.0, 1.0) as f32;
        let fc = parse_hex_rgb(cc.option_str("fog_color", "#dbeafe"), [219, 234, 254]);
        self.fog_rgb = [fc[0] as f32, fc[1] as f32, fc[2] as f32];
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let rgba_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioDepthBokeh: missing input 0 (rgba)"))?;
        let depth_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioDepthBokeh: missing input 1 (depth_map)"))?;
        let ts = rgba_pkt.timestamp();

        let (w, h, rgba) = read_rgba(rgba_pkt)?;
        let (_dw, _dh, depth_u8) = read_gray(depth_pkt)?;
        let n = w * h;

        let mut r0 = vec![0.0f32; n];
        let mut g0 = vec![0.0f32; n];
        let mut b0 = vec![0.0f32; n];
        let mut r_hi = vec![0.0f32; n];
        let mut g_hi = vec![0.0f32; n];
        let mut b_hi = vec![0.0f32; n];

        let boost = self.highlight_boost * 0.65;
        for i in 0..n {
            let p = i * 4;
            let rv = rgba[p] as f32;
            let gv = rgba[p + 1] as f32;
            let bv = rgba[p + 2] as f32;
            r0[i] = rv;
            g0[i] = gv;
            b0[i] = bv;
            if boost > 0.001 {
                let lum = (0.299 * rv + 0.587 * gv + 0.114 * bv) * (1.0 / 255.0);
                let hi = ((lum - 0.72) / 0.28).clamp(0.0, 1.0);
                let gain = 1.0 + hi * hi * boost;
                r_hi[i] = rv * gain;
                g_hi[i] = gv * gain;
                b_hi[i] = bv * gain;
            } else {
                r_hi[i] = rv;
                g_hi[i] = gv;
                b_hi[i] = bv;
            }
        }

        let r_max = self.aperture.round() as usize;
        let rad1 = ((self.aperture * 0.28).round() as usize).max(usize::from(r_max > 0));
        let rad2 = ((self.aperture * 0.60).round() as usize).max(rad1);
        let rad3 = r_max;

        let (r1, g1, b1) = blur_rgb_2pass(&r_hi, &g_hi, &b_hi, w, h, rad1);
        let (r2, g2, b2) = blur_rgb_2pass(&r_hi, &g_hi, &b_hi, w, h, rad2);
        let (r3, g3, b3) = blur_rgb_2pass(&r_hi, &g_hi, &b_hi, w, h, rad3);

        let inv_span = 1.0 / (1.0 - self.focus_range).max(0.08);
        let is_portrait_pop = self.bokeh_mode == "portrait_pop";
        let is_depth_fog = self.bokeh_mode == "depth_fog";
        let is_tilt_shift = self.bokeh_mode == "tilt_shift";
        let inv_h = 1.0 / (h.max(1) as f32);

        let mut out = vec![0u8; n * 4];
        for y in 0..h {
            let yn = (y as f32 + 0.5) * inv_h;
            let row = y * w;
            for x in 0..w {
                let i = row + x;
                let d = depth_u8[i] as f32 * (1.0 / 255.0);

                let raw_dist = if is_tilt_shift {
                    let band_dist = (yn - (1.0 - self.focus_depth)).abs();
                    let depth_dist = (d - self.focus_depth).abs();
                    band_dist * 0.72 + depth_dist * 0.28
                } else {
                    (d - self.focus_depth).abs()
                };

                let t = ((raw_dist - self.focus_range * 0.5) * inv_span * 1.45).clamp(0.0, 1.0);
                let coc = t * t * (3.0 - 2.0 * t);

                let scaled = coc * 3.0;
                let (mut rr, mut gg, mut bb) = if scaled <= 1.0 {
                    let f = scaled;
                    (
                        r0[i] + (r1[i] - r0[i]) * f,
                        g0[i] + (g1[i] - g0[i]) * f,
                        b0[i] + (b1[i] - b0[i]) * f,
                    )
                } else if scaled <= 2.0 {
                    let f = scaled - 1.0;
                    (
                        r1[i] + (r2[i] - r1[i]) * f,
                        g1[i] + (g2[i] - g1[i]) * f,
                        b1[i] + (b2[i] - b1[i]) * f,
                    )
                } else {
                    let f = (scaled - 2.0).clamp(0.0, 1.0);
                    (
                        r2[i] + (r3[i] - r2[i]) * f,
                        g2[i] + (g3[i] - g2[i]) * f,
                        b2[i] + (b3[i] - b2[i]) * f,
                    )
                };

                if is_portrait_pop {
                    let in_focus = 1.0 - coc;
                    let lum = 0.299 * rr + 0.587 * gg + 0.114 * bb;
                    let sat_gain = 1.0 + in_focus * 0.10 - coc * 0.14;
                    let bri_gain = 1.0 + in_focus * 0.04 - coc * 0.10;
                    rr = (lum + (rr - lum) * sat_gain) * bri_gain;
                    gg = (lum + (gg - lum) * sat_gain) * bri_gain;
                    bb = (lum + (bb - lum) * sat_gain) * (bri_gain + coc * 0.03);
                } else if is_depth_fog {
                    let far = (1.0 - d).clamp(0.0, 1.0);
                    let fog = (far * far * 0.52).clamp(0.0, 0.58);
                    rr = rr * (1.0 - fog) + self.fog_rgb[0] * fog;
                    gg = gg * (1.0 - fog) + self.fog_rgb[1] * fog;
                    bb = bb * (1.0 - fog) + self.fog_rgb[2] * fog;
                }

                let p = i * 4;
                out[p] = clamp_u8(rr);
                out[p + 1] = clamp_u8(gg);
                out[p + 2] = clamp_u8(bb);
                out[p + 3] = rgba[p + 3];
            }
        }

        cc.emit(0, make_rgba(w, h, &out)?.at(ts))?;
        Ok(())
    }
}
