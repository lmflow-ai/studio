//! Adaptive routing & feedback-loop image kernels for LMFlow Studio.
//!
//! Showcases first-class LMFlow graph primitives:
//!   - Packet metadata + native `type: route` conditional branching
//!   - `input_policy: { type: immediate }` branch joining
//!   - Native `back_edges` cyclic temporal / iterative feedback loops

use lmflow::{Error, Kernel, KernelCtx, Result};

use crate::buffer::{make_rgba, read_rgba};

#[inline]
fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0).round() as u8
}

#[inline]
fn rgb_to_luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
fn apply_vibrance(r: f32, g: f32, b: f32, amount: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let sat = if max_c > 1e-4 {
        (max_c - min_c) / max_c
    } else {
        0.0
    };
    let luma = rgb_to_luma(r, g, b);
    let gain = 1.0 + amount * (1.0 - sat * 0.65);
    (
        (luma + (r - luma) * gain).clamp(0.0, 1.0),
        (luma + (g - luma) * gain).clamp(0.0, 1.0),
        (luma + (b - luma) * gain).clamp(0.0, 1.0),
    )
}

#[inline]
fn shift_hue_rgb(r: f32, g: f32, b: f32, deg: f32) -> (f32, f32, f32) {
    if deg.abs() < 0.01 {
        return (r, g, b);
    }
    let rad = deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let k = 1.0 / 3.0;
    let sq = (1.0f32 / 3.0).sqrt();
    let m00 = cos_a + (1.0 - cos_a) * k;
    let m01 = k * (1.0 - cos_a) - sq * sin_a;
    let m02 = k * (1.0 - cos_a) + sq * sin_a;
    let m10 = k * (1.0 - cos_a) + sq * sin_a;
    let m11 = cos_a + k * (1.0 - cos_a);
    let m12 = k * (1.0 - cos_a) - sq * sin_a;
    let m20 = k * (1.0 - cos_a) - sq * sin_a;
    let m21 = k * (1.0 - cos_a) + sq * sin_a;
    let m22 = cos_a + k * (1.0 - cos_a);
    (
        (m00 * r + m01 * g + m02 * b).clamp(0.0, 1.0),
        (m10 * r + m11 * g + m12 * b).clamp(0.0, 1.0),
        (m20 * r + m21 * g + m22 * b).clamp(0.0, 1.0),
    )
}

/// 1. Analyze global image telemetry and attach LMFlow Packet metadata without copying pixels.
#[derive(Default)]
pub struct StudioImageAnalyze;

impl Kernel for StudioImageAnalyze {
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let pkt = ctx
            .input(0)
            .ok_or_else(|| Error::InvalidArg("StudioImageAnalyze: missing input 0".into()))?;
        let (w, h, src) = read_rgba(pkt)?;
        let n = w * h;
        if n == 0 {
            return Err(Error::InvalidArg("StudioImageAnalyze: empty image".into()));
        }

        let stride = (n / 16384).max(1);
        let mut count = 0u64;
        let mut sum_l = 0.0f64;
        let mut sum_l2 = 0.0f64;
        let mut sum_sat = 0.0f64;
        let mut dark_cnt = 0u64;
        let mut bright_cnt = 0u64;

        let mut i = 0usize;
        while i < n {
            let p = i * 4;
            let r = src[p] as f64 / 255.0;
            let g = src[p + 1] as f64 / 255.0;
            let b = src[p + 2] as f64 / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = if max_c > 1e-6 {
                (max_c - min_c) / max_c
            } else {
                0.0
            };

            sum_l += luma;
            sum_l2 += luma * luma;
            sum_sat += sat;
            if luma < 0.25 {
                dark_cnt += 1;
            }
            if luma > 0.92 {
                bright_cnt += 1;
            }
            count += 1;
            i += stride;
        }

        let inv = 1.0 / (count.max(1) as f64);
        let mean_luma = sum_l * inv;
        let variance = (sum_l2 * inv - mean_luma * mean_luma).max(0.0);
        let contrast = variance.sqrt();
        let saturation = sum_sat * inv;
        let shadow_ratio = dark_cnt as f64 * inv;
        let highlight_clip = bright_cnt as f64 * inv;

        let out_pkt = pkt
            .clone()
            .with_metadata("mean_luma", (mean_luma * 1000.0).round() / 1000.0)
            .with_metadata("contrast", (contrast * 1000.0).round() / 1000.0)
            .with_metadata("saturation", (saturation * 1000.0).round() / 1000.0)
            .with_metadata("shadow_ratio", (shadow_ratio * 1000.0).round() / 1000.0)
            .with_metadata("highlight_clip", (highlight_clip * 1000.0).round() / 1000.0);

        ctx.emit(0, out_pkt)
    }
}

/// 2A. Low-light branch: nonlinear shadow lift + highlight roll-off + chromatic preservation.
#[derive(Default)]
pub struct StudioLowLightBoost;

impl Kernel for StudioLowLightBoost {
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let strength = ctx.option_f64("strength", 0.75).clamp(0.0, 1.5) as f32;
        let shadow_lift = ctx.option_f64("shadow_lift", 0.55).clamp(0.0, 1.0) as f32;
        let vibrance = ctx.option_f64("vibrance", 0.22).clamp(-0.5, 1.0) as f32;

        let pkt = ctx
            .input(0)
            .ok_or_else(|| Error::InvalidArg("StudioLowLightBoost: missing input 0".into()))?;
        let (w, h, src) = read_rgba(pkt)?;
        let mut out = vec![0u8; w * h * 4];

        let gamma = (1.0 / (1.0 + 0.95 * strength * shadow_lift)).clamp(0.38, 1.0);
        let gain = 1.0 + 0.35 * strength;
        let vib = vibrance * strength.min(1.0);

        for i in 0..(w * h) {
            let p = i * 4;
            let r0 = src[p] as f32 / 255.0;
            let g0 = src[p + 1] as f32 / 255.0;
            let b0 = src[p + 2] as f32 / 255.0;

            let l0 = rgb_to_luma(r0, g0, b0).max(1e-4);
            let l_lifted = (l0.powf(gamma) * gain).min(1.0);
            let l_soft = l_lifted / (1.0 + 0.25 * l_lifted) * 1.25;
            let ratio = (l_soft / l0).min(2.8);

            let r1 = (r0 * ratio).clamp(0.0, 1.0);
            let g1 = (g0 * ratio).clamp(0.0, 1.0);
            let b1 = (b0 * ratio).clamp(0.0, 1.0);

            let (r2, g2, b2) = apply_vibrance(r1, g1, b1, vib);
            out[p] = clamp_u8(r2 * 255.0);
            out[p + 1] = clamp_u8(g2 * 255.0);
            out[p + 2] = clamp_u8(b2 * 255.0);
            out[p + 3] = src[p + 3];
        }

        let mut out_pkt = make_rgba(w, h, &out)?.at(pkt.timestamp());
        for (k, v) in pkt.metadata() {
            out_pkt.set_metadata(k.clone(), v.clone());
        }
        out_pkt.set_metadata("route_branch", "night_boost");
        ctx.emit(0, out_pkt)
    }
}

/// 2B. Low-contrast branch: percentile histogram stretch + clarity + vibrance.
#[derive(Default)]
pub struct StudioAutoTone;

impl Kernel for StudioAutoTone {
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let strength = ctx.option_f64("strength", 0.75).clamp(0.0, 1.5) as f32;
        let vibrance = ctx.option_f64("vibrance", 0.28).clamp(-0.5, 1.0) as f32;

        let pkt = ctx
            .input(0)
            .ok_or_else(|| Error::InvalidArg("StudioAutoTone: missing input 0".into()))?;
        let (w, h, src) = read_rgba(pkt)?;
        let n = w * h;

        let mut hist = [0u32; 256];
        for i in 0..n {
            let p = i * 4;
            let l = ((src[p] as u32 * 54 + src[p + 1] as u32 * 183 + src[p + 2] as u32 * 19) >> 8)
                .min(255) as usize;
            hist[l] += 1;
        }
        let low_target = ((n as f32) * 0.02) as u32;
        let high_target = ((n as f32) * 0.98) as u32;
        let mut acc = 0u32;
        let mut lo = 0usize;
        let mut hi = 255usize;
        let mut found_lo = false;
        for (bin, &cnt) in hist.iter().enumerate() {
            acc += cnt;
            if !found_lo && acc >= low_target {
                lo = bin;
                found_lo = true;
            }
            if acc >= high_target {
                hi = bin;
                break;
            }
        }
        if hi <= lo + 8 {
            lo = 0;
            hi = 255;
        }
        let lo_f = lo as f32 / 255.0;
        let inv_span = 1.0 / ((hi - lo) as f32 / 255.0).max(0.05);
        let blend = (strength * 0.85).clamp(0.0, 1.0);
        let vib = vibrance * strength.min(1.0);

        let mut out = vec![0u8; n * 4];
        for i in 0..n {
            let p = i * 4;
            let r0 = src[p] as f32 / 255.0;
            let g0 = src[p + 1] as f32 / 255.0;
            let b0 = src[p + 2] as f32 / 255.0;

            let rs = ((r0 - lo_f) * inv_span).clamp(0.0, 1.0);
            let gs = ((g0 - lo_f) * inv_span).clamp(0.0, 1.0);
            let bs = ((b0 - lo_f) * inv_span).clamp(0.0, 1.0);

            let r1 = r0 + (rs - r0) * blend;
            let g1 = g0 + (gs - g0) * blend;
            let b1 = b0 + (bs - b0) * blend;

            let (r2, g2, b2) = apply_vibrance(r1, g1, b1, vib);
            out[p] = clamp_u8(r2 * 255.0);
            out[p + 1] = clamp_u8(g2 * 255.0);
            out[p + 2] = clamp_u8(b2 * 255.0);
            out[p + 3] = src[p + 3];
        }

        let mut out_pkt = make_rgba(w, h, &out)?.at(pkt.timestamp());
        for (k, v) in pkt.metadata() {
            out_pkt.set_metadata(k.clone(), v.clone());
        }
        out_pkt.set_metadata("route_branch", "tone_stretch");
        ctx.emit(0, out_pkt)
    }
}

/// 2C. Balanced branch: subtle filmic S-curve + split-tone polish + vibrance.
#[derive(Default)]
pub struct StudioFilmGrade;

impl Kernel for StudioFilmGrade {
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let strength = ctx.option_f64("strength", 0.75).clamp(0.0, 1.5) as f32;
        let vibrance = ctx.option_f64("vibrance", 0.22).clamp(-0.5, 1.0) as f32;

        let pkt = ctx
            .input(0)
            .ok_or_else(|| Error::InvalidArg("StudioFilmGrade: missing input 0".into()))?;
        let (w, h, src) = read_rgba(pkt)?;
        let mut out = vec![0u8; w * h * 4];

        let blend = (strength * 0.65).clamp(0.0, 1.0);
        let vib = vibrance * strength.min(1.0);
        let warm = 0.045 * blend;
        let cool = 0.04 * blend;

        for i in 0..(w * h) {
            let p = i * 4;
            let r0 = src[p] as f32 / 255.0;
            let g0 = src[p + 1] as f32 / 255.0;
            let b0 = src[p + 2] as f32 / 255.0;

            let scurve = |x: f32| x + (x * x * (3.0 - 2.0 * x) - x) * blend * 0.75;
            let mut r1 = scurve(r0);
            let mut g1 = scurve(g0);
            let mut b1 = scurve(b0);

            let l = rgb_to_luma(r1, g1, b1);
            r1 = (r1 + warm * l).clamp(0.0, 1.0);
            g1 = (g1 + warm * 0.35 * l).clamp(0.0, 1.0);
            b1 = (b1 + cool * (1.0 - l)).clamp(0.0, 1.0);

            let (r2, g2, b2) = apply_vibrance(r1, g1, b1, vib);
            out[p] = clamp_u8(r2 * 255.0);
            out[p + 1] = clamp_u8(g2 * 255.0);
            out[p + 2] = clamp_u8(b2 * 255.0);
            out[p + 3] = src[p + 3];
        }

        let mut out_pkt = make_rgba(w, h, &out)?.at(pkt.timestamp());
        for (k, v) in pkt.metadata() {
            out_pkt.set_metadata(k.clone(), v.clone());
        }
        out_pkt.set_metadata("route_branch", "film_grade");
        ctx.emit(0, out_pkt)
    }
}

/// 3. Multi-branch route joiner (use with `input_policy: { type: immediate }`).
#[derive(Default)]
pub struct StudioRouteJoin;

impl Kernel for StudioRouteJoin {
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        for idx in 0..ctx.num_inputs() {
            if let Some(pkt) = ctx.input(idx) {
                return ctx.emit(0, pkt.clone());
            }
        }
        Err(Error::InvalidArg("StudioRouteJoin: no active input packet".into()))
    }
}

/// 4. Native `back_edges` cyclic temporal / iterative feedback kernel.
#[derive(Default)]
pub struct StudioFeedbackEcho {
    frame_idx: i64,
}

impl Kernel for StudioFeedbackEcho {
    fn process(&mut self, ctx: &mut KernelCtx) -> Result<()> {
        let mode = ctx.option_str("mode", "neon_echo").to_string();
        let decay = ctx.option_f64("decay", 0.72).clamp(0.05, 0.96) as f32;
        let drift_x = ctx.option_i64("drift_x", 6).clamp(-32, 32) as i32;
        let drift_y = ctx.option_i64("drift_y", -2).clamp(-32, 32) as i32;
        let hue_shift = ctx.option_f64("hue_shift", 24.0).clamp(-180.0, 180.0) as f32;

        let cur_pkt = ctx
            .input(0)
            .ok_or_else(|| Error::InvalidArg("StudioFeedbackEcho: missing forward input 0".into()))?;
        let (w, h, cur) = read_rgba(cur_pkt)?;
        self.frame_idx += 1;

        let prev_opt = if ctx.num_inputs() > 1 {
            ctx.input(1)
        } else {
            None
        };

        let Some(prev_pkt) = prev_opt else {
            let mut out_pkt = make_rgba(w, h, cur)?.at(cur_pkt.timestamp());
            out_pkt.set_metadata("feedback_ticks", self.frame_idx);
            out_pkt.set_metadata("feedback_active", false);
            return ctx.emit(0, out_pkt);
        };

        let (pw, ph, prev) = read_rgba(prev_pkt)?;
        if pw != w || ph != h {
            let mut out_pkt = make_rgba(w, h, cur)?.at(cur_pkt.timestamp());
            out_pkt.set_metadata("feedback_ticks", self.frame_idx);
            out_pkt.set_metadata("feedback_active", false);
            return ctx.emit(0, out_pkt);
        }

        let mut out = vec![0u8; w * h * 4];
        let wi = w as i32;
        let hi = h as i32;
        let d = decay;

        match mode.as_str() {
            "temporal_denoise" => {
                let alpha = (1.0 - d).clamp(0.08, 0.92);
                for i in 0..(w * h) {
                    let p = i * 4;
                    let cr = cur[p] as f32;
                    let cg = cur[p + 1] as f32;
                    let cb = cur[p + 2] as f32;
                    let pr = prev[p] as f32;
                    let pg = prev[p + 1] as f32;
                    let pb = prev[p + 2] as f32;
                    let diff = ((cr - pr).abs() + (cg - pg).abs() + (cb - pb).abs()) / (3.0 * 255.0);
                    let adaptive_a = (alpha + diff * 1.8).clamp(alpha, 0.96);
                    out[p] = clamp_u8(pr + (cr - pr) * adaptive_a);
                    out[p + 1] = clamp_u8(pg + (cg - pg) * adaptive_a);
                    out[p + 2] = clamp_u8(pb + (cb - pb) * adaptive_a);
                    out[p + 3] = cur[p + 3];
                }
            }
            "dream_glow" => {
                for y in 0..hi {
                    let sy = (y - drift_y).clamp(0, hi - 1) as usize;
                    for x in 0..wi {
                        let sx = (x - drift_x).clamp(0, wi - 1) as usize;
                        let dst_p = ((y as usize) * w + (x as usize)) * 4;
                        let src_p = (sy * w + sx) * 4;
                        let cr = cur[dst_p] as f32 / 255.0;
                        let cg = cur[dst_p + 1] as f32 / 255.0;
                        let cb = cur[dst_p + 2] as f32 / 255.0;

                        let pr0 = prev[src_p] as f32 / 255.0;
                        let pg0 = prev[src_p + 1] as f32 / 255.0;
                        let pb0 = prev[src_p + 2] as f32 / 255.0;
                        let (pr, pg, pb) = shift_hue_rgb(pr0, pg0, pb0, hue_shift * 0.35);

                        let tr = pr * d;
                        let tg = pg * d;
                        let tb = pb * d;
                        let nr = (1.0 - (1.0 - cr) * (1.0 - tr * 0.85)).clamp(0.0, 1.0);
                        let ng = (1.0 - (1.0 - cg) * (1.0 - tg * 0.85)).clamp(0.0, 1.0);
                        let nb = (1.0 - (1.0 - cb) * (1.0 - tb * 0.85)).clamp(0.0, 1.0);
                        out[dst_p] = clamp_u8(nr * 255.0);
                        out[dst_p + 1] = clamp_u8(ng * 255.0);
                        out[dst_p + 2] = clamp_u8(nb * 255.0);
                        out[dst_p + 3] = cur[dst_p + 3];
                    }
                }
            }
            _ => {
                let fresh = (1.0 - d * 0.65).clamp(0.25, 0.9);
                for y in 0..hi {
                    let sy = (y - drift_y).clamp(0, hi - 1) as usize;
                    for x in 0..wi {
                        let sx = (x - drift_x).clamp(0, wi - 1) as usize;
                        let dst_p = ((y as usize) * w + (x as usize)) * 4;
                        let src_p = (sy * w + sx) * 4;

                        let cr = cur[dst_p] as f32 / 255.0;
                        let cg = cur[dst_p + 1] as f32 / 255.0;
                        let cb = cur[dst_p + 2] as f32 / 255.0;

                        let pr0 = prev[src_p] as f32 / 255.0;
                        let pg0 = prev[src_p + 1] as f32 / 255.0;
                        let pb0 = prev[src_p + 2] as f32 / 255.0;
                        let (pr, pg, pb) = shift_hue_rgb(pr0, pg0, pb0, hue_shift);

                        let tr = pr * d;
                        let tg = pg * d;
                        let tb = pb * d;

                        let nr = (cr * fresh + tr * (1.0 - fresh * 0.45)).max(cr * 0.85).clamp(0.0, 1.0);
                        let ng = (cg * fresh + tg * (1.0 - fresh * 0.45)).max(cg * 0.85).clamp(0.0, 1.0);
                        let nb = (cb * fresh + tb * (1.0 - fresh * 0.45)).max(cb * 0.85).clamp(0.0, 1.0);
                        out[dst_p] = clamp_u8(nr * 255.0);
                        out[dst_p + 1] = clamp_u8(ng * 255.0);
                        out[dst_p + 2] = clamp_u8(nb * 255.0);
                        out[dst_p + 3] = cur[dst_p + 3];
                    }
                }
            }
        }

        let mut out_pkt = make_rgba(w, h, &out)?.at(cur_pkt.timestamp());
        out_pkt.set_metadata("feedback_ticks", self.frame_idx);
        out_pkt.set_metadata("feedback_active", true);
        ctx.emit(0, out_pkt)
    }
}
