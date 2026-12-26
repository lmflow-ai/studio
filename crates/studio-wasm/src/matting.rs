//! Shared AI Matting & Hair-Level Silhouette LMFlow kernels.
//!
//! Stage 1 (Preprocess graph):
//!   rgba -> StudioResizeNormalize -> NCHW F32 tensor [1, 3, model_h, model_w]
//!
//! Stage 2 (Async ONNX WebGPU / WASM SIMD in Web Worker):
//!   tensor -> raw matte F32 [1, 1, model_h, model_w]
//!
//! Stage 3 (Shared Postprocess graph):
//!   (matte, rgba) -> StudioMatteUpsample -> alpha
//!   (rgba, alpha) -> StudioGuidedRefine  -> refined  (O(1) Guided Filter + Gaussian feather)
//!   Matting tail:    (rgba, refined) -> StudioMatteCompose      -> out
//!   Silhouette tail: (refined)       -> StudioSilhouetteCompose -> out

use lmflow::packet::type_id;
use lmflow::{Kernel, KernelContract, KernelCtx, Result};

use crate::buffer::{
    clamp_u8, make_f32_tensor, make_gray, make_rgba, parse_hex_rgb, read_f32_tensor, read_gray,
    read_rgba,
};

/// Fast O(1)-per-pixel cache-friendly row-major separable box mean filter over `w x h`.
pub(crate) fn box_mean(src: &[f32], w: usize, h: usize, radius: usize, tmp: &mut [f32], dst: &mut [f32]) {
    if radius == 0 || w == 0 || h == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let r = radius;

    // Horizontal sliding sum: src -> tmp (100% sequential row access)
    let mut prefix = vec![0.0f64; w + 1];
    let full_w = (2 * r + 1).min(w);
    let inv_full_w = 1.0 / full_w as f64;
    let left_end = r.min(w);
    let right_start = w.saturating_sub(r);

    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        let mut acc = 0.0f64;
        prefix[0] = 0.0;
        for x in 0..w {
            acc += row[x] as f64;
            prefix[x + 1] = acc;
        }
        if left_end < right_start {
            for x in 0..left_end {
                let x1 = (x + r + 1).min(w);
                out_row[x] = (prefix[x1] / x1 as f64) as f32;
            }
            for x in left_end..right_start {
                out_row[x] = ((prefix[x + r + 1] - prefix[x - r]) * inv_full_w) as f32;
            }
            for x in right_start..w {
                let x0 = x.saturating_sub(r);
                out_row[x] = ((prefix[w] - prefix[x0]) / (w - x0) as f64) as f32;
            }
        } else {
            for x in 0..w {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r + 1).min(w);
                out_row[x] = ((prefix[x1] - prefix[x0]) / (x1 - x0) as f64) as f32;
            }
        }
    }

    // Vertical row-major sliding sum: tmp -> dst (zero column-stride cache misses)
    let mut col_sum = vec![0.0f64; w];
    let init_end = (r + 1).min(h);
    for y in 0..init_end {
        let row = &tmp[y * w..(y + 1) * w];
        for x in 0..w {
            col_sum[x] += row[x] as f64;
        }
    }

    for y in 0..h {
        if y > 0 {
            let add_y = y + r;
            if add_y < h {
                let add_row = &tmp[add_y * w..(add_y + 1) * w];
                for x in 0..w {
                    col_sum[x] += add_row[x] as f64;
                }
            }
            if y > r {
                let sub_y = y - r - 1;
                let sub_row = &tmp[sub_y * w..(sub_y + 1) * w];
                for x in 0..w {
                    col_sum[x] -= sub_row[x] as f64;
                }
            }
        }
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(h);
        let inv_count = 1.0 / (y1 - y0) as f64;
        let out_row = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            out_row[x] = (col_sum[x] * inv_count) as f32;
        }
    }
}

/// Fast row-major separable Gaussian blur for light hair-edge feathering.
fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma < 0.15 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let radius = (sigma * 2.5).ceil().clamp(1.0, 6.0) as usize;
    let r = radius as isize;
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut kernel: Vec<f32> = (-r..=r)
        .map(|d| (-(d * d) as f32 * inv_2s2).exp())
        .collect();
    let ksum: f32 = kernel.iter().sum();
    for k in &mut kernel {
        *k /= ksum;
    }

    let wi = w as isize;
    let hi = h as isize;
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];

    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let xi = x as isize;
            let mut acc = 0.0f32;
            for (ki, d) in (-r..=r).enumerate() {
                let nx = (xi + d).clamp(0, wi - 1) as usize;
                acc += row[nx] * kernel[ki];
            }
            out_row[x] = acc;
        }
    }

    // Vertical pass iterated row-major (inner loop over contiguous x) for cache & SIMD efficiency
    for y in 0..h {
        let yi = y as isize;
        let out_row = &mut out[y * w..(y + 1) * w];
        for (ki, d) in (-r..=r).enumerate() {
            let ny = (yi + d).clamp(0, hi - 1) as usize;
            let wt = kernel[ki];
            let src_row = &tmp[ny * w..(ny + 1) * w];
            for x in 0..w {
                out_row[x] += src_row[x] * wt;
            }
        }
    }
    out
}

/// Bilinear resize RGBA8 `[H, W, 4]` -> normalized NCHW F32 `[1, 3, target_h, target_w]`.
#[derive(Default)]
pub struct StudioResizeNormalize {
    target_width: usize,
    target_height: usize,
    mean: [f32; 3],
    std: [f32; 3],
}

impl Kernel for StudioResizeNormalize {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.target_width = cc.option_i64("target_width", 512).clamp(32, 2048) as usize;
        self.target_height = cc.option_i64("target_height", 512).clamp(32, 2048) as usize;
        self.mean = [
            cc.option_f64("mean_r", 0.5) as f32,
            cc.option_f64("mean_g", 0.5) as f32,
            cc.option_f64("mean_b", 0.5) as f32,
        ];
        self.std = [
            cc.option_f64("std_r", 0.5).max(1e-5) as f32,
            cc.option_f64("std_g", 0.5).max(1e-5) as f32,
            cc.option_f64("std_b", 0.5).max(1e-5) as f32,
        ];
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioResizeNormalize: missing input 0"))?;
        let (sw, sh, src) = read_rgba(pkt)?;
        let dw = self.target_width;
        let dh = self.target_height;
        let plane = dw * dh;
        let mut tensor = vec![0.0f32; 3 * plane];

        let scale_x = sw as f32 / dw as f32;
        let scale_y = sh as f32 / dh as f32;
        let inv255 = 1.0 / 255.0;

        for y in 0..dh {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;

            for x in 0..dw {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f32;

                let i00 = (y0 * sw + x0) * 4;
                let i10 = (y0 * sw + x1) * 4;
                let i01 = (y1 * sw + x0) * 4;
                let i11 = (y1 * sw + x1) * 4;

                let w00 = (1.0 - wx) * (1.0 - wy);
                let w10 = wx * (1.0 - wy);
                let w01 = (1.0 - wx) * wy;
                let w11 = wx * wy;

                let idx = y * dw + x;
                for c in 0..3 {
                    let v = src[i00 + c] as f32 * w00
                        + src[i10 + c] as f32 * w10
                        + src[i01 + c] as f32 * w01
                        + src[i11 + c] as f32 * w11;
                    tensor[c * plane + idx] = (v * inv255 - self.mean[c]) / self.std[c];
                }
            }
        }

        cc.emit(0, make_f32_tensor([1, 3, dh, dw], &tensor)?)
    }
}

/// Bilinearly upsample an ONNX F32 matte `[1, 1, mh, mw]` to match the original RGBA `[H, W, 4]`.
/// Input 0: `matte` (F32 4D tensor), Input 1: `rgba` (RGBA8 reference size).
/// Output 0: `alpha` (U8 `[H, W]` soft alpha matte, no hard threshold).
#[derive(Default)]
pub struct StudioMatteUpsample {
    auto_normalize: bool,
    gamma: f32,
}

impl Kernel for StudioMatteUpsample {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.auto_normalize = cc.option_bool("auto_normalize", false);
        self.gamma = cc.option_f64("gamma", 1.0).clamp(0.3, 3.0) as f32;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let matte_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioMatteUpsample: missing matte input 0"))?;
        let ref_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioMatteUpsample: missing reference rgba input 1"))?;
        let (dims, mut matte) = read_f32_tensor(matte_pkt)?;
        let (dw, dh, _) = read_rgba(ref_pkt)?;
        let mh = dims[2];
        let mw = dims[3];
        let plane = mh * mw;
        if matte.len() < plane {
            return Err(cc.fail("StudioMatteUpsample: matte tensor too small"));
        }

        if self.auto_normalize {
            let mut mn = f32::MAX;
            let mut mx = f32::MIN;
            for &v in &matte[..plane] {
                if v.is_finite() {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            let span = (mx - mn).max(1e-6);
            for v in &mut matte[..plane] {
                *v = ((*v - mn) / span).clamp(0.0, 1.0);
            }
        }

        let mut out = vec![0u8; dw * dh];
        let scale_x = mw as f32 / dw as f32;
        let scale_y = mh as f32 / dh as f32;

        for y in 0..dh {
            let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (mh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(mh - 1);
            let wy = fy - y0 as f32;
            for x in 0..dw {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (mw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(mw - 1);
                let wx = fx - x0 as f32;

                let v00 = matte[y0 * mw + x0];
                let v10 = matte[y0 * mw + x1];
                let v01 = matte[y1 * mw + x0];
                let v11 = matte[y1 * mw + x1];
                let mut v = (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy)
                    + (v01 * (1.0 - wx) + v11 * wx) * wy;
                v = v.clamp(0.0, 1.0);
                if (self.gamma - 1.0).abs() > 1e-3 {
                    v = v.powf(self.gamma);
                }
                out[y * dw + x] = clamp_u8(v * 255.0);
            }
        }

        cc.emit(0, make_gray(dw, dh, &out)?)
    }
}

/// Hair-preserving Guided Filter + subtle Gaussian feathering (exact Rust port of
/// `lmflow/examples/python/human_silhouette/human_silhouette.py` `MaskRefineKernel`).
///
/// Input 0: `rgba` (full-resolution RGB guide `[H, W, 4]`)
/// Input 1: `alpha` (soft U8 matte `[H, W]`)
/// Output 0: `refined` (refined soft U8 matte `[H, W]`, strictly no hard binarization)
#[derive(Default)]
pub struct StudioGuidedRefine {
    radius: usize,
    eps: f32,
    feather: f32,
    refine_strength: f32,
}

impl Kernel for StudioGuidedRefine {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.radius = cc.option_i64("radius", 4).clamp(1, 16) as usize;
        self.eps = cc.option_f64("eps", 1e-3).clamp(1e-6, 0.25) as f32;
        self.feather = cc.option_f64("feather", 0.5).clamp(0.0, 3.0) as f32;
        self.refine_strength = cc.option_f64("refine_strength", 1.0).clamp(0.0, 1.0) as f32;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let rgba_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioGuidedRefine: missing rgba guide input 0"))?;
        let alpha_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioGuidedRefine: missing alpha input 1"))?;
        let (w, h, rgba) = read_rgba(rgba_pkt)?;
        let (aw, ah, alpha_u8) = read_gray(alpha_pkt)?;
        if w != aw || h != ah {
            return Err(cc.fail("StudioGuidedRefine: rgba and alpha dimensions differ"));
        }

        let n = w * h;
        let inv255 = 1.0 / 255.0;
        let mut guide = vec![0.0f32; n];
        let mut p = vec![0.0f32; n];
        let mut ip = vec![0.0f32; n];
        let mut ii = vec![0.0f32; n];

        for i in 0..n {
            let px = i * 4;
            let g = (0.299 * rgba[px] as f32
                + 0.587 * rgba[px + 1] as f32
                + 0.114 * rgba[px + 2] as f32)
                * inv255;
            let a = alpha_u8[i] as f32 * inv255;
            guide[i] = g;
            p[i] = a;
            ip[i] = g * a;
            ii[i] = g * g;
        }

        let mut tmp = vec![0.0f32; n];
        let mut mean_i = vec![0.0f32; n];
        let mut mean_p = vec![0.0f32; n];
        let mut mean_ip = vec![0.0f32; n];
        let mut mean_ii = vec![0.0f32; n];

        box_mean(&guide, w, h, self.radius, &mut tmp, &mut mean_i);
        box_mean(&p, w, h, self.radius, &mut tmp, &mut mean_p);
        box_mean(&ip, w, h, self.radius, &mut tmp, &mut mean_ip);
        box_mean(&ii, w, h, self.radius, &mut tmp, &mut mean_ii);

        let mut a_coeff = vec![0.0f32; n];
        let mut b_coeff = vec![0.0f32; n];
        for i in 0..n {
            let cov = mean_ip[i] - mean_i[i] * mean_p[i];
            let var = (mean_ii[i] - mean_i[i] * mean_i[i]).max(0.0);
            let a = cov / (var + self.eps);
            a_coeff[i] = a;
            b_coeff[i] = mean_p[i] - a * mean_i[i];
        }

        let mut mean_a = vec![0.0f32; n];
        let mut mean_b = vec![0.0f32; n];
        box_mean(&a_coeff, w, h, self.radius, &mut tmp, &mut mean_a);
        box_mean(&b_coeff, w, h, self.radius, &mut tmp, &mut mean_b);

        let mut q = vec![0.0f32; n];
        let blend = self.refine_strength;
        let inv_blend = 1.0 - blend;
        for i in 0..n {
            let guided = (mean_a[i] * guide[i] + mean_b[i]).clamp(0.0, 1.0);
            q[i] = guided * blend + p[i] * inv_blend;
        }

        if self.feather > 0.15 {
            q = gaussian_blur_f32(&q, w, h, self.feather);
        }

        let mut out = vec![0u8; n];
        for (dst, &v) in out.iter_mut().zip(q.iter()) {
            *dst = clamp_u8(v.clamp(0.0, 1.0) * 255.0);
        }

        cc.emit(0, make_gray(w, h, &out)?)
    }
}

/// Fast 2-pass separable box blur over RGBA8 for studio bokeh background mode.
fn blur_rgba_bokeh(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let n = w * h;
    let mut r_ch = vec![0.0f32; n];
    let mut g_ch = vec![0.0f32; n];
    let mut b_ch = vec![0.0f32; n];
    for i in 0..n {
        let p = i * 4;
        r_ch[i] = src[p] as f32;
        g_ch[i] = src[p + 1] as f32;
        b_ch[i] = src[p + 2] as f32;
    }

    let mut tmp = vec![0.0f32; n];
    let mut r2 = vec![0.0f32; n];
    let mut g2 = vec![0.0f32; n];
    let mut b2 = vec![0.0f32; n];

    // Two box-blur passes closely approximate a smooth Gaussian bokeh kernel in O(1)/px.
    box_mean(&r_ch, w, h, radius, &mut tmp, &mut r2);
    box_mean(&r2, w, h, radius, &mut tmp, &mut r_ch);
    box_mean(&g_ch, w, h, radius, &mut tmp, &mut g2);
    box_mean(&g2, w, h, radius, &mut tmp, &mut g_ch);
    box_mean(&b_ch, w, h, radius, &mut tmp, &mut b2);
    box_mean(&b2, w, h, radius, &mut tmp, &mut b_ch);

    let mut out = vec![255u8; n * 4];
    for i in 0..n {
        let p = i * 4;
        out[p] = clamp_u8(r_ch[i]);
        out[p + 1] = clamp_u8(g_ch[i]);
        out[p + 2] = clamp_u8(b_ch[i]);
        out[p + 3] = 255;
    }
    out
}

/// Foreground color decontamination along semi-transparent hair fringe.
fn decontaminate_foreground(rgba: &[u8], alpha_u8: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut wr = vec![0.0f32; n];
    let mut wg = vec![0.0f32; n];
    let mut wb = vec![0.0f32; n];
    let mut wa = vec![0.0f32; n];
    for i in 0..n {
        let a = alpha_u8[i] as f32 / 255.0;
        let weight = a * a;
        let p = i * 4;
        wr[i] = rgba[p] as f32 * weight;
        wg[i] = rgba[p + 1] as f32 * weight;
        wb[i] = rgba[p + 2] as f32 * weight;
        wa[i] = weight;
    }
    let mut tmp = vec![0.0f32; n];
    let mut mr = vec![0.0f32; n];
    let mut mg = vec![0.0f32; n];
    let mut mb = vec![0.0f32; n];
    let mut ma = vec![0.0f32; n];
    let rad = 5usize;
    box_mean(&wr, w, h, rad, &mut tmp, &mut mr);
    box_mean(&wg, w, h, rad, &mut tmp, &mut mg);
    box_mean(&wb, w, h, rad, &mut tmp, &mut mb);
    box_mean(&wa, w, h, rad, &mut tmp, &mut ma);

    let mut cleaned = rgba.to_vec();
    for i in 0..n {
        let a = alpha_u8[i] as f32 / 255.0;
        if a > 0.02 && a < 0.92 && ma[i] > 1e-4 {
            let est_r = (mr[i] / ma[i]).clamp(0.0, 255.0);
            let est_g = (mg[i] / ma[i]).clamp(0.0, 255.0);
            let est_b = (mb[i] / ma[i]).clamp(0.0, 255.0);
            let t = (1.0 - a) * 0.72;
            let p = i * 4;
            cleaned[p] = clamp_u8(rgba[p] as f32 * (1.0 - t) + est_r * t);
            cleaned[p + 1] = clamp_u8(rgba[p + 1] as f32 * (1.0 - t) + est_g * t);
            cleaned[p + 2] = clamp_u8(rgba[p + 2] as f32 * (1.0 - t) + est_b * t);
        }
    }
    cleaned
}

/// Bilinear aspect-fill (CSS object-fit: cover) resize of an RGBA background image.
fn resize_rgba_cover(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return vec![0u8; dw * dh * 4];
    }
    let scale = (dw as f32 / sw as f32).max(dh as f32 / sh as f32);
    let crop_w = dw as f32 / scale;
    let crop_h = dh as f32 / scale;
    let off_x = (sw as f32 - crop_w) * 0.5;
    let off_y = (sh as f32 - crop_h) * 0.5;

    let mut out = vec![255u8; dw * dh * 4];
    for y in 0..dh {
        let sy = (off_y + (y as f32 + 0.5) / scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = sy - y0 as f32;
        for x in 0..dw {
            let sx = (off_x + (x as f32 + 0.5) / scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = sx - x0 as f32;

            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let dst = (y * dw + x) * 4;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - wx) + src[i10 + c] as f32 * wx;
                let bot = src[i01 + c] as f32 * (1.0 - wx) + src[i11 + c] as f32 * wx;
                out[dst + c] = clamp_u8(top * (1.0 - wy) + bot * wy);
            }
            out[dst + 3] = 255;
        }
    }
    out
}

/// Dual-image matting compositor: fuses decontaminated foreground with a custom background image
/// (automatically aspect-fill cover-resized and optionally bokeh-blurred).
///
/// Input 0: rgba (foreground [H, W, 4])
/// Input 1: refined (soft U8 alpha [H, W])
/// Input 2: bg_rgba (custom backdrop [BH, BW, 4])
/// Output 0: out ([H, W, 4])
#[derive(Default)]
pub struct StudioBgImageCompose {
    blur_radius: usize,
    decontaminate: bool,
}

impl Kernel for StudioBgImageCompose {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.input_type(2, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.blur_radius = cc.option_i64("blur_radius", 0).clamp(0, 48) as usize;
        self.decontaminate = cc.option_bool("decontaminate", true);
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let rgba_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioBgImageCompose: missing rgba input 0"))?;
        let alpha_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioBgImageCompose: missing refined alpha input 1"))?;
        let bg_pkt = cc
            .input(2)
            .ok_or_else(|| cc.fail("StudioBgImageCompose: missing bg_rgba input 2"))?;
        let (w, h, rgba) = read_rgba(rgba_pkt)?;
        let (aw, ah, alpha_u8) = read_gray(alpha_pkt)?;
        let (bw, bh, bg_src) = read_rgba(bg_pkt)?;
        if w != aw || h != ah {
            return Err(cc.fail("StudioBgImageCompose: rgba and alpha dimensions differ"));
        }

        let fg_rgb = if self.decontaminate {
            decontaminate_foreground(rgba, alpha_u8, w, h)
        } else {
            rgba.to_vec()
        };

        let mut bg_fitted = resize_rgba_cover(bg_src, bw, bh, w, h);
        if self.blur_radius > 0 {
            bg_fitted = blur_rgba_bokeh(&bg_fitted, w, h, self.blur_radius);
        }

        let n = w * h;
        let mut out = vec![255u8; n * 4];
        for i in 0..n {
            let p = i * 4;
            let a = alpha_u8[i] as f32 / 255.0;
            let inv_a = 1.0 - a;
            out[p] = clamp_u8(fg_rgb[p] as f32 * a + bg_fitted[p] as f32 * inv_a);
            out[p + 1] = clamp_u8(fg_rgb[p + 1] as f32 * a + bg_fitted[p + 1] as f32 * inv_a);
            out[p + 2] = clamp_u8(fg_rgb[p + 2] as f32 * a + bg_fitted[p + 2] as f32 * inv_a);
            out[p + 3] = 255;
        }
        cc.emit(0, make_rgba(w, h, &out)?)
    }
}

/// Matte foreground compositor supporting transparent cutout, solid ID backdrop,
/// linear studio gradient, and portrait bokeh blur, with edge color decontamination.
///
/// Input 0: `rgba` (`[H, W, 4]`)
/// Input 1: `refined` (soft U8 alpha `[H, W]`)
/// Output 0: `out` (`[H, W, 4]`)
#[derive(Default)]
pub struct StudioMatteCompose {
    bg_mode: String,
    bg_rgb: [u8; 3],
    bg_rgb_2: [u8; 3],
    blur_radius: usize,
    decontaminate: bool,
}

impl Kernel for StudioMatteCompose {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.bg_mode = cc.option_str("bg_mode", "transparent").to_lowercase();
        let default_c1 = if self.bg_mode == "gradient" { "#312e81" } else { "#ffffff" };
        let default_c2 = if self.bg_mode == "gradient" { "#0ea5e9" } else { "#0f172a" };
        self.bg_rgb = parse_hex_rgb(cc.option_str("bg_color", default_c1), [49, 46, 129]);
        self.bg_rgb_2 = parse_hex_rgb(cc.option_str("bg_color_2", default_c2), [14, 165, 233]);
        self.blur_radius = cc.option_i64("blur_radius", 14).clamp(2, 48) as usize;
        self.decontaminate = cc.option_bool("decontaminate", true);
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let rgba_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioMatteCompose: missing rgba input 0"))?;
        let alpha_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioMatteCompose: missing refined alpha input 1"))?;
        let (w, h, rgba) = read_rgba(rgba_pkt)?;
        let (aw, ah, alpha_u8) = read_gray(alpha_pkt)?;
        if w != aw || h != ah {
            return Err(cc.fail("StudioMatteCompose: rgba and alpha dimensions differ"));
        }

        let n = w * h;
        let fg_rgb = if self.decontaminate {
            decontaminate_foreground(rgba, alpha_u8, w, h)
        } else {
            rgba.to_vec()
        };

        let blurred_bg = if self.bg_mode == "blur" {
            Some(blur_rgba_bokeh(rgba, w, h, self.blur_radius))
        } else {
            None
        };

        let mut out = vec![0u8; n * 4];
        let denom_y = (h.saturating_sub(1)).max(1) as f32;

        for y in 0..h {
            let gy = y as f32 / denom_y;
            for x in 0..w {
                let i = y * w + x;
                let p = i * 4;
                let a_u8 = alpha_u8[i];
                let a = a_u8 as f32 / 255.0;
                let inv_a = 1.0 - a;

                match self.bg_mode.as_str() {
                    "solid" => {
                        out[p] = clamp_u8(fg_rgb[p] as f32 * a + self.bg_rgb[0] as f32 * inv_a);
                        out[p + 1] =
                            clamp_u8(fg_rgb[p + 1] as f32 * a + self.bg_rgb[1] as f32 * inv_a);
                        out[p + 2] =
                            clamp_u8(fg_rgb[p + 2] as f32 * a + self.bg_rgb[2] as f32 * inv_a);
                        out[p + 3] = 255;
                    }
                    "gradient" => {
                        let gx = x as f32 / (w.saturating_sub(1)).max(1) as f32;
                        let t = (0.35 * gx + 0.65 * gy).clamp(0.0, 1.0);
                        let br = self.bg_rgb[0] as f32 * (1.0 - t) + self.bg_rgb_2[0] as f32 * t;
                        let bg = self.bg_rgb[1] as f32 * (1.0 - t) + self.bg_rgb_2[1] as f32 * t;
                        let bb = self.bg_rgb[2] as f32 * (1.0 - t) + self.bg_rgb_2[2] as f32 * t;
                        out[p] = clamp_u8(fg_rgb[p] as f32 * a + br * inv_a);
                        out[p + 1] = clamp_u8(fg_rgb[p + 1] as f32 * a + bg * inv_a);
                        out[p + 2] = clamp_u8(fg_rgb[p + 2] as f32 * a + bb * inv_a);
                        out[p + 3] = 255;
                    }
                    "blur" => {
                        let bg_img = blurred_bg.as_ref().unwrap();
                        out[p] = clamp_u8(fg_rgb[p] as f32 * a + bg_img[p] as f32 * inv_a);
                        out[p + 1] =
                            clamp_u8(fg_rgb[p + 1] as f32 * a + bg_img[p + 1] as f32 * inv_a);
                        out[p + 2] =
                            clamp_u8(fg_rgb[p + 2] as f32 * a + bg_img[p + 2] as f32 * inv_a);
                        out[p + 3] = 255;
                    }
                    _ => {
                        // Transparent PNG cutout preserving full soft hair alpha
                        out[p] = fg_rgb[p];
                        out[p + 1] = fg_rgb[p + 1];
                        out[p + 2] = fg_rgb[p + 2];
                        out[p + 3] = a_u8;
                    }
                }
            }
        }

        cc.emit(0, make_rgba(w, h, &out)?)
    }
}

/// Hair-level silhouette generator: `RGBA = (fg_r, fg_g, fg_b, soft_alpha)` with optional
/// gallery backdrop (solid / gradient / transparent PNG).
///
/// Direct spiritual successor to `BlackSilhouetteKernel` in `human_silhouette.py`.
/// Input 0: `refined` (soft U8 alpha `[H, W]`)
/// Output 0: `out` (`[H, W, 4]`)
#[derive(Default)]
pub struct StudioSilhouetteCompose {
    fg_rgb: [u8; 3],
    bg_mode: String,
    bg_rgb: [u8; 3],
    bg_rgb_2: [u8; 3],
    alpha_contrast: f32,
}

impl Kernel for StudioSilhouetteCompose {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.fg_rgb = parse_hex_rgb(cc.option_str("fg_color", "#0c0d10"), [12, 13, 16]);
        let preset = cc.option_str("bg_preset", "").to_lowercase();
        if !preset.is_empty() {
            match preset.as_str() {
                "sunset" => {
                    self.bg_mode = "gradient".to_string();
                    self.bg_rgb = [251, 146, 60];
                    self.bg_rgb_2 = [225, 29, 72];
                }
                "film" => {
                    self.bg_mode = "solid".to_string();
                    self.bg_rgb = [247, 244, 238];
                    self.bg_rgb_2 = [228, 222, 211];
                }
                "neon" => {
                    self.bg_mode = "gradient".to_string();
                    self.bg_rgb = [49, 46, 129];
                    self.bg_rgb_2 = [14, 116, 144];
                }
                "green" => {
                    self.bg_mode = "solid".to_string();
                    self.bg_rgb = [0, 177, 64];
                    self.bg_rgb_2 = [0, 177, 64];
                }
                _ => {
                    self.bg_mode = "transparent".to_string();
                    self.bg_rgb = [247, 244, 238];
                    self.bg_rgb_2 = [228, 222, 211];
                }
            }
        } else {
            self.bg_mode = cc.option_str("bg_mode", "transparent").to_lowercase();
            self.bg_rgb = parse_hex_rgb(cc.option_str("bg_color", "#f7f4ee"), [247, 244, 238]);
            self.bg_rgb_2 = parse_hex_rgb(cc.option_str("bg_color_2", "#e4ded3"), [228, 222, 211]);
        }
        let c_opt = cc.option_f64("contrast", -1.0);
        let contrast = if c_opt > 0.0 {
            c_opt
        } else {
            cc.option_f64("alpha_contrast", 1.0)
        };
        self.alpha_contrast = contrast.clamp(0.5, 2.5) as f32;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let alpha_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioSilhouetteCompose: missing refined alpha input 0"))?;
        let (w, h, alpha_u8) = read_gray(alpha_pkt)?;
        let n = w * h;
        let mut out = vec![0u8; n * 4];
        let denom_y = (h.saturating_sub(1)).max(1) as f32;
        let denom_x = (w.saturating_sub(1)).max(1) as f32;

        for y in 0..h {
            let gy = y as f32 / denom_y;
            for x in 0..w {
                let i = y * w + x;
                let p = i * 4;
                let mut a = alpha_u8[i] as f32 / 255.0;
                if (self.alpha_contrast - 1.0).abs() > 1e-3 {
                    // Gentle soft S-curve density adjustment; never hard-binarizes fine hair
                    a = ((a - 0.5) * self.alpha_contrast + 0.5).clamp(0.0, 1.0);
                }
                let inv_a = 1.0 - a;

                match self.bg_mode.as_str() {
                    "solid" => {
                        out[p] = clamp_u8(self.fg_rgb[0] as f32 * a + self.bg_rgb[0] as f32 * inv_a);
                        out[p + 1] =
                            clamp_u8(self.fg_rgb[1] as f32 * a + self.bg_rgb[1] as f32 * inv_a);
                        out[p + 2] =
                            clamp_u8(self.fg_rgb[2] as f32 * a + self.bg_rgb[2] as f32 * inv_a);
                        out[p + 3] = 255;
                    }
                    "gradient" => {
                        let gx = x as f32 / denom_x;
                        let t = (0.3 * gx + 0.7 * gy).clamp(0.0, 1.0);
                        let br = self.bg_rgb[0] as f32 * (1.0 - t) + self.bg_rgb_2[0] as f32 * t;
                        let bg = self.bg_rgb[1] as f32 * (1.0 - t) + self.bg_rgb_2[1] as f32 * t;
                        let bb = self.bg_rgb[2] as f32 * (1.0 - t) + self.bg_rgb_2[2] as f32 * t;
                        out[p] = clamp_u8(self.fg_rgb[0] as f32 * a + br * inv_a);
                        out[p + 1] = clamp_u8(self.fg_rgb[1] as f32 * a + bg * inv_a);
                        out[p + 2] = clamp_u8(self.fg_rgb[2] as f32 * a + bb * inv_a);
                        out[p + 3] = 255;
                    }
                    _ => {
                        // Pure transparent silhouette: RGBA = (fg_r, fg_g, fg_b, Alpha)
                        out[p] = self.fg_rgb[0];
                        out[p + 1] = self.fg_rgb[1];
                        out[p + 2] = self.fg_rgb[2];
                        out[p + 3] = clamp_u8(a * 255.0);
                    }
                }
            }
        }

        cc.emit(0, make_rgba(w, h, &out)?)
    }
}
