//! AI Super-Resolution LMFlow kernels:
//!   - StudioSrTilePreprocess: extract reflected tile ROI to NCHW [1, 3, th, tw] F32 in [0, 1]
//!   - StudioSrScaleFinish: crisp area/bilinear target scale conversion (e.g. 4x AI -> supersampled 2x or native 4x)
//!   - StudioDetailEnhance: edge-aware unsharp micro-contrast + natural bicubic blend

use lmflow::packet::type_id;
use lmflow::{Kernel, KernelContract, KernelCtx, Result};

use crate::buffer::{clamp_u8, make_f32_tensor, make_rgba, read_rgba};

/// Extract a tile ROI from RGBA8 with mirror padding into [1, 3, tile_h, tile_w] F32 in [0, 1].
pub struct StudioSrTilePreprocess {
    tile_x: i64,
    tile_y: i64,
    tile_w: usize,
    tile_h: usize,
}

impl Default for StudioSrTilePreprocess {
    fn default() -> Self {
        Self {
            tile_x: 0,
            tile_y: 0,
            tile_w: 128,
            tile_h: 128,
        }
    }
}

#[inline]
fn mirror_coord(v: i64, limit: usize) -> usize {
    if limit <= 1 {
        return 0;
    }
    let lim = limit as i64;
    let mut c = v;
    if c < 0 {
        c = -c;
    }
    if c >= lim {
        c = 2 * lim - 2 - c;
    }
    c.clamp(0, lim - 1) as usize
}

impl Kernel for StudioSrTilePreprocess {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.tile_x = cc.option_i64("tile_x", 0);
        self.tile_y = cc.option_i64("tile_y", 0);
        self.tile_w = cc.option_i64("tile_w", 128).clamp(8, 1024) as usize;
        self.tile_h = cc.option_i64("tile_h", 128).clamp(8, 1024) as usize;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioSrTilePreprocess: missing input 0 (rgba)"))?;
        let ts = pkt.timestamp();
        let (w, h, src) = read_rgba(pkt)?;
        let tw = self.tile_w;
        let th = self.tile_h;
        let plane = tw * th;
        let mut tensor = vec![0.0f32; 3 * plane];

        for y in 0..th {
            let sy = mirror_coord(self.tile_y + y as i64, h);
            let srow = sy * w;
            let drow = y * tw;
            for x in 0..tw {
                let sx = mirror_coord(self.tile_x + x as i64, w);
                let p = (srow + sx) * 4;
                let idx = drow + x;
                tensor[idx] = src[p] as f32 * (1.0 / 255.0);
                tensor[plane + idx] = src[p + 1] as f32 * (1.0 / 255.0);
                tensor[2 * plane + idx] = src[p + 2] as f32 * (1.0 / 255.0);
            }
        }

        cc.emit(0, make_f32_tensor([1, 3, th, tw], &tensor)?.at(ts))?;
        Ok(())
    }
}

/// Convert 4x AI super-resolved RGBA to final requested dimensions (exact 2x supersampled area average or 4x passthrough).
#[derive(Default)]
pub struct StudioSrScaleFinish {
    target_w: usize,
    target_h: usize,
}

impl Kernel for StudioSrScaleFinish {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.target_w = cc.option_i64("target_width", 0).max(0) as usize;
        self.target_h = cc.option_i64("target_height", 0).max(0) as usize;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioSrScaleFinish: missing input 0 (sr_rgba)"))?;
        let ts = pkt.timestamp();
        let (sw, sh, src) = read_rgba(pkt)?;
        let tw = if self.target_w > 0 { self.target_w } else { sw };
        let th = if self.target_h > 0 { self.target_h } else { sh };

        if tw == sw && th == sh {
            cc.emit(0, make_rgba(sw, sh, src)?.at(ts))?;
            return Ok(());
        }

        // Exact 2x2 area box downscale when target is half of 4x AI output (supersampled 2x!)
        if tw * 2 == sw && th * 2 == sh {
            let mut out = vec![0u8; tw * th * 4];
            for y in 0..th {
                let sy0 = (y * 2) * sw;
                let sy1 = (y * 2 + 1) * sw;
                let drow = y * tw;
                for x in 0..tw {
                    let sx0 = x * 2;
                    let sx1 = sx0 + 1;
                    let p00 = (sy0 + sx0) * 4;
                    let p10 = (sy0 + sx1) * 4;
                    let p01 = (sy1 + sx0) * 4;
                    let p11 = (sy1 + sx1) * 4;
                    let dp = (drow + x) * 4;
                    for c in 0..4 {
                        let sum = src[p00 + c] as u32
                            + src[p10 + c] as u32
                            + src[p01 + c] as u32
                            + src[p11 + c] as u32;
                        out[dp + c] = ((sum + 2) >> 2) as u8;
                    }
                }
            }
            cc.emit(0, make_rgba(tw, th, &out)?.at(ts))?;
            return Ok(());
        }

        // General bilinear resize fallback
        let mut out = vec![0u8; tw * th * 4];
        let sx_step = sw as f32 / tw as f32;
        let sy_step = sh as f32 / th as f32;
        for y in 0..th {
            let fy = ((y as f32 + 0.5) * sy_step - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let r0 = y0 * sw;
            let r1 = y1 * sw;
            let dr = y * tw;
            for x in 0..tw {
                let fx = ((x as f32 + 0.5) * sx_step - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f32;
                let p00 = (r0 + x0) * 4;
                let p10 = (r0 + x1) * 4;
                let p01 = (r1 + x0) * 4;
                let p11 = (r1 + x1) * 4;
                let dp = (dr + x) * 4;
                for c in 0..4 {
                    let top =
                        src[p00 + c] as f32 + (src[p10 + c] as f32 - src[p00 + c] as f32) * wx;
                    let bot =
                        src[p01 + c] as f32 + (src[p11 + c] as f32 - src[p01 + c] as f32) * wx;
                    out[dp + c] = clamp_u8(top + (bot - top) * wy);
                }
            }
        }
        cc.emit(0, make_rgba(tw, th, &out)?.at(ts))?;
        Ok(())
    }
}

/// Edge-aware micro-contrast sharpening and optional natural texture blend with the upscaled original.
pub struct StudioDetailEnhance {
    sharpen: f32,
    natural_blend: f32,
}

impl Default for StudioDetailEnhance {
    fn default() -> Self {
        Self {
            sharpen: 0.25,
            natural_blend: 0.08,
        }
    }
}

impl Kernel for StudioDetailEnhance {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::BUFFER);
        c.input_type(1, type_id::BUFFER);
        c.output_type(0, type_id::BUFFER);
    }

    fn initialize(&mut self, cc: &mut KernelCtx) -> Result<()> {
        self.sharpen = cc.option_f64("sharpen", 0.25).clamp(0.0, 1.0) as f32;
        self.natural_blend = cc.option_f64("natural_blend", 0.08).clamp(0.0, 0.5) as f32;
        Ok(())
    }

    fn process(&mut self, cc: &mut KernelCtx) -> Result<()> {
        let orig_pkt = cc
            .input(0)
            .ok_or_else(|| cc.fail("StudioDetailEnhance: missing input 0 (rgba)"))?;
        let sr_pkt = cc
            .input(1)
            .ok_or_else(|| cc.fail("StudioDetailEnhance: missing input 1 (sr_scaled)"))?;
        let ts = sr_pkt.timestamp();

        let (ow, oh, orig) = read_rgba(orig_pkt)?;
        let (w, h, sr) = read_rgba(sr_pkt)?;
        let mut out = sr.to_vec();

        if self.sharpen > 0.005 && w >= 3 && h >= 3 {
            let amt = self.sharpen * 0.85;
            for y in 0..h {
                let ym = y.saturating_sub(1) * w;
                let yc = y * w;
                let yp = (y + 1).min(h - 1) * w;
                for x in 0..w {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let p = (yc + x) * 4;
                    for c in 0..3 {
                        let center = sr[p + c] as f32;
                        let blur = (sr[(ym + xm) * 4 + c] as f32
                            + 2.0 * sr[(ym + x) * 4 + c] as f32
                            + sr[(ym + xp) * 4 + c] as f32
                            + 2.0 * sr[(yc + xm) * 4 + c] as f32
                            + 4.0 * center
                            + 2.0 * sr[(yc + xp) * 4 + c] as f32
                            + sr[(yp + xm) * 4 + c] as f32
                            + 2.0 * sr[(yp + x) * 4 + c] as f32
                            + sr[(yp + xp) * 4 + c] as f32)
                            * (1.0 / 16.0);
                        let diff = (center - blur).clamp(-32.0, 32.0);
                        out[p + c] = clamp_u8(center + diff * amt);
                    }
                }
            }
        }

        if self.natural_blend > 0.005 {
            let nb = self.natural_blend;
            let keep = 1.0 - nb;
            let sx_step = ow as f32 / w as f32;
            let sy_step = oh as f32 / h as f32;
            for y in 0..h {
                let fy = ((y as f32 + 0.5) * sy_step - 0.5).clamp(0.0, (oh - 1) as f32);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(oh - 1);
                let wy = fy - y0 as f32;
                let r0 = y0 * ow;
                let r1 = y1 * ow;
                let dr = y * w;
                for x in 0..w {
                    let fx = ((x as f32 + 0.5) * sx_step - 0.5).clamp(0.0, (ow - 1) as f32);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(ow - 1);
                    let wx = fx - x0 as f32;
                    let p00 = (r0 + x0) * 4;
                    let p10 = (r0 + x1) * 4;
                    let p01 = (r1 + x0) * 4;
                    let p11 = (r1 + x1) * 4;
                    let dp = (dr + x) * 4;
                    for c in 0..3 {
                        let top = orig[p00 + c] as f32
                            + (orig[p10 + c] as f32 - orig[p00 + c] as f32) * wx;
                        let bot = orig[p01 + c] as f32
                            + (orig[p11 + c] as f32 - orig[p01 + c] as f32) * wx;
                        let orig_v = top + (bot - top) * wy;
                        out[dp + c] = clamp_u8(out[dp + c] as f32 * keep + orig_v * nb);
                    }
                }
            }
        }

        cc.emit(0, make_rgba(w, h, &out)?.at(ts))?;
        Ok(())
    }
}
