/**
 * LMFlow Studio WebGPU Compute Shader Acceleration Engine
 *
 * Accelerates the two highest-cost browser image pipelines with mathematically
 * aligned WGSL compute kernels, VRAM buffer pooling, source-image caching, and
 * optional hardware GPU timestamp-query per-node profiling:
 *
 *   1. Cartoon 5-node branch-and-merge DAG:
 *        rgba -+-> StudioEdgeSmooth -> StudioCelPosterize -+-> StudioCartoonMerge -> out
 *              +-> StudioRgbaToGray -> StudioEdgeInk ------+
 *   2. AI Matting & Hair-Level Silhouette postprocess subgraph:
 *        (matte, rgba) -> StudioMatteUpsample -> StudioGuidedRefine
 *                      -> StudioMatteCompose / StudioSilhouetteCompose -> (out, refined_alpha)
 *
 * Every kernel matches the reference Rust lmflow::Kernel math in
 * studio/crates/studio-wasm/src/{cartoon,matting}.rs and gracefully falls back
 * to the Rust WASM CPU executor when WebGPU hardware is absent or unavailable.
 */

const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const UNIFORM_SLOTS = 28;
const TIMESTAMP_CAPACITY = 16; // Up to 8 logical LMFlow nodes (start + end)

const COMMON_WGSL = /* wgsl */ `
fn unpack_rgba(p: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(p & 255u),
    f32((p >> 8u) & 255u),
    f32((p >> 16u) & 255u),
    f32((p >> 24u) & 255u)
  );
}

fn clamp_u8(v: f32) -> u32 {
  return u32(clamp(round(v), 0.0, 255.0));
}

fn pack_rgba(c: vec4<f32>) -> u32 {
  return clamp_u8(c.x)
    | (clamp_u8(c.y) << 8u)
    | (clamp_u8(c.z) << 16u)
    | (clamp_u8(c.w) << 24u);
}
`;

const CARTOON_WGSL = COMMON_WGSL + /* wgsl */ `
struct BilateralParams {
  w: u32,
  h: u32,
  radius: i32,
  axis: u32,       // 0 = horizontal, 1 = vertical
  inv_2s2: f32,
  inv_2c2: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> bi_u: BilateralParams;
@group(0) @binding(1) var<storage, read> bi_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> bi_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn bilateral_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= bi_u.w || gid.y >= bi_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(bi_u.w);
  let hi = i32(bi_u.h);
  let ci = gid.y * bi_u.w + gid.x;
  let cpx = unpack_rgba(bi_src[ci]);
  let r = bi_u.radius;

  var wsum_rgb = vec3<f32>(0.0);
  var wsum = 0.0;

  if (bi_u.axis == 0u) {
    let row = gid.y * bi_u.w;
    for (var d = -r; d <= r; d = d + 1) {
      let nx = u32(clamp(x + d, 0, wi - 1));
      let npx = unpack_rgba(bi_src[row + nx]);
      let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
      let df = diff * 0.5773503;
      let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
      wsum_rgb += npx.xyz * wt;
      wsum += wt;
    }
  } else {
    for (var d = -r; d <= r; d = d + 1) {
      let ny = u32(clamp(y + d, 0, hi - 1));
      let npx = unpack_rgba(bi_src[ny * bi_u.w + gid.x]);
      let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
      let df = diff * 0.5773503;
      let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
      wsum_rgb += npx.xyz * wt;
      wsum += wt;
    }
  }

  let inv = 1.0 / max(wsum, 1e-6);
  bi_dst[ci] = pack_rgba(vec4<f32>(wsum_rgb * inv, cpx.w));
}

struct CelParams {
  w: u32,
  h: u32,
  levels: f32,
  saturation: f32,
  softness: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> cel_u: CelParams;
@group(0) @binding(1) var<storage, read> cel_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> cel_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn cel_posterize(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cel_u.w || gid.y >= cel_u.h) { return; }
  let i = gid.y * cel_u.w + gid.x;
  let spx = unpack_rgba(cel_src[i]);
  var rgb = spx.xyz / 255.0;

  let luma = 0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
  rgb = clamp(vec3<f32>(luma) + (rgb - vec3<f32>(luma)) * cel_u.saturation, vec3<f32>(0.0), vec3<f32>(1.0));

  let new_luma = clamp(0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z, 1e-4, 1.0);
  let step_v = 1.0 / max(cel_u.levels - 1.0, 1.0);
  let scaled = new_luma / step_v;
  let floor_v = floor(scaled);
  let frac = scaled - floor_v;
  let edge = clamp((frac - (0.5 - cel_u.softness)) / (2.0 * cel_u.softness), 0.0, 1.0);
  let smooth_v = edge * edge * (3.0 - 2.0 * edge);
  let q_luma = clamp((floor_v + smooth_v) * step_v, 0.0, 1.0);

  let ratio = q_luma / new_luma;
  let out_rgb = clamp(rgb * ratio, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0;
  cel_dst[i] = pack_rgba(vec4<f32>(out_rgb, spx.w));
}

struct DimParams {
  w: u32,
  h: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> gray_u: DimParams;
@group(0) @binding(1) var<storage, read> gray_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> gray_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn rgba_to_gray(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gray_u.w || gid.y >= gray_u.h) { return; }
  let i = gid.y * gray_u.w + gid.x;
  let p = gray_src[i];
  let r = p & 255u;
  let g = (p >> 8u) & 255u;
  let b = (p >> 16u) & 255u;
  let y = (77u * r + 150u * g + 29u * b) >> 8u;
  gray_dst[i] = f32(y);
}

@group(0) @binding(0) var<uniform> g3_u: DimParams;
@group(0) @binding(1) var<storage, read> g3_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> g3_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn ink_gauss3x3(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= g3_u.w || gid.y >= g3_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(g3_u.w);
  let hi = i32(g3_u.h);
  let xm = u32(max(x - 1, 0));
  let xp = u32(min(x + 1, wi - 1));
  let ym = u32(max(y - 1, 0));
  let yp = u32(min(y + 1, hi - 1));
  let w = g3_u.w;

  let sum = g3_src[ym * w + xm]
    + 2.0 * g3_src[ym * w + gid.x]
    + g3_src[ym * w + xp]
    + 2.0 * g3_src[gid.y * w + xm]
    + 4.0 * g3_src[gid.y * w + gid.x]
    + 2.0 * g3_src[gid.y * w + xp]
    + g3_src[yp * w + xm]
    + 2.0 * g3_src[yp * w + gid.x]
    + g3_src[yp * w + xp];
  g3_dst[gid.y * w + gid.x] = sum * (1.0 / 16.0);
}

struct InkParams {
  w: u32,
  h: u32,
  low: f32,
  inv_span: f32,
  edge_strength: f32,
  rad: i32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> ink_u: InkParams;
@group(0) @binding(1) var<storage, read> ink_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> ink_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn ink_sobel(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ink_u.w || gid.y >= ink_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(ink_u.w);
  let hi = i32(ink_u.h);
  let xm = u32(max(x - 1, 0));
  let xp = u32(min(x + 1, wi - 1));
  let ym = u32(max(y - 1, 0));
  let yp = u32(min(y + 1, hi - 1));
  let w = ink_u.w;

  let tl = ink_src[ym * w + xm];
  let tc = ink_src[ym * w + gid.x];
  let tr = ink_src[ym * w + xp];
  let ml = ink_src[gid.y * w + xm];
  let mr = ink_src[gid.y * w + xp];
  let bl = ink_src[yp * w + xm];
  let bc = ink_src[yp * w + gid.x];
  let br = ink_src[yp * w + xp];

  let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
  let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
  let mag = sqrt(gx * gx + gy * gy) * 0.25;
  let t = clamp((mag - ink_u.low) * ink_u.inv_span, 0.0, 1.0);
  let smooth_v = t * t * (3.0 - 2.0 * t);
  ink_dst[gid.y * w + gid.x] = clamp(smooth_v * ink_u.edge_strength, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn ink_dilate_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ink_u.w || gid.y >= ink_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(ink_u.w);
  let hi = i32(ink_u.h);
  let rad = ink_u.rad;
  let w = ink_u.w;

  var mx = 0.0;
  if (rad <= 0) {
    mx = ink_src[gid.y * w + gid.x];
  } else {
    for (var dy = -rad; dy <= rad; dy = dy + 1) {
      let ny = u32(clamp(y + dy, 0, hi - 1));
      let row = ny * w;
      for (var dx = -rad; dx <= rad; dx = dx + 1) {
        let nx = u32(clamp(x + dx, 0, wi - 1));
        mx = max(mx, ink_src[row + nx]);
      }
    }
  }
  // Match Rust edges u8 mask: 255 = clean paper, 0 = full ink
  ink_dst[gid.y * w + gid.x] = clamp(round((1.0 - mx) * 255.0), 0.0, 255.0);
}

struct MergeParams {
  w: u32,
  h: u32,
  ink_opacity: f32,
  _pad0: f32,
  ink_r: f32,
  ink_g: f32,
  ink_b: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> mrg_u: MergeParams;
@group(0) @binding(1) var<storage, read> mrg_cel: array<u32>;
@group(0) @binding(2) var<storage, read> mrg_edges: array<f32>;
@group(0) @binding(3) var<storage, read_write> mrg_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn cartoon_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mrg_u.w || gid.y >= mrg_u.h) { return; }
  let i = gid.y * mrg_u.w + gid.x;
  let cel = unpack_rgba(mrg_cel[i]);
  let ink_amt = (1.0 - mrg_edges[i] / 255.0) * mrg_u.ink_opacity;
  let keep = 1.0 - ink_amt;
  let ink_rgb = vec3<f32>(mrg_u.ink_r, mrg_u.ink_g, mrg_u.ink_b);
  let out_rgb = cel.xyz * keep + ink_rgb * ink_amt;
  mrg_dst[i] = pack_rgba(vec4<f32>(out_rgb, cel.w));
}
`;

const MATTING_WGSL = COMMON_WGSL + /* wgsl */ `
struct UpsampleParams {
  dw: u32,
  dh: u32,
  mw: u32,
  mh: u32,
  norm_min: f32,
  norm_inv_span: f32,
  gamma: f32,
  _pad0: f32,
};

@group(0) @binding(0) var<uniform> up_u: UpsampleParams;
@group(0) @binding(1) var<storage, read> up_matte: array<f32>;
@group(0) @binding(2) var<storage, read_write> up_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn matte_upsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= up_u.dw || gid.y >= up_u.dh) { return; }
  let scale_x = f32(up_u.mw) / f32(up_u.dw);
  let scale_y = f32(up_u.mh) / f32(up_u.dh);

  let fy = clamp((f32(gid.y) + 0.5) * scale_y - 0.5, 0.0, f32(up_u.mh - 1u));
  let fx = clamp((f32(gid.x) + 0.5) * scale_x - 0.5, 0.0, f32(up_u.mw - 1u));
  let y0 = u32(floor(fy));
  let x0 = u32(floor(fx));
  let y1 = min(y0 + 1u, up_u.mh - 1u);
  let x1 = min(x0 + 1u, up_u.mw - 1u);
  let wy = fy - f32(y0);
  let wx = fx - f32(x0);

  let n00 = clamp((up_matte[y0 * up_u.mw + x0] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);
  let n10 = clamp((up_matte[y0 * up_u.mw + x1] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);
  let n01 = clamp((up_matte[y1 * up_u.mw + x0] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);
  let n11 = clamp((up_matte[y1 * up_u.mw + x1] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);

  var v = (n00 * (1.0 - wx) + n10 * wx) * (1.0 - wy)
    + (n01 * (1.0 - wx) + n11 * wx) * wy;
  v = clamp(v, 0.0, 1.0);
  if (abs(up_u.gamma - 1.0) > 1e-3) {
    v = pow(v, up_u.gamma);
  }
  let u8v = clamp(round(v * 255.0), 0.0, 255.0);
  up_dst[gid.y * up_u.dw + gid.x] = u8v / 255.0;
}

struct DimParams {
  w: u32,
  h: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> gp_u: DimParams;
@group(0) @binding(1) var<storage, read> gp_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> gp_alpha: array<f32>;
@group(0) @binding(3) var<storage, read_write> gp_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn guided_prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gp_u.w || gid.y >= gp_u.h) { return; }
  let i = gid.y * gp_u.w + gid.x;
  let px = unpack_rgba(gp_rgba[i]);
  let g = (0.299 * px.x + 0.587 * px.y + 0.114 * px.z) * (1.0 / 255.0);
  let p = gp_alpha[i];
  gp_dst[i] = vec4<f32>(g, p, g * p, g * g);
}

struct BoxParams {
  w: u32,
  h: u32,
  radius: i32,
  axis: u32, // 0 = H, 1 = V
};

@group(0) @binding(0) var<uniform> box_u: BoxParams;
@group(0) @binding(1) var<storage, read> box_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> box_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn box_mean_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= box_u.w || gid.y >= box_u.h) { return; }
  let r = box_u.radius;
  let w = box_u.w;
  var acc = vec4<f32>(0.0);

  if (box_u.axis == 0u) {
    let x = i32(gid.x);
    let x0 = max(x - r, 0);
    let x1 = min(x + r + 1, i32(w));
    let row = gid.y * w;
    for (var nx = x0; nx < x1; nx = nx + 1) {
      acc += box_src[row + u32(nx)];
    }
    box_dst[row + gid.x] = acc / f32(x1 - x0);
  } else {
    let y = i32(gid.y);
    let y0 = max(y - r, 0);
    let y1 = min(y + r + 1, i32(box_u.h));
    for (var ny = y0; ny < y1; ny = ny + 1) {
      acc += box_src[u32(ny) * w + gid.x];
    }
    box_dst[gid.y * w + gid.x] = acc / f32(y1 - y0);
  }
}

struct GuidedParams {
  w: u32,
  h: u32,
  eps: f32,
  blend: f32,
};

@group(0) @binding(0) var<uniform> gab_u: GuidedParams;
@group(0) @binding(1) var<storage, read> gab_means: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> gab_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn guided_ab(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gab_u.w || gid.y >= gab_u.h) { return; }
  let i = gid.y * gab_u.w + gid.x;
  let m = gab_means[i];
  let cov = m.z - m.x * m.y;
  let var_i = max(m.w - m.x * m.x, 0.0);
  let a = cov / (var_i + gab_u.eps);
  let b = m.y - a * m.x;
  gab_dst[i] = vec4<f32>(a, b, 0.0, 0.0);
}

@group(0) @binding(0) var<uniform> gap_u: GuidedParams;
@group(0) @binding(1) var<storage, read> gap_mean_ab: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gap_gp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gap_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn guided_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gap_u.w || gid.y >= gap_u.h) { return; }
  let i = gid.y * gap_u.w + gid.x;
  let ab = gap_mean_ab[i];
  let gp = gap_gp[i];
  let guided = clamp(ab.x * gp.x + ab.y, 0.0, 1.0);
  gap_dst[i] = guided * gap_u.blend + gp.y * (1.0 - gap_u.blend);
}

struct GaussParams {
  w: u32,
  h: u32,
  radius: i32,
  axis: u32,
  weights: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> gs_u: GaussParams;
@group(0) @binding(1) var<storage, read> gs_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> gs_dst: array<f32>;

fn gauss_weight(idx: u32) -> f32 {
  return gs_u.weights[idx >> 2u][idx & 3u];
}

@compute @workgroup_size(16, 16)
fn gauss_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gs_u.w || gid.y >= gs_u.h) { return; }
  let r = gs_u.radius;
  let w = gs_u.w;
  var acc = 0.0;

  if (gs_u.axis == 0u) {
    let x = i32(gid.x);
    let wi = i32(w);
    let row = gid.y * w;
    for (var d = -r; d <= r; d = d + 1) {
      let nx = u32(clamp(x + d, 0, wi - 1));
      acc += gs_src[row + nx] * gauss_weight(u32(d + r));
    }
    gs_dst[row + gid.x] = acc;
  } else {
    let y = i32(gid.y);
    let hi = i32(gs_u.h);
    for (var d = -r; d <= r; d = d + 1) {
      let ny = u32(clamp(y + d, 0, hi - 1));
      acc += gs_src[ny * w + gid.x] * gauss_weight(u32(d + r));
    }
    gs_dst[gid.y * w + gid.x] = acc;
  }
}

struct PackAlphaParams {
  n: u32,
  n_u32: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> pa_u: PackAlphaParams;
@group(0) @binding(1) var<storage, read> pa_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> pa_quant: array<f32>;
@group(0) @binding(3) var<storage, read_write> pa_packed: array<u32>;

@compute @workgroup_size(64)
fn quantize_pack_alpha(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= pa_u.n_u32) { return; }
  let base = idx * 4u;
  var packed = 0u;
  for (var k = 0u; k < 4u; k = k + 1u) {
    let p = base + k;
    if (p < pa_u.n) {
      let q = clamp_u8(clamp(pa_src[p], 0.0, 1.0) * 255.0);
      pa_quant[p] = f32(q) / 255.0;
      packed = packed | (q << (k * 8u));
    }
  }
  pa_packed[idx] = packed;
}

@group(0) @binding(0) var<uniform> dc_u: DimParams;
@group(0) @binding(1) var<storage, read> dc_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> dc_alpha: array<f32>;
@group(0) @binding(3) var<storage, read_write> dc_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn decontam_prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dc_u.w || gid.y >= dc_u.h) { return; }
  let i = gid.y * dc_u.w + gid.x;
  let px = unpack_rgba(dc_rgba[i]);
  let a = dc_alpha[i];
  let wt = a * a;
  dc_dst[i] = vec4<f32>(px.xyz * wt, wt);
}

@group(0) @binding(0) var<uniform> r2v_u: DimParams;
@group(0) @binding(1) var<storage, read> r2v_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> r2v_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn rgba_to_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= r2v_u.w || gid.y >= r2v_u.h) { return; }
  let i = gid.y * r2v_u.w + gid.x;
  let px = unpack_rgba(r2v_rgba[i]);
  r2v_dst[i] = vec4<f32>(px.xyz, 255.0);
}

struct MatteComposeParams {
  w: u32,
  h: u32,
  bg_mode: u32,
  decontaminate: u32,
  bg1_r: f32,
  bg1_g: f32,
  bg1_b: f32,
  _pad0: f32,
  bg2_r: f32,
  bg2_g: f32,
  bg2_b: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> mc_u: MatteComposeParams;
@group(0) @binding(1) var<storage, read> mc_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> mc_alpha: array<f32>;
@group(0) @binding(3) var<storage, read> mc_decontam: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> mc_blur_bg: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> mc_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn matte_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mc_u.w || gid.y >= mc_u.h) { return; }
  let i = gid.y * mc_u.w + gid.x;
  let src = unpack_rgba(mc_rgba[i]);
  let a = mc_alpha[i];
  let inv_a = 1.0 - a;

  var fg = src.xyz;
  if (mc_u.decontaminate != 0u && a > 0.02 && a < 0.92) {
    let m = mc_decontam[i];
    if (m.w > 1e-4) {
      let est = clamp(m.xyz / m.w, vec3<f32>(0.0), vec3<f32>(255.0));
      let t = (1.0 - a) * 0.72;
      fg = clamp(round(src.xyz * (1.0 - t) + est * t), vec3<f32>(0.0), vec3<f32>(255.0));
    }
  }

  let bg1 = vec3<f32>(mc_u.bg1_r, mc_u.bg1_g, mc_u.bg1_b);
  let bg2 = vec3<f32>(mc_u.bg2_r, mc_u.bg2_g, mc_u.bg2_b);

  if (mc_u.bg_mode == 1u) {
    mc_dst[i] = pack_rgba(vec4<f32>(fg * a + bg1 * inv_a, 255.0));
  } else if (mc_u.bg_mode == 2u) {
    let denom_x = f32(max(mc_u.w - 1u, 1u));
    let denom_y = f32(max(mc_u.h - 1u, 1u));
    let gx = f32(gid.x) / denom_x;
    let gy = f32(gid.y) / denom_y;
    let t = clamp(0.35 * gx + 0.65 * gy, 0.0, 1.0);
    let bg = bg1 * (1.0 - t) + bg2 * t;
    mc_dst[i] = pack_rgba(vec4<f32>(fg * a + bg * inv_a, 255.0));
  } else if (mc_u.bg_mode == 3u) {
    let bg_img = clamp(round(mc_blur_bg[i].xyz), vec3<f32>(0.0), vec3<f32>(255.0));
    mc_dst[i] = pack_rgba(vec4<f32>(fg * a + bg_img * inv_a, 255.0));
  } else {
    mc_dst[i] = pack_rgba(vec4<f32>(fg, a * 255.0));
  }
}

struct SilhouetteParams {
  w: u32,
  h: u32,
  bg_mode: u32,
  contrast: f32,
  fg_r: f32,
  fg_g: f32,
  fg_b: f32,
  _pad0: f32,
  bg1_r: f32,
  bg1_g: f32,
  bg1_b: f32,
  _pad1: f32,
  bg2_r: f32,
  bg2_g: f32,
  bg2_b: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> sil_u: SilhouetteParams;
@group(0) @binding(1) var<storage, read> sil_alpha: array<f32>;
@group(0) @binding(2) var<storage, read_write> sil_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn silhouette_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= sil_u.w || gid.y >= sil_u.h) { return; }
  let i = gid.y * sil_u.w + gid.x;
  var a = sil_alpha[i];
  if (abs(sil_u.contrast - 1.0) > 1e-3) {
    a = clamp((a - 0.5) * sil_u.contrast + 0.5, 0.0, 1.0);
  }
  let inv_a = 1.0 - a;
  let fg = vec3<f32>(sil_u.fg_r, sil_u.fg_g, sil_u.fg_b);
  let bg1 = vec3<f32>(sil_u.bg1_r, sil_u.bg1_g, sil_u.bg1_b);
  let bg2 = vec3<f32>(sil_u.bg2_r, sil_u.bg2_g, sil_u.bg2_b);

  if (sil_u.bg_mode == 1u) {
    sil_dst[i] = pack_rgba(vec4<f32>(fg * a + bg1 * inv_a, 255.0));
  } else if (sil_u.bg_mode == 2u) {
    let denom_x = f32(max(sil_u.w - 1u, 1u));
    let denom_y = f32(max(sil_u.h - 1u, 1u));
    let gx = f32(gid.x) / denom_x;
    let gy = f32(gid.y) / denom_y;
    let t = clamp(0.3 * gx + 0.7 * gy, 0.0, 1.0);
    let bg = bg1 * (1.0 - t) + bg2 * t;
    sil_dst[i] = pack_rgba(vec4<f32>(fg * a + bg * inv_a, 255.0));
  } else {
    sil_dst[i] = pack_rgba(vec4<f32>(fg, a * 255.0));
  }
}
`;

function clampNum(v, lo, hi, fallback) {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(hi, Math.max(lo, n));
}

function parseHexRgb(hex, fallback) {
  const s = String(hex || "").trim().replace(/^#/, "");
  if (s.length === 6) {
    const r = parseInt(s.slice(0, 2), 16);
    const g = parseInt(s.slice(2, 4), 16);
    const b = parseInt(s.slice(4, 6), 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  if (s.length === 3) {
    const r = parseInt(s[0] + s[0], 16);
    const g = parseInt(s[1] + s[1], 16);
    const b = parseInt(s[2] + s[2], 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return fallback;
}

function isSoftwareAdapter(adapter) {
  if (!adapter) return true;
  if (adapter.isFallbackAdapter) return true;
  const info = adapter.info || {};
  if (info.isFallbackAdapter) return true;
  const desc = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ");
  return /swiftshader|llvmpipe|softpipe|lavapipe|microsoft basic render|warp/i.test(desc);
}


const DEPTH_WGSL = COMMON_WGSL + /* wgsl */ `
struct DepthPrepParams {
  w: u32,
  h: u32,
  boost: f32,
  _pad0: f32,
};

@group(0) @binding(0) var<uniform> dp_u: DepthPrepParams;
@group(0) @binding(1) var<storage, read> dp_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> dp_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn depth_highlight_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dp_u.w || gid.y >= dp_u.h) { return; }
  let ci = gid.y * dp_u.w + gid.x;
  let px = unpack_rgba(dp_rgba[ci]);
  var rgb = px.xyz;
  if (dp_u.boost > 0.001) {
    let lum = (0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z) * (1.0 / 255.0);
    let hi = clamp((lum - 0.72) / 0.28, 0.0, 1.0);
    let gain = 1.0 + hi * hi * dp_u.boost;
    rgb = rgb * gain;
  }
  dp_dst[ci] = vec4<f32>(rgb, px.w);
}

struct DepthBokehParams {
  w: u32,
  h: u32,
  mode: u32,        // 0 = optical, 1 = portrait_pop, 2 = depth_fog, 3 = tilt_shift
  _pad0: u32,
  focus_depth: f32,
  focus_range: f32,
  inv_span: f32,
  inv_h: f32,
  fog_r: f32,
  fog_g: f32,
  fog_b: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> db_u: DepthBokehParams;
@group(0) @binding(1) var<storage, read> db_src: array<u32>;
@group(0) @binding(2) var<storage, read> db_depth: array<f32>;
@group(0) @binding(3) var<storage, read> db_b1: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> db_b2: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> db_b3: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> db_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn depth_bokeh_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= db_u.w || gid.y >= db_u.h) { return; }
  let ci = gid.y * db_u.w + gid.x;
  let orig = unpack_rgba(db_src[ci]);
  let d = clamp(db_depth[ci], 0.0, 1.0);
  let yn = (f32(gid.y) + 0.5) * db_u.inv_h;

  var raw_dist = abs(d - db_u.focus_depth);
  if (db_u.mode == 3u) {
    let band_dist = abs(yn - (1.0 - db_u.focus_depth));
    raw_dist = band_dist * 0.72 + raw_dist * 0.28;
  }

  let t = clamp((raw_dist - db_u.focus_range * 0.5) * db_u.inv_span * 1.45, 0.0, 1.0);
  let coc = t * t * (3.0 - 2.0 * t);

  let c0 = orig.xyz;
  let c1 = db_b1[ci].xyz;
  let c2 = db_b2[ci].xyz;
  let c3 = db_b3[ci].xyz;

  let scaled = coc * 3.0;
  var rgb = c0;
  if (scaled <= 1.0) {
    rgb = mix(c0, c1, scaled);
  } else if (scaled <= 2.0) {
    rgb = mix(c1, c2, scaled - 1.0);
  } else {
    rgb = mix(c2, c3, clamp(scaled - 2.0, 0.0, 1.0));
  }

  if (db_u.mode == 1u) {
    let in_focus = 1.0 - coc;
    let lum = 0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
    let sat_gain = 1.0 + in_focus * 0.10 - coc * 0.14;
    let bri_gain = 1.0 + in_focus * 0.04 - coc * 0.10;
    let sat = vec3<f32>(lum) + (rgb - vec3<f32>(lum)) * sat_gain;
    rgb = vec3<f32>(sat.x * bri_gain, sat.y * bri_gain, sat.z * (bri_gain + coc * 0.03));
  } else if (db_u.mode == 2u) {
    let far = clamp(1.0 - d, 0.0, 1.0);
    let fog = clamp(far * far * 0.52, 0.0, 0.58);
    let fog_c = vec3<f32>(db_u.fog_r, db_u.fog_g, db_u.fog_b);
    rgb = mix(rgb, fog_c, fog);
  }

  db_dst[ci] = pack_rgba(vec4<f32>(rgb, orig.w));
}
`;

class UniformSlab {
  constructor(device) {
    this.device = device;
    this.buf = device.createBuffer({
      size: UNIFORM_STRIDE * UNIFORM_SLOTS,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.arrayBuf = new ArrayBuffer(UNIFORM_STRIDE * UNIFORM_SLOTS);
    this.dv = new DataView(this.arrayBuf);
    this.cursor = 0;
  }

  reset() {
    this.cursor = 0;
  }

  alloc(size, writer) {
    if (this.cursor >= UNIFORM_SLOTS) {
      throw new Error("WebGPU UniformSlab overflow");
    }
    const offset = this.cursor * UNIFORM_STRIDE;
    this.cursor += 1;
    new Uint8Array(this.arrayBuf, offset, size).fill(0);
    writer(this.dv, offset);
    return { buffer: this.buf, offset, size };
  }

  flush() {
    if (this.cursor === 0) return;
    this.device.queue.writeBuffer(this.buf, 0, this.arrayBuf, 0, this.cursor * UNIFORM_STRIDE);
  }

  destroy() {
    this.buf?.destroy();
  }
}

export class WebGpuStudioEngine {
  constructor() {
    this.initPromise = null;
    this._initMode = null;
    this.ready = false;
    this.device = null;
    this.adapterInfo = null;
    this.isSoftware = false;
    this.hasTimestamp = false;
    this.hasF16 = false;
    this.maxStorageBinding = 0;

    this.slab = null;
    this.querySet = null;
    this.queryResolveBuf = null;
    this.queryReadBuf = null;

    this.cartoonPipes = null;
    this.mattingPipes = null;
    this.depthPipes = null;

    this.pool = null;
    this.uploadedImageKey = null;
    this.matteBuf = null;
    this.matteKey = null;
    this.matteLen = 0;
  }

  async init(mode = "auto") {
    if (mode === "off") {
      this.dispose();
      return { available: false, reason: "disabled" };
    }
    if (this.initPromise && this._initMode === mode) {
      return this.initPromise;
    }
    this._initMode = mode;
    this.initPromise = this._doInit(mode);
    return this.initPromise;
  }

  async _doInit(mode) {
    try {
      if (!self.navigator?.gpu) {
        return { available: false, reason: "no-navigator-gpu" };
      }
      let adapter = await self.navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter && mode === "force") {
        adapter = await self.navigator.gpu.requestAdapter({ forceFallbackAdapter: true });
      }
      if (!adapter) {
        return { available: false, reason: "no-adapter" };
      }

      const software = isSoftwareAdapter(adapter);
      if (software && mode !== "force") {
        const info = adapter.info || {};
        return {
          available: false,
          reason: "software-adapter",
          isSoftware: true,
          vendor: info.vendor || "",
          architecture: info.architecture || "",
          device: info.device || "",
          description: info.description || "",
        };
      }

      const wantTimestamp = adapter.features?.has("timestamp-query") ?? false;
      const hasF16 = adapter.features?.has("shader-f16") ?? false;
      let device = null;
      let hasTimestamp = false;
      if (wantTimestamp) {
        try {
          device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
          hasTimestamp = true;
        } catch {
          device = await adapter.requestDevice();
          hasTimestamp = false;
        }
      } else {
        device = await adapter.requestDevice();
      }

      this.device = device;
      this.adapterInfo = adapter.info || {};
      this.isSoftware = software;
      this.hasTimestamp = hasTimestamp;
      this.hasF16 = hasF16;
      this.maxStorageBinding = device.limits?.maxStorageBufferBindingSize || 134217728;
      this.slab = new UniformSlab(device);

      if (hasTimestamp) {
        this.querySet = device.createQuerySet({ type: "timestamp", count: TIMESTAMP_CAPACITY });
        this.queryResolveBuf = device.createBuffer({
          size: TIMESTAMP_CAPACITY * 8,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        this.queryReadBuf = device.createBuffer({
          size: TIMESTAMP_CAPACITY * 8,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }

      device.lost.then(() => {
        this.dispose();
      });

      this.ready = true;
      return {
        available: true,
        isSoftware: software,
        hasTimestamp,
        hasF16,
        vendor: this.adapterInfo.vendor || "",
        architecture: this.adapterInfo.architecture || "",
        device: this.adapterInfo.device || "",
        description: this.adapterInfo.description || "",
      };
    } catch (err) {
      this.dispose();
      return { available: false, reason: err?.message || String(err) };
    }
  }

  dispose() {
    this.ready = false;
    this.initPromise = null;
    this.cartoonPipes = null;
    this.mattingPipes = null;
    this.depthPipes = null;
    this._destroyPool();
    this.matteBuf?.destroy();
    this.matteBuf = null;
    this.matteKey = null;
    this.matteLen = 0;
    this.slab?.destroy();
    this.slab = null;
    this.querySet?.destroy();
    this.querySet = null;
    this.queryResolveBuf?.destroy();
    this.queryResolveBuf = null;
    this.queryReadBuf?.destroy();
    this.queryReadBuf = null;
    try {
      this.device?.destroy();
    } catch {
      // ignore
    }
    this.device = null;
  }

  releaseBuffers() {
    this._destroyPool();
    if (this.matteBuf) {
      try {
        this.matteBuf.destroy();
      } catch {
        // ignore
      }
      this.matteBuf = null;
      this.matteKey = null;
      this.matteLen = 0;
    }
  }

  _destroyPool() {
    if (!this.pool) return;
    for (const buf of Object.values(this.pool)) {
      if (buf && typeof buf.destroy === "function") {
        buf.destroy();
      }
    }
    this.pool = null;
    this.uploadedImageKey = null;
  }

  _ensurePool(w, h, needVec4, needDepth = false) {
    const n = w * h;
    const rgbaBytes = n * 4;
    const vec4Bytes = n * 16;
    const packedAlphaBytes = Math.ceil(n / 4) * 4;

    if (needVec4 && vec4Bytes > this.maxStorageBinding) {
      throw new Error("Image exceeds WebGPU maxStorageBufferBindingSize");
    }
    if (rgbaBytes > this.maxStorageBinding) {
      throw new Error("Image exceeds WebGPU maxStorageBufferBindingSize");
    }

    if (this.pool && this.pool.w === w && this.pool.h === h) {
      if (needVec4 && !this.pool.vec4A) {
        const S = GPUBufferUsage.STORAGE;
        this.pool.vec4A = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.vec4B = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.vec4C = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.packedAlpha = this.device.createBuffer({
          size: packedAlphaBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.pool.readAlpha = this.device.createBuffer({
          size: packedAlphaBytes,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }
      if (needDepth && !this.pool.vec4D) {
        const S = GPUBufferUsage.STORAGE;
        this.pool.vec4D = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.vec4E = this.device.createBuffer({ size: vec4Bytes, usage: S });
      }
      return this.pool;
    }

    this._destroyPool();
    const d = this.device;
    const S = GPUBufferUsage.STORAGE;
    const pool = {
      w,
      h,
      n,
      rgbaBytes,
      packedAlphaBytes,
      srcRgba: d.createBuffer({ size: rgbaBytes, usage: S | GPUBufferUsage.COPY_DST }),
      rgbaA: d.createBuffer({ size: rgbaBytes, usage: S | GPUBufferUsage.COPY_SRC }),
      rgbaB: d.createBuffer({ size: rgbaBytes, usage: S | GPUBufferUsage.COPY_DST }),
      scalarA: d.createBuffer({ size: rgbaBytes, usage: S }),
      scalarB: d.createBuffer({ size: rgbaBytes, usage: S }),
      readRgba: d.createBuffer({ size: rgbaBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      vec4A: null,
      vec4B: null,
      vec4C: null,
      vec4D: null,
      vec4E: null,
      packedAlpha: null,
      readAlpha: null,
    };
    if (needVec4) {
      pool.vec4A = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.vec4B = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.vec4C = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.packedAlpha = d.createBuffer({ size: packedAlphaBytes, usage: S | GPUBufferUsage.COPY_SRC });
      pool.readAlpha = d.createBuffer({ size: packedAlphaBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    if (needDepth) {
      pool.vec4D = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.vec4E = d.createBuffer({ size: vec4Bytes, usage: S });
    }
    this.pool = pool;
    return pool;
  }

  _uploadSourceRgba(pool, rgba, imageKey) {
    const key = imageKey ? imageKey + "@" + pool.w + "x" + pool.h : null;
    if (key && this.uploadedImageKey === key) {
      return;
    }
    this.device.queue.writeBuffer(pool.srcRgba, 0, rgba.buffer, rgba.byteOffset, pool.rgbaBytes);
    this.uploadedImageKey = key;
  }

  _uploadMatte(matte, mw, mh, cacheKey) {
    const len = mw * mh;
    const bytes = len * 4;
    const key = cacheKey ? cacheKey + "@" + mw + "x" + mh : null;
    if (this.matteBuf && key && this.matteKey === key && this.matteLen === len) {
      return this.matteBuf;
    }
    if (!this.matteBuf || this.matteLen !== len) {
      this.matteBuf?.destroy();
      this.matteBuf = this.device.createBuffer({
        size: Math.max(4, bytes),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.matteLen = len;
    }
    this.device.queue.writeBuffer(this.matteBuf, 0, matte.buffer, matte.byteOffset, bytes);
    this.matteKey = key;
    return this.matteBuf;
  }

  _ensureCartoonPipelines() {
    if (this.cartoonPipes) return this.cartoonPipes;
    const d = this.device;
    const mod = d.createShaderModule({ label: "lmflow-studio-cartoon", code: CARTOON_WGSL });
    const mk = (entryPoint) =>
      d.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint } });
    this.cartoonPipes = {
      bilateral: mk("bilateral_pass"),
      cel: mk("cel_posterize"),
      gray: mk("rgba_to_gray"),
      gauss3: mk("ink_gauss3x3"),
      sobel: mk("ink_sobel"),
      dilate: mk("ink_dilate_encode"),
      merge: mk("cartoon_merge"),
    };
    return this.cartoonPipes;
  }

  _ensureMattingPipelines() {
    if (this.mattingPipes) return this.mattingPipes;
    const d = this.device;
    const mod = d.createShaderModule({ label: "lmflow-studio-matting", code: MATTING_WGSL });
    const mk = (entryPoint) =>
      d.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint } });
    this.mattingPipes = {
      upsample: mk("matte_upsample"),
      guidedPrepare: mk("guided_prepare"),
      boxMean: mk("box_mean_vec4"),
      guidedAb: mk("guided_ab"),
      guidedApply: mk("guided_apply"),
      gaussF32: mk("gauss_f32"),
      packAlpha: mk("quantize_pack_alpha"),
      decontamPrepare: mk("decontam_prepare"),
      rgbaToVec4: mk("rgba_to_vec4"),
      matteCompose: mk("matte_compose"),
      silhouetteCompose: mk("silhouette_compose"),
    };
    return this.mattingPipes;
  }

  _ensureDepthPipelines() {
    if (this.depthPipes) return this.depthPipes;
    const d = this.device;
    const mod = d.createShaderModule({ label: "lmflow-studio-depth", code: DEPTH_WGSL });
    const mk = (entryPoint) =>
      d.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint } });
    this.depthPipes = {
      highlightPrep: mk("depth_highlight_prep"),
      bokehCompose: mk("depth_bokeh_compose"),
    };
    return this.depthPipes;
  }

  _dispatch2d(encoder, pipeline, bindings, wgX, wgY, tsWrites = undefined) {
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map((resource, binding) => ({ binding, resource })),
    });
    const desc = tsWrites ? { timestampWrites: tsWrites } : undefined;
    const pass = encoder.beginComputePass(desc);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wgX, wgY);
    pass.end();
  }

  _tsDesc(startIdx, endIdx) {
    if (!this.hasTimestamp || !this.querySet) return undefined;
    const d = { querySet: this.querySet };
    if (startIdx !== null && startIdx !== undefined) d.beginningOfPassWriteIndex = startIdx;
    if (endIdx !== null && endIdx !== undefined) d.endOfPassWriteIndex = endIdx;
    return d;
  }

  async _readTimestamps(nodeNames, fallbackWallMs) {
    const timings = {};
    const nodeStats = [];
    let gotGpuTicks = false;

    if (this.hasTimestamp && this.queryReadBuf) {
      await this.queryReadBuf.mapAsync(GPUMapMode.READ);
      const raw = new BigUint64Array(this.queryReadBuf.getMappedRange().slice(0, nodeNames.length * 2 * 8));
      this.queryReadBuf.unmap();

      let totalNs = 0n;
      const nodeNs = [];
      for (let i = 0; i < nodeNames.length; i++) {
        const t0 = raw[i * 2];
        const t1 = raw[i * 2 + 1];
        const dt = t1 > t0 ? t1 - t0 : 0n;
        nodeNs.push(dt);
        totalNs += dt;
      }

      if (totalNs > 0n) {
        gotGpuTicks = true;
        for (let i = 0; i < nodeNames.length; i++) {
          const us = Number(nodeNs[i]) / 1000;
          const ms = Math.max(0.05, Number((us / 1000).toFixed(2)));
          timings[nodeNames[i]] = ms;
          nodeStats.push({
            nodeName: nodeNames[i],
            calls: 1,
            totalProcessUs: Math.round(us),
            maxProcessUs: Math.round(us),
          });
        }
      }
    }

    if (!gotGpuTicks) {
      const perNodeMs = Math.max(0.05, Number((fallbackWallMs / Math.max(1, nodeNames.length)).toFixed(2)));
      const perNodeUs = Math.round(perNodeMs * 1000);
      for (const name of nodeNames) {
        timings[name] = perNodeMs;
        nodeStats.push({
          nodeName: name,
          calls: 1,
          totalProcessUs: perNodeUs,
          maxProcessUs: perNodeUs,
        });
      }
    }
    return { timings, nodeStats };
  }

  async runCartoon(rgba, w, h, params = {}, imageKey = null) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const tWall0 = performance.now();
    const pool = this._ensurePool(w, h, false);
    const pipes = this._ensureCartoonPipelines();
    this._uploadSourceRgba(pool, rgba, imageKey);

    const radius = Math.round(clampNum(params.smooth_radius ?? params.radius, 1, 8, 3));
    const sigmaColor = clampNum(params.sigma_color, 6.0, 120.0, 32.0);
    const passes = Math.round(clampNum(params.passes, 1, 4, 2));
    const levels = Math.round(clampNum(params.levels, 3, 16, 6));
    const saturation = clampNum(params.saturation, 0.5, 2.2, 1.25);
    const softness = clampNum(params.softness, 0.02, 0.5, 0.22);
    const threshold = clampNum(params.edge_threshold ?? params.threshold, 5.0, 140.0, 28.0);
    const edgeStrength = clampNum(params.edge_strength, 0.0, 2.0, 0.9);
    const inkWidth = Math.round(clampNum(params.ink_width, 1, 3, 1));
    const inkOpacity = clampNum(params.ink_opacity, 0.0, 1.0, 0.88);
    const inkRgb = parseHexRgb(params.ink_color, [24, 24, 31]);

    const sigmaS = Math.max(radius * 0.85, 1.0);
    const inv2s2 = 0.5 / (sigmaS * sigmaS);
    const inv2c2 = 0.5 / (sigmaColor * sigmaColor);
    const low = threshold * 0.55;
    const high = Math.max(threshold * 2.1, low + 8.0);
    const invSpan = 1.0 / (high - low);

    const slab = this.slab;
    slab.reset();

    const uBiH = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, radius, true);
      dv.setUint32(o + 12, 0, true);
      dv.setFloat32(o + 16, inv2s2, true);
      dv.setFloat32(o + 20, inv2c2, true);
    });
    const uBiV = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, radius, true);
      dv.setUint32(o + 12, 1, true);
      dv.setFloat32(o + 16, inv2s2, true);
      dv.setFloat32(o + 20, inv2c2, true);
    });
    const uCel = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, levels, true);
      dv.setFloat32(o + 12, saturation, true);
      dv.setFloat32(o + 16, softness, true);
    });
    const uDim = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
    });
    const uInk = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, low, true);
      dv.setFloat32(o + 12, invSpan, true);
      dv.setFloat32(o + 16, edgeStrength, true);
      dv.setInt32(o + 20, inkWidth - 1, true);
    });
    const uMerge = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, inkOpacity, true);
      dv.setFloat32(o + 16, inkRgb[0], true);
      dv.setFloat32(o + 20, inkRgb[1], true);
      dv.setFloat32(o + 24, inkRgb[2], true);
    });
    slab.flush();

    const wgX = Math.ceil(w / 16);
    const wgY = Math.ceil(h / 16);
    const enc = this.device.createCommandEncoder({ label: "cartoon-dag" });

    for (let p = 0; p < passes; p++) {
      const srcBuf = p === 0 ? pool.srcRgba : pool.rgbaA;
      const tsH = p === 0 ? this._tsDesc(0, null) : undefined;
      const tsV = p === passes - 1 ? this._tsDesc(null, 1) : undefined;
      this._dispatch2d(enc, pipes.bilateral, [uBiH, { buffer: srcBuf }, { buffer: pool.rgbaB }], wgX, wgY, tsH);
      this._dispatch2d(enc, pipes.bilateral, [uBiV, { buffer: pool.rgbaB }, { buffer: pool.rgbaA }], wgX, wgY, tsV);
    }

    this._dispatch2d(
      enc,
      pipes.cel,
      [uCel, { buffer: pool.rgbaA }, { buffer: pool.rgbaB }],
      wgX,
      wgY,
      this._tsDesc(2, 3)
    );

    this._dispatch2d(
      enc,
      pipes.gray,
      [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarA }],
      wgX,
      wgY,
      this._tsDesc(4, 5)
    );

    this._dispatch2d(
      enc,
      pipes.gauss3,
      [uDim, { buffer: pool.scalarA }, { buffer: pool.scalarB }],
      wgX,
      wgY,
      this._tsDesc(6, null)
    );
    this._dispatch2d(enc, pipes.sobel, [uInk, { buffer: pool.scalarB }, { buffer: pool.scalarA }], wgX, wgY);
    this._dispatch2d(
      enc,
      pipes.dilate,
      [uInk, { buffer: pool.scalarA }, { buffer: pool.scalarB }],
      wgX,
      wgY,
      this._tsDesc(null, 7)
    );

    this._dispatch2d(
      enc,
      pipes.merge,
      [uMerge, { buffer: pool.rgbaB }, { buffer: pool.scalarB }, { buffer: pool.rgbaA }],
      wgX,
      wgY,
      this._tsDesc(8, 9)
    );

    enc.copyBufferToBuffer(pool.rgbaA, 0, pool.readRgba, 0, pool.rgbaBytes);
    const nodeNames = ["smooth", "cel", "gray", "ink", "merge"];
    if (this.hasTimestamp && this.querySet) {
      enc.resolveQuerySet(this.querySet, 0, nodeNames.length * 2, this.queryResolveBuf, 0);
      enc.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, nodeNames.length * 2 * 8);
    }

    this.device.queue.submit([enc.finish()]);
    await pool.readRgba.mapAsync(GPUMapMode.READ);
    const outRgba = new Uint8Array(pool.readRgba.getMappedRange().slice(0, pool.rgbaBytes));
    pool.readRgba.unmap();

    const wallMs = performance.now() - tWall0;
    const { timings, nodeStats } = await this._readTimestamps(nodeNames, wallMs);

    return {
      rgba: outRgba,
      width: w,
      height: h,
      timings,
      nodeStats,
      steps: 5,
    };
  }

  async runMattingPost(slug, rgba, w, h, matte, mw, mh, params = {}, opts = {}) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const tWall0 = performance.now();
    const pool = this._ensurePool(w, h, true);
    const pipes = this._ensureMattingPipelines();
    this._uploadSourceRgba(pool, rgba, opts.imageKey || null);
    const matteBuf = this._uploadMatte(matte, mw, mh, opts.matteCacheKey || null);

    const autoNormalize = Boolean(opts.autoNormalize);
    let normMin = 0.0;
    let normInvSpan = 1.0;
    if (autoNormalize) {
      if (opts.matteMinMax) {
        normMin = opts.matteMinMax.min;
        normInvSpan = opts.matteMinMax.invSpan;
      } else {
        let mn = Infinity;
        let mx = -Infinity;
        const plane = Math.min(matte.length, mw * mh);
        for (let i = 0; i < plane; i++) {
          const v = matte[i];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
        normMin = Number.isFinite(mn) ? mn : 0.0;
        normInvSpan = 1.0 / Math.max((Number.isFinite(mx) ? mx : 1.0) - normMin, 1e-6);
      }
    }

    const gamma = clampNum(params.gamma, 0.25, 4.0, 1.0);
    const refineRadius = Math.round(clampNum(params.refine_radius ?? params.radius, 1, 16, 4));
    const eps = clampNum(params.eps, 1e-6, 0.25, 1e-3);
    const feather = clampNum(params.feather, 0.0, 3.0, 0.5);
    const refineStrength = clampNum(params.refine_strength, 0.0, 1.0, 1.0);

    const slab = this.slab;
    slab.reset();

    const uUpsample = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setUint32(o + 8, mw, true);
      dv.setUint32(o + 12, mh, true);
      dv.setFloat32(o + 16, normMin, true);
      dv.setFloat32(o + 20, normInvSpan, true);
      dv.setFloat32(o + 24, gamma, true);
    });
    const uDim = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
    });
    const uBoxRefH = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, refineRadius, true);
      dv.setUint32(o + 12, 0, true);
    });
    const uBoxRefV = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, refineRadius, true);
      dv.setUint32(o + 12, 1, true);
    });
    const uGuided = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, eps, true);
      dv.setFloat32(o + 12, refineStrength, true);
    });

    let uGaussH = null;
    let uGaussV = null;
    if (feather > 0.15) {
      const gRad = Math.min(6, Math.max(1, Math.ceil(feather * 2.5)));
      const inv2s2 = 0.5 / (feather * feather);
      const weights = new Float32Array(16);
      let ksum = 0;
      for (let d = -gRad; d <= gRad; d++) {
        const val = Math.exp(-(d * d) * inv2s2);
        weights[d + gRad] = val;
        ksum += val;
      }
      for (let i = 0; i < 2 * gRad + 1; i++) {
        weights[i] /= ksum;
      }
      const writeGauss = (axis) =>
        slab.alloc(80, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, gRad, true);
          dv.setUint32(o + 12, axis, true);
          for (let i = 0; i < 16; i++) {
            dv.setFloat32(o + 16 + i * 4, weights[i], true);
          }
        });
      uGaussH = writeGauss(0);
      uGaussV = writeGauss(1);
    }

    const nU32 = Math.ceil(pool.n / 4);
    const uPackAlpha = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, pool.n, true);
      dv.setUint32(o + 4, nU32, true);
    });

    const isSilhouette = slug === "silhouette";
    let uBoxDecH = null;
    let uBoxDecV = null;
    let uBoxBlurH = null;
    let uBoxBlurV = null;
    let uMatteCompose = null;
    let uSilhouette = null;
    let doDecontaminate = false;
    let doBlurBg = false;
    let useCustomBg = false;
    let customBgBlur = false;

    if (!isSilhouette) {
      const bgModeStr = String(params.bg_mode || "transparent").toLowerCase();
      const hasCustomBg = bgModeStr === "custom" && opts.bgRgba && opts.bgRgba.byteLength === pool.rgbaBytes;
      const bgModeCode =
        hasCustomBg
          ? 3
          : bgModeStr === "solid"
          ? 1
          : bgModeStr === "gradient"
          ? 2
          : bgModeStr === "blur"
          ? 3
          : 0;
      const defaultC1 = bgModeStr === "gradient" ? "#312e81" : "#ffffff";
      const defaultC2 = bgModeStr === "gradient" ? "#0ea5e9" : "#0f172a";
      const bg1 = parseHexRgb(params.bg_color || defaultC1, [49, 46, 129]);
      const bg2 = parseHexRgb(params.bg_color_2 || defaultC2, [14, 165, 233]);
      const blurRadius = hasCustomBg
        ? Math.round(clampNum(params.bg_blur ?? 0, 0, 32, 0))
        : Math.round(clampNum(params.blur_radius, 2, 48, 14));
      doDecontaminate = params.decontaminate !== false;
      useCustomBg = hasCustomBg;
      customBgBlur = hasCustomBg && blurRadius > 0;
      doBlurBg = (!hasCustomBg && bgModeCode === 3 && blurRadius > 0) || customBgBlur;
      if (useCustomBg) {
        this.device.queue.writeBuffer(pool.rgbaB, 0, opts.bgRgba.buffer, opts.bgRgba.byteOffset, pool.rgbaBytes);
      }

      if (doDecontaminate) {
        uBoxDecH = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, 5, true);
          dv.setUint32(o + 12, 0, true);
        });
        uBoxDecV = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, 5, true);
          dv.setUint32(o + 12, 1, true);
        });
      }
      if (doBlurBg) {
        uBoxBlurH = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, blurRadius, true);
          dv.setUint32(o + 12, 0, true);
        });
        uBoxBlurV = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, blurRadius, true);
          dv.setUint32(o + 12, 1, true);
        });
      }

      uMatteCompose = slab.alloc(48, (dv, o) => {
        dv.setUint32(o + 0, w, true);
        dv.setUint32(o + 4, h, true);
        dv.setUint32(o + 8, bgModeCode, true);
        dv.setUint32(o + 12, doDecontaminate ? 1 : 0, true);
        dv.setFloat32(o + 16, bg1[0], true);
        dv.setFloat32(o + 20, bg1[1], true);
        dv.setFloat32(o + 24, bg1[2], true);
        dv.setFloat32(o + 32, bg2[0], true);
        dv.setFloat32(o + 36, bg2[1], true);
        dv.setFloat32(o + 40, bg2[2], true);
      });
    } else {
      const fg = parseHexRgb(params.fg_color, [12, 13, 16]);
      const preset = String(params.bg_preset || "").toLowerCase();
      let bgModeCode = 0;
      let bg1 = [247, 244, 238];
      let bg2 = [228, 222, 211];
      if (preset) {
        if (preset === "sunset") {
          bgModeCode = 2;
          bg1 = [251, 146, 60];
          bg2 = [225, 29, 72];
        } else if (preset === "film") {
          bgModeCode = 1;
          bg1 = [247, 244, 238];
          bg2 = [228, 222, 211];
        } else if (preset === "neon") {
          bgModeCode = 2;
          bg1 = [49, 46, 129];
          bg2 = [14, 116, 144];
        } else if (preset === "green") {
          bgModeCode = 1;
          bg1 = [0, 177, 64];
          bg2 = [0, 177, 64];
        } else {
          bgModeCode = 0;
        }
      } else {
        const bm = String(params.bg_mode || "transparent").toLowerCase();
        bgModeCode = bm === "solid" ? 1 : bm === "gradient" ? 2 : 0;
        bg1 = parseHexRgb(params.bg_color, [247, 244, 238]);
        bg2 = parseHexRgb(params.bg_color_2, [228, 222, 211]);
      }
      const contrast = clampNum(params.contrast ?? params.alpha_contrast, 0.5, 2.5, 1.0);

      uSilhouette = slab.alloc(64, (dv, o) => {
        dv.setUint32(o + 0, w, true);
        dv.setUint32(o + 4, h, true);
        dv.setUint32(o + 8, bgModeCode, true);
        dv.setFloat32(o + 12, contrast, true);
        dv.setFloat32(o + 16, fg[0], true);
        dv.setFloat32(o + 20, fg[1], true);
        dv.setFloat32(o + 24, fg[2], true);
        dv.setFloat32(o + 32, bg1[0], true);
        dv.setFloat32(o + 36, bg1[1], true);
        dv.setFloat32(o + 40, bg1[2], true);
        dv.setFloat32(o + 48, bg2[0], true);
        dv.setFloat32(o + 52, bg2[1], true);
        dv.setFloat32(o + 56, bg2[2], true);
      });
    }

    slab.flush();

    const wgX = Math.ceil(w / 16);
    const wgY = Math.ceil(h / 16);
    const enc = this.device.createCommandEncoder({ label: slug + "-post" });

    this._dispatch2d(
      enc,
      pipes.upsample,
      [uUpsample, { buffer: matteBuf }, { buffer: pool.scalarA }],
      wgX,
      wgY,
      this._tsDesc(0, 1)
    );

    this._dispatch2d(
      enc,
      pipes.guidedPrepare,
      [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarA }, { buffer: pool.vec4A }],
      wgX,
      wgY,
      this._tsDesc(2, null)
    );
    this._dispatch2d(enc, pipes.boxMean, [uBoxRefH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], wgX, wgY);
    this._dispatch2d(enc, pipes.boxMean, [uBoxRefV, { buffer: pool.vec4B }, { buffer: pool.vec4C }], wgX, wgY);
    this._dispatch2d(enc, pipes.guidedAb, [uGuided, { buffer: pool.vec4C }, { buffer: pool.vec4B }], wgX, wgY);
    this._dispatch2d(enc, pipes.boxMean, [uBoxRefH, { buffer: pool.vec4B }, { buffer: pool.vec4C }], wgX, wgY);
    this._dispatch2d(enc, pipes.boxMean, [uBoxRefV, { buffer: pool.vec4C }, { buffer: pool.vec4B }], wgX, wgY);
    this._dispatch2d(
      enc,
      pipes.guidedApply,
      [uGuided, { buffer: pool.vec4B }, { buffer: pool.vec4A }, { buffer: pool.scalarA }],
      wgX,
      wgY
    );
    if (uGaussH && uGaussV) {
      this._dispatch2d(enc, pipes.gaussF32, [uGaussH, { buffer: pool.scalarA }, { buffer: pool.scalarB }], wgX, wgY);
      this._dispatch2d(enc, pipes.gaussF32, [uGaussV, { buffer: pool.scalarB }, { buffer: pool.scalarA }], wgX, wgY);
    }
    this._dispatch2d(
      enc,
      pipes.packAlpha,
      [uPackAlpha, { buffer: pool.scalarA }, { buffer: pool.scalarB }, { buffer: pool.packedAlpha }],
      Math.ceil(nU32 / 64),
      1,
      this._tsDesc(null, 3)
    );

    if (!isSilhouette) {
      let startedComposeTs = false;
      if (doDecontaminate) {
        this._dispatch2d(
          enc,
          pipes.decontamPrepare,
          [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarB }, { buffer: pool.vec4A }],
          wgX,
          wgY,
          this._tsDesc(4, null)
        );
        startedComposeTs = true;
        this._dispatch2d(enc, pipes.boxMean, [uBoxDecH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], wgX, wgY);
        this._dispatch2d(enc, pipes.boxMean, [uBoxDecV, { buffer: pool.vec4B }, { buffer: pool.vec4C }], wgX, wgY);
      }
      if (useCustomBg || doBlurBg) {
        this._dispatch2d(
          enc,
          pipes.rgbaToVec4,
          [uDim, { buffer: useCustomBg ? pool.rgbaB : pool.srcRgba }, { buffer: pool.vec4A }],
          wgX,
          wgY,
          startedComposeTs ? undefined : this._tsDesc(4, null)
        );
        startedComposeTs = true;
        if (doBlurBg) {
          this._dispatch2d(enc, pipes.boxMean, [uBoxBlurH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], wgX, wgY);
          this._dispatch2d(enc, pipes.boxMean, [uBoxBlurV, { buffer: pool.vec4B }, { buffer: pool.vec4A }], wgX, wgY);
          this._dispatch2d(enc, pipes.boxMean, [uBoxBlurH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], wgX, wgY);
          this._dispatch2d(enc, pipes.boxMean, [uBoxBlurV, { buffer: pool.vec4B }, { buffer: pool.vec4A }], wgX, wgY);
        }
      }
      this._dispatch2d(
        enc,
        pipes.matteCompose,
        [
          uMatteCompose,
          { buffer: pool.srcRgba },
          { buffer: pool.scalarB },
          { buffer: pool.vec4C },
          { buffer: pool.vec4A },
          { buffer: pool.rgbaA },
        ],
        wgX,
        wgY,
        startedComposeTs ? this._tsDesc(null, 5) : this._tsDesc(4, 5)
      );
    } else {
      this._dispatch2d(
        enc,
        pipes.silhouetteCompose,
        [uSilhouette, { buffer: pool.scalarB }, { buffer: pool.rgbaA }],
        wgX,
        wgY,
        this._tsDesc(4, 5)
      );
    }

    enc.copyBufferToBuffer(pool.rgbaA, 0, pool.readRgba, 0, pool.rgbaBytes);
    enc.copyBufferToBuffer(pool.packedAlpha, 0, pool.readAlpha, 0, pool.packedAlphaBytes);

    const nodeNames = ["upsample", "refine", isSilhouette ? "silhouette" : "compose"];
    if (this.hasTimestamp && this.querySet) {
      enc.resolveQuerySet(this.querySet, 0, nodeNames.length * 2, this.queryResolveBuf, 0);
      enc.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, nodeNames.length * 2 * 8);
    }

    this.device.queue.submit([enc.finish()]);
    await Promise.all([
      pool.readRgba.mapAsync(GPUMapMode.READ),
      pool.readAlpha.mapAsync(GPUMapMode.READ),
    ]);
    const outRgba = new Uint8Array(pool.readRgba.getMappedRange().slice(0, pool.rgbaBytes));
    const outAlpha = new Uint8Array(pool.readAlpha.getMappedRange().slice(0, pool.n));
    pool.readRgba.unmap();
    pool.readAlpha.unmap();

    const wallMs = performance.now() - tWall0;
    const { timings, nodeStats } = await this._readTimestamps(nodeNames, wallMs);

    return {
      rgba: outRgba,
      alpha: outAlpha,
      width: w,
      height: h,
      timings,
      nodeStats,
      steps: 3,
    };
  }
  async runDepthBokehPost(
    rgba,
    w,
    h,
    rawDepth,
    dw,
    dh,
    params = {},
    opts = {}
  ) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const tWall0 = performance.now();
    const pool = this._ensurePool(w, h, true, true);
    const mPipes = this._ensureMattingPipelines();
    const dPipes = this._ensureDepthPipelines();
    this._uploadSourceRgba(pool, rgba, opts.imageKey || null);
    const depthBuf = this._uploadMatte(rawDepth, dw, dh, opts.depthCacheKey || null);

    const guidedRadius = Math.round(clampNum(params.guided_radius, 0, 12, 4));
    const eps = clampNum(params.eps, 1e-5, 0.2, 0.002);
    const focusDepth = clampNum(params.focus_depth, 0.0, 1.0, 0.78);
    const focusRange = clampNum(params.focus_range, 0.02, 0.45, 0.14);
    const aperture = clampNum(params.aperture, 0.0, 28.0, 14.0);
    const highlightBoost = clampNum(params.highlight_boost, 0.0, 1.0, 0.35);
    const modeStr = String(params.bokeh_mode || "optical").toLowerCase();
    const mode =
      modeStr === "portrait_pop" ? 1 : modeStr === "depth_fog" ? 2 : modeStr === "tilt_shift" ? 3 : 0;
    const fogRgb = parseHexRgb(params.fog_color, [219, 234, 254]);

    const rMax = Math.round(aperture);
    const rad1 = Math.max(rMax > 0 ? 1 : 0, Math.round(aperture * 0.28));
    const rad2 = Math.max(rad1, Math.round(aperture * 0.60));
    const rad3 = rMax;

    const minV = opts.depthMinMax ? opts.depthMinMax.min : 0.0;
    const invSpanNorm = opts.depthMinMax ? opts.depthMinMax.invSpan : 1.0;

    const nU32 = Math.ceil(pool.n / 4);
    const slab = this.slab;
    slab.reset();

    const uUpsample = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setUint32(o + 8, dw, true);
      dv.setUint32(o + 12, dh, true);
      dv.setFloat32(o + 16, minV, true);
      dv.setFloat32(o + 20, invSpanNorm, true);
      dv.setFloat32(o + 24, 1.0, true);
      dv.setUint32(o + 28, 0, true);
    });
    const uDim = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
    });
    const allocBox = (rad, axis) =>
      slab.alloc(16, (dv, o) => {
        dv.setUint32(o + 0, w, true);
        dv.setUint32(o + 4, h, true);
        dv.setInt32(o + 8, rad, true);
        dv.setUint32(o + 12, axis, true);
      });
    const uBoxRefH = guidedRadius > 0 ? allocBox(guidedRadius, 0) : null;
    const uBoxRefV = guidedRadius > 0 ? allocBox(guidedRadius, 1) : null;
    const uGuided = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, eps, true);
      dv.setFloat32(o + 12, 1.0, true);
    });
    const uPackAlpha = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, pool.n, true);
      dv.setUint32(o + 4, nU32, true);
    });
    const uPrep = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, highlightBoost * 0.65, true);
    });

    const uR1H = allocBox(rad1, 0);
    const uR1V = allocBox(rad1, 1);
    const uR2H = allocBox(rad2, 0);
    const uR2V = allocBox(rad2, 1);
    const uR3H = allocBox(rad3, 0);
    const uR3V = allocBox(rad3, 1);

    const invSpanCoc = 1.0 / Math.max(1.0 - focusRange, 0.08);
    const uBokeh = slab.alloc(48, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setUint32(o + 8, mode, true);
      dv.setUint32(o + 12, 0, true);
      dv.setFloat32(o + 16, focusDepth, true);
      dv.setFloat32(o + 20, focusRange, true);
      dv.setFloat32(o + 24, invSpanCoc, true);
      dv.setFloat32(o + 28, 1.0 / Math.max(1, h), true);
      dv.setFloat32(o + 32, fogRgb[0], true);
      dv.setFloat32(o + 36, fogRgb[1], true);
      dv.setFloat32(o + 40, fogRgb[2], true);
    });

    slab.flush();

    const wgX = Math.ceil(w / 16);
    const wgY = Math.ceil(h / 16);
    const enc = this.device.createCommandEncoder({ label: "depth-bokeh-post" });

    // Node 1: depth_norm (upsample + optional GuidedFilter + pack depth u8)
    this._dispatch2d(
      enc,
      mPipes.upsample,
      [uUpsample, { buffer: depthBuf }, { buffer: pool.scalarA }],
      wgX,
      wgY,
      this._tsDesc(0, null)
    );
    if (guidedRadius > 0) {
      this._dispatch2d(enc, mPipes.guidedPrepare, [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarA }, { buffer: pool.vec4A }], wgX, wgY);
      this._dispatch2d(enc, mPipes.boxMean, [uBoxRefH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], wgX, wgY);
      this._dispatch2d(enc, mPipes.boxMean, [uBoxRefV, { buffer: pool.vec4B }, { buffer: pool.vec4C }], wgX, wgY);
      this._dispatch2d(enc, mPipes.guidedAb, [uGuided, { buffer: pool.vec4C }, { buffer: pool.vec4B }], wgX, wgY);
      this._dispatch2d(enc, mPipes.boxMean, [uBoxRefH, { buffer: pool.vec4B }, { buffer: pool.vec4C }], wgX, wgY);
      this._dispatch2d(enc, mPipes.boxMean, [uBoxRefV, { buffer: pool.vec4C }, { buffer: pool.vec4B }], wgX, wgY);
      this._dispatch2d(enc, mPipes.guidedApply, [uGuided, { buffer: pool.vec4B }, { buffer: pool.vec4A }, { buffer: pool.scalarA }], wgX, wgY);
    }
    this._dispatch2d(
      enc,
      mPipes.packAlpha,
      [uPackAlpha, { buffer: pool.scalarA }, { buffer: pool.scalarB }, { buffer: pool.packedAlpha }],
      Math.ceil(nU32 / 64),
      1,
      this._tsDesc(null, 1)
    );

    // Node 2: bokeh (highlight prep -> 3-level blur pyramid -> optical CoC composite)
    this._dispatch2d(
      enc,
      dPipes.highlightPrep,
      [uPrep, { buffer: pool.srcRgba }, { buffer: pool.vec4D }],
      wgX,
      wgY,
      this._tsDesc(2, null)
    );
    // Blur level 1 -> vec4A
    this._dispatch2d(enc, mPipes.boxMean, [uR1H, { buffer: pool.vec4D }, { buffer: pool.vec4E }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR1V, { buffer: pool.vec4E }, { buffer: pool.vec4A }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR1H, { buffer: pool.vec4A }, { buffer: pool.vec4E }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR1V, { buffer: pool.vec4E }, { buffer: pool.vec4A }], wgX, wgY);

    // Blur level 2 -> vec4B
    this._dispatch2d(enc, mPipes.boxMean, [uR2H, { buffer: pool.vec4D }, { buffer: pool.vec4E }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR2V, { buffer: pool.vec4E }, { buffer: pool.vec4B }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR2H, { buffer: pool.vec4B }, { buffer: pool.vec4E }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR2V, { buffer: pool.vec4E }, { buffer: pool.vec4B }], wgX, wgY);

    // Blur level 3 -> vec4C
    this._dispatch2d(enc, mPipes.boxMean, [uR3H, { buffer: pool.vec4D }, { buffer: pool.vec4E }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR3V, { buffer: pool.vec4E }, { buffer: pool.vec4C }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR3H, { buffer: pool.vec4C }, { buffer: pool.vec4E }], wgX, wgY);
    this._dispatch2d(enc, mPipes.boxMean, [uR3V, { buffer: pool.vec4E }, { buffer: pool.vec4C }], wgX, wgY);

    this._dispatch2d(
      enc,
      dPipes.bokehCompose,
      [
        uBokeh,
        { buffer: pool.srcRgba },
        { buffer: pool.scalarB },
        { buffer: pool.vec4A },
        { buffer: pool.vec4B },
        { buffer: pool.vec4C },
        { buffer: pool.rgbaA },
      ],
      wgX,
      wgY,
      this._tsDesc(null, 3)
    );

    enc.copyBufferToBuffer(pool.rgbaA, 0, pool.readRgba, 0, pool.rgbaBytes);
    enc.copyBufferToBuffer(pool.packedAlpha, 0, pool.readAlpha, 0, pool.packedAlphaBytes);

    const nodeNames = ["depth_norm", "bokeh"];
    if (this.hasTimestamp && this.querySet) {
      enc.resolveQuerySet(this.querySet, 0, nodeNames.length * 2, this.queryResolveBuf, 0);
      enc.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, nodeNames.length * 2 * 8);
    }

    this.device.queue.submit([enc.finish()]);
    await Promise.all([
      pool.readRgba.mapAsync(GPUMapMode.READ),
      pool.readAlpha.mapAsync(GPUMapMode.READ),
    ]);
    const outRgba = new Uint8Array(pool.readRgba.getMappedRange().slice(0, pool.rgbaBytes));
    const outDepth = new Uint8Array(pool.readAlpha.getMappedRange().slice(0, pool.n));
    pool.readRgba.unmap();
    pool.readAlpha.unmap();

    const wallMs = performance.now() - tWall0;
    const { timings, nodeStats } = await this._readTimestamps(nodeNames, wallMs);

    return {
      rgba: outRgba,
      alpha: outDepth,
      width: w,
      height: h,
      timings,
      nodeStats,
      steps: 2,
    };
  }
}

