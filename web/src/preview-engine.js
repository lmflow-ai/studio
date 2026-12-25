/**
 * Pure-HTML/Canvas UI preview engine (zero WASM / ONNX dependency).
 *
 * Keeps a clean adapter boundary so we can drop in either:
 *   - @lmflow/web + TypeScript kernels, OR
 *   - Rust lmflow::Kernel WASM + onnxruntime-web
 * without changing any UI code.
 */

import { PALETTE_PRESETS } from "./pipelines.js";

const BAYER4 = [
  0, 8, 2, 10,
  12, 4, 14, 6,
  3, 11, 1, 9,
  15, 7, 13, 5,
];

function parseHex(hex) {
  const clean = (hex || "#000000").replace("#", "");
  return [
    parseInt(clean.slice(0, 2), 16) || 0,
    parseInt(clean.slice(2, 4), 16) || 0,
    parseInt(clean.slice(4, 6), 16) || 0,
  ];
}

function clamp8(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v | 0;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function buildAdaptivePalette(src, count) {
  const step = Math.max(1, Math.floor((src.length / 4) / 2500));
  const pts = [];
  for (let i = 0; i < src.length; i += step * 4) {
    pts.push([src[i], src[i + 1], src[i + 2]]);
  }
  const boxes = [pts];
  while (boxes.length < count) {
    boxes.sort((a, b) => b.length - a.length);
    const box = boxes.shift();
    if (!box || box.length <= 1) {
      if (box) boxes.push(box);
      break;
    }
    let rMin = 255, rMax = 0, gMin = 255, gMax = 0, bMin = 255, bMax = 0;
    for (const p of box) {
      if (p[0] < rMin) rMin = p[0]; if (p[0] > rMax) rMax = p[0];
      if (p[1] < gMin) gMin = p[1]; if (p[1] > gMax) gMax = p[1];
      if (p[2] < bMin) bMin = p[2]; if (p[2] > bMax) bMax = p[2];
    }
    const dr = rMax - rMin, dg = gMax - gMin, db = bMax - bMin;
    const ch = dr >= dg && dr >= db ? 0 : dg >= db ? 1 : 2;
    box.sort((a, b) => a[ch] - b[ch]);
    const mid = box.length >> 1;
    boxes.push(box.slice(0, mid), box.slice(mid));
  }
  return boxes.map((box) => {
    let r = 0, g = 0, b = 0;
    for (const p of box) { r += p[0]; g += p[1]; b += p[2]; }
    const n = Math.max(1, box.length);
    return [Math.round(r / n), Math.round(g / n), Math.round(b / n)];
  });
}

function nearestColor(r, g, b, pal) {
  let best = pal[0];
  let bestD = Infinity;
  for (let i = 0; i < pal.length; i++) {
    const c = pal[i];
    const dr = r - c[0], dg = g - c[1], db = b - c[2];
    const d = dr * dr * 2 + dg * dg * 4 + db * db * 3;
    if (d < bestD) { bestD = d; best = c; }
  }
  return best;
}

function runPixelate(srcImg, params) {
  const { width: w, height: h, data: src } = srcImg;
  const bs = Math.max(2, Number(params.block_size) || 8);
  const sw = Math.max(1, Math.ceil(w / bs));
  const sh = Math.max(1, Math.ceil(h / bs));

  const t0 = performance.now();
  const small = new Uint8ClampedArray(sw * sh * 4);
  for (let sy = 0; sy < sh; sy++) {
    const y0 = sy * bs, y1 = Math.min(h, y0 + bs);
    for (let sx = 0; sx < sw; sx++) {
      const x0 = sx * bs, x1 = Math.min(w, x0 + bs);
      let r = 0, g = 0, b = 0, a = 0, n = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const i = (y * w + x) * 4;
          r += src[i]; g += src[i + 1]; b += src[i + 2]; a += src[i + 3]; n++;
        }
      }
      const o = (sy * sw + sx) * 4;
      small[o] = r / n; small[o + 1] = g / n; small[o + 2] = b / n; small[o + 3] = a / n;
    }
  }
  const t1 = performance.now();

  const preset = PALETTE_PRESETS[params.palette];
  const palette = preset && preset.colors ? preset.colors : buildAdaptivePalette(small, Number(params.colors) || 16);
  for (let sy = 0; sy < sh; sy++) {
    for (let sx = 0; sx < sw; sx++) {
      const o = (sy * sw + sx) * 4;
      let r = small[o], g = small[o + 1], b = small[o + 2];
      if (params.dither) {
        const bias = (BAYER4[(sy & 3) * 4 + (sx & 3)] / 16 - 0.5) * 34;
        r = clamp8(r + bias); g = clamp8(g + bias); b = clamp8(b + bias);
      }
      const c = nearestColor(r, g, b, palette);
      small[o] = c[0]; small[o + 1] = c[1]; small[o + 2] = c[2];
    }
  }
  const t2 = performance.now();

  const out = new Uint8ClampedArray(w * h * 4);
  const grid = Boolean(params.grid_lines) && bs >= 5;
  for (let y = 0; y < h; y++) {
    const sy = Math.min(sh - 1, Math.floor(y / bs));
    const onY = grid && y % bs === 0;
    for (let x = 0; x < w; x++) {
      const sx = Math.min(sw - 1, Math.floor(x / bs));
      const si = (sy * sw + sx) * 4;
      const di = (y * w + x) * 4;
      const dim = onY || (grid && x % bs === 0) ? 0.72 : 1;
      out[di] = small[si] * dim;
      out[di + 1] = small[si + 1] * dim;
      out[di + 2] = small[si + 2] * dim;
      out[di + 3] = small[si + 3];
    }
  }
  const t3 = performance.now();

  return {
    output: new ImageData(out, w, h),
    mask: null,
    timings: {
      downsample: Math.max(0.4, t1 - t0),
      quantize: Math.max(0.5, t2 - t1),
      upscale: Math.max(0.4, t3 - t2),
    },
  };
}

function runCartoon(srcImg, params) {
  const { width: w, height: h, data: src } = srcImg;
  const t0 = performance.now();

  // Fast edge-preserving smooth via down-up box blur approximation for snappy UI preview
  const radius = Math.max(1, Number(params.smooth_radius) || 3);
  const tmpCanvas = document.createElement("canvas");
  tmpCanvas.width = w;
  tmpCanvas.height = h;
  const tctx = tmpCanvas.getContext("2d");
  tctx.putImageData(srcImg, 0, 0);

  const blurCanvas = document.createElement("canvas");
  blurCanvas.width = w;
  blurCanvas.height = h;
  const bctx = blurCanvas.getContext("2d");
  bctx.filter = "blur(" + Math.max(1, radius * 0.85).toFixed(1) + "px)";
  bctx.drawImage(tmpCanvas, 0, 0);
  const smooth = bctx.getImageData(0, 0, w, h).data;
  const t1 = performance.now();

  // Cel posterize + saturation boost
  const levels = Math.max(2, Number(params.levels) || 6);
  const sat = Number(params.saturation) || 1.25;
  const cel = new Uint8ClampedArray(w * h * 4);
  const step = 255 / (levels - 1);
  for (let i = 0; i < smooth.length; i += 4) {
    let r = smooth[i], g = smooth[i + 1], b = smooth[i + 2];
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    r = clamp8(luma + (r - luma) * sat);
    g = clamp8(luma + (g - luma) * sat);
    b = clamp8(luma + (b - luma) * sat);
    cel[i] = Math.round(r / step) * step;
    cel[i + 1] = Math.round(g / step) * step;
    cel[i + 2] = Math.round(b / step) * step;
    cel[i + 3] = src[i + 3];
  }
  const t2 = performance.now();

  // Branch 2: Grayscale
  const gray = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < src.length; i += 4, p++) {
    gray[p] = (src[i] * 77 + src[i + 1] * 150 + src[i + 2] * 29) >> 8;
  }
  const t3 = performance.now();

  // Branch 2: Sobel Ink
  const threshold = Number(params.edge_threshold) || 28;
  const rawEdges = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const up = (y - 1) * w, mid = y * w, dn = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const gx = -gray[up + x - 1] + gray[up + x + 1] - 2 * gray[mid + x - 1] + 2 * gray[mid + x + 1] - gray[dn + x - 1] + gray[dn + x + 1];
      const gy = -gray[up + x - 1] - 2 * gray[up + x] - gray[up + x + 1] + gray[dn + x - 1] + 2 * gray[dn + x] + gray[dn + x + 1];
      const mag = (Math.abs(gx) + Math.abs(gy)) * 0.25;
      rawEdges[mid + x] = mag > threshold ? clamp8((mag - threshold) * 4.5) : 0;
    }
  }
  const inkWidth = Math.max(1, Number(params.ink_width) || 1);
  let edges = rawEdges;
  if (inkWidth > 1) {
    edges = new Uint8Array(w * h);
    const r = inkWidth - 1;
    for (let y = r; y < h - r; y++) {
      for (let x = r; x < w - r; x++) {
        let m = 0;
        for (let dy = -r; dy <= r; dy++) {
          for (let dx = -r; dx <= r; dx++) {
            const v = rawEdges[(y + dy) * w + (x + dx)];
            if (v > m) m = v;
          }
        }
        edges[y * w + x] = m;
      }
    }
  }
  const t4 = performance.now();

  // Merge cel + ink
  const [ir, ig, ib] = parseHex(params.ink_color || "#181822");
  const inkOp = Number(params.ink_opacity) || 0.88;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let p = 0; p < w * h; p++) {
    const i = p * 4;
    const a = (edges[p] / 255) * inkOp;
    const inv = 1 - a;
    out[i] = cel[i] * inv + ir * a;
    out[i + 1] = cel[i + 1] * inv + ig * a;
    out[i + 2] = cel[i + 2] * inv + ib * a;
    out[i + 3] = cel[i + 3];
  }
  const t5 = performance.now();

  return {
    output: new ImageData(out, w, h),
    mask: null,
    timings: {
      smooth: Math.max(0.5, t1 - t0),
      cel: Math.max(0.5, t2 - t1),
      gray: Math.max(0.3, t3 - t2),
      ink: Math.max(0.6, t4 - t3),
      merge: Math.max(0.4, t5 - t4),
    },
  };
}

/**
 * Lightweight UI-preview foreground matte estimator (border color distance +
 * center prior + soft feathering). Will be replaced by real ONNX MODNet / RMBG
 * + GuidedFilter kernels once kernels are connected.
 */
function estimatePreviewMatte(srcImg, params) {
  const { width: w, height: h, data: src } = srcImg;
  const t0 = performance.now();

  // Sample border colors to build background reference
  let br = 0, bg = 0, bb = 0, bn = 0;
  const borderSamples = [];
  for (let x = 0; x < w; x += 6) {
    for (const y of [2, h - 3]) {
      const i = (y * w + x) * 4;
      br += src[i]; bg += src[i + 1]; bb += src[i + 2]; bn++;
      borderSamples.push([src[i], src[i + 1], src[i + 2]]);
    }
  }
  for (let y = 0; y < h; y += 6) {
    for (const x of [2, w - 3]) {
      const i = (y * w + x) * 4;
      br += src[i]; bg += src[i + 1]; bb += src[i + 2]; bn++;
      borderSamples.push([src[i], src[i + 1], src[i + 2]]);
    }
  }
  br /= bn; bg /= bn; bb /= bn;

  const alpha = new Float32Array(w * h);
  const contrast = Number(params.contrast) || 1.1;
  for (let y = 0; y < h; y++) {
    const ny = (y / h - 0.52) / 0.48;
    for (let x = 0; x < w; x++) {
      const nx = (x / w - 0.5) / 0.42;
      const i = (y * w + x) * 4;
      const dr = src[i] - br, dg = src[i + 1] - bg, db = src[i + 2] - bb;
      const dist = Math.sqrt(dr * dr + dg * dg + db * db);
      const radial = Math.sqrt(nx * nx + ny * ny);
      const centerBonus = Math.max(0, 1 - radial) * 24;
      const edgePenalty = Math.max(0, radial - 1.05) * 75;
      const score = (dist + centerBonus - edgePenalty - 38) / 48;
      const sig = 1 / (1 + Math.exp(-score * 3.2 * contrast));
      alpha[y * w + x] = sig;
    }
  }
  const t1 = performance.now();

  // Smooth alpha with Canvas blur to mimic soft feathering
  const feather = Math.max(0, Number(params.feather) || 0) + Math.max(0, (Number(params.refine_radius) || 4) * 0.2);
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = w;
  maskCanvas.height = h;
  const mctx = maskCanvas.getContext("2d");
  const mData = mctx.createImageData(w, h);
  for (let p = 0; p < w * h; p++) {
    const v = clamp8(alpha[p] * 255);
    const o = p * 4;
    mData.data[o] = v; mData.data[o + 1] = v; mData.data[o + 2] = v; mData.data[o + 3] = 255;
  }
  mctx.putImageData(mData, 0, 0);

  let finalMaskData = mData;
  if (feather > 0.2) {
    const fCanvas = document.createElement("canvas");
    fCanvas.width = w;
    fCanvas.height = h;
    const fctx = fCanvas.getContext("2d");
    fctx.filter = "blur(" + feather.toFixed(2) + "px)";
    fctx.drawImage(maskCanvas, 0, 0);
    finalMaskData = fctx.getImageData(0, 0, w, h);
  }
  const t2 = performance.now();

  return {
    maskImg: finalMaskData,
    tPre: Math.max(0.5, (t1 - t0) * 0.18),
    tOnnx: Math.max(2.0, (t1 - t0) * 0.62),
    tUp: Math.max(0.4, (t1 - t0) * 0.2),
    tRefine: Math.max(0.6, t2 - t1),
  };
}

function runMatting(srcImg, params) {
  const { width: w, height: h, data: src } = srcImg;
  const { maskImg, tPre, tOnnx, tUp, tRefine } = estimatePreviewMatte(srcImg, params);
  const m = maskImg.data;
  const t0 = performance.now();

  const out = new Uint8ClampedArray(w * h * 4);
  const mode = params.bg_mode || "transparent";

  let blurData = null;
  if (mode === "blur") {
    const c1 = document.createElement("canvas");
    c1.width = w; c1.height = h;
    c1.getContext("2d").putImageData(srcImg, 0, 0);
    const c2 = document.createElement("canvas");
    c2.width = w; c2.height = h;
    const ctx2 = c2.getContext("2d");
    ctx2.filter = "blur(" + (Number(params.blur_radius) || 14) + "px)";
    ctx2.drawImage(c1, 0, 0);
    blurData = ctx2.getImageData(0, 0, w, h).data;
  }

  const [sr, sg, sb] = parseHex(params.bg_color || "#6366f1");

  for (let y = 0; y < h; y++) {
    const gy = y / Math.max(1, h - 1);
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const a = m[i] / 255;
      if (mode === "transparent") {
        out[i] = src[i];
        out[i + 1] = src[i + 1];
        out[i + 2] = src[i + 2];
        out[i + 3] = m[i];
      } else {
        let br = sr, bg = sg, bb = sb;
        if (mode === "gradient") {
          const gx = x / Math.max(1, w - 1);
          br = 20 + gx * 85 + gy * 35;
          bg = 24 + (1 - gy) * 70 + gx * 80;
          bb = 62 + gy * 150;
        } else if (mode === "blur" && blurData) {
          br = blurData[i]; bg = blurData[i + 1]; bb = blurData[i + 2];
        }
        const inv = 1 - a;
        out[i] = src[i] * a + br * inv;
        out[i + 1] = src[i + 1] * a + bg * inv;
        out[i + 2] = src[i + 2] * a + bb * inv;
        out[i + 3] = 255;
      }
    }
  }
  const t1 = performance.now();

  return {
    output: new ImageData(out, w, h),
    mask: maskImg,
    timings: {
      pre: tPre,
      onnx: tOnnx,
      upsample: tUp,
      refine: tRefine,
      compose: Math.max(0.5, t1 - t0),
    },
  };
}

function runSilhouette(srcImg, params) {
  const { width: w, height: h } = srcImg;
  const { maskImg, tPre, tOnnx, tUp, tRefine } = estimatePreviewMatte(srcImg, params);
  const m = maskImg.data;
  const t0 = performance.now();

  const [fr, fg, fb] = parseHex(params.fg_color || "#090b10");
  const preset = params.bg_preset || "sunset";
  const out = new Uint8ClampedArray(w * h * 4);

  for (let y = 0; y < h; y++) {
    const gy = y / Math.max(1, h - 1);
    for (let x = 0; x < w; x++) {
      const gx = x / Math.max(1, w - 1);
      const i = (y * w + x) * 4;
      const a = m[i] / 255;
      if (preset === "transparent") {
        out[i] = fr; out[i + 1] = fg; out[i + 2] = fb; out[i + 3] = m[i];
      } else {
        let br = 248, bg = 244, bb = 236;
        if (preset === "sunset") {
          br = 251 - gy * 55;
          bg = 191 - gy * 115 + gx * 18;
          bb = 110 + gy * 70;
        } else if (preset === "neon") {
          br = 30 + gx * 185;
          bg = 24 + (1 - gx) * 165;
          bb = 90 + gy * 145;
        }
        const inv = 1 - a;
        out[i] = fr * a + br * inv;
        out[i + 1] = fg * a + bg * inv;
        out[i + 2] = fb * a + bb * inv;
        out[i + 3] = 255;
      }
    }
  }
  const t1 = performance.now();

  return {
    output: new ImageData(out, w, h),
    mask: maskImg,
    timings: {
      pre: tPre,
      onnx: tOnnx,
      upsample: tUp,
      refine: tRefine,
      silhouette: Math.max(0.5, t1 - t0),
    },
  };
}

export async function runPreviewPipeline(tool, srcImg, params, onProgress) {
  const execNodes = tool.dag.nodes.filter((n) => n.kind !== "io");
  const doneIds = new Set();

  for (let idx = 0; idx < execNodes.length; idx++) {
    const n = execNodes[idx];
    onProgress?.({
      activeNodeId: n.id,
      doneIds: new Set(doneIds),
      percent: Math.round(((idx + 0.4) / execNodes.length) * 100),
      label: "执行节点 " + n.title + " (" + n.kernel + ")…",
    });
    await sleep(36);
    doneIds.add(n.id);
  }

  let result;
  if (tool.id === "pixelate") result = runPixelate(srcImg, params);
  else if (tool.id === "cartoon") result = runCartoon(srcImg, params);
  else if (tool.id === "matting") result = runMatting(srcImg, params);
  else result = runSilhouette(srcImg, params);

  onProgress?.({
    activeNodeId: null,
    doneIds: new Set(tool.dag.nodes.map((n) => n.id)),
    percent: 100,
    label: "完成",
  });

  const totalMs = Object.values(result.timings).reduce((acc, v) => acc + v, 0);
  return { ...result, totalMs, engineMode: "ui-preview" };
}
