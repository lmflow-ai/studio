/**
 * Multi-format image export (PNG / WebP / JPEG), Before/After comparison collage renderer,
 * and system clipboard copy utility.
 */

import { releaseCanvas } from "./studio-engine.js";

export const EXPORT_FORMATS = {
  png: { mime: "image/png", ext: "png", label: "PNG", lossless: true, supportsAlpha: true },
  webp: { mime: "image/webp", ext: "webp", label: "WebP", lossless: false, supportsAlpha: true },
  jpeg: { mime: "image/jpeg", ext: "jpg", label: "JPEG", lossless: false, supportsAlpha: false },
};

export function formatByteSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "--";
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

export function canvasToBlobAsync(canvas, mime = "image/png", quality = 0.92) {
  return new Promise((resolve, reject) => {
    if (!canvas || typeof canvas.toBlob !== "function") {
      reject(new Error("Canvas export unavailable"));
      return;
    }
    const q = mime === "image/png" ? undefined : Math.min(1, Math.max(0.1, quality));
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Failed to encode " + mime));
      },
      mime,
      q
    );
  });
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  if (typeof ctx.roundRect === "function") {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    return;
  }
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

function drawCornerPill(ctx, text, x, y, alignRight = false) {
  if (!text) return;
  const fontSize = Math.max(12, Math.min(20, Math.round(ctx.canvas.height * 0.022)));
  ctx.save();
  ctx.font = "600 " + fontSize + 'px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  const padX = Math.round(fontSize * 0.72);
  const padY = Math.round(fontSize * 0.36);
  const textW = ctx.measureText(text).width;
  const boxW = Math.round(textW + padX * 2);
  const boxH = Math.round(fontSize + padY * 2);
  const bx = alignRight ? x - boxW : x;
  const by = y;
  const r = Math.min(8, boxH / 2);

  ctx.fillStyle = "rgba(8, 12, 22, 0.74)";
  drawRoundedRect(ctx, bx, by, boxW, boxH, r);
  ctx.fill();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = "#f1f5f9";
  ctx.textBaseline = "middle";
  ctx.fillText(text, bx + padX, by + boxH / 2 + 0.5);
  ctx.restore();
}

function drawWatermarkBadge(ctx, text) {
  if (!text) return;
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  const fontSize = Math.max(11, Math.min(18, Math.round(Math.min(w, h) * 0.021)));
  ctx.save();
  ctx.font = "600 " + fontSize + 'px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  const padX = Math.round(fontSize * 0.78);
  const padY = Math.round(fontSize * 0.38);
  const textW = ctx.measureText(text).width;
  const boxW = Math.round(textW + padX * 2);
  const boxH = Math.round(fontSize + padY * 2);
  const margin = Math.max(10, Math.round(Math.min(w, h) * 0.02));
  const bx = w - boxW - margin;
  const by = h - boxH - margin;
  const r = Math.min(999, boxH / 2);

  ctx.fillStyle = "rgba(7, 10, 18, 0.76)";
  drawRoundedRect(ctx, bx, by, boxW, boxH, r);
  ctx.fill();
  ctx.strokeStyle = "rgba(99, 102, 241, 0.48)";
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = "#e2e8f0";
  ctx.textBaseline = "middle";
  ctx.fillText(text, bx + padX, by + boxH / 2 + 0.5);
  ctx.restore();
}

export function buildExportCanvas({
  beforeCanvas,
  afterCanvas,
  layout = "result",
  splitRatio = 0.5,
  watermark = false,
  watermarkText = "LMFlow-AI",
  beforeLabel = "Before",
  afterLabel = "After",
  opaqueBackground = null,
}) {
  if (!afterCanvas) return null;
  const aw = afterCanvas.width;
  const ah = afterCanvas.height;
  const hasBefore = Boolean(beforeCanvas && beforeCanvas.width > 0 && beforeCanvas.height > 0);
  const effectiveLayout = hasBefore ? layout : "result";

  const out = document.createElement("canvas");
  let ctx = null;

  if (effectiveLayout === "side-by-side") {
    const gap = Math.max(4, Math.round(aw * 0.006));
    out.width = aw * 2 + gap;
    out.height = ah;
    ctx = out.getContext("2d");
    ctx.fillStyle = opaqueBackground || "#090d16";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(beforeCanvas, 0, 0, aw, ah);
    ctx.drawImage(afterCanvas, aw + gap, 0, aw, ah);
    const pad = Math.max(10, Math.round(ah * 0.022));
    drawCornerPill(ctx, beforeLabel, pad, pad, false);
    drawCornerPill(ctx, afterLabel, out.width - pad, pad, true);
  } else if (effectiveLayout === "top-bottom") {
    const gap = Math.max(4, Math.round(ah * 0.006));
    out.width = aw;
    out.height = ah * 2 + gap;
    ctx = out.getContext("2d");
    ctx.fillStyle = opaqueBackground || "#090d16";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(beforeCanvas, 0, 0, aw, ah);
    ctx.drawImage(afterCanvas, 0, ah + gap, aw, ah);
    const pad = Math.max(10, Math.round(ah * 0.022));
    drawCornerPill(ctx, beforeLabel, pad, pad, false);
    drawCornerPill(ctx, afterLabel, pad, ah + gap + pad, false);
  } else if (effectiveLayout === "split") {
    out.width = aw;
    out.height = ah;
    ctx = out.getContext("2d");
    if (opaqueBackground) {
      ctx.fillStyle = opaqueBackground;
      ctx.fillRect(0, 0, aw, ah);
    }
    const splitX = Math.round(aw * Math.min(0.95, Math.max(0.05, splitRatio)));
    ctx.drawImage(beforeCanvas, 0, 0, aw, ah);
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, aw - splitX, ah);
    ctx.clip();
    if (opaqueBackground) {
      ctx.fillStyle = opaqueBackground;
      ctx.fillRect(splitX, 0, aw - splitX, ah);
    } else {
      ctx.clearRect(splitX, 0, aw - splitX, ah);
    }
    ctx.drawImage(afterCanvas, 0, 0, aw, ah);
    ctx.restore();

    ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
    ctx.fillRect(splitX - 1, 0, 2, ah);
    const pad = Math.max(10, Math.round(ah * 0.022));
    drawCornerPill(ctx, beforeLabel, pad, pad, false);
    drawCornerPill(ctx, afterLabel, aw - pad, pad, true);
  } else {
    out.width = aw;
    out.height = ah;
    ctx = out.getContext("2d");
    if (opaqueBackground) {
      ctx.fillStyle = opaqueBackground;
      ctx.fillRect(0, 0, aw, ah);
    }
    ctx.drawImage(afterCanvas, 0, 0, aw, ah);
  }

  if (watermark) {
    drawWatermarkBadge(ctx, watermarkText);
  }
  return out;
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export function supportsClipboardImageCopy() {
  return (
    typeof navigator !== "undefined" &&
    Boolean(navigator.clipboard && typeof navigator.clipboard.write === "function") &&
    typeof window !== "undefined" &&
    typeof window.ClipboardItem === "function"
  );
}

export async function copyCanvasToClipboard(canvas) {
  if (!supportsClipboardImageCopy()) {
    throw new Error("Clipboard image write is not supported in this browser");
  }
  const blob = await canvasToBlobAsync(canvas, "image/png");
  await navigator.clipboard.write([new window.ClipboardItem({ "image/png": blob })]);
  return blob.size;
}

export async function encodeExportCanvas(options) {
  const fmt = EXPORT_FORMATS[options.format] || EXPORT_FORMATS.png;
  const opaqueBackground = !fmt.supportsAlpha ? options.jpegBg || "#0d1119" : null;
  const canvas = buildExportCanvas({ ...options, opaqueBackground });
  if (!canvas) throw new Error("No result image available");
  try {
    const blob = await canvasToBlobAsync(canvas, fmt.mime, options.quality ?? 0.92);
    return { blob, width: canvas.width, height: canvas.height, format: fmt };
  } finally {
    releaseCanvas(canvas);
  }
}
