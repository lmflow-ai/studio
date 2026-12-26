import { PIPELINES as RAW_PIPELINES } from "virtual:studio-pipelines";
import {
  AI_MODELS,
  computeModelInputDims,
  getModelEffectiveBackend,
  pickRecommendedModelForTask,
} from "./models.js";

export {
  AI_MODELS,
  computeModelInputDims,
  getModelEffectiveBackend,
  pickRecommendedModelForTask,
};

export const PALETTE_PRESETS = {
  adaptive: { label: "自动色板", colors: null },
  gameboy: {
    label: "Game Boy",
    colors: [[15, 56, 15], [48, 98, 48], [139, 172, 15], [155, 188, 15]],
  },
  pico8: {
    label: "PICO-8",
    colors: [
      [0, 0, 0], [29, 43, 83], [126, 37, 83], [0, 135, 81],
      [171, 82, 54], [95, 87, 79], [194, 195, 199], [255, 241, 232],
      [255, 0, 77], [255, 163, 0], [255, 236, 39], [0, 228, 54],
      [41, 173, 255], [131, 118, 156], [255, 119, 168], [255, 204, 170],
    ],
  },
  cyberpunk: {
    label: "赛博霓虹",
    colors: [
      [11, 12, 26], [30, 27, 75], [88, 28, 135], [192, 38, 211],
      [244, 63, 94], [6, 182, 212], [56, 189, 248], [248, 250, 252],
    ],
  },
  vaporwave: {
    label: "蒸汽波",
    colors: [
      [26, 16, 51], [67, 35, 113], [156, 54, 181], [255, 107, 157],
      [255, 184, 108], [100, 223, 223], [160, 231, 229], [255, 245, 247],
    ],
  },
  warm: {
    label: "胶片暖调",
    colors: [
      [28, 20, 18], [74, 46, 36], [138, 80, 52], [199, 125, 76],
      [234, 182, 118], [246, 226, 184], [253, 248, 236],
    ],
  },
};


export const PIPELINES = RAW_PIPELINES.map((p) => ({
  ...p,
  id: p.slug,
}));

export function getPipelineBySlug(slug) {
  if (!slug) return null;
  return PIPELINES.find((p) => p.slug === slug) ?? null;
}

export function isControlVisible(ctrl, params) {
  if (!ctrl.visibleWhen) return true;
  if (typeof ctrl.visibleWhen === "function") return Boolean(ctrl.visibleWhen(params));
  if (Array.isArray(ctrl.visibleWhen.in)) {
    return ctrl.visibleWhen.in.includes(params[ctrl.visibleWhen.key]);
  }
  return params[ctrl.visibleWhen.key] === ctrl.visibleWhen.equals;
}

export function hydrateYaml(ppl, params, extra = {}) {
  const tpl = ppl.yamlTemplate || "";
  const modelSpec = AI_MODELS[params?.model || ppl.defaults?.model];
  const fallbackExtra = {
    width: extra.width ?? 0,
    height: extra.height ?? 0,
    auto_normalize: extra.auto_normalize ?? Boolean(modelSpec?.autoNormalize),
  };
  return tpl.replace(/\{\{\s*([a-zA-Z0-9_]+)\s*\}\}/g, (_, key) => {
    if (extra[key] !== undefined) return String(extra[key]);
    if (params?.[key] !== undefined) return String(params[key]);
    if (ppl.defaults?.[key] !== undefined) return String(ppl.defaults[key]);
    if (fallbackExtra[key] !== undefined) return String(fallbackExtra[key]);
    return "";
  });
}

export function getBasePath() {
  const b = import.meta.env.BASE_URL || "/";
  return b.endsWith("/") ? b : b + "/";
}

export function getPipelineHref(slug) {
  const base = getBasePath();
  return slug ? base + slug : base;
}

export function buildShareUrl(slug, params = null, defaults = null) {
  const url = new URL(getPipelineHref(slug), window.location.origin);
  if (params && defaults) {
    for (const [k, v] of Object.entries(params)) {
      if (defaults[k] !== undefined && String(v) !== String(defaults[k])) {
        url.searchParams.set(k, String(v));
      }
    }
  }
  return url.toString();
}

export function parseParamsFromSearch(ppl, searchStr) {
  const next = { ...(ppl.defaults || {}) };
  const qs = new URLSearchParams(searchStr || "");
  for (const ctrl of ppl.controls || []) {
    if (!qs.has(ctrl.key)) continue;
    const raw = qs.get(ctrl.key);
    if (ctrl.type === "range") {
      const n = Number(raw);
      if (Number.isFinite(n)) next[ctrl.key] = Math.min(ctrl.max, Math.max(ctrl.min, n));
    } else if (ctrl.type === "toggle") {
      next[ctrl.key] = raw === "1" || raw === "true";
    } else if (raw !== null && raw !== "") {
      next[ctrl.key] = raw;
    }
  }
  return next;
}