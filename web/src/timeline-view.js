/**
 * LMFlow Waterfall Timeline Profiler
 * Renders both:
 *   1. Local LMFlow DAG node execution spans (with parallel branch lanes + GPU/AI/CPU/Cache tags)
 *   2. Native `lmflow studio` Chrome Trace Event JSON (/v1/jobs/:id/trace)
 * Also exports valid Chrome Trace JSON openable in ui.perfetto.dev / chrome://tracing.
 */

import { t } from "./i18n.js";

function normalizeNativeTrace(rawTrace) {
  const events = Array.isArray(rawTrace)
    ? rawTrace
    : Array.isArray(rawTrace?.traceEvents)
    ? rawTrace.traceEvents
    : [];
  const complete = [];
  const openStack = new Map();

  for (const ev of events) {
    if (!ev || typeof ev.ts !== "number") continue;
    if (ev.ph === "X" && typeof ev.dur === "number" && ev.dur >= 0) {
      complete.push({
        name: String(ev.name || ev.cat || "span"),
        cat: String(ev.cat || "lmflow"),
        tid: ev.tid !== undefined ? String(ev.tid) : "main",
        tsUs: ev.ts,
        durUs: ev.dur,
        args: ev.args || {},
      });
    } else if (ev.ph === "B") {
      const k = `${ev.tid ?? "0"}::${ev.name ?? ""}`;
      const arr = openStack.get(k) || [];
      arr.push(ev);
      openStack.set(k, arr);
    } else if (ev.ph === "E") {
      const k = `${ev.tid ?? "0"}::${ev.name ?? ""}`;
      const arr = openStack.get(k);
      if (arr && arr.length > 0) {
        const startEv = arr.pop();
        complete.push({
          name: String(ev.name || startEv.name || "span"),
          cat: String(ev.cat || startEv.cat || "lmflow"),
          tid: ev.tid !== undefined ? String(ev.tid) : "main",
          tsUs: startEv.ts,
          durUs: Math.max(0, ev.ts - startEv.ts),
          args: { ...(startEv.args || {}), ...(ev.args || {}) },
        });
      }
    }
  }

  if (complete.length === 0) return null;

  let minTs = Infinity;
  let maxEnd = -Infinity;
  for (const s of complete) {
    if (s.tsUs < minTs) minTs = s.tsUs;
    if (s.tsUs + s.durUs > maxEnd) maxEnd = s.tsUs + s.durUs;
  }
  const wallMs = Math.max(0.1, (maxEnd - minTs) / 1000);

  // Group cleanly by DAG node name so init / process / close phases sit on one lane per node
  const laneMap = new Map();
  for (const s of complete) {
    const laneKey = s.name;
    if (!laneMap.has(laneKey)) {
      laneMap.set(laneKey, {
        id: laneKey,
        label: s.name,
        subLabel: s.cat || `tid:${s.tid}`,
        backend: s.cat.toLowerCase().includes("gpu") ? "gpu" : "native",
        spans: [],
        totalMs: 0,
      });
    }
    const lane = laneMap.get(laneKey);
    const startMs = (s.tsUs - minTs) / 1000;
    const durMs = s.durUs / 1000;
    lane.spans.push({
      label: s.name,
      startMs,
      durMs,
      backend: lane.backend,
      cached: false,
      detail: `${s.name} (${s.cat}) · ${durMs.toFixed(2)} ms @ +${startMs.toFixed(1)} ms`,
    });
    lane.totalMs += durMs;
  }

  const lanes = Array.from(laneMap.values())
    .sort((a, b) => (a.spans[0]?.startMs ?? 0) - (b.spans[0]?.startMs ?? 0))
    .slice(0, 24);

  return {
    source: "native",
    wallMs,
    spanCount: complete.length,
    lanes,
    rawTrace,
  };
}

function normalizeBackendTag(b, cached) {
  if (cached) return "cache";
  const v = String(b || "cpu").toLowerCase();
  if (v === "webgpu" || v === "gpu") return "gpu";
  if (v === "ai" || v === "onnx") return "ai";
  if (v === "native") return "native";
  return "cpu";
}

function normalizeLocalTimeline(spans, lang) {
  if (!Array.isArray(spans) || spans.length === 0) return null;
  let maxEnd = 0;
  for (const s of spans) {
    const dur = Number(s.durMs ?? s.durationMs ?? 0);
    const end = Number(s.startMs || 0) + dur;
    if (end > maxEnd) maxEnd = end;
  }
  const wallMs = Math.max(0.1, maxEnd);

  const laneMap = new Map();
  for (const s of spans) {
    const label = lang === "en" ? (s.titleEn || s.label || s.title || s.id) : (s.title || s.label || s.id);
    const laneKey = s.id || label;
    const normBackend = normalizeBackendTag(s.backend, s.cached);
    if (!laneMap.has(laneKey)) {
      laneMap.set(laneKey, {
        id: laneKey,
        label,
        subLabel: s.kernel || s.lane || "",
        backend: normBackend,
        spans: [],
        totalMs: 0,
      });
    }
    const lane = laneMap.get(laneKey);
    const durMs = Math.max(0, Number(s.durMs ?? s.durationMs ?? 0));
    const startMs = Math.max(0, Number(s.startMs || 0));
    lane.spans.push({
      label,
      startMs,
      durMs,
      backend: normBackend,
      cached: Boolean(s.cached),
      detail: `${label} (${s.kernel || s.lane}) · ${s.cached ? "cached (0 ms)" : durMs.toFixed(2) + " ms"} @ +${startMs.toFixed(1)} ms`,
    });
    lane.totalMs += durMs;
  }

  const lanes = Array.from(laneMap.values());
  return {
    source: "local",
    wallMs,
    spanCount: spans.length,
    lanes,
    rawTrace: buildChromeTraceFromLocal(spans, lang),
  };
}

export function buildChromeTraceFromLocal(spans, lang = "en") {
  const laneToTid = { main: 1, color: 2, ink: 3, ai: 4, cache: 5 };
  const traceEvents = (spans || []).map((s, idx) => ({
    name: lang === "en" ? (s.titleEn || s.title || s.id) : (s.title || s.id),
    cat: `lmflow,${s.backend || "cpu"}`,
    ph: "X",
    pid: 1,
    tid: laneToTid[s.lane] || idx + 1,
    ts: Math.round(Number(s.startMs || 0) * 1000),
    dur: Math.round(Number(s.durMs ?? s.durationMs ?? 0) * 1000),
    args: {
      node_id: s.id,
      kernel: s.kernel || "",
      backend: s.backend || "cpu",
      cached: Boolean(s.cached),
    },
  }));
  return {
    displayTimeUnit: "ms",
    metadata: { generator: "LMFlow Studio", format: "chrome-trace-v1" },
    traceEvents,
  };
}

function backendBadgeText(backend) {
  if (backend === "gpu") return "GPU";
  if (backend === "ai") return "AI";
  if (backend === "cache") return "CACHE";
  if (backend === "native") return "CLI";
  return "CPU";
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function renderTimelineView(container, { localTimeline, remoteTrace, lang = "zh", onExportTrace } = {}) {
  if (!container) return;
  const model = remoteTrace
    ? normalizeNativeTrace(remoteTrace)
    : normalizeLocalTimeline(localTimeline, lang);

  if (!model || !model.lanes.length) {
    container.innerHTML = `<div class="timeline-empty">${escapeHtml(t("timelineEmpty"))}</div>`;
    return;
  }

  // Find bottleneck lane
  let bottleneck = model.lanes[0];
  let sumDur = 0;
  for (const l of model.lanes) {
    sumDur += l.totalMs;
    if (l.totalMs > bottleneck.totalMs) bottleneck = l;
  }
  const bnPct = sumDur > 0 ? Math.round((bottleneck.totalMs / sumDur) * 100) : 0;

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((frac) => {
    const val = model.wallMs * frac;
    const label = val >= 100 ? `${val.toFixed(0)}ms` : `${val.toFixed(1)}ms`;
    return `<span class="tl-tick" style="left:${(frac * 100).toFixed(1)}%">${label}</span>`;
  });

  const rowsHtml = model.lanes
    .map((lane) => {
      const barsHtml = lane.spans
        .map((sp) => {
          const leftPct = Math.min(98.5, Math.max(0, (sp.startMs / model.wallMs) * 100));
          const rawWidthPct = (sp.durMs / model.wallMs) * 100;
          const widthPct = sp.cached ? 3.5 : Math.max(1.2, Math.min(100 - leftPct, rawWidthPct));
          const cls = `tl-bar backend-${sp.backend}${sp.cached ? " cached" : ""}`;
          const insideText = widthPct >= 14 ? (sp.cached ? "0ms" : `${sp.durMs.toFixed(1)}ms`) : "";
          return `<div class="${cls}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%" title="${escapeHtml(sp.detail)}">${insideText}</div>`;
        })
        .join("");

      const durText =
        lane.backend === "cache" && lane.totalMs === 0
          ? "cached"
          : lane.totalMs >= 100
          ? `${lane.totalMs.toFixed(0)} ms`
          : `${lane.totalMs.toFixed(2)} ms`;
      const isBn = lane === bottleneck && bnPct >= 35;

      return `
        <div class="tl-row${isBn ? " is-bottleneck" : ""}">
          <div class="tl-label-col" title="${escapeHtml(lane.label + " " + lane.subLabel)}">
            <span class="tl-backend-tag backend-${lane.backend}">${backendBadgeText(lane.backend)}</span>
            <span class="tl-node-name">${escapeHtml(lane.label)}</span>
          </div>
          <div class="tl-track-col">
            <div class="tl-gridlines"></div>
            ${barsHtml}
          </div>
          <div class="tl-dur-col">${durText}</div>
        </div>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="tl-header">
      <div class="tl-meta-pills">
        <span class="timing-pill highlight">${escapeHtml(
          model.source === "native" ? t("timelineSourceNative") : t("timelineSourceLocal")
        )}</span>
        <span class="timing-pill">${escapeHtml(t("timelineWall", { ms: model.wallMs.toFixed(1) }))}</span>
        <span class="timing-pill">${escapeHtml(t("timelineThreads", { count: model.lanes.length }))}</span>
        ${
          bottleneck && bottleneck.totalMs > 0
            ? `<span class="timing-pill warn">${escapeHtml(
                t("timelineBottleneck", { name: bottleneck.label, pct: bnPct })
              )}</span>`
            : ""
        }
      </div>
      <button class="btn-ghost-sm" type="button" data-export-trace>${escapeHtml(t("timelineExportBtn"))}</button>
    </div>
    <div class="tl-ruler-row">
      <div class="tl-label-col tl-ruler-head">Node / Lane</div>
      <div class="tl-ruler-track">${ticks.join("")}</div>
      <div class="tl-dur-col tl-ruler-head">Duration</div>
    </div>
    <div class="tl-rows">${rowsHtml}</div>
  `;

  const exportBtn = container.querySelector("[data-export-trace]");
  if (exportBtn) {
    exportBtn.addEventListener("click", () => {
      if (typeof onExportTrace === "function") {
        onExportTrace(model.rawTrace, model.source);
      }
    });
  }
}
