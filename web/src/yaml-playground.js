/**
 * LMFlow Studio — Interactive YAML Playground, Dynamic DAG Parser,
 * Shareable #yaml= URL Codec, and Embed / CLI Snippet Builders.
 */

export const PLAYGROUND_KERNEL_CATALOG = [
  { name: "StudioDownsample", descZh: "像素网格降采样", descEn: "Pixel block downsample", snippet: "  - name: downsample\n    kernel: StudioDownsample\n    executor: web\n    input_ports: [rgba]\n    output_ports: [grid]\n    options: { block_size: 8 }" },
  { name: "StudioPaletteQuantize", descZh: "色板量化+抖动", descEn: "Palette quantize + dither", snippet: "  - name: quantize\n    kernel: StudioPaletteQuantize\n    executor: web\n    input_ports: [grid]\n    output_ports: [quantized]\n    options: { palette: pico8, colors: 16, dither: true }" },
  { name: "StudioNearestUpscale", descZh: "最近邻放大+网格", descEn: "Nearest upscale + grid", snippet: "  - name: upscale\n    kernel: StudioNearestUpscale\n    executor: web\n    input_ports: [quantized]\n    output_ports: [out]\n    options: { block_size: 8, grid_lines: false }" },
  { name: "StudioEdgeSmooth", descZh: "保边双边滤波", descEn: "Edge-preserving bilateral", snippet: "  - name: smooth\n    kernel: StudioEdgeSmooth\n    executor: web\n    input_ports: [rgba]\n    output_ports: [smoothed]\n    options: { radius: 4, sigma_color: 28, passes: 2 }" },
  { name: "StudioCelPosterize", descZh: "赛璐璐色阶量化", descEn: "Cel posterize", snippet: "  - name: cel\n    kernel: StudioCelPosterize\n    executor: web\n    input_ports: [smoothed]\n    output_ports: [cel_rgba]\n    options: { levels: 6, saturation: 1.25 }" },
  { name: "StudioRgbaToGray", descZh: "转灰度亮度图", descEn: "RGBA to luma gray", snippet: "  - name: gray\n    kernel: StudioRgbaToGray\n    executor: web\n    input_ports: [rgba]\n    output_ports: [luma]" },
  { name: "StudioEdgeInk", descZh: "Sobel 轮廓墨线", descEn: "Sobel ink contours", snippet: "  - name: ink\n    kernel: StudioEdgeInk\n    executor: web\n    input_ports: [luma]\n    output_ports: [edges]\n    options: { threshold: 26, edge_strength: 0.9, ink_width: 2 }" },
  { name: "StudioCartoonMerge", descZh: "色块与墨线合流", descEn: "Cel + ink merge", snippet: "  - name: merge\n    kernel: StudioCartoonMerge\n    executor: web\n    input_ports: [cel_rgba, edges]\n    output_ports: [out]\n    options: { ink_opacity: 0.92, ink_color: \"#18181f\" }" },
  { name: "StudioImageAnalyze", descZh: "画面亮度对比指标", descEn: "Image telemetry metadata", snippet: "  - name: analyze\n    kernel: StudioImageAnalyze\n    executor: web\n    input_ports: [rgba]\n    output_ports: [analyzed]" },
  { name: "StudioLowLightBoost", descZh: "暗光阴影提亮", descEn: "Low-light shadow lift", snippet: "  - name: night_boost\n    kernel: StudioLowLightBoost\n    executor: web\n    input_ports: [dark_branch]\n    output_ports: [night_out]\n    options: { strength: 0.9, shadow_lift: 0.6 }" },
  { name: "StudioAutoTone", descZh: "百分位对比拉伸", descEn: "Percentile contrast stretch", snippet: "  - name: tone_stretch\n    kernel: StudioAutoTone\n    executor: web\n    input_ports: [flat_branch]\n    output_ports: [tone_out]\n    options: { strength: 0.85, vibrance: 0.25 }" },
  { name: "StudioFilmGrade", descZh: "电影 S 曲线调色", descEn: "Filmic S-curve grade", snippet: "  - name: film_grade\n    kernel: StudioFilmGrade\n    executor: web\n    input_ports: [balanced_branch]\n    output_ports: [film_out]\n    options: { strength: 0.8, vibrance: 0.25 }" },
  { name: "StudioRouteJoin", descZh: "多分支即时汇聚", descEn: "Immediate branch join", snippet: "  - name: join\n    kernel: StudioRouteJoin\n    executor: web\n    input_ports: [a, b]\n    output_ports: [out]\n    input_policy: { type: immediate }" },
  { name: "StudioFeedbackEcho", descZh: "back_edges 反馈残影", descEn: "Cyclic back_edges echo", snippet: "  - name: echo\n    kernel: StudioFeedbackEcho\n    executor: web\n    input_ports: [rgba, out]\n    output_ports: [out]\n    back_edges: [out]\n    options: { mode: neon_echo, decay: 0.78, drift_x: 7, hue_shift: 28 }" },
  { name: "StudioDetailEnhance", descZh: "锐化清晰度增强", descEn: "Unsharp detail boost", snippet: "  - name: sharpen\n    kernel: StudioDetailEnhance\n    executor: web\n    input_ports: [rgba]\n    output_ports: [out]\n    options: { sharpness: 0.55 }" },
];

export const PLAYGROUND_PRESETS = [
  {
    id: "cartoon_pixel",
    labelZh: "动漫 + 像素混搭",
    labelEn: "Cartoon -> Pixel Hybrid",
    yaml: [
      "# Custom LMFlow Hybrid DAG: Cartoon Cel + Retro PICO-8 Pixelation",
      "stats: full",
      "executors:",
      "  - { name: web, type: DelegatingExecutor }",
      "input_ports: [rgba]",
      "output_ports: [out]",
      "nodes:",
      "  - name: smooth",
      "    kernel: StudioEdgeSmooth",
      "    executor: web",
      "    input_ports: [rgba]",
      "    output_ports: [smoothed]",
      "    options: { radius: 4, sigma_color: 28, passes: 2 }",
      "  - name: cel",
      "    kernel: StudioCelPosterize",
      "    executor: web",
      "    input_ports: [smoothed]",
      "    output_ports: [cel_rgba]",
      "    options: { levels: 5, saturation: 1.3 }",
      "  - name: downsample",
      "    kernel: StudioDownsample",
      "    executor: web",
      "    input_ports: [cel_rgba]",
      "    output_ports: [grid]",
      "    options: { block_size: 8 }",
      "  - name: quantize",
      "    kernel: StudioPaletteQuantize",
      "    executor: web",
      "    input_ports: [grid]",
      "    output_ports: [quantized]",
      "    options: { palette: pico8, colors: 16, dither: true, dither_strength: 0.35 }",
      "  - name: upscale",
      "    kernel: StudioNearestUpscale",
      "    executor: web",
      "    input_ports: [quantized]",
      "    output_ports: [out]",
      "    options: { block_size: 8, grid_lines: true }",
    ].join("\n"),
  },
  {
    id: "film_ink",
    labelZh: "电影调色 + 漫画线稿",
    labelEn: "Film Grade + Comic Ink",
    yaml: [
      "# Custom LMFlow Branch & Merge: Filmic Grade + Bold Ink Contours",
      "stats: full",
      "executors:",
      "  - { name: web, type: DelegatingExecutor }",
      "input_ports: [rgba]",
      "output_ports: [out]",
      "nodes:",
      "  - name: grade",
      "    kernel: StudioFilmGrade",
      "    executor: web",
      "    input_ports: [rgba]",
      "    output_ports: [graded]",
      "    options: { strength: 1.0, vibrance: 0.35 }",
      "  - name: gray",
      "    kernel: StudioRgbaToGray",
      "    executor: web",
      "    input_ports: [rgba]",
      "    output_ports: [luma]",
      "  - name: ink",
      "    kernel: StudioEdgeInk",
      "    executor: web",
      "    input_ports: [luma]",
      "    output_ports: [edges]",
      "    options: { threshold: 22, edge_strength: 1.0, ink_width: 2 }",
      "  - name: merge",
      "    kernel: StudioCartoonMerge",
      "    executor: web",
      "    input_ports: [graded, edges]",
      "    output_ports: [out]",
      "    options: { ink_opacity: 0.9, ink_color: \"#111827\" }",
    ].join("\n"),
  },
  {
    id: "route_pixel_or_film",
    labelZh: "条件路由：暗图像素 / 亮图电影",
    labelEn: "Route: Dark->Pixel / Bright->Film",
    yaml: [
      "# Custom LMFlow Conditional Route: Dark images -> Cyberpunk Pixelate, Bright -> Film Grade",
      "stats: full",
      "executors:",
      "  - { name: web, type: DelegatingExecutor }",
      "input_ports: [rgba]",
      "output_ports: [out]",
      "nodes:",
      "  - name: analyze",
      "    kernel: StudioImageAnalyze",
      "    executor: web",
      "    input_ports: [rgba]",
      "    output_ports: [analyzed]",
      "  - name: router",
      "    type: route",
      "    executor: web",
      "    input_ports: [analyzed]",
      "    output_ports: [dark_path, bright_path]",
      "    mode: first",
      "    unmatched: bright_path",
      "    routes:",
      "      - to: dark_path",
      "        when: { metadata: mean_luma, op: lt, value: 0.42 }",
      "  - name: down",
      "    kernel: StudioDownsample",
      "    executor: web",
      "    input_ports: [dark_path]",
      "    output_ports: [grid]",
      "    options: { block_size: 10 }",
      "  - name: quant",
      "    kernel: StudioPaletteQuantize",
      "    executor: web",
      "    input_ports: [grid]",
      "    output_ports: [q]",
      "    options: { palette: cyberpunk, colors: 16, dither: true }",
      "  - name: up",
      "    kernel: StudioNearestUpscale",
      "    executor: web",
      "    input_ports: [q]",
      "    output_ports: [dark_out]",
      "    options: { block_size: 10, grid_lines: false }",
      "  - name: film",
      "    kernel: StudioFilmGrade",
      "    executor: web",
      "    input_ports: [bright_path]",
      "    output_ports: [bright_out]",
      "    options: { strength: 0.95, vibrance: 0.3 }",
      "  - name: join",
      "    kernel: StudioRouteJoin",
      "    executor: web",
      "    input_ports: [dark_out, bright_out]",
      "    output_ports: [out]",
      "    input_policy: { type: immediate }",
    ].join("\n"),
  },
  {
    id: "sharp_auto_tone",
    labelZh: "对比拉伸 + 锐化",
    labelEn: "Auto-Tone + Crisp Detail",
    yaml: [
      "# Custom LMFlow Linear Pipeline: Auto-Tone Stretch -> Detail Sharpen",
      "stats: full",
      "executors:",
      "  - { name: web, type: DelegatingExecutor }",
      "input_ports: [rgba]",
      "output_ports: [out]",
      "nodes:",
      "  - name: tone",
      "    kernel: StudioAutoTone",
      "    executor: web",
      "    input_ports: [rgba]",
      "    output_ports: [toned]",
      "    options: { strength: 0.95, vibrance: 0.3 }",
      "  - name: crisp",
      "    kernel: StudioDetailEnhance",
      "    executor: web",
      "    input_ports: [toned]",
      "    output_ports: [out]",
      "    options: { sharpness: 0.65 }",
    ].join("\n"),
  },
];

function parseInlineList(raw) {
  const m = raw.match(/\[(.*)\]/);
  if (!m) return [];
  return m[1]
    .split(",")
    .map((s) => s.trim().replace(/^["']|["']$/g, ""))
    .filter(Boolean);
}

export function buildDagFromYaml(yamlText) {
  const lines = String(yamlText || "").split(/\r?\n/);
  let graphInputs = [];
  let graphOutputs = [];
  const rawNodes = [];
  let inNodes = false;
  let current = null;

  for (const rawLine of lines) {
    const line = rawLine.replace(/#.*$/, "");
    if (!line.trim()) continue;
    const indent = line.match(/^(\s*)/)[1].length;
    const trimmed = line.trim();

    if (indent === 0) {
      inNodes = trimmed.startsWith("nodes:");
      if (trimmed.startsWith("input_ports:")) {
        graphInputs = parseInlineList(trimmed.slice("input_ports:".length));
      } else if (trimmed.startsWith("output_ports:")) {
        graphOutputs = parseInlineList(trimmed.slice("output_ports:".length));
      }
      continue;
    }
    if (!inNodes) continue;

    if (/^-\s+/.test(trimmed) && indent <= 4) {
      if (current) rawNodes.push(current);
      current = { name: "", kernel: "", type: "", input_ports: [], output_ports: [], back_edges: [] };
      const rest = trimmed.replace(/^-\s+/, "");
      const nameM = rest.match(/name:\s*([A-Za-z0-9_.-]+)/);
      if (nameM) current.name = nameM[1];
      const kernelM = rest.match(/kernel:\s*([A-Za-z0-9_.-]+)/);
      if (kernelM) current.kernel = kernelM[1];
      const typeM = rest.match(/type:\s*([A-Za-z0-9_.-]+)/);
      if (typeM) current.type = typeM[1];
      continue;
    }
    if (!current) continue;
    if (trimmed.startsWith("name:")) {
      current.name = trimmed.slice(5).trim().replace(/^["']|["']$/g, "");
    } else if (trimmed.startsWith("kernel:")) {
      current.kernel = trimmed.slice(7).trim().replace(/^["']|["']$/g, "");
    } else if (trimmed.startsWith("type:") && indent <= 6) {
      current.type = trimmed.slice(5).trim().replace(/^["']|["']$/g, "");
    } else if (trimmed.startsWith("input_ports:")) {
      current.input_ports = parseInlineList(trimmed.slice("input_ports:".length));
    } else if (trimmed.startsWith("output_ports:")) {
      current.output_ports = parseInlineList(trimmed.slice("output_ports:".length));
    } else if (trimmed.startsWith("back_edges:")) {
      current.back_edges = parseInlineList(trimmed.slice("back_edges:".length));
    }
  }
  if (current) rawNodes.push(current);
  if (!rawNodes.length) return null;

  const nodes = [];
  const edges = [];
  const portProducer = new Map();

  if (graphInputs.length) {
    nodes.push({ id: "__in", title: "输入", titleEn: "Input", kernel: graphInputs.join(", "), kind: "io" });
    for (const p of graphInputs) portProducer.set(p, "__in");
  }

  rawNodes.forEach((rn, idx) => {
    const id = rn.name || "node_" + idx;
    const isRoute = rn.type === "route";
    nodes.push({
      id,
      title: id,
      titleEn: id,
      kernel: isRoute ? "type: route" : rn.kernel || rn.type || "Kernel",
      kind: isRoute ? "route" : "kernel",
    });
    for (const p of rn.output_ports) portProducer.set(p, id);
  });

  rawNodes.forEach((rn, idx) => {
    const id = rn.name || "node_" + idx;
    const backSet = new Set(rn.back_edges || []);
    for (const p of rn.input_ports) {
      const from = portProducer.get(p);
      if (from) {
        edges.push({
          from,
          to: id,
          port: backSet.has(p) ? "back_edges: " + p : p,
          backEdge: backSet.has(p),
        });
      }
    }
  });

  if (graphOutputs.length) {
    nodes.push({ id: "__out", title: "输出", titleEn: "Output", kernel: graphOutputs.join(", "), kind: "io" });
    for (const p of graphOutputs) {
      const from = portProducer.get(p);
      if (from) edges.push({ from, to: "__out", port: p });
    }
  }

  const layer = new Map(nodes.map((n) => [n.id, 0]));
  for (let pass = 0; pass < nodes.length; pass++) {
    for (const e of edges) {
      if (e.backEdge || e.from === e.to) continue;
      const cand = (layer.get(e.from) || 0) + 1;
      if (cand > (layer.get(e.to) || 0)) layer.set(e.to, cand);
    }
  }

  const byLayer = new Map();
  for (const n of nodes) {
    const lv = layer.get(n.id) || 0;
    if (!byLayer.has(lv)) byLayer.set(lv, []);
    byLayer.get(lv).push(n);
  }

  const maxLayer = Math.max(...byLayer.keys(), 0);
  const maxRows = Math.max(...Array.from(byLayer.values()).map((g) => g.length), 1);
  const colStep = 148;
  const rowStep = 66;
  const padX = 16;
  const padY = 18;
  const hasBackEdge = edges.some((e) => e.backEdge);
  const totalW = Math.max(580, padX * 2 + maxLayer * colStep + 128);
  const totalH = Math.max(150, padY * 2 + maxRows * rowStep + (hasBackEdge ? 32 : 0));

  for (const [lv, group] of byLayer.entries()) {
    const groupH = group.length * 46 + (group.length - 1) * 20;
    const startY = Math.max(padY, Math.round((totalH - (hasBackEdge ? 24 : 0) - groupH) / 2));
    group.forEach((n, idx) => {
      n.x = padX + lv * colStep;
      n.y = startY + idx * rowStep;
    });
  }

  return { viewBox: "0 0 " + totalW + " " + totalH, nodes, edges };
}

function bytesToBase64Url(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function base64UrlToBytes(str) {
  const b64 = str.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((str.length + 3) % 4);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

export async function encodeYamlForHash(yaml) {
  const raw = new TextEncoder().encode(String(yaml || ""));
  if (typeof CompressionStream === "function") {
    try {
      const cs = new CompressionStream("deflate-raw");
      const writer = cs.writable.getWriter();
      writer.write(raw);
      writer.close();
      const buf = new Uint8Array(await new Response(cs.readable).arrayBuffer());
      if (buf.length < raw.length) return "z." + bytesToBase64Url(buf);
    } catch {
      // Fall back to plain UTF-8 base64url
    }
  }
  return "b." + bytesToBase64Url(raw);
}

export async function decodeYamlFromHash(token) {
  if (!token || typeof token !== "string") return null;
  try {
    if (token.startsWith("z.") && typeof DecompressionStream === "function") {
      const compressed = base64UrlToBytes(token.slice(2));
      const ds = new DecompressionStream("deflate-raw");
      const writer = ds.writable.getWriter();
      writer.write(compressed);
      writer.close();
      const buf = new Uint8Array(await new Response(ds.readable).arrayBuffer());
      return new TextDecoder().decode(buf);
    }
    const payload = token.startsWith("b.") ? token.slice(2) : token;
    return new TextDecoder().decode(base64UrlToBytes(payload));
  } catch {
    return null;
  }
}

export function buildIframeSnippet(pageUrl, { height = 620, hideControls = false, sample = "" } = {}) {
  const u = new URL(pageUrl);
  u.searchParams.set("embed", "1");
  if (hideControls) u.searchParams.set("controls", "0");
  else u.searchParams.delete("controls");
  if (sample) u.searchParams.set("sample", sample);
  const src = u.toString();
  return [
    "<iframe",
    `  src="${src}"`,
    `  width="100%"`,
    `  height="${height}"`,
    `  style="border: 0; border-radius: 14px; overflow: hidden; background: #070b14;"`,
    `  allow="camera; clipboard-read; clipboard-write"`,
    `  loading="lazy"`,
    `  title="LMFlow Studio Pipeline"`,
    "></iframe>",
  ].join("\n");
}

export function buildCliRunSnippet(slug, yamlText, category = "image") {
  const safeSlug = String(slug || "pipeline").replace(/[^a-z0-9-_]/gi, "-");
  const isVideo = category === "video";
  const inFile = isVideo ? "./input.mp4" : "./input.png";
  const outFile = isVideo ? `./${safeSlug}-out.mp4` : `./${safeSlug}-out.png`;
  return [
    "# 1. Save this LMFlow pipeline graph",
    `cat << 'EOF' > ${safeSlug}.yaml`,
    String(yamlText || "").trim(),
    "EOF",
    "",
    "# 2. Validate topology & port contracts",
    `lmflow check-config ${safeSlug}.yaml --json`,
    "",
    "# 3. Execute with Chrome Trace & diagnostic Graphviz DOT",
    `lmflow run ${safeSlug}.yaml \\`,
    `  --trace ${safeSlug}-trace.json \\`,
    `  --diag-dot ${safeSlug}.dot \\`,
    `  -- input=${inFile} output=${outFile}`,
    "",
    "# Tip: Pair your local lmflow engine directly with this web UI:",
    "# lmflow studio --open",
  ].join("\n");
}
