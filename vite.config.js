import { defineConfig } from "vite";
import { resolve } from "node:path";
import fs from "node:fs";

const PIPELINES_DIR = resolve(__dirname, "pipelines");
const VIRTUAL_ID = "virtual:studio-pipelines";
const RESOLVED_VIRTUAL_ID = "\0" + VIRTUAL_ID;

function loadPresetPipelines() {
  if (!fs.existsSync(PIPELINES_DIR)) return [];
  const entries = fs.readdirSync(PIPELINES_DIR, { withFileTypes: true });
  const list = [];
  for (const ent of entries) {
    if (!ent.isDirectory()) continue;
    const dir = resolve(PIPELINES_DIR, ent.name);
    const manifestPath = resolve(dir, "manifest.json");
    const yamlPath = resolve(dir, "graph.yaml");
    if (!fs.existsSync(manifestPath)) continue;
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    const yamlTemplate = fs.existsSync(yamlPath) ? fs.readFileSync(yamlPath, "utf8") : "";
    list.push({
      ...manifest,
      slug: manifest.slug || ent.name,
      yamlPath: `pipelines/${ent.name}/graph.yaml`,
      yamlTemplate,
    });
  }
  list.sort((a, b) => (a.order ?? 999) - (b.order ?? 999) || a.slug.localeCompare(b.slug));
  return list;
}

function escapeHtmlAttr(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function injectPplMeta(html, ppl) {
  const title = ppl.nameEn
    ? `${ppl.nameEn} (${ppl.name}) — LMFlow Studio · LMFlow-AI`
    : `${ppl.name} — LMFlow Studio · LMFlow-AI`;
  const desc = ppl.summaryEn || ppl.summary || ppl.heroDesc || "LMFlow Studio by LMFlow-AI";
  const metaTag = `<meta name="lmflow-studio-slug" content="${escapeHtmlAttr(ppl.slug)}" />`;

  let out = html.replace(/<title>[\s\S]*?<\/title>/i, `<title>${escapeHtmlAttr(title)}</title>`);
  out = out.replace(
    /<meta\s+name="description"\s+content="[^"]*"\s*\/?>/i,
    `<meta name="description" content="${escapeHtmlAttr(desc)}" />`
  );
  out = out.replace(
    /<meta\s+property="og:title"\s+content="[^"]*"\s*\/?>/i,
    `<meta property="og:title" content="${escapeHtmlAttr(title)}" />`
  );
  out = out.replace(
    /<meta\s+property="og:description"\s+content="[^"]*"\s*\/?>/i,
    `<meta property="og:description" content="${escapeHtmlAttr(desc)}" />`
  );
  out = out.replace("</head>", `    ${metaTag}\n  </head>`);
  return out;
}

function studioPresetRoutesPlugin() {
  let outDir = resolve(__dirname, "dist");
  let baseUrl = "/";

  return {
    name: "lmflow-studio-preset-routes",
    configResolved(cfg) {
      outDir = resolve(cfg.root, cfg.build.outDir);
      baseUrl = cfg.base || "/";
    },
    resolveId(id) {
      if (id === VIRTUAL_ID) return RESOLVED_VIRTUAL_ID;
      return null;
    },
    load(id) {
      if (id !== RESOLVED_VIRTUAL_ID) return null;
      const pipelines = loadPresetPipelines();
      return `export const PIPELINES = ${JSON.stringify(pipelines, null, 2)};`;
    },
    configureServer(server) {
      server.watcher.add(PIPELINES_DIR);
      server.watcher.on("change", (file) => {
        if (file.startsWith(PIPELINES_DIR)) {
          const mod = server.moduleGraph.getModuleById(RESOLVED_VIRTUAL_ID);
          if (mod) server.moduleGraph.invalidateModule(mod);
          server.ws.send({ type: "full-reload" });
        }
      });

      server.middlewares.use((req, _res, next) => {
        if (!req.url || req.method !== "GET") return next();
        const [rawPath, rawQuery] = req.url.split("?");
        if (rawPath.includes(".") || rawPath.startsWith("/@") || rawPath.startsWith("/src/")) {
          return next();
        }
        const stripped = rawPath.replace(/^\/studio\//, "/").replace(/^\/|\/$/g, "");
        if (!stripped) return next();
        const slugs = new Set(loadPresetPipelines().map((p) => p.slug));
        if (slugs.has(stripped)) {
          req.url = "/index.html" + (rawQuery ? "?" + rawQuery : "");
        }
        return next();
      });
    },
    closeBundle() {
      const indexPath = resolve(outDir, "index.html");
      if (!fs.existsSync(indexPath)) return;
      const baseHtml = fs.readFileSync(indexPath, "utf8");
      const pipelines = loadPresetPipelines();

      for (const ppl of pipelines) {
        const slugDir = resolve(outDir, ppl.slug);
        fs.mkdirSync(slugDir, { recursive: true });
        fs.writeFileSync(resolve(slugDir, "index.html"), injectPplMeta(baseHtml, ppl), "utf8");
      }

      // GitHub Pages fallback for unknown / deep links
      fs.writeFileSync(resolve(outDir, "404.html"), baseHtml, "utf8");
      console.log(
        `[studio-routes] emitted ${pipelines.length} direct PPL routes under ${baseUrl}: ` +
          pipelines.map((p) => `${baseUrl}${p.slug}`).join(", ")
      );
    },
  };
}

export default defineConfig(({ command }) => ({
  root: resolve(__dirname, "web"),
  base: command === "serve" ? "/" : (process.env.STUDIO_BASE ?? "/studio/"),
  publicDir: resolve(__dirname, "web/public"),
  plugins: [studioPresetRoutesPlugin()],
  build: {
    outDir: resolve(__dirname, "dist"),
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    fs: {
      allow: [resolve(__dirname)],
    },
  },
}));
