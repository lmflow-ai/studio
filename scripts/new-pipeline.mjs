#!/usr/bin/env node
/**
 * LMFlow Studio Community Pipeline Scaffolder
 * Usage: npm run new:ppl -- <slug> [--category image|video] [--author Name] [--github handle]
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const pipelinesDir = path.join(rootDir, "pipelines");

function parseArgs(argv) {
  const out = { slug: "", category: "image", author: "Community Author", github: "" };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--category" && argv[i + 1]) out.category = argv[++i];
    else if (a === "--author" && argv[i + 1]) out.author = argv[++i];
    else if (a === "--github" && argv[i + 1]) out.github = argv[++i];
    else if (!a.startsWith("--") && !out.slug) out.slug = a;
  }
  return out;
}

const args = parseArgs(process.argv.slice(2));
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

if (!args.slug || !SLUG_RE.test(args.slug)) {
  console.error("Usage: npm run new:ppl -- <kebab-case-slug> [--category image|video] [--author Name] [--github handle]");
  process.exit(1);
}
if (args.category !== "image" && args.category !== "video") {
  console.error("--category must be image or video.");
  process.exit(1);
}

const targetDir = path.join(pipelinesDir, args.slug);
if (fs.existsSync(targetDir)) {
  console.error("Directory already exists: pipelines/" + args.slug);
  process.exit(1);
}

let maxOrder = 0;
for (const d of fs.readdirSync(pipelinesDir, { withFileTypes: true })) {
  if (!d.isDirectory()) continue;
  const mp = path.join(pipelinesDir, d.name, "manifest.json");
  if (fs.existsSync(mp)) {
    try {
      const m = JSON.parse(fs.readFileSync(mp, "utf8"));
      if (typeof m.order === "number" && m.order > maxOrder) maxOrder = m.order;
    } catch {}
  }
}

const titleCase = args.slug.split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
const authorObj = { name: args.author };
if (args.github) authorObj.github = args.github;
const isVideo = args.category === "video";
const graphName = "studio_" + args.slug.replace(/-/g, "_");

const manifest = isVideo
  ? {
      slug: args.slug,
      order: maxOrder + 1,
      featured: false,
      author: authorObj,
      name: titleCase,
      nameEn: titleCase,
      shortName: titleCase,
      shortNameEn: titleCase,
      category: "video",
      runtimeBadge: "本机引擎",
      runtimeBadgeEn: "Native Engine",
      runtimeTone: "emerald",
      runtimes: ["backend"],
      defaultRuntime: "backend",
      nodeCountLabel: "4 节点视频管线",
      nodeCountLabelEn: "4-Node Video Graph",
      summary: "自定义本地视频处理管线，配对 lmflow studio 后即可在浏览器上传视频并查看实时进度与 Trace。",
      summaryEn: "Custom native video pipeline powered by lmflow studio with browser upload, SSE logs, and Chrome Trace profiling.",
      description: "编辑 graph.yaml 配置任意本机 C++/Rust 算子插件。",
      descriptionEn: "Edit graph.yaml to compose any native C++/Rust LMFlow video plugins.",
      tags: ["视频管线", "社区 PPL"],
      tagsEn: ["Video", "Community"],
      accent: "#10b981",
      thumbnail: { kind: "video-transcode", accentA: "#10b981", accentB: "#22d3ee" },
      defaults: { input_format: "h264", output_format: "h264" },
      controls: [
        {
          key: "output_format",
          type: "chips",
          label: "输出编码",
          labelEn: "Output Codec",
          options: [
            { value: "h264", label: "H.264" },
            { value: "h265", label: "H.265" },
          ],
        },
      ],
      dag: {
        summary: "VideoFileRead → VideoDecode → VideoEncode → VideoFileWrite",
        summaryEn: "VideoFileRead → VideoDecode → VideoEncode → VideoFileWrite",
        nodes: [
          { id: "read", title: "读取视频", titleEn: "Video Read", kernel: "VideoFileRead", x: 16, y: 42, kind: "io" },
          { id: "decode", title: "视频解码", titleEn: "Decode", kernel: "VideoDecode", x: 204, y: 42, kind: "lmflow" },
          { id: "encode", title: "视频编码", titleEn: "Encode", kernel: "VideoEncode", x: 392, y: 42, kind: "lmflow" },
          { id: "write", title: "写出 MP4", titleEn: "Video Write", kernel: "VideoFileWrite", x: 580, y: 42, kind: "io" },
        ],
        edges: [
          { from: "read", to: "decode", port: "packet" },
          { from: "decode", to: "encode", port: "frame" },
          { from: "encode", to: "write", port: "mp4" },
        ],
      },
    }
  : {
      slug: args.slug,
      order: maxOrder + 1,
      featured: false,
      author: authorObj,
      name: titleCase,
      nameEn: titleCase,
      shortName: titleCase,
      shortNameEn: titleCase,
      category: "image",
      runtimeBadge: "在线直跑",
      runtimeBadgeEn: "Browser Live",
      runtimeTone: "indigo",
      runtimes: ["wasm", "backend"],
      defaultRuntime: "wasm",
      nodeCountLabel: "2 节点纯图管线",
      nodeCountLabelEn: "2-Node Pure Graph",
      summary: "社区自定义图像滤镜管线 — 组合 LMFlow 算子，在浏览器本地零延迟实时运行。",
      summaryEn: "Community image pipeline — composes built-in LMFlow kernels running locally in the browser.",
      description: "基于 StudioFilmGrade 与 StudioDetailEnhance 的 starter 模板，可直接修改 graph.yaml 组合任意算子。",
      descriptionEn: "Starter template combining StudioFilmGrade and StudioDetailEnhance. Customize graph.yaml to chain any Studio kernels.",
      tags: ["社区 PPL", "图像滤镜"],
      tagsEn: ["Community", "Filter"],
      defaultSample: "portrait",
      supportsMaskView: false,
      supportsWebcam: true,
      accent: "#6366f1",
      thumbnail: { kind: "cartoon", accentA: "#6366f1", accentB: "#22d3ee" },
      defaults: { warmth: 1.0, saturation: 1.25, detail_amount: 0.45 },
      controls: [
        { key: "warmth", type: "range", label: "色温暖度", labelEn: "Warmth", min: 0.0, max: 1.8, step: 0.05 },
        { key: "saturation", type: "range", label: "色彩饱和度", labelEn: "Saturation", min: 0.4, max: 1.8, step: 0.05 },
        { key: "detail_amount", type: "range", label: "细节锐化", labelEn: "Detail Sharpen", min: 0.0, max: 1.2, step: 0.05 },
      ],
      dag: {
        summary: "Image In → StudioFilmGrade → StudioDetailEnhance → Out",
        summaryEn: "Image In → StudioFilmGrade → StudioDetailEnhance → Out",
        nodes: [
          { id: "in", title: "输入图像", titleEn: "Image In", kernel: "rgba", x: 16, y: 42, kind: "io" },
          { id: "grade", title: "电影调色", titleEn: "Film Grade", kernel: "StudioFilmGrade", x: 204, y: 42, kind: "lmflow" },
          { id: "detail", title: "细节增强", titleEn: "Detail Enhance", kernel: "StudioDetailEnhance", x: 392, y: 42, kind: "lmflow" },
          { id: "out", title: "输出预览", titleEn: "RGBA Out", kernel: "out", x: 580, y: 42, kind: "io" },
        ],
        edges: [
          { from: "in", to: "grade", port: "rgba" },
          { from: "grade", to: "detail", port: "graded" },
          { from: "detail", to: "out", port: "out" },
        ],
      },
    };

const graphYaml = isVideo
  ? [
      "name: " + graphName,
      "stats: full",
      "executors:",
      "  - name: default",
      "    type: thread_pool",
      "    num_threads: 4",
      "",
      "nodes:",
      "  - name: read",
      "    kernel: VideoFileRead",
      "    options:",
      "      path: \"${input}\"",
      "      format: \"{{input_format}}\"",
      "    outputs: [packet]",
      "",
      "  - name: decode",
      "    kernel: VideoDecode",
      "    options:",
      "      format: \"{{input_format}}\"",
      "    inputs: [read.packet]",
      "    outputs: [frame]",
      "",
      "  - name: encode",
      "    kernel: VideoEncode",
      "    options:",
      "      format: \"{{output_format}}\"",
      "    inputs: [decode.frame]",
      "    outputs: [mp4]",
      "",
      "  - name: write",
      "    kernel: VideoFileWrite",
      "    options:",
      "      path: \"${output}\"",
      "    inputs: [encode.mp4]",
      "",
    ].join("\n")
  : [
      "name: " + graphName,
      "stats: full",
      "executors:",
      "  - name: default",
      "    type: single_thread",
      "",
      "input_ports:",
      "  - name: rgba",
      "    target: grade.in",
      "",
      "output_ports:",
      "  - name: out",
      "    source: detail.out",
      "",
      "nodes:",
      "  - name: grade",
      "    kernel: StudioFilmGrade",
      "    options:",
      "      warmth: {{warmth}}",
      "      saturation: {{saturation}}",
      "      vignette: 0.12",
      "    outputs: [out]",
      "",
      "  - name: detail",
      "    kernel: StudioDetailEnhance",
      "    options:",
      "      amount: {{detail_amount}}",
      "      radius: 1",
      "    inputs: [grade.out]",
      "    outputs: [out]",
      "",
    ].join("\n");

fs.mkdirSync(targetDir, { recursive: true });
fs.writeFileSync(path.join(targetDir, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
fs.writeFileSync(path.join(targetDir, "graph.yaml"), graphYaml);
console.log("Scaffolded new pipeline at pipelines/" + args.slug + "/");
