#!/usr/bin/env node
/**
 * LMFlow Studio Community Pipeline Scaffolder
 * Usage:
 *   npm run new:ppl -- <slug> [--category image|video|audio] [--with-js-kernel] [--author Name] [--github handle]
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const pipelinesDir = path.join(rootDir, "pipelines");

function parseArgs(argv) {
  const out = {
    slug: "",
    category: "image",
    withJsKernel: false,
    author: "Community Author",
    github: "",
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--category" && argv[i + 1]) out.category = argv[++i];
    else if (a === "--author" && argv[i + 1]) out.author = argv[++i];
    else if (a === "--github" && argv[i + 1]) out.github = argv[++i];
    else if (a === "--with-js-kernel" || a === "--js-kernel") out.withJsKernel = true;
    else if (!a.startsWith("--") && !out.slug) out.slug = a;
  }
  return out;
}

const args = parseArgs(process.argv.slice(2));
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

if (!args.slug || !SLUG_RE.test(args.slug)) {
  console.error(
    "Usage: npm run new:ppl -- <kebab-case-slug> [--category image|video|audio] [--with-js-kernel] [--author Name] [--github handle]"
  );
  process.exit(1);
}
if (args.category !== "image" && args.category !== "video" && args.category !== "audio") {
  console.error("--category must be image, video, or audio.");
  process.exit(1);
}
if (args.category === "video" && args.withJsKernel) {
  console.error("--with-js-kernel is only supported for browser image or audio pipelines.");
  process.exit(1);
}
if (args.category === "audio") {
  args.withJsKernel = true;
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

const parts = args.slug.split("-");
const titleCase = parts.map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
const pascalCase = parts.map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join("");
const jsKernelName = pascalCase + "Kernel";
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
      summaryEn:
        "Custom native video pipeline powered by lmflow studio with browser upload, SSE logs, and Chrome Trace profiling.",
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
  : args.withJsKernel
  ? {
      slug: args.slug,
      order: maxOrder + 1,
      featured: false,
      author: authorObj,
      name: titleCase,
      nameEn: titleCase,
      shortName: titleCase,
      shortNameEn: titleCase,
      category: "image",
      runtimeBadge: "Rust + JS 混编",
      runtimeBadgeEn: "Rust + JS Hybrid",
      runtimeTone: "amber",
      runtimes: ["wasm", "backend"],
      defaultRuntime: "wasm",
      nodeCountLabel: "2 节点混编管线",
      nodeCountLabelEn: "2-Node Hybrid Graph",
      summary: "社区自定义 JS 算子管线 — 按需懒加载 kernels.mjs，与内置 Rust WASM 算子原生混跑。",
      summaryEn:
        "Community pipeline with a lazy-loaded JS custom kernel (kernels.mjs) running natively inside lmflow::Graph.",
      description: "修改 pipelines/" + args.slug + "/kernels.mjs 与 graph.yaml 实现你的专属像素算子。",
      descriptionEn: "Edit pipelines/" + args.slug + "/kernels.mjs and graph.yaml to build your custom image kernel.",
      tags: ["JS 自定义算子", "社区 PPL"],
      tagsEn: ["Custom JS Kernel", "Community"],
      defaultSample: "portrait",
      supportsMaskView: false,
      supportsWebcam: true,
      accent: "#f59e0b",
      thumbnail: { kind: "cartoon", accentA: "#f59e0b", accentB: "#ec4899" },
      defaults: { intensity: 0.75, warmth: 0.25 },
      controls: [
        { key: "intensity", type: "range", label: "效果强度", labelEn: "Intensity", min: 0.0, max: 1.0, step: 0.05 },
        { key: "warmth", type: "range", label: "暖色偏移", labelEn: "Warmth", min: -0.5, max: 0.5, step: 0.05 },
      ],
      dag: {
        summary: "Image In → StudioEdgeSmooth (Rust) → " + jsKernelName + " (JS) → Out",
        summaryEn: "Image In → StudioEdgeSmooth (Rust) → " + jsKernelName + " (JS) → Out",
        nodes: [
          { id: "in", title: "输入图像", titleEn: "Image In", kernel: "rgba", x: 16, y: 42, kind: "io" },
          { id: "smooth", title: "保边平滑", titleEn: "Edge Smooth", kernel: "StudioEdgeSmooth", x: 204, y: 42, kind: "lmflow" },
          { id: "custom", title: titleCase, titleEn: titleCase, kernel: jsKernelName, x: 392, y: 42, kind: "js" },
          { id: "out", title: "输出预览", titleEn: "RGBA Out", kernel: "out", x: 580, y: 42, kind: "io" },
        ],
        edges: [
          { from: "in", to: "smooth", port: "rgba" },
          { from: "smooth", to: "custom", port: "smoothed" },
          { from: "custom", to: "out", port: "out" },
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
      descriptionEn:
        "Starter template combining StudioFilmGrade and StudioDetailEnhance. Customize graph.yaml to chain any Studio kernels.",
      tags: ["社区 PPL", "图像滤镜"],
      tagsEn: ["Community", "Filter"],
      defaultSample: "portrait",
      supportsMaskView: false,
      supportsWebcam: true,
      accent: "#6366f1",
      thumbnail: { kind: "cartoon", accentA: "#6366f1", accentB: "#22d3ee" },
      defaults: { strength: 0.85, vibrance: 0.25, sharpness: 0.45 },
      controls: [
        { key: "strength", type: "range", label: "调色强度", labelEn: "Grade Strength", min: 0.0, max: 1.5, step: 0.05 },
        { key: "vibrance", type: "range", label: "自然饱和度", labelEn: "Vibrance", min: -0.3, max: 0.8, step: 0.05 },
        { key: "sharpness", type: "range", label: "细节锐化", labelEn: "Detail Sharpen", min: 0.0, max: 1.2, step: 0.05 },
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
      '      path: "${input}"',
      '      format: "{{input_format}}"',
      "    outputs: [packet]",
      "",
      "  - name: decode",
      "    kernel: VideoDecode",
      "    options:",
      '      format: "{{input_format}}"',
      "    inputs: [read.packet]",
      "    outputs: [frame]",
      "",
      "  - name: encode",
      "    kernel: VideoEncode",
      "    options:",
      '      format: "{{output_format}}"',
      "    inputs: [decode.frame]",
      "    outputs: [mp4]",
      "",
      "  - name: write",
      "    kernel: VideoFileWrite",
      "    options:",
      '      path: "${output}"',
      "    inputs: [encode.mp4]",
      "",
    ].join("\n")
  : args.withJsKernel
  ? [
      "# LMFlow Studio — " + titleCase + " (/studio/" + args.slug + ")",
      "stats: full",
      "executors:",
      "  - { name: web, type: DelegatingExecutor }",
      "input_ports: [rgba]",
      "output_ports: [out]",
      "",
      "nodes:",
      "  - name: smooth",
      "    kernel: StudioEdgeSmooth",
      "    executor: web",
      "    input_ports: [rgba]",
      "    output_ports: [smoothed]",
      "    options:",
      "      radius: 2",
      "      sigma_color: 22",
      "      passes: 1",
      "",
      "  - name: custom",
      "    kernel: " + jsKernelName,
      "    executor: web",
      "    input_ports: [smoothed]",
      "    output_ports: [out]",
      "    options:",
      "      intensity: {{intensity}}",
      "      warmth: {{warmth}}",
      "",
    ].join("\n")
  : [
      "# LMFlow Studio — " + titleCase + " (/studio/" + args.slug + ")",
      "stats: full",
      "executors:",
      "  - { name: web, type: DelegatingExecutor }",
      "input_ports: [rgba]",
      "output_ports: [out]",
      "",
      "nodes:",
      "  - name: grade",
      "    kernel: StudioFilmGrade",
      "    executor: web",
      "    input_ports: [rgba]",
      "    output_ports: [graded]",
      "    options:",
      "      strength: {{strength}}",
      "      vibrance: {{vibrance}}",
      "",
      "  - name: detail",
      "    kernel: StudioDetailEnhance",
      "    executor: web",
      "    input_ports: [graded]",
      "    output_ports: [out]",
      "    options:",
      "      sharpness: {{sharpness}}",
      "",
    ].join("\n");

const starterKernelsMjs = [
  "/**",
  " * Lazy-loaded custom LMFlow JS kernel for /studio/" + args.slug + ".",
  " * Code-split automatically by Vite and registered into `lmflow::Graph` inside the Web Worker.",
  " */",
  "export const kernels = {",
  "  " + jsKernelName + "(ctx) {",
  "    const { data, width, height } = ctx.readRgba(0);",
  '    const intensity = Math.max(0, Math.min(1, ctx.optionNumber("intensity", 0.75)));',
  '    const warmth = Math.max(-0.5, Math.min(0.5, ctx.optionNumber("warmth", 0.25)));',
  "    const out = new Uint8Array(data.length);",
  "",
  "    for (let i = 0; i < data.length; i += 4) {",
  "      const r = data[i];",
  "      const g = data[i + 1];",
  "      const b = data[i + 2];",
  "      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;",
  "      const nr = Math.min(255, Math.max(0, r * (1 - intensity * 0.25) + luma * intensity * 0.25 + warmth * 60));",
  "      const ng = Math.min(255, Math.max(0, g + warmth * 18));",
  "      const nb = Math.min(255, Math.max(0, b - warmth * 48));",
  "      out[i] = nr;",
  "      out[i + 1] = ng;",
  "      out[i + 2] = nb;",
  "      out[i + 3] = data[i + 3];",
  "    }",
  "",
  '    ctx.emitRgba(0, out, width, height, { kernel_runtime: "js" });',
  "  },",
  "};",
  "",
].join("\n");

fs.mkdirSync(targetDir, { recursive: true });
fs.writeFileSync(path.join(targetDir, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
fs.writeFileSync(path.join(targetDir, "graph.yaml"), graphYaml);
if (args.withJsKernel) {
  fs.writeFileSync(path.join(targetDir, "kernels.mjs"), starterKernelsMjs);
}
console.log("Scaffolded new pipeline at pipelines/" + args.slug + "/");
if (args.withJsKernel) {
  console.log("  Created custom JS kernel starter: pipelines/" + args.slug + "/kernels.mjs (" + jsKernelName + ")");
}
console.log("Next steps:");
console.log("  1. Customize pipelines/" + args.slug + "/manifest.json and graph.yaml" + (args.withJsKernel ? " and kernels.mjs" : ""));
console.log("  2. Validate: npm run validate:ppls");
console.log("  3. Preview:  npm run dev  -> http://localhost:5173/" + args.slug);
