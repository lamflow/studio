#!/usr/bin/env node
/**
 * LamFlow Studio Community Pipeline Scaffolder
 * Usage:
 *   npm run new:ppl -- <slug> [--category image|video|audio] [--browser|--runtime wasm|backend] [--with-js-kernel] [--author Name] [--github handle]
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");

function parseArgs(argv) {
  const out = {
    slug: "",
    category: "image",
    runtime: "",
    withJsKernel: false,
    author: "Community Author",
    github: "",
    pipelinesDir: path.join(rootDir, "pipelines"),
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--category" && argv[i + 1]) out.category = argv[++i];
    else if (a === "--runtime" && argv[i + 1]) out.runtime = argv[++i];
    else if (a === "--browser" || a === "--wasm") out.runtime = "wasm";
    else if (a === "--author" && argv[i + 1]) out.author = argv[++i];
    else if (a === "--github" && argv[i + 1]) out.github = argv[++i];
    else if (a === "--pipelines-dir" && argv[i + 1]) out.pipelinesDir = path.resolve(argv[++i]);
    else if (a === "--with-js-kernel" || a === "--js-kernel") out.withJsKernel = true;
    else if (!a.startsWith("--") && !out.slug) out.slug = a;
  }
  return out;
}

const args = parseArgs(process.argv.slice(2));
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

if (!args.slug || !SLUG_RE.test(args.slug)) {
  console.error(
    "Usage: npm run new:ppl -- <kebab-case-slug> [--category image|video|audio] [--browser|--runtime wasm|backend] [--with-js-kernel] [--author Name] [--github handle]"
  );
  process.exit(1);
}
if (args.category !== "image" && args.category !== "video" && args.category !== "audio") {
  console.error("--category must be image, video, or audio.");
  process.exit(1);
}
if (args.runtime && args.runtime !== "wasm" && args.runtime !== "backend") {
  console.error("--runtime must be wasm or backend.");
  process.exit(1);
}

if (args.category === "audio") {
  args.runtime = "wasm";
  args.withJsKernel = true;
} else if (args.category === "video") {
  if (!args.runtime) {
    args.runtime = args.withJsKernel ? "wasm" : "backend";
  }
  if (args.runtime === "backend" && args.withJsKernel) {
    console.error("--with-js-kernel on --category video requires browser WASM mode (omit --runtime backend or pass --browser).");
    process.exit(1);
  }
} else {
  args.runtime = args.runtime || "wasm";
}

const pipelinesDir = args.pipelinesDir;
const targetDir = path.join(pipelinesDir, args.slug);
if (fs.existsSync(targetDir)) {
  console.error("Directory already exists: " + path.relative(rootDir, targetDir));
  process.exit(1);
}

let maxOrder = 0;
if (fs.existsSync(pipelinesDir)) {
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
}

const parts = args.slug.split("-");
const titleCase = parts.map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
const pascalCase = parts.map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join("");
const jsKernelName = pascalCase + "Kernel";
const jsVideoKernelName = pascalCase + "VideoFx";
const jsAudioKernelName = pascalCase + "AudioFx";
const authorObj = { name: args.author };
if (args.github) authorObj.github = args.github;

const isAudio = args.category === "audio";
const isBrowserVideo = args.category === "video" && args.runtime === "wasm";
const isNativeVideo = args.category === "video" && args.runtime === "backend";
const graphName = "studio_" + args.slug.replace(/-/g, "_");

let manifest;
let graphYaml;
let starterKernelsMjs = null;

if (isNativeVideo) {
  manifest = {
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
    summary: "自定义本地视频处理管线，配对 lamflow studio 后即可在浏览器上传视频并查看实时进度与 Trace。",
    summaryEn:
      "Custom native video pipeline powered by lamflow studio with browser upload, SSE logs, and Chrome Trace profiling.",
    description: "编辑 graph.yaml 配置任意本机 C++/Rust 算子插件。",
    descriptionEn: "Edit graph.yaml to compose any native C++/Rust LamFlow video plugins.",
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
        { id: "decode", title: "视频解码", titleEn: "Decode", kernel: "VideoDecode", x: 204, y: 42, kind: "lamflow" },
        { id: "encode", title: "视频编码", titleEn: "Encode", kernel: "VideoEncode", x: 392, y: 42, kind: "lamflow" },
        { id: "write", title: "写出 MP4", titleEn: "Video Write", kernel: "VideoFileWrite", x: 580, y: 42, kind: "io" },
      ],
      edges: [
        { from: "read", to: "decode", port: "packet" },
        { from: "decode", to: "encode", port: "frame" },
        { from: "encode", to: "write", port: "mp4" },
      ],
    },
  };
  graphYaml = [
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
  ].join("\n");
} else if (isBrowserVideo && args.withJsKernel) {
  manifest = {
    slug: args.slug,
    order: maxOrder + 1,
    featured: false,
    author: authorObj,
    name: titleCase,
    nameEn: titleCase,
    shortName: titleCase,
    shortNameEn: titleCase,
    category: "video",
    runtimeBadge: "音画双轨 · 网页直跑",
    runtimeBadgeEn: "Video + Audio · Browser WASM",
    runtimeTone: "emerald",
    runtimes: ["wasm"],
    defaultRuntime: "wasm",
    nodeCountLabel: "2 节点音画双支路图",
    nodeCountLabelEn: "2-Node Dual A/V Graph",
    summary: "浏览器纯 WASM 音视频双分支社区管线 — 支持摄像头拍一段、本地 MP4、配音与有声 MP4 导出。",
    summaryEn:
      "Zero-server browser WASM dual-branch Video + Audio pipeline with camera+mic capture, dubbing, and MP4 export.",
    description:
      "修改 pipelines/" +
      args.slug +
      "/kernels.mjs 与 graph.yaml 定制视频帧算子（支持 {{audio_level}} 音画联动）与音频算子。",
    descriptionEn:
      "Edit pipelines/" +
      args.slug +
      "/kernels.mjs and graph.yaml to build custom browser video (with {{audio_level}} coupling) and audio DSP kernels.",
    tags: ["音视频双轨", "JS 自定义算子", "社区 PPL"],
    tagsEn: ["Video + Audio", "Custom JS Kernel", "Community"],
    defaultSample: "podcast_reel",
    supportsMaskView: false,
    supportsWebcam: false,
    accent: "#10b981",
    thumbnail: { kind: "video-av", accentA: "#10b981", accentB: "#38bdf8" },
    defaults: { intensity: 0.75, gain_db: 1.5, audio_reactive: true },
    controls: [
      { key: "intensity", type: "range", label: "画面风格强度", labelEn: "Video Intensity", min: 0.0, max: 1.0, step: 0.05 },
      {
        key: "audio_reactive",
        type: "toggle",
        label: "音画联动",
        labelEn: "Audio-Reactive",
        hint: "用音频实时能量驱动画面亮度脉动",
        hintEn: "Modulate video frame response from live audio RMS energy",
      },
      { key: "gain_db", type: "range", label: "音轨增益", labelEn: "Audio Gain", min: -12, max: 12, step: 0.5, unit: "dB" },
    ],
    dag: {
      summary: "Video → " + jsVideoKernelName + " ↘ Browser MP4 Mux ↙ " + jsAudioKernelName + " ← Audio",
      summaryEn: "Video → " + jsVideoKernelName + " ↘ Browser MP4 Mux ↙ " + jsAudioKernelName + " ← Audio",
      nodes: [
        { id: "v_in", title: "视频帧解码", titleEn: "Video Frame", kernel: "VideoCanvas", x: 16, y: 20, kind: "io" },
        { id: "video_fx", title: titleCase + " 画面", titleEn: jsVideoKernelName, kernel: jsVideoKernelName, x: 260, y: 20, kind: "js" },
        { id: "a_in", title: "音轨提取 / 配音", titleEn: "Audio Track", kernel: "WebAudioDecode", x: 16, y: 112, kind: "io" },
        { id: "audio_fx", title: titleCase + " 音频", titleEn: jsAudioKernelName, kernel: jsAudioKernelName, x: 260, y: 112, kind: "js" },
        { id: "mux", title: "有声 MP4 合成", titleEn: "MP4/WebM Mux", kernel: "MediaRecorder", x: 520, y: 66, kind: "io" },
      ],
      edges: [
        { from: "v_in", to: "video_fx", port: "rgba" },
        { from: "video_fx", to: "mux", port: "video_out" },
        { from: "a_in", to: "audio_fx", port: "audio" },
        { from: "audio_fx", to: "mux", port: "audio_out" },
      ],
    },
  };
  graphYaml = [
    "# LamFlow Studio — Browser Video + Audio Pipeline (/studio/" + args.slug + ")",
    "stats: full",
    "executors:",
    "  - { name: video_wasm, type: DelegatingExecutor }",
    "  - { name: audio_wasm, type: DelegatingExecutor }",
    "",
    "input_ports: [rgba, audio]",
    "output_ports: [video_out, audio_out]",
    "",
    "nodes:",
    "  - name: video_fx",
    "    kernel: " + jsVideoKernelName,
    "    executor: video_wasm",
    "    input_ports: [rgba]",
    "    output_ports: [video_out]",
    "    options:",
    "      intensity: {{intensity}}",
    "      audio_reactive: {{audio_reactive}}",
    "      audio_level: {{audio_level}}",
    "      frame_progress: {{frame_progress}}",
    "",
    "  - name: audio_fx",
    "    kernel: " + jsAudioKernelName,
    "    executor: audio_wasm",
    "    input_ports: [audio]",
    "    output_ports: [audio_out]",
    "    options:",
    "      gain_db: {{gain_db}}",
    "",
  ].join("\n");
  starterKernelsMjs = [
    "/**",
    " * Lazy-loaded browser Video + Audio custom LamFlow JS kernels for /studio/" + args.slug + ".",
    " * Code-split automatically by Vite and executed inside the Studio Web Worker.",
    " */",
    "export const kernels = {",
    "  " + jsVideoKernelName + "(ctx) {",
    "    const { data, width, height } = ctx.readRgba(0);",
    '    const intensity = Math.max(0, Math.min(1, ctx.optionNumber("intensity", 0.75)));',
    '    const reactive = ctx.optionBool("audio_reactive", true);',
    '    const audioLevel = Math.max(0, Math.min(1, ctx.optionNumber("audio_level", 0.35)));',
    "    const boost = reactive ? 1 + audioLevel * 0.25 * intensity : 1;",
    "    const out = new Uint8Array(data.length);",
    "    for (let i = 0; i < data.length; i += 4) {",
    "      const r = data[i];",
    "      const g = data[i + 1];",
    "      const b = data[i + 2];",
    "      const nr = r * (1 + 0.14 * intensity) * boost;",
    "      const ng = g * (1 + 0.04 * intensity) * boost;",
    "      const nb = b * (1 - 0.08 * intensity + 0.12 * audioLevel * (reactive ? 1 : 0));",
    "      out[i] = nr < 0 ? 0 : nr > 255 ? 255 : nr;",
    "      out[i + 1] = ng < 0 ? 0 : ng > 255 ? 255 : ng;",
    "      out[i + 2] = nb < 0 ? 0 : nb > 255 ? 255 : nb;",
    "      out[i + 3] = data[i + 3];",
    "    }",
    '    ctx.emitRgba(0, out, width, height, { kernel_runtime: "js" });',
    "  },",
    "",
    "  " + jsAudioKernelName + "(ctx) {",
    "    const { data, channels, samples, sampleRate } = ctx.readAudio(0);",
    '    const gainDb = ctx.optionNumber("gain_db", 1.5);',
    "    const gain = Math.pow(10, gainDb / 20);",
    "    const out = new Float32Array(data.length);",
    "    let peak = 0;",
    "    for (let i = 0; i < data.length; i++) {",
    "      const v = Math.tanh(data[i] * gain);",
    "      out[i] = v;",
    "      const a = Math.abs(v);",
    "      if (a > peak) peak = a;",
    "    }",
    "    const peakDb = 20 * Math.log10(Math.max(peak, 1e-5));",
    '    ctx.emitAudio(0, out, channels, samples, sampleRate, { kernel_runtime: "js", peak_db: Number(peakDb.toFixed(1)) });',
    "  },",
    "};",
    "",
  ].join("\n");
} else if (isBrowserVideo) {
  manifest = {
    slug: args.slug,
    order: maxOrder + 1,
    featured: false,
    author: authorObj,
    name: titleCase,
    nameEn: titleCase,
    shortName: titleCase,
    shortNameEn: titleCase,
    category: "video",
    runtimeBadge: "视频滤镜 · 网页直跑",
    runtimeBadgeEn: "Browser Video · WASM",
    runtimeTone: "emerald",
    runtimes: ["wasm"],
    defaultRuntime: "wasm",
    nodeCountLabel: "2 节点浏览器视频图",
    nodeCountLabelEn: "2-Node Browser Video Graph",
    summary: "零代码纯 YAML 浏览器视频管线 — 复用内置 Rust WASM 算子，支持摄像头拍一段、原音轨直通与 MP4 导出。",
    summaryEn:
      "Zero-code pure-YAML browser video pipeline composing built-in Rust WASM kernels with camera capture, audio passthrough, and MP4 export.",
    description: "组合 StudioAutoTone 与 StudioFilmGrade，对视频逐帧运行 Rust WASM 并保留原始音轨直通。",
    descriptionEn: "Chains StudioAutoTone and StudioFilmGrade in Rust WASM per frame with automatic audio passthrough.",
    tags: ["浏览器视频", "纯 YAML 编排", "社区 PPL"],
    tagsEn: ["Browser Video", "Pure YAML", "Community"],
    defaultSample: "podcast_reel",
    supportsMaskView: false,
    supportsWebcam: false,
    accent: "#10b981",
    thumbnail: { kind: "video-av", accentA: "#34d399", accentB: "#22d3ee" },
    defaults: { tone_strength: 0.65, grade_strength: 0.85, vibrance: 0.28 },
    controls: [
      { key: "tone_strength", type: "range", label: "自动影调", labelEn: "Auto Tone", min: 0.0, max: 1.5, step: 0.05 },
      { key: "grade_strength", type: "range", label: "电影调色", labelEn: "Film Grade", min: 0.0, max: 1.5, step: 0.05 },
      { key: "vibrance", type: "range", label: "自然饱和度", labelEn: "Vibrance", min: -0.3, max: 0.8, step: 0.05 },
    ],
    dag: {
      summary: "Video → StudioAutoTone → StudioFilmGrade → Browser MP4 Mux (Audio Passthrough)",
      summaryEn: "Video → StudioAutoTone → StudioFilmGrade → Browser MP4 Mux (Audio Passthrough)",
      nodes: [
        { id: "v_in", title: "视频帧解码", titleEn: "Video Frame", kernel: "VideoCanvas", x: 16, y: 42, kind: "io" },
        { id: "tone", title: "自动影调", titleEn: "Auto Tone", kernel: "StudioAutoTone", x: 204, y: 42, kind: "lamflow" },
        { id: "grade", title: "电影调色", titleEn: "Film Grade", kernel: "StudioFilmGrade", x: 392, y: 42, kind: "lamflow" },
        { id: "mux", title: "有声 MP4 合成", titleEn: "MP4/WebM Mux", kernel: "MediaRecorder", x: 580, y: 42, kind: "io" },
      ],
      edges: [
        { from: "v_in", to: "tone", port: "rgba" },
        { from: "tone", to: "grade", port: "toned" },
        { from: "grade", to: "mux", port: "out" },
      ],
    },
  };
  graphYaml = [
    "# LamFlow Studio — Pure-Rust Browser Video Pipeline (/studio/" + args.slug + ")",
    "# Audio track passes through untouched; add an audio branch to process audio in WASM too.",
    "stats: full",
    "executors:",
    "  - { name: video_wasm, type: DelegatingExecutor }",
    "",
    "input_ports: [rgba]",
    "output_ports: [out]",
    "",
    "nodes:",
    "  - name: tone",
    "    kernel: StudioAutoTone",
    "    executor: video_wasm",
    "    input_ports: [rgba]",
    "    output_ports: [toned]",
    "    options:",
    "      strength: {{tone_strength}}",
    "      vibrance: {{vibrance}}",
    "",
    "  - name: grade",
    "    kernel: StudioFilmGrade",
    "    executor: video_wasm",
    "    input_ports: [toned]",
    "    output_ports: [out]",
    "    options:",
    "      strength: {{grade_strength}}",
    "      vibrance: {{vibrance}}",
    "",
  ].join("\n");
} else if (isAudio) {
  manifest = {
    slug: args.slug,
    order: maxOrder + 1,
    featured: false,
    author: authorObj,
    name: titleCase,
    nameEn: titleCase,
    shortName: titleCase,
    shortNameEn: titleCase,
    category: "audio",
    runtimeBadge: "实时音频流 · 网页直跑",
    runtimeBadgeEn: "Streaming Audio · WASM",
    runtimeTone: "cyan",
    runtimes: ["wasm"],
    defaultRuntime: "wasm",
    nodeCountLabel: "1 节点实时音频图",
    nodeCountLabelEn: "1-Node Streaming Audio Graph",
    summary: "社区自定义浏览器实时音频管线 — 支持麦克风录音、AudioWorklet 实时流与 WAV 导出。",
    summaryEn:
      "Community streaming browser audio pipeline supporting mic recording, real-time AudioWorklet streaming, and WAV export.",
    description: "修改 pipelines/" + args.slug + "/kernels.mjs 与 graph.yaml 编写流式音频 DSP 算子。",
    descriptionEn: "Edit pipelines/" + args.slug + "/kernels.mjs and graph.yaml to implement custom streaming audio DSP.",
    tags: ["实时音频", "JS 自定义算子", "社区 PPL"],
    tagsEn: ["Live Audio", "Custom JS Kernel", "Community"],
    defaultSample: "voice_demo",
    supportsMaskView: false,
    supportsWebcam: false,
    accent: "#06b6d4",
    thumbnail: { kind: "audio", accentA: "#06b6d4", accentB: "#818cf8" },
    defaults: { drive: 0.35, output_gain_db: 0.0 },
    controls: [
      { key: "drive", type: "range", label: "温暖激励", labelEn: "Warmth Drive", min: 0.0, max: 1.0, step: 0.05 },
      { key: "output_gain_db", type: "range", label: "输出增益", labelEn: "Output Gain", min: -12, max: 12, step: 0.5, unit: "dB" },
    ],
    dag: {
      summary: "Audio In → " + jsKernelName + " (JS DSP) → Audio Out",
      summaryEn: "Audio In → " + jsKernelName + " (JS DSP) → Audio Out",
      nodes: [
        { id: "in", title: "音频输入", titleEn: "Audio In", kernel: "audio", x: 16, y: 42, kind: "io" },
        { id: "fx", title: titleCase, titleEn: titleCase, kernel: jsKernelName, x: 260, y: 42, kind: "js" },
        { id: "out", title: "音频输出", titleEn: "Audio Out", kernel: "out", x: 504, y: 42, kind: "io" },
      ],
      edges: [
        { from: "in", to: "fx", port: "audio" },
        { from: "fx", to: "out", port: "out" },
      ],
    },
  };
  graphYaml = [
    "# LamFlow Studio — Streaming Audio Pipeline (/studio/" + args.slug + ")",
    "stats: full",
    "executors:",
    "  - { name: web, type: DelegatingExecutor }",
    "input_ports: [audio]",
    "output_ports: [out]",
    "",
    "nodes:",
    "  - name: fx",
    "    kernel: " + jsKernelName,
    "    executor: web",
    "    input_ports: [audio]",
    "    output_ports: [out]",
    "    options:",
    "      drive: {{drive}}",
    "      output_gain_db: {{output_gain_db}}",
    "",
  ].join("\n");
  starterKernelsMjs = [
    "/**",
    " * Lazy-loaded streaming audio DSP kernel for /studio/" + args.slug + ".",
    " * Uses create() so per-node filter state persists across real-time AudioWorklet chunks.",
    " */",
    "export const kernels = {",
    "  " + jsKernelName + ": {",
    "    create() {",
    "      let lp = 0;",
    "      return {",
    "        process(ctx) {",
    "          const { data, channels, samples, sampleRate } = ctx.readAudio(0);",
    '          const drive = Math.max(0, Math.min(1, ctx.optionNumber("drive", 0.35)));',
    '          const gainDb = ctx.optionNumber("output_gain_db", 0.0);',
    "          const gain = Math.pow(10, gainDb / 20);",
    "          const out = new Float32Array(data.length);",
    "          const pre = 1 + drive * 2.5;",
    "          for (let i = 0; i < data.length; i++) {",
    "            const x = data[i];",
    "            lp = lp * 0.85 + x * 0.15;",
    "            const shaped = Math.tanh((x + lp * drive * 0.35) * pre) / Math.tanh(pre);",
    "            out[i] = Math.max(-0.98, Math.min(0.98, shaped * gain));",
    "          }",
    '          ctx.emitAudio(0, out, channels, samples, sampleRate, { kernel_runtime: "js" });',
    "        },",
    "      };",
    "    },",
    "  },",
    "};",
    "",
  ].join("\n");
} else if (args.withJsKernel) {
  manifest = {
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
      "Community pipeline with a lazy-loaded JS custom kernel (kernels.mjs) running natively inside lamflow::Graph.",
    description: "修改 pipelines/" + args.slug + "/kernels.mjs 与 graph.yaml 实现你的专属像素算子。",
    descriptionEn: "Edit pipelines/" + args.slug + "/kernels.mjs and graph.yaml to build your custom image kernel.",
    tags: ["JS 自定义算子", "社区 PPL"],
    tagsEn: ["Custom JS Kernel", "Community"],
    defaultSample: "portrait",
    supportsMaskView: false,
    supportsWebcam: false,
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
        { id: "smooth", title: "保边平滑", titleEn: "Edge Smooth", kernel: "StudioEdgeSmooth", x: 204, y: 42, kind: "lamflow" },
        { id: "custom", title: titleCase, titleEn: titleCase, kernel: jsKernelName, x: 392, y: 42, kind: "js" },
        { id: "out", title: "输出预览", titleEn: "RGBA Out", kernel: "out", x: 580, y: 42, kind: "io" },
      ],
      edges: [
        { from: "in", to: "smooth", port: "rgba" },
        { from: "smooth", to: "custom", port: "smoothed" },
        { from: "custom", to: "out", port: "out" },
      ],
    },
  };
  graphYaml = [
    "# LamFlow Studio — " + titleCase + " (/studio/" + args.slug + ")",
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
  ].join("\n");
  starterKernelsMjs = [
    "/**",
    " * Lazy-loaded custom LamFlow JS kernel for /studio/" + args.slug + ".",
    " * Code-split automatically by Vite and registered into `lamflow::Graph` inside the Web Worker.",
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
} else {
  manifest = {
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
    summary: "社区自定义图像滤镜管线 — 组合 LamFlow 算子，在浏览器本地零延迟实时运行。",
    summaryEn: "Community image pipeline — composes built-in LamFlow kernels running locally in the browser.",
    description: "基于 StudioFilmGrade 与 StudioDetailEnhance 的 starter 模板，可直接修改 graph.yaml 组合任意算子。",
    descriptionEn:
      "Starter template combining StudioFilmGrade and StudioDetailEnhance. Customize graph.yaml to chain any Studio kernels.",
    tags: ["社区 PPL", "图像滤镜"],
    tagsEn: ["Community", "Filter"],
    defaultSample: "portrait",
    supportsMaskView: false,
    supportsWebcam: false,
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
        { id: "grade", title: "电影调色", titleEn: "Film Grade", kernel: "StudioFilmGrade", x: 204, y: 42, kind: "lamflow" },
        { id: "detail", title: "细节增强", titleEn: "Detail Enhance", kernel: "StudioDetailEnhance", x: 392, y: 42, kind: "lamflow" },
        { id: "out", title: "输出预览", titleEn: "RGBA Out", kernel: "out", x: 580, y: 42, kind: "io" },
      ],
      edges: [
        { from: "in", to: "grade", port: "rgba" },
        { from: "grade", to: "detail", port: "graded" },
        { from: "detail", to: "out", port: "out" },
      ],
    },
  };
  graphYaml = [
    "# LamFlow Studio — " + titleCase + " (/studio/" + args.slug + ")",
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
}

fs.mkdirSync(targetDir, { recursive: true });
fs.writeFileSync(path.join(targetDir, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
fs.writeFileSync(path.join(targetDir, "graph.yaml"), graphYaml);
if (starterKernelsMjs) {
  fs.writeFileSync(path.join(targetDir, "kernels.mjs"), starterKernelsMjs);
}
const relTarget = path.relative(rootDir, targetDir) || targetDir;
console.log("Scaffolded new pipeline at " + relTarget + "/ (" + args.category + " · " + args.runtime + ")");
if (starterKernelsMjs) {
  console.log("  Created custom JS kernel starter: " + relTarget + "/kernels.mjs");
}
console.log("Next steps:");
console.log("  1. Customize " + relTarget + "/manifest.json and graph.yaml" + (starterKernelsMjs ? " and kernels.mjs" : ""));
console.log("  2. Validate: npm run validate:ppls");
console.log("  3. Preview:  npm run dev  -> http://localhost:5173/" + args.slug);
