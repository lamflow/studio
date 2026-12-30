# Contributing a Pipeline to LamFlow Studio

Welcome! LamFlow Studio is designed so anyone can contribute a new shareable dataflow pipeline in **under 3 minutes** under `pipelines/<slug>/`.

Once merged, GitHub Actions automatically builds and publishes your pipeline as a first-class route at:

```text
https://lamflow.github.io/studio/<your-slug>
```

---

## Choose How Your Pipeline Runs Kernels (3 Tiers)

| Tier | When to Use | Files in `pipelines/<slug>/` | Bundle / Build Impact |
| --- | --- | --- | --- |
| **1. Pure YAML Composition** | Composing the 25 built-in Rust WASM / WebGPU / ONNX kernels | `manifest.json`, `graph.yaml` | 0 extra bytes, no Rust needed |
| **2. Per-Pipeline Lazy JS Kernel** *(Recommended for custom filters)* | Writing your own pixel/dataflow kernel in pure JS/TS | `manifest.json`, `graph.yaml`, **`kernels.mjs`** | Auto code-split by Vite — **0 KB** loaded on other pages; runs natively inside `lamflow::Graph`! |
| **3. Core Rust Kernel / Native Plugin** | Heavy multi-pipeline compute or native C++/FFmpeg/CUDA video ops | Rust kernel in `crates/studio-wasm/src/` (shared) or local `lamflow studio` plugin (external) | Shared WASM binary or zero-footprint native CLI |

---

## Quick Start (3 Steps)

### 1. Scaffold a new pipeline

```bash
# Option A: Pure YAML image pipeline (composes built-in Rust kernels)
npm run new:ppl -- cyberpunk-ink --author "Your Name" --github your-handle

# Option B: Hybrid image pipeline with your own lazy-loaded JS kernel (kernels.mjs)
npm run new:ppl -- my-effect --with-js-kernel --author "Your Name" --github your-handle

# Option C: Browser video pipeline (pure Rust WASM, audio passthrough, camera capture + MP4 export)
npm run new:ppl -- video-retro --category video --browser --author "Your Name" --github your-handle

# Option D: Browser dual-branch Video + Audio pipeline (custom JS video + audio kernels + MP4 export)
npm run new:ppl -- video-dub-fx --category video --with-js-kernel --author "Your Name" --github your-handle

# Option E: Streaming browser audio pipeline (mic recording + real-time AudioWorklet + WAV export)
npm run new:ppl -- audio-warmth --category audio --author "Your Name" --github your-handle

# Option F: Native video pipeline (runs via local `lamflow studio` CLI)
npm run new:ppl -- video-lut --category video --author "Your Name" --github your-handle
```

> **Browser Video & Audio Stages (Zero Frontend Code Needed)**:
> - Any `category: "video"` pipeline with `defaultRuntime: "wasm"` automatically reuses the browser A/V workbench (camera+mic clip capture, local video/audio upload, mic dubbing, synced playback, YAML Playground, and MP4/WebM export).
> - Declare `input_ports: [rgba]` for video-only WASM processing (original audio passes through automatically), or `input_ports: [rgba, audio]` + `output_ports: [video_out, audio_out]` for dual-branch Video + Audio WASM execution. Video nodes may bind `{{audio_level}}` (live RMS energy in `[0, 1]`) and `{{frame_progress}}` (timeline position in `[0, 1]`).
> - Any `category: "audio"` pipeline with `defaultRuntime: "wasm"` automatically reuses the browser Audio workbench (mic recording, real-time AudioWorklet streaming, waveform A/B, and WAV export).

This creates:
- `pipelines/<slug>/manifest.json` — Bilingual title/description, author attribution, UI controls, defaults, and DAG layout
- `pipelines/<slug>/graph.yaml` — Real LamFlow Graph YAML with `{{param}}` bindings
- `pipelines/<slug>/kernels.mjs` *(when `--with-js-kernel` is passed)* — Custom JS kernels lazy-loaded only when `/studio/<slug>` runs

### 2. Write your `graph.yaml` (and optional `kernels.mjs`)

#### Built-in Rust WASM kernels in `crates/studio-wasm`
- **Pixelate & Retro**: `StudioDownsample`, `StudioPaletteQuantize`, `StudioNearestUpscale`
- **Cartoonize & Stylize**: `StudioEdgeSmooth`, `StudioCelPosterize`, `StudioRgbaToGray`, `StudioEdgeInk`, `StudioCartoonMerge`
- **Color, Route & Feedback**: `StudioImageAnalyze`, `StudioLowLightBoost`, `StudioAutoTone`, `StudioFilmGrade`, `StudioRouteJoin`, `StudioFeedbackEcho`
- **Enhancement**: `StudioDetailEnhance`
- **Matting / Depth / SR**: `StudioGuidedRefine`, `StudioMatteCompose`, `StudioBgImageCompose`, `StudioSilhouetteCompose`, `StudioDepthBokeh`

#### Writing a custom JS kernel in `pipelines/<slug>/kernels.mjs`

See `pipelines/risograph-duotone/kernels.mjs` for a complete real-world hybrid example (`StudioEdgeSmooth` in Rust -> `RisographDuotone` in JS).

```js
export const kernels = {
  // Export a plain function (stateless), an ES6 class with process(ctx) (stateful),
  // { initialize?(ctx), process(ctx), shutdown?(ctx) }, or { create() { ... } }.
  MyCustomFilter(ctx) {
    const { data, width, height, meta } = ctx.readRgba(0);
    const amount = ctx.optionNumber("amount", 0.5);
    const out = new Uint8Array(data.length);
    // ... pure pixel compute (no DOM / fetch / eval) ...
    ctx.emitRgba(0, out, width, height, { kernel_runtime: "js" });
  },
};
```

`StudioJsContext` methods available inside callbacks:
- `ctx.readRgba(portIdx = 0)` / `ctx.readGray(portIdx = 0)` -> `{ data: Uint8Array, width, height, timestamp, meta }`
- `ctx.emitRgba(outIdx, data, width, height, meta?)` / `ctx.emitGray(outIdx, data, width, height, meta?)`
- `ctx.forward(inIdx, outIdx)`
- `ctx.options()` / `ctx.optionNumber(key, def)` / `ctx.optionString(key, def)` / `ctx.optionBool(key, def)` / `ctx.hasOption(key)`
- `ctx.nodeName()`, `ctx.kernelName()`, `ctx.numInputs()`, `ctx.numOutputs()`, `ctx.timestamp()`, `ctx.setError(msg)`

> **Execution & admission policy (not a security sandbox)**:
> - **A Web Worker is execution isolation, not a security boundary.** `kernels.mjs` runs inside the Studio Web Worker for off-main-thread compute and DOM isolation—it does **not** establish a security sandbox and does not inherently block network requests (e.g., `fetch`, `WebSocket`) or other origin-scoped Web Worker APIs.
> - **Static AST validation is an admission policy, not a runtime sandbox.** `npm run validate:ppls` inspects `kernels.mjs` exclusively via static ESTree AST analysis (so untrusted PR code is never imported or executed in CI), rejecting imports, top-level side effects, prototype-chain escapes, and disallowed globals, and verifying no kernel name shadows a built-in Rust kernel or another pipeline's JS kernel. Static AST checks enforce contribution rules rather than runtime confinement.
> - **Do not treat the Studio Web Worker as an environment that can safely execute arbitrary untrusted JS.** Every `kernels.mjs` contribution requires human maintainer code review before merge, and merged kernels execute as trusted first-party code under the Studio origin.

### 3. Validate and preview locally

```bash
# Validate manifest schema, DAG references, placeholders, kernels.mjs exports & safety
npm run validate:ppls

# Start Vite dev server and test at http://localhost:5173/<your-slug>
npm run dev

# Full production check (Rust tests + WASM + Vite multi-route build)
cargo test && npm run build:full
```

---

## Pull Request Checklist

Every PR automatically runs `.github/workflows/validate-pr.yml`, which verifies:
- [ ] `npm run validate:ppls` and `npm run test:validate` pass with zero errors (against `schemas/pipeline-manifest.schema.json`, including static AST `kernels.mjs` admission checks without executing untrusted JS; human maintainer review is still required before merge)
- [ ] Bilingual metadata provided (`name` + `nameEn`, `summary` + `summaryEn`, control `label` + `labelEn`)
- [ ] `author: { name, github }` set so attribution displays on the Gallery card
- [ ] `cargo test` passes and `npm run build` cleanly emits `dist/<slug>/index.html`

---

## 中文贡献指南

想给 LamFlow Studio 新增一个可直链分享的预置算子管线（PPL），只需 3 步：

1. **脚手架一键生成**：
   ```bash
   # 纯 YAML 编排内置 Rust 算子
   npm run new:ppl -- my-filter --author "你的名字" --github your-github-id

   # 或者自带按需懒加载的自定义 JS 算子（生成 pipelines/<slug>/kernels.mjs）
   npm run new:ppl -- my-effect --with-js-kernel --author "你的名字" --github your-github-id

   # 浏览器纯 WASM 视频滤镜（复用内置 Rust 算子，自动支持摄像头拍一段、原音轨直通与 MP4 导出）
   npm run new:ppl -- my-cam-fx --category video --browser --author "你的名字" --github your-github-id

   # 浏览器音视频双分支管线（自定义视频+音频 JS 算子，支持 {{audio_level}} 音画联动与有声 MP4 导出）
   npm run new:ppl -- my-av-fx --category video --with-js-kernel --author "你的名字" --github your-github-id

   # 浏览器实时音频管线（支持麦克风录音、AudioWorklet 实时麦流与 WAV 导出）
   npm run new:ppl -- my-audio-fx --category audio --author "你的名字" --github your-github-id
   ```
2. **编写 `graph.yaml` 与可选的 `kernels.mjs`**：
   - 支持直接复用 25 个内置 Rust WASM 算子，或在同一张图里与你的自定义 JS 算子原生混跑（参考 `pipelines/risograph-duotone/`）。
   - `kernels.mjs` 会由 Vite 自动独立拆包，仅访问 `/studio/<slug>` 时在 Web Worker 内按需懒加载并注册进真实 `lamflow::Graph` 调度引擎，对其他页面零体积影响。
   - **执行与准入边界说明（非安全沙箱）**：Web Worker 仅提供线程隔离与 DOM 隔离，**不是安全边界**，也不天然禁止网络请求；`npm run validate:ppls` 的静态 AST 校验是代码准入策略（确保 CI 不执行 PR 中不可信的 JS），**不等同于运行时沙箱**；不应将 Worker 描述或视为可安全执行任意不可信 JS 的环境，所有 `kernels.mjs` 合入前仍必须经过维护者代码审查。
   - 也可直接在网页底部 **YAML 演练场** 里实时编辑调试。
3. **本地校验并提 PR**：
   ```bash
   npm run validate:ppls && npm run build
   ```
   PR 提交后 GitHub Actions 会自动运行 Schema 校验、DAG 引用检查、占位符绑定校验、`kernels.mjs` 静态 AST 导出与准入规则检查（不执行 PR 代码）、Rust 单元测试与静态路由构建，经维护者代码审查合入 `main` 后即自动发布上线！
