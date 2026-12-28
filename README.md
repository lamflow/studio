<div align="center">

# LMFlow Studio

**Interactive, zero-server dataflow media studio powered by [LMFlow](https://github.com/lmflow-ai/lmflow) — run real Rust WASM + WebGPU compute + ONNX AI pipelines directly in your browser, compose & share custom YAML graphs live, or pair seamlessly with your native `lmflow studio` engine.**

[![Live Demo](https://img.shields.io/badge/Live%20Studio-GitHub%20Pages-6366f1?style=for-the-badge)](https://lmflow-ai.github.io/studio/)
[![LMFlow Core](https://img.shields.io/badge/Powered%20by-LMFlow%20v0.10+-22d3ee?style=for-the-badge)](https://github.com/lmflow-ai/lmflow)
[![License](https://img.shields.io/badge/License-Apache--2.0-10b981?style=for-the-badge)](./LICENSE)

**[Try Live Studio](https://lmflow-ai.github.io/studio/) · [Contributing a PPL](./CONTRIBUTING.md) · [中文说明](#中文说明)**

</div>

---

## Highlights

- **Zero Backend, 100% Local Privacy** — Every image pipeline executes directly inside your browser via a Web Worker running real **LMFlow Core (Rust WASM)** + **WebGPU Compute Shaders** + **ONNX Runtime Web**. Your images and webcam frames never leave your device.
- **14 Shareable Preset Pipelines (Direct HTTP 200 URLs)** — Declarative `pipelines/<slug>/{manifest.json, graph.yaml, [kernels.mjs]}` entries auto-compile into direct routes with URL parameter presets across **Image, Audio, and Video**, including LMFlow-native **conditional routing (`type: route`)**, **cyclic feedback loops (`back_edges`)**, **stateful real-time `AudioWorklet` streaming graphs**, and **per-pipeline lazy-loaded custom JS kernels (`kernels.mjs`)**.
- **Interactive YAML Playground & Shareable Graph Links** — Click **Edit YAML** inside any image pipeline's Inspector to edit, mix built-in kernels, execute live (`Ctrl+Enter`), inspect the dynamically updated DAG, and share the complete graph via compressed `#yaml=` URL links.
- **Embeddable `?embed=1` Mode & Native CLI Export** — Drop any pipeline directly into READMEs, blogs, or docs via `<iframe>` (`?embed=1&controls=0`), or copy a ready-to-run `lmflow run` CLI script.
- **Dual-Image Custom Background Matting** — Composite AI-matted portraits onto preset scenes or your own uploaded background photo with adjustable bokeh blur and foreground color decontamination (`StudioBgImageCompose`).
- **Creator Workflow Utilities** — Global clipboard paste (`Ctrl+V`), one-click PNG clipboard copy, **Live Webcam WebM/MP4 recording** (with drop-oldest backpressure), and a **Multi-Format & Before/After Collage Export Modal** (PNG / WebP / JPEG + Side-by-Side / Top-Bottom / Split comparison + optional watermark).
- **Waterfall Timeline Profiler & Chrome Trace Export** — Inspect per-node Gantt spans (GPU / AI / CPU / Cache) and bottleneck attribution, or pull native Chrome Trace JSON from `lmflow studio` (`/v1/jobs/:id/trace`) for **Perfetto / `chrome://tracing`**.
- **Community Pipeline Ecosystem** — Formal JSON Schema (`schemas/pipeline-manifest.schema.json`), one-command scaffolder (`npm run new:ppl`), validator (`npm run validate:ppls`), PR CI gate, and Gallery author attribution.

---

## Live Preset Pipelines

| Pipeline | Direct Link | Highlights | Runtime |
| --- | --- | --- | --- |
| **Depth Bokeh** | [/studio/depth-bokeh](https://lmflow-ai.github.io/studio/depth-bokeh) | Depth Anything V2 + Click-to-Refocus + WebGPU 3-ring specular bokeh + Turbo Depth Map | Browser AI + WebGPU |
| **4× Super-Resolution** | [/studio/super-res](https://lmflow-ai.github.io/studio/super-res) | Tiled ClearReality 4× (1.8 MB, WASM) / Real-ESRGAN x4v3 (4.6 MB, WebGPU) + Rust detail sharpen | Browser AI + WebGPU / WASM |
| **Hair-Level Silhouette** | [/studio/silhouette](https://lmflow-ai.github.io/studio/silhouette) | MODNet / RMBG-1.4 + WebGPU Guided Filter hair alpha + gallery backdrops + Webcam | Browser AI + WebGPU |
| **AI Portrait Matting** | [/studio/matting](https://lmflow-ai.github.io/studio/matting) | MODNet INT8 / FP16 / FP32 / RMBG-1.4 + **Custom BG image upload** + bokeh / transparent PNG | Browser AI + WebGPU |
| **Smart Auto-Enhance** | [/studio/smart-enhance](https://lmflow-ai.github.io/studio/smart-enhance) | **LMFlow `type: route` conditional branching** — auto-routes dark / flat / normal photos with live branch telemetry | Browser WebGPU / WASM |
| **Feedback Motion Echo** | [/studio/feedback-echo](https://lmflow-ai.github.io/studio/feedback-echo) | **LMFlow `back_edges` cyclic feedback graph** — stateful multi-tick neon motion trails on photos & live webcam | Browser WASM |
| **Cartoonize DAG** | [/studio/cartoon](https://lmflow-ai.github.io/studio/cartoon) | 5-node branch-and-merge bilateral + cel shading + Sobel ink DAG (WebGPU accelerated) | Browser WebGPU / WASM |
| **Pixelate & Dither** | [/studio/pixelate](https://lmflow-ai.github.io/studio/pixelate) | Median-Cut + 6 retro palettes (GameBoy / PICO-8 / Cyberpunk / Warm) + Bayer 4×4 | Browser WASM |
| **Voice Changer** | [/studio/voice-changer](https://lmflow-ai.github.io/studio/voice-changer) | **Real-time AudioWorklet ↔ stateful LMFlow `AudioGraphSession`** — mic recording, live 21.3 ms frame streaming, 6 voice presets, dual waveform & WAV export | Browser Audio + WASM + JS |
| **Risograph Duotone** | [/studio/risograph-duotone](https://lmflow-ai.github.io/studio/risograph-duotone) | **Hybrid Rust + lazy JS kernel (`kernels.mjs`)** — rotated two-ink halftone screen + plate misregistration + Webcam | Browser Rust + JS |
| **ASCII Art** | [/studio/ascii-art](https://lmflow-ai.github.io/studio/ascii-art) | **Hybrid Rust + lazy JS kernel (`kernels.mjs`)** — luminance/Sobel character mapping + retro phosphor / ANSI color palettes | Browser Rust + JS |
| **Video + Audio Studio** | [/studio/video-av-studio](https://lmflow-ai.github.io/studio/video-av-studio) | **Zero-server browser dual-branch Video+Audio WASM DAG** — cinema/cyber/VHS/noir + audio-reactive meter + 3-node Voice DSP + dubbing/mic + MP4/WebM export | Browser WebGPU / WASM + JS |
| **Video Transcode** | [/studio/video-transcode](https://lmflow-ai.github.io/studio/video-transcode) | Native C++ FFmpeg H.264/H.265 transcode + **original audio stream-copy (`MediaMux`)** into MP4 | `lmflow studio` CLI |
| **Video Silhouette** | [/studio/video-silhouette](https://lmflow-ai.github.io/studio/video-silhouette) | Native multi-stage video matting & hair-level silhouette + **original audio preserved (`MediaMux`)** | `lmflow studio` CLI |

---

## Pair with Native `lmflow studio`

Unlock native C++ FFmpeg video pipelines, custom out-of-tree plugins, and full native Chrome Trace profiling directly from the browser UI:

```bash
# Requires lmflow >= v0.10 (with `lmflow studio` merged in PR #648)
lmflow studio --open
```

---

## Runtime Architecture

- **Pure-Rust LMFlow Core in WASM** (`crates/studio-wasm`, ~520 KB gzipped): links upstream `lmflow` Core ABI v6 with **25 compiled `lmflow::Kernel` implementations** across pixelation, cartoonization, conditional routing, cyclic `back_edges` feedback, dual-image custom background matting, hair silhouette, depth bokeh, and 4× super-resolution.
- **WebGPU Compute Shaders** (`web/src/worker/webgpu-kernels.js`): accelerates the 5-node Cartoon DAG, Matting & Silhouette Guided Filter / Custom BG Bokeh composition, 3-ring specular Depth Bokeh, Smart Auto-Enhance color grading, and Video + Audio Studio stylization with cached dynamic-offset bind groups, merged compute passes, an adaptive HD depth pyramid, and optional mask readback; smaller canvases retain near-bit-accurate CPU parity.
- **Zero-Copy GPU AI Inputs + OffscreenCanvas**: WebGPU resize/normalize writes directly into ORT `Tensor.fromGpuBuffer` on a shared `GPUDevice` (with lazy CPU fallback), while transferred `ImageBitmap` inputs are rasterized inside the worker to keep `getImageData()` off the UI thread.
- **Pinned ORT Runtime**: `onnxruntime-web` is held at `1.30.0` because `1.31.x` regressed custom `GPUDevice` + `gpu-buffer` input/output binding ([upstream issue #33642](https://github.com/microsoft/onnxruntime/issues/33642)); upgrade after the fix lands.
- **Bounded Memory Lifecycle**: single active AI session eviction, `wasm-bindgen` handle `.free()`, WebGPU buffer pool release on route switch, and clean worker termination when returning to the Gallery.
- **Lazy On-Demand AI Model Cache** (Cache API `lmflow-studio-models-v1`): streams models on first click with automatic `huggingface.co` / `hf-mirror.com` mirror fallback and zero COOP/COEP header requirements on GitHub Pages.

---

## Contribute a Preset Pipeline

See [CONTRIBUTING.md](./CONTRIBUTING.md) for the full guide. In short:

```bash
npm run new:ppl -- my-filter --author "Your Name" --github your-handle
npm run validate:ppls
npm run dev
```

---

## Local Development

Prerequisites: Rust (`wasm32-unknown-unknown`), `wasm-bindgen-cli` (`0.2.126`), Node.js 22+.

```bash
npm install
npm run validate:ppls
npm run build:wasm
npm run dev
```

Run tests and full production build:

```bash
cargo test
npm run validate:ppls
npm run build:full
npm run preview
```

---

## 中文说明

**LMFlow Studio** 是基于 [LMFlow](https://github.com/lmflow-ai/lmflow) 构建的零后端在线数据流媒体工作台：

- **纯本地浏览器推理**：内置 **25 个 Rust `lmflow::Kernel`**、WebGPU Compute Shader 加速与按需缓存 AI 模型（支持 `hf-mirror.com` / `huggingface.co` 自动回退），图片与摄像头画面完全留在本地设备。
- **14 个可直链分享的预置 PPL**：覆盖 **图像 / 音频 / 视频** 三大类别 — 涵盖 **浏览器音视频合流工作台（纯前端零后端双支路 WASM 画面风格化 + 3 节点人声 DSP + 音频电平联动 + 配音/麦克风替换 + 带声 MP4/WebM 导出）**、**语音变声（AudioWorklet ↔ 有状态 LMFlow 实时流式音频图、麦克风录音、6 种变声预设、WAV 导出）**、**AI 深度景深（点击对焦）**、**4× AI 超分辨率**、**发丝级剪影**、**AI 人像抠像（支持自定义背景图上传合成）**、**双色网点印刷 & ASCII 字符画（Rust + 懒加载 `kernels.mjs` 混编示例）**、**智能自动调色（LMFlow `type: route` 条件路由）**、**时空残影回流（LMFlow `back_edges` 循环状态图）**、**分支合流卡通化**、**像素画抖动**，以及对接本机 `lmflow studio` 引擎且**保留原视频音轨（`MediaMux`）**的 **视频转码 / 视频剪影**。
- **交互式 YAML 演练场 & 嵌入分享**：底部 Inspector 支持实时编辑运行任意自定义 LMFlow YAML 算子图、生成 `#yaml=` 分享链接，顶部一键复制 `?embed=1` iframe 嵌入代码与本机 CLI 脚本。
- **创作者工作流**：支持全局 `Ctrl+V` 剪贴板粘贴、一键复制图片到剪贴板、实时摄像头带声 MP4/WebM 录像（支持麦克风开关）、多格式（PNG/WebP/JPEG）与前后对比拼图导出。
- **社区 PPL 生态**：提供 JSON Schema、`npm run new:ppl` 脚手架、`npm run validate:ppls` 校验器与 PR CI 自动门禁，详见 [CONTRIBUTING.md](./CONTRIBUTING.md)。

## License

Apache-2.0 — see [LICENSE](./LICENSE).
