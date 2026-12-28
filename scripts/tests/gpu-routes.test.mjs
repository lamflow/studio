import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  inspectRgbaGpuRoute,
  parseVideoStylizeOptions,
  resolveSmartEnhanceRoute,
  yamlNumber,
} from "../../web/src/worker/gpu-route-helpers.js";
import { buildAvVideoSubgraphYaml } from "../../web/src/av-graph-splitter.js";
import {
  WebGpuStudioEngine,
  analyzeImageTelemetry,
  computeAutoToneRange,
} from "../../web/src/worker/webgpu-kernels.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "../..");

function hydrateTemplate(tpl, params) {
  return tpl.replace(/\{\{\s*([a-zA-Z0-9_]+)\s*\}\}/g, (_, k) =>
    params[k] !== undefined ? String(params[k]) : ""
  );
}

test("inspectRgbaGpuRoute parses hydrated smart-enhance thresholds and custom sliders", () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, "pipelines/smart-enhance/manifest.json"), "utf8")
  );
  const template = fs.readFileSync(
    path.join(ROOT, "pipelines/smart-enhance/graph.yaml"),
    "utf8"
  );

  // Manifest defaults (0.20 / 0.18, NOT hardcoded 0.35 / 0.12)
  const defaultYaml = hydrateTemplate(template, manifest.defaults);
  const defaultRoute = inspectRgbaGpuRoute(defaultYaml);
  assert.ok(defaultRoute);
  assert.equal(defaultRoute.kind, "color");
  assert.equal(defaultRoute.darkThreshold, 0.2);
  assert.equal(defaultRoute.contrastThreshold, 0.18);
  assert.equal(defaultRoute.analyzeNode, "analyze");

  // User slider overrides
  const customYaml = hydrateTemplate(template, {
    ...manifest.defaults,
    dark_threshold: 0.42,
    contrast_threshold: 0.27,
    strength: 1.15,
    vibrance: 0.4,
  });
  const customRoute = inspectRgbaGpuRoute(customYaml);
  assert.ok(customRoute);
  assert.equal(customRoute.darkThreshold, 0.42);
  assert.equal(customRoute.contrastThreshold, 0.27);
  assert.equal(yamlNumber(customYaml, "strength", 0.75, "StudioLowLightBoost"), 1.15);
  assert.equal(yamlNumber(customYaml, "shadow_lift", 0.55, "StudioLowLightBoost"), 0.6);
  assert.equal(yamlNumber(customYaml, "vibrance", 0.22, "StudioFilmGrade"), 0.4);
});

test("resolveSmartEnhanceRoute emits flat outputMeta and node-ID skippedNodes matching CPU", () => {
  const template = fs.readFileSync(
    path.join(ROOT, "pipelines/smart-enhance/graph.yaml"),
    "utf8"
  );
  const yaml = hydrateTemplate(template, {
    dark_threshold: 0.25,
    contrast_threshold: 0.2,
    strength: 0.85,
    vibrance: 0.25,
  });
  const route = inspectRgbaGpuRoute(yaml);
  assert.ok(route);

  const darkTele = { mean_luma: 0.18, contrast: 0.3, saturation: 0.2, shadow_ratio: 0.8, highlight_clip: 0 };
  const darkRes = resolveSmartEnhanceRoute(route, darkTele);
  assert.equal(darkRes.branch.node, "night_boost");
  assert.equal(darkRes.outputMeta.route_branch, "night_boost");
  assert.equal(darkRes.outputMeta.mean_luma, 0.18);
  assert.equal(darkRes.outputMeta.metadata, undefined);
  assert.deepEqual(darkRes.skippedNodes, ["tone_stretch", "film_grade"]);

  const flatTele = { mean_luma: 0.5, contrast: 0.12, saturation: 0.1, shadow_ratio: 0, highlight_clip: 0 };
  const flatRes = resolveSmartEnhanceRoute(route, flatTele);
  assert.equal(flatRes.branch.node, "tone_stretch");
  assert.equal(flatRes.outputMeta.route_branch, "tone_stretch");
  assert.deepEqual(flatRes.skippedNodes, ["night_boost", "film_grade"]);

  const balancedTele = { mean_luma: 0.5, contrast: 0.32, saturation: 0.4, shadow_ratio: 0.1, highlight_clip: 0.02 };
  const balRes = resolveSmartEnhanceRoute(route, balancedTele);
  assert.equal(balRes.branch.node, "film_grade");
  assert.equal(balRes.outputMeta.route_branch, "film_grade");
  assert.deepEqual(balRes.skippedNodes, ["night_boost", "tone_stretch"]);
});

test("inspectRgbaGpuRoute rejects edited/incompatible route graphs so they fall back to WASM", () => {
  const template = fs.readFileSync(
    path.join(ROOT, "pipelines/smart-enhance/graph.yaml"),
    "utf8"
  );
  const base = hydrateTemplate(template, {
    dark_threshold: 0.2,
    contrast_threshold: 0.18,
    strength: 0.85,
    vibrance: 0.25,
  });

  // Changed operator from lt to gt
  assert.equal(inspectRgbaGpuRoute(base.replace("op: lt", "op: gt")), null);
  // Cyclic graph with back_edges
  assert.equal(inspectRgbaGpuRoute(base + "\nback_edges: []\n"), null);
  // Added non-color kernel
  assert.equal(
    inspectRgbaGpuRoute(base.replace("StudioFilmGrade", "StudioPixelate")),
    null
  );
});

test("video-av-studio split subgraph is recognized and options are parsed faithfully", () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, "pipelines/video-av-studio/manifest.json"), "utf8")
  );
  const template = fs.readFileSync(
    path.join(ROOT, "pipelines/video-av-studio/graph.yaml"),
    "utf8"
  );
  const ppl = { ...manifest, yamlTemplate: template };

  for (const style of ["cinema", "retro_crt", "duotone", "bw_noir", "original"]) {
    const videoYaml = buildAvVideoSubgraphYaml(
      ppl,
      {
        ...manifest.defaults,
        video_style: style,
        video_intensity: 65,
        audio_reactive: false,
      },
      { audioLevel: 0.72, frameProgress: 0.45, width: 640, height: 360 }
    );
    const route = inspectRgbaGpuRoute(videoYaml);
    assert.deepEqual(route, { kind: "video", nodeName: "video_fx" });

    const opts = parseVideoStylizeOptions(videoYaml);
    assert.equal(opts.style, style);
    assert.equal(opts.intensity, 65);
    assert.equal(opts.audio_reactive, false);
    assert.equal(opts.audio_level, 0.72);
    assert.equal(opts.frame_progress, 0.45);
  }

  // Fallback params support manifest keys (video_style / video_intensity)
  const fallbackOpts = parseVideoStylizeOptions("nodes:\n  - name: video_fx\n    kernel: AvVideoStylize\n", {
    video_style: "original",
    video_intensity: 40,
    audio_reactive: false,
  });
  assert.equal(fallbackOpts.style, "original");
  assert.equal(fallbackOpts.intensity, 40);
  assert.equal(fallbackOpts.audio_reactive, false);
});

test("analyzeImageTelemetry and computeAutoToneRange match reference statistics", () => {
  const w = 16;
  const h = 16;
  const dark = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    dark[i * 4] = 20;
    dark[i * 4 + 1] = 20;
    dark[i * 4 + 2] = 20;
    dark[i * 4 + 3] = 255;
  }
  const tele = analyzeImageTelemetry(dark, w, h);
  assert.ok(tele.mean_luma < 0.1);
  assert.equal(tele.contrast, 0);
  assert.equal(tele.shadow_ratio, 1);

  const flatRange = computeAutoToneRange(dark, w, h);
  assert.equal(flatRange.lo, 0);
  assert.equal(flatRange.hi, 255);

  const grad = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const v = 50 + Math.floor((i / (w * h - 1)) * 150);
    grad[i * 4] = v;
    grad[i * 4 + 1] = v;
    grad[i * 4 + 2] = v;
    grad[i * 4 + 3] = 255;
  }
  const gradRange = computeAutoToneRange(grad, w, h);
  assert.ok(gradRange.lo >= 50 && gradRange.lo <= 56);
  assert.ok(gradRange.hi >= 194 && gradRange.hi <= 200);
});

function createMockGpuDevice() {
  globalThis.GPUBufferUsage = {
    MAP_READ: 1,
    MAP_WRITE: 2,
    COPY_SRC: 4,
    COPY_DST: 8,
    INDEX: 16,
    VERTEX: 32,
    UNIFORM: 64,
    STORAGE: 128,
    INDIRECT: 256,
    QUERY_RESOLVE: 512,
  };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode = { READ: 1, WRITE: 2 };

  const passTimestampDescs = [];
  const uniformWrites = [];
  let nextBuf = 1;

  const device = {
    limits: { maxStorageBufferBindingSize: 134217728 },
    createShaderModule: (desc) => ({ ...desc }),
    createBindGroupLayout: (desc) => ({ ...desc }),
    createPipelineLayout: (desc) => ({ ...desc }),
    createComputePipeline: (desc) => ({
      ...desc,
      getBindGroupLayout: () => ({}),
    }),
    createBindGroup: (desc) => ({ ...desc }),
    createBuffer: ({ size, usage, label }) => {
      if (!Number.isInteger(size) || size < 0) {
        throw new TypeError(`Invalid GPUBuffer size: ${size}`);
      }
      const data = new ArrayBuffer(size);
      return {
        id: nextBuf++,
        size,
        usage,
        label,
        _data: data,
        destroyed: false,
        mapAsync: async () => {},
        getMappedRange: () => data,
        unmap: () => {},
        destroy() {
          this.destroyed = true;
        },
      };
    },
    createQuerySet: (desc) => ({ ...desc, destroy() {} }),
    createCommandEncoder: () => ({
      beginComputePass: (desc) => {
        passTimestampDescs.push(desc?.timestampWrites || null);
        return {
          setPipeline() {},
          setBindGroup() {},
          dispatchWorkgroups() {},
          end() {},
        };
      },
      copyBufferToBuffer() {},
      resolveQuerySet() {},
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: (buf, offset, src, srcOffset = 0, size = undefined) => {
        if (buf.usage & globalThis.GPUBufferUsage.UNIFORM) {
          const bytes = new Uint8Array(src, srcOffset, size).slice();
          uniformWrites.push({ offset, bytes });
        }
      },
      submit() {},
    },
  };

  return { device, passTimestampDescs, uniformWrites };
}

test("WebGpuStudioEngine runVideoStylize encodes 'original' style & reactive flag accurately", async () => {
  const { device, uniformWrites } = createMockGpuDevice();
  const eng = new WebGpuStudioEngine();
  eng.device = device;
  eng.ready = true;
  eng.maxStorageBinding = 134217728;
  eng.slab = {
    buf: device.createBuffer({ size: 256 * 28, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    arrayBuf: new ArrayBuffer(256 * 28),
    dv: null,
    cursor: 0,
    reset() {
      this.cursor = 0;
    },
    alloc(size, writer) {
      const offset = this.cursor * 256;
      this.cursor += 1;
      new Uint8Array(this.arrayBuf, offset, size).fill(0);
      writer(this.dv, offset);
      return { buffer: this.buf, offset, size };
    },
    flush() {
      device.queue.writeBuffer(this.buf, 0, this.arrayBuf, 0, this.cursor * 256);
    },
  };
  eng.slab.dv = new DataView(eng.slab.arrayBuf);

  const rgba = new Uint8Array(8 * 8 * 4);
  await eng.runVideoStylize(rgba, 8, 8, {
    style: "original",
    intensity: 50,
    audio_reactive: false,
    audio_level: 0.4,
    frame_progress: 0.25,
  });

  const last = uniformWrites.at(-1);
  const dv = new DataView(last.bytes.buffer);
  assert.equal(dv.getUint32(8, true), 4, "original style must map to passthrough code 4");
  assert.equal(dv.getUint32(32, true), 0, "audio_reactive=false must encode 0");
});

test("WebGpuStudioEngine runModelInput does not pollute _bindGroupCache and runMatting writes compose timestamps", async () => {
  const { device, passTimestampDescs } = createMockGpuDevice();
  const eng = new WebGpuStudioEngine();
  eng.device = device;
  eng.ready = true;
  eng.hasTimestamp = true;
  eng.querySet = device.createQuerySet({ type: "timestamp", count: 16 });
  eng.queryResolveBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  eng.queryReadBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  eng.maxStorageBinding = 134217728;
  eng.slab = {
    buf: device.createBuffer({ size: 256 * 28, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    arrayBuf: new ArrayBuffer(256 * 28),
    dv: null,
    cursor: 0,
    reset() {
      this.cursor = 0;
    },
    alloc(size, writer) {
      const offset = this.cursor * 256;
      this.cursor += 1;
      new Uint8Array(this.arrayBuf, offset, size).fill(0);
      writer(this.dv, offset);
      return { buffer: this.buf, offset, size };
    },
    flush() {
      device.queue.writeBuffer(this.buf, 0, this.arrayBuf, 0, this.cursor * 256);
    },
  };
  eng.slab.dv = new DataView(eng.slab.arrayBuf);

  const rgba = new Uint8Array(16 * 16 * 4);
  const spec = { mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5] };
  const out1 = eng.runModelInput(rgba, 16, 16, spec, 8, 8);
  const out2 = eng.runModelInput(rgba, 16, 16, spec, 8, 8);
  assert.equal(eng._bindGroupCache.size, 0, "ephemeral model-input buffers must not be cached");
  out1.destroy();
  out2.destroy();

  passTimestampDescs.length = 0;
  const matte = new Float32Array(8 * 8).fill(0.5);
  await eng.runMattingPost(
    "matting",
    rgba,
    16,
    16,
    matte,
    8,
    8,
    { bg_mode: "transparent", decontaminate: false },
    { readAlpha: false }
  );

  const tsPairs = passTimestampDescs
    .filter(Boolean)
    .map((d) => [d.beginningOfPassWriteIndex, d.endOfPassWriteIndex]);
  assert.deepEqual(tsPairs, [
    [0, 1],
    [2, 3],
    [4, 5],
  ]);
});

test("studio-worker.js uses unpackPreparedModelInput and propagates preBackend to timelines", () => {
  const src = fs.readFileSync(
    path.join(ROOT, "web/src/worker/studio-worker.js"),
    "utf8"
  );
  const unpacked = src.match(/unpackPreparedModelInput\(prepared\)/g) || [];
  assert.equal(unpacked.length, 2, "both run_matting and run_depth must unpack prepared inputs via unpackPreparedModelInput");
  assert.match(src, /backend:\s*cachedMatte\.preBackend\s*\|\|\s*"cpu"/);
  assert.match(src, /backend:\s*cachedDepth\.preBackend\s*\|\|\s*"cpu"/);
});
