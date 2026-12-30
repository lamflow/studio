import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import { kernels } from "../../pipelines/video-av-studio/kernels.mjs";
import {
  hydrateAvGraphTemplate,
  splitAvGraphYaml,
  buildAvBranchYamls,
  buildAvVideoSubgraphYaml,
  buildAvAudioSubgraphYaml,
} from "../../web/src/av-graph-splitter.js";
import {
  mergeAvDualTelemetry,
  computeAudioRmsEnvelope,
  sampleEnvelopeAt,
} from "../../web/src/av-studio-controller.js";
import { validateKernelSource } from "../validate-pipelines.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");
const manifestPath = path.join(repoRoot, "pipelines/video-av-studio/manifest.json");
const graphPath = path.join(repoRoot, "pipelines/video-av-studio/graph.yaml");
const avManifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const avGraphYaml = fs.readFileSync(graphPath, "utf8");
const avPpl = { ...avManifest, yamlTemplate: avGraphYaml };

function makeAudioMockCtx(pcm, sampleRate, options = {}) {
  let emitted = null;
  const ctx = {
    readAudio(portIndex) {
      assert.equal(portIndex, 0);
      return { data: pcm, channels: 1, samples: pcm.length, sampleRate };
    },
    optionNumber(k, fallback) {
      return k in options ? Number(options[k]) : fallback;
    },
    optionString(k, fallback) {
      return k in options ? String(options[k]) : fallback;
    },
    optionBool(k, fallback) {
      return k in options ? Boolean(options[k]) : fallback;
    },
    emitAudio(portIndex, data, channels, samples, sr, meta) {
      assert.equal(portIndex, 0);
      emitted = { data: new Float32Array(data), channels, samples, sampleRate: sr, meta };
    },
  };
  return { ctx, getEmitted: () => emitted };
}

function makeRgbaMockCtx(rgba, width, height, options = {}) {
  let emitted = null;
  const ctx = {
    readRgba(portIndex) {
      assert.equal(portIndex, 0);
      return { data: rgba, width, height };
    },
    optionNumber(k, fallback) {
      return k in options ? Number(options[k]) : fallback;
    },
    optionString(k, fallback) {
      return k in options ? String(options[k]) : fallback;
    },
    optionBool(k, fallback) {
      return k in options ? Boolean(options[k]) : fallback;
    },
    emitRgba(portIndex, data, w, h, meta) {
      assert.equal(portIndex, 0);
      emitted = { data: new Uint8Array(data), width: w, height: h, meta };
    },
  };
  return { ctx, getEmitted: () => emitted };
}

function runAvAudioChain(input, sampleRate, opts = {}) {
  const g = makeAudioMockCtx(input, sampleRate, {
    gate_db: opts.gate_db ?? -46,
  });
  kernels.AvAudioNoiseGate(g.ctx);
  const gated = g.getEmitted();
  assert.ok(gated);

  const fx = makeAudioMockCtx(gated.data, sampleRate, {
    preset: opts.audio_preset ?? "podcast",
    pitch_semitones: opts.pitch_semitones ?? 0,
  });
  kernels.AvAudioVoiceFx(fx.ctx);
  const fxd = fx.getEmitted();
  assert.ok(fxd);

  const m = makeAudioMockCtx(fxd.data, sampleRate, {
    gain_db: opts.audio_gain_db ?? 1.5,
    ceiling_db: -0.8,
  });
  kernels.AvAudioMaster(m.ctx);
  return m.getEmitted();
}

test("video-av-studio manifest and graph.yaml declare dual Video + Audio WASM branches", () => {
  assert.equal(avManifest.slug, "video-av-studio");
  assert.equal(avManifest.category, "video");
  assert.equal(avManifest.defaultRuntime, "wasm");
  assert.ok(avManifest.runtimes.includes("wasm"));

  assert.match(avGraphYaml, /input_ports:\s*\[rgba,\s*audio\]/);
  assert.match(avGraphYaml, /output_ports:\s*\[video_out,\s*audio_out\]/);
  assert.match(avGraphYaml, /kernel:\s*AvVideoStylize/);
  assert.match(avGraphYaml, /kernel:\s*AvAudioNoiseGate/);
  assert.match(avGraphYaml, /kernel:\s*AvAudioVoiceFx/);
  assert.match(avGraphYaml, /kernel:\s*AvAudioMaster/);
  assert.match(avGraphYaml, /audio_level:\s*\{\{audio_level\}\}/);
  assert.match(avGraphYaml, /frame_progress:\s*\{\{frame_progress\}\}/);
});

test("splitAvGraphYaml splits video-av-studio into independent video & audio WASM subgraphs", () => {
  const branches = buildAvBranchYamls(
    avPpl,
    { video_style: "retro_crt", audio_preset: "robot", pitch_semitones: 3.5, audio_reactive: true },
    { audioLevel: 0.62, frameProgress: 0.25 }
  );
  assert.equal(branches.ok, true);
  assert.equal(branches.hasAudioBranch, true);
  assert.deepEqual(branches.videoNodeNames, ["video_fx"]);
  assert.deepEqual(branches.audioNodeNames, ["a_gate", "a_fx", "a_master"]);

  assert.match(branches.videoYaml, /input_ports:\s*\[rgba\]/);
  assert.match(branches.videoYaml, /output_ports:\s*\[out\]/);
  assert.match(branches.videoYaml, /kernel:\s*AvVideoStylize/);
  assert.match(branches.videoYaml, /style:\s*retro_crt/);
  assert.match(branches.videoYaml, /audio_level:\s*0\.62\b/);
  assert.match(branches.videoYaml, /frame_progress:\s*0\.25\b/);
  assert.match(branches.videoYaml, /name:\s*video_wasm/);
  assert.doesNotMatch(branches.videoYaml, /AvAudioNoiseGate/);

  assert.match(branches.audioYaml, /input_ports:\s*\[audio\]/);
  assert.match(branches.audioYaml, /output_ports:\s*\[out\]/);
  assert.match(branches.audioYaml, /kernel:\s*AvAudioNoiseGate/);
  assert.match(branches.audioYaml, /kernel:\s*AvAudioVoiceFx/);
  assert.match(branches.audioYaml, /kernel:\s*AvAudioMaster/);
  assert.match(branches.audioYaml, /preset:\s*robot/);
  assert.match(branches.audioYaml, /pitch_semitones:\s*3\.5/);
  assert.doesNotMatch(branches.audioYaml, /AvVideoStylize/);

  // Convenience single-branch helpers agree with buildAvBranchYamls
  const vOnly = buildAvVideoSubgraphYaml(avPpl, { video_style: "duotone" }, { audioLevel: 0.4, frameProgress: 0.5 });
  assert.match(vOnly, /style:\s*duotone/);
  assert.match(vOnly, /audio_level:\s*0\.4\b/);
  const aOnly = buildAvAudioSubgraphYaml(avPpl, { audio_preset: "cave" });
  assert.match(aOnly, /preset:\s*cave/);
});

test("splitAvGraphYaml handles pure-Rust browser video DAG (no audio branch -> audio passthrough)", () => {
  const pureVideoYaml = [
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
    "    options:",
    "      radius: 2",
    "  - name: gray",
    "    kernel: StudioRgbaToGray",
    "    executor: web",
    "    input_ports: [rgba]",
    "    output_ports: [gray]",
    "  - name: ink",
    "    kernel: StudioEdgeInk",
    "    executor: web",
    "    input_ports: [gray]",
    "    output_ports: [edges]",
    "  - name: merge",
    "    kernel: StudioCartoonMerge",
    "    executor: web",
    "    input_ports: [smoothed, edges]",
    "    output_ports: [out]",
  ].join("\n");
  const split = splitAvGraphYaml(pureVideoYaml);
  assert.equal(split.ok, true);
  assert.equal(split.hasAudioBranch, false);
  assert.equal(split.audioYaml, null);
  assert.deepEqual(split.videoNodeNames, ["smooth", "gray", "ink", "merge"]);
  assert.deepEqual(split.audioNodeNames, []);
  assert.match(split.videoYaml, /input_ports:\s*\[rgba\]/);
  assert.match(split.videoYaml, /output_ports:\s*\[out\]/);
  assert.match(split.videoYaml, /input_ports:\s*\[smoothed,\s*edges\]/);
});

test("splitAvGraphYaml rewrites custom terminal output port names to [out] and preserves nested options", () => {
  const customYaml = [
    "stats: full",
    "executors:",
    "  - name: v_exec",
    "    type: DelegatingExecutor",
    "  - name: a_exec",
    "    type: DelegatingExecutor",
    "input_ports:",
    "  - rgba",
    "  - audio",
    "output_ports:",
    "  - styled_frame",
    "  - mastered_pcm",
    "nodes:",
    "  - name: v1",
    "    kernel: StudioFilmGrade",
    "    executor: v_exec",
    "    input_ports: [rgba]",
    "    output_ports: [mid]",
    "    options:",
    "      strength: {{strength}}",
    "  - name: v2",
    "    kernel: StudioDetailEnhance",
    "    executor: v_exec",
    "    input_ports: [mid]",
    "    output_ports: [styled_frame]",
    "    options:",
    "      sharpness: 0.5",
    "  - name: a1",
    "    kernel: CustomAudioDsp",
    "    executor: a_exec",
    "    input_ports: [audio]",
    "    output_ports: [mastered_pcm]",
    "    options:",
    "      gain_db: 2.0",
  ].join("\n");
  const hydrated = hydrateAvGraphTemplate(customYaml, { strength: 1.1 }, { strength: 0.8 });
  const split = splitAvGraphYaml(hydrated);
  assert.equal(split.ok, true);
  assert.equal(split.hasAudioBranch, true);
  assert.deepEqual(split.videoNodeNames, ["v1", "v2"]);
  assert.deepEqual(split.audioNodeNames, ["a1"]);
  assert.match(split.videoYaml, /strength:\s*1\.1/);
  assert.match(split.videoYaml, /output_ports:\s*\[out\]/);
  assert.doesNotMatch(split.videoYaml, /styled_frame/);
  assert.doesNotMatch(split.videoYaml, /a_exec/);
  assert.match(split.audioYaml, /output_ports:\s*\[out\]/);
  assert.doesNotMatch(split.audioYaml, /mastered_pcm/);
  assert.doesNotMatch(split.audioYaml, /v_exec/);
});

test("splitAvGraphYaml rejects mixed rgba+audio nodes and graphs missing an rgba video branch", () => {
  const mixedYaml = [
    "stats: full",
    "input_ports: [rgba, audio]",
    "output_ports: [out]",
    "nodes:",
    "  - name: bad_mix",
    "    kernel: BadCrossBranch",
    "    input_ports: [rgba, audio]",
    "    output_ports: [out]",
  ].join("\n");
  const mixedRes = splitAvGraphYaml(mixedYaml);
  assert.equal(mixedRes.ok, false);
  assert.match(mixedRes.error, /mix video \(rgba\) and audio ports/i);

  const noVideoYaml = [
    "stats: full",
    "input_ports: [audio]",
    "output_ports: [out]",
    "nodes:",
    "  - name: a1",
    "    kernel: OnlyAudio",
    "    input_ports: [audio]",
    "    output_ports: [out]",
  ].join("\n");
  const noVideoRes = splitAvGraphYaml(noVideoYaml);
  assert.equal(noVideoRes.ok, false);
  assert.match(noVideoRes.error, /video branch consuming input port/i);
});

test("AvVideoStylize supports all visual styles and audio-reactive modulation", () => {
  const w = 64;
  const h = 48;
  const src = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = (y * w + x) * 4;
      src[p] = (x * 4) & 255;
      src[p + 1] = (y * 5) & 255;
      src[p + 2] = ((x + y) * 3) & 255;
      src[p + 3] = 255;
    }
  }

  for (const style of ["cinema", "retro_crt", "duotone", "bw_noir"]) {
    const quiet = makeRgbaMockCtx(src, w, h, {
      style,
      intensity: 85,
      audio_reactive: true,
      audio_level: 0.05,
      frame_progress: 0.35,
    });
    kernels.AvVideoStylize(quiet.ctx);
    const qOut = quiet.getEmitted();
    assert.ok(qOut, "expected output for " + style);
    assert.equal(qOut.width, w);
    assert.equal(qOut.height, h);
    assert.equal(qOut.data.length, src.length);

    let diffFromSrc = 0;
    for (let i = 0; i < src.length; i += 4) {
      diffFromSrc +=
        Math.abs(qOut.data[i] - src[i]) +
        Math.abs(qOut.data[i + 1] - src[i + 1]) +
        Math.abs(qOut.data[i + 2] - src[i + 2]);
      assert.equal(qOut.data[i + 3], 255);
    }
    assert.ok(diffFromSrc > 5000, style + " should meaningfully stylize pixels");

    const loud = makeRgbaMockCtx(src, w, h, {
      style,
      intensity: 85,
      audio_reactive: true,
      audio_level: 0.92,
      frame_progress: 0.35,
    });
    kernels.AvVideoStylize(loud.ctx);
    const lOut = loud.getEmitted();
    let audioReactiveDelta = 0;
    for (let i = 0; i < lOut.data.length; i += 4) {
      audioReactiveDelta +=
        Math.abs(lOut.data[i] - qOut.data[i]) +
        Math.abs(lOut.data[i + 1] - qOut.data[i + 1]) +
        Math.abs(lOut.data[i + 2] - qOut.data[i + 2]);
    }
    assert.ok(audioReactiveDelta > 200, style + " should visibly react to audio_level");
  }
});

test("AvAudio 3-node chain processes all 6 presets cleanly within [-1, 1]", () => {
  const sr = 24000;
  const n = sr;
  const src = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const env = t < 0.08 ? 0.001 : Math.sin(Math.min(1, t) * Math.PI) * 0.45;
    src[i] = env * (Math.sin(2 * Math.PI * 195 * t) + 0.35 * Math.sin(2 * Math.PI * 585 * t));
  }

  for (const preset of ["podcast", "chipmunk", "deep", "robot", "radio", "cave"]) {
    const out = runAvAudioChain(src, sr, { audio_preset: preset, pitch_semitones: 0 });
    assert.equal(out.samples, n);
    assert.equal(out.sampleRate, sr);
    let peak = 0;
    let rms = 0;
    for (let i = 0; i < n; i++) {
      const v = out.data[i];
      assert.ok(Number.isFinite(v), preset + " emitted non-finite audio");
      const a = Math.abs(v);
      if (a > peak) peak = a;
      rms += v * v;
    }
    rms = Math.sqrt(rms / n);
    assert.ok(peak <= 1.0, preset + " peak exceeded 1.0: " + peak);
    assert.ok(rms > 0.02, preset + " output should stay audible");
  }
});

test("computeAudioRmsEnvelope & mergeAvDualTelemetry support both dual-branch and audio-passthrough pipelines", () => {
  const sr = 16000;
  const pcm = new Float32Array(sr);
  for (let i = 0; i < sr / 2; i++) pcm[i] = 0.02 * Math.sin(i * 0.1);
  for (let i = sr / 2; i < sr; i++) pcm[i] = 0.65 * Math.sin(i * 0.1);
  const env = computeAudioRmsEnvelope(pcm, sr, 32);
  assert.equal(env.length, 32);
  assert.ok(sampleEnvelopeAt(env, 0.75) > sampleEnvelopeAt(env, 0.25) * 4);

  const dual = mergeAvDualTelemetry(
    {
      totalMs: 6.4,
      nodeStats: [{ nodeName: "video_fx", kernelName: "AvVideoStylize", totalProcessUs: 5900 }],
      timeline: [{ id: "video_fx", backend: "js" }],
    },
    {
      totalMs: 14.2,
      nodeStats: [
        { nodeName: "a_gate", kernelName: "AvAudioNoiseGate", totalProcessUs: 2100 },
        { nodeName: "a_fx", kernelName: "AvAudioVoiceFx", totalProcessUs: 8600 },
        { nodeName: "a_master", kernelName: "AvAudioMaster", totalProcessUs: 2400 },
      ],
      timeline: [
        { id: "a_gate", backend: "js" },
        { id: "a_fx", backend: "js" },
        { id: "a_master", backend: "js" },
      ],
    }
  );
  assert.equal(dual.nodeStats.length, 4);
  assert.equal(dual.videoNodeCount, 1);
  assert.equal(dual.audioNodeCount, 3);
  assert.equal(dual.videoMs, 5.9);
  assert.equal(dual.audioMs, 13.1);
  assert.equal(dual.timeline[0].id, "video_fx");
  assert.equal(dual.timeline[0].backend, "js");
  assert.equal(dual.timeline[1].id, "a_gate");
  assert.equal(Number((dual.videoMs + dual.audioMs).toFixed(2)), 19);

  // Pure-Rust video pipeline with audio passthrough preserves backend: "cpu" and 0 audio nodes
  const passthrough = mergeAvDualTelemetry(
    {
      totalMs: 4.1,
      nodeStats: [
        { nodeName: "grade", kernelName: "StudioFilmGrade", totalProcessUs: 2200 },
        { nodeName: "detail", kernelName: "StudioDetailEnhance", totalProcessUs: 1900 },
      ],
      timeline: [
        { id: "grade", backend: "cpu" },
        { id: "detail", backend: "cpu" },
      ],
    },
    null
  );
  assert.equal(passthrough.nodeStats.length, 2);
  assert.equal(passthrough.videoNodeCount, 2);
  assert.equal(passthrough.audioNodeCount, 0);
  assert.equal(passthrough.videoMs, 4.1);
  assert.equal(passthrough.audioMs, 0);
  assert.equal(passthrough.timeline[0].backend, "cpu");
  assert.equal(passthrough.timeline[1].backend, "cpu");
});

test("new-pipeline.mjs scaffolds valid browser pure-video, dual-branch A/V, and audio community PPLs", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "lamflow-studio-scaffold-"));
  const scaffolder = path.join(repoRoot, "scripts/new-pipeline.mjs");
  try {
    // 1. Browser pure-Rust video pipeline
    execFileSync(process.execPath, [
      scaffolder,
      "demo-cam-grade",
      "--category",
      "video",
      "--browser",
      "--pipelines-dir",
      tmpDir,
    ]);
    const pvManifest = JSON.parse(fs.readFileSync(path.join(tmpDir, "demo-cam-grade/manifest.json"), "utf8"));
    const pvYaml = fs.readFileSync(path.join(tmpDir, "demo-cam-grade/graph.yaml"), "utf8");
    assert.equal(pvManifest.category, "video");
    assert.equal(pvManifest.defaultRuntime, "wasm");
    assert.equal(fs.existsSync(path.join(tmpDir, "demo-cam-grade/kernels.mjs")), false);
    const pvSplit = splitAvGraphYaml(hydrateAvGraphTemplate(pvYaml, pvManifest.defaults, pvManifest.defaults));
    assert.equal(pvSplit.ok, true);
    assert.equal(pvSplit.hasAudioBranch, false);
    assert.deepEqual(pvSplit.videoNodeNames, ["tone", "grade"]);
    assert.deepEqual(pvSplit.videoKernelNames, ["StudioAutoTone", "StudioFilmGrade"]);

    // 2. Browser dual-branch Video + Audio JS kernel pipeline
    execFileSync(process.execPath, [
      scaffolder,
      "demo-av-custom",
      "--category",
      "video",
      "--with-js-kernel",
      "--pipelines-dir",
      tmpDir,
    ]);
    const avM = JSON.parse(fs.readFileSync(path.join(tmpDir, "demo-av-custom/manifest.json"), "utf8"));
    const avY = fs.readFileSync(path.join(tmpDir, "demo-av-custom/graph.yaml"), "utf8");
    const avK = fs.readFileSync(path.join(tmpDir, "demo-av-custom/kernels.mjs"), "utf8");
    assert.equal(avM.category, "video");
    assert.equal(avM.defaultRuntime, "wasm");
    const avKVal = validateKernelSource(avK, "demo-av-custom");
    assert.deepEqual(avKVal.errors, []);
    assert.deepEqual(avKVal.kernelNames.sort(), ["DemoAvCustomAudioFx", "DemoAvCustomVideoFx"]);
    const avSplit = splitAvGraphYaml(hydrateAvGraphTemplate(avY, avM.defaults, avM.defaults));
    assert.equal(avSplit.ok, true);
    assert.equal(avSplit.hasAudioBranch, true);
    assert.deepEqual(avSplit.videoNodeNames, ["video_fx"]);
    assert.deepEqual(avSplit.audioNodeNames, ["audio_fx"]);

    // 3. Browser streaming audio pipeline
    execFileSync(process.execPath, [
      scaffolder,
      "demo-voice-warmth",
      "--category",
      "audio",
      "--pipelines-dir",
      tmpDir,
    ]);
    const auM = JSON.parse(fs.readFileSync(path.join(tmpDir, "demo-voice-warmth/manifest.json"), "utf8"));
    const auY = fs.readFileSync(path.join(tmpDir, "demo-voice-warmth/graph.yaml"), "utf8");
    const auK = fs.readFileSync(path.join(tmpDir, "demo-voice-warmth/kernels.mjs"), "utf8");
    assert.equal(auM.category, "audio");
    assert.equal(auM.defaultRuntime, "wasm");
    assert.match(auY, /input_ports:\s*\[audio\]/);
    const auKVal = validateKernelSource(auK, "demo-voice-warmth");
    assert.deepEqual(auKVal.errors, []);
    assert.deepEqual(auKVal.kernelNames, ["DemoVoiceWarmthKernel"]);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
