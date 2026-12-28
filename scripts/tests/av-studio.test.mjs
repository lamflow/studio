import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { kernels as avKernels } from "../../pipelines/video-av-studio/kernels.mjs";
import {
  AV_SAMPLES,
  getAvSampleAudio,
  computeAudioRmsEnvelope,
  buildAvVideoSubgraphYaml,
  buildAvAudioSubgraphYaml,
  mergeAvDualTelemetry,
  resolveFiniteVideoDuration,
} from "../../web/src/av-studio-controller.js";
import { pickRecordingMimeType, mimeTypeToVideoExt } from "../../web/src/webcam-controller.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STUDIO_ROOT = path.resolve(__dirname, "../..");

function createStudioJsMockCtx(options = {}) {
  const rgbaInputs = {};
  const audioInputs = {};
  const rgbaOutputs = {};
  const audioOutputs = {};
  return {
    setRgbaInput(port, data, width, height) {
      rgbaInputs[port] = { data, width, height };
    },
    setAudioInput(port, data, channels, samples, sampleRate, meta = {}) {
      audioInputs[port] = { data, channels, samples, sampleRate, meta };
    },
    getRgbaOutput(port) {
      return rgbaOutputs[port];
    },
    getAudioOutput(port) {
      return audioOutputs[port];
    },
    readRgba(port) {
      return rgbaInputs[port];
    },
    emitRgba(port, data, width, height) {
      rgbaOutputs[port] = { data, width, height };
    },
    readAudio(port) {
      return audioInputs[port];
    },
    emitAudio(port, data, channels, samples, sampleRate, meta = {}) {
      audioOutputs[port] = { data, channels, samples, sampleRate, meta };
    },
    optionString(key, fallback) {
      return key in options ? String(options[key]) : fallback;
    },
    optionNumber(key, fallback) {
      return key in options ? Number(options[key]) : fallback;
    },
    optionBool(key, fallback) {
      return key in options ? Boolean(options[key]) : fallback;
    },
  };
}

test("built-in AV samples synthesize bounded non-empty audio & RMS envelope", () => {
  assert.equal(AV_SAMPLES.length, 2);
  for (const s of AV_SAMPLES) {
    const clip = getAvSampleAudio(s.id);
    assert.ok(clip.samples instanceof Float32Array);
    assert.equal(clip.sampleRate, 24000);
    assert.ok(clip.samples.length >= 24000 * 3);
    let peak = 0;
    for (let i = 0; i < clip.samples.length; i++) {
      assert.ok(Number.isFinite(clip.samples[i]));
      const a = Math.abs(clip.samples[i]);
      if (a > peak) peak = a;
    }
    assert.ok(peak > 0.1 && peak <= 1.0, "sample " + s.id + " peak=" + peak);
    const env = computeAudioRmsEnvelope(clip.samples, 24000, 30);
    assert.ok(env.length >= 90);
    assert.ok(Math.max(...env) > 0.5);
  }
});

test("video-av-studio kernels: AvVideoStylize transforms RGBA across all 4 styles + reactive HUD", () => {
  const w = 64;
  const h = 36;
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      rgba[idx] = Math.round((x / w) * 220);
      rgba[idx + 1] = Math.round((y / h) * 180);
      rgba[idx + 2] = 140;
      rgba[idx + 3] = 255;
    }
  }

  for (const style of ["cinema", "retro_crt", "duotone", "bw_noir"]) {
    const ctx = createStudioJsMockCtx({
      style,
      intensity: 85,
      audio_reactive: true,
      audio_level: 0.65,
      frame_progress: 0.4,
    });
    ctx.setRgbaInput(0, rgba, w, h);
    avKernels.AvVideoStylize(ctx);
    const out = ctx.getRgbaOutput(0);
    assert.equal(out.width, w);
    assert.equal(out.height, h);
    assert.equal(out.data.length, rgba.length);

    let diffCount = 0;
    for (let i = 0; i < rgba.length; i += 4) {
      if (out.data[i] !== rgba[i] || out.data[i + 1] !== rgba[i + 1] || out.data[i + 2] !== rgba[i + 2]) {
        diffCount++;
      }
      assert.equal(out.data[i + 3], 255);
    }
    assert.ok(diffCount > w * h * 0.5, "style " + style + " should modify image pixels");
  }
});

test("video-av-studio kernels: 3-node Audio DSP chain runs cleanly across all 5 presets", () => {
  const clip = getAvSampleAudio("podcast_reel");
  const slice = clip.samples.slice(0, 24000); // 1 second

  for (const preset of ["podcast", "warm_radio", "deep_host", "chipmunk", "robot"]) {
    const gateCtx = createStudioJsMockCtx({ gate_db: -46 });
    gateCtx.setAudioInput(0, slice, 1, slice.length, 24000, {});
    avKernels.AvAudioNoiseGate(gateCtx);
    const gOut = gateCtx.getAudioOutput(0);
    assert.equal(gOut.samples, slice.length);

    const fxCtx = createStudioJsMockCtx({ preset, pitch_semitones: preset === "robot" ? 2 : 0 });
    fxCtx.setAudioInput(0, gOut.data, gOut.channels, gOut.samples, gOut.sampleRate, gOut.meta);
    avKernels.AvAudioVoiceFx(fxCtx);
    const fOut = fxCtx.getAudioOutput(0);
    assert.equal(fOut.samples, slice.length);

    const masterCtx = createStudioJsMockCtx({ gain_db: 2.5, ceiling_db: -0.8 });
    masterCtx.setAudioInput(0, fOut.data, fOut.channels, fOut.samples, fOut.sampleRate, fOut.meta);
    avKernels.AvAudioMaster(masterCtx);
    const mOut = masterCtx.getAudioOutput(0);
    assert.equal(mOut.samples, slice.length);
    assert.equal(typeof mOut.meta.peak_db, "number");

    let maxAbs = 0;
    let diff = 0;
    for (let i = 0; i < mOut.data.length; i++) {
      assert.ok(Number.isFinite(mOut.data[i]));
      maxAbs = Math.max(maxAbs, Math.abs(mOut.data[i]));
      diff += Math.abs(mOut.data[i] - slice[i]);
    }
    assert.ok(maxAbs <= 0.99, "preset " + preset + " exceeded limiter ceiling: " + maxAbs);
    assert.ok(diff > 1.0, "preset " + preset + " should transform waveform");
  }
});

test("buildAvVideoSubgraphYaml / buildAvAudioSubgraphYaml / mergeAvDualTelemetry produce valid dual-branch metadata", () => {
  const params = {
    video_style: "duotone",
    video_intensity: 78,
    audio_reactive: true,
    audio_preset: "podcast",
    pitch_semitones: 1.5,
    audio_gain_db: 2.0,
    gate_db: -46,
  };
  const vYaml = buildAvVideoSubgraphYaml(params, { audioLevel: 0.42, frameProgress: 0.25 });
  const aYaml = buildAvAudioSubgraphYaml(params);

  assert.match(vYaml, /kernel: AvVideoStylize/);
  assert.match(vYaml, /style: duotone/);
  assert.match(vYaml, new RegExp("audio_level: 0\\.42"));
  assert.match(aYaml, /kernel: AvAudioNoiseGate/);
  assert.match(aYaml, /kernel: AvAudioVoiceFx/);
  assert.match(aYaml, /kernel: AvAudioMaster/);
  assert.match(aYaml, /preset: podcast/);

  const merged = mergeAvDualTelemetry(
    {
      timings: { video_fx: 4.2 },
      steps: 1,
      nodeStats: [{ nodeName: "video_fx", kernelName: "AvVideoStylize", totalProcessUs: 4200 }],
    },
    {
      timings: { a_gate: 2.1, a_fx: 5.3, a_master: 1.8 },
      steps: 3,
      nodeStats: [
        { nodeName: "a_gate", kernelName: "AvAudioNoiseGate", totalProcessUs: 2100 },
        { nodeName: "a_fx", kernelName: "AvAudioVoiceFx", totalProcessUs: 5300 },
        { nodeName: "a_master", kernelName: "AvAudioMaster", totalProcessUs: 1800 },
      ],
      outputMeta: { peak_db: -1.4, duration_sec: 4.5 },
    }
  );
  assert.equal(merged.steps, 4);
  assert.equal(merged.timings.video_fx, 4.2);
  assert.equal(merged.timings.a_fx, 5.3);
  assert.equal(merged.timeline.length, 4);
  assert.equal(merged.timeline[0].id, "video_fx");
  assert.equal(merged.timeline[0].durationMs, 4.2);
  assert.equal(merged.outputMeta.peak_db, -1.4);
});

test("pickRecordingMimeType prefers MP4 (H.264 + AAC/Opus) ahead of WebM", () => {
  const prev = globalThis.MediaRecorder;
  try {
    function MockMediaRecorder() {}
    MockMediaRecorder.isTypeSupported = (mime) =>
      mime === "video/mp4;codecs=avc1.42E01E,opus" || mime === "video/webm;codecs=vp9,opus";
    globalThis.MediaRecorder = MockMediaRecorder;
    const withAudio = pickRecordingMimeType(true);
    assert.equal(withAudio, "video/mp4;codecs=avc1.42E01E,opus");
    assert.equal(mimeTypeToVideoExt(withAudio), "mp4");

    MockMediaRecorder.isTypeSupported = (mime) => mime === "video/webm;codecs=vp9,opus";
    const fallback = pickRecordingMimeType(true);
    assert.equal(fallback, "video/webm;codecs=vp9,opus");
    assert.equal(mimeTypeToVideoExt(fallback), "webm");
  } finally {
    globalThis.MediaRecorder = prev;
  }
});

test("native video-transcode and video-silhouette graphs preserve original audio via MediaMux optional_audio", () => {
  for (const slug of ["video-transcode", "video-silhouette"]) {
    const yaml = fs.readFileSync(path.join(STUDIO_ROOT, "pipelines", slug, "graph.yaml"), "utf8");
    assert.match(yaml, new RegExp("kernel:\\s*MediaMux"), slug + " should route through MediaMux");
    assert.match(yaml, new RegExp("optional_audio:\\s*true"), slug + " should set optional_audio: true for silent-video fallback");
    assert.match(yaml, new RegExp("input_ports:\\s*\\[enc_video,\\s*raw_bytes\\]"), slug + " should feed both enc_video and raw_bytes into MediaMux");
  }
});

test("resolveFiniteVideoDuration handles Chrome MediaRecorder Infinity durations cleanly", () => {
  assert.equal(resolveFiniteVideoDuration(5.2, 5.1, 5.0), 5.2);
  assert.equal(resolveFiniteVideoDuration(Infinity, 3.4, 3.2), 3.4);
  assert.equal(resolveFiniteVideoDuration(Infinity, null, 2.7), 2.7);
  assert.equal(resolveFiniteVideoDuration(NaN, 0, null), 4);
  assert.equal(resolveFiniteVideoDuration(Infinity, null, 0.1), 0.4);
  assert.equal(resolveFiniteVideoDuration(120, null, null), 60);
});

test("all gallery manifests keep featured disabled and voice-changer uses concise title", () => {
  const dirs = fs.readdirSync(path.join(STUDIO_ROOT, "pipelines"), { withFileTypes: true }).filter((d) => d.isDirectory());
  assert.equal(dirs.length, 14);
  for (const d of dirs) {
    const m = JSON.parse(fs.readFileSync(path.join(STUDIO_ROOT, "pipelines", d.name, "manifest.json"), "utf8"));
    assert.equal(Boolean(m.featured), false, d.name + " should keep featured=false for uniform gallery cards");
  }
  const vc = JSON.parse(fs.readFileSync(path.join(STUDIO_ROOT, "pipelines", "voice-changer", "manifest.json"), "utf8"));
  assert.equal(vc.name, "语音变声器");
  assert.equal(vc.nameEn, "Voice Changer");
});
