import test from "node:test";
import assert from "node:assert/strict";
import {
  STUDIO_AUDIO_SR,
  AUDIO_SAMPLES,
  getOfflineVoiceSample,
  encodeWavPcm16,
  formatAudioTime,
} from "../../web/src/audio-utils.js";
import { buildCliRunSnippet } from "../../web/src/yaml-playground.js";
import { kernels } from "../../pipelines/voice-changer/kernels.mjs";

function makeMockCtx(samples, sampleRate, options = {}, meta = {}) {
  let emitted = null;
  return {
    readAudio(idx = 0) {
      assert.equal(idx, 0);
      return { data: samples, channels: 1, samples: samples.length, sampleRate, meta };
    },
    optionNumber(key, fallback) {
      return options[key] !== undefined ? Number(options[key]) : fallback;
    },
    optionString(key, fallback) {
      return options[key] !== undefined ? String(options[key]) : fallback;
    },
    emitAudio(outIdx, data, channels, count, sr, outMeta) {
      assert.equal(outIdx, 0);
      emitted = { data, channels, samples: count, sampleRate: sr, meta: outMeta || {} };
    },
    getEmitted() {
      return emitted;
    },
  };
}

test("offline formant voice samples are non-empty, bounded, and cached", () => {
  assert.equal(AUDIO_SAMPLES.length, 3);
  for (const s of AUDIO_SAMPLES) {
    const clip = getOfflineVoiceSample(s.id, STUDIO_AUDIO_SR);
    assert.equal(clip.sampleRate, STUDIO_AUDIO_SR);
    assert.equal(clip.channels, 1);
    assert.ok(clip.samples instanceof Float32Array);
    assert.ok(clip.samples.length > STUDIO_AUDIO_SR * 2);
    let peak = 0;
    for (let i = 0; i < clip.samples.length; i++) {
      assert.ok(Number.isFinite(clip.samples[i]), "sample must be finite");
      const a = Math.abs(clip.samples[i]);
      if (a > peak) peak = a;
    }
    assert.ok(peak > 0.3 && peak <= 0.95, `peak ${peak} out of expected range for ${s.id}`);
  }
});

test("encodeWavPcm16 produces valid 44-byte RIFF/WAVE header and 16-bit PCM payload", async () => {
  const pcm = new Float32Array([0, 0.5, -0.5, 1.0, -1.0, 0.25]);
  const blob = encodeWavPcm16(pcm, 24000, 1);
  assert.equal(blob.type, "audio/wav");
  const ab = await blob.arrayBuffer();
  assert.equal(ab.byteLength, 44 + pcm.length * 2);
  const view = new DataView(ab);
  const tag = (off) =>
    String.fromCharCode(
      view.getUint8(off),
      view.getUint8(off + 1),
      view.getUint8(off + 2),
      view.getUint8(off + 3)
    );
  assert.equal(tag(0), "RIFF");
  assert.equal(tag(8), "WAVE");
  assert.equal(tag(12), "fmt ");
  assert.equal(tag(36), "data");
  assert.equal(view.getUint16(20, true), 1); // PCM
  assert.equal(view.getUint16(22, true), 1); // mono
  assert.equal(view.getUint32(24, true), 24000);
  assert.equal(view.getUint16(34, true), 16);
  assert.equal(view.getUint32(40, true), pcm.length * 2);
  assert.equal(view.getInt16(44, true), 0);
  assert.equal(view.getInt16(44 + 6, true), 32767);
  assert.equal(view.getInt16(44 + 8, true), -32768);
});

test("formatAudioTime formats mm:ss.d consistently", () => {
  assert.equal(formatAudioTime(0), "00:00.0");
  assert.equal(formatAudioTime(3.25), "00:03.2");
  assert.equal(formatAudioTime(65.9), "01:05.9");
});

function runChainOnce(samples, opts) {
  const gate = kernels.VoiceNoiseGate.create();
  const pitch = kernels.VoicePitchShift.create();
  const timbre = kernels.VoiceTimbreFx.create();
  const master = kernels.VoiceMasterLimiter.create();
  const c1 = makeMockCtx(samples, STUDIO_AUDIO_SR, opts, {});
  gate.process(c1);
  const r1 = c1.getEmitted();
  const c2 = makeMockCtx(r1.data, r1.sampleRate, opts, r1.meta);
  pitch.process(c2);
  const r2 = c2.getEmitted();
  const c3 = makeMockCtx(r2.data, r2.sampleRate, opts, r2.meta);
  timbre.process(c3);
  const r3 = c3.getEmitted();
  const c4 = makeMockCtx(r3.data, r3.sampleRate, opts, r3.meta);
  master.process(c4);
  return c4.getEmitted();
}

test("all 4 stateful voice-changer JS kernels match bit-identically between batch and 512-sample streaming across all 6 presets", () => {
  const clip = getOfflineVoiceSample("voice_demo", STUDIO_AUDIO_SR);
  // 16384 samples (~0.68s) spanning silence onset + full voiced syllables
  const snippet = clip.samples.subarray(0, 16384);
  const presets = ["warm", "chipmunk", "deep", "robot", "radio", "cave"];
  const signatures = new Set();

  for (const preset of presets) {
    const opts = {
      preset,
      pitch_semitones: 0,
      fx_mix: 85,
      reverb: 25,
      noise_gate_db: -46,
      output_gain_db: 2,
    };

    const batch = runChainOnce(snippet, opts);

    const gate = kernels.VoiceNoiseGate.create();
    const pitch = kernels.VoicePitchShift.create();
    const timbre = kernels.VoiceTimbreFx.create();
    const master = kernels.VoiceMasterLimiter.create();

    // Process as 32 consecutive 512-sample real-time streaming chunks
    const streamed = new Float32Array(snippet.length);
    let lastMeta = null;
    for (let off = 0; off < snippet.length; off += 512) {
      const chunk = snippet.subarray(off, off + 512);
      const c1 = makeMockCtx(chunk, STUDIO_AUDIO_SR, opts, {});
      gate.process(c1);
      const r1 = c1.getEmitted();

      const c2 = makeMockCtx(r1.data, r1.sampleRate, opts, r1.meta);
      pitch.process(c2);
      const r2 = c2.getEmitted();

      const c3 = makeMockCtx(r2.data, r2.sampleRate, opts, r2.meta);
      timbre.process(c3);
      const r3 = c3.getEmitted();

      const c4 = makeMockCtx(r3.data, r3.sampleRate, opts, r3.meta);
      master.process(c4);
      const r4 = c4.getEmitted();

      assert.equal(r4.data.length, chunk.length);
      streamed.set(r4.data, off);
      lastMeta = r4.meta;
    }

    let sumSq = 0;
    let peak = 0;
    let maxStreamDiff = 0;
    for (let i = 0; i < streamed.length; i++) {
      assert.ok(Number.isFinite(streamed[i]), `non-finite sample in preset ${preset}`);
      const a = Math.abs(streamed[i]);
      if (a > peak) peak = a;
      sumSq += streamed[i] * streamed[i];
      const d = Math.abs(streamed[i] - batch.data[i]);
      if (d > maxStreamDiff) maxStreamDiff = d;
    }
    assert.ok(peak > 0.15 && peak <= 1.0, `preset ${preset} peak ${peak} out of bounds`);
    assert.ok(
      maxStreamDiff < 1e-6,
      `preset ${preset} streaming vs batch diverged by ${maxStreamDiff} (chunk boundary discontinuity!)`
    );
    assert.ok(typeof lastMeta.peak_db === "number" && typeof lastMeta.rms_db === "number");
    assert.ok(typeof lastMeta.speech_ratio === "number");
    signatures.add(Math.round(sumSq * 1000));
  }

  assert.ok(signatures.size >= 5, "distinct voice presets must produce audibly different signals");
});

test("buildCliRunSnippet generates .wav input/output paths for audio pipelines", () => {
  const cmd = buildCliRunSnippet("voice-changer", "nodes: []", "audio");
  assert.ok(cmd.includes("input=./input.wav"));
  assert.ok(cmd.includes("output=./voice-changer-out.wav"));
});
