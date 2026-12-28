/**
 * LMFlow Studio Browser Video + Audio Controller (/studio/video-av-studio)
 *
 * Runs a complete dual-branch Video + Audio LMFlow pipeline 100% inside the browser
 * (ZERO lmflow studio server required):
 *  - Video branch: AvVideoStylize executed per frame inside lmflow::Graph WASM
 *  - Audio branch: AvAudioNoiseGate -> AvAudioVoiceFx -> AvAudioMaster in lmflow::Graph WASM
 *  - Audio-reactive coupling: per-frame RMS energy from the processed audio branch feeds
 *    the video branch's live audio_level option
 *  - Synced playback & real MP4/WebM export via Web Audio + Canvas MediaRecorder
 */

import {
  STUDIO_AUDIO_SR,
  getOfflineVoiceSample,
  decodeAudioFileToMonoPcm,
  formatAudioTime,
} from "./audio-utils.js";
import { pickRecordingMimeType, mimeTypeToVideoExt } from "./webcam-controller.js";

export const AV_SAMPLES = [
  { id: "podcast_reel", label: "🎙️ 播客演播室", labelEn: "🎙️ Podcast Reel", durationSec: 4.2, width: 640, height: 360 },
  { id: "neon_synth", label: "🌃 霓虹音乐短片", labelEn: "🌃 Neon Synth Clip", durationSec: 4.2, width: 640, height: 360 },
];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function synthesizeNeonSynthAudio(durationSec = 4.2, sr = STUDIO_AUDIO_SR) {
  const total = Math.round(durationSec * sr);
  const out = new Float32Array(total);
  const twoPi = Math.PI * 2;
  const notes = [220, 261.63, 329.63, 392.0, 440.0, 392.0, 329.63, 293.66];
  const beatDur = 0.2625;
  let phase1 = 0;
  let phase2 = 0;
  let bassPhase = 0;
  let lp = 0;
  for (let i = 0; i < total; i++) {
    const t = i / sr;
    const step = Math.floor(t / beatDur);
    const stepU = (t % beatDur) / beatDur;
    const freq = notes[step % notes.length];
    const bassFreq = step % 8 < 4 ? 110 : 87.31;
    phase1 += (twoPi * freq) / sr;
    phase2 += (twoPi * (freq * 1.005)) / sr;
    bassPhase += (twoPi * bassFreq) / sr;
    const saw1 = 2 * ((phase1 / twoPi) % 1) - 1;
    const saw2 = 2 * ((phase2 / twoPi) % 1) - 1;
    const env = Math.exp(-stepU * 4.2) * Math.min(1, stepU / 0.04);
    const synth = (saw1 + saw2) * 0.28 * env;
    const alpha = 0.08 + 0.14 * env;
    lp += alpha * (synth - lp);
    const kickU = (t % (beatDur * 2)) / (beatDur * 2);
    const kickFreq = 52 + 88 * Math.exp(-kickU * 26);
    const kick = Math.sin(twoPi * kickFreq * kickU * beatDur * 2) * Math.exp(-kickU * 11) * 0.42;
    const bass = Math.sin(bassPhase) * 0.24 * (0.6 + 0.4 * (1 - stepU));
    const fadeOut = t > durationSec - 0.25 ? clamp((durationSec - t) / 0.25, 0, 1) : 1;
    out[i] = clamp((lp * 1.25 + bass + kick) * fadeOut, -0.92, 0.92);
  }
  return out;
}

export function getAvSampleAudio(sampleId = "podcast_reel", sr = STUDIO_AUDIO_SR) {
  if (sampleId === "neon_synth") {
    const samples = synthesizeNeonSynthAudio(4.2, sr);
    return { id: sampleId, samples, sampleRate: sr, channels: 1, durationSec: samples.length / sr };
  }
  const base = getOfflineVoiceSample("voice_demo", sr);
  const total = Math.round(4.2 * sr);
  const samples = new Float32Array(total);
  samples.set(base.samples.subarray(0, Math.min(base.samples.length, total)), 0);
  const tailSrc = getOfflineVoiceSample("radio_callout", sr).samples;
  const tailOffset = Math.round(3.15 * sr);
  const tailLen = Math.min(total - tailOffset, Math.round(0.95 * sr), tailSrc.length);
  for (let i = 0; i < tailLen; i++) {
    const fade = i > tailLen - 2400 ? (tailLen - i) / 2400 : 1;
    samples[tailOffset + i] = clamp(samples[tailOffset + i] + tailSrc[i] * 0.85 * fade, -0.92, 0.92);
  }
  return { id: sampleId, samples, sampleRate: sr, channels: 1, durationSec: samples.length / sr };
}

export function drawAvSampleFrame(sampleId, canvas, tSec, durationSec, audioLevel = 0.25) {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const p = durationSec > 0 ? clamp(tSec / durationSec, 0, 1) : 0;
  const lvl = clamp(audioLevel, 0, 1);

  if (sampleId === "neon_synth") {
    const sky = ctx.createLinearGradient(0, 0, 0, h * 0.62);
    sky.addColorStop(0, "#09061d");
    sky.addColorStop(0.55, "#2b1055");
    sky.addColorStop(1, "#c0266d");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(255,255,255,0.75)";
    for (let i = 0; i < 36; i++) {
      const sx = (((i * 97 + 31) % 100) / 100) * w;
      const sy = (((i * 53 + 17) % 100) / 100) * h * 0.44;
      const r = (i % 3 === 0 ? 1.8 : 1.1) + Math.sin(tSec * 3 + i) * 0.4;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(0.5, r), 0, Math.PI * 2);
      ctx.fill();
    }
    const sunX = w * 0.5;
    const sunY = h * 0.44;
    const sunR = h * (0.21 + lvl * 0.045);
    const sunGrad = ctx.createLinearGradient(sunX, sunY - sunR, sunX, sunY + sunR);
    sunGrad.addColorStop(0, "#fde047");
    sunGrad.addColorStop(0.55, "#fb7185");
    sunGrad.addColorStop(1, "#a21caf");
    ctx.save();
    ctx.beginPath();
    ctx.arc(sunX, sunY, sunR, 0, Math.PI * 2);
    ctx.fillStyle = sunGrad;
    ctx.fill();
    ctx.fillStyle = "#2b1055";
    for (let k = 0; k < 5; k++) {
      const sy = sunY + sunR * (0.14 + k * 0.16);
      ctx.fillRect(sunX - sunR, sy, sunR * 2, 2 + k * 1.4);
    }
    ctx.restore();
    const horizonY = h * 0.58;
    const floorGrad = ctx.createLinearGradient(0, horizonY, 0, h);
    floorGrad.addColorStop(0, "#190a32");
    floorGrad.addColorStop(1, "#050714");
    ctx.fillStyle = floorGrad;
    ctx.fillRect(0, horizonY, w, h - horizonY);
    ctx.strokeStyle = "rgba(56, 189, 248, " + (0.42 + lvl * 0.4).toFixed(3) + ")";
    ctx.lineWidth = 1.4;
    const scroll = (tSec * 1.8) % 1;
    for (let i = 0; i < 9; i++) {
      const u = (i + scroll) / 9;
      const y = horizonY + Math.pow(u, 1.85) * (h - horizonY);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    for (let j = -7; j <= 7; j++) {
      ctx.beginPath();
      ctx.moveTo(w * 0.5 + j * 16, horizonY);
      ctx.lineTo(w * 0.5 + j * 115, h);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(251, 191, 36, " + (0.28 + lvl * 0.55).toFixed(3) + ")";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(sunX, sunY, sunR + 12 + lvl * 22, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "rgba(15, 23, 42, 0.68)";
    ctx.fillRect(18, 16, 200, 28);
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText("LMFLOW A/V · " + formatAudioTime(tSec), 28, 34);
    return;
  }

  const bg = ctx.createRadialGradient(w * 0.36, h * 0.34, 24, w * 0.5, h * 0.5, w * 0.72);
  bg.addColorStop(0, "#1e293b");
  bg.addColorStop(0.55, "#0f172a");
  bg.addColorStop(1, "#070b14");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const warmGlow = ctx.createRadialGradient(w * 0.24, h * 0.3, 10, w * 0.24, h * 0.3, w * 0.38);
  warmGlow.addColorStop(0, "rgba(245, 158, 11, " + (0.24 + lvl * 0.18).toFixed(3) + ")");
  warmGlow.addColorStop(1, "rgba(245, 158, 11, 0)");
  ctx.fillStyle = warmGlow;
  ctx.fillRect(0, 0, w, h);

  const coolGlow = ctx.createRadialGradient(w * 0.8, h * 0.28, 10, w * 0.8, h * 0.28, w * 0.35);
  coolGlow.addColorStop(0, "rgba(56, 189, 248, " + (0.2 + lvl * 0.16).toFixed(3) + ")");
  coolGlow.addColorStop(1, "rgba(56, 189, 248, 0)");
  ctx.fillStyle = coolGlow;
  ctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 14; i++) {
    const bx = ((i * 83 + tSec * (14 + (i % 4) * 5)) % (w + 40)) - 20;
    const by = ((i * 61 + Math.sin(tSec * 1.4 + i) * 18) % (h * 0.78)) + 12;
    const br = 3 + (i % 4) * 2.2;
    ctx.fillStyle = i % 2 === 0 ? "rgba(251, 191, 36, 0.16)" : "rgba(52, 211, 153, 0.14)";
    ctx.beginPath();
    ctx.arc(bx, by, br, 0, Math.PI * 2);
    ctx.fill();
  }

  const cx = w * 0.34;
  const cy = h * 0.47;
  for (let r = 0; r < 3; r++) {
    const phase = (tSec * 1.1 + r * 0.33) % 1;
    const radius = 36 + phase * (72 + lvl * 42);
    const alpha = (1 - phase) * (0.28 + lvl * 0.45);
    ctx.strokeStyle = "rgba(52, 211, 153, " + alpha.toFixed(3) + ")";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.save();
  ctx.fillStyle = "#1e293b";
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.roundRect(cx - 20, cy - 42, 40, 62, 20);
  ctx.fill();
  ctx.stroke();
  ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
  ctx.lineWidth = 1.6;
  for (let gy = cy - 28; gy <= cy + 4; gy += 7) {
    ctx.beginPath();
    ctx.moveTo(cx - 12, gy);
    ctx.lineTo(cx + 12, gy);
    ctx.stroke();
  }
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(cx, cy + 4, 29, 0.12 * Math.PI, 0.88 * Math.PI);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx, cy + 33);
  ctx.lineTo(cx, cy + 56);
  ctx.moveTo(cx - 24, cy + 56);
  ctx.lineTo(cx + 24, cy + 56);
  ctx.stroke();
  ctx.restore();

  const tx = w * 0.53;
  const blink = 0.55 + 0.45 * Math.sin(tSec * 6.0);
  ctx.fillStyle = "rgba(239, 68, 68, " + (0.22 + blink * 0.16).toFixed(2) + ")";
  ctx.beginPath();
  ctx.roundRect(tx, h * 0.25, 114, 24, 12);
  ctx.fill();
  ctx.fillStyle = "rgba(248, 113, 113, " + (0.7 + blink * 0.3).toFixed(2) + ")";
  ctx.beginPath();
  ctx.arc(tx + 14, h * 0.25 + 12, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#fecaca";
  ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("ON AIR · A/V", tx + 24, h * 0.25 + 16);
  ctx.fillStyle = "#f8fafc";
  ctx.font = "700 24px system-ui, -apple-system, sans-serif";
  ctx.fillText("LMFlow Studio", tx, h * 0.43);
  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 13px system-ui, -apple-system, sans-serif";
  ctx.fillText("Video + Audio WASM Graph", tx, h * 0.51);
  ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
  ctx.beginPath();
  ctx.roundRect(tx, h * 0.58, 224, 32, 8);
  ctx.fill();
  ctx.strokeStyle = "rgba(52, 211, 153, 0.35)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = "#6ee7b7";
  ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("TC " + formatAudioTime(tSec) + " / " + formatAudioTime(durationSec) + "  " + Math.round(p * 100) + "%", tx + 12, h * 0.58 + 20);
}

export function computeAudioRmsEnvelope(samples, sampleRate, binsPerSec = 30) {
  if (!samples || !samples.length || !sampleRate) return new Float32Array(0);
  const binSize = Math.max(1, Math.floor(sampleRate / binsPerSec));
  const numBins = Math.max(1, Math.ceil(samples.length / binSize));
  const env = new Float32Array(numBins);
  let maxVal = 0.05;
  for (let b = 0; b < numBins; b++) {
    const start = b * binSize;
    const end = Math.min(samples.length, start + binSize);
    let sumSq = 0;
    for (let i = start; i < end; i++) {
      const s = samples[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, end - start));
    env[b] = rms;
    if (rms > maxVal) maxVal = rms;
  }
  const norm = 1 / maxVal;
  for (let b = 0; b < numBins; b++) {
    env[b] = clamp(env[b] * norm, 0, 1);
  }
  return env;
}

export function sampleEnvelopeAt(envelope, tSec, binsPerSec = 30) {
  if (!envelope || !envelope.length) return 0.12;
  const idx = clamp(Math.floor(Math.max(0, tSec) * binsPerSec), 0, envelope.length - 1);
  return envelope[idx];
}

export function buildAvVideoSubgraphYaml(params, { audioLevel = 0.35, frameProgress = 0 } = {}) {
  const style = String(params?.video_style || "cinema");
  const intensity = Number(params?.video_intensity ?? 80);
  const reactive = Boolean(params?.audio_reactive ?? true);
  const lvl = Number(clamp(audioLevel, 0, 1).toFixed(3));
  const prog = Number(clamp(frameProgress, 0, 1).toFixed(4));
  return [
    "stats: full",
    "executors:",
    "  - { name: video_wasm, type: DelegatingExecutor }",
    "input_ports: [rgba]",
    "output_ports: [out]",
    "nodes:",
    "  - name: video_fx",
    "    kernel: AvVideoStylize",
    "    executor: video_wasm",
    "    input_ports: [rgba]",
    "    output_ports: [out]",
    "    options:",
    "      style: " + style,
    "      intensity: " + intensity,
    "      audio_reactive: " + reactive,
    "      audio_level: " + lvl,
    "      frame_progress: " + prog,
  ].join("\n");
}

export function buildAvAudioSubgraphYaml(params) {
  const gateDb = Number(params?.gate_db ?? -46);
  const preset = String(params?.audio_preset || "podcast");
  const pitch = Number(params?.pitch_semitones ?? 0);
  const gainDb = Number(params?.audio_gain_db ?? 0);
  return [
    "stats: full",
    "executors:",
    "  - { name: audio_wasm, type: DelegatingExecutor }",
    "input_ports: [audio]",
    "output_ports: [out]",
    "nodes:",
    "  - name: a_gate",
    "    kernel: AvAudioNoiseGate",
    "    executor: audio_wasm",
    "    input_ports: [audio]",
    "    output_ports: [clean_audio]",
    "    options:",
    "      gate_db: " + gateDb,
    "  - name: a_fx",
    "    kernel: AvAudioVoiceFx",
    "    executor: audio_wasm",
    "    input_ports: [clean_audio]",
    "    output_ports: [fx_audio]",
    "    options:",
    "      preset: " + preset,
    "      pitch_semitones: " + pitch,
    "  - name: a_master",
    "    kernel: AvAudioMaster",
    "    executor: audio_wasm",
    "    input_ports: [fx_audio]",
    "    output_ports: [out]",
    "    options:",
    "      gain_db: " + gainDb,
    "      ceiling_db: -0.8",
  ].join("\n");
}

export function mergeAvDualTelemetry(videoRes, audioRes) {
  const timings = { ...(videoRes?.timings || {}), ...(audioRes?.timings || {}) };
  const nodeStats = [
    ...(Array.isArray(videoRes?.nodeStats) ? videoRes.nodeStats : []),
    ...(Array.isArray(audioRes?.nodeStats) ? audioRes.nodeStats : []),
  ];
  const timeline = [];
  let cursor = 0;
  for (const s of nodeStats) {
    const dur = Number((Number(s.totalProcessUs || 0) / 1000).toFixed(2));
    timeline.push({
      id: s.nodeName,
      label: s.nodeName,
      kernel: s.kernelName || s.nodeName,
      startMs: Number(cursor.toFixed(2)),
      durationMs: dur,
      backend: "js",
    });
    cursor += dur;
  }
  return {
    timings,
    nodeStats,
    timeline,
    steps: Number(videoRes?.steps || 0) + Number(audioRes?.steps || 0),
    outputMeta: audioRes?.outputMeta || {},
  };
}

export function resolveFiniteVideoDuration(videoDuration, extractedAudioSec = null, fallbackDurationSec = null) {
  if (Number.isFinite(videoDuration) && videoDuration > 0.05) {
    return clamp(videoDuration, 0.4, 60);
  }
  if (Number.isFinite(extractedAudioSec) && extractedAudioSec > 0.05) {
    return clamp(extractedAudioSec, 0.4, 60);
  }
  if (Number.isFinite(fallbackDurationSec) && fallbackDurationSec > 0.05) {
    return clamp(fallbackDurationSec, 0.4, 60);
  }
  return 4;
}

export class AvStudioController {
  constructor({ displayCanvas, onTimeUpdate = null, onPlayState = null } = {}) {
    this.displayCanvas = displayCanvas;
    this.rawCanvas = document.createElement("canvas");
    this.rawCanvas.width = 640;
    this.rawCanvas.height = 360;
    this.onTimeUpdate = onTimeUpdate;
    this.onPlayState = onPlayState;
    this.sourceKind = "sample";
    this.sampleId = "podcast_reel";
    this.videoEl = null;
    this.videoObjectUrl = null;
    this.videoFileName = "";
    this.width = 640;
    this.height = 360;
    this.durationSec = 4.2;
    this.originalVideoAudio = null;
    this.audioSourceKind = "sample";
    this.audioLabel = "";
    this.rawAudio = null;
    this.audioSampleRate = STUDIO_AUDIO_SR;
    this.processedAudio = null;
    this.audioEnvelope = new Float32Array(0);
    this.origEnvelope = new Float32Array(0);
    this.playing = false;
    this.exporting = false;
    this.viewMode = "processed";
    this.currentTime = 0;
    this.playCtx = null;
    this.playSource = null;
    this.playStartWall = 0;
    this.playStartOffset = 0;
    this.rafId = 0;
    this.frameBusy = false;
    this.lastVideoTelemetry = null;
    this.lastAudioTelemetry = null;
    this.micStream = null;
    this.micRecorder = null;
    this.micChunks = [];
    this.micRecording = false;
    this.camStream = null;
    this.camVideoEl = null;
    this.camRecorder = null;
    this.camChunks = [];
    this.camRecording = false;
    this.camWithAudio = false;
    this.camRafId = 0;
    this.camStartWall = 0;
    this.camPreviewWidth = 640;
    this.camPreviewHeight = 360;
  }

  getActiveAudioSamples() {
    if (this.viewMode === "original") return this.rawAudio;
    return this.processedAudio || this.rawAudio;
  }

  getActiveEnvelope() {
    if (this.viewMode === "original") return this.origEnvelope;
    return this.audioEnvelope.length ? this.audioEnvelope : this.origEnvelope;
  }

  loadSample(sampleId = "podcast_reel") {
    this.stop();
    if (this.camRecording) this.stopCameraCapture({ discard: true }).catch(() => {});
    this._releaseVideoEl();
    const spec = AV_SAMPLES.find((s) => s.id === sampleId) || AV_SAMPLES[0];
    this.sourceKind = "sample";
    this.sampleId = spec.id;
    this.videoFileName = "";
    this.width = spec.width;
    this.height = spec.height;
    this.durationSec = spec.durationSec;
    this._resizeCanvases(this.width, this.height);
    const clip = getAvSampleAudio(spec.id, STUDIO_AUDIO_SR);
    this.originalVideoAudio = clip;
    this.audioSourceKind = "sample";
    this.audioLabel = spec.id;
    this.rawAudio = clip.samples;
    this.audioSampleRate = clip.sampleRate;
    this.processedAudio = null;
    this.origEnvelope = computeAudioRmsEnvelope(this.rawAudio, this.audioSampleRate);
    this.audioEnvelope = new Float32Array(0);
    this.currentTime = 0;
    return { width: this.width, height: this.height, durationSec: this.durationSec, hasAudio: true };
  }

  async loadVideoFile(file, { fallbackDurationSec = null } = {}) {
    this.stop();
    if (this.camRecording) await this.stopCameraCapture({ discard: true }).catch(() => {});
    this._releaseVideoEl();
    const url = URL.createObjectURL(file);
    const video = document.createElement("video");
    video.src = url;
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    await new Promise((resolve, reject) => {
      const onLoaded = () => { cleanup(); resolve(); };
      const onError = () => { cleanup(); reject(new Error("无法解码此视频文件，请确认是浏览器支持的 MP4 / WebM / MOV")); };
      const cleanup = () => {
        video.removeEventListener("loadedmetadata", onLoaded);
        video.removeEventListener("error", onError);
      };
      video.addEventListener("loadedmetadata", onLoaded);
      video.addEventListener("error", onError);
    });
    const natW = video.videoWidth || 640;
    const natH = video.videoHeight || 360;
    const scale = natW > 640 ? 640 / natW : 1;
    const w = Math.max(160, Math.round((natW * scale) / 2) * 2);
    const h = Math.max(120, Math.round((natH * scale) / 2) * 2);
    const initialDur = resolveFiniteVideoDuration(video.duration, null, fallbackDurationSec);
    let extracted = null;
    try {
      const ab = await file.arrayBuffer();
      const clip = await decodeAudioFileToMonoPcm(ab, {
        targetSampleRate: STUDIO_AUDIO_SR,
        maxDurationSec: Math.min(60, Math.ceil(Math.max(initialDur, fallbackDurationSec || 0)) + 2),
      });
      if (clip && clip.samples && clip.samples.length > 0) extracted = clip;
    } catch {
      extracted = null;
    }
    const durationSec = resolveFiniteVideoDuration(video.duration, extracted?.durationSec, fallbackDurationSec);
    this.videoEl = video;
    this.videoObjectUrl = url;
    this.sourceKind = "file";
    this.videoFileName = file.name || "video.mp4";
    this.width = w;
    this.height = h;
    this.durationSec = durationSec;
    this._resizeCanvases(w, h);
    this.currentTime = 0;
    await this._seekVideoElement(0.01);
    this.originalVideoAudio = extracted;
    if (extracted) {
      this.audioSourceKind = "video";
      this.audioLabel = file.name;
      this.rawAudio = extracted.samples;
      this.audioSampleRate = extracted.sampleRate;
      this.origEnvelope = computeAudioRmsEnvelope(this.rawAudio, this.audioSampleRate);
    } else {
      this.audioSourceKind = "none";
      this.audioLabel = "";
      this.rawAudio = null;
      this.origEnvelope = new Float32Array(0);
    }
    this.processedAudio = null;
    this.audioEnvelope = new Float32Array(0);
    return { width: w, height: h, durationSec, hasAudio: Boolean(extracted), audioDurationSec: extracted?.durationSec || 0 };
  }

  async loadAudioFile(file) {
    this.stop();
    const ab = await file.arrayBuffer();
    const clip = await decodeAudioFileToMonoPcm(ab, { targetSampleRate: STUDIO_AUDIO_SR, maxDurationSec: 60 });
    this.audioSourceKind = "dub_file";
    this.audioLabel = file.name || "dub.wav";
    this.rawAudio = clip.samples;
    this.audioSampleRate = clip.sampleRate;
    this.processedAudio = null;
    this.origEnvelope = computeAudioRmsEnvelope(this.rawAudio, this.audioSampleRate);
    this.audioEnvelope = new Float32Array(0);
    return clip;
  }

  restoreOriginalAudio() {
    this.stop();
    if (!this.originalVideoAudio) return false;
    this.audioSourceKind = this.sourceKind === "sample" ? "sample" : "video";
    this.audioLabel = this.sourceKind === "sample" ? this.sampleId : this.videoFileName;
    this.rawAudio = this.originalVideoAudio.samples;
    this.audioSampleRate = this.originalVideoAudio.sampleRate;
    this.processedAudio = null;
    this.origEnvelope = computeAudioRmsEnvelope(this.rawAudio, this.audioSampleRate);
    this.audioEnvelope = new Float32Array(0);
    return true;
  }

  async startCameraCapture({ onTick = null } = {}) {
    this.stop();
    if (this.micRecording) await this.stopMicDub().catch(() => {});
    if (this.camRecording) return { withAudio: this.camWithAudio, width: this.camPreviewWidth, height: this.camPreviewHeight };
    if (!navigator?.mediaDevices?.getUserMedia || typeof window.MediaRecorder !== "function") {
      throw new Error("当前浏览器不支持摄像头音视频录制");
    }
    const videoConstraints = { width: { ideal: 640 }, height: { ideal: 360 }, facingMode: "user" };
    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch {
      stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
    }
    const hasAudio = stream.getAudioTracks().length > 0;
    const camVideo = document.createElement("video");
    camVideo.srcObject = stream;
    camVideo.muted = true;
    camVideo.playsInline = true;
    await new Promise((resolve) => {
      const done = () => {
        camVideo.removeEventListener("loadedmetadata", done);
        clearTimeout(timer);
        resolve();
      };
      const timer = setTimeout(done, 800);
      camVideo.addEventListener("loadedmetadata", done, { once: true });
    });
    try { await camVideo.play(); } catch {}
    const natW = camVideo.videoWidth || 640;
    const natH = camVideo.videoHeight || 360;
    const scale = natW > 640 ? 640 / natW : 1;
    const w = Math.max(160, Math.round((natW * scale) / 2) * 2);
    const h = Math.max(120, Math.round((natH * scale) / 2) * 2);
    this.camPreviewWidth = w;
    this.camPreviewHeight = h;
    if (this.displayCanvas) {
      this.displayCanvas.width = w;
      this.displayCanvas.height = h;
    }
    const mimeType = pickRecordingMimeType(hasAudio);
    const recOpts = mimeType
      ? { mimeType, videoBitsPerSecond: 2_500_000, ...(hasAudio ? { audioBitsPerSecond: 128_000 } : {}) }
      : { videoBitsPerSecond: 2_500_000 };
    const rec = new window.MediaRecorder(stream, recOpts);
    this.camStream = stream;
    this.camVideoEl = camVideo;
    this.camRecorder = rec;
    this.camChunks = [];
    this.camRecording = true;
    this.camWithAudio = hasAudio;
    this.camStartWall = performance.now();
    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) this.camChunks.push(ev.data);
    };
    rec.start(200);
    const drawLoop = () => {
      if (!this.camRecording) return;
      if (this.displayCanvas && this.camVideoEl && this.camVideoEl.readyState >= 2) {
        const ctx = this.displayCanvas.getContext("2d");
        if (ctx) {
          ctx.save();
          ctx.translate(this.displayCanvas.width, 0);
          ctx.scale(-1, 1);
          ctx.drawImage(this.camVideoEl, 0, 0, this.displayCanvas.width, this.displayCanvas.height);
          ctx.restore();
        }
      }
      const elapsedSec = Math.max(0, (performance.now() - this.camStartWall) / 1000);
      onTick?.(elapsedSec, hasAudio, w, h);
      this.camRafId = requestAnimationFrame(drawLoop);
    };
    this.camRafId = requestAnimationFrame(drawLoop);
    return { withAudio: hasAudio, width: w, height: h };
  }

  async stopCameraCapture({ discard = false } = {}) {
    if (!this.camRecording || !this.camRecorder) return null;
    const rec = this.camRecorder;
    const stream = this.camStream;
    const camVideo = this.camVideoEl;
    const hasAudio = this.camWithAudio;
    const elapsedSec = Math.max(0.4, (performance.now() - this.camStartWall) / 1000);
    this.camRecording = false;
    this.camRecorder = null;
    this.camStream = null;
    this.camVideoEl = null;
    if (this.camRafId) {
      cancelAnimationFrame(this.camRafId);
      this.camRafId = 0;
    }
    const blob = await new Promise((resolve) => {
      rec.onstop = () => {
        const mime = rec.mimeType || (hasAudio ? "video/webm" : "video/webm");
        resolve(new Blob(this.camChunks, { type: mime }));
      };
      try {
        if (rec.state !== "inactive") rec.stop();
        else resolve(new Blob(this.camChunks, { type: rec.mimeType || "video/webm" }));
      } catch {
        resolve(null);
      }
    });
    if (camVideo) {
      try { camVideo.pause(); camVideo.srcObject = null; } catch {}
    }
    if (stream) {
      for (const t of stream.getTracks()) { try { t.stop(); } catch {} }
    }
    this.camChunks = [];
    if (discard || !blob || blob.size === 0) return null;
    const mime = blob.type || "video/webm";
    const ext = mimeTypeToVideoExt(mime);
    const fileName = "camera-clip-" + elapsedSec.toFixed(1) + "s." + ext;
    const file = typeof File === "function" ? new File([blob], fileName, { type: mime }) : Object.assign(blob, { name: fileName });
    return { file, blob, mime, ext, durationSec: elapsedSec, hasAudio };
  }

  async startMicDub() {
    this.stop();
    if (this.camRecording) await this.stopCameraCapture({ discard: true }).catch(() => {});
    if (this.micRecording) return;
    if (!navigator?.mediaDevices?.getUserMedia) {
      throw new Error("当前浏览器不支持麦克风录制");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: false,
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const rec = new window.MediaRecorder(stream);
    this.micStream = stream;
    this.micRecorder = rec;
    this.micChunks = [];
    this.micRecording = true;
    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) this.micChunks.push(ev.data);
    };
    rec.start(200);
  }

  async stopMicDub() {
    if (!this.micRecording || !this.micRecorder) return null;
    const rec = this.micRecorder;
    const stream = this.micStream;
    this.micRecording = false;
    this.micRecorder = null;
    this.micStream = null;
    const blob = await new Promise((resolve) => {
      rec.onstop = () => {
        const mime = rec.mimeType || "audio/webm";
        resolve(new Blob(this.micChunks, { type: mime }));
      };
      try { rec.stop(); } catch { resolve(null); }
    });
    if (stream) {
      for (const t of stream.getTracks()) { try { t.stop(); } catch {} }
    }
    this.micChunks = [];
    if (!blob || blob.size === 0) return null;
    const ab = await blob.arrayBuffer();
    const clip = await decodeAudioFileToMonoPcm(ab, { targetSampleRate: STUDIO_AUDIO_SR, maxDurationSec: 60 });
    this.audioSourceKind = "mic_dub";
    this.audioLabel = "mic-" + clip.durationSec.toFixed(1) + "s";
    this.rawAudio = clip.samples;
    this.audioSampleRate = clip.sampleRate;
    this.processedAudio = null;
    this.origEnvelope = computeAudioRmsEnvelope(this.rawAudio, this.audioSampleRate);
    this.audioEnvelope = new Float32Array(0);
    return clip;
  }

  setProcessedAudio(samples, telemetry = null) {
    this.processedAudio = samples;
    this.audioEnvelope = computeAudioRmsEnvelope(samples, this.audioSampleRate);
    this.lastAudioTelemetry = telemetry;
  }

  _resizeCanvases(w, h) {
    this.rawCanvas.width = w;
    this.rawCanvas.height = h;
    if (this.displayCanvas) {
      this.displayCanvas.width = w;
      this.displayCanvas.height = h;
    }
  }

  async _seekVideoElement(tSec) {
    if (!this.videoEl) return;
    const rawDur = Number.isFinite(this.videoEl.duration) && this.videoEl.duration > 0 ? this.videoEl.duration : this.durationSec;
    const target = clamp(tSec, 0, Math.max(0.01, rawDur - 0.02));
    if (Math.abs((this.videoEl.currentTime || 0) - target) < 0.015) return;
    await new Promise((resolve) => {
      const done = () => {
        this.videoEl?.removeEventListener("seeked", done);
        clearTimeout(timer);
        resolve();
      };
      const timer = setTimeout(done, 180);
      this.videoEl.addEventListener("seeked", done, { once: true });
      try { this.videoEl.currentTime = target; } catch { done(); }
    });
  }

  async drawRawFrameAt(tSec, { seekFileVideo = true } = {}) {
    const lvl = sampleEnvelopeAt(this.getActiveEnvelope(), tSec);
    if (this.sourceKind === "sample") {
      drawAvSampleFrame(this.sampleId, this.rawCanvas, tSec, this.durationSec, lvl);
      return lvl;
    }
    if (this.videoEl) {
      if (seekFileVideo && this.videoEl.paused) await this._seekVideoElement(tSec);
      const ctx = this.rawCanvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(this.videoEl, 0, 0, this.width, this.height);
    }
    return lvl;
  }

  async renderFrameAt(tSec, { params, runVideoGraph, seekFileVideo = true, lang = "zh" }) {
    const lvl = await this.drawRawFrameAt(tSec, { seekFileVideo });
    if (this.viewMode === "original" || !runVideoGraph) {
      if (this.displayCanvas) {
        const dctx = this.displayCanvas.getContext("2d");
        dctx.drawImage(this.rawCanvas, 0, 0, this.width, this.height);
      }
      return null;
    }
    const progress = this.durationSec > 0 ? clamp(tSec / this.durationSec, 0, 1) : 0;
    const videoYaml = buildAvVideoSubgraphYaml(params, { audioLevel: lvl, frameProgress: progress });
    const res = await runVideoGraph(videoYaml, this.rawCanvas, this.displayCanvas, lang);
    this.lastVideoTelemetry = res;
    return res;
  }

  async play({ getParams, runVideoGraph, lang = "zh", startAt = null } = {}) {
    if (this.exporting) return;
    this.stop();
    const offset =
      startAt != null
        ? clamp(startAt, 0, Math.max(0, this.durationSec - 0.05))
        : this.currentTime >= this.durationSec - 0.08
        ? 0
        : this.currentTime;
    this.playing = true;
    this.playStartOffset = offset;
    this.onPlayState?.({ playing: true, exporting: false });
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const activeSamples = this.getActiveAudioSamples();
    if (Ctx && activeSamples && activeSamples.length > 0) {
      const ctx = new Ctx();
      if (ctx.state === "suspended") await ctx.resume().catch(() => {});
      const buf = ctx.createBuffer(1, activeSamples.length, this.audioSampleRate);
      buf.copyToChannel(activeSamples, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      const audioOffset = Math.min(offset, Math.max(0, buf.duration - 0.02));
      this.playCtx = ctx;
      this.playSource = src;
      this.playStartWall = ctx.currentTime;
      src.start(0, audioOffset);
    } else {
      this.playStartWall = performance.now() / 1000;
    }
    if (this.sourceKind === "file" && this.videoEl) {
      try {
        this.videoEl.currentTime = offset;
        await this.videoEl.play();
      } catch {}
    }
    const tick = () => {
      if (!this.playing) return;
      const now = this.playCtx ? this.playCtx.currentTime : performance.now() / 1000;
      const t = this.playStartOffset + Math.max(0, now - this.playStartWall);
      if (t >= this.durationSec) {
        this.currentTime = this.durationSec;
        this.onTimeUpdate?.(this.currentTime, this.durationSec);
        this.stop();
        return;
      }
      this.currentTime = t;
      this.onTimeUpdate?.(t, this.durationSec);
      if (!this.frameBusy) {
        this.frameBusy = true;
        const params = getParams();
        this.renderFrameAt(t, { params, runVideoGraph, seekFileVideo: false, lang })
          .catch(() => {})
          .finally(() => { this.frameBusy = false; });
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop() {
    this.playing = false;
    if (this.rafId) { cancelAnimationFrame(this.rafId); this.rafId = 0; }
    if (this.playSource) {
      try { this.playSource.stop(); this.playSource.disconnect(); } catch {}
      this.playSource = null;
    }
    if (this.playCtx) {
      const c = this.playCtx;
      this.playCtx = null;
      c.close().catch(() => {});
    }
    if (this.videoEl && !this.videoEl.paused) {
      try { this.videoEl.pause(); } catch {}
    }
    this.onPlayState?.({ playing: false, exporting: this.exporting });
  }

  async exportMuxedVideo({ params, runVideoGraph, lang = "zh", onProgress = null } = {}) {
    if (typeof window.MediaRecorder !== "function" || typeof this.displayCanvas?.captureStream !== "function") {
      throw new Error("当前浏览器不支持画布音视频封装导出 (MediaRecorder)");
    }
    this.stop();
    this.exporting = true;
    const prevViewMode = this.viewMode;
    this.viewMode = "processed";
    this.onPlayState?.({ playing: false, exporting: true });
    const activeSamples = this.processedAudio || this.rawAudio;
    const hasAudio = Boolean(activeSamples && activeSamples.length > 0);
    const mimeType = pickRecordingMimeType(hasAudio);
    const ext = mimeTypeToVideoExt(mimeType);
    const Ctx = window.AudioContext || window.webkitAudioContext;
    let audioCtx = null;
    let audioSrc = null;
    let audioDest = null;
    let canvasStream = null;
    let recorder = null;
    try {
      await this.renderFrameAt(0, { params, runVideoGraph, seekFileVideo: true, lang });
      canvasStream = this.displayCanvas.captureStream(24);
      const tracks = [...canvasStream.getVideoTracks()];
      if (hasAudio && Ctx) {
        audioCtx = new Ctx();
        if (audioCtx.state === "suspended") await audioCtx.resume().catch(() => {});
        audioDest = audioCtx.createMediaStreamDestination();
        const buf = audioCtx.createBuffer(1, activeSamples.length, this.audioSampleRate);
        buf.copyToChannel(activeSamples, 0);
        audioSrc = audioCtx.createBufferSource();
        audioSrc.buffer = buf;
        audioSrc.connect(audioDest);
        tracks.push(...audioDest.stream.getAudioTracks());
      }
      const combinedStream = new MediaStream(tracks);
      const opts = mimeType
        ? { mimeType, videoBitsPerSecond: 3_500_000, ...(hasAudio ? { audioBitsPerSecond: 128_000 } : {}) }
        : { videoBitsPerSecond: 3_500_000 };
      recorder = new window.MediaRecorder(combinedStream, opts);
      const chunks = [];
      recorder.ondataavailable = (ev) => { if (ev.data && ev.data.size > 0) chunks.push(ev.data); };
      const donePromise = new Promise((resolve, reject) => {
        recorder.onerror = (e) => reject(e?.error || new Error("MediaRecorder 导出失败"));
        recorder.onstop = () => {
          const finalMime = recorder.mimeType || mimeType || "video/webm";
          const blob = new Blob(chunks, { type: finalMime });
          resolve({ blob, mime: finalMime, ext: mimeTypeToVideoExt(finalMime), durationSec: this.durationSec, hasAudio });
        };
      });
      if (this.sourceKind === "file" && this.videoEl) {
        try { this.videoEl.currentTime = 0; await this.videoEl.play(); } catch {}
      }
      const startWall = performance.now();
      recorder.start(250);
      if (audioSrc) audioSrc.start(0);
      let frameCount = 0;
      const totalMs = Math.max(400, this.durationSec * 1000);
      while (this.exporting) {
        const elapsedMs = performance.now() - startWall;
        if (elapsedMs >= totalMs) break;
        const tSec = elapsedMs / 1000;
        this.currentTime = tSec;
        await this.renderFrameAt(tSec, { params, runVideoGraph, seekFileVideo: false, lang });
        frameCount += 1;
        const pct = clamp(elapsedMs / totalMs, 0, 0.99);
        this.onTimeUpdate?.(tSec, this.durationSec);
        onProgress?.(pct, tSec, this.durationSec);
        await new Promise((r) => setTimeout(r, 24));
      }
      onProgress?.(1, this.durationSec, this.durationSec);
      if (audioSrc) { try { audioSrc.stop(); } catch {} }
      if (recorder.state !== "inactive") recorder.stop();
      const result = await donePromise;
      return { ...result, frameCount, ext: result.ext || ext };
    } finally {
      this.exporting = false;
      this.viewMode = prevViewMode;
      if (this.videoEl && !this.videoEl.paused) { try { this.videoEl.pause(); } catch {} }
      if (canvasStream) { for (const t of canvasStream.getTracks()) { try { t.stop(); } catch {} } }
      if (audioCtx) audioCtx.close().catch(() => {});
      this.onPlayState?.({ playing: false, exporting: false });
    }
  }

  _releaseVideoEl() {
    if (this.videoEl) {
      try {
        this.videoEl.pause();
        this.videoEl.removeAttribute("src");
        this.videoEl.load();
      } catch {}
      this.videoEl = null;
    }
    if (this.videoObjectUrl) {
      try { URL.revokeObjectURL(this.videoObjectUrl); } catch {}
      this.videoObjectUrl = null;
    }
  }

  dispose() {
    this.stop();
    this.exporting = false;
    if (this.camRecording) this.stopCameraCapture({ discard: true }).catch(() => {});
    if (this.micRecording) this.stopMicDub().catch(() => {});
    this._releaseVideoEl();
  }
}
