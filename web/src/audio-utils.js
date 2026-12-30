/**
 * LamFlow Studio Audio Utilities
 * - Pure-JS RIFF/WAVE PCM-16 encoder
 * - Browser AudioContext file decoder + mono resampler
 * - Procedural offline formant-synthesized voice samples (zero external downloads)
 * - High-DPI dual-lane waveform + live-stream oscilloscope renderer
 */

export const STUDIO_AUDIO_SR = 24000;

export const AUDIO_SAMPLES = [
  {
    id: "voice_demo",
    label: "🎙️ 播客问候",
    labelEn: "🎙️ Studio Greeting",
    hint: "多音节人声共振峰样例 · 3.2s",
    hintEn: "Multi-syllable vocal formant demo · 3.2s",
  },
  {
    id: "vocal_melody",
    label: "🎵 人声旋律",
    labelEn: "🎵 Vocal Melody",
    hint: "旋律滑音样例 · 适合变调与混响",
    hintEn: "Melodic vocal phrase · ideal for pitch & reverb",
  },
  {
    id: "radio_callout",
    label: "📻 语音指令",
    labelEn: "📻 Comms Callout",
    hint: "带静音间隔的短语 · 展示降噪门限",
    hintEn: "Rhythmic bursts with pauses · highlights noise gate",
  },
];

const cachedSamples = new Map();

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Simple 2-pole resonant bandpass filter (constant peak gain) for vocal formant synthesis.
 */
function makeFormantResonator(freq, bw, sr) {
  const r = Math.exp((-Math.PI * bw) / sr);
  const a1 = -2 * r * Math.cos((2 * Math.PI * freq) / sr);
  const a2 = r * r;
  const gain = (1 - r) * Math.sqrt(Math.max(0.01, 1 - 2 * r * Math.cos((4 * Math.PI * freq) / sr) + r * r));
  return { a1, a2, gain };
}

/**
 * Synthesize realistic vowel-formant human-like speech/singing phrases completely offline.
 * Each syllable blends a warm glottal pulse source with 3 parallel vocal-tract formants (F1/F2/F3)
 * and gentle consonant/breath transients so voice-changer presets sound unmistakably vivid.
 */
function synthesizeVocalPhrases(phrases, durationSec, sr = STUDIO_AUDIO_SR) {
  const total = Math.round(durationSec * sr);
  const out = new Float32Array(total);
  const twoPi = Math.PI * 2;

  let glottalPhase = 0;
  let rng = 0x51a7f31;
  // Resonator state for 3 parallel formants
  const st = [
    { y1: 0, y2: 0 },
    { y1: 0, y2: 0 },
    { y1: 0, y2: 0 },
  ];

  // Vowel formant table [F1, B1, F2, B2, F3, B3]
  const VOWELS = {
    a: [730, 80, 1180, 110, 2550, 160],
    e: [530, 70, 1840, 110, 2480, 150],
    i: [310, 60, 2280, 120, 3010, 170],
    o: [500, 75, 880, 100, 2450, 150],
    u: [350, 65, 760, 95, 2280, 150],
  };

  let curF = [730, 80, 1180, 110, 2550, 160];
  let r1 = makeFormantResonator(curF[0], curF[1], sr);
  let r2 = makeFormantResonator(curF[2], curF[3], sr);
  let r3 = makeFormantResonator(curF[4], curF[5], sr);

  const block = 64; // update pitch & formants every ~2.7ms
  for (let start = 0; start < total; start += block) {
    const end = Math.min(total, start + block);
    const tMid = (start + end) * 0.5 / sr;

    // Find active syllable
    let active = null;
    for (let p = 0; p < phrases.length; p++) {
      const ph = phrases[p];
      if (tMid >= ph.t0 && tMid <= ph.t1) {
        active = ph;
        break;
      }
    }

    let envTarget = 0;
    let f0 = 155;
    let breathAmt = 0.015;
    if (active) {
      const u = clamp((tMid - active.t0) / Math.max(0.01, active.t1 - active.t0), 0, 1);
      // Smooth attack / release syllable envelope
      const atk = clamp(u / 0.14, 0, 1);
      const rel = clamp((1 - u) / 0.22, 0, 1);
      envTarget = Math.sin(atk * Math.PI * 0.5) * Math.sin(rel * Math.PI * 0.5) * (active.amp ?? 0.9);
      const vibrato = Math.sin(twoPi * 5.2 * tMid) * (active.vib ?? 2.2);
      f0 = active.f0Start + (active.f0End - active.f0Start) * u + vibrato;
      breathAmt = active.breath ?? 0.04;

      const vA = VOWELS[active.v0] || VOWELS.a;
      const vB = VOWELS[active.v1 || active.v0] || vA;
      for (let k = 0; k < 6; k++) {
        const tgt = vA[k] + (vB[k] - vA[k]) * u;
        curF[k] += (tgt - curF[k]) * 0.35;
      }
      r1 = makeFormantResonator(curF[0], curF[1], sr);
      r2 = makeFormantResonator(curF[2], curF[3], sr);
      r3 = makeFormantResonator(curF[4], curF[5], sr);
    }

    const phaseInc = f0 / sr;
    for (let i = start; i < end; i++) {
      // Soft Rosenberg-like glottal pulse (rich warm harmonics without harsh aliasing)
      glottalPhase += phaseInc;
      if (glottalPhase >= 1) glottalPhase -= 1;
      const p = glottalPhase;
      let glottal = 0;
      if (p < 0.42) {
        glottal = 0.5 * (1 - Math.cos((Math.PI * p) / 0.42));
      } else if (p < 0.62) {
        glottal = Math.cos((Math.PI * (p - 0.42)) / 0.4);
      } else {
        glottal = 0;
      }
      glottal = (glottal - 0.26) * 2.1;

      rng = (Math.imul(rng, 1664525) + 1013904223) | 0;
      const noise = ((rng >>> 16) / 32768 - 1);

      // Gentle ambient room floor (~ -52 dB) so Noise Gate visually/audibly cleans pauses
      const roomFloor = noise * 0.0028;
      const exc = (glottal * (1 - breathAmt) + noise * breathAmt) * envTarget;

      // Parallel 3-formant vocal tract bank
      const y1 = r1.gain * exc - r1.a1 * st[0].y1 - r1.a2 * st[0].y2;
      st[0].y2 = st[0].y1;
      st[0].y1 = y1;

      const y2 = r2.gain * exc - r2.a1 * st[1].y1 - r2.a2 * st[1].y2;
      st[1].y2 = st[1].y1;
      st[1].y1 = y2;

      const y3 = r3.gain * exc - r3.a1 * st[2].y1 - r3.a2 * st[2].y2;
      st[2].y2 = st[2].y1;
      st[2].y1 = y3;

      const vocal = y1 * 0.85 + y2 * 0.55 + y3 * 0.3;
      out[i] = clamp(vocal * 1.45 + roomFloor, -0.92, 0.92);
    }
  }

  // Normalize peak to -3 dBFS (~0.71) for consistent headroom
  let peak = 0;
  for (let i = 0; i < total; i++) {
    const a = Math.abs(out[i]);
    if (a > peak) peak = a;
  }
  if (peak > 1e-4) {
    const scale = 0.72 / peak;
    for (let i = 0; i < total; i++) out[i] *= scale;
  }
  return out;
}

export function getOfflineVoiceSample(sampleId = "voice_demo", sr = STUDIO_AUDIO_SR) {
  const key = sampleId + "@" + sr;
  if (cachedSamples.has(key)) return cachedSamples.get(key);

  let samples;
  let durationSec = 3.2;

  if (sampleId === "vocal_melody") {
    durationSec = 3.4;
    samples = synthesizeVocalPhrases(
      [
        { t0: 0.14, t1: 0.62, f0Start: 196, f0End: 220, v0: "a", v1: "o", amp: 0.9, vib: 3.2 },
        { t0: 0.66, t1: 1.12, f0Start: 247, f0End: 262, v0: "e", v1: "i", amp: 0.92, vib: 3.4 },
        { t0: 1.24, t1: 1.88, f0Start: 294, f0End: 262, v0: "a", v1: "a", amp: 0.98, vib: 4.0 },
        { t0: 1.98, t1: 2.48, f0Start: 220, f0End: 247, v0: "o", v1: "u", amp: 0.88, vib: 3.0 },
        { t0: 2.54, t1: 3.22, f0Start: 262, f0End: 196, v0: "a", v1: "o", amp: 0.95, vib: 3.8 },
      ],
      durationSec,
      sr
    );
  } else if (sampleId === "radio_callout") {
    durationSec = 2.8;
    samples = synthesizeVocalPhrases(
      [
        { t0: 0.22, t1: 0.48, f0Start: 155, f0End: 178, v0: "a", v1: "e", amp: 0.96, breath: 0.08 },
        { t0: 0.54, t1: 0.78, f0Start: 170, f0End: 148, v0: "o", v1: "u", amp: 0.92, breath: 0.07 },
        { t0: 1.18, t1: 1.44, f0Start: 162, f0End: 185, v0: "e", v1: "i", amp: 0.98, breath: 0.09 },
        { t0: 1.5, t1: 1.78, f0Start: 180, f0End: 150, v0: "a", v1: "o", amp: 0.9, breath: 0.07 },
        { t0: 2.12, t1: 2.56, f0Start: 165, f0End: 132, v0: "o", v1: "a", amp: 0.95, breath: 0.08 },
      ],
      durationSec,
      sr
    );
  } else {
    // voice_demo — warm expressive conversational cadence
    durationSec = 3.2;
    samples = synthesizeVocalPhrases(
      [
        { t0: 0.16, t1: 0.44, f0Start: 148, f0End: 174, v0: "e", v1: "a", amp: 0.88, breath: 0.05 },
        { t0: 0.48, t1: 0.86, f0Start: 176, f0End: 156, v0: "o", v1: "u", amp: 0.94, breath: 0.04 },
        { t0: 1.04, t1: 1.34, f0Start: 152, f0End: 182, v0: "a", v1: "i", amp: 0.92, breath: 0.05 },
        { t0: 1.38, t1: 1.72, f0Start: 180, f0End: 164, v0: "e", v1: "o", amp: 0.9, breath: 0.04 },
        { t0: 1.78, t1: 2.18, f0Start: 168, f0End: 196, v0: "i", v1: "a", amp: 0.96, breath: 0.05 },
        { t0: 2.34, t1: 2.98, f0Start: 186, f0End: 134, v0: "a", v1: "o", amp: 0.94, vib: 2.8 },
      ],
      durationSec,
      sr
    );
  }

  const clip = {
    id: sampleId,
    samples,
    sampleRate: sr,
    channels: 1,
    durationSec: samples.length / sr,
  };
  cachedSamples.set(key, clip);
  return clip;
}

/**
 * Decode any browser-supported audio file (WAV/MP3/M4A/OGG/WebM/FLAC) into mono Float32 PCM
 * resampled to STUDIO_AUDIO_SR (capped at maxDurationSec for predictable browser memory).
 */
export async function decodeAudioFileToMonoPcm(
  arrayBuffer,
  { targetSampleRate = STUDIO_AUDIO_SR, maxDurationSec = 60 } = {}
) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) throw new Error("Web Audio API is not supported in this browser");
  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const maxSrcSamples = Math.min(decoded.length, Math.round(decoded.sampleRate * maxDurationSec));
    const chCount = decoded.numberOfChannels || 1;
    const mono = new Float32Array(maxSrcSamples);
    for (let ch = 0; ch < chCount; ch++) {
      const src = decoded.getChannelData(ch);
      const scale = 1 / chCount;
      for (let i = 0; i < maxSrcSamples; i++) {
        mono[i] += src[i] * scale;
      }
    }

    if (decoded.sampleRate === targetSampleRate) {
      return {
        samples: mono,
        sampleRate: targetSampleRate,
        channels: 1,
        durationSec: mono.length / targetSampleRate,
      };
    }

    // Linear-interpolated resample to targetSampleRate
    const ratio = decoded.sampleRate / targetSampleRate;
    const outLen = Math.max(1, Math.round(mono.length / ratio));
    const resampled = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = mono[Math.min(idx, mono.length - 1)];
      const b = mono[Math.min(idx + 1, mono.length - 1)];
      resampled[i] = a + (b - a) * frac;
    }

    return {
      samples: resampled,
      sampleRate: targetSampleRate,
      channels: 1,
      durationSec: resampled.length / targetSampleRate,
    };
  } finally {
    try {
      await ctx.close();
    } catch {
      // ignore
    }
  }
}

/**
 * Encode Float32 PCM samples [-1, 1] into a standard 16-bit signed PCM RIFF/WAVE Blob.
 */
export function encodeWavPcm16(samples, sampleRate = STUDIO_AUDIO_SR, channels = 1) {
  const numSamples = samples.length;
  const bytesPerSample = 2;
  const blockAlign = channels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = numSamples * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  function writeStr(offset, str) {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  }

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format = 1
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = clamp(samples[i], -1, 1);
    view.setInt16(offset, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

export function formatAudioTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return String(mins).padStart(2, "0") + ":" + String(whole).padStart(2, "0") + "." + tenths;
}

/**
 * Draw dual-lane comparison waveform (top = original voice, bottom = transformed LamFlow output)
 * with interactive playhead or live streaming scrolling peaks.
 */
export function drawDualWaveform(
  canvas,
  origSamples,
  procSamples,
  {
    progress = 0,
    activeTrack = "transformed",
    livePeaks = null,
    liveMode = false,
    recording = false,
    origLabel = "ORIGINAL",
    procLabel = "LAMFLOW OUTPUT",
  } = {}
) {
  if (!canvas) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.max(320, canvas.clientWidth || 720);
  const cssH = Math.max(180, canvas.clientHeight || 240);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);

  // Dark studio backdrop with subtle grid
  const bgGrad = ctx.createLinearGradient(0, 0, 0, cssH);
  bgGrad.addColorStop(0, "#0b1120");
  bgGrad.addColorStop(1, "#0f172a");
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, cssW, cssH);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
  ctx.lineWidth = 1;
  for (let gx = 48; gx < cssW; gx += 48) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, cssH);
    ctx.stroke();
  }

  const padX = 18;
  const innerW = cssW - padX * 2;
  const midY = cssH * 0.5;

  // Divider line between lanes
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.beginPath();
  ctx.moveTo(padX, midY);
  ctx.lineTo(cssW - padX, midY);
  ctx.stroke();

  if ((liveMode || recording) && Array.isArray(livePeaks) && livePeaks.length > 0) {
    // Live scrolling bar oscilloscope centered across canvas
    const barCount = livePeaks.length;
    const step = innerW / barCount;
    const barW = Math.max(2, step * 0.66);
    const maxAmp = cssH * 0.36;
    const grad = ctx.createLinearGradient(padX, 0, cssW - padX, 0);
    if (recording) {
      grad.addColorStop(0, "#fb7185");
      grad.addColorStop(1, "#f43f5e");
    } else {
      grad.addColorStop(0, "#38bdf8");
      grad.addColorStop(0.5, "#818cf8");
      grad.addColorStop(1, "#c084fc");
    }
    ctx.fillStyle = grad;
    for (let i = 0; i < barCount; i++) {
      const p = clamp(livePeaks[i] || 0, 0, 1);
      const h = Math.max(3, p * maxAmp * 2);
      const x = padX + i * step;
      ctx.beginPath();
      ctx.roundRect(x, midY - h * 0.5, barW, h, 2);
      ctx.fill();
    }

    ctx.fillStyle = recording ? "#fda4af" : "#a5b4fc";
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(recording ? "● LIVE MIC INPUT" : "● LIVE LAMFLOW STREAMING OUTPUT", padX + 2, 20);
    ctx.restore();
    return;
  }

  const laneH = cssH * 0.44;
  const topCenter = cssH * 0.255;
  const botCenter = cssH * 0.745;
  const numBars = Math.max(64, Math.min(180, Math.floor(innerW / 4.5)));
  const step = innerW / numBars;
  const barW = Math.max(1.8, step * 0.62);

  function renderLane(samples, centerY, colorPlayed, colorIdle, isActiveTrack) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.beginPath();
    ctx.moveTo(padX, centerY);
    ctx.lineTo(cssW - padX, centerY);
    ctx.stroke();

    if (!samples || !samples.length) return;
    const stride = Math.max(1, samples.length / numBars);
    const maxH = laneH * 0.44;
    for (let b = 0; b < numBars; b++) {
      const s0 = Math.floor(b * stride);
      const s1 = Math.min(samples.length, Math.max(s0 + 1, Math.floor((b + 1) * stride)));
      let peak = 0;
      const innerStep = Math.max(1, Math.floor((s1 - s0) / 32));
      for (let i = s0; i < s1; i += innerStep) {
        const a = Math.abs(samples[i]);
        if (a > peak) peak = a;
      }
      const frac = b / numBars;
      const isPlayed = isActiveTrack && frac <= progress;
      ctx.fillStyle = isPlayed ? colorPlayed : colorIdle;
      const h = Math.max(2, Math.min(1, peak * 1.12) * maxH);
      const x = padX + b * step;
      ctx.beginPath();
      ctx.roundRect(x, centerY - h, barW, h * 2, 1.5);
      ctx.fill();
    }
  }

  const origPlayed = "#38bdf8";
  const origIdle = activeTrack === "original" ? "rgba(56, 189, 248, 0.42)" : "rgba(148, 163, 184, 0.36)";
  renderLane(origSamples, topCenter, origPlayed, origIdle, activeTrack === "original");

  const procGrad = ctx.createLinearGradient(padX, 0, cssW - padX, 0);
  procGrad.addColorStop(0, "#818cf8");
  procGrad.addColorStop(0.55, "#a78bfa");
  procGrad.addColorStop(1, "#38bdf8");
  const procIdle = activeTrack === "transformed" ? "rgba(129, 140, 248, 0.42)" : "rgba(129, 140, 248, 0.28)";
  renderLane(procSamples, botCenter, procGrad, procIdle, activeTrack === "transformed");

  // Lane labels
  ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = activeTrack === "original" ? "#38bdf8" : "rgba(148, 163, 184, 0.78)";
  ctx.fillText(origLabel, padX + 2, 17);

  ctx.fillStyle = activeTrack === "transformed" ? "#a5b4fc" : "rgba(165, 180, 252, 0.62)";
  ctx.fillText(procLabel, padX + 2, midY + 17);

  // Playhead cursor
  if (progress > 0 && progress <= 1) {
    const px = padX + clamp(progress, 0, 1) * innerW;
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px, 6);
    ctx.lineTo(px, cssH - 6);
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.arc(px, midY, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}
