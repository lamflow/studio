/**
 * LamFlow Studio Lazy Dual-Branch Video + Audio Kernels (/studio/video-av-studio)
 *
 * Pure-compute kernels executed directly inside LamFlow's Rust/WASM graph scheduler
 * via StudioJsContext (readRgba/emitRgba for video frames, readAudio/emitAudio for PCM).
 * Lazy-loaded on demand only when visiting /studio/video-av-studio.
 */

const TWO_PI = Math.PI * 2;

const PRESET_PITCH_OFFSET = Object.freeze({
  original: 0,
  podcast: 0,
  warm_radio: 0,
  deep_host: -3.5,
  chipmunk: 5.0,
  robot: -1.5,
});

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampByte(v) {
  return v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
}

function dbToLin(db) {
  return Math.pow(10, db / 20);
}

function linToDb(lin) {
  return 20 * Math.log10(Math.max(1e-6, lin));
}

function makeBiquadCoeffs(type, freq, sr, q, gainDb) {
  const f = clamp(freq, 20, sr * 0.45);
  const w0 = (TWO_PI * f) / sr;
  const cosW = Math.cos(w0);
  const sinW = Math.sin(w0);
  const alpha = sinW / (2 * Math.max(0.1, q));
  const A = Math.pow(10, (gainDb || 0) / 40);

  let b0 = 1;
  let b1 = 0;
  let b2 = 0;
  let a0 = 1;
  let a1 = 0;
  let a2 = 0;

  if (type === "hpf") {
    b0 = (1 + cosW) * 0.5;
    b1 = -(1 + cosW);
    b2 = (1 + cosW) * 0.5;
    a0 = 1 + alpha;
    a1 = -2 * cosW;
    a2 = 1 - alpha;
  } else if (type === "lpf") {
    b0 = (1 - cosW) * 0.5;
    b1 = 1 - cosW;
    b2 = (1 - cosW) * 0.5;
    a0 = 1 + alpha;
    a1 = -2 * cosW;
    a2 = 1 - alpha;
  } else if (type === "lowshelf") {
    const sqA = 2 * Math.sqrt(A) * alpha;
    b0 = A * (A + 1 - (A - 1) * cosW + sqA);
    b1 = 2 * A * (A - 1 - (A + 1) * cosW);
    b2 = A * (A + 1 - (A - 1) * cosW - sqA);
    a0 = A + 1 + (A - 1) * cosW + sqA;
    a1 = -2 * (A - 1 + (A + 1) * cosW);
    a2 = A + 1 + (A - 1) * cosW - sqA;
  } else if (type === "peaking") {
    b0 = 1 + alpha * A;
    b1 = -2 * cosW;
    b2 = 1 - alpha * A;
    a0 = 1 + alpha / A;
    a1 = -2 * cosW;
    a2 = 1 - alpha / A;
  }

  const inv = 1 / a0;
  return { b0: b0 * inv, b1: b1 * inv, b2: b2 * inv, a1: a1 * inv, a2: a2 * inv };
}

function applyBiquad(input, c) {
  const n = input.length;
  const out = new Float32Array(n);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < n; i++) {
    const x0 = input[i];
    const y0 = c.b0 * x0 + c.b1 * x1 + c.b2 * x2 - c.a1 * y1 - c.a2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    out[i] = y0;
  }
  return out;
}

function pitchShiftBuffer(input, sr, semitones) {
  const n = input.length;
  if (Math.abs(semitones) < 0.05 || n < 32) {
    return new Float32Array(input);
  }
  const ratio = Math.pow(2, semitones / 12);
  const windowSamples = Math.max(128, Math.round(sr * 0.036));
  const ringLen = 16384;
  const ringMask = ringLen - 1;
  const ring = new Float32Array(ringLen);
  const out = new Float32Array(n);

  let writeIdx = 0;
  let phaseA = 0;
  const delayRate = (1 - ratio) / windowSamples;

  for (let i = 0; i < n; i++) {
    ring[writeIdx] = input[i];

    phaseA += delayRate;
    phaseA -= Math.floor(phaseA);
    let phaseB = phaseA + 0.5;
    if (phaseB >= 1) phaseB -= 1;

    const dA = phaseA * windowSamples + 2;
    const dB = phaseB * windowSamples + 2;

    const rA = writeIdx - dA;
    const iA0 = Math.floor(rA) & ringMask;
    const iA1 = (iA0 + 1) & ringMask;
    const fA = rA - Math.floor(rA);
    const sA = ring[iA0] + (ring[iA1] - ring[iA0]) * fA;

    const rB = writeIdx - dB;
    const iB0 = Math.floor(rB) & ringMask;
    const iB1 = (iB0 + 1) & ringMask;
    const fB = rB - Math.floor(rB);
    const sB = ring[iB0] + (ring[iB1] - ring[iB0]) * fB;

    const wA = 0.5 * (1 - Math.cos(TWO_PI * phaseA));
    const wB = 0.5 * (1 - Math.cos(TWO_PI * phaseB));
    const norm = wA + wB > 1e-4 ? 1 / (wA + wB) : 1;
    out[i] = (sA * wA + sB * wB) * norm;

    writeIdx = (writeIdx + 1) & ringMask;
  }
  return out;
}

/**
 * Video-branch LamFlow kernel: grades a video frame RGBA buffer according to style/intensity
 * and optionally paints a crisp audio-reactive spectrum/progress bar synced to audio_level.
 */
function runAvVideoStylize(ctx) {
  const { width, height, data } = ctx.readRgba(0);
  const style = String(ctx.optionString("style", "cinema") || "cinema").toLowerCase();
  const mix = clamp(Number(ctx.optionNumber("intensity", 80)) / 100, 0, 1);
  const reactive = Boolean(ctx.optionBool("audio_reactive", true));
  const audioLevel = clamp(Number(ctx.optionNumber("audio_level", 0.35)), 0, 1);
  const progress = clamp(Number(ctx.optionNumber("frame_progress", 0)), 0, 1);

  const out = new Uint8Array(data.length);
  const invMix = 1 - mix;
  const halfW = width * 0.5;
  const halfH = height * 0.5;
  const invHalfW = halfW > 0 ? 1 / halfW : 0;
  const invHalfH = halfH > 0 ? 1 / halfH : 0;
  const chromaShiftPx = style === "retro_crt" ? Math.max(1, Math.round(width * 0.004 * mix)) : 0;

  for (let y = 0; y < height; y++) {
    const ny = (y - halfH) * invHalfH;
    const ny2 = ny * ny;
    const rowOff = y * width * 4;
    const scanline = style === "retro_crt" && (y & 1) === 1 ? 0.84 : 1.0;

    for (let x = 0; x < width; x++) {
      const idx = rowOff + x * 4;
      const r0 = data[idx];
      const g0 = data[idx + 1];
      const b0 = data[idx + 2];
      const a0 = data[idx + 3];

      let sr = r0;
      let sg = g0;
      let sb = b0;

      if (style === "cinema" && mix > 0) {
        const nx = (x - halfW) * invHalfW;
        const vig = clamp(1 - (nx * nx + ny2) * 0.24, 0.56, 1.0);
        const lum = (0.299 * r0 + 0.587 * g0 + 0.114 * b0) / 255;
        const sCurve = lum < 0.5 ? 2 * lum * lum : 1 - 2 * (1 - lum) * (1 - lum);
        const boost = 0.72 + 0.42 * sCurve;
        const warm = clamp((lum - 0.38) * 1.4, 0, 1);
        const cool = clamp((0.55 - lum) * 1.4, 0, 1);
        sr = (r0 * boost + warm * 24 - cool * 14) * vig;
        sg = (g0 * boost + warm * 6 + cool * 8) * vig;
        sb = (b0 * boost - warm * 18 + cool * 26) * vig;
      } else if (style === "retro_crt" && mix > 0) {
        const lx = Math.max(0, x - chromaShiftPx);
        const rx = Math.min(width - 1, x + chromaShiftPx);
        const rShift = data[rowOff + rx * 4];
        const bShift = data[rowOff + lx * 4 + 2];
        const nx = (x - halfW) * invHalfW;
        const vig = clamp(1 - (nx * nx + ny2) * 0.32, 0.5, 1.0);
        sr = (rShift * 1.08 + 10) * scanline * vig;
        sg = (g0 * 1.02 + 6) * scanline * vig;
        sb = (bShift * 0.94 + 14) * scanline * vig;
      } else if (style === "duotone" && mix > 0) {
        const lum = clamp((0.299 * r0 + 0.587 * g0 + 0.114 * b0) / 255, 0, 1);
        const c = Math.pow(lum, 0.92);
        if (c < 0.55) {
          const t = c / 0.55;
          sr = 20 + t * (16 - 20);
          sg = 24 + t * (185 - 24);
          sb = 78 + t * (148 - 78);
        } else {
          const t = (c - 0.55) / 0.45;
          sr = 16 + t * (250 - 16);
          sg = 185 + t * (224 - 185);
          sb = 148 + t * (96 - 148);
        }
      } else if (style === "bw_noir" && mix > 0) {
        const nx = (x - halfW) * invHalfW;
        const vig = clamp(1 - (nx * nx + ny2) * 0.36, 0.45, 1.0);
        const lum = (0.299 * r0 + 0.587 * g0 + 0.114 * b0) / 255;
        const film = clamp((lum - 0.5) * 1.38 + 0.5, 0, 1) * 255 * vig;
        sr = film * 1.02;
        sg = film * 1.0;
        sb = film * 0.96;
      }

      out[idx] = clampByte(r0 * invMix + sr * mix);
      out[idx + 1] = clampByte(g0 * invMix + sg * mix);
      out[idx + 2] = clampByte(b0 * invMix + sb * mix);
      out[idx + 3] = a0;
    }
  }

  // Audio-reactive bottom spectrum strip + progress indicator driven by the audio branch RMS
  if (reactive && width >= 64 && height >= 48) {
    const barBandH = Math.max(22, Math.round(height * 0.11));
    const yStart = height - barBandH;
    const padX = Math.max(12, Math.round(width * 0.04));
    const usableW = Math.max(16, width - padX * 2);
    const numBars = 28;
    const slotW = usableW / numBars;
    const barW = Math.max(2, Math.floor(slotW * 0.64));
    const maxBarH = Math.max(8, barBandH - 10);

    for (let y = yStart; y < height; y++) {
      const fade = ((y - yStart) / barBandH) * 0.55;
      const keep = 1 - fade;
      const rowOff = y * width * 4;
      for (let x = 0; x < width; x++) {
        const idx = rowOff + x * 4;
        out[idx] = Math.round(out[idx] * keep);
        out[idx + 1] = Math.round(out[idx + 1] * keep);
        out[idx + 2] = Math.round(out[idx + 2] * keep);
      }
    }

    for (let b = 0; b < numBars; b++) {
      const u = b / (numBars - 1);
      const centerWeight = 1 - Math.abs(u - 0.5) * 1.25;
      const wave = 0.5 + 0.5 * Math.sin(b * 0.85 + progress * 34.0 + audioLevel * 5.0);
      const energy = clamp(0.12 + audioLevel * (0.45 + 0.75 * wave) * (0.45 + 0.55 * centerWeight), 0.1, 1);
      const bh = Math.max(2, Math.round(energy * maxBarH));
      const x0 = Math.round(padX + b * slotW);
      const x1 = Math.min(width - 1, x0 + barW);
      const yTop = Math.max(yStart + 2, height - 6 - bh);

      const cr = Math.round(52 + u * 185);
      const cg = Math.round(211 - u * 25);
      const cb = Math.round(153 + (1 - u) * 85);

      for (let y = yTop; y < height - 5; y++) {
        const rowOff = y * width * 4;
        for (let x = x0; x < x1; x++) {
          const idx = rowOff + x * 4;
          out[idx] = clampByte(out[idx] * 0.22 + cr * 0.78);
          out[idx + 1] = clampByte(out[idx + 1] * 0.22 + cg * 0.78);
          out[idx + 2] = clampByte(out[idx + 2] * 0.22 + cb * 0.78);
        }
      }
    }

    const progX = Math.round(width * progress);
    for (let y = height - 2; y < height; y++) {
      const rowOff = y * width * 4;
      for (let x = 0; x < progX; x++) {
        const idx = rowOff + x * 4;
        out[idx] = 52;
        out[idx + 1] = 211;
        out[idx + 2] = 153;
      }
    }
  }

  ctx.emitRgba(0, out, width, height);
}

/**
 * Audio-branch node 1: DC blocker + soft-knee RMS noise gate.
 */
function runAvAudioNoiseGate(ctx) {
  const inp = ctx.readAudio(0);
  const { samples, channels, sampleRate, data } = inp;
  const gateDb = clamp(Number(ctx.optionNumber("gate_db", -46)), -72, -10);
  const out = new Float32Array(data.length);
  const attack = Math.exp(-1 / Math.max(1, sampleRate * 0.004));
  const release = Math.exp(-1 / Math.max(1, sampleRate * 0.065));

  let dcX = 0;
  let dcY = 0;
  let env = 0;
  let gain = 1;
  for (let i = 0; i < data.length; i++) {
    const x = data[i];
    const hp = x - dcX + 0.995 * dcY;
    dcX = x;
    dcY = hp;
    const ax = Math.abs(hp);
    env = ax > env ? attack * env + (1 - attack) * ax : release * env + (1 - release) * ax;
    const envDb = linToDb(env);
    let targetGain = 1;
    if (envDb < gateDb) {
      const below = gateDb - envDb;
      targetGain = dbToLin(-Math.min(36, below * 2.1));
    }
    gain = 0.94 * gain + 0.06 * targetGain;
    out[i] = hp * gain;
  }

  ctx.emitAudio(0, out, channels, samples, sampleRate, inp.meta || {});
}

/**
 * Audio-branch node 2: Granular pitch shifter + preset voice/podcast EQ & FX.
 */
function runAvAudioVoiceFx(ctx) {
  const inp = ctx.readAudio(0);
  const { samples, channels, sampleRate, data } = inp;
  const preset = String(ctx.optionString("preset", "podcast") || "podcast").toLowerCase();
  const userPitch = clamp(Number(ctx.optionNumber("pitch_semitones", 0)), -12, 12);
  const totalPitch = clamp((PRESET_PITCH_OFFSET[preset] || 0) + userPitch, -12, 12);

  let buf = pitchShiftBuffer(data, sampleRate, totalPitch);

  if (preset === "podcast") {
    buf = applyBiquad(buf, makeBiquadCoeffs("hpf", 85, sampleRate, 0.707, 0));
    buf = applyBiquad(buf, makeBiquadCoeffs("lowshelf", 190, sampleRate, 0.75, 3.8));
    buf = applyBiquad(buf, makeBiquadCoeffs("peaking", 3100, sampleRate, 1.1, 3.4));
  } else if (preset === "warm_radio") {
    buf = applyBiquad(buf, makeBiquadCoeffs("hpf", 360, sampleRate, 0.85, 0));
    buf = applyBiquad(buf, makeBiquadCoeffs("lpf", 3100, sampleRate, 0.9, 0));
    for (let i = 0; i < buf.length; i++) {
      buf[i] = Math.tanh(buf[i] * 2.1) * 0.82;
    }
  } else if (preset === "deep_host") {
    buf = applyBiquad(buf, makeBiquadCoeffs("lowshelf", 160, sampleRate, 0.7, 5.5));
    buf = applyBiquad(buf, makeBiquadCoeffs("lpf", 5200, sampleRate, 0.8, 0));
  } else if (preset === "chipmunk") {
    buf = applyBiquad(buf, makeBiquadCoeffs("hpf", 180, sampleRate, 0.7, 0));
    buf = applyBiquad(buf, makeBiquadCoeffs("peaking", 2800, sampleRate, 1.0, 4.0));
  } else if (preset === "robot") {
    const modFreq = 72;
    const step = (TWO_PI * modFreq) / sampleRate;
    let phase = 0;
    const delayLen = Math.max(24, Math.round(sampleRate * 0.0085));
    const comb = new Float32Array(delayLen);
    let cIdx = 0;
    for (let i = 0; i < buf.length; i++) {
      const carrier = Math.sin(phase);
      phase += step;
      if (phase >= TWO_PI) phase -= TWO_PI;
      const ring = buf[i] * (0.35 + 0.65 * carrier);
      const delayed = comb[cIdx];
      const y = ring + delayed * 0.48;
      comb[cIdx] = y;
      cIdx = (cIdx + 1) % delayLen;
      buf[i] = y * 0.85;
    }
  }

  ctx.emitAudio(0, buf, channels, samples, sampleRate, inp.meta || {});
}

/**
 * Audio-branch node 3: Output gain + soft brickwall master limiter.
 */
function runAvAudioMaster(ctx) {
  const inp = ctx.readAudio(0);
  const { samples, channels, sampleRate, data } = inp;
  const gainDb = clamp(Number(ctx.optionNumber("gain_db", 0)), -24, 18);
  const ceilingDb = clamp(Number(ctx.optionNumber("ceiling_db", -0.8)), -6, 0);
  const linGain = dbToLin(gainDb);
  const ceiling = dbToLin(ceilingDb);
  const invCeiling = 1 / Math.max(0.1, ceiling);
  const out = new Float32Array(data.length);

  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < data.length; i++) {
    const x = data[i] * linGain;
    const y = clamp(Math.tanh(x * invCeiling) * ceiling, -0.99, 0.99);
    out[i] = y;
    sumSq += y * y;
    const ay = y < 0 ? -y : y;
    if (ay > peak) peak = ay;
  }

  const rms = Math.sqrt(sumSq / Math.max(1, data.length));
  const meta = {
    ...(inp.meta || {}),
    peak_db: Math.round(linToDb(peak) * 10) / 10,
    rms_db: Math.round(linToDb(rms) * 10) / 10,
    duration_sec: Math.round((data.length / sampleRate) * 100) / 100,
  };
  ctx.emitAudio(0, out, channels, samples, sampleRate, meta);
}

export const kernels = {
  AvVideoStylize: runAvVideoStylize,
  AvAudioNoiseGate: runAvAudioNoiseGate,
  AvAudioVoiceFx: runAvAudioVoiceFx,
  AvAudioMaster: runAvAudioMaster,
};
