/**
 * LamFlow Studio Lazy Stateful Streaming Audio Kernels — Voice Changer (/studio/voice-changer)
 *
 * Pure-compute DSP kernels executing inside LamFlow's graph scheduler via StudioJsContext
 * (readAudio / emitAudio). Every kernel uses `create()` to retain persistent cross-chunk
 * DSP state (IIR biquad memories, noise-gate envelope, circular pitch delay line, ring-mod
 * phase accumulator, and Schroeder reverb delay lines) so both full clips and live 20ms
 * AudioWorklet microphone streams run continuously with zero boundary clicks.
 */

const PRESET_PITCH_OFFSET = Object.freeze({
  warm: 0,
  chipmunk: 5.5,
  deep: -4.5,
  robot: -1.5,
  radio: 0,
  cave: 0,
});

const TWO_PI = Math.PI * 2;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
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
  } else if (type === "highshelf") {
    const sqA = 2 * Math.sqrt(A) * alpha;
    b0 = A * (A + 1 + (A - 1) * cosW + sqA);
    b1 = -2 * A * (A - 1 + (A + 1) * cosW);
    b2 = A * (A + 1 + (A - 1) * cosW - sqA);
    a0 = A + 1 - (A - 1) * cosW + sqA;
    a1 = 2 * (A - 1 - (A + 1) * cosW);
    a2 = A + 1 - (A - 1) * cosW - sqA;
  } else if (type === "peak") {
    b0 = 1 + alpha * A;
    b1 = -2 * cosW;
    b2 = 1 - alpha * A;
    a0 = 1 + alpha / A;
    a1 = -2 * cosW;
    a2 = 1 - alpha / A;
  }

  const invA0 = 1 / a0;
  return {
    b0: b0 * invA0,
    b1: b1 * invA0,
    b2: b2 * invA0,
    a1: a1 * invA0,
    a2: a2 * invA0,
  };
}

function runBiquadSample(x, c, st) {
  const y = c.b0 * x + st.z1;
  st.z1 = c.b1 * x - c.a1 * y + st.z2;
  st.z2 = c.b2 * x - c.a2 * y;
  return y;
}

function createNoiseGateKernel() {
  let hpX1 = 0;
  let hpY1 = 0;
  let env = 0;
  let gateGain = 1;

  return {
    process(ctx) {
      const inp = ctx.readAudio(0);
      const src = inp.data;
      const n = src.length;
      const sr = inp.sampleRate || 24000;
      const gateDb = clamp(ctx.optionNumber("noise_gate_db", -46), -70, -10);
      const thresh = dbToLin(gateDb);
      const floorGain = 0.04;

      // 85 Hz 1st-order DC/rumble high-pass filter
      const hpAlpha = 1 / (1 + (TWO_PI * 85) / sr);
      const atkCoeff = 1 - Math.exp(-1 / Math.max(1, sr * 0.004));
      const relCoeff = 1 - Math.exp(-1 / Math.max(1, sr * 0.075));
      const gainAtk = 1 - Math.exp(-1 / Math.max(1, sr * 0.005));
      const gainRel = 1 - Math.exp(-1 / Math.max(1, sr * 0.055));

      const out = new Float32Array(n);
      let activeCount = 0;

      for (let i = 0; i < n; i++) {
        const x = src[i];
        const hp = hpAlpha * (hpY1 + x - hpX1);
        hpX1 = x;
        hpY1 = hp;

        const absVal = hp < 0 ? -hp : hp;
        env += (absVal - env) * (absVal > env ? atkCoeff : relCoeff);

        let targetGain = 1;
        if (env < thresh) {
          const ratio = env / Math.max(1e-6, thresh);
          targetGain = floorGain + (1 - floorGain) * ratio * ratio;
        } else {
          activeCount++;
        }
        gateGain += (targetGain - gateGain) * (targetGain > gateGain ? gainAtk : gainRel);
        out[i] = hp * gateGain;
      }

      const speechRatio = n > 0 ? Math.round((activeCount / n) * 1000) / 10 : 0;
      const meta = {
        ...(inp.meta || {}),
        speech_ratio: speechRatio,
      };
      ctx.emitAudio(0, out, inp.channels, inp.samples, sr, meta);
    },
  };
}

function createPitchShiftKernel() {
  // Power-of-two circular delay buffer for continuous zero-seam granular pitch shifting
  const BUF_SIZE = 8192;
  const BUF_MASK = BUF_SIZE - 1;
  const ring = new Float32Array(BUF_SIZE);
  let writeIdx = 0;
  let phase = 0;

  return {
    process(ctx) {
      const inp = ctx.readAudio(0);
      const src = inp.data;
      const n = src.length;
      const sr = inp.sampleRate || 24000;
      const preset = ctx.optionString("preset", "robot");
      const userShift = clamp(ctx.optionNumber("pitch_semitones", 0), -12, 12);
      const baseShift = PRESET_PITCH_OFFSET[preset] ?? 0;
      const totalSemitones = clamp(baseShift + userShift, -12, 12);

      const out = new Float32Array(n);
      const ratio = Math.pow(2, totalSemitones / 12);
      const winLen = clamp(Math.round(sr * 0.038), 256, 2048);
      const bypass = Math.abs(totalSemitones) < 0.05;

      // Always feed the ring buffer so toggling pitch live never exposes stale silence
      if (bypass) {
        for (let i = 0; i < n; i++) {
          const s = src[i];
          ring[writeIdx] = s;
          writeIdx = (writeIdx + 1) & BUF_MASK;
          out[i] = s;
        }
      } else {
        const phaseStep = (1 - ratio) / winLen;
        for (let i = 0; i < n; i++) {
          ring[writeIdx] = src[i];

          let p1 = phase;
          let p2 = p1 + 0.5;
          if (p2 >= 1) p2 -= 1;

          // Tap 1 (constant-power Hann window sin^2(pi*p))
          const d1 = 2 + p1 * winLen;
          const pos1 = writeIdx - d1;
          const idx1 = Math.floor(pos1);
          const frac1 = pos1 - idx1;
          const s1a = ring[idx1 & BUF_MASK];
          const s1b = ring[(idx1 + 1) & BUF_MASK];
          const v1 = s1a + (s1b - s1a) * frac1;
          const sin1 = Math.sin(Math.PI * p1);
          const w1 = sin1 * sin1;

          // Tap 2 (180-deg out of phase: w1 + w2 === 1.0 identically)
          const d2 = 2 + p2 * winLen;
          const pos2 = writeIdx - d2;
          const idx2 = Math.floor(pos2);
          const frac2 = pos2 - idx2;
          const s2a = ring[idx2 & BUF_MASK];
          const s2b = ring[(idx2 + 1) & BUF_MASK];
          const v2 = s2a + (s2b - s2a) * frac2;
          const sin2 = Math.sin(Math.PI * p2);
          const w2 = sin2 * sin2;

          out[i] = v1 * w1 + v2 * w2;

          writeIdx = (writeIdx + 1) & BUF_MASK;
          phase += phaseStep;
          if (phase >= 1) phase -= Math.floor(phase);
          else if (phase < 0) phase += Math.ceil(-phase);
        }
      }

      const meta = {
        ...(inp.meta || {}),
        preset,
        effective_pitch_st: Math.round(totalSemitones * 10) / 10,
      };
      ctx.emitAudio(0, out, inp.channels, inp.samples, sr, meta);
    },
  };
}

function createTimbreFxKernel() {
  const bq1 = { z1: 0, z2: 0 };
  const bq2 = { z1: 0, z2: 0 };
  let lastSr = 0;
  let lastPreset = "";
  let c1 = null;
  let c2 = null;

  // Persistent oscillator phase, robot comb delay lines, and LCG noise state
  let rmPhase = 0;
  let comb1 = new Float32Array(1024);
  let comb2 = new Float32Array(1536);
  let comb1Idx = 0;
  let comb2Idx = 0;
  let rng = 0x1234567;

  return {
    process(ctx) {
      const inp = ctx.readAudio(0);
      const src = inp.data;
      const n = src.length;
      const sr = inp.sampleRate || 24000;
      const preset = ctx.optionString("preset", "robot");
      const fxMix = clamp(ctx.optionNumber("fx_mix", 85), 0, 100) / 100;

      if (sr !== lastSr || preset !== lastPreset || !c1 || !c2) {
        lastSr = sr;
        lastPreset = preset;
        if (preset === "warm") {
          c1 = makeBiquadCoeffs("lowshelf", 190, sr, 0.7, 4.2);
          c2 = makeBiquadCoeffs("peak", 3000, sr, 1.1, 2.4);
        } else if (preset === "chipmunk") {
          c1 = makeBiquadCoeffs("hpf", 150, sr, 0.707, 0);
          c2 = makeBiquadCoeffs("highshelf", 2300, sr, 0.75, 4.8);
        } else if (preset === "deep") {
          c1 = makeBiquadCoeffs("lowshelf", 140, sr, 0.75, 5.5);
          c2 = makeBiquadCoeffs("lpf", 3600, sr, 0.707, 0);
        } else if (preset === "radio") {
          c1 = makeBiquadCoeffs("hpf", 380, sr, 0.9, 0);
          c2 = makeBiquadCoeffs("lpf", 2800, sr, 0.9, 0);
        } else if (preset === "robot") {
          c1 = makeBiquadCoeffs("peak", 1250, sr, 1.4, 3.5);
          c2 = makeBiquadCoeffs("highshelf", 3200, sr, 0.7, 2.0);
        } else {
          // cave
          c1 = makeBiquadCoeffs("hpf", 110, sr, 0.707, 0);
          c2 = makeBiquadCoeffs("highshelf", 2600, sr, 0.7, 2.2);
        }

        const len1 = Math.max(64, Math.round(sr * 0.0112));
        const len2 = Math.max(64, Math.round(sr * 0.0168));
        if (comb1.length !== len1) {
          comb1 = new Float32Array(len1);
          comb1Idx = 0;
        }
        if (comb2.length !== len2) {
          comb2 = new Float32Array(len2);
          comb2Idx = 0;
        }
      }

      const out = new Float32Array(n);
      const rmInc = (TWO_PI * 58) / sr;
      const dryMix = 1 - fxMix;

      for (let i = 0; i < n; i++) {
        const dry = src[i];
        let wet = runBiquadSample(runBiquadSample(dry, c1, bq1), c2, bq2);

        if (preset === "warm") {
          wet = Math.tanh(wet * 1.45) / 0.896;
        } else if (preset === "deep") {
          wet = Math.tanh(wet * 1.35) / 0.874;
        } else if (preset === "robot") {
          // Ring modulation + dual metallic feedback combs + crisp quantization
          const carrier = Math.sin(rmPhase);
          rmPhase += rmInc;
          if (rmPhase >= TWO_PI) rmPhase -= TWO_PI;

          const mod = wet * (0.42 + 0.58 * carrier);
          const d1 = comb1[comb1Idx];
          const d2 = comb2[comb2Idx];
          const cOut1 = mod + d1 * 0.58;
          const cOut2 = mod + d2 * 0.52;
          comb1[comb1Idx] = clamp(cOut1, -1.5, 1.5);
          comb2[comb2Idx] = clamp(cOut2, -1.5, 1.5);
          comb1Idx = (comb1Idx + 1) % comb1.length;
          comb2Idx = (comb2Idx + 1) % comb2.length;

          const metallic = (cOut1 + cOut2) * 0.48;
          // Gentle 64-level bit-crunch for cyber texture
          wet = Math.round(clamp(metallic, -1.2, 1.2) * 44) / 44;
        } else if (preset === "radio") {
          // Overdriven walkie-talkie compression + subtle analog static floor
          rng = (Math.imul(rng, 1664525) + 1013904223) | 0;
          const noise = ((rng >>> 16) / 32768 - 1) * 0.009;
          const absDry = dry < 0 ? -dry : dry;
          const speechGate = absDry > 0.01 ? 1 : 0.25;
          wet = Math.tanh(wet * 2.6) * 0.86 + noise * speechGate;
        }

        out[i] = dry * dryMix + wet * fxMix;
      }

      ctx.emitAudio(0, out, inp.channels, inp.samples, sr, inp.meta || {});
    },
  };
}

function createMasterLimiterKernel() {
  // Schroeder 4-comb + 2-allpass reverberator with persistent circular delay lines
  let lastSr = 0;
  let combs = [];
  let allpasses = [];
  let limEnv = 1;

  function initReverbBuffers(sr) {
    lastSr = sr;
    const combMs = [29.7, 37.1, 41.1, 43.7];
    const combFb = [0.76, 0.74, 0.72, 0.7];
    combs = combMs.map((ms, idx) => ({
      buf: new Float32Array(Math.max(64, Math.round((sr * ms) / 1000))),
      idx: 0,
      fb: combFb[idx],
      lp: 0,
    }));
    const apMs = [5.0, 1.7];
    allpasses = apMs.map((ms) => ({
      buf: new Float32Array(Math.max(16, Math.round((sr * ms) / 1000))),
      idx: 0,
      g: 0.5,
    }));
  }

  return {
    process(ctx) {
      const inp = ctx.readAudio(0);
      const src = inp.data;
      const n = src.length;
      const sr = inp.sampleRate || 24000;
      const preset = ctx.optionString("preset", "robot");
      const reverbPct = clamp(ctx.optionNumber("reverb", 20), 0, 100);
      const gainDb = clamp(ctx.optionNumber("output_gain_db", 2), -12, 16);

      if (sr !== lastSr || combs.length === 0) {
        initReverbBuffers(sr);
      }

      const presetExtraReverb = preset === "cave" ? 0.44 : 0;
      const wetMix = clamp(reverbPct / 100 + presetExtraReverb, 0, 0.92);
      const dryMix = 1 - wetMix * 0.55;
      const outGain = dbToLin(gainDb);
      const limAtk = 1 - Math.exp(-1 / Math.max(1, sr * 0.002));
      const limRel = 1 - Math.exp(-1 / Math.max(1, sr * 0.06));

      const out = new Float32Array(n);
      let sumSq = 0;
      let peak = 0;

      for (let i = 0; i < n; i++) {
        const x = src[i];

        // Always update reverb lines when wetMix > 0.001 so tails decay naturally across chunks
        let rev = 0;
        if (wetMix > 0.001) {
          let combSum = 0;
          for (let c = 0; c < combs.length; c++) {
            const cb = combs[c];
            const delayed = cb.buf[cb.idx];
            // 1-pole damping filter inside feedback loop for warm natural hall decay
            cb.lp = delayed * 0.72 + cb.lp * 0.28;
            cb.buf[cb.idx] = x + cb.lp * cb.fb;
            cb.idx = (cb.idx + 1) % cb.buf.length;
            combSum += delayed;
          }
          rev = combSum * 0.25;
          for (let a = 0; a < allpasses.length; a++) {
            const ap = allpasses[a];
            const delayed = ap.buf[ap.idx];
            const v = rev + delayed * ap.g;
            ap.buf[ap.idx] = v;
            ap.idx = (ap.idx + 1) % ap.buf.length;
            rev = delayed - v * ap.g;
          }
        }

        const mixed = (x * dryMix + rev * wetMix) * outGain;
        const absM = mixed < 0 ? -mixed : mixed;
        const desiredLim = absM > 0.85 ? 0.85 / absM : 1;
        limEnv += (desiredLim - limEnv) * (desiredLim < limEnv ? limAtk : limRel);
        const limited = Math.tanh(mixed * limEnv * 1.08) / 1.08;
        const clamped = clamp(limited, -0.99, 0.99);

        out[i] = clamped;
        sumSq += clamped * clamped;
        const absOut = clamped < 0 ? -clamped : clamped;
        if (absOut > peak) peak = absOut;
      }

      const rms = Math.sqrt(sumSq / Math.max(1, n));
      const meta = {
        ...(inp.meta || {}),
        peak_db: Math.round(linToDb(peak) * 10) / 10,
        rms_db: Math.round(linToDb(rms) * 10) / 10,
        duration_sec: Math.round((n / sr) * 100) / 100,
      };
      ctx.emitAudio(0, out, inp.channels, inp.samples, sr, meta);
    },
  };
}

export const kernels = {
  VoiceNoiseGate: { create: createNoiseGateKernel },
  VoicePitchShift: { create: createPitchShiftKernel },
  VoiceTimbreFx: { create: createTimbreFxKernel },
  VoiceMasterLimiter: { create: createMasterLimiterKernel },
};
