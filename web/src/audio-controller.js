/**
 * LamFlow Studio Audio Controller
 *
 * Manages:
 * 1. Web Audio A/B playback (seamless original vs transformed track switching + seeking + looping)
 * 2. One-click Microphone recording (with live input waveform visualization -> PCM capture)
 * 3. True real-time AudioWorklet <-> Worker AudioGraphSession streaming over a dedicated MessageChannel
 *    (zero SharedArrayBuffer / COOP-COEP needed, off-main-thread 20ms frame pipeline, optional live
 *    headphone monitor, simultaneous recording of raw + transformed streams).
 */

import { STUDIO_AUDIO_SR } from "./audio-utils.js";

const LIVE_WORKLET_SOURCE = `
class LamflowLiveVoiceProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.chunkSize = Math.max(256, Math.min(2048, Number(opts.chunkSize || 512)));
    this.inBuf = new Float32Array(this.chunkSize);
    this.inFill = 0;

    // Circular jitter-buffer for smooth glitch-free playback from Worker
    this.ringSize = 16384;
    this.ringMask = this.ringSize - 1;
    this.ring = new Float32Array(this.ringSize);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.buffered = 0;
    this.primed = false;
    this.monitorEnabled = Boolean(opts.monitorEnabled);
    this.mode = opts.mode || "stream"; // "stream" | "record"
    this.workerPort = null;

    this.port.onmessage = (e) => {
      const msg = e.data || {};
      if (msg.type === "bind_worker" && msg.port) {
        this.workerPort = msg.port;
        this.workerPort.onmessage = (we) => {
          const wd = we.data;
          if (!wd || wd.type !== "processed" || !wd.pcm) return;
          const samples = new Float32Array(wd.pcm);
          // Also mirror processed audio back to main thread for simultaneous WAV recording
          const recCopy = new Float32Array(samples);
          this.port.postMessage({ type: "proc_chunk", pcm: recCopy.buffer }, [recCopy.buffer]);
          for (let i = 0; i < samples.length; i++) {
            if (this.buffered >= this.ringSize - 1) {
              // Drop oldest sample on extreme overrun to bound latency
              this.readIdx = (this.readIdx + 1) & this.ringMask;
              this.buffered--;
            }
            this.ring[this.writeIdx] = samples[i];
            this.writeIdx = (this.writeIdx + 1) & this.ringMask;
            this.buffered++;
          }
          if (!this.primed && this.buffered >= this.chunkSize) {
            this.primed = true;
          }
        };
      } else if (msg.type === "set_monitor") {
        this.monitorEnabled = Boolean(msg.enabled);
      } else if (msg.type === "stop") {
        this.workerPort = null;
        this.buffered = 0;
        this.primed = false;
      }
    };
  }

  process(inputs, outputs) {
    const input = inputs[0] && inputs[0][0];
    const output = outputs[0] && outputs[0][0];

    if (input) {
      for (let i = 0; i < input.length; i++) {
        this.inBuf[this.inFill++] = input[i];
        if (this.inFill >= this.chunkSize) {
          const rawCopy = new Float32Array(this.inBuf);
          if (this.mode === "stream" && this.workerPort) {
            const rawForMain = new Float32Array(this.inBuf);
            this.port.postMessage({ type: "raw_chunk", pcm: rawForMain.buffer }, [rawForMain.buffer]);
            this.workerPort.postMessage(
              { type: "chunk", pcm: rawCopy.buffer, sampleRate: sampleRate, channels: 1 },
              [rawCopy.buffer]
            );
          } else {
            this.port.postMessage({ type: "raw_chunk", pcm: rawCopy.buffer }, [rawCopy.buffer]);
          }
          this.inFill = 0;
        }
      }
    }

    if (output) {
      if (this.mode === "stream" && this.monitorEnabled && this.primed && this.buffered > 0) {
        for (let i = 0; i < output.length; i++) {
          if (this.buffered > 0) {
            output[i] = this.ring[this.readIdx];
            this.readIdx = (this.readIdx + 1) & this.ringMask;
            this.buffered--;
          } else {
            output[i] = 0;
          }
        }
      } else {
        output.fill(0);
      }
    }

    return true;
  }
}
registerProcessor("lamflow-live-voice-processor", LamflowLiveVoiceProcessor);
`;

function concatFloat32Chunks(chunks, maxSamples = Infinity) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const len = Math.min(total, maxSamples);
  const out = new Float32Array(len);
  let off = 0;
  for (const c of chunks) {
    if (off >= len) break;
    const take = Math.min(c.length, len - off);
    out.set(c.subarray(0, take), off);
    off += take;
  }
  return out;
}

export class StudioAudioController {
  constructor() {
    this.playCtx = null;
    this.sourceNode = null;
    this.isPlaying = false;
    this.activeTrack = "transformed"; // "transformed" | "original"
    this.loop = false;
    this.startTimeCtx = 0;
    this.pauseOffset = 0;
    this.durationSec = 0;
    this.rafId = 0;

    this.origSamples = null;
    this.procSamples = null;
    this.sampleRate = STUDIO_AUDIO_SR;

    // Mic capture / live streaming state
    this.micCtx = null;
    this.micStream = null;
    this.micSource = null;
    this.workletNode = null;
    this.workletUrl = null;
    this.mode = "idle"; // "idle" | "recording" | "streaming"
    this.monitorEnabled = false;
    this.rawChunks = [];
    this.procChunks = [];
    this.capturedSamples = 0;
    this.captureSr = STUDIO_AUDIO_SR;
    this.livePeaksHistory = new Array(72).fill(0);
    this.recordStartMs = 0;

    this.onPlaybackTick = null;
    this.onPlaybackState = null;
    this.onLiveInputPeak = null;
  }

  setClips(origSamples, procSamples, sampleRate = STUDIO_AUDIO_SR) {
    this.origSamples = origSamples;
    this.procSamples = procSamples;
    this.sampleRate = sampleRate;
    const active = this._getActiveSamples();
    this.durationSec = active ? active.length / sampleRate : 0;
    if (this.pauseOffset > this.durationSec) this.pauseOffset = 0;
  }

  _getActiveSamples() {
    return this.activeTrack === "original"
      ? this.origSamples
      : this.procSamples || this.origSamples;
  }

  _ensurePlayCtx() {
    if (!this.playCtx || this.playCtx.state === "closed") {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      this.playCtx = new Ctx();
    }
    if (this.playCtx.state === "suspended") {
      this.playCtx.resume().catch(() => {});
    }
    return this.playCtx;
  }

  play(track = this.activeTrack, offsetSec = null) {
    this.activeTrack = track;
    const samples = this._getActiveSamples();
    if (!samples || !samples.length) return;

    const startAt = offsetSec != null ? Math.max(0, Math.min(offsetSec, this.durationSec)) : this.pauseOffset;
    this._stopSourceOnly();

    const ctx = this._ensurePlayCtx();
    const audioBuf = ctx.createBuffer(1, samples.length, this.sampleRate);
    audioBuf.copyToChannel(samples, 0);

    const src = ctx.createBufferSource();
    src.buffer = audioBuf;
    src.loop = this.loop;
    src.connect(ctx.destination);

    this.durationSec = audioBuf.duration;
    this.pauseOffset = startAt >= this.durationSec - 0.02 ? 0 : startAt;
    this.startTimeCtx = ctx.currentTime - this.pauseOffset;
    this.sourceNode = src;
    this.isPlaying = true;

    src.onended = () => {
      if (this.sourceNode !== src) return;
      if (!this.loop) {
        this.isPlaying = false;
        this.pauseOffset = 0;
        this.sourceNode = null;
        this._stopRaf();
        this.onPlaybackTick?.(0, this.durationSec, 0);
        this.onPlaybackState?.(false, this.activeTrack);
      }
    };

    src.start(0, this.pauseOffset);
    this.onPlaybackState?.(true, this.activeTrack);
    this._startRaf();
  }

  switchTrack(track) {
    if (this.activeTrack === track && this.isPlaying) return;
    const cur = this.getCurrentTime();
    this.activeTrack = track;
    if (this.isPlaying) {
      this.play(track, cur);
    } else {
      this.onPlaybackState?.(false, this.activeTrack);
      this.onPlaybackTick?.(cur, this.durationSec, this.durationSec > 0 ? cur / this.durationSec : 0);
    }
  }

  seekFraction(frac) {
    const f = Math.max(0, Math.min(1, Number(frac) || 0));
    const sec = f * this.durationSec;
    this.pauseOffset = sec;
    if (this.isPlaying) {
      this.play(this.activeTrack, sec);
    } else {
      this.onPlaybackTick?.(sec, this.durationSec, f);
    }
  }

  setLoop(loop) {
    this.loop = Boolean(loop);
    if (this.sourceNode) this.sourceNode.loop = this.loop;
  }

  getCurrentTime() {
    if (!this.isPlaying || !this.playCtx || this.durationSec <= 0) return this.pauseOffset;
    const elapsed = this.playCtx.currentTime - this.startTimeCtx;
    return this.loop ? elapsed % this.durationSec : Math.min(this.durationSec, Math.max(0, elapsed));
  }

  stopPlayback() {
    this._stopSourceOnly();
    this.isPlaying = false;
    this.pauseOffset = 0;
    this._stopRaf();
    this.onPlaybackTick?.(0, this.durationSec, 0);
    this.onPlaybackState?.(false, this.activeTrack);
  }

  _stopSourceOnly() {
    if (this.sourceNode) {
      try {
        this.sourceNode.onended = null;
        this.sourceNode.stop();
        this.sourceNode.disconnect();
      } catch {
        // ignore
      }
      this.sourceNode = null;
    }
  }

  _startRaf() {
    this._stopRaf();
    const tick = () => {
      if (!this.isPlaying) return;
      const cur = this.getCurrentTime();
      const frac = this.durationSec > 0 ? cur / this.durationSec : 0;
      this.onPlaybackTick?.(cur, this.durationSec, frac);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _stopRaf() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  /**
   * Open microphone + AudioWorklet in either:
   * - "record": captures raw PCM chunks with live waveform meter
   * - "stream": attaches a dedicated MessageChannel port directly to studio-worker AudioGraphSession
   *   for real-time off-main-thread voice transformation + optional headphone monitor.
   */
  async startMic({ mode = "record", monitorEnabled = false, bindWorkerPort = null } = {}) {
    this.stopPlayback();
    await this.stopMic();

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone capture requires navigator.mediaDevices.getUserMedia (HTTPS or localhost)");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: !monitorEnabled,
        noiseSuppression: false,
        autoGainControl: true,
      },
      video: false,
    });

    const Ctx = window.AudioContext || window.webkitAudioContext;
    let ctx;
    try {
      ctx = new Ctx({ sampleRate: STUDIO_AUDIO_SR, latencyHint: "interactive" });
    } catch {
      ctx = new Ctx({ latencyHint: "interactive" });
    }
    if (ctx.state === "suspended") await ctx.resume();

    if (!ctx.audioWorklet) {
      stream.getTracks().forEach((t) => t.stop());
      await ctx.close();
      throw new Error("AudioWorklet is not available in this browser context");
    }

    const blob = new Blob([LIVE_WORKLET_SOURCE], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    await ctx.audioWorklet.addModule(url);

    const chunkSize = ctx.sampleRate >= 44100 ? 1024 : 512;
    const node = new AudioWorkletNode(ctx, "lamflow-live-voice-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: {
        chunkSize,
        mode,
        monitorEnabled,
      },
    });

    const source = ctx.createMediaStreamSource(stream);
    source.connect(node);
    node.connect(ctx.destination);

    this.micCtx = ctx;
    this.micStream = stream;
    this.micSource = source;
    this.workletNode = node;
    this.workletUrl = url;
    this.mode = mode === "stream" ? "streaming" : "recording";
    this.monitorEnabled = Boolean(monitorEnabled);
    this.rawChunks = [];
    this.procChunks = [];
    this.capturedSamples = 0;
    this.captureSr = ctx.sampleRate;
    this.livePeaksHistory = new Array(72).fill(0);
    this.recordStartMs = performance.now();

    const maxCaptureSamples = Math.round(ctx.sampleRate * 60);

    node.port.onmessage = (evt) => {
      const d = evt.data;
      if (!d || !d.pcm) return;
      const pcm = new Float32Array(d.pcm);
      if (d.type === "raw_chunk") {
        if (this.capturedSamples < maxCaptureSamples) {
          this.rawChunks.push(pcm);
          this.capturedSamples += pcm.length;
        }
        if (this.mode === "recording") {
          let peak = 0;
          for (let i = 0; i < pcm.length; i++) {
            const a = Math.abs(pcm[i]);
            if (a > peak) peak = a;
          }
          this.livePeaksHistory.push(peak);
          if (this.livePeaksHistory.length > 72) this.livePeaksHistory.shift();
          this.onLiveInputPeak?.(this.livePeaksHistory, (performance.now() - this.recordStartMs) / 1000);
        }
      } else if (d.type === "proc_chunk") {
        if (this.procChunks.length * pcm.length < maxCaptureSamples) {
          this.procChunks.push(pcm);
        }
      }
    };

    if (mode === "stream" && typeof bindWorkerPort === "function") {
      const channel = new MessageChannel();
      node.port.postMessage({ type: "bind_worker", port: channel.port1 }, [channel.port1]);
      await bindWorkerPort(channel.port2, ctx.sampleRate);
    }

    return {
      sampleRate: ctx.sampleRate,
      chunkSize,
      chunkMs: Math.round((chunkSize / ctx.sampleRate) * 10000) / 10,
    };
  }

  setMonitorEnabled(enabled) {
    this.monitorEnabled = Boolean(enabled);
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "set_monitor", enabled: this.monitorEnabled });
    }
  }

  pushStreamPeaks(peaksArr) {
    if (!Array.isArray(peaksArr) || !peaksArr.length) return;
    let peak = 0;
    for (const v of peaksArr) if (v > peak) peak = v;
    this.livePeaksHistory.push(peak);
    if (this.livePeaksHistory.length > 72) this.livePeaksHistory.shift();
    return this.livePeaksHistory;
  }

  async stopMic() {
    const wasMode = this.mode;
    const sr = this.captureSr || STUDIO_AUDIO_SR;
    const rawChunks = this.rawChunks;
    const procChunks = this.procChunks;

    if (this.workletNode) {
      try {
        this.workletNode.port.postMessage({ type: "stop" });
        this.workletNode.port.onmessage = null;
        this.workletNode.disconnect();
      } catch {
        // ignore
      }
      this.workletNode = null;
    }
    if (this.micSource) {
      try {
        this.micSource.disconnect();
      } catch {
        // ignore
      }
      this.micSource = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch {
          // ignore
        }
      });
      this.micStream = null;
    }
    if (this.micCtx) {
      try {
        await this.micCtx.close();
      } catch {
        // ignore
      }
      this.micCtx = null;
    }
    if (this.workletUrl) {
      try {
        URL.revokeObjectURL(this.workletUrl);
      } catch {
        // ignore
      }
      this.workletUrl = null;
    }

    this.mode = "idle";
    this.rawChunks = [];
    this.procChunks = [];
    this.capturedSamples = 0;

    if (wasMode === "idle" || rawChunks.length === 0) return null;
    const rawPcm = concatFloat32Chunks(rawChunks);
    const procPcm = procChunks.length ? concatFloat32Chunks(procChunks) : null;
    return {
      mode: wasMode,
      rawPcm,
      procPcm,
      sampleRate: sr,
      durationSec: rawPcm.length / sr,
    };
  }

  destroy() {
    this.stopPlayback();
    this.stopMic().catch(() => {});
    if (this.playCtx) {
      this.playCtx.close().catch(() => {});
      this.playCtx = null;
    }
  }
}
