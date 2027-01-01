/*
 * Audio : one AudioContext for both the capture (push-to-talk) and the playback (the spoken
 * segments of the answers). It is created / resumed on a user gesture (iOS unlocks audio there).
 */

const TARGET_RATE = 16000;     // what the STT wants : sending the native 48 kHz triples the upload

let context = null;

export function unlockAudio() {
  if (!context) context = new AudioContext();
  context.resume().catch(() => {});
  return context;
}

/* ── Playback : a sequential queue of segments, tagged with their exchange ─────────────── */

export class Player {
  constructor(onChange) {
    this.onChange = onChange || (() => {});
    this.queue = [];
    this.current = null;        // {exchangeId, index, source}
  }

  playing() { return this.current !== null; }

  /* The exchange whose audio is playing, or null. */
  exchangeId() { return this.current ? this.current.exchangeId : null; }

  /* Queue the int16 PCM of a segment. */
  enqueue(exchangeId, index, payload, rate) {
    if (!context) return;
    const int16 = new Int16Array(payload, 0, Math.floor(payload.byteLength / 2));
    if (!int16.length) return;

    const f32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) f32[i] = int16[i] / 32768;
    const buffer = context.createBuffer(1, f32.length, rate || 22050);
    buffer.copyToChannel(f32, 0);

    this.queue.push({ exchangeId, index, buffer });
    this.pump();
  }

  pump() {
    if (this.current || !this.queue.length || !context) return;
    const item = this.queue.shift();

    const source = context.createBufferSource();
    source.buffer = item.buffer;
    source.connect(context.destination);
    source.onended = () => {
      if (!this.current || this.current.source !== source) return;
      this.current = null;
      this.pump();
      this.onChange();
    };
    this.current = { exchangeId: item.exchangeId, index: item.index, source };
    source.start();
    this.onChange();
  }

  /* Drop the queued and playing audio (of `exchangeId` only, when given). */
  flush(exchangeId) {
    this.queue = this.queue.filter((item) => {
      return exchangeId !== undefined && item.exchangeId !== exchangeId;
    });
    if (this.current && (exchangeId === undefined || this.current.exchangeId === exchangeId)) {
      const source = this.current.source;
      this.current = null;
      try { source.onended = null; source.stop(); } catch (e) {}
      this.pump();
    }
    this.onChange();
  }
}

/* ── Capture ───────────────────────────────────────────────────────────────────────────── */

/*
 * The microphone is acquired once (kept open across pushes for a zero-latency push-to-talk) ;
 * the capture graph stays connected through a 0-gain sink, and the blocks are only kept while
 * recording.
 */
export class Recorder {
  constructor() {
    this.stream = null;
    this.chunks = [];
    this.recording = false;
    this.rate = 48000;
  }

  ensure() {
    if (this.stream) return Promise.resolve();
    const ctx = unlockAudio();

    return navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
    }).then((stream) => {
      this.stream = stream;
      this.rate = ctx.sampleRate;
      const source = ctx.createMediaStreamSource(stream);
      const sink = ctx.createGain();
      sink.gain.value = 0;                  // keep the node pulled without echoing the mic
      sink.connect(ctx.destination);

      return ctx.audioWorklet.addModule("/static/recorder-worklet.js").then(() => {
        const node = new AudioWorkletNode(ctx, "recorder");
        node.port.onmessage = (e) => { if (this.recording) this.chunks.push(e.data); };
        source.connect(node);
        node.connect(sink);
      });
    });
  }

  start() {
    this.chunks = [];
    this.recording = true;
  }

  /* Stop recording : the captured blocks, and their duration in seconds. */
  stop() {
    this.recording = false;
    const chunks = this.chunks;
    this.chunks = [];
    return { chunks, rate: this.rate, duration: lengthOf(chunks) / this.rate };
  }
}

function lengthOf(chunks) { return chunks.reduce((total, chunk) => total + chunk.length, 0); }

function concatFloats(chunks) {
  const out = new Float32Array(lengthOf(chunks));
  let offset = 0;
  chunks.forEach((chunk) => { out.set(chunk, offset); offset += chunk.length; });
  return out;
}

function floatsToPCM(samples) {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i] < -1 ? -1 : samples[i] > 1 ? 1 : samples[i];
    out[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
  }
  return out;
}

/*
 * {pcm (Int16Array), rate} of the captured blocks. The mic runs at the hardware rate (48 kHz
 * almost everywhere) while the STT works at 16 kHz : resampling here divides the upload by
 * three. A failure sends the native rate, the server resamples.
 */
export function buildPCM(chunks, srcRate) {
  const flat = concatFloats(chunks);
  const raw = () => ({ pcm: floatsToPCM(flat), rate: srcRate });
  if (srcRate === TARGET_RATE || !flat.length) return Promise.resolve(raw());

  try {
    const offline = new OfflineAudioContext(1, Math.max(1, Math.round(flat.length * TARGET_RATE / srcRate)), TARGET_RATE);
    const buffer = offline.createBuffer(1, flat.length, srcRate);
    buffer.copyToChannel(flat, 0);
    const source = offline.createBufferSource();
    source.buffer = buffer;
    source.connect(offline.destination);
    source.start();
    return offline.startRendering().then((rendered) => {
      return { pcm: floatsToPCM(rendered.getChannelData(0)), rate: TARGET_RATE };
    }).catch(raw);
  } catch (e) {
    return Promise.resolve(raw());
  }
}
