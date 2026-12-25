/*
 * Audio : one AudioContext for both the capture (push-to-talk) and the playback (the spoken
 * segments of the answers). It is created / resumed on a user gesture (iOS unlocks audio there).
 */

export var TARGET_RATE = 16000;     // what the STT wants : sending the native 48 kHz triples the upload

var context = null;

export function unlockAudio() {
  if (!context) context = new (window.AudioContext || window.webkitAudioContext)();
  context.resume().catch(function () {});
  return context;
}

export function audioContext() { return context; }

/* ── Playback : a sequential queue of segments, tagged with their exchange ─────────────── */

export function Player(onChange) {
  this.onChange = onChange || function () {};
  this.queue = [];
  this.current = null;        // {exchangeId, index, source}
}

Player.prototype.playing = function () { return this.current !== null; };

/* The exchange whose audio is playing, or null. */
Player.prototype.exchangeId = function () { return this.current ? this.current.exchangeId : null; };

/* Queue the int16 PCM of a segment. */
Player.prototype.enqueue = function (exchangeId, index, payload, rate) {
  if (!context) return;
  var int16 = new Int16Array(payload, 0, Math.floor(payload.byteLength / 2));
  if (!int16.length) return;

  var f32 = new Float32Array(int16.length);
  for (var i = 0; i < int16.length; i++) f32[i] = int16[i] / 32768;
  var buffer = context.createBuffer(1, f32.length, rate || 22050);
  buffer.copyToChannel(f32, 0);

  this.queue.push({ exchangeId: exchangeId, index: index, buffer: buffer });
  this.pump();
};

Player.prototype.pump = function () {
  if (this.current || !this.queue.length || !context) return;
  var self = this, item = this.queue.shift();

  var source = context.createBufferSource();
  source.buffer = item.buffer;
  source.connect(context.destination);
  source.onended = function () {
    if (!self.current || self.current.source !== source) return;
    self.current = null;
    self.pump();
    self.onChange();
  };
  this.current = { exchangeId: item.exchangeId, index: item.index, source: source };
  source.start();
  this.onChange();
};

/* Drop the queued and playing audio (of `exchangeId` only, when given). */
Player.prototype.flush = function (exchangeId) {
  this.queue = this.queue.filter(function (item) {
    return exchangeId !== undefined && item.exchangeId !== exchangeId;
  });
  if (this.current && (exchangeId === undefined || this.current.exchangeId === exchangeId)) {
    var source = this.current.source;
    this.current = null;
    try { source.onended = null; source.stop(); } catch (e) {}
    this.pump();
  }
  this.onChange();
};

/* ── Capture ───────────────────────────────────────────────────────────────────────────── */

/*
 * The microphone is acquired once (kept open across pushes for a zero-latency push-to-talk) ;
 * the capture graph stays connected through a 0-gain sink, and the blocks are only kept while
 * recording.
 */
export function Recorder() {
  this.stream = null;
  this.chunks = [];
  this.recording = false;
  this.rate = 48000;
}

Recorder.prototype.ensure = function () {
  var self = this;
  if (this.stream) return Promise.resolve();
  var ctx = unlockAudio();

  return navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
  }).then(function (stream) {
    self.stream = stream;
    self.rate = ctx.sampleRate;
    var source = ctx.createMediaStreamSource(stream);
    var sink = ctx.createGain();
    sink.gain.value = 0;                  // keep the node pulled without echoing the mic
    sink.connect(ctx.destination);

    if (ctx.audioWorklet) {
      return ctx.audioWorklet.addModule("/static/recorder-worklet.js").then(function () {
        var node = new AudioWorkletNode(ctx, "recorder");
        node.port.onmessage = function (e) { if (self.recording) self.chunks.push(e.data); };
        source.connect(node);
        node.connect(sink);
      });
    }
    // Fallback (older Safari) : ScriptProcessor, deprecated but universally supported
    var processor = ctx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = function (e) {
      if (self.recording) self.chunks.push(e.inputBuffer.getChannelData(0).slice(0));
    };
    source.connect(processor);
    processor.connect(sink);
  });
};

Recorder.prototype.start = function () {
  this.chunks = [];
  this.recording = true;
};

/* Stop recording : the captured blocks, and their duration in seconds. */
Recorder.prototype.stop = function () {
  this.recording = false;
  var chunks = this.chunks, total = 0;
  this.chunks = [];
  for (var i = 0; i < chunks.length; i++) total += chunks[i].length;
  return { chunks: chunks, rate: this.rate, duration: total / this.rate };
};

function concatFloats(chunks) {
  var total = 0, i;
  for (i = 0; i < chunks.length; i++) total += chunks[i].length;
  var out = new Float32Array(total), offset = 0;
  for (i = 0; i < chunks.length; i++) { out.set(chunks[i], offset); offset += chunks[i].length; }
  return out;
}

function floatsToPCM(samples) {
  var out = new Int16Array(samples.length);
  for (var i = 0; i < samples.length; i++) {
    var s = samples[i] < -1 ? -1 : samples[i] > 1 ? 1 : samples[i];
    out[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
  }
  return out;
}

/*
 * {pcm (Int16Array), rate} of the captured blocks. The mic runs at the hardware rate (48 kHz
 * almost everywhere) while the STT works at 16 kHz : resampling here divides the upload by
 * three. OfflineAudioContext does it natively ; if the browser refuses a 16 kHz context (old
 * Safari), the native rate is sent, and the server resamples.
 */
export function buildPCM(chunks, srcRate) {
  var flat = concatFloats(chunks);
  var Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  var raw = { pcm: floatsToPCM(flat), rate: srcRate };

  if (srcRate === TARGET_RATE || !Offline || !flat.length) return Promise.resolve(raw);

  try {
    var octx = new Offline(1, Math.max(1, Math.round(flat.length * TARGET_RATE / srcRate)), TARGET_RATE);
    var buffer = octx.createBuffer(1, flat.length, srcRate);
    buffer.copyToChannel(flat, 0);
    var src = octx.createBufferSource();
    src.buffer = buffer;
    src.connect(octx.destination);
    src.start();
    return octx.startRendering().then(function (rendered) {
      return { pcm: floatsToPCM(rendered.getChannelData(0)), rate: TARGET_RATE };
    }).catch(function () { return raw; });
  } catch (e) {
    return Promise.resolve(raw);
  }
}
