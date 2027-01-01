/*
 * AudioWorklet mic capture.
 *
 * Runs on the audio thread : it buffers the mono Float32 input into small blocks (~21 ms at
 * 48 kHz) and posts each block to the main thread, which only keeps them while a push-to-talk press is active. The
 * node stays connected across turns (through a 0-gain sink) so recording can start instantly; the
 * main thread decides what to keep, so no start/stop signalling is needed here.
 *
 * Samples are posted at the context's native sample rate (usually 48 kHz) : the main thread
 * resamples the whole utterance to 16 kHz once it ends (see `buildPCM` in js/media/audio.js).
 */
class RecorderProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // small blocks : the main thread drops the incomplete last one when a push ends, so its
    // size bounds what is lost at the end of an utterance
    this._buf = new Float32Array(1024);
    this._len = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true; // no input connected yet

    const channel = input[0]; // mono
    for (let i = 0; i < channel.length; i++) {
      this._buf[this._len++] = channel[i];
      if (this._len === this._buf.length) {
        // transfer a copy (the internal buffer is reused) to the main thread
        this.port.postMessage(this._buf.slice(0));
        this._len = 0;
      }
    }
    return true; // keep the processor alive
  }
}

registerProcessor("recorder", RecorderProcessor);
