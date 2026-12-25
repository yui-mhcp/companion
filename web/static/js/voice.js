/*
 * The voice mode (the DM only) : the push-to-talk pad, its recording, the camera, and the loading of
 * the voice models. A recorded utterance is sent as a `voice` input (its PCM in a binary frame), the
 * photo of the camera uploaded first and referenced by it.
 *
 * Two gestures share the pad, told apart by how long it is held :
 *   - a hold (>= TAP_HOLD_MS) records while pressed and submits on release ;
 *   - a short tap locks the recording on, and the next tap stops and submits it. This "tap to talk"
 *     needs no sustained press, far easier with a motor impairment or a screen reader.
 * Space / Enter toggle the capture : the pad is fully usable without a pointer.
 */
import { newId } from "./protocol.js";
import { state, addLocalExchange, addNotice, hasCapability, profileModels, canLoad } from "./state.js";
import { Recorder, buildPCM, unlockAudio } from "./audio.js";
import { Camera } from "./camera.js";
import { identify } from "./images.js";
import { t } from "./i18n.js";

export var TEXT = "text";
export var VOICE = "voice";

var TAP_HOLD_MS = 400;          // below this, a press on the pad is a tap (toggle), not a hold
var MIN_DURATION = 0.2;         // an accidental tap is too short to be speech (seconds)

/* Whether the voice profile is loaded. */
export function voiceReady() { return hasCapability(VOICE); }

/* Whether a model of the voice profile (beyond the LLM) is loaded or loading. */
export function voiceActive() {
  return profileModels(VOICE).some(function (name) {
    return name !== "llm" && (state.models[name] === "ready" || state.models[name] === "loading");
  });
}

/*
 * elements : {pad, label, cameraBtn, cameraWrap, cameraVideo, keyboardBtn}
 * app :
 *   - transport, player, sent ({uploads}) : the socket, the audio player, the uploads sent
 *   - control(action, profile), wakeServer(withVoice), render(), pref(key, value)
 *   - currentExchange(), stopping() : our running exchange, whether the machine is closing / going down
 *   - onKeyboard() : back to the composer
 */
export function Voice(elements, app) {
  var self = this;
  this.el = elements;
  this.app = app;
  this.recorder = new Recorder();
  this.camera = new Camera(elements.cameraVideo);
  this.pressStart = 0;

  var pad = elements.pad;
  var endHold = function () { if (state.recording && !state.recordLocked) self.stopRecording(); };

  // pointer events cover touch + mouse ; touch-action:none (CSS) stops scrolling
  pad.addEventListener("pointerdown", function (e) {
    e.preventDefault();
    if (!voiceReady()) { self.startVoice(); return; }      // the pad starts the voice first
    if (state.recordLocked) { self.stopRecording(); return; }   // a tap while locked : end the push
    self.pressStart = Date.now();
    self.startRecording();
  });
  pad.addEventListener("pointerup", function (e) {
    e.preventDefault();
    if (!state.recording || state.recordLocked) return;
    // too short to be a deliberate hold : keep listening until the next tap
    if (Date.now() - self.pressStart < TAP_HOLD_MS) self.lockRecording();
    else self.stopRecording();
  });
  // a cancelled or wandering pointer only ends a hold : a tap-locked capture survives the finger leaving the pad
  pad.addEventListener("pointercancel", endHold);
  pad.addEventListener("pointerleave", endHold);
  window.addEventListener("pointerup", endHold);

  pad.addEventListener("keydown", function (e) {
    if (e.key !== " " && e.key !== "Enter" && e.code !== "Space") return;
    if (e.repeat) return;
    e.preventDefault();               // no page scroll, no synthesised click on keyup
    if (!voiceReady()) { self.startVoice(); return; }
    if (state.recording) { self.stopRecording(); return; }
    if (self.startRecording()) self.lockRecording();
  });

  elements.keyboardBtn.addEventListener("click", function () {
    self.leave();
    app.onKeyboard();
  });

  elements.cameraBtn.addEventListener("click", function () {
    if (self.camera.isOn()) { self.camera.close(); app.render(); return; }
    self.camera.open().then(app.render).catch(function (err) {
      addNotice(t("voice.camera_failed", { error: err && err.name || err }));
      app.render();
    });
  });
}

/* ── Mode ─────────────────────────────────────────────────────────────────────────────── */

/* Switch to the voice (never in a room) : the machine woken up, or the models loaded. */
Voice.prototype.enter = function (inRoom) {
  if (inRoom) return;
  state.mode = VOICE;
  this.app.pref("mode", VOICE);
  if (state.server === "off") this.app.wakeServer(true);
  else if (state.session && !voiceReady()) this.load();
  else this.warm();
  this.app.render();
};

Voice.prototype.leave = function () {
  if (state.recording) this.cancelRecording();
  if (this.camera.isOn()) this.camera.close();
  state.mode = TEXT;
  this.app.pref("mode", TEXT);
  this.app.render();
};

/* A user gesture : the AudioContext created / resumed (iOS unlocks audio here) and the mic warmed. A
 * missing mic never prevents the loading : the user can fix the permission meanwhile. */
Voice.prototype.warm = function () {
  var app = this.app;
  try {
    unlockAudio();
    this.recorder.ensure().catch(function (err) {
      addNotice(t("voice.mic_failed", { error: err && err.name || err }));
      app.render();
    });
  } catch (e) {
    addNotice(t("voice.audio_failed", { error: e }));
  }
};

Voice.prototype.load = function () {
  this.warm();
  if (!voiceReady() && !voiceActive()) this.app.control("load", VOICE);
  this.app.render();
};

Voice.prototype.release = function () {
  this.app.player.flush();
  if (this.camera.isOn()) this.camera.close();
  this.app.control("release", VOICE);
  this.leave();
};

/* The pad pressed while the voice is not loaded : loaded when the user may. */
Voice.prototype.startVoice = function () {
  if (state.session && canLoad(VOICE) && !voiceActive()) this.load();
};

/* ── Push-to-talk ─────────────────────────────────────────────────────────────────────── */

Voice.prototype.startRecording = function () {
  if (!voiceReady() || state.recording || !state.session) return false;
  unlockAudio();
  this.recorder.start();
  state.recording = true;
  // barge-in : silence the previous answer locally… and cut its generation on the server
  this.app.player.flush();
  var running = this.app.currentExchange();
  if (running && running.modality === VOICE) this.app.transport.send({ type: "abort", exchange_id: running.id });
  if (navigator.vibrate) { try { navigator.vibrate(10); } catch (e) {} }
  this.app.render();
  return true;
};

Voice.prototype.lockRecording = function () {
  state.recordLocked = true;
  this.app.render();
};

Voice.prototype.cancelRecording = function () {
  this.recorder.stop();
  state.recording = false;
  state.recordLocked = false;
};

Voice.prototype.stopRecording = function () {
  if (!state.recording) return;
  var self = this, captured = this.recorder.stop();
  state.recording = false;
  state.recordLocked = false;
  this.app.render();

  if (captured.duration < MIN_DURATION) return;
  Promise.all([buildPCM(captured.chunks, captured.rate), this.camera.snapshot()]).then(function (res) {
    return self.submit(res[0], res[1]);
  }).catch(function (err) {
    addNotice(t("voice.send_failed", { error: err }));
    self.app.render();
  });
};

/* Upload the photo (if any), then send the voice input that references it. */
Voice.prototype.submit = function (audio, photo) {
  var app = this.app;
  var prepared = photo && window.crypto && crypto.subtle ? identify(photo) : Promise.resolve(null);
  return prepared.then(function (image) {
    if (!image) return [];
    return image.blob.arrayBuffer().then(function (buffer) {
      if (!app.transport.sendFrame({ type: "upload", id: image.id, mime: image.mime, ref: image.id }, buffer)) return [];
      app.sent.uploads[image.id] = true;
      state.uploads[image.id] = image.url;
      return [image.id];
    });
  }).then(function (attachments) {
    var id = newId("v");
    var header = { type: "input", exchange_id: id, modality: VOICE, rate: audio.rate, dtype: "int16" };
    if (attachments.length) header.attachments = attachments;

    if (!app.transport.sendFrame(header, audio.pcm)) {
      addNotice(t("voice.disconnected"));
    } else {
      addLocalExchange(id, VOICE);
      state.current = id;
    }
    app.render();
  });
};

/* ── Rendering ────────────────────────────────────────────────────────────────────────── */

Voice.prototype.render = function () {
  var el = this.el, app = this.app, on = this.camera.isOn();
  el.cameraWrap.hidden = !on;
  el.cameraBtn.setAttribute("aria-pressed", on ? "true" : "false");
  el.cameraBtn.setAttribute("aria-label", t(on ? "voice.camera_off" : "voice.camera_on"));
  el.cameraBtn.disabled = !voiceReady();

  var loading = voiceActive() && !voiceReady() || (state.pending && state.pending.action === "load");
  var stopping = app.stopping();
  if (stopping === "closing") {
    this.setPad(t("voice.closing"), { disabled: true, busy: true });
  } else if (stopping || state.server === "off" || state.server === "unknown") {
    this.setPad(state.server === "off" ? t("status.off") : "…", { disabled: true });
  } else if (state.server === "booting" || !state.session) {
    this.setPad(t("voice.waking"), { disabled: true, busy: true });
  } else if (!voiceReady()) {
    if (loading) this.setPad(t("status.loading_tts"), { disabled: true, busy: true });
    else if (canLoad(VOICE)) this.setPad(t("voice.start"), {});
    else this.setPad(t("voice.unavailable"), { disabled: true });
  } else if (state.recording) {
    this.setPad(t(state.recordLocked ? "voice.listening_locked" : "voice.listening"), { recording: true });
  } else if (app.player.playing()) {
    this.setPad(t("voice.speaking"), {});
  } else if (app.currentExchange()) {
    this.setPad(t("voice.thinking"), { busy: true });
  } else {
    this.setPad(t("voice.talk"), {});
  }
};

Voice.prototype.setPad = function (label, opts) {
  if (this.el.label.textContent !== label) this.el.label.textContent = label;
  this.el.pad.disabled = !!opts.disabled;
  this.el.pad.classList.toggle("is-recording", !!opts.recording);
  this.el.pad.classList.toggle("is-busy", !!opts.busy);
};
