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
import { pref } from "../core/config.js";
import { t } from "../core/i18n.js";
import { Recorder, buildPCM, unlockAudio } from "../media/audio.js";
import { Camera } from "../media/camera.js";
import { identify } from "../media/images.js";
import { newId } from "../net/protocol.js";
import { state, TEXT, VOICE, canLoad, voiceActive, voiceReady } from "../state/store.js";
import { addLocalExchange, addNotice, currentExchange } from "../state/thread.js";

const TAP_HOLD_MS = 400;          // below this, a press on the pad is a tap (toggle), not a hold
const MIN_DURATION = 0.2;         // an accidental tap is too short to be speech (seconds)

/*
 * elements : {pad, label, cameraBtn, cameraWrap, cameraVideo, keyboardBtn}
 * app :
 *   - transport, player, sent ({uploads}) : the socket, the audio player, the uploads sent
 *   - control(action, profile), wakeServer(withVoice), render()
 *   - stopping() : "closing" (the bot closes the sessions), "down" (the machine goes down), null
 *   - onKeyboard() : back to the composer
 */
export class Voice {
  constructor(elements, app) {
    this.el = elements;
    this.app = app;
    this.recorder = new Recorder();
    this.camera = new Camera(elements.cameraVideo);
    this.pressStart = 0;

    const pad = elements.pad;
    const endHold = () => { if (state.recording && !state.recordLocked) this.stopRecording(); };

    // pointer events cover touch + mouse ; touch-action:none (CSS) stops scrolling
    pad.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      if (!voiceReady()) { this.startVoice(); return; }      // the pad starts the voice first
      if (state.recordLocked) { this.stopRecording(); return; }   // a tap while locked : end the push
      this.pressStart = Date.now();
      this.startRecording();
    });
    pad.addEventListener("pointerup", (e) => {
      e.preventDefault();
      if (!state.recording || state.recordLocked) return;
      // too short to be a deliberate hold : keep listening until the next tap
      if (Date.now() - this.pressStart < TAP_HOLD_MS) this.lockRecording();
      else this.stopRecording();
    });
    // a cancelled or wandering pointer only ends a hold : a tap-locked capture survives the finger leaving the pad
    pad.addEventListener("pointercancel", endHold);
    pad.addEventListener("pointerleave", endHold);
    window.addEventListener("pointerup", endHold);

    pad.addEventListener("keydown", (e) => {
      if (e.key !== " " && e.key !== "Enter" && e.code !== "Space") return;
      if (e.repeat) return;
      e.preventDefault();               // no page scroll, no synthesised click on keyup
      if (!voiceReady()) { this.startVoice(); return; }
      if (state.recording) { this.stopRecording(); return; }
      if (this.startRecording()) this.lockRecording();
    });

    elements.keyboardBtn.addEventListener("click", () => {
      this.leave();
      app.onKeyboard();
    });

    elements.cameraBtn.addEventListener("click", () => {
      if (this.camera.isOn()) { this.camera.close(); app.render(); return; }
      this.camera.open().then(app.render).catch((err) => {
        addNotice(t("voice.camera_failed", { error: err && err.name || err }));
        app.render();
      });
    });
  }

  /* ── Mode ─────────────────────────────────────────────────────────────────────────────── */

  /* Switch to the voice : the machine woken up, or the models loaded. */
  enter() {
    state.mode = VOICE;
    pref("mode", VOICE);
    if (state.server === "off") this.app.wakeServer(true);
    else if (state.session && !voiceReady()) this.load();
    else this.warm();
    this.app.render();
  }

  leave() {
    if (state.recording) this.cancelRecording();
    if (this.camera.isOn()) this.camera.close();
    state.mode = TEXT;
    pref("mode", TEXT);
    this.app.render();
  }

  /* A user gesture : the AudioContext created / resumed (iOS unlocks audio here) and the mic warmed. A
   * missing mic never prevents the loading : the user can fix the permission meanwhile. */
  warm() {
    const app = this.app;
    try {
      unlockAudio();
      this.recorder.ensure().catch((err) => {
        addNotice(t("voice.mic_failed", { error: err && err.name || err }));
        app.render();
      });
    } catch (e) {
      addNotice(t("voice.audio_failed", { error: e }));
    }
  }

  load() {
    this.warm();
    if (!voiceReady() && !voiceActive()) this.app.control("load", VOICE);
    this.app.render();
  }

  release() {
    this.app.player.flush();
    if (this.camera.isOn()) this.camera.close();
    this.app.control("release", VOICE);
    this.leave();
  }

  /* The pad pressed while the voice is not loaded : loaded when the user may. */
  startVoice() {
    if (state.session && canLoad(VOICE) && !voiceActive()) this.load();
  }

  /* ── Push-to-talk ─────────────────────────────────────────────────────────────────────── */

  startRecording() {
    if (!voiceReady() || state.recording || !state.session) return false;
    unlockAudio();
    this.recorder.start();
    state.recording = true;
    // barge-in : silence the previous answer locally… and cut its generation on the server
    this.app.player.flush();
    const running = currentExchange();
    if (running && running.modality === VOICE) this.app.transport.send({ type: "abort", exchange_id: running.id });
    if (navigator.vibrate) { try { navigator.vibrate(10); } catch (e) {} }
    this.app.render();
    return true;
  }

  lockRecording() {
    state.recordLocked = true;
    this.app.render();
  }

  cancelRecording() {
    this.recorder.stop();
    state.recording = false;
    state.recordLocked = false;
  }

  stopRecording() {
    if (!state.recording) return;
    const captured = this.recorder.stop();
    state.recording = false;
    state.recordLocked = false;
    this.app.render();

    if (captured.duration < MIN_DURATION) return;
    Promise.all([buildPCM(captured.chunks, captured.rate), this.camera.snapshot()]).then((res) => {
      return this.submit(res[0], res[1]);
    }).catch((err) => {
      addNotice(t("voice.send_failed", { error: err }));
      this.app.render();
    });
  }

  /* Upload the photo (if any), then send the voice input that references it. */
  submit(audio, photo) {
    const app = this.app;
    const prepared = photo && crypto.subtle ? identify(photo) : Promise.resolve(null);
    return prepared.then((image) => {
      if (!image) return [];
      return image.blob.arrayBuffer().then((buffer) => {
        if (!app.transport.sendFrame({ type: "upload", id: image.id, mime: image.mime, ref: image.id }, buffer)) return [];
        app.sent.uploads[image.id] = true;
        state.uploads[image.id] = image.url;
        return [image.id];
      });
    }).then((attachments) => {
      const id = newId("v");
      const header = { type: "input", exchange_id: id, modality: VOICE, rate: audio.rate, dtype: "int16" };
      if (attachments.length) header.attachments = attachments;

      if (!app.transport.sendFrame(header, audio.pcm)) {
        addNotice(t("voice.disconnected"));
      } else {
        addLocalExchange(id, VOICE);
        state.current = id;
      }
      app.render();
    });
  }

  /* ── Rendering ────────────────────────────────────────────────────────────────────────── */

  render() {
    const el = this.el, app = this.app, on = this.camera.isOn();
    el.cameraWrap.hidden = !on;
    el.cameraBtn.setAttribute("aria-pressed", on ? "true" : "false");
    el.cameraBtn.setAttribute("aria-label", t(on ? "voice.camera_off" : "voice.camera_on"));
    el.cameraBtn.disabled = !voiceReady();

    const loading = voiceActive() && !voiceReady() || (state.pending && state.pending.action === "load");
    const stopping = app.stopping();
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
    } else if (currentExchange()) {
      this.setPad(t("voice.thinking"), { busy: true });
    } else {
      this.setPad(t("voice.talk"), {});
    }
  }

  setPad(label, opts) {
    if (this.el.label.textContent !== label) this.el.label.textContent = label;
    this.el.pad.disabled = !!opts.disabled;
    this.el.pad.classList.toggle("is-recording", !!opts.recording);
    this.el.pad.classList.toggle("is-busy", !!opts.busy);
  }
}
