/*
 * The machine of the assistant and its models : waking it up (once per need), powering it off, loading or releasing the
 * voice.
 */
import { errorText } from "../core/errors.js";
import { t } from "../core/i18n.js";
import { newId } from "../net/protocol.js";
import { state, modelsWith, voiceActive, voiceReady } from "../state/store.js";
import { addNotice } from "../state/thread.js";
import { app } from "./app.js";
import { render } from "./render.js";

const SHUTDOWN_GRACE = 15000;     // ignore /status while the machine actually goes down
// the bot closes the sessions before powering off (final summary, memory cards) : up to its own
// bound (10 min), then the machine goes down — past this delay, we stop waiting for its answer
const CLOSING_TIMEOUT = 11 * 60 * 1000;
const PENDING_TIMEOUT = 120000;   // a control whose effect never shows is forgotten after this

let down = false;                 // the machine is going down
let closing = null;               // the shutdown asked, while the bot closes the sessions : {ref, timer}
let wakeRequested = false;        // a wake-up was asked since the server was last seen up

/* What keeps the machine from taking anything : "closing" (the bot closes the sessions), "down", or null. */
export function stopping() { return closing ? "closing" : down ? "down" : null; }

/* The machine is `server` now (see `Transport`), `data` : what the gateway told with it. */
export function onServer(server, data) {
  if (down && server !== "off") return;
  if (data && typeof data.can_wake === "boolean") state.canWake = data.can_wake;
  if (data && typeof data.is_admin === "boolean") {
    state.gatewayAdmin = data.is_admin;
    if (!state.gatewayAdmin) app.panels.accounts.close();
  }
  state.server = server;
  if (server !== "ready") state.session = null;
  else wakeRequested = false;
  // a message is waiting : the machine is woken up for it
  if (server === "off" && app.outbox.items.length) ensureServer();
  render();
}

/* The socket is gone. */
export function onDisconnected() {
  app.requests.failAll("disconnected");
  // the machine went down while it was closing the sessions : it is shutting down
  if (closing) return goDown();
  state.session = null;
  if (state.recording) app.voice.cancelRecording();
  render();
}

/* Send a control (of the room `channel`, when given) ; returns its `ref` (null when the socket could not take it). */
export function control(action, profile, channel) {
  const ref = newId("r"), message = { type: "control", action, ref };
  if (profile) message.profile = profile;
  if (channel) message.channel = channel;
  if (!app.transport.send(message)) return null;
  if (action === "load" || action === "release") {
    state.pending = { action, ref };
    setTimeout(() => {
      if (state.pending && state.pending.ref === ref) { state.pending = null; render(); }
    }, PENDING_TIMEOUT);
  }
  return ref;
}

/* A pending control is over once the models reflect it. */
export function settlePending() {
  const action = state.pending && state.pending.action;
  const over = action === "load" ? voiceReady() || modelsWith("error").length || modelsWith("loading").length
    : action === "release" && !voiceActive();
  if (over) state.pending = null;
}

/* The `error` of the message `ref` : a control refused is over. */
export function controlFailed(ref) {
  if (state.pending && ref === state.pending.ref) state.pending = null;
  if (closing && ref === closing.ref) stopClosing();
}

/* A failure of the assistant or of its machine, told in the thread on screen. */
export function noticeError(err) {
  addNotice(t("controls.error", { error: errorText(err && err.code) }));
}

export function wakeServer(withVoice) {
  if (!state.canWake) return;
  wakeRequested = true;
  if (withVoice) state.autoLoad = true;
  app.transport.wake().catch((err) => {
    state.autoLoad = false;
    addNotice(t("controls.wake_failed", { error: err.message }));
    app.transport.setServer("off");
  });
  render();
}

/*
 * Ask for the machine when an input waits for it (once per wake-up), when the user may wake it. `again` : a new input is a
 * new reason to wake it, even after a wake-up that gave up, or after it was powered off from here.
 */
export function ensureServer(again) {
  if (state.server !== "off" || down || !state.canWake || (wakeRequested && !again)) return;
  wakeServer(false);
}

/*
 * Powering the machine off : the bot first closes the sessions (their final summary and memory
 * cards — the end of a chat), which may take a minute or two. The socket stays open meanwhile ;
 * the answer of the shutdown (its notice), the loss of the socket or a timeout end the wait.
 */
export function shutdownServer() {
  if (!state.session || !state.session.isAdmin || closing) return;
  if (!window.confirm(t("controls.confirm_shutdown"))) return;

  const ref = control("shutdown");
  if (ref) {
    app.player.flush();
    app.voice.leave();
    state.autoLoad = false;
    closing = { ref, timer: setTimeout(goDown, CLOSING_TIMEOUT) };
  } else addNotice(t("controls.shutdown_failed"));
  render();
}

/* The notice `ref` : the answer of the shutdown, the sessions are closed and the machine goes down. */
export function onNotice(ref) {
  if (closing && ref === closing.ref) goDown();
}

function stopClosing() {
  if (closing) clearTimeout(closing.timer);
  closing = null;
}

/* The machine is going down : stop talking to it for a while. */
function goDown() {
  stopClosing();
  state.pending = null;
  state.session = null;
  state.server = "off";
  down = true;
  wakeRequested = true;         // a waiting message must not wake it up right away
  app.transport.shutdown(SHUTDOWN_GRACE);
  setTimeout(() => { down = false; render(); }, SHUTDOWN_GRACE);
  render();
}
