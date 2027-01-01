/* The messages of the bot (see net/protocol.js) : reduced into the state (state/reducer.js), and what else they do. */
import { errorText } from "../core/errors.js";
import { t } from "../core/i18n.js";
import { PROTOCOL_VERSION, isAborted } from "../net/protocol.js";
import { reduce } from "../state/reducer.js";
import { state, VOICE, canLoad, voiceReady } from "../state/store.js";
import { addNotice, exchangeOf } from "../state/thread.js";
import { app } from "./app.js";
import { acknowledge, onSession, sent } from "./delivery.js";
import { controlFailed, noticeError, onNotice, settlePending } from "./machine.js";
import { render } from "./render.js";

const HANDLERS = {
  hello(message) {
    const { current } = state, { admin, rooms } = app.panels;
    reduce(message);
    state.stale = message.protocol !== PROTOCOL_VERSION;
    if (state.stale) updateApp();
    onSession(current);
    if (state.autoLoad || state.mode === VOICE) startVoice();
    if (message.is_admin) admin.load();
    else { admin.close(); rooms.close(); }
    app.thread.followBottom();
  },

  // the answer of a request (an upload is answered too : nothing waits for it)
  reply(message) { app.requests.settle(message.ref, null, message.data); },

  state(message) {
    reduce(message);
    settlePending();
  },

  exchange(message) {
    acknowledge(message.exchange_id);
    reduce(message);
    // an interrupted exchange is not heard anymore : drop its audio
    if (isAborted(message.status)) app.player.flush(message.exchange_id);
  },

  message(message) {
    acknowledge(message.exchange_id);
    reduce(message);
  },

  segment(message, payload) {
    const exchange = exchangeOf(message.exchange_id);
    if (payload && !(exchange && isAborted(exchange.status))) {
      app.player.enqueue(message.exchange_id, message.index, payload, message.rate);
    }
  },

  error(message) {
    const { ref, code } = message;
    if (app.requests.settle(ref, { code, detail: message.detail || null })) return;
    controlFailed(ref);
    if (ref && sent.uploads[ref]) {
      delete sent.uploads[ref];
      addNotice(t("controls.file_refused", { error: errorText(code) }));
    } else noticeError(message);
  },

  // a session boundary (`closed`) : a separator in the thread, the waiting inputs below it
  session(message) {
    reduce(message);
    app.player.flush();
  },

  notice(message) {
    reduce(message);
    onNotice(message.ref);
  }
};

export function onMessage(message, payload) {
  (Object.hasOwn(HANDLERS, message.type) ? HANDLERS[message.type] : reduce)(message, payload);
  render();
}

/* This front-end is older than the bot : ask for the new one. */
function updateApp() {
  if (!navigator.serviceWorker) return;
  navigator.serviceWorker.getRegistration().then((registration) => { if (registration) registration.update(); }).catch(() => {});
}

/* The voice asked before the session opened : loaded, or left when the user may not load it. */
function startVoice() {
  state.autoLoad = false;
  if (voiceReady()) return;
  if (canLoad(VOICE)) app.voice.load();
  else app.voice.leave();
}
