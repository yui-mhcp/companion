/*
 * The mirror of the threads in localStorage, so that they are still there when the server sleeps (the `hello` of the next
 * session replaces them, see reducer.js).
 */
import { pref } from "../core/config.js";
import { state, DM, inThread, isVisible, keepChannel, keyParts, roomOf, selectChannel, threadOf } from "./store.js";
import { applyMessage, applyStatus, messagesOf } from "./thread.js";

const MAX_MIRRORED = 100;         // the exchanges kept, per channel

let saved = 0;                    // the revision of the state last written
let forgotten = false;            // nothing is written anymore

/* The mirrored items of the thread on screen : its last exchanges and the session boundaries between them (no notice). */
function mirrorItems() {
  const kept = [];
  let n = 0;
  for (let i = state.items.length - 1; i >= 0 && n < MAX_MIRRORED; i--) {
    const item = state.items[i];
    if (item.kind === "exchange" && state.exchanges[item.id]) { kept.unshift(item); n++; }
    else if (item.kind === "separator") kept.unshift(item);
  }
  return kept.map((item) => {
    if (item.kind === "separator") return { separator: { key: item.key, end: item.end, reason: item.reason } };
    const exchange = state.exchanges[item.id];
    return {
      exchange_id: item.id, modality: exchange.modality, status: exchange.status,
      error_code: exchange.errorCode, created: exchange.created, opens: exchange.opens || null,
      resumes: exchange.resumes || null,
      displays: exchange.displays.length ? exchange.displays.map((record) => {
        return { call_id: record.call_id, tool: record.tool, display: record.display };
      }) : undefined,
      messages: messagesOf(exchange).map((m) => {
        return {
          exchange_id: item.id, role: m.role, index: m.index, text: m.text, final: m.final,
          attachments: m.attachments, files: m.files, user: m.user, user_id: m.userId
        };
      })
    };
  });
}

function restoreItems(items) {
  (items || []).forEach((entry) => {
    if (entry.separator) {
      state.items.push({ kind: "separator", key: entry.separator.key, end: entry.separator.end, reason: entry.separator.reason });
      return;
    }
    applyStatus(entry);
    (entry.messages || []).forEach(applyMessage);
    // its live state is unknown until the next `hello` : no "in progress" indicator meanwhile
    state.exchanges[entry.exchange_id].restored = true;
  });
}

/* Save the threads of the channels, the rooms and what is known of the user (nothing changed : nothing written). */
export function saveMirror() {
  if (forgotten || state.revision === saved) return;
  saved = state.revision;
  const threads = {}, dismissed = {};
  Object.keys(state.threads).concat([state.channel]).forEach((key) => {
    if (!threads[key]) threads[key] = inThread(key, mirrorItems);
    if (state.threads[key] && state.threads[key].dismissed) dismissed[key] = state.threads[key].dismissed;
  });
  pref("thread", JSON.stringify({
    threads, dismissed, channel: state.channel, rooms: state.rooms, dm: state.dm, ids: state.ids,
    profiles: state.profiles, known: state.known, inner: state.innerConversations
  }));
}

/* Forget the threads kept on this device, for good (a logout). */
export function forgetMirror() {
  pref("thread", null);
  forgotten = true;
}

/* Restore the mirrored threads (at boot, before any session). */
export function loadMirror() {
  let data = null;
  try { data = JSON.parse(pref("thread") || "null"); } catch (e) {}
  if (!data) return;
  state.profiles = data.profiles || {};
  state.known = data.known || state.known;
  state.rooms = data.rooms || [];
  state.dm = data.dm !== false;
  state.ids = data.ids || [];
  state.innerConversations = data.inner || {};
  // what their agents were doing is over (the next view tells it again)
  Object.keys(state.innerConversations).forEach((key) => { state.innerConversations[key].activity = null; });
  const threads = data.threads || {};
  Object.keys(threads).forEach((key) => {
    const parts = keyParts(key);
    if (parts.channel !== DM && !roomOf(parts.channel)) return;
    if (parts.inner !== null && !state.innerConversations[key]) return;
    inThread(key, () => { restoreItems(threads[key]); });
    threadOf(key).dismissed = (data.dismissed || {})[key] || null;
  });
  if (data.channel && isVisible(data.channel)) selectChannel(data.channel);
  else keepChannel();
}
