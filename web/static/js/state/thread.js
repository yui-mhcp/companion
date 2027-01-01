/*
 * The thread on screen (`exchanges`, `items`, `current` of the state ; another one through `inThread`) : its exchanges and
 * their messages, its notices, the boundaries of its sessions.
 */
import { isFinal } from "../net/protocol.js";
import { state, inThread, touch } from "./store.js";

// the reason of a session closed by the input which opens the next one (`INACTIVITY` of bots/core/events.py)
const INACTIVITY = "inactivity";

/* The exchange `id` of the thread on screen (made on demand). */
export function ensureExchange(id, modality) {
  let exchange = state.exchanges[id];
  if (!exchange) {
    exchange = state.exchanges[id] = {
      id, modality: modality || null, status: null, errorCode: null,
      outbox: false, restored: false, created: Date.now() / 1000, messages: {}, displays: []
    };
    state.items.push({ kind: "exchange", id });
  }
  if (modality && !exchange.modality) exchange.modality = modality;
  return exchange;
}

/* An exchange opened by this client, before any answer of the bot (with its own message and its files). */
export function addLocalExchange(id, modality, text, attachments, files) {
  const exchange = ensureExchange(id, modality);
  if (text !== undefined) {
    applyMessage({
      exchange_id: id, role: "user", index: 0, text, final: true, attachments, files
    });
  }
  touch();
  return exchange;
}

export function exchangeOf(id) { return state.exchanges[id] || null; }

/* Our last exchange while it is not over (waiting, thinking or answering), null : none. */
export function currentExchange() {
  const exchange = state.current ? exchangeOf(state.current) : null;
  return exchange && !exchange.restored && !isFinal(exchange.status) ? exchange : null;
}

/* The messages of an exchange, in display order : the user's first, then the answers. */
export function messagesOf(exchange) {
  return Object.values(exchange.messages).sort((a, b) => {
    if (a.role !== b.role) return a.role === "user" ? -1 : 1;
    return a.index - b.index;
  });
}

/* The user message of an exchange (its text and attachments), or null. */
export function userMessageOf(exchange) {
  return exchange.messages["user:0"] || null;
}

export function applyMessage(message) {
  const exchange = ensureExchange(message.exchange_id);
  // what the assistant was doing is over once it answers again
  if (message.role === "assistant") exchange.activity = null;
  exchange.messages[message.role + ":" + (message.index || 0)] = {
    role: message.role,
    index: message.index || 0,
    text: message.text,
    final: !!message.final,
    attachments: message.attachments || [],
    files: message.files || [],        // [{id, name, kind}] : the description of the attachments, when known
    user: message.user || null,        // in a room : the author of a user message
    userId: message.user_id || null
  };
}

/* What the assistant does while its answer waits ({action, target, done, total}) : transient, never mirrored. */
export function applyActivity(message) {
  const exchange = state.exchanges[message.exchange_id];
  if (!exchange || isFinal(exchange.status)) return;
  exchange.activity = {
    action: message.action, target: message.target || null,
    done: typeof message.done === "number" ? message.done : null,
    total: typeof message.total === "number" ? message.total : null
  };
}

export function applyStatus(message) {
  const exchange = ensureExchange(message.exchange_id, message.modality);
  if (message.opens) exchange.opens = message.opens;
  if (message.resumes) exchange.resumes = message.resumes;
  if (message.displays) exchange.displays = message.displays;     // a snapshot : all of them
  exchange.status = message.status || null;
  exchange.errorCode = message.error_code || null;
  if (isFinal(exchange.status)) exchange.activity = null;
  if (message.created) exchange.created = message.created;
}

function clearThread() {
  state.exchanges = {};
  state.items = [];
  state.current = null;
}

/* Whether an exchange opens the session after a boundary : an input not sent yet (the outbox) always, and one at work when
   the session was closed by `INACTIVITY`, as only a new input closes it so. */
function opensNext(exchange, reason) {
  return exchange.outbox || (reason === INACTIVITY && !exchange.restored && !isFinal(exchange.status));
}

/*
 * A session boundary : what follows belongs to a new session (`end` : the last activity of the closed one, in seconds). The
 * exchanges opening this new session (`opensNext`) move below it : the bot tells an exchange is running, then the session it
 * closes. Two boundaries in a row are one, and so is the one of a session told twice.
 */
export function addSeparator(end, reason, sessionId) {
  const opening = state.items.filter((item) => {
    return item.kind === "exchange" && state.exchanges[item.id] && opensNext(state.exchanges[item.id], reason);
  });
  const before = state.items.filter((item) => !opening.includes(item)), last = before[before.length - 1];
  const known = last && last.kind === "separator" ? last
    : sessionId && before.find((item) => item.kind === "separator" && item.key === sessionId);
  if (known) {
    if (end) known.end = end;
    return;
  }
  state.items = before.concat({
    kind: "separator", key: sessionId || "s" + Date.now().toString(36), end: end || null, reason: reason || null
  }, opening);
}

/* A notice : `key` makes an edited notice (same key) replace its text. */
export function addNotice(text, key) {
  const known = key && state.items.find((item) => item.kind === "notice" && item.key === key);
  if (known) { known.text = text; return; }
  state.items.push({ kind: "notice", key: key || "local:" + Math.random().toString(36).slice(2), text });
}

/* Rebuild the thread of `key` from a snapshot of its exchanges. */
export function rebuildThread(key, exchanges) {
  inThread(key, () => {
    const current = state.current;
    clearThread();
    (exchanges || []).forEach((snapshot) => {
      applyStatus(snapshot);
      (snapshot.messages || []).forEach(applyMessage);
    });
    if (current && state.exchanges[current]) state.current = current;
  });
}
