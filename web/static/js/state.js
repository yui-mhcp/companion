/*
 * The single state of the client, and the reducers of the bot messages.
 *
 * Nothing here interprets a human-readable string : the UI is derived from typed messages only
 * (the statuses of the exchanges, the states of the models, the capabilities). `render()`
 * (main.js) is the only place where this state becomes DOM.
 *
 * Channels : the user's own conversation with the assistant (its DM, the key `dm`) and its rooms
 * (their id, `room-…`), each with its thread (`threads`). The thread of the channel on screen
 * (`channel`) is the one of `exchanges` / `items` / `current` ; a message of another channel is
 * reduced into its own thread (`inThread`), which is then marked unread.
 *
 * Inner conversations : a channel may hold inner conversations (e.g. a workshop opened by the
 * assistant), each with its own thread, keyed `{channel key}~{name}` (`innerKey`) — the bot names
 * one in its messages (`inner`). Their state is `innerConversations` (an `inner` message changes
 * it, its journal included : `events`), the exchange whose turn opened one names it (`opens`), the
 * resumption of its channel after it names it too (`resumes`). The thread of an inner conversation
 * the bot no longer lists is forgotten.
 *
 * Views : a call of the assistant may show something beside its thread (`displays` of its exchange, in
 * order). The view on screen (`currentDisplay`) is the one the user chose (`shown` of the thread), else
 * what the tool of the workshop on screen shows, else the last one of the session, until it is
 * closed (`dismissed`).
 *
 * The threads are mirrored in localStorage, so that they are still there when the server sleeps ;
 * the `hello` of each session replaces them (its snapshots hold the history of the current
 * conversation session, the recent and the open exchanges : they are the authority).
 */

import { isFinal } from "./protocol.js";
import { t } from "./i18n.js";

var MAX_MIRRORED = 100;         // the exchanges kept by the mirror, per channel
export var DM = "dm";           // the key of the thread of the DM
var INNER_SEP = "~";            // the separator of the key of an inner conversation (`innerKey`)
// the statuses of an inner conversation its agents work in (`ACTIVE_INNER` of views/inner.js)
var ACTIVE_STATUSES = ["open", "pending_validation"];

export var state = {
  server: "unknown",            // unknown | off | booting | ready   (the GPU machine)
  session: null,                // {id, user, isAdmin, protocol} once the `hello` is received
  stale: false,                 // the bot speaks another protocol version than this front-end
  known: { isAdmin: false },    // what the last session told about the user (survives a reload)

  models: {},                   // {llm : 'ready', stt : 'off', ...}
  capabilities: [],             // the profiles whose models are all ready
  profiles: {},                 // {voice : {models, loadable}}

  exchanges: {},                // id -> {id, modality, status, errorCode, local, outbox, created, messages, activity,
                                //        displays : [{call_id, tool, display, fresh}]}
  items: [],                    // the thread : [{kind : 'exchange', id} | {kind : 'notice', key, text}
                                //               | {kind : 'separator', key, end, reason}]

  channel: DM,                  // the channel on screen : `dm`, or the id of a room
  threads: {},                  // channel -> {exchanges, items, current, unread, shown, dismissed} (the one on screen : above)
  dm: true,                     // whether the user may write in its DM (else : its rooms only)
  rooms: [],                    // [{id, name, description, members : [{id, name}], locked, unlocking}]
  innerConversations: {},       // key (`innerKey`) -> {key, channel, inner, name, status, tool, description, reviewable, activity, display, agents, waiting, exchangeId,
                                //                      speakers, approvers : {open, close},
                                //                      events : [{event, by, by_name, time, status, reason}]}
  ids: [],                      // the ids the messages of the user carry as their author
  users: [],                    // [{id, name}] : the accounts an admin may invite in a room
  canWake: true,                // whether the user may wake the machine up (the gateway tells)

  uploads: {},                  // upload id -> object URL (the previews of our own images)
  draft: [],                    // the attachments of the input being typed : the images [{id, blob, mime, url,
                                // kind : 'image'}] and the documents [{id, blob, mime, name, kind : 'document'}]
  preparing: 0,                 // the attachments still being prepared

  mode: "text",                 // text | voice   (the control dock)
  current: null,                // the id of our last exchange
  pending: null,                // a control waiting for its effect : {action, ref}
  recording: false,
  recordLocked: false,          // the recording locked on by a tap
  autoLoad: false               // load the voice models once the woken bot answers
};

/* ── Channels ───────────────────────────────────────────────────────────────────────────── */

/* The key of the thread of a bot message (its `channel`, else the thread already holding its exchange, else the DM), in
   its inner conversation when it names one (`inner`). */
export function channelOf(message) {
  if (message.inner) return innerKey(message.channel || DM, message.inner);
  if (message.channel) return message.channel;
  var found = message.exchange_id ? findExchange(message.exchange_id) : null;
  return found ? found.channel : DM;
}

/* The key of the inner conversation `name` of the channel `channel` (its key : `dm`, or the id of a room). */
export function innerKey(channel, name) { return channel + INNER_SEP + name; }

/* {channel, inner} of a key : the key of its channel, the name of its inner conversation (null : none). */
export function keyParts(key) {
  var at = key.indexOf(INNER_SEP);
  return at === -1 ? { channel: key, inner: null } : { channel: key.slice(0, at), inner: key.slice(at + 1) };
}

/* The channel and the inner conversation of a message to send from the thread on screen : {channel, inner}, `channel`
   null in the DM. */
export function wireOf(key) {
  var parts = keyParts(key || state.channel);
  return { channel: parts.channel === DM ? null : parts.channel, inner: parts.inner };
}

/* The inner conversation on screen, null in a channel. */
export function currentInner() { return state.innerConversations[state.channel] || null; }

/* Whether the user is one of `ids` (the ids of a policy : `null` = anyone). */
export function isAmong(ids) {
  if (!ids) return true;
  return state.ids.some(function (id) { return ids.indexOf(id) !== -1; });
}

/* The decision the inner conversation `inner` waits for from the user : `open` (its opening), `close` (its delivery),
   or null (none, or not the user's). */
export function innerDecision(inner) {
  var approvers = (inner && inner.approvers) || {};
  if (!state.session || !inner) return null;
  if (inner.status === "proposed" && approvers.open && isAmong(approvers.open)) return "open";
  if (inner.status === "pending_validation" && approvers.close && isAmong(approvers.close)) return "close";
  return null;
}

function threadOf(key) {
  if (!state.threads[key]) state.threads[key] = { exchanges: {}, items: [], current: null, unread: false, shown: null, dismissed: null };
  return state.threads[key];
}

function saveView() {
  var thread = threadOf(state.channel);
  thread.exchanges = state.exchanges;
  thread.items = state.items;
  thread.current = state.current;
}

function loadView(key) {
  var thread = threadOf(key);
  state.exchanges = thread.exchanges;
  state.items = thread.items;
  state.current = thread.current;
}

/* Run `fn` on the thread of `key` (as if it were on screen), then come back to the one on screen. */
export function inThread(key, fn) {
  if (key === state.channel) return fn();
  var shown = state.channel;
  saveView();
  state.channel = key;
  loadView(key);
  try { return fn(); }
  finally { saveView(); state.channel = shown; loadView(shown); }
}

/* Show the thread of `key`. */
export function selectChannel(key) {
  if (key === state.channel) { threadOf(key).unread = false; return; }
  saveView();
  state.channel = key;
  loadView(key);
  threadOf(key).unread = false;
}

/* The exchange `id` in any thread : {exchange, channel}, or null. */
export function findExchange(id) {
  if (state.exchanges[id]) return { exchange: state.exchanges[id], channel: state.channel };
  var keys = Object.keys(state.threads);
  for (var i = 0; i < keys.length; i++) {
    var thread = keys[i] === state.channel ? null : state.threads[keys[i]];
    if (thread && thread.exchanges[id]) return { exchange: thread.exchanges[id], channel: keys[i] };
  }
  return null;
}

export function roomOf(key) {
  for (var i = 0; i < state.rooms.length; i++) if (state.rooms[i].id === key) return state.rooms[i];
  return null;
}

/* The room on screen (or the room of the inner conversation on screen), null in the DM. */
export function currentRoom() {
  var channel = keyParts(state.channel).channel;
  return channel === DM ? null : roomOf(channel);
}

export function isUnread(key) { return !!(state.threads[key] && state.threads[key].unread); }

/* The channels the user may see : the DM (when it may write there), then its rooms. */
export function channelKeys() {
  return (state.dm ? [DM] : []).concat(state.rooms.map(function (room) { return room.id; }));
}

/* Whether a message was written by the user (a message without author is the user's : the DM). */
export function isMine(message) {
  return !message.userId || state.ids.indexOf(message.userId) !== -1;
}

/* Whether the user may see the thread of `key` : one of its channels, or a known inner conversation of one of them. */
export function isVisible(key) {
  var keys = channelKeys();
  if (keys.indexOf(key) !== -1) return true;
  return !!state.innerConversations[key] && keys.indexOf(keyParts(key).channel) !== -1;
}

/* The channel on screen stays one the user may see. */
function keepChannel() {
  var keys = channelKeys();
  if (!isVisible(state.channel)) selectChannel(keys.length ? keys[0] : DM);
}

/* The inner conversations of the channel `channel` (`inner_conversations` of a `hello` or of a room) : their state and
   their threads, the exchange of each call marked — the others of the channel forgotten, with their threads. */
function applyInnerConversations(channel, views) {
  var shown = {};     // what their tools showed : a view read while the model sleeps does not tell it
  Object.keys(state.innerConversations).forEach(function (key) {
    if (keyParts(key).channel !== channel) return;
    shown[key] = state.innerConversations[key].display;
    delete state.innerConversations[key];
  });
  (views || []).forEach(function (view) {
    var known = shown[innerKey(channel, view.inner)];
    if (known && !view.display) view = Object.assign({}, view, { display: known });
    var key = applyInner(channel, view);
    if (view.exchanges) rebuildThread(key, view.exchanges);
  });
  forgetInnerThreads(channel);
}

/* The threads of the inner conversations of `channel` that are no longer known are forgotten (the one on screen gives
   way to its channel). */
function forgetInnerThreads(channel) {
  Object.keys(state.threads).forEach(function (key) {
    var parts = keyParts(key);
    if (parts.inner === null || parts.channel !== channel || state.innerConversations[key]) return;
    if (key === state.channel) selectChannel(channel);
    delete state.threads[key];
  });
}

/* The state of an inner conversation of `channel` (a view, or an `inner` message) : its key. */
function applyInner(channel, view) {
  var key = innerKey(channel, view.inner), previous = state.innerConversations[key] || {};
  var status = view.status || previous.status || null;
  state.innerConversations[key] = {
    key: key, channel: channel, inner: view.inner,
    status: status,
    name: view.name || previous.name || null,
    tool: view.tool || previous.tool || null,
    description: view.description || previous.description || null,
    reviewable: view.reviewable !== undefined ? !!view.reviewable : !!previous.reviewable,
    // what one of its agents is doing (an `activity` event, or the view), over with it
    activity: ACTIVE_STATUSES.indexOf(status) === -1 ? null
      : view.activity !== undefined ? (view.activity && view.activity.action ? view.activity : null) : (previous.activity || null),
    // what its tool shows of it (`{title, summary, blocks}`), kept while it is not told again, over with it
    display: ACTIVE_STATUSES.indexOf(status) === -1 ? null : view.display || previous.display || null,
    agents: view.agents || previous.agents || [],
    waiting: view.waiting !== undefined && view.waiting !== null ? !!view.waiting : !!previous.waiting,
    exchangeId: view.exchange_id || previous.exchangeId || null,
    speakers: view.speakers !== undefined ? view.speakers : (previous.speakers || null),
    approvers: view.approvers || previous.approvers || { open: null, close: null },
    events: view.events || previous.events || []
  };
  // the exchange of the call names the inner conversation it opened
  if (view.exchange_id) {
    inThread(channel, function () {
      var exchange = state.exchanges[view.exchange_id];
      if (exchange) exchange.opens = view.inner;
    });
  }
  return key;
}

/* Rebuild the thread of `key` from a snapshot of its exchanges. */
function rebuildThread(key, exchanges) {
  inThread(key, function () {
    var current = state.current;
    clearThread();
    (exchanges || []).forEach(function (snapshot) {
      applyStatus(snapshot);
      (snapshot.messages || []).forEach(applyMessage);
    });
    if (current && state.exchanges[current]) state.current = current;
  });
}

/* The rooms of the user (`rooms` of a `hello` or of a `rooms` message) : a room new to the session carries its snapshot,
   a room whose lock changed tells it in its thread. */
function applyRooms(rooms, dm, isHello) {
  var before = {};
  state.rooms.forEach(function (room) { before[room.id] = room; });
  state.rooms = (rooms || []).map(function (room) {
    return {
      id: room.id, name: room.name, description: room.description || null, members: room.members || [],
      locked: room.locked !== false, unlocking: !!room.unlocking
    };
  });
  state.dm = dm !== false;
  (rooms || []).forEach(function (room) {
    if (room.exchanges) rebuildThread(room.id, room.exchanges);
    if (room.inner_conversations) applyInnerConversations(room.id, room.inner_conversations);
    var previous = before[room.id];
    if (!isHello && previous && previous.locked !== (room.locked !== false)) {
      inThread(room.id, function () {
        addNotice(t(room.locked !== false ? "rooms.now_locked" : "rooms.now_unlocked"));
      });
    }
  });
  keepChannel();
  // the threads of the rooms the user left are forgotten (with their inner conversations)
  Object.keys(state.threads).forEach(function (key) {
    var channel = keyParts(key).channel;
    if (channel !== DM && key !== state.channel && !roomOf(channel)) delete state.threads[key];
  });
  Object.keys(state.innerConversations).forEach(function (key) {
    var channel = keyParts(key).channel;
    if (channel !== DM && !roomOf(channel)) delete state.innerConversations[key];
  });
}

function ensureExchange(id, modality) {
  var exchange = state.exchanges[id];
  if (!exchange) {
    exchange = state.exchanges[id] = {
      id: id, modality: modality || null, status: null, errorCode: null, local: false,
      outbox: false, restored: false, created: Date.now() / 1000, messages: {}, displays: []
    };
    state.items.push({ kind: "exchange", id: id });
  }
  if (modality && !exchange.modality) exchange.modality = modality;
  return exchange;
}

/* An exchange opened by this client, before any answer of the bot (with its own message and its files). */
export function addLocalExchange(id, modality, text, attachments, files) {
  var exchange = ensureExchange(id, modality);
  exchange.local = true;
  if (text !== undefined) {
    applyMessage({
      exchange_id: id, role: "user", index: 0, text: text, final: true, attachments: attachments, files: files
    });
  }
  return exchange;
}

export function exchangeOf(id) { return state.exchanges[id] || null; }

/* The messages of an exchange, in display order : the user's first, then the answers. */
export function messagesOf(exchange) {
  return Object.keys(exchange.messages).map(function (key) {
    return exchange.messages[key];
  }).sort(function (a, b) {
    if (a.role !== b.role) return a.role === "user" ? -1 : 1;
    return a.index - b.index;
  });
}

/* The user message of an exchange (its text and attachments), or null. */
export function userMessageOf(exchange) {
  return exchange.messages["user:0"] || null;
}

function applyMessage(message) {
  var exchange = ensureExchange(message.exchange_id);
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
function applyActivity(message) {
  var exchange = state.exchanges[message.exchange_id];
  if (!exchange || isFinal(exchange.status)) return;
  exchange.activity = {
    action: message.action, target: message.target || null,
    done: typeof message.done === "number" ? message.done : null,
    total: typeof message.total === "number" ? message.total : null
  };
}

function applyStatus(message) {
  var exchange = ensureExchange(message.exchange_id, message.modality);
  if (message.opens) exchange.opens = message.opens;
  if (message.resumes) exchange.resumes = message.resumes;
  if (message.displays) exchange.displays = message.displays;     // a snapshot : all of them
  exchange.status = message.status || null;
  exchange.errorCode = message.error_code || null;
  if (isFinal(exchange.status)) exchange.activity = null;
  if (message.created) exchange.created = message.created;
}

/* A call shows something now : it takes the place of the view the user had chosen. `fresh` : not seen before. */
function applyDisplay(message) {
  if (!message.display) return;
  ensureExchange(message.exchange_id).displays.push({
    call_id: message.call_id || null, tool: message.tool || null, display: message.display, fresh: true
  });
  threadOf(state.channel).shown = null;
}

/* The key of the view `index` of the exchange `id`. */
export function displayKey(id, index) { return id + "/" + index; }

/* The view `key` of the thread on screen ({key, display, fresh}), null when it is not known. */
function displayOf(key) {
  var at = key ? key.lastIndexOf("/") : -1, exchange = at === -1 ? null : state.exchanges[key.slice(0, at)];
  var record = exchange && exchange.displays[Number(key.slice(at + 1))];
  return record ? { key: key, display: record.display, fresh: !!record.fresh } : null;
}

/* The key of the last view of the session of the thread on screen (null : none). */
function lastDisplay() {
  for (var i = state.items.length - 1; i >= 0 && state.items[i].kind !== "separator"; i--) {
    var exchange = state.items[i].kind === "exchange" ? state.exchanges[state.items[i].id] : null;
    if (exchange && exchange.displays.length) return displayKey(exchange.id, exchange.displays.length - 1);
  }
  return null;
}

/* The view of a call to show beside the thread on screen ({key, display, fresh}), null : none — or the one of its workshop. */
export function currentDisplay() {
  var thread = threadOf(state.channel), chosen = displayOf(thread.shown);
  if (chosen) return chosen;
  var inner = currentInner(), last = lastDisplay();
  if ((inner && inner.display && (inner.display.blocks || []).length) || last === thread.dismissed) return null;
  return displayOf(last);
}

/* Show the view `key` of the thread on screen, or close the one on screen (null) : the next one shows itself again. */
export function showDisplay(key) {
  var thread = threadOf(state.channel);
  thread.shown = key;
  thread.dismissed = key ? null : lastDisplay();
}

export function clearThread() {
  state.exchanges = {};
  state.items = [];
  state.current = null;
}

/*
 * A session boundary : what follows belongs to a new session (`end` : the last activity of the
 * closed one, in seconds). Two boundaries in a row are one, and the inputs still waiting to be
 * sent (the outbox) move below it : they open the new session.
 */
export function addSeparator(end, reason, sessionId) {
  var last = state.items[state.items.length - 1];
  if (last && last.kind === "separator") {
    if (end) last.end = end;
    return;
  }
  var waiting = state.items.filter(function (item) {
    return item.kind === "exchange" && state.exchanges[item.id] && state.exchanges[item.id].outbox;
  });
  state.items = state.items.filter(function (item) { return waiting.indexOf(item) === -1; });
  state.items.push({
    kind: "separator", key: sessionId || "s" + Date.now().toString(36), end: end || null, reason: reason || null
  });
  state.items = state.items.concat(waiting);
}

/* A notice : `key` makes an edited notice (same key) replace its text. */
export function addNotice(text, key) {
  for (var i = 0; key && i < state.items.length; i++) {
    var item = state.items[i];
    if (item.kind === "notice" && item.key === key) { item.text = text; return; }
  }
  state.items.push({ kind: "notice", key: key || "local:" + Math.random().toString(36).slice(2), text: text });
}

/* Reduce a typed message of the bot. Returns the message (for the side effects of main.js). */
export function reduce(message) {
  switch (message.type) {
    case "hello":
      state.session = {
        id: message.session_id, user: message.user, userId: message.user_id || null, isAdmin: !!message.is_admin,
        protocol: message.protocol
      };
      state.known = { isAdmin: !!message.is_admin };
      state.profiles = message.profiles || {};
      state.ids = message.ids || (message.user_id ? [message.user_id] : []);
      state.users = message.users || [];
      if (message.state) applyModels(message.state);
      // the snapshots of the channels are the authority : they rebuild the threads
      rebuildThread(DM, message.exchanges);
      applyInnerConversations(DM, message.inner_conversations);
      Object.keys(state.threads).forEach(function (key) {
        var channel = keyParts(key).channel;
        if (channel !== DM && !(message.rooms || []).some(function (room) { return room.id === channel; })) {
          if (key === state.channel) selectChannel(DM);
          delete state.threads[key];
        }
      });
      applyRooms(message.rooms, message.dm, true);
      break;

    case "inner":
      // what happens to an inner conversation of a channel (a partial event, the activity of an agent or
      // what its tool shows during a turn : of a known one only)
      if (!message.status && !state.innerConversations[innerKey(message.channel || DM, message.inner)]) break;
      applyInner(message.channel || DM, message);
      break;

    case "rooms":
      applyRooms(message.rooms, message.dm, false);
      break;

    case "state":
      applyModels(message);
      break;

    case "exchange":
    case "message":
    case "activity":
    case "display":
    case "session":
    case "notice":
      var key = channelOf(message);
      inThread(key, function () { reduceThread(message); });
      if (key !== state.channel && message.type === "message" && message.final
          && (message.role !== "user" || !isMine({ userId: message.user_id }))) {
        threadOf(key).unread = true;
      }
      break;
  }
  return message;
}

/* A message of the thread on screen (see `inThread`). */
function reduceThread(message) {
  switch (message.type) {
    case "exchange":
      if (message.exchange_id) applyStatus(message);
      break;

    case "message":
      applyMessage(message);
      break;

    case "activity":
      applyActivity(message);
      break;

    case "display":
      applyDisplay(message);
      break;

    case "session":
      threadOf(state.channel).shown = null;
      if (message.action === "closed") addSeparator(message.end, message.reason, message.session_id);
      break;

    case "notice":
      // the ids of the notices are per session : the session id makes the key unique
      addNotice(message.text, message.id !== undefined && message.id !== null && state.session
        ? state.session.id + ":" + message.id : null);
      break;
  }
}

function applyModels(content) {
  state.models = content.models || {};
  state.capabilities = content.capabilities || [];
}

/* ── Derived views of the state ─────────────────────────────────────────────────────────── */

export function hasCapability(profile) { return state.capabilities.indexOf(profile) !== -1; }

export function modelsWith(status) {
  return Object.keys(state.models).filter(function (name) { return state.models[name] === status; });
}

export function profileModels(profile) {
  var infos = state.profiles[profile];
  return infos ? infos.models : [];
}

export function canLoad(profile) {
  var infos = state.profiles[profile];
  return !!(infos && infos.loadable);
}

/* ── Mirror (localStorage) ──────────────────────────────────────────────────────────────── */

/* The mirrored items of the thread on screen : its last exchanges and the session boundaries between them (no notice). */
function mirrorItems() {
  var kept = [], n = 0;
  for (var i = state.items.length - 1; i >= 0 && n < MAX_MIRRORED; i--) {
    var item = state.items[i];
    if (item.kind === "exchange" && state.exchanges[item.id]) { kept.unshift(item); n++; }
    else if (item.kind === "separator") kept.unshift(item);
  }
  return kept.map(function (item) {
    if (item.kind === "separator") return { separator: { key: item.key, end: item.end, reason: item.reason } };
    var exchange = state.exchanges[item.id];
    return {
      exchange_id: item.id, modality: exchange.modality, status: exchange.status,
      error_code: exchange.errorCode, created: exchange.created, opens: exchange.opens || null,
      resumes: exchange.resumes || null,
      displays: exchange.displays.length ? exchange.displays.map(function (record) {
        return { call_id: record.call_id, tool: record.tool, display: record.display };
      }) : undefined,
      messages: messagesOf(exchange).map(function (m) {
        return {
          exchange_id: item.id, role: m.role, index: m.index, text: m.text, final: m.final,
          attachments: m.attachments, files: m.files, user: m.user, user_id: m.userId
        };
      })
    };
  });
}

function restoreItems(items) {
  (items || []).forEach(function (entry) {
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

/*
 * Save the threads of the channels, the rooms and what is known of the user.
 */
export function saveMirror(prefix) {
  var threads = {}, dismissed = {};
  Object.keys(state.threads).concat([state.channel]).forEach(function (key) {
    if (!threads[key]) threads[key] = inThread(key, mirrorItems);
    if (state.threads[key] && state.threads[key].dismissed) dismissed[key] = state.threads[key].dismissed;
  });
  try {
    localStorage.setItem(prefix + "-thread", JSON.stringify({
      threads: threads, dismissed: dismissed, channel: state.channel, rooms: state.rooms, dm: state.dm, ids: state.ids,
      profiles: state.profiles, known: state.known, inner: state.innerConversations
    }));
  } catch (e) {}
}

/* Restore the mirrored threads (at boot, before any session). */
export function loadMirror(prefix) {
  var data = null;
  try { data = JSON.parse(localStorage.getItem(prefix + "-thread") || "null"); } catch (e) {}
  if (!data) return;
  state.profiles = data.profiles || {};
  state.known = data.known || state.known;
  state.rooms = data.rooms || [];
  state.dm = data.dm !== false;
  state.ids = data.ids || [];
  state.innerConversations = data.inner || {};
  // what their agents were doing is over (the next view tells it again)
  Object.keys(state.innerConversations).forEach(function (key) { state.innerConversations[key].activity = null; });
  // `items` / `exchanges` : the mirror of an older version (the DM only)
  var threads = data.threads || { dm: data.items || data.exchanges || [] };
  Object.keys(threads).forEach(function (key) {
    var parts = keyParts(key);
    if (parts.channel !== DM && !roomOf(parts.channel)) return;
    if (parts.inner !== null && !state.innerConversations[key]) return;
    inThread(key, function () { restoreItems(threads[key]); });
    threadOf(key).dismissed = (data.dismissed || {})[key] || null;
  });
  if (data.channel && isVisible(data.channel)) selectChannel(data.channel);
  else keepChannel();
}
