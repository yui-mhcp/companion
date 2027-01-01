/*
 * The single state of the client, and its queries. The reducers of the bot messages (reducer.js) change it, `render()`
 * (app/render.js) is the only place where it becomes DOM. Nothing here interprets a human-readable string : the UI is derived
 * from typed messages only (the statuses of the exchanges, the states of the models, the capabilities).
 *
 * Channels : the user's own conversation with the assistant (its DM, the key `dm`) and its rooms
 * (their id, `room-…`), each with its thread (`threads`). The thread of the channel on screen
 * (`channel`) is the one of `exchanges` / `items` / `current` ; a message of another channel is
 * reduced into its own thread (`inThread`), which is then marked unread.
 *
 * Inner conversations (inner.js) : a channel may hold some (a workshop opened by the assistant), each with its own
 * thread, keyed `{channel key}~{id}` (`innerKey`).
 */

export const TEXT = "text", VOICE = "voice";      // the modalities
export const DM = "dm";           // the key of the thread of the DM
const INNER_SEP = "~";            // the separator of the key of an inner conversation (`innerKey`)

export const state = {
  server: "unknown",            // unknown | off | booting | ready   (the GPU machine)
  session: null,                // {id, userId, isAdmin} once the `hello` is received
  stale: false,                 // the bot speaks another protocol version than this front-end
  known: { isAdmin: false },    // what the last session told about the user (survives a reload)

  models: {},                   // {llm : 'ready', stt : 'off', ...}
  capabilities: [],             // the profiles whose models are all ready
  progress: {},                 // the loading models telling it : {llm : {stage, done, total, step, steps, samples}} (progress.js)
  profiles: {},                 // {voice : {models, loadable}}

  exchanges: {},                // id -> {id, modality, status, errorCode, outbox, created, messages, activity,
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
  gatewayAdmin: false,          // whether the user manages the accounts (the gateway tells, up while the bot sleeps)
  canWake: true,                // whether the user may wake the machine up (the gateway tells)

  uploads: {},                  // upload id -> object URL (the previews of our own images)
  draft: [],                    // the attachments of the input being typed : the images [{id, blob, mime, url,
                                // kind : 'image'}] and the documents [{id, blob, mime, name, kind : 'document'}]
  preparing: 0,                 // the attachments still being prepared

  mode: TEXT,                   // text | voice   (the control dock)
  current: null,                // the id of our last exchange
  pending: null,                // a control waiting for its effect : {action, ref}
  recording: false,
  recordLocked: false,          // the recording locked on by a tap
  revision: 0,                  // grows with each change worth keeping (see mirror.js)

  autoLoad: false               // load the voice models once the woken bot answers
};

/* What the mirror keeps changed. */
export function touch() { state.revision++; }

/* ── Keys and people ── */

/* The key of the inner conversation `name` of the channel `channel` (its key : `dm`, or the id of a room). */
export function innerKey(channel, name) { return channel + INNER_SEP + name; }

/* {channel, inner} of a key : the key of its channel, the name of its inner conversation (null : none). */
export function keyParts(key) {
  const at = key.indexOf(INNER_SEP);
  return at === -1 ? { channel: key, inner: null } : { channel: key.slice(0, at), inner: key.slice(at + 1) };
}

/* The channel and the inner conversation of a message to send from the thread on screen : {channel, inner}, `channel`
   null in the DM. */
export function wireOf(key) {
  const parts = keyParts(key || state.channel);
  return { channel: parts.channel === DM ? null : parts.channel, inner: parts.inner };
}

/* The inner conversation on screen, null in a channel. */
export function currentInner() { return state.innerConversations[state.channel] || null; }

/* Whether the user is one of `ids` (the ids of a policy : `null` = anyone). */
export function isAmong(ids) {
  if (!ids) return true;
  return state.ids.some((id) => ids.includes(id));
}

/* ── Threads and rooms ── */

/* The thread of the channel `key` (made on demand). */
export function threadOf(key) {
  if (!state.threads[key]) state.threads[key] = { exchanges: {}, items: [], current: null, unread: false, shown: null, dismissed: null };
  return state.threads[key];
}

function saveView() {
  const thread = threadOf(state.channel);
  thread.exchanges = state.exchanges;
  thread.items = state.items;
  thread.current = state.current;
}

function loadView(key) {
  const thread = threadOf(key);
  state.exchanges = thread.exchanges;
  state.items = thread.items;
  state.current = thread.current;
}

/* Run `fn` on the thread of `key` (as if it were on screen), then come back to the one on screen. */
export function inThread(key, fn) {
  if (key === state.channel) return fn();
  const shown = state.channel;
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
  touch();
}

/* The exchange `id` in any thread : {exchange, channel}, or null. */
export function findExchange(id) {
  if (state.exchanges[id]) return { exchange: state.exchanges[id], channel: state.channel };
  const key = Object.keys(state.threads).find((other) => other !== state.channel && state.threads[other].exchanges[id]);
  return key ? { exchange: state.threads[key].exchanges[id], channel: key } : null;
}

/* The room `key`, null when it is not one of the user. */
export function roomOf(key) {
  return state.rooms.find((room) => room.id === key) || null;
}

/* The room on screen (or the room of the inner conversation on screen), null in the DM. */
export function currentRoom() {
  const channel = keyParts(state.channel).channel;
  return channel === DM ? null : roomOf(channel);
}

export function isUnread(key) { return !!(state.threads[key] && state.threads[key].unread); }

/* The channels the user may see : the DM (when it may write there), then its rooms. */
export function channelKeys() {
  return (state.dm ? [DM] : []).concat(state.rooms.map((room) => room.id));
}

/* Whether a message was written by the user (a message without author is the user's : the DM). */
export function isMine(message) {
  return !message.userId || state.ids.includes(message.userId);
}

/* Whether the user may see the thread of `key` : one of its channels, or a known inner conversation of one of them. */
export function isVisible(key) {
  const keys = channelKeys();
  if (keys.includes(key)) return true;
  return !!state.innerConversations[key] && keys.includes(keyParts(key).channel);
}

/* The channel on screen stays one the user may see. */
export function keepChannel() {
  const keys = channelKeys();
  if (!isVisible(state.channel)) selectChannel(keys.length ? keys[0] : DM);
}

/* Whether the user is an admin of the bot (while its machine sleeps, the last session tells). */
export function isAdmin() { return state.session ? state.session.isAdmin : !!state.known.isAdmin; }

/* ── Models ── */

export function hasCapability(profile) { return state.capabilities.includes(profile); }

export function modelsWith(status) {
  return Object.keys(state.models).filter((name) => state.models[name] === status);
}

export function profileModels(profile) {
  const infos = state.profiles[profile];
  return infos ? infos.models : [];
}

/* Whether the voice profile is loaded. */
export function voiceReady() { return hasCapability(VOICE); }

/* Whether a model of the voice profile (beyond the LLM) is loaded or loading. */
export function voiceActive() {
  return profileModels(VOICE).some((name) => name !== "llm" && ["ready", "loading"].includes(state.models[name]));
}

export function canLoad(profile) {
  const infos = state.profiles[profile];
  return !!(infos && infos.loadable);
}
