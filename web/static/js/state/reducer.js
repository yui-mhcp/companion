/*
 * The reducers of the bot messages. The `hello` of a session replaces the threads : its snapshots hold the history of the
 * current conversation session, the recent and the open exchanges, they are the authority.
 */
import { t } from "../core/i18n.js";
import { applyDisplay } from "./displays.js";
import { applyInner, applyInnerConversations } from "./inner.js";
import { applyProgress } from "./progress.js";
import {
  state, DM, findExchange, innerKey, inThread, isMine, keepChannel, keyParts, roomOf, selectChannel, threadOf, touch
} from "./store.js";
import { addNotice, addSeparator, applyActivity, applyMessage, applyStatus, rebuildThread } from "./thread.js";

/* The key of the thread of a bot message (its `channel`, else the thread already holding its exchange, else the DM), in
   its inner conversation when it names one (`inner`). */
function channelOf(message) {
  if (message.inner) return innerKey(message.channel || DM, message.inner);
  if (message.channel) return message.channel;
  const found = message.exchange_id ? findExchange(message.exchange_id) : null;
  return found ? found.channel : DM;
}

/* The rooms of the user (`rooms` of a `hello` or of a `rooms` message) : a room new to the session carries its snapshot,
   a room whose lock changed tells it in its thread. */
function applyRooms(rooms, dm, isHello) {
  const before = {};
  state.rooms.forEach((room) => { before[room.id] = room; });
  state.rooms = (rooms || []).map((room) => {
    return {
      id: room.id, name: room.name, description: room.description || null, members: room.members || [],
      locked: room.locked !== false, unlocking: !!room.unlocking
    };
  });
  state.dm = dm !== false;
  (rooms || []).forEach((room) => {
    if (room.exchanges) rebuildThread(room.id, room.exchanges);
    if (room.inner_conversations) applyInnerConversations(room.id, room.inner_conversations);
    const previous = before[room.id];
    if (!isHello && previous && previous.locked !== (room.locked !== false)) {
      inThread(room.id, () => {
        addNotice(t(room.locked !== false ? "rooms.now_locked" : "rooms.now_unlocked"));
      });
    }
  });
  keepChannel();
  // the threads of the rooms the user left are forgotten (with their inner conversations)
  Object.keys(state.threads).forEach((key) => {
    const channel = keyParts(key).channel;
    if (channel !== DM && key !== state.channel && !roomOf(channel)) delete state.threads[key];
  });
  Object.keys(state.innerConversations).forEach((key) => {
    const channel = keyParts(key).channel;
    if (channel !== DM && !roomOf(channel)) delete state.innerConversations[key];
  });
}

/* Reduce a typed message of the bot. */
export function reduce(message) {
  switch (message.type) {
    case "hello":
      state.session = {
        id: message.session_id, userId: message.user_id || null, isAdmin: !!message.is_admin
      };
      state.known = { isAdmin: !!message.is_admin };
      state.profiles = message.profiles || {};
      state.ids = message.ids || (message.user_id ? [message.user_id] : []);
      state.users = message.users || [];
      if (message.state) applyModels(message.state);
      // the snapshots of the channels are the authority : they rebuild the threads
      rebuildThread(DM, message.exchanges);
      applyInnerConversations(DM, message.inner_conversations);
      Object.keys(state.threads).forEach((key) => {
        const channel = keyParts(key).channel;
        if (channel !== DM && !(message.rooms || []).some((room) => room.id === channel)) {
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
    case "notice": {
      const key = channelOf(message);
      inThread(key, () => { reduceThread(message); });
      if (key !== state.channel && message.type === "message" && message.final
          && (message.role !== "user" || !isMine({ userId: message.user_id }))) {
        threadOf(key).unread = true;
      }
      break;
    }
  }
  // the state of the models and what the assistant does are never mirrored
  if (message.type !== "state" && message.type !== "activity") touch();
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
  applyProgress(content.progress);
}
