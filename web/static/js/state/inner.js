/*
 * The inner conversations of the channels (the workshops the assistant opens) : their state (`innerConversations`, by
 * `innerKey`) and their threads. An `inner` message changes one, its journal included (`events`) ; the exchange whose turn
 * opened one names it (`opens`), the resumption of its channel after it names it too (`resumes`). The thread of an inner
 * conversation the bot no longer lists is forgotten.
 */
import { state, currentInner, currentRoom, inThread, innerKey, isAmong, keyParts, selectChannel } from "./store.js";
import { rebuildThread } from "./thread.js";

// people work in it, its channel waits for it (its conversation suspended), it is over
const ACTIVE = ["open", "pending_validation"];
const LIVE = ["proposed", ...ACTIVE];
const CLOSED = ["delivered", "refused", "abandoned", "interrupted"];

export function isActive(inner) { return !!inner && ACTIVE.includes(inner.status); }
export function isLive(inner) { return !!inner && LIVE.includes(inner.status); }
export function isClosed(inner) { return !!inner && CLOSED.includes(inner.status); }

/* The decision the inner conversation `inner` waits for from the user : `open` (its opening), `close` (its delivery),
   or null (none, or not the user's). */
export function innerDecision(inner) {
  const approvers = (inner && inner.approvers) || {};
  if (!state.session || !inner) return null;
  if (inner.status === "proposed" && approvers.open && isAmong(approvers.open)) return "open";
  if (inner.status === "pending_validation" && approvers.close && isAmong(approvers.close)) return "close";
  return null;
}

/* Whether the user writes in `inner` : active, and the user one of its speakers. */
export function isWritable(inner) { return isActive(inner) && isAmong(inner.speakers); }

/* Whether the thread on screen takes no input : a locked room, a workshop closed to the user, or no channel at all. */
export function channelClosed() {
  const inner = currentInner(), room = currentRoom();
  return (!!inner && !isWritable(inner)) || (room ? room.locked : !state.dm);
}

/* The workshop the channel `channel` waits for (its conversation is suspended on it), null when none. */
export function liveInnerOf(channel) {
  return Object.values(state.innerConversations).find((inner) => inner.channel === channel && isLive(inner)) || null;
}

/* The inner conversations of the channel `channel` (`inner_conversations` of a `hello` or of a room) : their state and
   their threads, the exchange of each call marked — the others of the channel forgotten, with their threads. */
export function applyInnerConversations(channel, views) {
  const shown = {};     // what their tools showed : a view read while the model sleeps does not tell it
  Object.keys(state.innerConversations).forEach((key) => {
    if (keyParts(key).channel !== channel) return;
    shown[key] = state.innerConversations[key].display;
    delete state.innerConversations[key];
  });
  (views || []).forEach((view) => {
    const known = shown[innerKey(channel, view.inner)];
    if (known && !view.display) view = Object.assign({}, view, { display: known });
    const key = applyInner(channel, view);
    if (view.exchanges) rebuildThread(key, view.exchanges);
  });
  forgetInnerThreads(channel);
}

/* The threads of the inner conversations of `channel` that are no longer known are forgotten (the one on screen gives
   way to its channel). */
function forgetInnerThreads(channel) {
  Object.keys(state.threads).forEach((key) => {
    const parts = keyParts(key);
    if (parts.inner === null || parts.channel !== channel || state.innerConversations[key]) return;
    if (key === state.channel) selectChannel(channel);
    delete state.threads[key];
  });
}

/* The state of an inner conversation of `channel` (a view, or an `inner` message) : its key. */
export function applyInner(channel, view) {
  const key = innerKey(channel, view.inner), previous = state.innerConversations[key] || {};
  const status = view.status || previous.status || null, active = isActive({ status });
  state.innerConversations[key] = {
    key, channel, inner: view.inner,
    status,
    name: view.name || previous.name || null,
    tool: view.tool || previous.tool || null,
    description: view.description || previous.description || null,
    reviewable: view.reviewable !== undefined ? !!view.reviewable : !!previous.reviewable,
    // what one of its agents is doing (an `activity` event, or the view), over with it
    activity: !active ? null
      : view.activity !== undefined ? (view.activity && view.activity.action ? view.activity : null) : (previous.activity || null),
    // what its tool shows of it (`{title, summary, blocks}`), kept while it is not told again, over with it
    display: !active ? null : view.display || previous.display || null,
    agents: view.agents || previous.agents || [],
    waiting: view.waiting !== undefined && view.waiting !== null ? !!view.waiting : !!previous.waiting,
    exchangeId: view.exchange_id || previous.exchangeId || null,
    speakers: view.speakers !== undefined ? view.speakers : (previous.speakers || null),
    approvers: view.approvers || previous.approvers || { open: null, close: null },
    events: view.events || previous.events || []
  };
  // the exchange of the call names the inner conversation it opened
  if (view.exchange_id) {
    inThread(channel, () => {
      const exchange = state.exchanges[view.exchange_id];
      if (exchange) exchange.opens = view.inner;
    });
  }
  return key;
}
