/*
 * The views of the calls of the assistant (`displays` of their exchange, in order), shown beside the thread. The view on
 * screen (`currentDisplay`) is the one the user chose (`shown` of the thread), else what the tool of the workshop on
 * screen shows, else the last one of the session, until it is closed (`dismissed`).
 */
import { state, currentInner, threadOf, touch } from "./store.js";
import { ensureExchange } from "./thread.js";

/* A call shows something now : it takes the place of the view the user had chosen. `fresh` : not seen before. */
export function applyDisplay(message) {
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
  const at = key ? key.lastIndexOf("/") : -1, exchange = at === -1 ? null : state.exchanges[key.slice(0, at)];
  const record = exchange && exchange.displays[Number(key.slice(at + 1))];
  return record ? { key, display: record.display, fresh: !!record.fresh } : null;
}

/* The key of the last view of the session of the thread on screen (null : none). */
function lastDisplay() {
  for (let i = state.items.length - 1; i >= 0 && state.items[i].kind !== "separator"; i--) {
    const exchange = state.items[i].kind === "exchange" ? state.exchanges[state.items[i].id] : null;
    if (exchange && exchange.displays.length) return displayKey(exchange.id, exchange.displays.length - 1);
  }
  return null;
}

/* The view of a call to show beside the thread on screen ({key, display, fresh}), null : none — or the one of its workshop. */
export function currentDisplay() {
  const thread = threadOf(state.channel), chosen = displayOf(thread.shown);
  if (chosen) return chosen;
  const inner = currentInner(), last = lastDisplay();
  if ((inner && inner.display && (inner.display.blocks || []).length) || last === thread.dismissed) return null;
  return displayOf(last);
}

/* Show the view `key` of the thread on screen, or close the one on screen (null) : the next one shows itself again. */
export function showDisplay(key) {
  const thread = threadOf(state.channel);
  thread.shown = key;
  thread.dismissed = key ? null : lastDisplay();
  touch();
}
