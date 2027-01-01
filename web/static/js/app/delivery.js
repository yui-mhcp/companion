/*
 * The text inputs of the user, through the outbox (net/outbox.js) : one is shown at once, sent as soon as a session is open
 * (the machine is woken up if needed), and kept until the bot acknowledges it — a socket that stays silent after it is
 * replaced (net/transport.js), and the input sent again.
 */
import { fileOf, uploadHeader } from "../media/attachments.js";
import { newId } from "../net/protocol.js";
import { channelClosed } from "../state/inner.js";
import { state, DM, TEXT, findExchange, innerKey, inThread, roomOf, touch, wireOf } from "../state/store.js";
import { addLocalExchange, currentExchange, exchangeOf, userMessageOf } from "../state/thread.js";
import { app } from "./app.js";
import { ensureServer, stopping } from "./machine.js";
import { render, renderNow } from "./render.js";

// the silence of the bot after an input before its socket is replaced (with files : their upload may still be on its way)
const ACK_DELAY = 10000, UPLOAD_ACK_DELAY = 60000;

// the uploads and the inputs of the outbox sent during the current session, by their id
export const sent = { uploads: {}, inputs: {} };

let flushing = Promise.resolve();

/* A session opens (its `hello` reduced) : what the bot does not know yet is sent, `current` is our last exchange before it. */
export function onSession(current) {
  sent.uploads = {};
  sent.inputs = {};
  // the inputs its snapshots hold are known, those of a room the user left are dropped
  app.outbox.items.slice().forEach((item) => {
    if (findExchange(item.id) || (item.channel && !roomOf(item.channel))) app.outbox.remove(item.id);
  });
  showOutbox();
  // our last exchange is still ours if the rebuilt thread holds it
  if (current && exchangeOf(current)) state.current = current;
  flush();
}

/* Show the waiting inputs in their thread (and their images, restored from the outbox). */
export function showOutbox() {
  app.outbox.items.forEach((item) => {
    const channel = item.channel || DM;
    inThread(item.inner ? innerKey(channel, item.inner) : channel, () => {
      addLocalExchange(item.id, TEXT, item.text, item.attachments, item.files).outbox = true;
    });
    item.attachments.filter((id) => !state.uploads[id]).forEach((id) => {
      app.outbox.blob(id).then((blob) => {
        if (blob && !state.uploads[id]) { state.uploads[id] = URL.createObjectURL(blob); render(); }
      });
    });
  });
}

/* The bot knows the exchange `id` : the input left the outbox. */
export function acknowledge(id) {
  if (!id) return;
  app.transport.settle(id);
  const found = app.outbox.remove(id) && findExchange(id);
  if (found) found.exchange.outbox = false;
}

/* Send the waiting inputs, in order, once each (they stay in the outbox until acknowledged). */
function flush() {
  flushing = flushing.then(async () => {
    for (const item of app.outbox.items.filter((other) => !sent.inputs[other.id])) await sendInput(item);
  }).catch(() => {});
}

async function sendInput(item) {
  const { transport, outbox } = app;
  if (!transport.isOpen()) return;
  const files = await Promise.all(item.attachments.filter((id) => !sent.uploads[id]).map(async (id) => {
    const blob = await outbox.blob(id);
    // not kept : the bot may know it already (else `unknown_attachment`)
    return blob && { id, buffer: await blob.arrayBuffer() };
  }));
  if (!transport.isOpen() || !outbox.get(item.id)) return;

  // the uploads first, then the input that references them : a socket keeps the order
  files.filter(Boolean).forEach(({ id, buffer }) => {
    if (transport.sendFrame(uploadHeader(id, item.files, item.channel), buffer)) sent.uploads[id] = true;
  });
  const input = { type: "input", exchange_id: item.id, modality: TEXT, text: item.text };
  if (item.attachments.length) input.attachments = item.attachments;
  if (item.channel) input.channel = item.channel;
  if (item.inner) input.inner = item.inner;
  if (!transport.send(input)) return;
  sent.inputs[item.id] = true;
  transport.expect(item.id, item.attachments.length ? UPLOAD_ACK_DELAY : ACK_DELAY);
  render();
}

/* Whether an input may be sent from the thread on screen. */
export function canSend() { return !channelClosed() && !stopping() && !state.preparing; }

/* Send the text typed by the user with the attachments of the draft : whether it was taken. */
export function sendText(text) {
  const draft = state.draft, blobs = {};
  if (!canSend() || (!text.trim() && !draft.length)) return false;
  draft.forEach((attachment) => {
    blobs[attachment.id] = attachment.blob;
    if (attachment.url) state.uploads[attachment.id] = attachment.url;
  });
  state.draft = [];
  deliver(text, draft.map((attachment) => attachment.id), draft.map(fileOf), blobs);
  return true;
}

/* Send again the input of a failed exchange. */
export function retry(exchange) {
  const user = userMessageOf(exchange);
  if (user && canSend()) deliver(user.text || "", user.attachments.slice(), user.files.slice(), {});
}

/* An input from the thread on screen : `ids` of its attachments, `files` their description (`fileOf`), `blobs` their content. */
function deliver(text, ids, files, blobs) {
  const id = newId("t"), { channel, inner } = wireOf(state.channel);
  text = text.trim();
  app.outbox.add({ id, text, attachments: ids, files, channel, inner, created: Date.now() }, blobs);
  addLocalExchange(id, TEXT, text, ids, files).outbox = true;
  state.current = id;

  if (app.transport.isOpen()) flush();
  else ensureServer(true);
  renderNow();
  app.thread.scrollToBottom(true);
}

/* Stop our running exchange. */
export function stopAnswer() {
  const exchange = currentExchange();
  if (!exchange) return;
  const { channel, inner } = wireOf(state.channel), abort = { type: "abort", exchange_id: exchange.id };
  if (channel) abort.channel = channel;
  if (inner) abort.inner = inner;
  if (!exchange.outbox || sent.inputs[exchange.id]) app.transport.send(abort);
  if (exchange.outbox) {
    // not acknowledged yet : it never leaves again
    app.outbox.remove(exchange.id);
    exchange.outbox = false;
    exchange.status = "aborted";
    touch();
  }
  render();
}
