/*
 * The workshops on screen (the inner conversations, views/inner.js), as the thread tells them, and the decisions the user
 * takes on them.
 *
 * A workshop is a thread of its own, entered from the card of its call, from the bar of its channel while the channel waits
 * for it, or from the list of the conversations. The decision it waits for from the user sits above its composer, the
 * others in the menu ; a sheet confirms one when it needs it, and a delivery with something to review is decided in the
 * review panel.
 */
import { NAME, pref } from "../core/config.js";
import { t } from "../core/i18n.js";
import { isActive } from "../state/inner.js";
import { state, DM, currentInner, innerKey, inThread, isVisible, keyParts } from "../state/store.js";
import {
  activityText, addressHint, endText, innerActions, innerRef, innerTitle, journalEntries, membersText, resumeText, statusKind,
  statusLabel, toolLabel
} from "../views/inner.js";
import { app } from "./app.js";
import { leaveWorkshop } from "./channel.js";
import { noticeError } from "./machine.js";
import { render } from "./render.js";
import { LOADING_TIMEOUT } from "./timeouts.js";

/* The key of the workshop `name` of the channel on screen. */
export function workshopKey(name) { return innerKey(keyParts(state.channel).channel, name); }

/* The workshop `name` of the channel on screen, as its card tells it (see `ThreadView`). */
export function innerView(name) {
  const inner = state.innerConversations[workshopKey(name)] || null;
  return {
    title: innerTitle(inner), ref: innerRef(inner), known: !!inner && isVisible(inner.key),
    status: inner && statusLabel(inner.status), kind: inner ? statusKind(inner.status) : "",
    // from the channel : its primary decision only (the others are taken inside)
    decisions: innerActions(inner).primary.filter((entry) => entry.primary)
  };
}

/* The workshop on screen, as its thread tells it (see `ThreadView`), null in a channel. */
export function workshopView() {
  const inner = currentInner();
  if (!inner) return null;
  const activity = isActive(inner) ? activityText(inner) : null;
  return {
    title: innerTitle(inner), kind: toolLabel(inner), members: membersText(inner, NAME), hint: addressHint(inner, NAME),
    activity: activity && t("inner.activity_ongoing", { activity }),
    journal: journalEntries(inner, NAME), end: endText(inner), resume: !!resumeText(inner)
  };
}

/* « Resume » a closed workshop : its channel on screen, the message asking the assistant to open it again prepared
   in the composer (the user sends it, or changes it first). */
export function resumeWorkshop() {
  const text = resumeText(currentInner());
  if (!text) return;
  leaveWorkshop();
  app.composer.setText(text);
  pref("draft", text);
  app.composer.focus();
  render();
}

/* A request on the inner conversation `inner` : a Promise of its data. */
export function requestInner(inner, action, params, timeout) {
  const channel = inner.channel === DM ? {} : { channel: inner.channel };
  return app.requests.send("inner", action, { inner: inner.inner, ...channel, ...params }, timeout);
}

/* Take the decision `entry` on the inner conversation `inner` (see `innerActions`) : its new state comes back with an
   `inner` message, a failure as a notice. */
export async function innerAction(inner, entry) {
  if (entry.review) return app.panels.review.show(inner.key);
  const answer = entry.sheet ? await app.sheet.ask(entry.sheet) : {};
  if (!answer) return;
  try {
    await requestInner(inner, entry.action, answer.reason ? { reason: answer.reason } : {}, LOADING_TIMEOUT);
  } catch (err) {
    inThread(inner.key, () => { noticeError(err); });
    render();
  }
}
