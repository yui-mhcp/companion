/*
 * The bar above the composer : the state of the room on screen (locked, being unlocked, the machine asleep), the workshop
 * its conversation waits for (the way into it) ; in a workshop, the decision it waits for from the user, unless the column
 * of what it shows carries it.
 */
import { $, el } from "../core/dom.js";
import { t } from "../core/i18n.js";
import { innerDecision, liveInnerOf } from "../state/inner.js";
import { state, currentInner, currentRoom, isAdmin } from "../state/store.js";
import { actionButton, decisionText, innerActions, waitText } from "../views/inner.js";
import { app } from "./app.js";
import { switchChannel } from "./channel.js";
import { innerAction } from "./workshops.js";

let shown = null;                 // the signature of what is built

/* What the bar says : {text, busy, attention, inner (the workshop it is about), actions}, null : nothing. */
function content() {
  const inner = currentInner(), room = currentRoom();
  if (inner) {
    const actions = app.live.isPane() ? [] : innerActions(inner).primary;
    return actions.length ? { text: decisionText(inner), attention: true, inner, actions } : null;
  }
  if (!room && !state.dm && !state.rooms.length) return { text: t("thread.no_room") };
  if (room && room.unlocking) return { text: t("roombar.unlocking"), busy: true };
  if (room && room.locked) {
    return { text: t(state.server !== "ready" ? "roombar.asleep" : isAdmin() ? "roombar.locked_admin" : "roombar.locked") };
  }
  const live = liveInnerOf(state.channel), attention = !!innerDecision(live);
  return live && {
    text: waitText(live), attention, inner: live, actions: [{ label: t("inner.enter"), primary: attention, enter: true }]
  };
}

export function renderRoomBar() {
  const bar = $("roombar"), view = content();
  bar.hidden = !view;
  if (!view) return;
  const { text, inner, actions = [] } = view;
  bar.classList.toggle("is-busy", !!view.busy);
  bar.classList.toggle("roombar--attention", !!view.attention);
  const sig = JSON.stringify([text, inner && inner.key, actions.map((entry) => entry.label)]);
  if (shown === sig) return;
  shown = sig;
  const line = el("span", "roombar__text", text);
  line.setAttribute("role", "status");
  bar.replaceChildren(line, ...actions.map((entry) => actionButton(entry, () => {
    if (entry.enter) switchChannel(inner.key);
    // its state of now, not the one of the last build
    else innerAction(state.innerConversations[inner.key] || inner, entry);
  })));
}
