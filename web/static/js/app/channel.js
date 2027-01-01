/* The conversation on screen : another one shown, a new session in it, the lock and the pause of a room. */
import { pref } from "../core/config.js";
import { t } from "../core/i18n.js";
import { newId } from "../net/protocol.js";
import { state, DM, VOICE, currentRoom, isVisible, keyParts, selectChannel, wireOf } from "../state/store.js";
import { app } from "./app.js";
import { control, noticeError } from "./machine.js";
import { render } from "./render.js";
import { LOADING_TIMEOUT, WRITE_TIMEOUT } from "./timeouts.js";

export function switchChannel(key) {
  if (!isVisible(key)) return;
  selectChannel(key);
  pref("channel", key);
  if (key !== DM && state.mode === VOICE) app.voice.leave();
  app.thread.followBottom();
  render();
}

/* From a workshop, back to its channel. */
export function leaveWorkshop() { switchChannel(keyParts(state.channel).channel); }

export function newSession() {
  const { channel } = wireOf(state.channel);
  if (!state.session) return;
  if (!window.confirm(t(channel ? "controls.confirm_new_room_session" : "controls.confirm_new_session"))) return;
  control("new_session", null, channel);
}

/* Unlock a room (the model loaded, the assistant given to the room) or lock it (admins) : its state comes
   back with the rooms, a failure as a notice. */
export function setLock(id, lock) {
  app.requests.send("room", lock ? "lock" : "unlock", { room: id }, lock ? WRITE_TIMEOUT : LOADING_TIMEOUT).catch((err) => {
    noticeError(err);
    render();
  });
}

/* Unlock the room on screen, or lock it (admins). */
export function toggleLock() {
  const room = currentRoom();
  if (!room || !state.session || !state.session.isAdmin || room.unlocking) return;
  if (room.locked && !window.confirm(t("controls.confirm_unlock", { name: room.name }))) return;
  setLock(room.id, !room.locked);
}

/* Pause the assistant in the room on screen : it answers again once called (its name). */
export function pauseAgent() {
  const room = currentRoom();
  if (!room || room.locked) return;
  app.transport.send({ type: "command", text: "/pause", ref: newId("r"), channel: room.id });
}
