/* The entries of the menu of the header (views/menu.js) : what each does, whether it is offered now. */
import { AVATAR, LOCAL } from "../core/config.js";
import { $ } from "../core/dom.js";
import { t } from "../core/i18n.js";
import { liveInnerOf } from "../state/inner.js";
import { state, VOICE, canLoad, currentInner, currentRoom, isAdmin, voiceActive, voiceReady } from "../state/store.js";
import { innerActions } from "../views/inner.js";
import { Menu } from "../views/menu.js";
import { app } from "./app.js";
import { newSession, pauseAgent, toggleLock } from "./channel.js";
import { logout } from "./logout.js";
import { shutdownServer, stopping, wakeServer } from "./machine.js";
import { openPanel } from "./panels.js";
import { fontStep, isDark, stepFont, toggleTheme } from "./preferences.js";
import { innerAction } from "./workshops.js";

export function createMenu() {
  return new Menu($("menu-btn"), $("menu"), {
    newSession,
    lock: toggleLock,
    pause: pauseAgent,
    avatar: () => { app.avatar.open(); },
    theme: toggleTheme,
    fontDown: () => { stepFont(-1); },
    fontUp: () => { stepFont(1); },
    wake: () => { wakeServer(false); },
    voice: () => { if (voiceReady()) app.voice.release(); else app.voice.load(); },
    shutdown: shutdownServer,
    logout,
    ...openPanel
  });
}

export function renderMenu(menu) {
  const room = currentRoom(), inner = currentInner(), font = fontStep(), session = !!state.session;
  const admin = session && state.session.isAdmin, closing = stopping() === "closing";
  // the entries of the channel on screen : none in a workshop
  const ofRoom = !inner && !!room, ofDM = !inner && !room && state.dm;
  const pending = state.pending ? state.pending.action : voiceActive() && !voiceReady() ? "load" : null;
  menu.render({
    newSession: { hidden: !(ofDM || (ofRoom && admin)), disabled: !session || closing || !!liveInnerOf(state.channel) },
    lock: {
      hidden: !ofRoom || !admin, disabled: !!(room && room.unlocking),
      label: t(room && room.unlocking ? "common.unlocking" : room && !room.locked ? "menu.lock" : "menu.unlock")
    },
    pause: { hidden: !ofRoom, disabled: !session || !!(room && room.locked) },
    memory: { hidden: !ofRoom, disabled: !session },
    rooms: { hidden: LOCAL || !isAdmin() },
    accounts: { hidden: !state.gatewayAdmin },
    avatar: { hidden: !AVATAR },
    theme: { label: t(isDark() ? "menu.light_theme" : "menu.dark_theme") },
    fontDown: { disabled: font.first },
    fontUp: { disabled: font.last },
    wake: { hidden: state.server !== "off" || stopping() === "down" || !state.canWake },
    voice: {
      hidden: !session || !ofDM || !(voiceReady() || canLoad(VOICE)),
      disabled: !!pending || (voiceReady() && !admin),
      label: t(pending === "release" ? "status.releasing" : pending ? "status.loading_tts"
        : voiceReady() ? "menu.release_voice" : "menu.load_voice")
    },
    shutdown: { hidden: LOCAL || !admin, disabled: closing },
    logout: { hidden: LOCAL },
    admin: { hidden: !isAdmin() }
  });
  $("font-value").textContent = t("menu.font_value", { value: font.percent });
  // in a workshop : its secondary decisions (the primary ones above the composer)
  menu.renderExtra($("menu-inner"), innerActions(inner).menu.map((entry) => {
    return { label: entry.label, danger: entry.danger, onClick: () => { innerAction(inner, entry); } };
  }));
}
