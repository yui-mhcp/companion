/*
 * The header : the conversation on screen named (the DM : the assistant, a room, a workshop with the way back to its
 * channel), the state line under it, the banner. With a room, the title opens the list of the conversations
 * (views/channels.js), its badge telling what waits elsewhere — without, the DM and its workshops are reached by the bar of
 * the DM (« Enter ») and the way back of a workshop.
 */
import { ICON, NAME } from "../core/config.js";
import { $, button, el } from "../core/dom.js";
import { label, percentText, t } from "../core/i18n.js";
import { innerDecision, isLive } from "../state/inner.js";
import { progressOfModel } from "../state/progress.js";
import {
  state, DM, TEXT, channelKeys, currentInner, currentRoom, hasCapability, isAdmin, isUnread, isVisible, modelsWith,
  roomOf, voiceReady
} from "../state/store.js";
import { ChannelList } from "../views/channels.js";
import { innerLabel, statusKind, statusLabel } from "../views/inner.js";
import { app } from "./app.js";
import { leaveWorkshop, switchChannel } from "./channel.js";
import { stopping } from "./machine.js";

// the kind of a workshop -> the state of the line
const INNER_STATES = { warn: "warn", danger: "error", ok: "ready" };

export class Header {
  constructor() {
    this.titleSig = null;
    this.bannerText = null;
    this.switcher = $("switcher");
    this.backButton = $("back-btn");
    this.list = new ChannelList($("channel-list"), this.switcher, {
      icon: ICON, onSelect: switchChannel, onManage: () => { app.panels.rooms.open(); }
    });
    this.backButton.addEventListener("click", leaveWorkshop);
  }

  render() {
    const room = currentRoom(), inner = currentInner();
    const title = inner ? innerLabel(inner) : room ? room.name : NAME;
    this.renderTitle(inner ? "↳" : room ? "#" : "", title);
    this.backButton.hidden = !inner;
    if (inner) this.backButton.setAttribute("aria-label", room ? t("header.back_to", { name: room.name }) : t("header.back"));
    $("brand-avatar").hidden = !!inner;
    this.renderSwitcher(inner ? t("inner.title", { name: title }) : room ? t("header.room", { name: title }) : title);
    this.renderStatus();
    this.renderBanner();
  }

  renderTitle(mark, title) {
    const sig = mark + "\u0001" + title;
    if (this.titleSig === sig) return;
    this.titleSig = sig;
    const sign = el("span", "brand__mark", mark);
    sign.setAttribute("aria-hidden", "true");
    $("channel-title").replaceChildren(...(mark ? [sign, title] : [title]));
    document.title = mark && title !== NAME ? title + " · " + NAME : NAME;
  }

  /* `shown` : the conversation on screen, as a sentence names it. */
  renderSwitcher(shown) {
    const { switcher } = this, badge = $("switcher-badge"), switching = state.rooms.length > 0;
    const waiting = switching ? waitingElsewhere() : null;
    badge.hidden = !waiting;
    badge.classList.toggle("is-decision", waiting === "decision");
    switcher.disabled = !switching;
    switcher.classList.toggle("is-static", !switching);
    if (switching) {
      switcher.setAttribute("aria-label", t(waiting === "decision" ? "header.switch_decision"
        : waiting ? "header.switch_unread" : "header.switch", { title: shown }));
      this.list.render(channelGroups(), isAdmin());
    } else {
      switcher.removeAttribute("aria-label");
      this.list.close();
    }
  }

  renderStatus() {
    const [text, kind] = statusOf(), line = $("status-text");
    if (line.textContent !== text) line.textContent = text;
    $("status").dataset.state = kind;
  }

  renderBanner() {
    const banner = $("banner"), text = state.stale ? t("banner.stale") : window.isSecureContext ? null : t("banner.insecure");
    banner.hidden = !text;
    if (!text || this.bannerText === text) return;
    this.bannerText = text;
    banner.textContent = text;
    if (state.stale) banner.appendChild(button(t("banner.reload"), null, () => { location.reload(); }));
  }
}

/* The state line : [text, kind]. */
function statusOf() {
  const stop = stopping(), inner = currentInner(), pending = state.pending ? state.pending.action : null;
  const [loading] = modelsWith("loading"), progress = loading ? progressOfModel(loading) : null;
  if (stop) return stop === "down" ? [t("status.shutting_down"), "off"] : [t("status.closing"), "loading"];
  if (state.server === "off") return [t(app.outbox.items.length ? "status.off_waiting" : "status.off"), "off"];
  if (state.server === "booting") return [t("status.booting"), "loading"];
  if (!state.session) return [t("status.connecting"), "loading"];

  if (pending === "release") return [t("status.releasing"), "loading"];
  if (progress && progress.stage === "download") {
    return [t("status.downloading", { percent: percentText(progress.ratio) }), "loading"];
  }
  if (loading) return [label("status", "loading_" + loading, t("status.loading")), "loading"];
  if (pending === "load") return [t("status.starting"), "loading"];
  if (modelsWith("error").length) return [t("status.model_failed"), "error"];
  if (inner) {
    // its channel and its status : « Totoro · to approve », « # choir · in progress »
    const room = roomOf(inner.channel);
    return [(room ? "# " + room.name : NAME) + " · " + statusLabel(inner.status), INNER_STATES[statusKind(inner.status)] || "ready"];
  }
  if (voiceReady()) return [t("status.voice_ready"), "ready"];
  return hasCapability(TEXT) ? [t("status.online"), "ready"] : [t("status.idle"), "idle"];
}

/* The groups of the list : the DM and its workshops, then the rooms and theirs (the live ones, and the one on screen). */
function channelGroups() {
  const inners = Object.values(state.innerConversations).filter((inner) => inner.key === state.channel || isLive(inner));
  const items = (keys) => keys.flatMap((key) => [
    channelItem(key), ...inners.filter((inner) => inner.channel === key).map(innerItem)
  ]);
  const [dm, rooms] = [true, false].map((isDM) => channelKeys().filter((key) => (key === DM) === isDM));
  return [{ label: t("channels.dm"), items: items(dm) }, { label: t("channels.rooms"), items: items(rooms) }];
}

function channelItem(key) {
  const room = roomOf(key), item = { key, current: key === state.channel, unread: isUnread(key) };
  return room ? { ...item, kind: "room", label: room.name, locked: !!room.locked } : { ...item, kind: "dm", label: NAME };
}

function innerItem(inner) {
  const waits = !!innerDecision(inner);
  return {
    key: inner.key, current: inner.key === state.channel, unread: isUnread(inner.key), kind: "inner", label: innerLabel(inner),
    status: statusLabel(waits ? "pending_validation" : inner.status), statusKind: statusKind(inner.status), waits
  };
}

/* What waits out of the conversation on screen : "decision" (a workshop waits for the user), "unread", or null. */
function waitingElsewhere() {
  const keys = channelKeys().concat(Object.keys(state.innerConversations).filter(isVisible)).filter((key) => key !== state.channel);
  if (keys.some((key) => innerDecision(state.innerConversations[key]))) return "decision";
  return keys.some(isUnread) ? "unread" : null;
}
