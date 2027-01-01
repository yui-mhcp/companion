/*
 * The list of the conversations, opened from the title of the header (the switcher) : the DM, then
 * the rooms, each followed by its live workshops (and the one on screen), the one on screen marked
 * `aria-current`. A line tells what waits there : a workshop's status (« to approve » when it waits
 * for the user), new messages, a locked room. The admins manage the rooms from its last line.
 *
 * A popover (`popover` + the `popovertarget` of the switcher) : the browser closes it on a click
 * outside and on Escape, and gives the focus back to the switcher. A browser without popovers (Safari 16)
 * gets the same behaviour from a hidden element toggled here.
 *
 * options : icon (the avatar of the assistant), onSelect(key), onManage()
 */
import { el, iconBox, nest, plainButton, tag } from "../core/dom.js";
import { t } from "../core/i18n.js";

const GAP = 6;                    // px between the switcher and the list

export class ChannelList {
  constructor(list, switcher, options) {
    this.list = list;
    this.switcher = switcher;
    this.options = options;
    this.sig = null;
    this.native = typeof list.showPopover === "function";

    if (this.native) {
      // the list hangs under the switcher (the top layer ignores the layout of the header)
      list.addEventListener("beforetoggle", (e) => { if (e.newState === "open") this.place(); });
      list.addEventListener("toggle", (e) => { if (e.newState === "open") this.reveal(); });
    } else {
      list.removeAttribute("popover");
      list.hidden = true;
      switcher.setAttribute("aria-expanded", "false");
      switcher.addEventListener("click", () => { this.toggle(list.hidden); });
      document.addEventListener("click", (e) => {
        if (!list.hidden && !list.contains(e.target) && !switcher.contains(e.target)) this.toggle(false);
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !list.hidden) { this.toggle(false); switcher.focus(); }
      });
    }
  }

  isOpen() {
    return this.native ? this.list.matches(":popover-open") : !this.list.hidden;
  }

  toggle(open) {
    if (open === this.isOpen()) return;
    if (this.native) {
      if (open) this.list.showPopover(); else this.list.hidePopover();
      return;
    }
    this.list.hidden = !open;
    this.switcher.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) { this.place(); this.reveal(); }
  }

  close() { this.toggle(false); }

  /* Its place : under the switcher, aligned on it, within the screen. */
  place() {
    const box = this.switcher.getBoundingClientRect();
    this.list.style.setProperty("--list-top", Math.round(box.bottom + GAP) + "px");
    this.list.style.setProperty("--list-left", Math.round(Math.max(box.left, 0)) + "px");
  }

  /* The line on screen in view, and the focus on it. */
  reveal() {
    const current = this.list.querySelector('[aria-current="true"]') || this.list.querySelector("button");
    if (!current) return;
    current.scrollIntoView({ block: "nearest" });
    current.focus({ preventScroll: true });
  }

  /*
   * groups : [{label, items : [{key, kind ("dm", "room" or "inner"), label, current, unread, locked, status (its text),
   * statusKind ("ok", "warn", "danger" or ""), waits}]}] ; manage : whether the last line manages the rooms.
   */
  render(groups, manage) {
    const sig = JSON.stringify([groups, manage]);
    if (this.sig === sig) return;
    this.sig = sig;
    const lines = groups.filter((group) => group.items.length).flatMap((group) => {
      return [el("div", "channel-list__group", group.label), ...group.items.map((item) => this.line(item))];
    });
    if (manage) lines.push(this.manageLine());
    this.list.replaceChildren(...lines);
  }

  manageLine() {
    const line = plainButton(null, "navitem navitem--manage", () => { this.close(); this.options.onManage(); });
    line.append(iconBox("navitem__icon", "people"), el("span", "navitem__name", t("channels.manage")));
    return line;
  }

  line(item) {
    const inner = item.kind === "inner", room = item.kind === "room";
    const line = plainButton(null, "navitem navitem--" + item.kind
      + (inner ? " navitem--" + (item.statusKind || "neutral") : "")
      + (item.unread ? " is-unread" : "") + (item.locked ? " is-locked" : "") + (item.waits ? " is-waiting" : ""), () => {
        this.close();
        this.options.onSelect(item.key);
      });
    if (item.current) line.setAttribute("aria-current", "true");
    line.append(...[
      this.icon(item), el("span", "navitem__name", item.label), inner && tag(item.status, item.statusKind),
      item.unread && el("span", "navitem__unread")
    ].filter(Boolean));

    const marks = [
      room && t(item.locked ? "channels.mark_room_locked" : "channels.mark_room"),
      inner && t("channels.mark_inner"), inner && item.status, item.unread && t("channels.mark_unread")
    ].filter(Boolean);
    line.setAttribute("aria-label", item.label + (marks.length ? " (" + marks.join(", ") + ")" : ""));
    return line;
  }

  icon(item) {
    if (item.kind === "room") return item.locked ? iconBox("navitem__icon", "lock") : el("span", "navitem__icon", "#");
    if (item.kind === "inner") return el("span", "navitem__icon");
    const img = el("img", "navitem__avatar");
    img.src = this.options.icon;
    img.alt = "";
    return nest("span", "navitem__icon", [img]);
  }
}
