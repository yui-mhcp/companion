/*
 * The list of the conversations, opened from the title of the header (the switcher) : the DM, then
 * the rooms, each followed by its live workshops (and the one on screen), the one on screen marked
 * `aria-current`. A line tells what waits there : a workshop's status (« to approve » when it waits
 * for the user), new messages, a locked room. The admins manage the rooms from its last line.
 *
 * A popover (`popover` + the `popovertarget` of the switcher) : the browser closes it on a click
 * outside and on Escape, and gives the focus back to the switcher. A browser without popovers gets
 * the same behaviour from a hidden element toggled here.
 *
 * options : icon (the avatar of the assistant), onSelect(key), onManage()
 */
import { el } from "../dom.js";
import { t } from "../i18n.js";

var LOCK_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0"/></svg>';
var ROOMS_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8"/></svg>';
var GAP = 6;                    // px between the switcher and the list

export function ChannelList(list, switcher, options) {
  var self = this;
  this.list = list;
  this.switcher = switcher;
  this.options = options;
  this.sig = null;
  this.native = typeof list.showPopover === "function";

  if (this.native) {
    // the list hangs under the switcher (the top layer ignores the layout of the header)
    list.addEventListener("beforetoggle", function (e) { if (e.newState === "open") self.place(); });
    list.addEventListener("toggle", function (e) { if (e.newState === "open") self.reveal(); });
  } else {
    list.removeAttribute("popover");
    list.hidden = true;
    switcher.setAttribute("aria-expanded", "false");
    switcher.addEventListener("click", function () { self.toggle(list.hidden); });
    document.addEventListener("click", function (e) {
      if (!list.hidden && !list.contains(e.target) && !switcher.contains(e.target)) self.toggle(false);
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && !list.hidden) { self.toggle(false); switcher.focus(); }
    });
  }
}

ChannelList.prototype.isOpen = function () {
  return this.native ? this.list.matches(":popover-open") : !this.list.hidden;
};

ChannelList.prototype.toggle = function (open) {
  if (open === this.isOpen()) return;
  if (this.native) {
    if (open) this.list.showPopover(); else this.list.hidePopover();
    return;
  }
  this.list.hidden = !open;
  this.switcher.setAttribute("aria-expanded", open ? "true" : "false");
  if (open) { this.place(); this.reveal(); }
};

ChannelList.prototype.close = function () { this.toggle(false); };

/* Its place : under the switcher, aligned on it, within the screen. */
ChannelList.prototype.place = function () {
  var box = this.switcher.getBoundingClientRect();
  this.list.style.setProperty("--list-top", Math.round(box.bottom + GAP) + "px");
  this.list.style.setProperty("--list-left", Math.round(Math.max(box.left, 0)) + "px");
};

/* The line on screen in view, and the focus on it. */
ChannelList.prototype.reveal = function () {
  var current = this.list.querySelector('[aria-current="true"]') || this.list.querySelector("button");
  if (!current) return;
  current.scrollIntoView({ block: "nearest" });
  current.focus({ preventScroll: true });
};

/*
 * groups : [{label, items : [{key, kind ("dm", "room" or "inner"), label, current, unread, locked, status (its text),
 * statusKind ("ok", "warn", "danger" or ""), waits}]}] ; manage : whether the last line manages the rooms.
 */
ChannelList.prototype.render = function (groups, manage) {
  var sig = JSON.stringify([groups, manage]);
  if (this.sig === sig) return;
  this.sig = sig;
  var self = this, list = this.list;
  list.textContent = "";
  groups.forEach(function (group) {
    if (!group.items.length) return;
    list.appendChild(el("div", "channel-list__group", group.label));
    group.items.forEach(function (item) { list.appendChild(self.line(item)); });
  });
  if (manage) {
    var line = el("button", "navitem navitem--manage");
    line.type = "button";
    var icon = el("span", "navitem__icon");
    icon.innerHTML = ROOMS_ICON;    // a constant icon, never content
    line.appendChild(icon);
    line.appendChild(el("span", "navitem__name", t("channels.manage")));
    line.addEventListener("click", function () { self.close(); self.options.onManage(); });
    list.appendChild(line);
  }
};

ChannelList.prototype.line = function (item) {
  var self = this;
  var line = el("button", "navitem navitem--" + item.kind
    + (item.kind === "inner" ? " navitem--" + (item.statusKind || "neutral") : "")
    + (item.unread ? " is-unread" : "") + (item.locked ? " is-locked" : "") + (item.waits ? " is-waiting" : ""));
  line.type = "button";
  if (item.current) line.setAttribute("aria-current", "true");

  var icon = el("span", "navitem__icon");
  if (item.kind === "dm") {
    var img = el("img", "navitem__avatar");
    img.src = this.options.icon;
    img.alt = "";
    icon.appendChild(img);
  } else if (item.kind === "room") {
    if (item.locked) icon.innerHTML = LOCK_ICON;    // a constant icon, never content
    else icon.textContent = "#";
  }
  line.appendChild(icon);
  line.appendChild(el("span", "navitem__name", item.label));
  if (item.kind === "inner") {
    line.appendChild(el("span", "tag" + (item.statusKind ? " tag--" + item.statusKind : ""), item.status));
  }
  if (item.unread) line.appendChild(el("span", "navitem__unread"));

  var marks = [];
  if (item.kind === "room") marks.push(t(item.locked ? "channels.mark_room_locked" : "channels.mark_room"));
  if (item.kind === "inner") marks.push(t("channels.mark_inner"), item.status);
  if (item.unread) marks.push(t("channels.mark_unread"));
  line.setAttribute("aria-label", item.label + (marks.length ? " (" + marks.join(", ") + ")" : ""));
  line.addEventListener("click", function () { self.close(); self.options.onSelect(item.key); });
  return line;
};
