/*
 * The memory of a room, for its members : a full-screen panel over the thread, read only — the cards
 * the assistant keeps of the room, as their tree (`parent`), each with its lines and those the room
 * shared with the identity of the assistant. Nothing of what its gate decided is shown.
 *
 * Read from the bot when the panel opens (a `memory` request, answered by a `reply`), and again on
 * demand : it lives in this view only — never in the state of the client nor its mirror — and is
 * forgotten when the panel closes.
 */
import { cardTree } from "./cards.js";
import { el } from "../dom.js";
import { errorText } from "../errors.js";
import { plural, t } from "../i18n.js";

/*
 * root : the panel ; parts : {body, close, refresh, status, title} ; options :
 *   - name                 : the assistant
 *   - request(channel)     : a Promise of the memory of the room `channel` (rejected with {code})
 *   - room(id)             : the room `id` of the user ({id, name}), null when it is not one anymore
 *   - connected()          : whether the socket is open
 *   - onOpen(), onClose()  : the panel was opened / closed (the history, the rest of the app)
 */
export function MemoryView(root, parts, options) {
  var self = this;
  this.root = root;
  this.parts = parts;
  this.options = options;
  this.reset();
  parts.close.addEventListener("click", function () { self.options.onClose(); });
  parts.refresh.addEventListener("click", function () { self.load(); });
  root.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !root.hidden) { e.stopPropagation(); self.options.onClose(); }
  });
}

MemoryView.prototype.reset = function () {
  this.roomId = null;
  this.data = null;
  this.loading = false;
  this.error = null;
  this.expanded = {};
  this.version = 0;
  this.sig = null;
};

MemoryView.prototype.isOpen = function () { return !this.root.hidden; };

/* The room whose memory is shown (null : none). */
MemoryView.prototype.room = function () { return this.roomId; };

MemoryView.prototype.open = function (roomId) {
  if (this.isOpen()) return;
  this.reset();
  this.roomId = roomId;
  this.root.hidden = false;
  this.options.onOpen();
  this.parts.close.focus();
  this.load();
};

MemoryView.prototype.close = function () {
  if (!this.isOpen()) return;
  this.root.hidden = true;
  this.reset();
};

MemoryView.prototype.changed = function () {
  this.version++;
  this.render();
};

MemoryView.prototype.load = function () {
  var self = this, roomId = this.roomId;
  if (!roomId || this.loading) return;
  this.loading = true;
  this.error = null;
  this.changed();
  this.options.request(roomId).then(function (data) {
    if (self.roomId !== roomId) return;
    self.data = data || { cards: [] };
  }).catch(function (err) {
    if (self.roomId !== roomId) return;
    self.error = errorText(err && err.code, "memory.errors");
  }).then(function () {
    if (self.roomId !== roomId) return;
    self.loading = false;
    self.changed();
  });
};

/* The name of a card as the members read it : the assistant, the room, else its own name. */
MemoryView.prototype.displayName = function (name) {
  if (name === "agent") return (this.data && this.data.agent_card) || this.options.name;
  if (name === "user") return t("memory.this_room");
  return name;
};

MemoryView.prototype.render = function () {
  if (!this.isOpen()) { this.sig = null; return; }
  var room = this.options.room(this.roomId), connected = this.options.connected();
  var sig = [this.version, connected, room ? room.name : ""].join("\u0001");
  if (sig === this.sig) return;
  this.sig = sig;

  this.parts.title.textContent = room ? t("memory.title_of", { name: room.name }) : t("memory.title");
  this.parts.status.textContent = this.loading ? t("common.reading") : "";
  this.parts.refresh.disabled = !connected || this.loading;

  var body = this.parts.body, top = body.scrollTop;
  body.textContent = "";
  var column = el("div", "rooms");
  if (!connected && !this.data) {
    column.appendChild(el("p", "admin-empty", t("memory.offline")));
  } else if (this.error) {
    column.appendChild(el("p", "admin-note admin-note--error", this.error));
  } else if (this.data) {
    try {
      this.summary(column);
      var nodes = this.tree();
      if (nodes.length) nodes.forEach(function (node) { column.appendChild(node); });
      else column.appendChild(el("p", "admin-empty", t("memory.empty")));
    } catch (err) {
      // never a blank panel : the failure (a bug of the client) is said
      console.error("The memory of the room failed to render", err);
      column.appendChild(el("p", "admin-note admin-note--error", t("memory.render_failed")));
    }
  }
  body.appendChild(column);
  body.scrollTop = top;
};

MemoryView.prototype.summary = function (column) {
  var data = this.data, names = data.names || {};
  var head = el("div", "admin-summary");
  if (data.description) head.appendChild(el("p", null, data.description));
  var people = (data.participants || []).map(function (id) { return names[id] || id; });
  if (people.length) head.appendChild(el("p", null, t("cards.participants", { names: people.join(", ") })));
  head.appendChild(el("p", null, t("memory.summary")));
  column.appendChild(head);
};

MemoryView.prototype.tree = function () {
  var self = this;
  var build = function (node) {
    var children = node.children.map(build).filter(Boolean);
    return self.card(node, children);
  };
  return cardTree(this.data.cards || []).map(build).filter(Boolean);
};

/* A card, foldable : its name, its description, its lines (those it shared marked), then its children. */
MemoryView.prototype.card = function (node, children) {
  var self = this, card = node.card, shared = card.shared || [];
  if (!card.lines.length && !shared.length && !children.length) return null;

  var details = el("details", "admin-card");
  details.open = !!this.expanded[card.name];
  details.addEventListener("toggle", function () {
    if (details.open) self.expanded[card.name] = true;
    else delete self.expanded[card.name];
  });
  var summary = el("summary", "admin-card__head");
  summary.appendChild(el("span", "admin-card__name", this.displayName(card.name)));
  var count = plural("cards.lines", card.lines.length + shared.length);
  if (children.length) count += " · " + plural("cards.children", children.length);
  summary.appendChild(el("span", "admin-card__count", count));
  if (card.description) summary.appendChild(el("span", "admin-card__desc", card.description));
  details.appendChild(summary);

  if (card.lines.length || shared.length) {
    var list = el("ul", "admin-lines");
    card.lines.forEach(function (line) {
      var item = el("li", "admin-line");
      item.appendChild(el("p", "admin-line__text", line));
      list.appendChild(item);
    });
    shared.forEach(function (line) {
      var item = el("li", "admin-line admin-line--shared");
      item.appendChild(el("p", "admin-line__text", line));
      var meta = el("div", "admin-line__meta");
      meta.appendChild(el("span", "tag", t("memory.shared")));
      item.appendChild(meta);
      list.appendChild(item);
    });
    details.appendChild(list);
  }
  if (children.length) {
    var box = el("div", "admin-children");
    children.forEach(function (child) { box.appendChild(child); });
    details.appendChild(box);
  }
  return details;
};
