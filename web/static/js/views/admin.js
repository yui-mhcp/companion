/*
 * The administration of the memory of the assistant (admins only) : a full-screen panel over the
 * thread, three tabs read from the bot (`admin` requests, answered by a `reply`) :
 *   - Identity      : the shared layers, their cards and their lines — each line with its key, the
 *                     conversation it came from and its status (moved into another layer, or
 *                     retracted : back, private, in its conversation) ;
 *   - Journal       : the changes of the layers, newest first, each one with what made it (the
 *                     gate of a conversation, an admin's share, a retract, an admin or a seed) ;
 *   - Conversations : the conversations of the agent, then the cards of one of them, loaded only
 *                     when it is opened : its private lines with their status at the gate and the
 *                     lines it shared, each one with its status (shared by the admin into a layer).
 *
 * The cards are shown as their tree (`parent`), the siblings in alphabetical order, the special
 * cards first. A change of status is always confirmed, with what the gate had decided (the filter,
 * the level of the card) : the admin decides, the gate never asks again.
 *
 * What it reads is private : it lives in this view only — never in the state of the client nor
 * its mirror (localStorage), never in a cache — and is forgotten when the panel closes.
 *
 * Rendered as a whole when its own state changes (`version`), the open cards and the scroll kept.
 */
import { cardTree, descendants } from "./cards.js";
import { el } from "../dom.js";
import { errorText } from "../errors.js";
import { COLLATOR, dateText, label, plural, t } from "../i18n.js";

var TABS = ["identity", "journal", "conversations"];
var JOURNAL_PAGE = 200;

// the status of a line kept in its conversation (a retract), besides the name of a layer
var PRIVATE = "private";

var BACK_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 18l-6-6 6-6"/></svg>';

function chip(text, kind) {
  return el("span", "tag" + (kind ? " tag--" + kind : ""), text);
}

var DAY = { weekday: "long", day: "numeric", month: "long", year: "numeric" };
var TIME = { hour: "2-digit", minute: "2-digit" };

function timeText(seconds, options) { return seconds ? dateText(seconds, options) : "?"; }

function matches(filter, texts) {
  if (!filter) return true;
  return texts.some(function (text) { return text && String(text).toLowerCase().indexOf(filter) !== -1; });
}

/*
 * root : the panel ; parts : {body, tabs, filter, close, refresh, status} ; options :
 *   - request(action, params) : a Promise of the `data` of an `admin` message (rejected with {code})
 *   - connection()            : "open" | "off" | "booting" | "connecting"
 *   - llmReady()              : whether the language model is loaded (a change of status loads it otherwise)
 *   - onWake()                : wake the machine up
 *   - onOpen(), onClose()     : the panel was opened / closed (the history, the rest of the app)
 */
export function AdminView(root, parts, options) {
  var self = this;
  this.root = root;
  this.parts = parts;
  this.options = options;
  this.version = 0;
  this.sig = null;
  this.reset();

  parts.tabs.forEach(function (button) {
    button.addEventListener("click", function () { self.select(button.dataset.tab); });
    button.addEventListener("keydown", function (e) {
      // a tab list : the arrows move between the tabs
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      var index = TABS.indexOf(self.tab) + (e.key === "ArrowRight" ? 1 : -1);
      self.select(TABS[(index + TABS.length) % TABS.length]);
      self.parts.tabs[TABS.indexOf(self.tab)].focus();
    });
  });
  parts.filter.addEventListener("input", function () {
    self.filter = parts.filter.value.trim().toLowerCase();
    self.changed();
  });
  parts.close.addEventListener("click", function () { self.options.onClose(); });
  parts.refresh.addEventListener("click", function () { self.refresh(); });
  root.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    e.stopPropagation();
    if (self.confirming) { self.confirming = null; self.changed(); return; }
    self.options.onClose();
  });
}

/* Forget everything read (the panel is closed, or the account changed). */
AdminView.prototype.reset = function () {
  this.tab = "identity";
  this.filter = "";
  this.spaces = null;           // `spaces` : the layers, the policy, the conversations (counts)
  this.journal = null;          // {events, total}
  this.journalLimit = JOURNAL_PAGE;
  this.conversation = null;     // the cards of the conversation opened (`conversation`)
  this.openConv = null;         // its id
  this.loading = {};            // action -> true
  this.errors = {};             // action -> code
  this.expanded = {};           // the keys of the open cards
  this.confirming = null;       // the change of status being confirmed : {id, to, cardKey}
  this.reason = "";
  this.applying = null;         // the id of the line whose status is changing
  this.done = null;             // the result of the last change of status, shown once : {action, data}
  this.shared = {};             // the lines of the layers by their key (`sharedLines`), at each rendering
  this.changed();
};

AdminView.prototype.isOpen = function () { return !this.root.hidden; };

AdminView.prototype.changed = function () {
  this.version++;
  this.render();
};

AdminView.prototype.open = function () {
  if (this.isOpen()) return;
  this.reset();
  this.parts.filter.value = "";
  this.root.hidden = false;
  this.options.onOpen();
  this.parts.close.focus();
  this.refresh();
};

AdminView.prototype.close = function () {
  if (!this.isOpen()) return;
  this.root.hidden = true;
  this.reset();                 // what it read does not outlive the panel
};

AdminView.prototype.select = function (tab) {
  if (TABS.indexOf(tab) === -1 || tab === this.tab) return;
  this.tab = tab;
  this.confirming = null;
  if (tab === "journal" && !this.journal) this.load("journal");
  this.changed();
};

/* Read again what the current tab shows (the spaces always : the keys of the shared lines). */
AdminView.prototype.refresh = function () {
  if (!this.isOpen()) return;
  this.load("spaces");
  if (this.tab === "journal" || this.journal) this.load("journal");
  if (this.openConv) this.openConversation(this.openConv);
};

/* The socket opened again : what was shown is read again. */
AdminView.prototype.connected = function () {
  if (this.isOpen()) this.refresh();
};

AdminView.prototype.load = function (action, params) {
  var self = this;
  if (this.loading[action]) return Promise.resolve(null);
  this.loading[action] = true;
  delete this.errors[action];
  this.changed();
  return this.options.request(action, params || (action === "journal" ? { limit: this.journalLimit } : {}))
    .then(function (data) {
      if (!self.isOpen()) return null;
      if (action === "spaces") self.spaces = data;
      else if (action === "journal") self.journal = data;
      else if (action === "conversation") self.conversation = data;
      return data;
    }).catch(function (err) {
      if (self.isOpen()) self.errors[action] = (err && err.code) || "internal";
      return null;
    }).then(function (data) {
      delete self.loading[action];
      self.changed();
      return data;
    });
};

AdminView.prototype.openConversation = function (id) {
  if (this.openConv !== id) this.conversation = null;
  this.openConv = id;
  this.load("conversation", { conv: id });
};

AdminView.prototype.closeConversation = function () {
  this.openConv = null;
  this.conversation = null;
  this.confirming = null;
  delete this.errors.conversation;
  this.changed();
};

AdminView.prototype.moreJournal = function () {
  this.journalLimit += JOURNAL_PAGE;
  this.load("journal");
};

/*
 * The change of status of the line `target` (confirmed) to `to` : `private`, a line of a layer
 * retracted (back, private, in its conversation of origin), else the line shared into the layer
 * `to` (a line of a conversation, or of another layer).
 */
AdminView.prototype.apply = function (target, to) {
  var self = this, reason = this.reason.trim() || null;
  var action = to === PRIVATE ? "retract" : "share";
  var params = to === PRIVATE ? { key: target.key, reason: reason }
    : target.key ? { layer: to, key: target.key, reason: reason }
    : { layer: to, conv: target.conv, card: target.card, line: target.line, reason: reason };
  this.applying = target.id;
  this.done = null;
  delete this.errors.status;
  this.changed();
  this.options.request(action, params).then(function (result) {
    if (!self.isOpen()) return;
    self.done = { action: action, data: result };
    self.confirming = null;
    self.reason = "";
    self.refresh();
  }).catch(function (err) {
    if (self.isOpen()) self.errors.status = (err && err.code) || "internal";
  }).then(function () {
    self.applying = null;
    self.changed();
  });
};

/* {key : {layer, card, line, origin, shareable}} : the lines of the shared layers, by their key. */
AdminView.prototype.sharedLines = function () {
  var shared = {};
  ((this.spaces && this.spaces.layers) || []).forEach(function (layer) {
    layer.cards.forEach(function (card) {
      card.lines.forEach(function (line) {
        var id = (card.ids || {})[line];
        if (!id) return;
        shared[layer.name + ":" + id[0]] = {
          layer: layer.name, card: card.name, line: line, origin: (card.origins || {})[line] || null,
          shareable: card.shareable || [], pointer: (card.pointers || []).indexOf(line) !== -1
        };
      });
    });
  });
  return shared;
};

/* The layers of the agent, the least open first (the order of the statuses of a line). */
AdminView.prototype.layers = function () {
  var rank = { announced: 0, open: 1 };
  return ((this.spaces && this.spaces.layers) || []).slice().sort(function (a, b) {
    return (rank[a.access] === undefined ? 2 : rank[a.access]) - (rank[b.access] === undefined ? 2 : rank[b.access]);
  });
};

/* The layer `name` of the agent (`undefined` : unknown). */
AdminView.prototype.layer = function (name) {
  return ((this.spaces && this.spaces.layers) || []).filter(function (item) { return item.name === name; })[0];
};

/* The label of the status « in the layer `name` » : its access, its name when several layers share it. */
AdminView.prototype.layerLabel = function (name) {
  var layers = (this.spaces && this.spaces.layers) || [];
  var layer = this.layer(name);
  if (!layer) return name;
  var same = layers.filter(function (item) { return item.access === layer.access; }).length;
  var access = layer.access === "open" ? t("admin.layer_open") : layer.access === "announced" ? t("admin.layer_announced") : null;
  return same > 1 || !access ? (access || layer.name) + " (" + layer.name + ")" : access;
};

/* The name of a card as the agent reads it : its identity under the slug of its name. */
AdminView.prototype.displayName = function (name) {
  var agentCard = (this.conversation && this.conversation.agent_card) || (this.spaces && this.spaces.agent_card);
  return name === "agent" && agentCard ? agentCard : name;
};

// ── Render ───────────────────────────────────────────────────────────────────────────
AdminView.prototype.render = function () {
  if (!this.isOpen()) { this.sig = null; return; }
  var connection = this.options.connection();
  var sig = [this.version, connection, this.options.llmReady()].join("\u0001");
  if (sig === this.sig) return;
  this.sig = sig;

  var self = this;
  this.parts.tabs.forEach(function (button) {
    var selected = button.dataset.tab === self.tab;
    button.setAttribute("aria-selected", selected ? "true" : "false");
    button.tabIndex = selected ? 0 : -1;
  });
  this.parts.body.setAttribute("aria-labelledby", "admin-tab-" + this.tab);
  this.parts.refresh.disabled = connection !== "open";
  this.parts.status.textContent = Object.keys(this.loading).length ? t("common.reading") : "";

  var body = this.parts.body, top = body.scrollTop;
  this.shared = this.sharedLines();
  body.textContent = "";
  if (connection !== "open") body.appendChild(this.offline(connection));
  if (this.done) body.appendChild(this.doneNode());
  try {
    if (this.tab === "identity") this.identity(body);
    else if (this.tab === "journal") this.journalTab(body);
    else this.conversations(body);
  } catch (err) {
    // a bug of the client, never a blank tab : what was rendered before the failure stays, the failure is said under it
    console.error("The tab " + this.tab + " of the memory failed to render", err);
    body.appendChild(el("div", "admin-note admin-note--error", t("admin.render_failed")));
  }
  body.scrollTop = top;
};

AdminView.prototype.offline = function (connection) {
  var self = this;
  var box = el("div", "admin-note");
  box.appendChild(el("span", null, t(connection === "off" ? "admin.offline"
    : connection === "booting" ? "status.booting" : "status.connecting")));
  if (connection === "off") {
    var wake = el("button", "chip", t("menu.wake"));
    wake.type = "button";
    wake.addEventListener("click", function () { self.options.onWake(); });
    box.appendChild(wake);
  }
  return box;
};

AdminView.prototype.doneNode = function () {
  var self = this, done = this.done, data = done.data || {};
  var box = el("div", "admin-note admin-note--ok");
  box.setAttribute("role", "status");
  box.appendChild(el("span", null, done.action === "retract"
    ? t("admin.retracted", { card: this.displayName(data.card), conv: data.conv })
    : t("admin.shared", {
      conv: data.conv, layer: this.layerLabel(data.layer).toLowerCase() + (data.key ? " (" + data.key + ")" : "")
    })));
  var dismiss = el("button", "chip", t("admin.ok"));
  dismiss.type = "button";
  dismiss.addEventListener("click", function () { self.done = null; self.changed(); });
  box.appendChild(dismiss);
  return box;
};

/* The state of a read : loading, failed (with a retry), or `null` when its data is there. */
AdminView.prototype.pending = function (action, data, retry) {
  var self = this;
  if (this.errors[action]) {
    var box = el("div", "admin-note admin-note--error");
    box.appendChild(el("span", null, errorText(this.errors[action], "admin.errors")));
    var button = el("button", "chip", t("common.retry"));
    button.type = "button";
    button.addEventListener("click", retry || function () { self.load(action); });
    box.appendChild(button);
    return box;
  }
  if (!data) return el("p", "admin-empty", this.loading[action] ? t("common.reading") : "");
  return null;
};

/*
 * The cards `cards` as their tree, each one foldable (see `card`) : `prefix` the prefix of their keys,
 * `lineNodes(card)` the nodes of its lines (filtered), `options` : `shown(card)` whether a card is
 * worth showing without descendant to show, `head(card)` / `extra(card)` its chips and its block
 * before its lines. Returns the nodes of the roots.
 */
AdminView.prototype.tree = function (prefix, cards, lineNodes, options) {
  var self = this;
  var build = function (node) {
    var children = node.children.map(build).filter(Boolean);
    return self.card(prefix + node.card.name, node, lineNodes(node.card), children, options);
  };
  return cardTree(cards).map(build).filter(Boolean);
};

/* A card, foldable : its name, its description, its lines, then its children (`null` : nothing to show). */
AdminView.prototype.card = function (key, node, lines, children, options) {
  var self = this, card = node.card;
  var display = this.displayName(card.name);
  var nameMatches = matches(this.filter, [card.name, display, card.description]);
  if (this.filter && !lines.length && !children.length && !nameMatches) return null;
  if (!this.filter && !children.length && !(options.shown ? options.shown(card) : lines.length)) return null;

  var details = el("details", "admin-card");
  // a card holding the confirmation of a change of status stays open, and so do its ancestors
  var forced = (!!this.confirming && this.confirming.cardKey === key)
    || children.some(function (child) { return child.dataset.forced === "1"; });
  details.open = !!this.expanded[key] || (!!this.filter && (lines.length > 0 || children.length > 0)) || forced;
  if (forced) details.dataset.forced = "1";
  details.addEventListener("toggle", function () {
    if (details.open) self.expanded[key] = true;
    else delete self.expanded[key];
  });
  var summary = el("summary", "admin-card__head");
  summary.appendChild(el("span", "admin-card__name", display));
  var count = plural("cards.lines", card.lines.length + ((card.shared || []).length));
  var below = descendants(node);
  if (below) count += " · " + plural("cards.children", below);
  summary.appendChild(el("span", "admin-card__count", count));
  (options.head ? options.head(card) : []).forEach(function (tag) { summary.appendChild(tag); });
  if (card.description) summary.appendChild(el("span", "admin-card__desc", card.description));
  details.appendChild(summary);

  var extra = options.extra ? options.extra(card) : null;
  if (extra) details.appendChild(extra);
  if (lines.length) {
    var list = el("ul", "admin-lines");
    lines.forEach(function (item) { list.appendChild(item); });
    details.appendChild(list);
  } else if (!children.length) {
    details.appendChild(el("p", "admin-empty admin-card__empty", t(card.lines.length ? "admin.no_line_match" : "admin.no_lines")));
  }
  if (children.length) {
    var box = el("div", "admin-children");
    children.forEach(function (child) { box.appendChild(child); });
    details.appendChild(box);
  }
  return details;
};

/*
 * The status of a line, a choice among private and the layers its card may be shared in, then its
 * confirmation when another one is chosen. `target` : {id, cardKey, status, shareable, card, line}
 * and `key` (a line of a layer, with its `origin`) or `conv` (a line of a conversation), its
 * `gate` (the decision of the gate on it) and `level` (the level of its card) for the warnings.
 */
AdminView.prototype.statusControls = function (item, target) {
  var self = this, meta = item.querySelector(".admin-line__meta");
  if (!meta) { meta = el("div", "admin-line__meta"); item.appendChild(meta); }
  if (target.pointer) { meta.appendChild(chip(t("admin.pointer"))); return; }
  if (target.key && !target.origin) { meta.appendChild(chip(t("admin.seed_or_admin"))); return; }
  if (!target.shareable.length && target.status === PRIVATE) return;

  var busy = !!this.applying, offline = this.options.connection() !== "open";
  var group = el("div", "admin-status");
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", t("admin.line_status"));
  var choices = [PRIVATE].concat(this.layers().map(function (layer) { return layer.name; }));
  choices.forEach(function (to) {
    var current = to === target.status;
    // a line of a conversation goes into a layer only ; a line of a layer into another one, or back (private)
    var allowed = current || (to === PRIVATE ? !!target.key : target.shareable.indexOf(to) !== -1);
    var layer = self.layer(to);
    var button = el("button", "admin-status__opt admin-status__opt--" + (layer ? layer.access : PRIVATE),
      to === PRIVATE ? t("admin.private") : self.layerLabel(to));
    button.type = "button";
    button.setAttribute("aria-pressed", current ? "true" : "false");
    button.disabled = !current && (!allowed || busy || offline);
    if (!allowed) button.title = t("admin.out_of_roots");
    button.addEventListener("click", function () {
      if (current) {
        if (self.confirming && self.confirming.id === target.id) { self.confirming = null; self.changed(); }
        return;
      }
      self.confirming = { id: target.id, to: to, cardKey: target.cardKey };
      self.reason = to === PRIVATE ? t("admin.confirm.default_reason") : "";
      delete self.errors.status;
      self.changed();
    });
    group.appendChild(button);
  });
  meta.insertBefore(group, meta.firstChild);
  if (this.confirming && this.confirming.id === target.id) item.appendChild(this.confirmForm(target, this.confirming.to));
};

/* The texts of the confirmation of a change of status : [text, warnings]. */
AdminView.prototype.confirmTexts = function (target, to) {
  var warnings = [], gate = target.gate || {};
  if (to === PRIVATE) {
    return [t("admin.confirm.retract", { layer: target.status, conv: target.origin }), warnings];
  }
  var layer = this.layer(to) || {};
  var reach = t(layer.access === "open" ? "admin.confirm.reach_open" : "admin.confirm.reach_announced");
  var text = target.key
    ? t("admin.confirm.move", { from: target.status, to: to, reach: reach })
    : t("admin.confirm.share", { to: to, conv: target.conv, reach: reach });

  if (gate.stage === "filter") warnings.push(t("admin.confirm.warn_filter", {
    reason: label("admin.reason", gate.reason, gate.reason) || t("admin.reason.default")
  }));
  else if (gate.stage === "sealed") warnings.push(t("admin.confirm.warn_sealed"));
  else if (gate.status === "pending") warnings.push(t("admin.confirm.warn_pending"));
  else if (gate.status === "unsure") warnings.push(t("admin.confirm.warn_unsure"));
  if (target.level === "private" && gate.stage !== "sealed") warnings.push(t("admin.confirm.warn_private_card"));
  else if (target.level === "announced" && layer.access === "open") warnings.push(t("admin.confirm.warn_announced_card"));
  if (!this.options.llmReady()) warnings.push(t("admin.confirm.warn_loading"));
  return [text, warnings];
};

AdminView.prototype.confirmForm = function (target, to) {
  var self = this, busy = this.applying === target.id;
  var texts = this.confirmTexts(target, to);
  var form = el("form", "admin-confirm" + (to === PRIVATE ? "" : " admin-confirm--share"));
  form.appendChild(el("p", "admin-confirm__text", texts[0]));
  texts[1].forEach(function (warning) { form.appendChild(el("p", "admin-confirm__warn", warning)); });

  var field = el("label", "admin-confirm__label", t("admin.confirm.reason"));
  var input = el("input", "admin-confirm__input");
  input.type = "text";
  input.maxLength = 500;
  input.value = this.reason;
  input.disabled = busy;
  input.addEventListener("input", function () { self.reason = input.value; });
  field.appendChild(input);
  form.appendChild(field);
  if (this.errors.status) form.appendChild(el("p", "admin-confirm__error", errorText(this.errors.status, "admin.errors")));

  var row = el("div", "admin-confirm__row");
  var cancel = el("button", "chip", t("common.cancel"));
  cancel.type = "button";
  cancel.disabled = busy;
  cancel.addEventListener("click", function () { self.confirming = null; self.changed(); });
  var submit = el("button", "chip chip--solid" + (to === PRIVATE ? " chip--danger" : " chip--accent"),
    t(busy ? "admin.confirm.applying" : to === PRIVATE ? "admin.confirm.do_retract"
      : target.key ? "admin.confirm.do_move" : "admin.confirm.do_share"));
  submit.type = "submit";
  submit.disabled = busy || this.options.connection() !== "open";
  row.appendChild(cancel);
  row.appendChild(submit);
  form.appendChild(row);
  form.addEventListener("submit", function (e) {
    e.preventDefault();
    if (!self.applying) self.apply(target, to);
  });
  if (!busy) setTimeout(function () { if (document.contains(input)) input.focus(); }, 0);
  return form;
};

/* The status target of the line `key` of a layer (see `statusControls`). */
AdminView.prototype.sharedTarget = function (key, cardKey) {
  var shared = this.shared[key];
  return {
    id: key, cardKey: cardKey, key: key, status: shared.layer, origin: shared.origin, card: shared.card,
    line: shared.line, shareable: shared.shareable, pointer: shared.pointer
  };
};

// ── Identity ─────────────────────────────────────────────────────────────────────────
AdminView.prototype.identity = function (body) {
  var self = this, spaces = this.spaces;
  var waiting = this.pending("spaces", spaces);
  if (waiting) { body.appendChild(waiting); return; }

  body.appendChild(this.policyNode(spaces));
  if (!spaces.layers.length) {
    body.appendChild(el("p", "admin-empty", t("admin.no_layers")));
    return;
  }
  var shared = this.shared;
  spaces.layers.forEach(function (layer) {
    var section = el("section", "admin-section");
    var head = el("h2", "admin-section__title", layer.name);
    head.appendChild(chip(label("admin.access", layer.access, layer.access), layer.access === "open" ? "ok" : "warn"));
    section.appendChild(head);
    section.appendChild(el("p", "admin-section__meta", t("admin.roots", {
      names: layer.roots.map(function (root) { return self.displayName(root); }).join(", ") || "—"
    })));

    var prefix = "layer/" + layer.name + "/";
    var nodes = self.tree(prefix, layer.cards, function (card) {
      return card.lines.map(function (line) {
        var id = (card.ids || {})[line], key = id ? layer.name + ":" + id[0] : null;
        if (!matches(self.filter, [line, card.name, key])) return null;
        var item = el("li", "admin-line");
        item.appendChild(el("p", "admin-line__text", line));
        var meta = el("div", "admin-line__meta");
        if (key) meta.appendChild(el("code", "admin-key", key + (id[1] > 1 ? " · v" + id[1] : "")));
        var origin = key && shared[key] ? shared[key].origin : null;
        if (origin) meta.appendChild(chip(t("admin.from", { conv: origin })));
        item.appendChild(meta);
        if (key && shared[key]) self.statusControls(item, self.sharedTarget(key, prefix + card.name));
        return item;
      }).filter(Boolean);
    }, { shown: function (card) { return card.lines.length || card.description; } });
    if (nodes.length) nodes.forEach(function (node) { section.appendChild(node); });
    else section.appendChild(el("p", "admin-empty", t(self.filter ? "admin.no_match" : "admin.empty_layer")));
    body.appendChild(section);
  });
};

AdminView.prototype.policyNode = function (spaces) {
  var box = el("div", "admin-summary");
  var publish = spaces.policy && spaces.policy.publish;
  var occupant = (spaces.conversations || []).filter(function (conv) { return conv.occupant; })[0];
  box.appendChild(el("p", null, publish
    ? t("admin.policy.publish", {
      publishers: Array.isArray(publish.publishers) ? publish.publishers.join(", ") : publish.publishers,
      concurrency: t(publish.concurrency === "exclusive" ? "admin.policy.exclusive" : "admin.policy.parallel")
    })
    : t("admin.policy.none")));
  var described = !!(occupant && occupant.description);
  box.appendChild(el("p", null, spaces.occupant
    ? t(described ? "admin.policy.occupied_described" : "admin.policy.occupied", {
      conv: spaces.occupant, description: described ? occupant.description : null
    })
    : t("admin.policy.free")));
  return box;
};

// ── Journal ──────────────────────────────────────────────────────────────────────────
function sourceText(event) {
  var source = event.source || {}, decision = source.decision || {}, facts;
  var previous = decision.previous
    ? t("admin.source.previous", { status: label("admin.status", decision.previous, decision.previous) }) : null;
  if (source.kind === "gate") {
    facts = [t("admin.source.gate", { conv: source.conv })];
    if (source.decision) {
      facts.push(label("admin.stage", decision.stage, decision.stage) || "?",
        decision.answer ? t("admin.source.answer", { answer: decision.answer }) : null, previous);
    }
  } else {
    facts = source.kind === "share" ? [t("admin.source.share", { conv: source.conv }), previous]
      : [t(source.kind === "retract" ? "admin.source.retract" : "admin.source.admin")];
    if (event.reason) facts.push(t("common.quoted", { text: event.reason }));
  }
  return facts.filter(Boolean).join(" · ");
}

AdminView.prototype.journalTab = function (body) {
  var self = this, journal = this.journal;
  var waiting = this.pending("journal", journal);
  if (waiting) { body.appendChild(waiting); return; }
  if (!journal.events.length) {
    body.appendChild(el("p", "admin-empty", t("admin.journal_empty")));
    return;
  }

  var shared = this.shared, day = null, list = null, count = 0;
  journal.events.slice().reverse().forEach(function (event, index) {
    var source = event.source || {};
    if (!matches(self.filter, [event.before, event.after, event.card, event.key, source.conv, event.reason])) return;
    var date = timeText(event.t, DAY);
    if (date !== day) {
      day = date;
      body.appendChild(el("h2", "admin-day", date));
      list = el("ul", "admin-events");
      body.appendChild(list);
    }
    count++;
    var item = el("li", "admin-event admin-event--" + event.op);
    var head = el("div", "admin-event__head");
    head.appendChild(el("span", "admin-event__time", timeText(event.t, TIME)));
    head.appendChild(chip(label("admin.op", event.op, event.op), event.op === "remove" ? "danger" : event.op === "add" ? "ok" : "warn"));
    head.appendChild(el("span", "admin-event__where", event.layer + " · " + self.displayName(event.card)));
    item.appendChild(head);
    if (event.op === "replace") item.appendChild(el("p", "admin-line__text admin-line__text--before", event.before));
    item.appendChild(el("p", "admin-line__text" + (event.op === "remove" ? " admin-line__text--before" : ""),
      event.after !== null && event.after !== undefined ? event.after : event.before));
    var meta = el("div", "admin-line__meta");
    meta.appendChild(el("code", "admin-key", event.key));
    meta.appendChild(el("span", "admin-event__source", sourceText(event)));
    item.appendChild(meta);
    // a line still shared can change of status from its change
    if (event.op !== "remove" && shared[event.key] && shared[event.key].line === event.after) {
      var target = self.sharedTarget(event.key, null);
      target.id = "journal/" + index + "/" + event.key;
      self.statusControls(item, target);
    }
    list.appendChild(item);
  });
  if (!count) body.appendChild(el("p", "admin-empty", t("admin.no_match")));

  if (journal.total > journal.events.length) {
    var more = el("button", "chip admin-more", t("admin.older", { shown: journal.events.length, total: journal.total }));
    more.type = "button";
    more.disabled = !!this.loading.journal;
    more.addEventListener("click", function () { self.moreJournal(); });
    body.appendChild(more);
  }
};

// ── Conversations ────────────────────────────────────────────────────────────────────
function countsText(counts) {
  var text = plural("cards.cards", counts.cards) + " · " + plural("cards.lines", counts.lines);
  if (counts.hidden) text += " · " + plural("admin.hidden", counts.hidden);
  return text;
}

function statusChip(status) {
  var kind = status === "private" || status === "retracted" ? null : status === "pending" || status === "unsure" ? "warn" : "ok";
  return chip(label("admin.status", status, t("admin.status_decided", { status: status })), kind);
}

/* What the gate decided on a line of a conversation : its status, its stage, the reason of a cap. */
function gateText(status) {
  var stage = label("admin.stage", status.stage, "");
  if (status.stage !== "filter" || !status.reason) return stage;
  return t("admin.stage_reason", { stage: stage, reason: label("admin.reason", status.reason, status.reason) });
}

/* The participants of a conversation : their known name (the `names` table of the bot), else their id. */
function participantsText(conv) {
  var names = conv.names || {};
  return t("cards.participants", { names: conv.participants.map(function (id) {
    return names[id] ? names[id] + " (" + id + ")" : id;
  }).join(", ") });
}

AdminView.prototype.conversations = function (body) {
  if (this.openConv) return this.conversationDetail(body);
  var self = this, spaces = this.spaces;
  var waiting = this.pending("spaces", spaces);
  if (waiting) { body.appendChild(waiting); return; }
  if (!spaces.conversations.length) {
    body.appendChild(el("p", "admin-empty", t("admin.no_conversations")));
    return;
  }

  // the conversation holding the agent first, then by name
  var convs = spaces.conversations.slice().sort(function (a, b) {
    return (b.occupant ? 1 : 0) - (a.occupant ? 1 : 0) || COLLATOR.compare(a.name || a.id, b.name || b.id);
  });
  var list = el("ul", "admin-convs"), count = 0;
  convs.forEach(function (conv) {
    var names = Object.keys(conv.names || {}).map(function (id) { return conv.names[id]; });
    if (!matches(self.filter, [conv.id, conv.name, conv.description].concat(conv.participants, names))) return;
    count++;
    var item = el("li");
    var button = el("button", "admin-conv");
    button.type = "button";
    var head = el("span", "admin-conv__head");
    head.appendChild(el("span", "admin-conv__id", conv.name || conv.id));
    head.appendChild(chip(label("admin.kind", conv.kind, "—")));
    if (conv.occupant) head.appendChild(chip(t("admin.holds_agent"), "warn"));
    button.appendChild(head);
    if (conv.name) button.appendChild(el("span", "admin-conv__meta", conv.id));
    if (conv.description) button.appendChild(el("span", "admin-conv__desc", conv.description));
    if (conv.participants.length) button.appendChild(el("span", "admin-conv__meta", participantsText(conv)));
    button.appendChild(el("span", "admin-conv__meta", countsText(conv.counts)));
    var gate = conv.counts.gate || {};
    if (Object.keys(gate).length) {
      var statuses = el("span", "admin-conv__tags");
      Object.keys(gate).forEach(function (status) {
        var tag = statusChip(status);
        tag.textContent += " · " + gate[status];
        statuses.appendChild(tag);
      });
      button.appendChild(statuses);
    }
    button.addEventListener("click", function () { self.openConversation(conv.id); });
    item.appendChild(button);
    list.appendChild(item);
  });
  body.appendChild(list);
  if (!count) body.appendChild(el("p", "admin-empty", t("admin.no_match")));
};

AdminView.prototype.conversationDetail = function (body) {
  var self = this, conv = this.conversation, id = this.openConv;
  var back = el("button", "chip admin-back");
  back.type = "button";
  back.innerHTML = BACK_ICON;         // a constant icon, never content
  back.appendChild(el("span", null, t("admin.tab_conversations")));
  back.addEventListener("click", function () { self.closeConversation(); });
  body.appendChild(back);

  var waiting = this.pending("conversation", conv && conv.id === id ? conv : null, function () { self.openConversation(id); });
  if (waiting) { body.appendChild(waiting); return; }

  var head = el("div", "admin-summary");
  var title = el("h2", "admin-section__title", conv.name || conv.id);
  title.appendChild(chip(label("admin.kind", conv.kind, "—")));
  head.appendChild(title);
  if (conv.name) head.appendChild(el("p", null, conv.id));
  if (conv.description) head.appendChild(el("p", null, conv.description));
  if (conv.participants.length) head.appendChild(el("p", null, participantsText(conv)));
  head.appendChild(el("p", null, conv.agenda
    ? plural("admin.conversation_summary_agenda", conv.agenda) : t("admin.conversation_summary")));
  body.appendChild(head);

  var prefix = "conv/" + conv.id + "/";
  var nodes = this.tree(prefix, conv.cards, function (card) {
    return self.conversationLines(conv, card, prefix + card.name);
  }, {
    shown: function (card) { return card.lines.length || (card.shared || []).length || Object.keys(card.overrides || {}).length; },
    head: function (card) {
      var tags = [];
      if (!(card.shareable || []).length) return tags;
      var level = label("admin.level", card.level);
      if (level) tags.push(chip(level, card.level === "private" ? "danger" : card.level === "open" ? "ok" : "warn"));
      return tags;
    },
    extra: function (card) { return self.overridesNode(card); }
  });
  if (nodes.length) nodes.forEach(function (node) { body.appendChild(node); });
  else body.appendChild(el("p", "admin-empty", t(this.filter ? "admin.no_match" : "admin.no_cards")));
};

/* The lines of a card of a conversation : its private lines (their decision at the gate), then those it shared. */
AdminView.prototype.conversationLines = function (conv, card, cardKey) {
  var self = this, pointers = card.pointers || [], items = [];
  card.lines.forEach(function (line) {
    if (!matches(self.filter, [line, card.name])) return;
    var item = el("li", "admin-line");
    item.appendChild(el("p", "admin-line__text", line));
    var meta = el("div", "admin-line__meta");
    var status = (card.gate || {})[line];
    if (status) {
      if (status.status !== PRIVATE) meta.appendChild(statusChip(status.status));
      var text = gateText(status);
      if (text) meta.appendChild(el("span", "admin-event__source", status.status === PRIVATE
        ? t("admin.private_by_gate", { reason: text }) : text));
    }
    item.appendChild(meta);
    self.statusControls(item, {
      id: "own/" + conv.id + "/" + card.name + "\u0001" + line, cardKey: cardKey, conv: conv.id, card: card.name, line: line,
      status: PRIVATE, shareable: card.shareable || [], pointer: pointers.indexOf(line) !== -1, gate: status, level: card.level
    });
    items.push(item);
  });
  (card.shared || []).forEach(function (shared) {
    if (!matches(self.filter, [shared.line, card.name, shared.key])) return;
    var item = el("li", "admin-line admin-line--shared");
    item.appendChild(el("p", "admin-line__text", shared.line));
    var meta = el("div", "admin-line__meta");
    meta.appendChild(el("code", "admin-key", shared.key + (shared.version > 1 ? " · v" + shared.version : "")));
    item.appendChild(meta);
    self.statusControls(item, {
      id: shared.key, cardKey: cardKey, key: shared.key, status: shared.layer, origin: conv.id, card: card.name,
      line: shared.line, shareable: card.shareable || [], pointer: shared.pointer, level: card.level
    });
    items.push(item);
  });
  return items;
};

/* The corrections of a card of a conversation on the shared lines : a line hidden here, an announced one shown. */
AdminView.prototype.overridesNode = function (card) {
  var keys = Object.keys(card.overrides || {});
  if (!keys.length) return null;
  var box = el("div", "admin-overrides");
  keys.forEach(function (key) {
    var value = card.overrides[key];
    box.appendChild(chip(t(value[0] === "hide" ? "admin.hidden_here" : "admin.shown_here", { key: key }), value[0] === "hide" ? "danger" : null));
  });
  return box;
};
