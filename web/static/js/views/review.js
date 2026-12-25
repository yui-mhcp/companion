/*
 * The review of the delivery of a workshop : a full-screen panel over the app, where one who approves
 * it reads what its tool shows (its `preview`, a title and blocks : views/blocks.js, the differences of
 * its work under a tab of their own) and edits the texts the tool offers (e.g. the `SKILL.md` of a
 * skill, the text of a post), then decides : approve the delivery, or ask for changes. Their edits and the version of what they
 * read go with their decision (the bot refuses it when the work changed since : the review is read
 * again, their edits kept).
 *
 * Generic : nothing here knows a tool. The review is read from the bot when the panel opens (the
 * `review` action of an `inner` request), again on demand : it lives in this view only, never in the
 * state of the client nor its mirror. The edits not sent yet are kept per workshop while the page
 * lives (a panel closed by mistake loses nothing), forgotten once a decision is taken.
 */
import { el } from "../dom.js";
import { errorText } from "../errors.js";
import { plural, t } from "../i18n.js";
import { renderBlocks } from "./blocks.js";
import { activityText, innerTitle, statusKind, statusLabel } from "./inner.js";

// the edits not sent yet : workshop key -> {key : text}
var drafts = {};

/*
 * root : the panel ; parts : {body, foot, close, refresh, status, title} ; options :
 *   - inner(key)                   : the state of the workshop `key` (state.innerConversations), null when unknown
 *   - request(inner)               : a Promise of {review} (rejected with {code})
 *   - decide(inner, action, params): a Promise of the decision `action` with {reason?, edits?, reviewed} (rejected
 *                                    with {code, detail})
 *   - connected()                  : whether the socket is open
 *   - onImage(src)                 : an image to enlarge
 *   - onOpen(), onClose()          : the panel was opened / closed (the history, the rest of the app)
 */
export function ReviewView(root, parts, options) {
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

ReviewView.prototype.reset = function () {
  this.key = null;
  this.data = null;
  this.loading = false;
  this.sending = false;
  this.error = null;
  this.notice = null;
  this.tab = null;
  this.reason = "";
  this.version = 0;
  this.sig = null;
  this.live = null;
  this.fields = {};
};

ReviewView.prototype.isOpen = function () { return !this.root.hidden; };

/* The key of the workshop under review (null : none). */
ReviewView.prototype.inner = function () { return this.key; };

/* Open the review of the workshop `key`. */
ReviewView.prototype.open = function (key) {
  if (this.isOpen()) {
    if (this.key === key) return;
    this.close();
  }
  this.reset();
  this.key = key;
  this.root.hidden = false;
  this.options.onOpen();
  this.parts.close.focus();
  this.load();
};

ReviewView.prototype.close = function () {
  if (!this.isOpen()) return;
  this.root.hidden = true;
  this.reset();
};

ReviewView.prototype.changed = function () {
  this.version++;
  this.render();
};

/* Read the review again (its edits kept : a text changed since is told). */
ReviewView.prototype.load = function (notice) {
  var self = this, key = this.key, inner = this.options.inner(key);
  if (!key || !inner || this.loading) return;
  var before = this.data ? this.data.version : null;
  this.loading = true;
  this.error = null;
  this.notice = notice || null;
  this.changed();
  this.options.request(inner).then(function (data) {
    if (self.key !== key) return;
    self.data = (data && data.review) || null;
    if (self.data && before && self.data.version !== before && Object.keys(self.edits()).length && !notice) {
      self.notice = t("review.changed");
    }
    if (!self.tab) self.tab = self.data && self.data.editable && self.data.editable.length ? "edit" : "diff";
  }).catch(function (err) {
    if (self.key !== key) return;
    self.error = errorText(err && err.code, "review.errors");
  }).then(function () {
    if (self.key !== key) return;
    self.loading = false;
    self.changed();
  });
};

/* The texts the user edited ({key : text}) : those differing from the review. */
ReviewView.prototype.edits = function () {
  var kept = drafts[this.key] || {}, out = {};
  ((this.data && this.data.editable) || []).forEach(function (field) {
    if (kept[field.key] !== undefined && kept[field.key] !== field.text) out[field.key] = kept[field.key];
  });
  return out;
};

/* Take the decision `action` (`approve_close`, `refuse_close`) with the edits and the version read. */
ReviewView.prototype.decide = function (action) {
  var self = this, key = this.key, inner = this.options.inner(key);
  if (!inner || !this.data || this.sending) return;
  var params = { reviewed: this.data.version };
  var edits = this.edits();
  if (Object.keys(edits).length) params.edits = edits;
  if (this.reason.trim()) params.reason = this.reason.trim();
  this.sending = true;
  this.error = null;
  this.renderLive();
  this.options.decide(inner, action, params).then(function () {
    if (self.key !== key) return;
    delete drafts[key];
    self.sending = false;
    self.options.onClose();
  }).catch(function (err) {
    if (self.key !== key) return;
    self.sending = false;
    var code = err && err.code;
    if (code === "inner_stale") return self.load(t("review.stale"));
    self.error = errorText(code, "review.errors") + (code === "inner_edits" && err.detail ? " " + err.detail : "");
    self.changed();
  });
};

ReviewView.prototype.render = function () {
  if (!this.isOpen()) { this.sig = null; return; }
  var inner = this.options.inner(this.key), connected = this.options.connected();
  var sig = [this.version, connected, inner ? inner.name : "", inner ? inner.status : ""].join("\u0001");
  if (sig !== this.sig) {
    this.sig = sig;
    this.build(inner, connected);
  }
  this.renderLive();
};

/* The whole panel (its texts kept as the user typed them). */
ReviewView.prototype.build = function (inner, connected) {
  var self = this, data = this.data;
  this.parts.title.textContent = inner ? t("review.title_of", { title: innerTitle(inner) }) : t("review.title");
  this.parts.status.textContent = this.loading ? t("common.reading") : "";
  this.parts.refresh.disabled = !connected || this.loading;

  var body = this.parts.body, top = body.scrollTop;
  body.textContent = "";
  this.fields = {};
  var column = el("div", "review");
  if (!connected && !data) {
    column.appendChild(el("p", "admin-empty", t("review.offline")));
  } else if (!data && this.error) {
    column.appendChild(el("p", "admin-note admin-note--error", this.error));
  } else if (!data && !this.loading) {
    column.appendChild(el("p", "admin-empty", t("review.empty")));
  } else if (data) {
    column.appendChild(this.head(inner, data));
    if (this.notice) column.appendChild(el("p", "admin-note", this.notice));
    this.activity = el("p", "review__activity");
    this.activity.setAttribute("aria-live", "polite");
    column.appendChild(this.activity);
    var tabs = this.tabs(data);
    if (tabs) column.appendChild(tabs);
    column.appendChild(this.tab === "edit" ? this.editor(data) : this.changes(data));
  }
  body.appendChild(column);
  body.scrollTop = top;
  this.foot(inner, data);
};

/* Its title, its workshop and status, what its tool shows besides its differences. */
ReviewView.prototype.head = function (inner, data) {
  var head = el("div", "review__head");
  head.appendChild(el("h2", "review__title", (data.preview || {}).title || t("review.delivery")));
  if (inner) {
    var meta = el("div", "review__meta");
    meta.appendChild(el("span", null, innerTitle(inner)));
    meta.appendChild(el("span", "tag" + (statusKind(inner.status) ? " tag--" + statusKind(inner.status) : ""), statusLabel(inner.status)));
    head.appendChild(meta);
  }
  if (data.error) head.appendChild(el("p", "admin-note admin-note--error", "⚠ " + data.error));
  renderBlocks(head, blocksOf(data, false), { onImage: this.options.onImage });
  return head;
};

/* The differences of the work. */
ReviewView.prototype.changes = function (data) {
  var box = el("div", "review__changes");
  renderBlocks(box, blocksOf(data, true), { onImage: this.options.onImage });
  return box;
};

/* The tabs : the texts to edit (when the tool offers some), the changes (`null` : a single view, without tab). */
ReviewView.prototype.tabs = function (data) {
  var self = this, editable = (data.editable || []).length;
  var tabs = el("div", "admin__tabs review__tabs");
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", t("review.tabs"));
  // without a difference to show (e.g. a post), its texts only
  var entries = (editable ? [["edit", t("review.tab_edit")]] : []).concat(blocksOf(data, true).length ? [["diff", t("review.tab_diff")]] : []);
  // a single view needs no tab
  if (entries.length < 2) return null;
  entries.forEach(function (entry) {
    var tab = el("button", "admin__tab", entry[1]);
    tab.type = "button";
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-selected", self.tab === entry[0] ? "true" : "false");
    tab.addEventListener("click", function () {
      if (self.tab === entry[0]) return;
      self.tab = entry[0];
      self.changed();
    });
    tabs.appendChild(tab);
  });
  return tabs;
};

/* The texts to edit : each with its label, what changed, its way back to the original, its length — a choice (`format`
   "choice", e.g. an image joined or removed) as one button per value. */
ReviewView.prototype.editor = function (data) {
  var self = this, box = el("div", "review__fields");
  var kept = drafts[this.key] = drafts[this.key] || {};
  (data.editable || []).forEach(function (field) {
    var node = el("div", "review-field");
    var head = el("div", "review-field__head");
    var label = el("label", "review-field__label", field.label);
    var id = "review-field-" + field.key.replace(/[^A-Za-z0-9_-]/g, "_");
    label.htmlFor = id;
    head.appendChild(label);
    var mark = el("span", "tag tag--warn", t("review.edited"));
    head.appendChild(mark);
    var restore = el("button", "chip review-field__restore", t("review.restore"));
    restore.type = "button";
    head.appendChild(restore);
    node.appendChild(head);

    // a choice among a few values (e.g. an image joined or removed) : one button per value
    if (field.format === "choice") {
      var group = el("div", "review-field__choices");
      group.id = id;
      group.setAttribute("role", "radiogroup");
      group.setAttribute("aria-label", field.label);
      var buttons = (field.choices || []).map(function (choice) {
        var button = el("button", "chip review-field__choice", choice.label);
        button.type = "button";
        button.setAttribute("role", "radio");
        button.dataset.value = choice.value;
        button.addEventListener("click", function () { pick(choice.value); });
        group.appendChild(button);
        return button;
      });
      node.appendChild(group);
      var pick = function (value) {
        if (value === field.text) delete kept[field.key];
        else kept[field.key] = value;
        var current = kept[field.key] !== undefined ? kept[field.key] : field.text;
        buttons.forEach(function (button) {
          button.setAttribute("aria-checked", button.dataset.value === current ? "true" : "false");
        });
        var edited = kept[field.key] !== undefined;
        mark.hidden = !edited;
        restore.hidden = !edited;
        self.renderLive();
      };
      restore.addEventListener("click", function () { pick(field.text); });
      pick(kept[field.key] !== undefined ? kept[field.key] : field.text);
      self.fields[field.key] = group;
      box.appendChild(node);
      return;
    }

    var input = el("textarea", "review-field__input");
    input.id = id;
    input.spellcheck = field.format !== "markdown";
    input.value = kept[field.key] !== undefined ? kept[field.key] : field.text;
    input.rows = Math.min(28, Math.max(8, input.value.split("\n").length + 1));
    if (field.max_length) input.maxLength = field.max_length;
    if (field.format === "markdown") input.classList.add("review-field__input--code");
    node.appendChild(input);
    var counter = el("p", "review-field__count");
    node.appendChild(counter);

    var sync = function () {
      if (input.value === field.text) delete kept[field.key];
      else kept[field.key] = input.value;
      var edited = kept[field.key] !== undefined;
      mark.hidden = !edited;
      restore.hidden = !edited;
      counter.textContent = field.max_length ? input.value.length + " / " + field.max_length : "";
      counter.hidden = !field.max_length;
      self.renderLive();
    };
    input.addEventListener("input", sync);
    restore.addEventListener("click", function () { input.value = field.text; sync(); input.focus(); });
    sync();
    self.fields[field.key] = input;
    box.appendChild(node);
  });
  return box;
};

/* The foot : a word for the assistant, then the decisions (asking for changes once the delivery is proposed). */
ReviewView.prototype.foot = function (inner, data) {
  var self = this, foot = this.parts.foot;
  foot.textContent = "";
  foot.hidden = !data || !inner;
  if (foot.hidden) return;
  var row = el("div", "review__foot-row");
  var reason = el("textarea", "sheet__input review__reason");
  reason.rows = 1;
  reason.maxLength = 500;
  reason.placeholder = t("review.reason_hint");
  reason.setAttribute("aria-label", t("review.reason"));
  reason.value = this.reason;
  reason.addEventListener("input", function () { self.reason = reason.value; });
  row.appendChild(reason);
  foot.appendChild(row);

  var actions = el("div", "review__actions");
  this.summary = el("span", "review__summary");
  actions.appendChild(this.summary);
  this.refuse = null;
  if (inner.status === "pending_validation") {
    this.refuse = el("button", "chip", t("inner.action.changes"));
    this.refuse.type = "button";
    this.refuse.addEventListener("click", function () { self.decide("refuse_close"); });
    actions.appendChild(this.refuse);
  }
  this.approve = el("button", "chip chip--accent chip--solid", t(inner.status === "open" ? "inner.action.approve_now" : "inner.action.approve"));
  this.approve.type = "button";
  this.approve.addEventListener("click", function () { self.decide("approve_close"); });
  actions.appendChild(this.approve);
  foot.appendChild(actions);
  if (this.error) {
    var error = el("p", "admin-note admin-note--error review__error", this.error);
    error.setAttribute("role", "alert");
    foot.appendChild(error);
  }
};

/* What changes while the user types or an agent works : the summary of the edits, the decisions, the activity. */
ReviewView.prototype.renderLive = function () {
  if (!this.isOpen()) return;
  var inner = this.options.inner(this.key), connected = this.options.connected();
  // an agent at work : its work may still change, the delivery waits for it (the bot checks it again)
  var working = inner ? activityText(inner) : null;
  var busy = !!working;
  if (this.activity) {
    this.activity.textContent = working ? t("review.busy", { activity: working }) : "";
    this.activity.hidden = !working;
  }
  var count = Object.keys(this.edits()).length;
  if (this.summary) this.summary.textContent = count ? plural("review.edits", count) : "";
  var blocked = !connected || this.sending || this.loading || !this.data;
  if (this.approve) {
    this.approve.disabled = blocked || busy;
    this.approve.textContent = t(this.sending ? "common.sending"
      : inner && inner.status === "open" ? "inner.action.approve_now" : "inner.action.approve");
  }
  if (this.refuse) this.refuse.disabled = blocked || (busy && count > 0);
};

/* The blocks of the preview of a review : its differences (`diffs`), else the others. */
function blocksOf(data, diffs) {
  return ((data.preview || {}).blocks || []).filter(function (block) { return (block.type === "diff") === diffs; });
}
