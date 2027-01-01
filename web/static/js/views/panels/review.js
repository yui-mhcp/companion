/*
 * The review of the delivery of a workshop : one who approves it reads what its tool shows (its `preview`, a title and
 * blocks : views/blocks.js, the differences of its work under a tab of their own) and edits the texts the tool offers
 * (e.g. the `SKILL.md` of a skill, the text of a post), then decides : approve the delivery, or ask for changes. Their
 * edits and the version of what they read go with their decision (the bot refuses it when the work changed since : the
 * review is read again, their edits kept).
 *
 * Generic : nothing here knows a tool. The review is read from the bot (the `review` action of an `inner` request). The
 * edits not sent yet are kept per workshop while the page lives (a panel closed by mistake loses nothing), forgotten once
 * a decision is taken.
 */
import { button, el, nest, plainButton, tag } from "../../core/dom.js";
import { errorText } from "../../core/errors.js";
import { plural, t } from "../../core/i18n.js";
import { isActive } from "../../state/inner.js";
import { renderBlocks } from "../blocks.js";
import { activityText, innerTitle, statusTag } from "../inner.js";
import { Panel, empty, note } from "./panel.js";

const MAX_REASON = 500;   // `MAX_REASON_LENGTH` of the protocol

// the edits not sent yet : workshop key -> {key : text}
const drafts = {};

/* The blocks of the preview of a review : its differences (`diffs`), else the others. */
function blocksOf(data, diffs) {
  return ((data.preview || {}).blocks || []).filter((block) => (block.type === "diff") === diffs);
}

export class ReviewPanel extends Panel {
  /*
   * options (besides those of a panel) :
   *   - inner(key)                    : the state of the workshop `key`, null when unknown
   *   - request(inner)                : a Promise of {review} (rejected with {code})
   *   - decide(inner, action, params) : a Promise of the decision `action` with {reason?, edits?, reviewed} (rejected
   *                                     with {code, detail})
   *   - connected()                   : whether the socket is open
   *   - onImage(src)                  : an image to enlarge
   */
  constructor(options) {
    super("review", {
      hash: "#review", title: t("review.title"), closeLabel: t("review.close"), refreshLabel: t("review.refresh"),
      className: "review-panel", ...options
    });
    this.foot = el("footer", "review__foot");
    this.foot.id = "review-foot";
    this.foot.hidden = true;
    this.root.appendChild(this.foot);
  }

  reset() {
    this.key = null;
    this.data = null;
    this.loading = false;
    this.sending = false;
    this.error = null;
    this.notice = null;
    this.tab = null;
    this.reason = "";
    // the nodes updated in place by `renderLive`
    this.activity = this.summary = this.approve = this.refuse = null;
  }

  /* Open the review of the workshop `key`. */
  show(key) {
    if (this.key !== key) this.close();
    this.open(() => { this.key = key; });
  }

  /* Read the review again (its edits kept : a text changed since is told). */
  load(notice) {
    const key = this.key, inner = this.options.inner(key);
    if (!key || !inner || this.loading) return;
    const before = this.data ? this.data.version : null;
    this.loading = true;
    this.error = null;
    this.notice = notice || null;
    this.changed();
    this.options.request(inner).then((data) => {
      if (this.key !== key) return;
      this.data = (data && data.review) || null;
      if (this.data && before && this.data.version !== before && this.countEdits() && !notice) this.notice = t("review.changed");
      if (!this.tab) this.tab = this.data && (this.data.editable || []).length ? "edit" : "diff";
    }).catch((err) => {
      if (this.key === key) this.error = errorText(err && err.code, "review.errors");
    }).then(() => {
      if (this.key !== key) return;
      this.loading = false;
      this.changed();
    });
  }

  /* The texts the user edited ({key : text}) : those differing from the review. */
  edits() {
    const kept = drafts[this.key] || {}, out = {};
    ((this.data && this.data.editable) || []).forEach(({ key, text }) => {
      if (kept[key] !== undefined && kept[key] !== text) out[key] = kept[key];
    });
    return out;
  }

  countEdits() { return Object.keys(this.edits()).length; }

  /* Take the decision `action` (`approve_close`, `refuse_close`) with the edits and the version read. */
  decide(action) {
    const key = this.key, inner = this.options.inner(key);
    if (!inner || !this.data || this.sending) return;
    const params = { reviewed: this.data.version };
    if (this.countEdits()) params.edits = this.edits();
    if (this.reason.trim()) params.reason = this.reason.trim();
    this.sending = true;
    this.error = null;
    this.renderLive();
    this.options.decide(inner, action, params).then(() => {
      if (this.key !== key) return;
      delete drafts[key];
      this.sending = false;
      this.leave();
    }).catch((err) => {
      if (this.key !== key) return;
      this.sending = false;
      const code = err && err.code;
      if (code === "inner_stale") return this.load(t("review.stale"));
      this.error = errorText(code, "review.errors") + (code === "inner_edits" && err.detail ? " " + err.detail : "");
      this.changed();
    });
  }

  signature() {
    const inner = this.options.inner(this.key);
    return [this.options.connected(), inner && inner.name, inner && inner.status];
  }

  /* The app rendered : the delivery of a workshop which is over is not reviewed anymore. */
  render() {
    if (this.isOpen() && !isActive(this.options.inner(this.key))) this.close();
    super.render();
    if (this.isOpen()) this.renderLive();
  }

  build(body) {
    const data = this.data, inner = this.options.inner(this.key), connected = this.options.connected();
    this.title.textContent = t("review.title_of", { title: innerTitle(inner) });
    this.status.textContent = this.loading ? t("common.reading") : "";
    this.refreshButton.disabled = !connected || this.loading;
    this.foot.hidden = !data;
    this.foot.textContent = "";

    const column = el("div", "review");
    body.appendChild(column);
    if (!data) {
      if (!connected) column.appendChild(empty(t("review.offline")));
      else if (this.error) column.appendChild(note(this.error, "error"));
      else if (!this.loading) column.appendChild(empty(t("review.empty")));
      return;
    }
    this.activity = el("p", "review__activity");
    this.activity.setAttribute("aria-live", "polite");
    column.append(...[
      this.headNode(inner, data),
      this.notice && note(this.notice),
      this.activity,
      this.tabsNode(data),
      this.tab === "edit" ? this.editorNode(data) : this.changesNode(data)
    ].filter(Boolean));
    this.buildFoot(inner);
  }

  /* Its title, its workshop and status, what its tool shows besides its differences. */
  headNode(inner, data) {
    const head = nest("div", "review__head", [
      el("h2", "review__title", (data.preview || {}).title || t("review.delivery")),
      nest("div", "review__meta", [el("span", null, innerTitle(inner)), statusTag(inner.status)]),
      data.error && note("⚠ " + data.error, "error")
    ]);
    renderBlocks(head, blocksOf(data, false), { onImage: this.options.onImage });
    return head;
  }

  /* The differences of the work. */
  changesNode(data) {
    const box = el("div", "review__changes");
    renderBlocks(box, blocksOf(data, true), { onImage: this.options.onImage });
    return box;
  }

  /* The tabs : the texts to edit (when the tool offers some), the changes ; null for a single view. */
  tabsNode(data) {
    if (!(data.editable || []).length || !blocksOf(data, true).length) return null;
    const tabs = nest("div", "panel__tabs review__tabs", [["edit", t("review.tab_edit")], ["diff", t("review.tab_diff")]]
      .map(([name, text]) => {
        const tab = plainButton(text, "panel__tab", () => {
          if (this.tab === name) return;
          this.tab = name;
          this.changed();
        });
        tab.setAttribute("role", "tab");
        tab.setAttribute("aria-selected", this.tab === name ? "true" : "false");
        return tab;
      }));
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", t("review.tabs"));
    return tabs;
  }

  editorNode(data) {
    drafts[this.key] = drafts[this.key] || {};
    return nest("div", "review__fields", (data.editable || []).map((field) => this.fieldNode(field)));
  }

  /* A text to edit : its label, whether it was edited, its way back to the original, its input. */
  fieldNode(field) {
    const kept = drafts[this.key], id = "review-field-" + field.key.replace(/[^A-Za-z0-9_-]/g, "_");
    const label = el("label", "review-field__label", field.label), mark = tag(t("review.edited"), "warn");
    label.htmlFor = id;
    // the value `value` is the one of the field now
    const keep = (value) => {
      if (value === field.text) delete kept[field.key];
      else kept[field.key] = value;
      mark.hidden = restore.hidden = kept[field.key] === undefined;
      this.renderLive();
    };
    const input = field.format === "choice" ? choiceInput(field, id, keep) : longInput(field, id, keep);
    const restore = button(t("review.restore"), "review-field__restore", () => { input.set(field.text, true); });
    input.set(kept[field.key] !== undefined ? kept[field.key] : field.text);
    return nest("div", "review-field", [nest("div", "review-field__head", [label, mark, restore]), ...input.nodes]);
  }

  /* The foot : a word for the assistant, then the decisions (asking for changes once the delivery is proposed). */
  buildFoot(inner) {
    const reason = el("textarea", "sheet__input review__reason");
    reason.name = "review-reason";
    reason.rows = 1;
    reason.maxLength = MAX_REASON;
    reason.placeholder = t("review.reason_hint");
    reason.setAttribute("aria-label", t("review.reason"));
    reason.value = this.reason;
    reason.addEventListener("input", () => { this.reason = reason.value; });

    this.summary = el("span", "review__summary");
    this.refuse = inner.status === "pending_validation"
      ? button(t("inner.action.changes"), null, () => { this.decide("refuse_close"); }) : null;
    this.approve = button(null, "chip--accent chip--solid", () => { this.decide("approve_close"); });
    this.foot.append(
      nest("div", "review__foot-row", [reason]),
      nest("div", "review__actions", [this.summary, this.refuse, this.approve])
    );
    if (this.error) {
      const error = note(this.error, "error");
      error.classList.add("review__error");
      error.setAttribute("role", "alert");
      this.foot.appendChild(error);
    }
  }

  /* What changes while the user types or an agent works : the summary of the edits, the decisions, the activity. */
  renderLive() {
    if (!this.approve) return;
    const inner = this.options.inner(this.key), count = this.countEdits();
    // an agent at work : its work may still change, the delivery waits for it (the bot checks it again)
    const working = activityText(inner);
    this.activity.textContent = working ? t("review.busy", { activity: working }) : "";
    this.activity.hidden = !working;
    this.summary.textContent = count ? plural("review.edits", count) : "";
    const blocked = !this.options.connected() || this.sending || this.loading;
    this.approve.disabled = blocked || !!working;
    this.approve.textContent = t(this.sending ? "common.sending"
      : inner.status === "open" ? "inner.action.approve_now" : "inner.action.approve");
    if (this.refuse) this.refuse.disabled = blocked || (!!working && count > 0);
  }
}

/* The input of a choice among a few values (e.g. an image joined or removed), one button per value : {nodes, set(value)}. */
function choiceInput(field, id, onChange) {
  const set = (value) => {
    buttons.forEach((node) => { node.setAttribute("aria-checked", node.dataset.value === value ? "true" : "false"); });
    onChange(value);
  };
  const buttons = (field.choices || []).map((choice) => {
    const node = button(choice.label, "review-field__choice", () => { set(choice.value); });
    node.setAttribute("role", "radio");
    node.dataset.value = choice.value;
    return node;
  });
  const group = nest("div", "review-field__choices", buttons);
  group.id = id;
  group.setAttribute("role", "radiogroup");
  group.setAttribute("aria-label", field.label);
  return { nodes: [group], set };
}

/* The input of a text, with its length when it is bounded : {nodes, set(value, focus)}. */
function longInput(field, id, onChange) {
  const markdown = field.format === "markdown";
  const input = el("textarea", "review-field__input" + (markdown ? " review-field__input--code" : ""));
  const counter = el("p", "review-field__count");
  input.id = input.name = id;
  input.spellcheck = !markdown;
  if (field.max_length) input.maxLength = field.max_length;
  counter.hidden = !field.max_length;
  const sync = () => {
    counter.textContent = field.max_length ? input.value.length + " / " + field.max_length : "";
    onChange(input.value);
  };
  input.addEventListener("input", sync);
  return { nodes: [input, counter], set: (value, focus) => {
    input.value = value;
    if (!focus) input.rows = Math.min(28, Math.max(8, value.split("\n").length + 1));
    sync();
    if (focus) input.focus();
  } };
}
