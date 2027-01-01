/*
 * The status of the lines of the memory : private (in its conversation), or shared in one of the layers. A change is
 * always confirmed, with what the gate had decided (the filter, the level of the card) : the admin decides, the gate never
 * asks again.
 *
 * A target : {id, cardKey, status, shareable, card, line} and `key` (a line of a layer, with its `origin`) or `conv` (a
 * line of a conversation), `pointer` (a line pointing to another card), its `gate` (the decision of the gate on it) and
 * `level` (the level of its card) for the warnings.
 */
import { button, el, nest, plainButton, tag } from "../../../core/dom.js";
import { errorText } from "../../../core/errors.js";
import { label, t } from "../../../core/i18n.js";
import { field, formBox, formError, formRow, textInput } from "../../forms.js";

// the status of a line kept in its conversation (a retract), besides the name of a layer
export const PRIVATE = "private";

export class LineStatus {
  /* panel : the `AdminPanel` (its layers, its connection) ; onApplied() : a change was made, everything is read again. */
  constructor(panel, onApplied) {
    this.panel = panel;
    this.onApplied = onApplied;
    this.reset();
  }

  reset() {
    this.confirming = null;       // the change being confirmed : {id, to, cardKey}
    this.reason = "";
    this.applying = null;         // the id of the line whose status is changing
    this.error = null;
    this.done = null;             // the result of the last change, shown once : {action, data}
  }

  /* Give up the change being confirmed : whether there was one. */
  cancel() {
    if (!this.confirming) return false;
    this.confirming = null;
    this.panel.changed();
    return true;
  }

  /* Ask to confirm the change of `target` to `to`. */
  ask(target, to) {
    this.confirming = { id: target.id, to, cardKey: target.cardKey };
    this.reason = to === PRIVATE ? t("admin.confirm.default_reason") : "";
    this.error = null;
    this.panel.changed();
  }

  /* The target of the line `key` of a layer. */
  sharedTarget(key, cardKey) {
    const { layer, ...shared } = this.panel.layers.lines[key];
    return { id: key, cardKey, key, status: layer, ...shared };
  }

  /*
   * The change of `target` (confirmed) to `to` : `private`, a line of a layer retracted (back, private, in its conversation
   * of origin), else the line shared into the layer `to` (a line of a conversation, or of another layer).
   */
  apply(target, to) {
    if (this.applying) return;
    const panel = this.panel, reason = this.reason.trim() || null, action = to === PRIVATE ? "retract" : "share";
    const params = to === PRIVATE ? { key: target.key, reason }
      : target.key ? { layer: to, key: target.key, reason }
      : { layer: to, conv: target.conv, card: target.card, line: target.line, reason };
    this.applying = target.id;
    this.done = null;
    this.error = null;
    panel.changed();
    panel.options.request(action, params).then((data) => {
      if (!panel.isOpen()) return;
      this.done = { action, data: data || {} };
      this.confirming = null;
      this.reason = "";
      this.onApplied();
    }).catch((err) => {
      if (panel.isOpen()) this.error = (err && err.code) || "internal";
    }).then(() => {
      this.applying = null;
      panel.changed();
    });
  }

  /* The line `item` (see `lineNode`) with its status, a choice, then its confirmation when another one is chosen. */
  decorate(item, target) {
    const meta = item.querySelector(".card-line__meta");
    if (target.pointer) meta.appendChild(tag(t("admin.pointer")));
    else if (target.key && !target.origin) meta.appendChild(tag(t("admin.seed_or_admin")));
    else if (target.shareable.length || target.status !== PRIVATE) {
      meta.prepend(this.choices(target));
      if (this.confirming && this.confirming.id === target.id) item.appendChild(this.confirmForm(target, this.confirming.to));
    }
    return item;
  }

  choices(target) {
    const { layers } = this.panel, blocked = !!this.applying || !this.panel.isConnected();
    const group = nest("div", "line-status", [PRIVATE, ...layers.names()].map((to) => {
      const current = to === target.status, layer = layers.get(to);
      // a line of a conversation goes into a layer only ; a line of a layer into another one, or back (private)
      const allowed = current || (to === PRIVATE ? !!target.key : target.shareable.includes(to));
      const choice = plainButton(to === PRIVATE ? t("admin.private") : layers.label(to),
        "line-status__opt line-status__opt--" + (layer ? layer.access : PRIVATE), () => {
          if (!current) this.ask(target, to);
          else if (this.confirming && this.confirming.id === target.id) this.cancel();
        }, !current && (!allowed || blocked));
      choice.setAttribute("aria-pressed", current ? "true" : "false");
      if (!allowed) choice.title = t("admin.out_of_roots");
      return choice;
    }));
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", t("admin.line_status"));
    return group;
  }

  /* What a change does, as a sentence. */
  consequence(target, to) {
    if (to === PRIVATE) return t("admin.confirm.retract", { layer: target.status, conv: target.origin });
    const reach = t((this.panel.layers.get(to) || {}).access === "open" ? "admin.confirm.reach_open" : "admin.confirm.reach_announced");
    return target.key ? t("admin.confirm.move", { from: target.status, to, reach })
      : t("admin.confirm.share", { to, conv: target.conv, reach });
  }

  /* What the gate had decided against a change. */
  warnings(target, to) {
    if (to === PRIVATE) return [];
    const gate = target.gate || {}, layer = this.panel.layers.get(to) || {}, warnings = [];
    if (gate.stage === "filter") warnings.push(t("admin.confirm.warn_filter", {
      reason: label("admin.reason", gate.reason, gate.reason) || t("admin.reason.default")
    }));
    else if (gate.stage === "sealed") warnings.push(t("admin.confirm.warn_sealed"));
    else if (gate.status === "pending") warnings.push(t("admin.confirm.warn_pending"));
    else if (gate.status === "unsure") warnings.push(t("admin.confirm.warn_unsure"));
    if (target.level === "private" && gate.stage !== "sealed") warnings.push(t("admin.confirm.warn_private_card"));
    else if (target.level === "announced" && layer.access === "open") warnings.push(t("admin.confirm.warn_announced_card"));
    if (!this.panel.options.llmReady()) warnings.push(t("admin.confirm.warn_loading"));
    return warnings;
  }

  confirmForm(target, to) {
    const back = to === PRIVATE, busy = this.applying === target.id;
    const form = formBox(this.consequence(target, to), back ? "" : "form-box--accent", () => { this.apply(target, to); });
    const reason = textInput("status-reason", this.reason, { maxLength: 500, disabled: busy }, (value) => { this.reason = value; });
    form.append(...this.warnings(target, to).map((warning) => el("p", "form-box__warn", warning)));
    form.appendChild(field(t("admin.confirm.reason"), reason));
    if (this.error) form.appendChild(formError(errorText(this.error, "admin.errors")));
    form.appendChild(formRow(
      t(busy ? "admin.confirm.applying" : back ? "admin.confirm.do_retract" : target.key ? "admin.confirm.do_move" : "admin.confirm.do_share"),
      () => { this.cancel(); }, { busy, disabled: !this.panel.isConnected(), kind: back ? "chip--danger" : "chip--accent" }
    ));
    if (!busy) setTimeout(() => { if (document.contains(reason)) reason.focus(); }, 0);
    return form;
  }

  /* The result of the last change, null : none. */
  doneNode() {
    if (!this.done) return null;
    const { action, data } = this.done, { layers } = this.panel;
    const box = nest("div", "panel-note panel-note--ok", [
      el("span", null, action === "retract"
        ? t("admin.retracted", { card: this.panel.displayName(data.card), conv: data.conv })
        : t("admin.shared", { conv: data.conv, layer: layers.label(data.layer).toLowerCase() + (data.key ? " (" + data.key + ")" : "") })),
      button(t("admin.ok"), null, () => { this.done = null; this.panel.changed(); })
    ]);
    box.setAttribute("role", "status");
    return box;
  }
}
