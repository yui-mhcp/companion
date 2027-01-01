/*
 * A confirmation sheet : a modal dialog over the app (`<dialog>`), its question, an optional reason
 * typed by the user, and its two answers. Unlike `window.confirm`, a home-screen app shows it well on a tablet.
 *
 * `ask(options)` opens it and resolves once it is answered : `{reason}` (the reason trimmed, null
 * when none) when confirmed, null when cancelled (the cancel button, Escape, a tap outside). One
 * sheet at a time : asking again answers the previous one as cancelled.
 */
import { button, el, nest } from "../core/dom.js";
import { t } from "../core/i18n.js";

const MAX_REASON = 500;   // `MAX_REASON_LENGTH` of the protocol

export class Sheet {
  constructor() {
    this.resolve = null;
    this.title = el("h2", "sheet__title");
    this.title.id = "sheet-title";
    this.text = el("p", "sheet__text");
    this.labelText = el("span");
    this.reason = el("textarea", "sheet__input");
    this.reason.rows = 3;
    this.reason.maxLength = MAX_REASON;
    this.label = nest("label", "sheet__label", [this.labelText, this.reason]);
    this.confirm = el("button");
    this.confirm.type = "submit";
    const cancel = button(t("common.cancel"), null, () => { this.answer(null); });
    const form = nest("form", "sheet__body", [this.title, this.text, this.label, nest("div", "sheet__row", [cancel, this.confirm])]);
    this.dialog = nest("dialog", "sheet", [form]);
    this.dialog.setAttribute("aria-labelledby", "sheet-title");
    document.body.appendChild(this.dialog);

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      this.answer({ reason: this.reason.value.trim() || null });
    });
    // Escape
    this.dialog.addEventListener("cancel", (e) => { e.preventDefault(); this.answer(null); });
    // a tap on the backdrop (outside of the body)
    this.dialog.addEventListener("click", (e) => { if (e.target === this.dialog) this.answer(null); });
  }

  /*
   * options :
   *   - title, text : the question, and what follows from it (its lines kept)
   *   - confirm     : the label of the confirmation
   *   - danger      : a destructive confirmation (red), else the accent
   *   - reason      : the label of the reason field (none : no field)
   */
  ask({ title, text, confirm, danger, reason }) {
    this.answer(null);
    this.title.textContent = title;
    this.text.textContent = text || "";
    this.text.hidden = !text;
    this.label.hidden = !reason;
    this.labelText.textContent = reason || "";
    this.reason.value = "";
    this.confirm.textContent = confirm;
    this.confirm.className = "chip chip--solid" + (danger ? "" : " chip--accent");
    return new Promise((resolve) => {
      this.resolve = resolve;
      this.dialog.showModal();
      (reason ? this.reason : this.confirm).focus();
    });
  }

  answer(value) {
    const resolve = this.resolve;
    this.resolve = null;
    if (this.dialog.open) this.dialog.close();
    if (resolve) resolve(value);
  }
}
