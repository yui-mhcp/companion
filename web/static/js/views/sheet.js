/*
 * A confirmation sheet : a modal dialog over the app (`<dialog>`), its question, an optional reason
 * typed by the user, and its two answers. It replaces `window.confirm` / `window.prompt`, which a
 * home-screen app shows badly (or not at all) on a tablet.
 *
 * `ask(options)` opens it and resolves once it is answered : `{reason}` (the reason trimmed, null
 * when none) when confirmed, null when cancelled (the cancel button, Escape, a tap outside). One
 * sheet at a time : asking again answers the previous one as cancelled.
 */
import { el } from "../dom.js";
import { t } from "../i18n.js";

var MAX_REASON = 500;   // `MAX_REASON_LENGTH` of the protocol

export function Sheet() {
  var self = this;
  this.resolve = null;
  this.dialog = el("dialog", "sheet");
  this.dialog.setAttribute("aria-labelledby", "sheet-title");
  this.form = el("form", "sheet__body");
  this.form.method = "dialog";
  this.title = el("h2", "sheet__title");
  this.title.id = "sheet-title";
  this.text = el("p", "sheet__text");
  // what the decision is about, folded (e.g. the difference of a skill)
  this.details = el("details", "sheet__details");
  this.summary = el("summary");
  this.detailsText = el("pre", "sheet__pre");
  this.details.appendChild(this.summary);
  this.details.appendChild(this.detailsText);
  this.label = el("label", "sheet__label");
  this.labelText = el("span");
  this.reason = el("textarea", "sheet__input");
  this.reason.rows = 3;
  this.reason.maxLength = MAX_REASON;
  this.label.appendChild(this.labelText);
  this.label.appendChild(this.reason);
  this.row = el("div", "sheet__row");
  this.cancel = el("button", "chip");
  this.cancel.type = "button";
  this.confirm = el("button", "chip chip--solid");
  this.confirm.type = "submit";
  this.row.appendChild(this.cancel);
  this.row.appendChild(this.confirm);
  [this.title, this.text, this.details, this.label, this.row].forEach(function (node) { self.form.appendChild(node); });
  this.dialog.appendChild(this.form);
  document.body.appendChild(this.dialog);

  this.form.addEventListener("submit", function (e) {
    e.preventDefault();
    self.answer({ reason: self.reason.value.trim() || null });
  });
  this.cancel.addEventListener("click", function () { self.answer(null); });
  // Escape
  this.dialog.addEventListener("cancel", function (e) { e.preventDefault(); self.answer(null); });
  // a tap on the backdrop (outside of the body)
  this.dialog.addEventListener("click", function (e) { if (e.target === self.dialog) self.answer(null); });
}

/*
 * options :
 *   - title, text     : the question, and what follows from it (its lines kept)
 *   - details         : {summary, text} folded under the text (e.g. a difference), none : nothing
 *   - confirm         : the label of the confirmation (default « Confirm »), `cancel` the other one
 *   - danger          : a destructive confirmation (red), else the accent
 *   - reason          : the label of the reason field (none : no field), `placeholder` its hint
 */
Sheet.prototype.ask = function (options) {
  var self = this;
  if (this.resolve) this.answer(null);
  if (typeof this.dialog.showModal !== "function") return Promise.resolve(fallback(options));

  this.title.textContent = options.title || "";
  this.text.textContent = options.text || "";
  this.text.hidden = !options.text;
  this.details.hidden = !options.details;
  this.details.open = false;
  this.summary.textContent = options.details ? options.details.summary || t("common.details") : "";
  this.detailsText.textContent = options.details ? options.details.text || "" : "";
  this.label.hidden = !options.reason;
  this.labelText.textContent = options.reason || "";
  this.reason.value = "";
  this.reason.placeholder = options.placeholder || "";
  this.cancel.textContent = options.cancel || t("common.cancel");
  this.confirm.textContent = options.confirm || t("common.confirm");
  this.confirm.className = "chip chip--solid" + (options.danger ? "" : " chip--accent");

  return new Promise(function (resolve) {
    self.resolve = resolve;
    self.dialog.showModal();
    (options.reason ? self.reason : self.confirm).focus();
  });
};

Sheet.prototype.isOpen = function () { return !!this.resolve; };

Sheet.prototype.answer = function (value) {
  var resolve = this.resolve;
  this.resolve = null;
  if (this.dialog.open) this.dialog.close();
  if (resolve) resolve(value);
};

/* Without `<dialog>` : the native dialogs. */
function fallback(options) {
  if (options.reason) {
    var reason = window.prompt((options.title || "") + (options.reason ? "\n" + options.reason : ""));
    return reason === null ? null : { reason: reason.trim() || null };
  }
  return window.confirm((options.title || "") + (options.text ? "\n" + options.text : "")) ? { reason: null } : null;
}
