/* The forms of the panels : a box, its fields, its last row. */
import { button, el } from "../core/dom.js";
import { t } from "../core/i18n.js";

/* A form titled `title` (none : no title) ; `className` : its variant. */
export function formBox(title, className, onSubmit) {
  const form = el("form", "form-box" + (className ? " " + className : ""));
  if (title) form.appendChild(el("p", "form-box__text", title));
  form.addEventListener("submit", (e) => { e.preventDefault(); onSubmit(); });
  return form;
}

/* The label `text` over the field `input`. */
export function field(text, input) {
  const label = el("label", "form-box__label", text);
  label.appendChild(input);
  return label;
}

/* The input `name` : `attributes` are its properties (`type`, `maxLength`, `rows` : a textarea…), `onInput(value)`. */
export function textInput(name, value, attributes, onInput) {
  const input = el(attributes.rows ? "textarea" : "input", "form-box__input");
  Object.assign(input, attributes.rows ? {} : { type: "text" }, attributes, { name, value });
  input.addEventListener("input", () => { onInput(input.value); });
  return input;
}

export function formError(text) { return el("p", "form-box__error", text); }

/* The last row of a form : « Cancel » and its confirmation (`kind` : its classes, the accent by default). */
export function formRow(confirm, onCancel, options) {
  const { busy, disabled, kind } = options || {};
  const row = el("div", "form-box__row"), submit = el("button", "chip chip--solid " + (kind || "chip--accent"), confirm);
  submit.type = "submit";
  submit.disabled = !!(busy || disabled);
  row.append(button(t("common.cancel"), null, onCancel, busy), submit);
  return row;
}

/* Give the focus to `input` once it is shown, unless something has it. */
export function focusLater(input) {
  setTimeout(() => { if (!document.activeElement || document.activeElement === document.body) input.focus(); }, 0);
}
