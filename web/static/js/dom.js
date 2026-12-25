/*
 * The DOM helpers of the views : a text is always set as text, never as markup (only the constant
 * icons are markup).
 */

import { t } from "./i18n.js";

var DOC_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h4"/></svg>';

/* An element : its tag, its classes, its text. */
export function el(tag, className, text) {
  var node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

/* A chip button calling `onClick`. */
export function button(text, className, onClick, disabled) {
  var node = el("button", "chip" + (className ? " " + className : ""), text);
  node.type = "button";
  node.disabled = !!disabled;
  node.addEventListener("click", onClick);
  return node;
}

/*
 * A document attached to a message : its icon and its name, a link to the file when `href` (it
 * opens in a new tab : the browser shows a pdf, downloads the others).
 */
export function documentChip(name, href) {
  var chip = el(href ? "a" : "div", "doc-chip");
  if (href) { chip.href = href; chip.target = "_blank"; chip.rel = "noopener"; }
  chip.innerHTML = DOC_ICON;
  var label = el("span", "doc-chip__name", name || t("attachments.document"));
  chip.title = label.textContent;
  chip.appendChild(label);
  return chip;
}
