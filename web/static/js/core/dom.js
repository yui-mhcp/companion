/*
 * The DOM helpers of the views : a text is always set as text, never as markup (only the constant
 * icons are markup, see icons.js).
 */
import { iconSvg } from "./icons.js";
import { t } from "./i18n.js";

/* The element of the page `id`. */
export function $(id) { return document.getElementById(id); }

/* An element : its tag, its classes, its text. */
export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

/* An element holding `children` (the empty ones left out). */
export function nest(tag, className, children) {
  const node = el(tag, className);
  node.append(...children.filter(Boolean));
  return node;
}

/* A button of the classes `className` calling `onClick`. */
export function plainButton(text, className, onClick, disabled) {
  const node = el("button", className, text);
  node.type = "button";
  node.disabled = !!disabled;
  node.addEventListener("click", onClick);
  return node;
}

/* A chip button calling `onClick`. */
export function button(text, className, onClick, disabled) {
  return plainButton(text, "chip" + (className ? " " + className : ""), onClick, disabled);
}

/* A chip button with the icon `icon` before its text. */
export function iconButton(icon, text, className, onClick) {
  const node = button(null, className, onClick);
  node.innerHTML = iconSvg(icon);
  node.appendChild(el("span", null, text));
  return node;
}

/* A round button showing the icon `icon` alone, told by `label`. */
export function roundButton(icon, label, onClick) {
  const node = plainButton(null, "icon-btn", onClick);
  node.setAttribute("aria-label", label);
  node.innerHTML = iconSvg(icon);
  return node;
}

/* An element holding the icon `icon`. */
export function iconBox(className, icon) {
  const node = el("span", className);
  node.innerHTML = iconSvg(icon);
  return node;
}

/* A tag (a status, a count) : its text, its kind (`ok`, `warn`, `danger`, none : neutral). */
export function tag(text, kind) { return el("span", "tag" + (kind ? " tag--" + kind : ""), text); }

/*
 * A document attached to a message : its icon and its name, a link to the file when `href` (it
 * opens in a new tab : the browser shows a pdf, downloads the others).
 */
export function documentChip(name, href) {
  const chip = el(href ? "a" : "div", "doc-chip");
  if (href) { chip.href = href; chip.target = "_blank"; chip.rel = "noopener"; }
  const text = name || t("attachments.document");
  chip.innerHTML = iconSvg("document");
  chip.title = text;
  chip.appendChild(el("span", "doc-chip__name", text));
  return chip;
}
