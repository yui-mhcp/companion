/*
 * The texts of the interface, in the language of the deployment : the catalog of /locale.js (web/i18n.py,
 * web/locales/<lang>.json), loaded before the modules — a text may be read as soon as a module is evaluated.
 *
 * A sentence is always one key, never put together from pieces : the order of the words and the punctuation
 * depend on the language. A text missing in the catalog shows its key.
 */
import { NAME } from "./config.js";

const LOCALE = window.APP_LOCALE || { lang: "en", texts: {} };

const LANG = LOCALE.lang;

const plurals = new Intl.PluralRules(LANG);
const percents = new Intl.NumberFormat(LANG, { style: "percent" });

// the alphabetical order of the names of the views (cards, conversations)
export const COLLATOR = new Intl.Collator(LANG, { sensitivity: "base", numeric: true });

function lookup(key) {
  return key.split(".").reduce((node, part) => {
    return node && Object.prototype.hasOwnProperty.call(node, part) ? node[part] : undefined;
  }, LOCALE.texts);
}

function fill(text, values) {
  return text.replace(/\{(\w+)\}/g, (field, name) => {
    if (values && values[name] !== undefined && values[name] !== null) return String(values[name]);
    return name === "agent" ? NAME : field;
  });
}

/* The text `key`, its `{placeholders}` filled with `values` (`{agent}` : the assistant, always known). */
export function t(key, values) {
  const text = lookup(key);
  return typeof text === "string" ? fill(text, values) : key;
}

/* The text of a code the bot gives (a status, a stage…) : `section.code` filled with `values`, else `fallback`. */
export function label(section, code, fallback, values) {
  const key = section + "." + code;
  return code && typeof lookup(key) === "string" ? t(key, values) : fallback;
}

/* The text `key` for the number `n` (« 3 cards ») : its form in the language, `{n}` the number. */
export function plural(key, n) {
  const forms = lookup(key);
  if (!forms || typeof forms !== "object") return key;
  return fill(forms[plurals.select(n)] || forms.other, { n });
}

/* The date of `seconds` (`options` : those of `Intl.DateTimeFormat`). */
export function dateText(seconds, options) {
  return new Date(seconds * 1000).toLocaleString(LANG, options);
}

/* « 48% » : the share `ratio` (0 to 1), never complete before it is. */
export function percentText(ratio) { return percents.format(Math.floor(ratio * 100) / 100); }

function unitText(value, unit, digits) {
  return new Intl.NumberFormat(LANG, {
    style: "unit", unit, minimumFractionDigits: digits, maximumFractionDigits: digits
  }).format(value);
}

/* « 3.2 GB », « 640 MB » : a size in bytes. */
export function bytesText(bytes) {
  return bytes >= 1e9 ? unitText(bytes / 1e9, "gigabyte", 1) : unitText(bytes / 1e6, "megabyte", 0);
}

/* « 4 min », « 1.5 hr » : a duration in seconds, rounded up to a minute. */
export function durationText(seconds) {
  const minutes = Math.max(1, Math.ceil(seconds / 60));
  return minutes < 60 ? unitText(minutes, "minute", 0) : unitText(minutes / 60, "hour", 1);
}

/* « Totoro, Kiki and Sophie » : `items` as a sentence tells them (`type` : `conjunction` or `disjunction`). */
export function listText(items, type) {
  return new Intl.ListFormat(LANG, { type: type || "conjunction" }).format(items);
}
