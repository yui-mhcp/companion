/*
 * The texts of the interface, in the language of the deployment : the catalog of /locale.js (web/i18n.py,
 * web/locales/<lang>.json), loaded before the modules — a text may be read as soon as a module is evaluated.
 *
 * A sentence is always one key, never put together from pieces : the order of the words and the punctuation
 * depend on the language. A text missing in the catalog shows its key.
 */
var LOCALE = window.APP_LOCALE || { lang: "en", texts: {} };
var AGENT = (window.APP_CONFIG && window.APP_CONFIG.name) || "Assistant";

export var LANG = LOCALE.lang;

var plurals = new Intl.PluralRules(LANG);

// the alphabetical order of the names of the views (cards, conversations)
export var COLLATOR = new Intl.Collator(LANG, { sensitivity: "base", numeric: true });

function lookup(key) {
  return key.split(".").reduce(function (node, part) {
    return node && Object.prototype.hasOwnProperty.call(node, part) ? node[part] : undefined;
  }, LOCALE.texts);
}

function fill(text, values) {
  return text.replace(/\{(\w+)\}/g, function (field, name) {
    if (values && values[name] !== undefined && values[name] !== null) return String(values[name]);
    return name === "agent" ? AGENT : field;
  });
}

/* The text `key`, its `{placeholders}` filled with `values` (`{agent}` : the assistant, always known). */
export function t(key, values) {
  var text = lookup(key);
  return typeof text === "string" ? fill(text, values) : key;
}

/* The text of a code the bot gives (a status, a stage…) : `section.code` filled with `values`, else `fallback`. */
export function label(section, code, fallback, values) {
  var key = section + "." + code;
  return code && typeof lookup(key) === "string" ? t(key, values) : fallback;
}

/* The text `key` for the number `n` (« 3 cards ») : its form in the language, `{n}` the number. */
export function plural(key, n) {
  var forms = lookup(key);
  if (!forms || typeof forms !== "object") return key;
  return fill(forms[plurals.select(n)] || forms.other, { n: n });
}

/* The date of `seconds` (`options` : those of `Intl.DateTimeFormat`). */
export function dateText(seconds, options) {
  return new Date(seconds * 1000).toLocaleString(LANG, options);
}

/* « Totoro, Kiki and Sophie » : `items` as a sentence tells them (`type` : `conjunction` or `disjunction`). */
export function listText(items, type) {
  return new Intl.ListFormat(LANG, { type: type || "conjunction" }).format(items);
}
