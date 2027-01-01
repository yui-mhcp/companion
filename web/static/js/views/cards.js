/*
 * The memory cards as their tree (`parent`), shared by the memory of a room and the administration
 * of the memory : the siblings in alphabetical order, the special cards first, and their nodes.
 */

import { el, nest } from "../core/dom.js";
import { COLLATOR, plural } from "../core/i18n.js";

// the special cards, shown first in this order
const SPECIAL_CARDS = ["agent", "user", "agenda"];

function compareCards(a, b) {
  const rank = (card) => {
    const index = SPECIAL_CARDS.indexOf(card.name);
    return index === -1 ? SPECIAL_CARDS.length : index;
  };
  return rank(a) - rank(b) || COLLATOR.compare(a.name, b.name);
}

/*
 * The cards as a forest : [{card, children}] — a card whose parent is not among them (or a cycle) is
 * a root, the siblings ordered (the special cards first, then by name).
 */
export function cardTree(cards) {
  const nodes = {}, roots = [];
  cards.forEach((card) => { nodes[card.name] = { card, children: [] }; });
  const reaches = (name, target) => {
    const seen = {};
    while (name && nodes[name] && !seen[name]) {
      if (name === target) return true;
      seen[name] = true;
      name = nodes[name].card.parent;
    }
    return false;
  };
  cards.forEach((card) => {
    const parent = card.parent ? nodes[card.parent] : null;
    if (parent && card.parent !== card.name && !reaches(card.parent, card.name)) parent.children.push(nodes[card.name]);
    else roots.push(nodes[card.name]);
  });
  const sort = (list) => {
    list.sort((a, b) => compareCards(a.card, b.card));
    list.forEach((node) => { sort(node.children); });
    return list;
  };
  return sort(roots);
}

/* The number of the cards below `node`. */
export function descendants(node) {
  return node.children.reduce((n, child) => n + 1 + descendants(child), 0);
}

/* The line `text` of a card, with the nodes `meta` under it. */
export function lineNode(text, meta, shared) {
  const item = el("li", "card-line" + (shared ? " card-line--shared" : ""));
  item.appendChild(el("p", "card-line__text", text));
  if (meta) item.appendChild(nest("div", "card-line__meta", meta));
  return item;
}

/*
 * A card, foldable : `view` = {name, description, count (its number of lines), below (its number of children), tags,
 * extra (a node before its lines), empty (the text of a card without line nor child)}, `lines` and `children` its nodes.
 * `expanded` holds the keys of the cards the user opened, `forced` : open whatever the user did.
 */
export function cardNode(key, view, lines, children, expanded, forced) {
  const details = el("details", "panel-card");
  details.open = expanded.has(key) || !!forced;
  details.addEventListener("toggle", () => {
    if (details.open) expanded.add(key);
    else expanded.delete(key);
  });
  const count = plural("cards.lines", view.count) + (view.below ? " · " + plural("cards.children", view.below) : "");
  details.append(
    nest("summary", "panel-card__head", [
      el("span", "panel-card__name", view.name),
      el("span", "panel-card__count", count),
      ...(view.tags || []),
      view.description && el("span", "panel-card__desc", view.description)
    ]),
    ...[
      view.extra,
      lines.length && nest("ul", "card-lines", lines),
      !lines.length && !children.length && view.empty && el("p", "panel-empty panel-card__empty", view.empty),
      children.length && nest("div", "card-children", children)
    ].filter(Boolean)
  );
  return details;
}
