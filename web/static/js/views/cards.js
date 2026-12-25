/*
 * The memory cards as their tree (`parent`), shared by the memory of a room and the administration
 * of the memory : the siblings in alphabetical order, the special cards first.
 */

import { COLLATOR } from "../i18n.js";

// the special cards, shown first in this order
var SPECIAL_CARDS = ["agent", "user", "agenda"];

function compareCards(a, b) {
  var rank = function (card) {
    var index = SPECIAL_CARDS.indexOf(card.name);
    return index === -1 ? SPECIAL_CARDS.length : index;
  };
  return rank(a) - rank(b) || COLLATOR.compare(a.name, b.name);
}

/*
 * The cards as a forest : [{card, children}] — a card whose parent is not among them (or a cycle) is
 * a root, the siblings ordered (the special cards first, then by name).
 */
export function cardTree(cards) {
  var nodes = {}, roots = [];
  cards.forEach(function (card) { nodes[card.name] = { card: card, children: [] }; });
  var reaches = function (name, target) {
    var seen = {};
    while (name && nodes[name] && !seen[name]) {
      if (name === target) return true;
      seen[name] = true;
      name = nodes[name].card.parent;
    }
    return false;
  };
  cards.forEach(function (card) {
    var parent = card.parent ? nodes[card.parent] : null;
    if (parent && card.parent !== card.name && !reaches(card.parent, card.name)) parent.children.push(nodes[card.name]);
    else roots.push(nodes[card.name]);
  });
  var sort = function (list) {
    list.sort(function (a, b) { return compareCards(a.card, b.card); });
    list.forEach(function (node) { sort(node.children); });
    return list;
  };
  return sort(roots);
}

/* The number of the cards below `node`. */
export function descendants(node) {
  return node.children.reduce(function (n, child) { return n + 1 + descendants(child); }, 0);
}
