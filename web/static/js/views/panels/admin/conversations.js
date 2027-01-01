/* The tab of the conversations of the assistant, then the cards of one of them, loaded only when it is opened : its private
   lines with their status at the gate, and the lines it shared. */
import { el, iconButton, nest, plainButton, tag } from "../../../core/dom.js";
import { COLLATOR, label, plural, t } from "../../../core/i18n.js";
import { lineNode } from "../../cards.js";
import { empty } from "../panel.js";
import { PRIVATE } from "./status.js";

const LEVEL_KINDS = { private: "danger", open: "ok" };

function statusTag(status, count) {
  const kind = status === PRIVATE || status === "retracted" ? null : status === "pending" || status === "unsure" ? "warn" : "ok";
  const text = label("admin.status", status, t("admin.status_decided", { status }));
  return tag(count === undefined ? text : text + " · " + count, kind);
}

function countsText(counts) {
  let text = plural("cards.cards", counts.cards) + " · " + plural("cards.lines", counts.lines);
  if (counts.hidden) text += " · " + plural("admin.hidden", counts.hidden);
  return text;
}

/* What the gate decided on a line : its stage, the reason of a cap. */
function gateText(status) {
  const stage = label("admin.stage", status.stage, "");
  if (status.stage !== "filter" || !status.reason) return stage;
  return t("admin.stage_reason", { stage, reason: label("admin.reason", status.reason, status.reason) });
}

/* The participants of a conversation : their known name (the `names` table of the bot), else their id. */
function participantsText(conv) {
  const names = conv.names || {};
  return conv.participants.length
    ? t("cards.participants", { names: conv.participants.map((id) => names[id] ? names[id] + " (" + id + ")" : id).join(", ") })
    : null;
}

export function conversationsTab(panel, body) {
  // the conversation holding the agent first, then by name
  const conversations = panel.spaces.conversations.slice().sort((a, b) => {
    return (b.occupant ? 1 : 0) - (a.occupant ? 1 : 0) || COLLATOR.compare(a.name || a.id, b.name || b.id);
  });
  if (!conversations.length) { body.appendChild(empty(t("admin.no_conversations"))); return; }
  const shown = conversations.filter((conv) => {
    return panel.matches([conv.id, conv.name, conv.description, ...conv.participants, ...Object.values(conv.names || {})]);
  });
  body.appendChild(nest("ul", "conv-list", shown.map((conv) => nest("li", null, [conversationNode(panel, conv)]))));
  if (!shown.length) body.appendChild(empty(t("admin.no_match")));
}

function conversationNode(panel, conv) {
  const participants = participantsText(conv), gate = Object.entries(conv.counts.gate || {});
  const node = plainButton(null, "conv-card", () => { panel.openConversation(conv.id); });
  node.append(...[
    nest("span", "conv-card__head", [
      el("span", "conv-card__name", conv.name || conv.id),
      tag(label("admin.kind", conv.kind, "—")),
      conv.occupant && tag(t("admin.holds_agent"), "warn")
    ]),
    conv.name && el("span", "conv-card__meta", conv.id),
    conv.description && el("span", "conv-card__desc", conv.description),
    participants && el("span", "conv-card__meta", participants),
    el("span", "conv-card__meta", countsText(conv.counts)),
    gate.length && nest("span", "conv-card__tags", gate.map(([status, count]) => statusTag(status, count)))
  ].filter(Boolean));
  return node;
}

/* The way back from a conversation to their list. */
export function backNode(panel) {
  return iconButton("back", t("admin.tab_conversations"), "panel-back", () => { panel.closeConversation(); });
}

export function conversationTab(panel, body) {
  const conv = panel.conversation, participants = participantsText(conv), prefix = "conv/" + conv.id + "/";
  const title = el("h2", "panel-section__title", conv.name || conv.id);
  title.appendChild(tag(label("admin.kind", conv.kind, "—")));
  body.appendChild(nest("div", "panel-summary", [
    title,
    conv.name && el("p", null, conv.id),
    conv.description && el("p", null, conv.description),
    participants && el("p", null, participants),
    el("p", null, conv.agenda ? plural("admin.conversation_summary_agenda", conv.agenda) : t("admin.conversation_summary"))
  ]));

  const nodes = panel.tree(prefix, conv.cards, (card) => cardLines(panel, conv, card, prefix + card.name), {
    shown: (card) => card.lines.length || (card.shared || []).length || Object.keys(card.overrides || {}).length,
    tags: levelTags, extra: overridesNode
  });
  body.append(...(nodes.length ? nodes : [empty(t(panel.filter ? "admin.no_match" : "admin.no_cards"))]));
}

/* The level of a card the conversation may share. */
function levelTags(card) {
  const level = (card.shareable || []).length ? label("admin.level", card.level) : null;
  return level ? [tag(level, LEVEL_KINDS[card.level] || "warn")] : [];
}

/* The lines of a card : its private lines (their decision at the gate), then those it shared. */
function cardLines(panel, conv, card, cardKey) {
  const { lineStatus } = panel, common = { cardKey, card: card.name, shareable: card.shareable || [], level: card.level };
  const own = card.lines.filter((line) => panel.matches([line, card.name])).map((line) => {
    const gate = (card.gate || {})[line], reason = gate && gateText(gate), decided = gate && gate.status !== PRIVATE;
    return lineStatus.decorate(lineNode(line, [
      decided && statusTag(gate.status),
      reason && el("span", "history__source", decided ? reason : t("admin.private_by_gate", { reason }))
    ]), {
      ...common, id: "own/" + conv.id + "/" + card.name + "\u0001" + line, conv: conv.id, line, status: PRIVATE,
      pointer: (card.pointers || []).includes(line), gate
    });
  });
  const shared = (card.shared || []).filter((line) => panel.matches([line.line, card.name, line.key])).map((line) => {
    return lineStatus.decorate(lineNode(line.line, [
      el("code", "key-tag", line.key + (line.version > 1 ? " · v" + line.version : ""))
    ], true), {
      ...common, id: line.key, key: line.key, status: line.layer, origin: conv.id, line: line.line, pointer: line.pointer
    });
  });
  return own.concat(shared);
}

/* The corrections of a card of a conversation on the shared lines : a line hidden here, an announced one shown. */
function overridesNode(card) {
  const overrides = Object.entries(card.overrides || {});
  return overrides.length ? nest("div", "card-overrides", overrides.map(([key, [action]]) => {
    return action === "hide" ? tag(t("admin.hidden_here", { key }), "danger") : tag(t("admin.shown_here", { key }));
  })) : null;
}
