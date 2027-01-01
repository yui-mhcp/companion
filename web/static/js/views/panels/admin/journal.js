/* The tab of the journal : the changes of the layers, newest first, each one with what made it (the gate of a conversation,
   an admin's share, a retract, an admin or a seed). */
import { button, el, nest, tag } from "../../../core/dom.js";
import { dateText, label, t } from "../../../core/i18n.js";
import { empty } from "../panel.js";

const DAY = { weekday: "long", day: "numeric", month: "long", year: "numeric" };
const TIME = { hour: "2-digit", minute: "2-digit" };
const OP_KINDS = { add: "ok", remove: "danger" };

function timeText(seconds, options) { return seconds ? dateText(seconds, options) : "?"; }

export function journalTab(panel, body) {
  const { events, total } = panel.journal;
  if (!events.length) { body.appendChild(empty(t("admin.journal_empty"))); return; }

  let day = null, list = null;
  events.slice().reverse().forEach((event, index) => {
    if (!panel.matches([event.before, event.after, event.card, event.key, (event.source || {}).conv, event.reason])) return;
    const date = timeText(event.t, DAY);
    if (date !== day) {
      day = date;
      list = el("ul", "history");
      body.append(el("h2", "history__day", date), list);
    }
    list.appendChild(eventNode(panel, event, index));
  });
  if (!list) body.appendChild(empty(t("admin.no_match")));

  if (total > events.length) {
    body.appendChild(button(t("admin.older", { shown: events.length, total }), "panel-more",
      () => { panel.moreJournal(); }, panel.loading.has("journal")));
  }
}

function eventNode(panel, event, index) {
  const removed = event.op === "remove", known = event.after !== null && event.after !== undefined;
  const item = nest("li", "history__event", [
    nest("div", "history__head", [
      el("span", "history__time", timeText(event.t, TIME)),
      tag(label("admin.op", event.op, event.op), OP_KINDS[event.op] || "warn"),
      el("span", "history__where", event.layer + " · " + panel.displayName(event.card))
    ]),
    event.op === "replace" && el("p", "card-line__text card-line__text--before", event.before),
    el("p", "card-line__text" + (removed ? " card-line__text--before" : ""), known ? event.after : event.before),
    nest("div", "card-line__meta", [el("code", "key-tag", event.key), el("span", "history__source", sourceText(event))])
  ]);
  // a line still shared can change of status from its change
  const shared = panel.layers.lines[event.key];
  if (removed || !shared || shared.line !== event.after) return item;
  return panel.lineStatus.decorate(item, {
    ...panel.lineStatus.sharedTarget(event.key, null), id: "journal/" + index + "/" + event.key
  });
}

/* What made a change. */
function sourceText(event) {
  const source = event.source || {}, decision = source.decision || {};
  const previous = decision.previous
    && t("admin.source.previous", { status: label("admin.status", decision.previous, decision.previous) });
  let facts;
  if (source.kind === "gate") {
    facts = [t("admin.source.gate", { conv: source.conv })];
    if (source.decision) {
      facts.push(label("admin.stage", decision.stage, decision.stage) || "?",
        decision.answer && t("admin.source.answer", { answer: decision.answer }), previous);
    }
  } else {
    facts = source.kind === "share" ? [t("admin.source.share", { conv: source.conv }), previous]
      : [t(source.kind === "retract" ? "admin.source.retract" : "admin.source.admin")];
    if (event.reason) facts.push(t("common.quoted", { text: event.reason }));
  }
  return facts.filter(Boolean).join(" · ");
}
