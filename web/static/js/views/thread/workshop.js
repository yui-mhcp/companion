/*
 * What the workshops put in a thread. In a channel : the card of the one an exchange opened (its name, its status, the way
 * in, the decision it waits for from the user), the line opening the resumption after it. In its own thread : its head
 * (what it is, who takes part in it), the lines of its journal, what its agents are doing, its end and the way back.
 */
import { button, el, iconBox, nest, plainButton, tag } from "../../core/dom.js";
import { t } from "../../core/i18n.js";
import { actionButton } from "../inner.js";

// a reason of the journal longer than this (or on several lines) is folded (« Show the details »)
const REASON_FOLD = 160;

/* The card of the workshop `name` (`view` : see the options of `ThreadView`) opened by `exchange`. */
export function workshopCard(nodes, exchange, view, options) {
  const name = exchange.opens;
  const decisions = view.decisions.map((entry) => entry.action + entry.label);
  return nodes.get(exchange.id + "/inner", [view.title, view.status, view.kind, view.known, decisions], (node) => {
    const actions = view.decisions.map((entry) => actionButton(entry, () => { options.onInnerAction(name, entry); }));
    if (view.known) actions.push(button(t("inner.enter"), null, () => { options.onInner(name); }));
    node.className = "inner-card" + (decisions.length ? " is-waiting" : "");
    node.append(nest("div", "inner-card__head", [
      iconBox("inner-card__icon", "agents"), el("span", "inner-card__title", view.title), view.status && tag(view.status, view.kind)
    ]));
    if (actions.length) node.append(nest("div", "inner-card__row", actions));
  });
}

/* The line opening the resumption of the channel after its workshop : « Back from the workshop “x” », its outcome. */
export function resumeLine(nodes, exchange, view, options) {
  const label = t(view.status ? "inner.back_from_status" : "inner.back_from", { ref: view.ref, status: view.status });
  return nodes.get(exchange.id + "/resumes", [label, view.known], (node) => {
    node.className = "resume-line";
    const target = view.known
      ? plainButton(null, "resume-line__label resume-line__link", () => { options.onInner(exchange.resumes); })
      : el("span", "resume-line__label");
    if (view.known) target.setAttribute("aria-label", t("inner.back_from_open", { label }));
    target.append(iconBox("resume-line__icon", "resume"), el("span", null, label));
    node.appendChild(target);
  });
}

/* The head of the thread of a workshop : what it is, its name, who takes part in it, how to address them. */
export function workshopHead(nodes, { title, kind, members, hint }) {
  return nodes.get("inner/header", [title, kind, members, hint], (node) => {
    node.className = "inner-head";
    node.append(...[
      nest("div", "inner-card__head", [
        iconBox("inner-card__icon", "agents"),
        nest("div", "inner-head__titles", [kind && el("span", "inner-head__kind", kind), el("span", "inner-card__title", title)])
      ]),
      members && el("p", "inner-head__members", members),
      hint && el("p", "inner-head__hint", hint)
    ].filter(Boolean));
  });
}

/* A line of the journal : its reason under it (a long one folded), the edits of an approver folded (their differences). */
export function journalLine(nodes, { key, text, reason, proposal, edits }) {
  return nodes.get("journal/" + key, [text, reason, proposal, edits], (node) => {
    const short = reason && reason.length <= REASON_FOLD && !reason.includes("\n");
    node.className = "journal" + (proposal ? " journal--proposal" : "");
    node.append(...[
      el("span", "journal__text", text),
      reason && (short ? el("span", "journal__reason", t("common.quoted", { text: reason })) : foldNode(t("inner.show_detail"), reason)),
      edits && foldNode(t("inner.show_edits"), Object.values(edits).join("\n"))
    ].filter(Boolean));
  });
}

/* A text folded behind `summary` (kept as it is : its lines, its spaces). */
function foldNode(summary, text) {
  return nest("details", "journal__fold", [el("summary", null, summary), el("pre", "journal__pre", text)]);
}

/* What an agent of the workshop is doing, while it works. */
export function activityLine(nodes, text) {
  return nodes.get("inner/activity", [text], (node) => {
    node.className = "agent-activity";
    node.setAttribute("role", "status");
    node.append(el("span", "agent-activity__dots"), el("span", "agent-activity__text", text));
  });
}

/* The end of the workshop : its outcome, the way back, and its resumption when it may be resumed. */
export function workshopEnd(nodes, text, resumable, options) {
  return nodes.get("inner/end", [text, resumable], (node) => {
    node.className = "inner-end";
    node.append(el("p", "inner-end__text", text), button(t("header.back"), "chip--accent chip--solid", options.onBack));
    if (resumable) node.append(button(t("inner.resume"), null, options.onResume));
  });
}
