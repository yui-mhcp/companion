/*
 * The inner conversations (the workshops the assistant opens) : what the views say of them.
 *
 *   - their status, as a label and a kind (the color of its tag) ;
 *   - the decisions the user may take on one (`innerActions`) : the decision it waits for from the
 *     user first (open it, approve its delivery : above the composer of its thread), the others in
 *     the menu of the header (approve it without waiting, interrupt it, abandon it), each with the sheet that
 *     confirms it when it needs one — a delivery with something to review (`reviewable`) is decided in the review
 *     panel instead (views/panels/review.js : what its tool shows, the texts the user may edit) ;
 *   - its journal as lines of its thread (`journalEntries`) : who opened it, who proposed or
 *     approved its delivery, who asked for changes, with their reason and what they edited ;
 *   - what it is (`toolLabel`), who takes part in it (`membersText`), what its agents do (`activityText`) ;
 *   - its name : the one its tool gave (e.g. the skill written in it), « New workshop » until then — its id
 *     (`inner`) stays technical.
 *
 * The decisions are those its policy gives the user (`approvers`) : the bot checks them again.
 */
import { button, tag } from "../core/dom.js";
import { label, listText, t } from "../core/i18n.js";
import { innerDecision, isActive, isClosed, isLive, isWritable, liveInnerOf } from "../state/inner.js";
import { state, isAmong } from "../state/store.js";

// the author of the events the assistant decides itself, the prefix of the ids of the agents
const AGENT_ACTOR = "@agent";
const AGENT_PREFIX = "agent:";

const STATUS_KINDS = {
  proposed: "warn", pending_validation: "warn", delivered: "ok", refused: "danger", abandoned: "danger"
};

/* The title of the workshop `inner`, « New workshop » until it has a name. */
export function innerTitle(inner) {
  return inner && inner.name ? t("inner.title", { name: inner.name }) : t("inner.unnamed");
}

/* How a sentence names a workshop : « the workshop “x” », « the workshop » until it has a name. */
export function innerRef(inner) {
  return inner && inner.name ? t("inner.ref_named", { name: inner.name }) : t("inner.ref");
}

/* The name the header and the list of the conversations show for a workshop. */
export function innerLabel(inner) { return (inner && inner.name) || t("inner.unnamed"); }

export function statusLabel(status) { return label("inner.status", status, status || "…"); }

/* The kind of the tag of a status : `ok`, `warn`, `danger` or "" (neutral). */
export function statusKind(status) { return STATUS_KINDS[status] || ""; }

/* The tag of a status. */
export function statusTag(status) { return tag(statusLabel(status), statusKind(status)); }

/* What `inner` is (by its tool), « Workshop » for an unknown tool. */
export function toolLabel(inner) { return label("inner.tool", inner && inner.tool, t("inner.generic")); }

/* Whether `id` (the author of a message) is an agent taking part in a workshop. */
export function isAgent(id) { return !!id && id.startsWith(AGENT_PREFIX); }

/* The name of the agent `id` (`agent:claude` → « Claude »). */
export function agentName(id) {
  const name = isAgent(id) ? id.slice(AGENT_PREFIX.length) : String(id || "");
  return name.charAt(0).toUpperCase() + name.slice(1);
}

/* Who takes part in `inner` besides the user : « With Totoro and Claude » (`name` : the assistant). */
export function membersText(inner, name) {
  const names = [name].concat(((inner && inner.agents) || []).map(agentName));
  return t("inner.members", { names: listText(names) });
}

/* What an agent of `inner` is doing (« Claude is editing skill.py », to be put in a sentence), null when nothing. */
export function activityText(inner) {
  const activity = inner && inner.activity;
  if (!activity || !activity.action) return null;
  const values = { who: activity.name || agentName(activity.agent), target: activity.target };
  return (activity.target && label("inner.activity", activity.action + "_target", null, values))
    || label("inner.activity", activity.action, null, values) || t("inner.activity.work", values);
}

/* Whether the user approves something of `inner` (its opening or its delivery). */
function isApprover(inner) {
  const approvers = inner.approvers || {};
  return !!((approvers.open && isAmong(approvers.open)) || (approvers.close && isAmong(approvers.close)));
}

/*
 * The decisions the user may take on `inner` : {primary : [entries], menu : [entries]}, an entry
 * {action, label, primary?, danger?, sheet?, review?} — `sheet` : the options of the sheet confirming it
 * (see sheet.js), `review` : decided in the review panel (its delivery has something to review), none :
 * taken at once.
 */
export function innerActions(inner) {
  const out = { primary: [], menu: [] };
  if (!state.session || !inner) return out;
  const decision = innerDecision(inner), approves = isApprover(inner);
  const approvers = inner.approvers || {};
  const review = !!inner.reviewable, ref = innerRef(inner);

  if (decision === "open") {
    out.primary.push({ action: "approve_open", label: t("inner.action.open"), primary: true });
    out.primary.push({
      action: "refuse_open", label: t("inner.action.refuse"), danger: true,
      sheet: {
        title: t("inner.action.refuse_title", { ref }), text: t("inner.action.refuse_text"),
        confirm: t("inner.action.refuse"), danger: true, reason: t("inner.action.why")
      }
    });
  } else if (decision === "close") {
    if (review) {
      out.primary.push({ action: "approve_close", label: t("inner.action.review"), primary: true, review: true });
    } else {
      out.primary.push({ action: "approve_close", label: t("inner.action.approve"), primary: true });
      out.primary.push({
        action: "refuse_close", label: t("inner.action.changes"),
        sheet: {
          title: t("inner.action.changes"), text: t("inner.action.changes_text"),
          confirm: t("inner.action.changes_send"), reason: t("inner.action.changes_reason")
        }
      });
    }
  }

  if (inner.status === "open" && approvers.close && isAmong(approvers.close)) {
    out.menu.push(review ? { action: "approve_close", label: t("inner.action.review_now"), review: true } : {
      action: "approve_close", label: t("inner.action.approve_now"),
      sheet: {
        title: t("inner.action.approve_now_title", { ref }), text: t("inner.action.approve_now_text"),
        confirm: t("inner.action.approve")
      }
    });
  }
  if (isLive(inner) && approves) {
    out.menu.push({
      action: "interrupt", label: t("inner.action.interrupt"),
      sheet: {
        title: t("inner.action.interrupt_title", { ref }), text: t("inner.action.interrupt_text"),
        confirm: t("inner.action.interrupt"), reason: t("inner.action.why")
      }
    });
    out.menu.push({
      action: "abandon", label: t("inner.action.abandon"), danger: true,
      sheet: {
        title: t("inner.action.abandon_title", { ref }), text: t("inner.action.abandon_text"),
        confirm: t("inner.action.abandon"), danger: true, reason: t("inner.action.why")
      }
    });
  }
  return out;
}

/*
 * The journal of `inner` as lines of its thread : [{key, time, text, reason, proposal, edits}], those
 * of its last opening only (a workshop opened again on the same subject starts a new thread), oldest
 * first. `proposal` : the delivery the user is asked to approve ; `edits` : what an approver edited of
 * the delivery before their decision ({key : difference}, null : nothing).
 */
export function journalEntries(inner, name) {
  const events = (inner && inner.events) || [];
  let start = 0;
  events.forEach((event, i) => { if (event.event === "open") start = i; });
  const waiting = innerDecision(inner) === "close";
  return events.slice(start).map((event, i) => {
    const at = start + i;
    let text = journalText(event, name);
    if (!text) return null;
    const edits = event.edits && Object.keys(event.edits).length ? event.edits : null;
    if (edits) {
      text += " " + t("inner.edited_by", {
        who: event.edited_by_name || event.by_name || t("inner.someone"), fields: Object.keys(edits).join(", ")
      });
    }
    return {
      key: at + ":" + event.event, time: event.time || 0, text, reason: event.reason || null,
      proposal: waiting && event.event === "finish" && at === events.length - 1, edits
    };
  }).filter(Boolean);
}

/* The line of an event of a journal, null for one the thread does not tell (the opening of an open workshop). */
function journalText(event, name) {
  if (event.event === "open") return event.status === "proposed" ? t("inner.journal.opening") : null;
  const who = event.by === AGENT_ACTOR ? name : (event.by_name || event.by || null);
  return (who && label("inner.journal", event.event + "_by", null, { who })) || label("inner.journal", event.event, null);
}

/* What the end of `inner` says in its thread, null while it is not over. */
export function endText(inner) {
  return isClosed(inner) ? label("inner.end", inner.status, null) : null;
}

/* The message preparing the resumption of the closed workshop `inner` in its channel (the assistant opens it again on
   the same subject, by its name : the word « workshop » is the interface's, never hers), null while it is live or once
   its channel waits for another workshop. */
export function resumeText(inner) {
  if (!isClosed(inner) || liveInnerOf(inner.channel)) return null;
  return t("inner.resume_message", { name: inner.name || inner.inner });
}

/* What a workshop asks of the user, over the decision it waits for. */
export function decisionText(inner) {
  if (innerDecision(inner) === "open") return t("inner.decide.open");
  return t(inner.reviewable ? "inner.decide.review" : "inner.decide.approve");
}

/* What the bar of a channel says of the workshop it waits for. */
export function waitText(inner) {
  const ref = innerRef(inner), decision = innerDecision(inner), activity = !decision && activityText(inner);
  if (inner.waiting) return t("inner.wait.answer", { ref });
  if (activity) return t("inner.activity_in", { activity, ref });
  if (decision === "open") return t("inner.wait.open_decision", { ref });
  if (decision === "close") return t("inner.wait.close_decision", { ref });
  if (inner.status === "proposed") return t("inner.wait.opening", { ref });
  if (inner.status === "pending_validation") return t("inner.wait.approval", { ref });
  return t("inner.wait.working", { ref });
}

/* The placeholder of the composer of the workshop `inner` (`closed` : it takes no input). */
export function placeholderText(inner, closed) {
  if (!closed) return t("composer.placeholder_inner");
  if (inner.status === "proposed") return t("composer.placeholder_inner_proposed");
  if (isActive(inner) && !isAmong(inner.speakers)) return t("composer.placeholder_inner_silent");
  return t("composer.placeholder_inner_over");
}

/* How the people address the agents of `inner`, each by its name at the start of a message (null : no agent, or a closed one). */
export function addressHint(inner, name) {
  const agents = (inner.agents || []).map(agentName);
  if (!agents.length || !isWritable(inner)) return null;
  const examples = agents.concat([name]).map((other) => t("inner.address_example", { name: other }));
  return t("inner.address_hint", { examples: listText(examples, "disjunction") });
}

/* The chip of a decision. */
export function actionButton(entry, onClick) {
  return button(entry.label, (entry.primary ? "chip--accent chip--solid" : "") + (entry.danger ? " chip--danger" : ""), onClick);
}
