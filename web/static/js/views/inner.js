/*
 * The inner conversations (the workshops the assistant opens) : what the views say of them.
 *
 *   - their status, as a label and a kind (the color of its tag) ;
 *   - the decisions the user may take on one (`innerActions`) : the decision it waits for from the
 *     user first (open it, approve its delivery : above the composer of its thread), the others in
 *     the menu of the header (approve it without waiting, interrupt it, abandon it), each with the sheet that confirms it when it needs one —
 *     a delivery with something to review (`reviewable`) is decided in the review panel instead
 *     (views/review.js : what its tool shows, the texts the user may edit) ;
 *   - its journal as lines of its thread (`journalEntries`) : who opened it, who proposed or
 *     approved its delivery, who asked for changes, with their reason and what they edited ;
 *   - what it is (`toolLabel`), who takes part in it (`membersText`), what its agents do (`activityText`) ;
 *   - its name : the one its tool gave (e.g. the skill written in it), « New workshop » until then — its id
 *     (`inner`) stays technical.
 *
 * The decisions are those its policy gives the user (`approvers`) : the bot checks them again.
 */
import { state, isAmong, innerDecision } from "../state.js";
import { el } from "../dom.js";
import { label, listText, t } from "../i18n.js";

// the author of the events the assistant decides itself, the prefix of the ids of the agents
var AGENT_ACTOR = "@agent";
var AGENT_PREFIX = "agent:";

// the statuses of a workshop people work in, and those of a workshop its channel waits for (its conversation suspended)
export var ACTIVE_INNER = ["open", "pending_validation"];
export var LIVE_INNER = ["proposed", "open", "pending_validation"];

var STATUS_KINDS = {
  proposed: "warn", pending_validation: "warn", delivered: "ok", refused: "danger", abandoned: "danger"
};

// the statuses of a workshop which is over (the texts of its end : `inner.end`)
var CLOSED_INNER = ["delivered", "refused", "abandoned", "interrupted"];

/* The title of a workshop : `inner` (its state, or the name it was given), « New workshop » until it has a name. */
export function innerTitle(inner) {
  var name = inner && typeof inner === "object" ? inner.name : inner;
  return name ? t("inner.title", { name: name }) : t("inner.unnamed");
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

export function isLive(inner) { return !!inner && LIVE_INNER.indexOf(inner.status) !== -1; }

/* The workshop the channel `channel` waits for (its conversation is suspended on it), null when none. */
export function liveInnerOf(channel) {
  var keys = Object.keys(state.innerConversations);
  for (var i = 0; i < keys.length; i++) {
    var inner = state.innerConversations[keys[i]];
    if (inner.channel === channel && isLive(inner)) return inner;
  }
  return null;
}

/* What `inner` is (by its tool), « Workshop » for an unknown tool. */
export function toolLabel(inner) { return label("inner.tool", inner && inner.tool, t("inner.generic")); }

/* The name of the agent `id` (`agent:claude` → « Claude »). */
export function agentName(id) {
  var name = String(id || "");
  if (name.indexOf(AGENT_PREFIX) === 0) name = name.slice(AGENT_PREFIX.length);
  return name ? name.charAt(0).toUpperCase() + name.slice(1) : name;
}

/* Who takes part in `inner` besides the user : « With Totoro and Claude » (`name` : the assistant). */
export function membersText(inner, name) {
  var names = [name].concat(((inner && inner.agents) || []).map(agentName));
  return t("inner.members", { names: listText(names) });
}

/* What an agent of `inner` is doing (« Claude is editing skill.py », to be put in a sentence), null when nothing. */
export function activityText(inner) {
  var activity = inner && inner.activity;
  if (!activity || !activity.action) return null;
  var values = { who: activity.name || agentName(activity.agent), target: activity.target };
  return (activity.target && label("inner.activity", activity.action + "_target", null, values))
    || label("inner.activity", activity.action, null, values) || t("inner.activity.work", values);
}

/* Whether the user approves something of `inner` (its opening or its delivery). */
function isApprover(inner) {
  var approvers = inner.approvers || {};
  return !!((approvers.open && isAmong(approvers.open)) || (approvers.close && isAmong(approvers.close)));
}

/*
 * The decisions the user may take on `inner` : {primary : [entries], menu : [entries]}, an entry
 * {action, label, primary?, danger?, sheet?, review?} — `sheet` : the options of the sheet confirming it
 * (see sheet.js), `review` : decided in the review panel (its delivery has something to review), none :
 * taken at once.
 */
export function innerActions(inner) {
  var out = { primary: [], menu: [] };
  if (!state.session || !inner) return out;
  var decision = innerDecision(inner), approves = isApprover(inner);
  var approvers = inner.approvers || {};
  var review = !!inner.reviewable, ref = innerRef(inner);

  if (decision === "open") {
    out.primary.push({ action: "approve_open", label: t("inner.action.open"), primary: true });
    out.primary.push({
      action: "refuse_open", label: t("inner.action.refuse"), danger: true,
      sheet: {
        title: t("inner.action.refuse_title", { ref: ref }), text: t("inner.action.refuse_text"),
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
        title: t("inner.action.approve_now_title", { ref: ref }), text: t("inner.action.approve_now_text"),
        confirm: t("inner.action.approve")
      }
    });
  }
  if (isLive(inner) && approves) {
    out.menu.push({
      action: "interrupt", label: t("inner.action.interrupt"),
      sheet: {
        title: t("inner.action.interrupt_title", { ref: ref }), text: t("inner.action.interrupt_text"),
        confirm: t("inner.action.interrupt"), reason: t("inner.action.why")
      }
    });
    out.menu.push({
      action: "abandon", label: t("inner.action.abandon"), danger: true,
      sheet: {
        title: t("inner.action.abandon_title", { ref: ref }), text: t("inner.action.abandon_text"),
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
  var events = (inner && inner.events) || [], start = 0;
  events.forEach(function (event, i) { if (event.event === "open") start = i; });
  var waiting = innerDecision(inner) === "close";
  return events.slice(start).map(function (event, i) {
    var at = start + i;
    var text = journalText(event, name);
    if (!text) return null;
    var edits = event.edits && Object.keys(event.edits).length ? event.edits : null;
    if (edits) {
      text += " " + t("inner.edited_by", {
        who: event.edited_by_name || event.by_name || t("inner.someone"), fields: Object.keys(edits).join(", ")
      });
    }
    return {
      key: at + ":" + event.event, time: event.time || 0, text: text, reason: event.reason || null,
      proposal: waiting && event.event === "finish" && at === events.length - 1, edits: edits
    };
  }).filter(Boolean);
}

/* The line of an event of a journal, null for one the thread does not tell (the opening of an open workshop). */
function journalText(event, name) {
  if (event.event === "open") return event.status === "proposed" ? t("inner.journal.opening") : null;
  var who = event.by === AGENT_ACTOR ? name : (event.by_name || event.by || null);
  return (who && label("inner.journal", event.event + "_by", null, { who: who })) || label("inner.journal", event.event, null);
}

/* What the end of `inner` says in its thread, null while it is not over. */
export function endText(inner) {
  return inner && CLOSED_INNER.indexOf(inner.status) !== -1 ? label("inner.end", inner.status, null) : null;
}

/* The message preparing the resumption of the closed workshop `inner` in its channel (the assistant opens it again on
   the same subject, by its name : the word « workshop » is the interface's, never hers), null while it is live or once
   its channel waits for another workshop. */
export function resumeText(inner) {
  if (!inner || CLOSED_INNER.indexOf(inner.status) === -1 || liveInnerOf(inner.channel)) return null;
  return t("inner.resume_message", { name: inner.name || inner.inner });
}

/* The chip of a decision. */
export function actionButton(entry, onClick) {
  var node = el("button", "chip" + (entry.primary ? " chip--accent chip--solid" : "") + (entry.danger ? " chip--danger" : ""), entry.label);
  node.type = "button";
  node.addEventListener("click", onClick);
  return node;
}
