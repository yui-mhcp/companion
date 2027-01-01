/*
 * The messages of the exchanges, as bubbles of the same bounded width : the user's on the right, the answers of the
 * assistant on the left, introduced by its avatar (their wide blocks — code, tables — scroll inside the bubble). In a
 * room, the messages of the other members are on the left too, under the name of their author. Those of an agent of a
 * workshop read like the answers of the assistant, under its name and the tag « agent ».
 *
 * Each builder fills the emptied node of its message (see keyed.js).
 */
import { documentChip, el, iconBox, iconButton, nest, plainButton, tag } from "../../core/dom.js";
import { errorText } from "../../core/errors.js";
import { t } from "../../core/i18n.js";
import { renderMarkdown } from "../../core/markdown.js";
import { isAborted, isFinal } from "../../net/protocol.js";
import { progressOfProfile } from "../../state/progress.js";
import { state, isMine } from "../../state/store.js";
import { userMessageOf } from "../../state/thread.js";
import { agentName, isAgent } from "../inner.js";
import { loadingNode } from "./loading.js";

const COPIED_DELAY = 1500;
// the failures sending the message again would not change
const NO_RETRY = ["unauthorized", "locked"];

/* The bubble of a text in Markdown, « Copy » under it once it is `complete`. */
function markdownNodes(text, complete) {
  return [nest("div", "msg__body md", [renderMarkdown(text)]), complete && copyActions(text)];
}

function copyActions(text) {
  const copy = iconButton("copy", t("common.copy"), null, () => {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(() => {
      copy.lastChild.textContent = t("common.copied");
      setTimeout(() => { copy.lastChild.textContent = t("common.copy"); }, COPIED_DELAY);
    }).catch(() => {});
  });
  return nest("div", "msg__actions", [copy]);
}

/* The attachments of a user message : its images (thumbnails), its documents (chips, by their `files`). */
function attachmentsNode(message, onImage) {
  return nest("div", "msg__images", message.attachments.map((id) => {
    const file = message.files.find((other) => other.id === id);
    if (file && file.kind === "document") return documentChip(file.name, "/files/" + id);
    const src = state.uploads[id] || "/files/" + id, img = el("img");
    const node = plainButton(null, "msg__image", () => { onImage(src); });
    node.setAttribute("aria-label", t("common.enlarge_image"));
    img.src = src;
    img.alt = t("common.image");
    img.loading = "lazy";
    img.onerror = () => { node.classList.add("is-missing"); };
    node.appendChild(img);
    return node;
  }));
}

function voiceBadge() {
  const badge = iconBox("msg__voice", "mic");
  badge.setAttribute("role", "img");    // an aria-label is only read on an element with a role
  badge.setAttribute("aria-label", t("thread.voice_message"));
  return badge;
}

/* The message of a user ; `first` : it opens the run of messages of its author. */
export function userMessage(nodes, exchange, message, first, options) {
  const voice = exchange.modality === "voice", mine = isMine(message), agent = !mine && isAgent(message.userId);
  const sig = [message.text, voice, message.attachments, message.files, exchange.outbox, mine, message.user, first];
  return nodes.get(exchange.id + "/user", sig, (node) => {
    node.className = "msg " + (mine ? "msg--user" : agent ? "msg--bot msg--agent" : "msg--other") + (exchange.outbox ? " is-pending" : "");
    const author = !mine && first && el("div", "msg__author msg__author--member",
      agent ? agentName(message.user || message.userId) : message.user || message.userId);
    if (author && agent) {
      const mark = tag(t("common.agent"));
      mark.classList.add("msg__agent");
      author.appendChild(mark);
    }
    node.append(...[
      author,
      message.attachments.length && attachmentsNode(message, options.onImage),
      // an agent writes Markdown, like the assistant : its reports (lists, code) read as they were written
      ...(message.text && agent ? markdownNodes(message.text, true) : []),
      message.text && !agent && nest("div", "msg__bubble", [voice && voiceBadge(), el("span", "msg__text", message.text)])
    ].filter(Boolean));
  });
}

/* An answer of the assistant ; `first` : the avatar introduces it, `speaking` : its audio is playing. */
export function botMessage(nodes, exchange, message, first, speaking, options) {
  const interrupted = isAborted(exchange.status) && !message.final;
  const sig = [message.text, message.final, first, speaking, interrupted];
  return nodes.get(exchange.id + "/assistant/" + message.index, sig, (node, previous) => {
    node.className = "msg msg--bot" + (message.final ? "" : " is-streaming")
      + (speaking ? " is-speaking" : "") + (interrupted ? " is-interrupted" : "");
    if (first) {
      const avatar = el("img");
      avatar.src = options.icon;
      avatar.alt = "";
      node.appendChild(nest("div", "msg__author", [avatar, options.name]));
    }
    node.append(...markdownNodes(message.text, message.final).filter(Boolean));
    // an answer seen streaming here is complete : tell it to the screen readers
    if (message.final && previous && !previous[1]) options.announcer.textContent = message.text;
  });
}

/* What the assistant is doing while its answer waits, as a sentence : « Totoro is reading report.pdf — 7/15… ». */
function activityText(activity) {
  if (activity.action !== "reading") return t(activity.action === "closing" ? "thread.activity_closing" : "thread.activity_working");
  const target = activity.target ? activity.target.split("/").pop() : "", total = activity.total;
  if (!total) return t(target ? "thread.activity_reading" : "thread.activity_reading_unnamed", { target });
  return t(target ? "thread.activity_reading_progress" : "thread.activity_reading_unnamed_progress", {
    target, done: Math.min(activity.done || 0, total), total
  });
}

/* What happens to an exchange beyond its messages : [kind, text], null when nothing is to be said. */
function progressOf(exchange, hasAnswer) {
  const { status, activity } = exchange;
  if (exchange.outbox) {
    return ["pending", t(state.server === "booting" ? "thread.pending_booting"
      : state.server === "off" ? "thread.pending_off" : "common.sending")];
  }
  if (status === "error") return ["error", errorText(exchange.errorCode, null, "thread.no_answer")];
  if (isAborted(status)) return ["interrupted", t(status === "superseded" ? "thread.superseded" : "thread.interrupted")];
  if (status === "queued") {
    return ["waiting", activity && activity.action === "in_inner"
      ? t("thread.queued_inner", { name: activity.target || "" }) : t("thread.queued")];
  }
  if (isFinal(status) || exchange.restored) return null;
  if (activity) return ["activity", activityText(activity)];
  return hasAnswer ? null : ["typing", ""];
}

/* The line under an exchange : waiting, its models loading, thinking, doing something, failed (with a retry), interrupted ; null : none. */
export function progressNode(nodes, exchange, hasAnswer, options) {
  const progress = progressOf(exchange, hasAnswer), user = userMessageOf(exchange);
  if (!progress) return null;
  const [kind, text] = progress;
  const loading = kind === "typing" ? progressOfProfile(exchange.modality) : null;
  if (loading) return loadingNode(nodes, exchange.id + "/meta", loading, options.announcer);
  const retry = kind === "error" && exchange.modality === "text" && !!user && isMine(user) && !NO_RETRY.includes(exchange.errorCode);
  return nodes.get(exchange.id + "/meta", [kind, text, retry], (node) => {
    node.className = "meta meta--" + kind;
    if (kind === "typing") {
      node.setAttribute("role", "img");
      node.setAttribute("aria-label", t("thread.preparing"));
      node.append(el("span"), el("span"), el("span"));
      return;
    }
    node.removeAttribute("role");
    node.removeAttribute("aria-label");
    node.appendChild(el("span", null, text));
    if (retry) node.appendChild(iconButton("retry", t("common.retry"), null, () => { options.onRetry(exchange); }));
  });
}
