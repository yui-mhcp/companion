/* What the 3D avatar is told of the conversation on screen (see `tell` of avatar/director.js). */
import { $ } from "../core/dom.js";
import { isAborted, isFinal } from "../net/protocol.js";
import { progressOfProfile } from "../state/progress.js";
import { state, TEXT } from "../state/store.js";
import { currentExchange, exchangeOf, messagesOf, userMessageOf } from "../state/thread.js";
import { app } from "./app.js";

/* `running` : our exchange in progress, `text` : what was answered so far. */
function moodOf(running, text) {
  if (state.recording) return "listening";
  if (app.player.playing()) return "speaking";
  if (running) {
    const action = running.activity ? running.activity.action : null;
    if (action === "reading") return "reading";
    // it waits for another conversation or for its models, maybe for long
    if (action === "waiting" || action === "in_inner" || (!text && progressOfProfile(running.modality))) return "idle";
    return text ? "writing" : "thinking";
  }
  return state.mode === TEXT && document.activeElement === $("input") && app.composer.text() ? "listening" : "idle";
}

export function avatarState() {
  let last = state.current ? exchangeOf(state.current) : null, running = currentExchange();
  if (last && (last.outbox || last.restored)) last = null;
  if (running && running.outbox) running = null;
  const question = last && userMessageOf(last);
  const answers = last ? messagesOf(last).filter((message) => message.role === "assistant") : [];
  const text = answers.map((message) => message.text || "").join("\n").trim();
  return {
    mood: moodOf(running, text),
    awake: state.session ? true : state.server === "off" || state.server === "booting" ? false : null,
    stirring: state.server === "booting",
    exchange: last ? last.id : null,
    message: (question && question.text) || "",
    text,
    outcome: !last || !isFinal(last.status) ? null
      : last.status === "error" ? "failed" : isAborted(last.status) ? "aborted" : "done"
  };
}
