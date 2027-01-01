/*
 * The thread : the messages of the exchanges (messages.js), the notices and the boundaries of the sessions, in arrival
 * order ; what the workshops put in it (workshop.js), the lines of the journal of the one on screen placed between its
 * exchanges by their time. What the calls of an exchange showed (its `displays`) has a chip each under its answer, which
 * shows it again beside the thread (views/live.js).
 *
 * Rendered incrementally (keyed.js), it follows its bottom unless the user scrolled up.
 */
import { el, iconButton, nest } from "../../core/dom.js";
import { dateText, t } from "../../core/i18n.js";
import { displayKey } from "../../state/displays.js";
import { state } from "../../state/store.js";
import { messagesOf } from "../../state/thread.js";
import { KeyedNodes } from "./keyed.js";
import { botMessage, progressNode, userMessage } from "./messages.js";
import { activityLine, journalLine, resumeLine, workshopCard, workshopEnd, workshopHead } from "./workshop.js";

const NEAR_BOTTOM = 60;     // px

/* « Session over · Thu, Nov 6, 18:57 » : `end` in seconds (the last activity of the session). */
function separatorText(end) {
  if (!end) return t("thread.session_over");
  return t("thread.session_over_at", { date: dateText(end, {
    weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"
  }) });
}

/*
 * options :
 *   - name, icon      : the assistant (its avatar introduces its answers)
 *   - hint()          : the text of an empty thread
 *   - inner(name)     : the workshop `name` of the channel on screen : {title, ref (how a sentence names it), status, kind,
 *                       known, decisions : [entries of views/inner.js]}
 *   - workshop()      : the workshop on screen, null in a channel : {title, kind (what it is), members,
 *                       hint (how to address its members, null : none), activity (what an agent is
 *                       doing, null : nothing), journal : [entries of `journalEntries`], end : the text
 *                       of its end, null while it goes on, resume (whether it may be resumed)}
 *   - display()       : the key of the view of a call on screen (null : none), onDisplay(key)
 *   - onRetry(exchange), onImage(src), onScroll(atBottom), onInner(name), onInnerAction(name, entry), onBack(),
 *     onResume() (the button « Resume » of a closed workshop)
 *   - announcer       : an aria-live element, told the complete answers
 */
export class ThreadView {
  constructor(scroller, container, options) {
    this.scroller = scroller;
    this.container = container;
    this.options = options;
    this.nodes = new KeyedNodes(container);
    this.empty = null;
    // Whether the thread follows its bottom (a streamed answer, a new message) : an intent, not a
    // measure taken at each render — a render grows the streamed answer in place, and a smooth
    // scroll is not at the bottom yet. Left when the reader scrolls up, back once at the bottom.
    this.follow = true;
    this.lastTop = scroller.scrollTop;
    scroller.addEventListener("scroll", () => {
      const top = scroller.scrollTop;
      // `distance() > 1` : the rubber band of iOS bounces back up from below the bottom
      if (top < this.lastTop && this.distance() > 1) this.follow = false;
      else if (this.atBottom()) this.follow = true;
      this.lastTop = top;
      this.options.onScroll(this.atBottom());
    }, { passive: true });
    // the visible height changes (on-screen keyboard, growing composer, banner) or the content grows
    // outside of a render (fonts) : a thread following its bottom stays there
    const observer = new ResizeObserver(() => { if (this.follow) this.scrollToBottom(false); });
    observer.observe(scroller);
    observer.observe(container);
  }

  /* The distance (px) between the bottom of the visible part and the bottom of the thread. */
  distance() {
    const { scrollHeight, scrollTop, clientHeight } = this.scroller;
    return scrollHeight - scrollTop - clientHeight;
  }

  atBottom() { return this.distance() < NEAR_BOTTOM; }

  scrollToBottom(smooth) {
    this.follow = true;
    this.scroller.scrollTo({ top: this.scroller.scrollHeight, behavior: smooth ? "smooth" : "auto" });
    // an instant scroll is already applied : its own (async) scroll event must not read as going up
    if (!smooth) this.lastTop = this.scroller.scrollTop;
  }

  /* The next render ends at the bottom, wherever the reader was. */
  followBottom() { this.follow = true; }

  /* `speaking` : the exchange whose audio is playing (null : none). */
  render(speaking) {
    const elements = this.build(speaking);
    if (!elements.length) return this.showEmpty();
    this.nodes.show(elements);
    if (this.follow) this.scrollToBottom(false);
    this.options.onScroll(this.atBottom());
  }

  /* The elements of the thread, in order (created or updated, not yet attached). */
  build(speaking) {
    const { nodes, options } = this, out = [], workshop = options.workshop();
    const journal = workshop ? workshop.journal.slice() : [];
    let lastAuthor = null;            // the name of a member opens its run of messages

    // the lines of the journal of the workshop on screen that happened before `time`
    const journalUntil = (time) => {
      while (journal.length && journal[0].time <= time) {
        out.push(journalLine(nodes, journal.shift()));
        lastAuthor = null;
      }
    };

    if (workshop) out.push(workshopHead(nodes, workshop));
    state.items.forEach((item) => {
      if (item.kind !== "exchange") {
        lastAuthor = null;
        out.push(item.kind === "separator" ? this.separatorNode(item) : this.noticeNode(item));
        return;
      }
      const exchange = state.exchanges[item.id];
      if (!exchange) return;
      journalUntil(exchange.created || 0);
      if (exchange.resumes) {
        out.push(resumeLine(nodes, exchange, options.inner(exchange.resumes), options));
        lastAuthor = null;
      }
      const messages = messagesOf(exchange), answers = messages.filter((message) => message.role !== "user");
      messages.forEach((message) => {
        if (message.role === "user") {
          const author = message.userId || null;
          out.push(userMessage(nodes, exchange, message, author !== lastAuthor, options));
          lastAuthor = author;
        } else {
          out.push(botMessage(nodes, exchange, message, message === answers[0], speaking === exchange.id, options));
          lastAuthor = null;
        }
      });
      if (exchange.displays.length) out.push(this.viewsNode(exchange));
      if (exchange.opens) out.push(workshopCard(nodes, exchange, options.inner(exchange.opens), options));
      out.push(progressNode(nodes, exchange, answers.length > 0, options));
    });
    journalUntil(Infinity);
    if (workshop && workshop.activity) out.push(activityLine(nodes, workshop.activity));
    if (workshop && workshop.end) out.push(workshopEnd(nodes, workshop.end, workshop.resume, options));
    return out.filter(Boolean);
  }

  separatorNode(item) {
    const label = separatorText(item.end);
    return this.nodes.get("separator/" + item.key, [label], (node) => {
      node.className = "separator";
      node.setAttribute("role", "separator");
      node.setAttribute("aria-label", label);
      node.appendChild(el("span", null, label));
    });
  }

  noticeNode(item) {
    return this.nodes.get("notice/" + item.key, [item.text], (node) => {
      node.className = "notice";
      node.textContent = item.text;
    });
  }

  /* What the calls of an exchange showed : a chip each, the one on screen marked. */
  viewsNode(exchange) {
    const { options } = this, shown = options.display();
    const views = exchange.displays.map((record, i) => {
      const key = displayKey(exchange.id, i);
      return { key, title: record.display.title || t("live.title"), shown: key === shown };
    });
    return this.nodes.get(exchange.id + "/views", views, (node) => {
      node.className = "view-chips";
      node.append(...views.map((view) => {
        const chip = iconButton("view", view.title, "view-chip", () => { options.onDisplay(view.key); });
        chip.dataset.focus = view.key;
        chip.setAttribute("aria-label", t("live.show", { title: view.title }));
        chip.setAttribute("aria-pressed", view.shown ? "true" : "false");
        return chip;
      }));
    });
  }

  /* The welcome of an empty thread : the assistant and what to do. */
  showEmpty() {
    this.nodes.show([]);
    if (!this.empty) {
      const image = el("img");
      image.src = this.options.icon;
      image.alt = "";
      // in its frame : a theme may decorate it
      this.empty = nest("div", "thread__empty", [
        nest("span", "avatar", [image]), el("p", "thread__empty-title", this.options.name), el("p", "thread__empty-hint")
      ]);
    }
    this.empty.lastChild.textContent = this.options.hint();
    this.container.appendChild(this.empty);
  }
}
