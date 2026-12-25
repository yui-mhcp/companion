/*
 * The thread : the messages of the exchanges and the notices, in arrival order.
 *
 * Rendered incrementally : each element is keyed (`exchange/role/index`, `exchange/meta`,
 * `notice/key`) and only rebuilt when its signature (its text and its flags) changes, so that a
 * streamed answer does not rebuild the whole thread — nor its Markdown, which is only rendered
 * again when its own text changes.
 *
 * Both sides are bubbles of the same bounded width : the user's on the right, the answers of the
 * assistant on the left, introduced by its avatar (their wide blocks — code, tables — scroll
 * inside the bubble). In a room, the messages of the other members are on the left too, under
 * the name of their author.
 *
 * What the calls of an exchange showed (its `displays`) has a chip each under its answer, which shows it again
 * beside the thread (views/live.js).
 *
 * The exchange whose turn opened an inner conversation (a workshop) ends with its card (its name,
 * its status, the way in and the decision it waits for from the user) ; an exchange held while the
 * assistant is in it says so ; the resumption after it opens with a line naming it. The thread of a
 * workshop starts with what it is and who takes part in it, tells its journal between its exchanges
 * (by time, a long reason and the edits of an approver folded), what its agents are doing while they
 * work, and ends, once it is over, with its outcome and the way back. The messages of an agent taking
 * part in it (an id `agent:…`) read like the answers of the assistant (Markdown, « Copy »), under its name
 * and the tag « agent ».
 */
import { state, displayKey, messagesOf, userMessageOf, isMine } from "../state.js";
import { isAborted, isFinal } from "../protocol.js";
import { renderMarkdown } from "../markdown.js";
import { documentChip, el } from "../dom.js";
import { errorText } from "../errors.js";
import { dateText, t } from "../i18n.js";
import { actionButton } from "./inner.js";

var COPY_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>';
var RETRY_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 3v6h6"/></svg>';
var MIC_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v4"/></svg>';
var VIEW_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M14 4v16"/></svg>';
var INNER_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M4 12h10M4 18h7"/><path d="M17 15l3 3-3 3"/></svg>';
var RESUME_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 14l-5-5 5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/></svg>';
// the prefix of the ids of the agents taking part in a workshop
var AGENT_PREFIX = "agent:";
// a reason of the journal longer than this (or on several lines) is folded (« Show the details »)
var REASON_FOLD = 160;

/* « Session over · Thu, Nov 6, 18:57 » : `end` in seconds (the last activity of the session). */
export function separatorText(end) {
  if (!end) return t("thread.session_over");
  return t("thread.session_over_at", { date: dateText(end, {
    weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"
  }) });
}

/*
 * options :
 *   - name, icon      : the assistant (its avatar introduces its answers)
 *   - hint()          : the text of an empty thread
 *   - inner(name)     : the workshop `name` of the channel on screen : {title, ref (how a sentence names it), status, kind, known,
 *                       decisions : [entries of inner.js]}
 *   - workshop()      : the workshop on screen, null in a channel : {title, kind (what it is), members,
 *                       hint (how to address its members, null : none), activity (what an agent is
 *                       doing, null : nothing), journal : [entries of `journalEntries`], end : the text
 *                       of its end, null while it goes on, resume}
 *   - display()       : the key of the view of a call on screen (null : none), onDisplay(key)
 *   - onRetry(exchange), onImage(src), onScroll(atBottom), onInner(name), onInnerAction(name, entry), onBack(),
 *     onResume() (the button « Resume » of a closed workshop)
 *   - announcer       : an aria-live element, told the complete answers
 */
export function ChatView(scroller, container, options) {
  this.scroller = scroller;
  this.container = container;
  this.options = options;
  this.nodes = {};                    // key -> {el, sig}
  this.empty = null;
  // Whether the thread follows its bottom (a streamed answer, a new message) : an intent, not a
  // measure taken at each render — a render grows the streamed answer in place, and a smooth
  // scroll is not at the bottom yet. Left when the reader scrolls up, back once at the bottom.
  this.follow = true;
  this.lastTop = scroller.scrollTop;
  var self = this;
  scroller.addEventListener("scroll", function () {
    var top = scroller.scrollTop;
    // `distance() > 1` : the rubber band of iOS bounces back up from below the bottom
    if (top < self.lastTop && self.distance() > 1) self.follow = false;
    else if (self.atBottom()) self.follow = true;
    self.lastTop = top;
    self.options.onScroll(self.atBottom());
  }, { passive: true });
  // the visible height changes (on-screen keyboard, growing composer, banner) or the content grows
  // outside of a render (fonts) : a thread following its bottom stays there
  if (window.ResizeObserver) {
    var observer = new ResizeObserver(function () { if (self.follow) self.scrollToBottom(false); });
    observer.observe(scroller);
    observer.observe(container);
  }
}

/* The distance (px) between the bottom of the visible part and the bottom of the thread. */
ChatView.prototype.distance = function () {
  var s = this.scroller;
  return s.scrollHeight - s.scrollTop - s.clientHeight;
};

ChatView.prototype.atBottom = function () { return this.distance() < 60; };

ChatView.prototype.scrollToBottom = function (smooth) {
  this.follow = true;
  this.scroller.scrollTo({ top: this.scroller.scrollHeight, behavior: smooth ? "smooth" : "auto" });
  // an instant scroll is already applied : its own (async) scroll event must not read as going up
  if (!smooth) this.lastTop = this.scroller.scrollTop;
};

/* The node of `key`, (re)built by `build(el)` when its signature changed. */
ChatView.prototype.node = function (key, sig, build) {
  var node = this.nodes[key];
  if (!node) {
    node = this.nodes[key] = { el: document.createElement("div"), sig: null };
    node.el.dataset.key = key;
  }
  if (node.sig !== sig) {
    var previous = node.sig;
    node.sig = sig;
    build(node.el, previous);
  }
  return node.el;
};

/* The attachments of a user message : its images (thumbnails), its documents (chips, by their `files`). */
ChatView.prototype.thumbnails = function (attachments, files) {
  var self = this, box = document.createElement("div");
  var kinds = {};
  (files || []).forEach(function (file) { kinds[file.id] = file; });
  box.className = "msg__images";
  attachments.forEach(function (id) {
    var file = kinds[id];
    if (file && file.kind === "document") { box.appendChild(documentChip(file.name, "/files/" + id)); return; }
    var src = state.uploads[id] || "/files/" + id;
    var button = document.createElement("button");
    button.type = "button";
    button.className = "msg__image";
    button.setAttribute("aria-label", t("common.enlarge_image"));
    var img = document.createElement("img");
    img.src = src;
    img.alt = t("common.image");
    img.loading = "lazy";
    img.onerror = function () { button.classList.add("is-missing"); };
    button.appendChild(img);
    button.addEventListener("click", function () { self.options.onImage(src); });
    box.appendChild(button);
  });
  return box;
};

ChatView.prototype.userNode = function (exchange, message, first) {
  var self = this, voice = exchange.modality === "voice", mine = isMine(message);
  var agent = !mine && !!message.userId && message.userId.indexOf(AGENT_PREFIX) === 0;
  var key = exchange.id + "/user";
  var names = (message.files || []).map(function (file) { return file.id + ":" + file.kind + ":" + file.name; });
  var sig = [
    message.text, voice, message.attachments.join(","), names.join(","), exchange.outbox, mine, message.user, first
  ].join("\u0001");
  return this.node(key, sig, function (el) {
    el.className = "msg " + (mine ? "msg--user" : agent ? "msg--bot msg--agent" : "msg--other")
      + (exchange.outbox ? " is-pending" : "") + (exchange.status === "heard" ? " is-heard" : "");
    el.textContent = "";
    if (!mine && first) {
      var author = document.createElement("div");
      author.className = "msg__author msg__author--member";
      if (agent) {
        author.textContent = capitalize(message.user || message.userId.slice(AGENT_PREFIX.length));
        var tag = document.createElement("span");
        tag.className = "tag msg__agent";
        tag.textContent = t("common.agent");
        author.appendChild(tag);
      } else {
        author.textContent = message.user || message.userId;
      }
      el.appendChild(author);
    }
    if (message.attachments.length) el.appendChild(self.thumbnails(message.attachments, message.files));
    if (message.text && agent) {
      // an agent writes Markdown, like the assistant : its reports (lists, code) read as they were written
      var body = document.createElement("div");
      body.className = "msg__body md";
      body.appendChild(renderMarkdown(message.text));
      el.appendChild(body);
      el.appendChild(copyActions(message.text));
    } else if (message.text) {
      var bubble = document.createElement("div");
      bubble.className = "msg__bubble";
      if (voice) {
        var badge = document.createElement("span");
        badge.className = "msg__voice";
        badge.innerHTML = MIC_ICON;     // a constant icon, never content
        badge.setAttribute("role", "img");    // an aria-label is only read on an element with a role
        badge.setAttribute("aria-label", t("thread.voice_message"));
        bubble.appendChild(badge);
      }
      var text = document.createElement("span");
      text.className = "msg__text";
      text.textContent = message.text;
      bubble.appendChild(text);
      el.appendChild(bubble);
    }
  });
};

ChatView.prototype.botNode = function (exchange, message, first, speaking) {
  var self = this, options = this.options;
  var interrupted = isAborted(exchange.status) && !message.final;
  var key = exchange.id + "/assistant/" + message.index;
  var sig = [message.text, message.final, first, speaking, interrupted].join("\u0001");
  return this.node(key, sig, function (el, previous) {
    el.className = "msg msg--bot" + (message.final ? "" : " is-streaming")
      + (speaking ? " is-speaking" : "") + (interrupted ? " is-interrupted" : "");
    el.textContent = "";

    if (first) {
      var author = document.createElement("div");
      author.className = "msg__author";
      var avatar = document.createElement("img");
      avatar.src = options.icon;
      avatar.alt = "";
      author.appendChild(avatar);
      author.appendChild(document.createTextNode(options.name));
      el.appendChild(author);
    }

    var body = document.createElement("div");
    body.className = "msg__body md";
    body.appendChild(renderMarkdown(message.text));
    el.appendChild(body);

    if (message.final) {
      el.appendChild(copyActions(message.text));

      // an answer seen streaming here is complete : tell it to the screen readers
      if (previous && previous.split("\u0001")[1] === "false" && options.announcer) {
        options.announcer.textContent = message.text;
      }
    }
  });
};

/* The actions under a complete answer : « Copy » its text. */
function copyActions(text) {
  var actions = document.createElement("div");
  actions.className = "msg__actions";
  var copy = document.createElement("button");
  copy.type = "button";
  copy.className = "chip";
  copy.innerHTML = COPY_ICON;     // a constant icon, never content
  copy.appendChild(el("span", null, t("common.copy")));
  copy.addEventListener("click", function () {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(function () {
      copy.lastChild.textContent = t("common.copied");
      setTimeout(function () { copy.lastChild.textContent = t("common.copy"); }, 1500);
    }).catch(function () {});
  });
  actions.appendChild(copy);
  return actions;
}

/* What the assistant is doing while its answer waits, as a sentence : « Totoro is reading report.pdf — 7/15… ». */
function activityText(activity) {
  var target = activity.target ? activity.target.split("/").pop() : "";
  if (activity.action === "reading") {
    var values = { target: target, done: Math.min(activity.done || 0, activity.total), total: activity.total };
    if (activity.total) return t(target ? "thread.activity_reading_progress" : "thread.activity_reading_unnamed_progress", values);
    return t(target ? "thread.activity_reading" : "thread.activity_reading_unnamed", values);
  }
  return t(activity.action === "closing" ? "thread.activity_closing" : "thread.activity_working");
}

/* What the calls of an exchange showed : a chip each, the one on screen marked. */
ChatView.prototype.viewsNode = function (exchange) {
  var options = this.options, shown = options.display();
  var views = exchange.displays.map(function (record, i) {
    var key = displayKey(exchange.id, i);
    return { key: key, title: record.display.title || t("live.title"), shown: key === shown };
  });
  return this.node(exchange.id + "/views", JSON.stringify(views), function (node, previous) {
    var focused = previous && node.contains(document.activeElement) ? document.activeElement.dataset.view : null;
    node.className = "view-chips";
    node.textContent = "";
    views.forEach(function (view) {
      var chip = el("button", "chip view-chip");
      chip.type = "button";
      chip.dataset.view = view.key;
      chip.innerHTML = VIEW_ICON;       // a constant icon, never content
      chip.appendChild(el("span", null, view.title));
      chip.setAttribute("aria-label", t("live.show", { title: view.title }));
      chip.setAttribute("aria-pressed", view.shown ? "true" : "false");
      chip.addEventListener("click", function () { options.onDisplay(view.key); });
      node.appendChild(chip);
      if (focused === view.key) chip.focus();
    });
  });
};

/* The card of the workshop an exchange opened : its name and its status, the way in, the decision it waits for from the
   user. */
ChatView.prototype.innerNode = function (exchange) {
  var options = this.options, name = exchange.opens, view = options.inner(name);
  var sig = JSON.stringify([view.title, view.status, view.kind, view.known, view.decisions.map(function (d) {
    return d.action + d.label;
  })]);
  return this.node(exchange.id + "/inner", sig, function (node) {
    node.className = "inner-card" + (view.decisions.length ? " is-waiting" : "");
    node.textContent = "";
    var head = el("div", "inner-card__head");
    var icon = el("span", "inner-card__icon");
    icon.innerHTML = INNER_ICON;        // a constant icon, never content
    head.appendChild(icon);
    head.appendChild(el("span", "inner-card__title", view.title));
    if (view.status) head.appendChild(el("span", "tag" + (view.kind ? " tag--" + view.kind : ""), view.status));
    node.appendChild(head);

    var row = el("div", "inner-card__row");
    view.decisions.forEach(function (entry) {
      row.appendChild(actionButton(entry, function () { options.onInnerAction(name, entry); }));
    });
    if (view.known) {
      var enter = el("button", "chip", t("inner.enter"));
      enter.type = "button";
      enter.addEventListener("click", function () { options.onInner(name); });
      row.appendChild(enter);
    }
    if (row.children.length) node.appendChild(row);
  });
};

/* The line opening the resumption of the channel after its workshop : its name and its outcome. */
ChatView.prototype.resumeNode = function (exchange) {
  var options = this.options, name = exchange.resumes, view = options.inner(name);
  // « Back from the workshop “x” », « Back from the workshop » until it has a name
  var label = t(view.status ? "inner.back_from_status" : "inner.back_from", { ref: view.ref, status: view.status });
  return this.node(exchange.id + "/resumes", [label, view.known].join("\u0001"), function (node) {
    node.className = "resume-line";
    node.textContent = "";
    var target = el(view.known ? "button" : "span", "resume-line__label" + (view.known ? " resume-line__link" : ""));
    if (view.known) {
      target.type = "button";
      target.setAttribute("aria-label", t("inner.back_from_open", { label: label }));
      target.addEventListener("click", function () { options.onInner(name); });
    }
    target.innerHTML = RESUME_ICON;     // a constant icon, never content
    target.appendChild(el("span", null, label));
    node.appendChild(target);
  });
};

/* The head of the thread of a workshop : what it is, its name, who takes part in it, how to address them. */
ChatView.prototype.headerNode = function (workshop) {
  var sig = JSON.stringify([workshop.title, workshop.kind, workshop.members, workshop.hint]);
  return this.node("inner/header", sig, function (node) {
    node.className = "inner-head";
    node.textContent = "";
    var head = el("div", "inner-card__head");
    var icon = el("span", "inner-card__icon");
    icon.innerHTML = INNER_ICON;        // a constant icon, never content
    head.appendChild(icon);
    var titles = el("div", "inner-head__titles");
    if (workshop.kind) titles.appendChild(el("span", "inner-head__kind", workshop.kind));
    titles.appendChild(el("span", "inner-card__title", workshop.title));
    head.appendChild(titles);
    node.appendChild(head);
    if (workshop.members) node.appendChild(el("p", "inner-head__members", workshop.members));
    if (workshop.hint) node.appendChild(el("p", "inner-head__hint", workshop.hint));
  });
};

/* A line of the journal of the workshop on screen : its reason under it (a long one folded), the edits of an approver
   folded (their differences). */
ChatView.prototype.journalNode = function (entry) {
  var sig = JSON.stringify([entry.text, entry.reason, entry.proposal, entry.edits]);
  return this.node("journal/" + entry.key, sig, function (node) {
    node.className = "journal" + (entry.proposal ? " journal--proposal" : "");
    node.textContent = "";
    node.appendChild(el("span", "journal__text", entry.text));
    var reason = entry.reason;
    if (reason && reason.length <= REASON_FOLD && reason.indexOf("\n") === -1) {
      node.appendChild(el("span", "journal__reason", t("common.quoted", { text: reason })));
    } else if (reason) {
      node.appendChild(foldNode(t("inner.show_detail"), reason));
    }
    if (entry.edits) {
      node.appendChild(foldNode(t("inner.show_edits"), Object.keys(entry.edits).map(function (key) {
        return entry.edits[key];
      }).join("\n")));
    }
  });
};

/* What an agent of the workshop on screen is doing, while it works. */
ChatView.prototype.activityNode = function (text) {
  return this.node("inner/activity", text, function (node) {
    node.className = "agent-activity";
    node.textContent = "";
    node.setAttribute("role", "status");
    node.appendChild(el("span", "agent-activity__dots"));
    node.appendChild(el("span", "agent-activity__text", text));
  });
};

/* The end of the workshop on screen : its outcome, the way back, and its resumption when it may be resumed. */
ChatView.prototype.endNode = function (text, resumable) {
  var options = this.options;
  return this.node("inner/end", JSON.stringify([text, !!resumable]), function (node) {
    node.className = "inner-end";
    node.textContent = "";
    node.appendChild(el("p", "inner-end__text", text));
    var back = el("button", "chip chip--accent chip--solid", t("header.back"));
    back.type = "button";
    back.addEventListener("click", function () { options.onBack(); });
    node.appendChild(back);
    if (resumable && options.onResume) {
      var resume = el("button", "chip", t("inner.resume"));
      resume.type = "button";
      resume.addEventListener("click", function () { options.onResume(); });
      node.appendChild(resume);
    }
  });
};

/* What happens to the exchange beyond its messages : waiting, thinking, doing something, failed, interrupted. */
ChatView.prototype.metaNode = function (exchange, hasAnswer) {
  var options = this.options, kind = null, text = "";
  var user = userMessageOf(exchange);

  if (exchange.outbox) {
    kind = "pending";
    text = t(state.server === "booting" ? "thread.pending_booting"
      : state.server === "off" ? "thread.pending_off" : "common.sending");
  } else if (exchange.status === "error") {
    kind = "error";
    text = errorText(exchange.errorCode, null, "thread.no_answer");
  } else if (isAborted(exchange.status)) {
    kind = "interrupted";
    text = t(exchange.status === "superseded" ? "thread.superseded" : "thread.interrupted");
  } else if (exchange.status === "queued") {
    kind = "waiting";
    var held = exchange.activity && exchange.activity.action === "in_inner";
    text = held ? t("thread.queued_inner", { name: exchange.activity.target || "" }) : t("thread.queued");
  } else if (exchange.activity && !isFinal(exchange.status) && !exchange.restored) {
    kind = "activity";
    text = activityText(exchange.activity);
  } else if (!isFinal(exchange.status) && !exchange.restored && !hasAnswer) {
    kind = "typing";
  }
  if (!kind) return null;

  var retry = kind === "error" && exchange.modality === "text" && user && isMine(user)
    && exchange.errorCode !== "unauthorized" && exchange.errorCode !== "locked";
  var sig = [kind, text, retry].join("\u0001");
  return this.node(exchange.id + "/meta", sig, function (node) {
    node.className = "meta meta--" + kind;
    node.textContent = "";
    if (kind === "typing") {
      node.setAttribute("role", "img");
      node.setAttribute("aria-label", t("thread.preparing"));
      for (var i = 0; i < 3; i++) node.appendChild(document.createElement("span"));
      return;
    }
    node.removeAttribute("role");
    node.removeAttribute("aria-label");
    var label = document.createElement("span");
    label.textContent = text;
    node.appendChild(label);
    if (retry) {
      var button = document.createElement("button");
      button.type = "button";
      button.className = "chip";
      button.innerHTML = RETRY_ICON;      // a constant icon, never content
      button.appendChild(el("span", null, t("common.retry")));
      button.addEventListener("click", function () { options.onRetry(exchange); });
      node.appendChild(button);
    }
  });
};

/* The elements of the thread, in order (created or updated, not yet attached). */
ChatView.prototype.build = function (speaking) {
  var self = this, out = [], lastAuthor = null;
  var workshop = this.options.workshop(), journal = workshop ? workshop.journal.slice() : [];

  // the lines of the journal of the workshop on screen that happened before `time`
  function journalUntil(time) {
    while (journal.length && (time === null || journal[0].time <= time)) {
      out.push(self.journalNode(journal.shift()));
      lastAuthor = null;
    }
  }

  if (workshop) out.push(this.headerNode(workshop));
  state.items.forEach(function (item) {
    if (item.kind === "exchange" && state.exchanges[item.id]) journalUntil(state.exchanges[item.id].created || 0);
    if (item.kind !== "exchange") lastAuthor = null;
    if (item.kind === "separator") {
      var label = separatorText(item.end);
      out.push(self.node("separator/" + item.key, label, function (el) {
        el.className = "separator";
        el.setAttribute("role", "separator");
        el.setAttribute("aria-label", label);
        el.textContent = "";
        var text = document.createElement("span");
        text.textContent = label;
        el.appendChild(text);
      }));
      return;
    }
    if (item.kind === "notice") {
      out.push(self.node("notice/" + item.key, item.text, function (el) {
        el.className = "notice";
        el.textContent = item.text;
      }));
      return;
    }

    var exchange = state.exchanges[item.id];
    if (!exchange) return;
    var first = true, hasAnswer = false;
    if (exchange.resumes) {
      out.push(self.resumeNode(exchange));
      lastAuthor = null;
    }

    messagesOf(exchange).forEach(function (message) {
      if (message.role === "user") {
        // the name of a member opens its run of messages
        var author = message.userId || null;
        out.push(self.userNode(exchange, message, author !== lastAuthor));
        lastAuthor = author;
      } else {
        lastAuthor = null;
        out.push(self.botNode(exchange, message, first, speaking === exchange.id));
        first = false;
        hasAnswer = true;
      }
    });

    if (exchange.displays.length) out.push(self.viewsNode(exchange));
    if (exchange.opens) out.push(self.innerNode(exchange));
    var meta = self.metaNode(exchange, hasAnswer);
    if (meta) out.push(meta);
  });
  journalUntil(null);
  if (workshop && workshop.activity) out.push(this.activityNode(workshop.activity));
  if (workshop && workshop.end) out.push(this.endNode(workshop.end, !!workshop.resume));
  return out;
};

ChatView.prototype.render = function (speaking) {
  var container = this.container;
  var elements = this.build(speaking);

  if (!elements.length) {
    this.nodes = {};
    if (!this.empty) {
      this.empty = document.createElement("div");
      this.empty.className = "thread__empty";
      // in its frame : a theme may decorate it
      var avatar = document.createElement("span");
      avatar.className = "avatar";
      var image = document.createElement("img");
      image.src = this.options.icon;
      image.alt = "";
      avatar.appendChild(image);
      var title = document.createElement("p");
      title.className = "thread__empty-title";
      var hint = document.createElement("p");
      hint.className = "thread__empty-hint";
      this.empty.appendChild(avatar);
      this.empty.appendChild(title);
      this.empty.appendChild(hint);
    }
    this.empty.children[1].textContent = this.options.name;
    this.empty.children[2].textContent = this.options.hint();
    if (container.firstChild !== this.empty || container.children.length !== 1) {
      container.textContent = "";
      container.appendChild(this.empty);
    }
    return;
  }

  var kept = {}, nodes = this.nodes;
  elements.forEach(function (el, i) {
    kept[el.dataset.key] = nodes[el.dataset.key];
    if (container.children[i] !== el) container.insertBefore(el, container.children[i] || null);
  });
  // drop what is not part of the thread anymore (the empty state, a cleared session)
  while (container.children.length > elements.length) container.removeChild(container.lastChild);
  this.nodes = kept;

  if (this.follow) this.scrollToBottom(false);
  this.options.onScroll(this.atBottom());
};

/* A text folded behind `summary` (kept as it is : its lines, its spaces). */
function foldNode(summary, text) {
  var box = el("details", "journal__fold");
  box.appendChild(el("summary", null, summary));
  box.appendChild(el("pre", "journal__pre", text));
  return box;
}

function capitalize(text) { return text ? text.charAt(0).toUpperCase() + text.slice(1) : text; }
