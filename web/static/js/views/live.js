/*
 * What a tool shows beside the thread on screen : the workshop on screen (`display` : a draft, a board, while it lives),
 * or a call of the assistant (the weather it read), which the user may close.
 *
 * One element, two layouts chosen by the width left to the thread and to it (a container query of css/live.css), told to
 * the script by `--live-layout` :
 *   - `pane`  : a column on the right of the thread, open until the user folds it (remembered). Folded, it is the
 *               strip, which opens it again ;
 *   - `strip` : one line under the header (the `summary`), unfolded over the thread, folded again by Escape or a
 *               touch elsewhere. A dot tells a version not seen yet.
 *
 * Its content is a list of blocks (views/blocks.js), whatever the tool. It is built again only when it changed, its
 * scroll kept.
 */
import { el } from "../core/dom.js";
import { t } from "../core/i18n.js";
import { renderBlocks } from "./blocks.js";
import { actionButton } from "./inner.js";

/*
 * nodes : {root, bar, close, title, summary, body, foot, container} ; options : {closed() / setClosed(bool) (the
 * preference), onImage(src), onAction(entry), onClose() (the view of a call closed), onLayout() (the layout changed),
 * announce(text)}.
 */
export class LiveView {
  constructor(nodes, options) {
    this.nodes = nodes;
    this.options = options;
    this.key = null;          // the view shown
    this.sig = null;          // the signature of what is built
    this.footSig = null;
    this.unfolded = false;    // the strip, for the view on screen
    this.seen = {};           // key -> the signature last seen by the user
    this.images = {};         // upload id -> its node, kept from a version to the next (no flash, the scroll holds)
    this.layout = null;
    this.asked = null;        // the view the user asked to open, for the next render
    nodes.bar.addEventListener("click", () => { this.toggle(); });
    nodes.close.addEventListener("click", () => { options.onClose(); });
    document.addEventListener("click", (e) => {
      if (this.unfolded && !nodes.root.contains(e.target) && !e.target.closest(".lightbox, .view-chip")) this.fold();
    });
    new ResizeObserver(() => {
      if (!nodes.root.hidden && this.readLayout() !== this.layout) options.onLayout();
    }).observe(nodes.container);
  }

  readLayout() {
    return getComputedStyle(this.nodes.root).getPropertyValue("--live-layout").trim() === "pane" ? "pane" : "strip";
  }

  /* Whether the column is open beside the thread (it then carries the decisions of the workshop). */
  isPane() {
    return !this.nodes.root.hidden && this.layout === "pane" && !this.options.closed();
  }

  /* Opens the view `key`, whatever the layout (the user asked for it). */
  open(key) {
    this.asked = key;
    if (this.options.closed()) this.options.setClosed(false);
    this.options.onLayout();
  }

  toggle() {
    if (this.layout === "pane") this.options.setClosed(!this.options.closed());
    else this.unfolded = !this.unfolded;
    this.options.onLayout();
  }

  /* Folds the strip : whether it was unfolded. */
  fold() {
    if (!this.unfolded) return false;
    const focused = this.nodes.body.contains(document.activeElement);
    this.unfolded = false;
    this.options.onLayout();
    if (focused) this.nodes.bar.focus();
    return true;
  }

  /* `view` : what to show ({key, display, fresh (not seen before), closable}, null : nothing) ; `actions` : the decisions of
     the workshop on screen, under `text`. */
  render(view, actions, text) {
    const nodes = this.nodes, display = view && view.display;
    const shown = !!(display && display.blocks && display.blocks.length);
    nodes.root.hidden = !shown;
    if (!shown || view.key !== this.key) this.unfolded = false;
    if (!shown) {
      this.key = this.sig = this.footSig = null;
      this.images = {};
      nodes.body.textContent = nodes.foot.textContent = "";
      return;
    }
    this.layout = this.readLayout();
    if (this.asked === view.key) this.unfolded = this.layout === "strip";
    this.asked = null;
    nodes.close.hidden = !view.closable;
    const closed = this.options.closed(), open = this.layout === "pane" ? !closed : this.unfolded;
    nodes.root.classList.toggle("is-closed", closed);
    nodes.root.classList.toggle("is-unfolded", this.unfolded);
    nodes.bar.setAttribute("aria-expanded", open ? "true" : "false");

    const sig = JSON.stringify(display), same = view.key === this.key;
    if (!same || sig !== this.sig) {
      this.build(display, same);
      if (same) this.options.announce(t("live.updated"));
      this.key = view.key;
      this.sig = sig;
    }
    if (open || (this.seen[view.key] === undefined && !view.fresh)) this.seen[view.key] = sig;
    nodes.root.classList.toggle("is-new", this.seen[view.key] !== sig);
    this.renderFoot(view.key, this.isPane() ? actions : [], text);
  }

  build(display, keepScroll) {
    const nodes = this.nodes, top = keepScroll ? nodes.body.scrollTop : 0;
    nodes.title.textContent = display.title || t("live.title");
    nodes.summary.textContent = display.summary || "";
    nodes.body.textContent = "";
    this.images = renderBlocks(nodes.body, display.blocks, { onImage: this.options.onImage, images: this.images });
    nodes.body.scrollTop = top;
  }

  renderFoot(key, actions, text) {
    const foot = this.nodes.foot;
    const sig = [key, text].concat(actions.map((entry) => entry.label)).join("|");
    foot.hidden = !actions.length;
    if (this.footSig === sig) return;
    this.footSig = sig;
    foot.textContent = "";
    if (!actions.length) return;
    foot.appendChild(el("p", "live__decision", text));
    const row = el("div", "live__actions");
    actions.forEach((entry) => {
      row.appendChild(actionButton(entry, () => { this.options.onAction(entry); }));
    });
    foot.appendChild(row);
  }
}
