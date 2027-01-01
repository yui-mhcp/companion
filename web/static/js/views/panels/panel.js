/*
 * A full-screen panel over the app, its bar (the way back, its title, its status, its refresh button) and its body.
 *
 * Opening one pushes its `hash` in the history (the back button closes it), the rest of the app is inert while it is open,
 * and the focus goes back to `returnFocus` once it is closed. What a panel shows lives in it only : forgotten when it
 * closes, never in the state of the client nor its mirror.
 *
 * A subclass gives :
 *   - reset()     : its state, forgotten (called at its creation, when it opens and when it closes)
 *   - load()      : reads what it shows (called when it opens and by its refresh button)
 *   - signature() : what its body depends on besides its own state (told by `changed`)
 *   - build(body) : fills the emptied body
 *   - escape()    : whether Escape was used by something in it (else it closes the panel)
 */
import { el, roundButton } from "../../core/dom.js";
import { t } from "../../core/i18n.js";

export class Panel {
  /*
   * id : its id, the prefix of those of its parts and the key of its entry in the history ;
   * options : {app (the element made inert), hash, title, closeLabel, refreshLabel (none : no refresh button), className,
   * returnFocus}
   */
  constructor(id, options) {
    this.id = id;
    this.options = options;
    this.version = 0;
    this.sig = null;

    const part = (name, node) => { node.id = id + "-" + name; return node; };
    this.root = el("section", "panel" + (options.className ? " " + options.className : ""));
    this.root.id = id;
    this.root.hidden = true;
    this.root.setAttribute("role", "dialog");
    this.root.setAttribute("aria-modal", "true");
    this.root.setAttribute("aria-labelledby", id + "-title");

    this.closeButton = part("close", roundButton("back", options.closeLabel, () => { this.leave(); }));
    this.title = part("title", el("h1", "panel__title", options.title));
    this.status = part("status", el("span", "panel__status"));
    this.status.setAttribute("aria-live", "polite");
    this.refreshButton = options.refreshLabel
      ? part("refresh", roundButton("refresh", options.refreshLabel, () => { this.load(); })) : null;
    this.body = part("body", el("div", "panel__body"));

    const bar = el("header", "panel__bar"), heading = el("div", "panel__heading");
    heading.append(this.title, this.status);
    bar.append(this.closeButton, heading);
    if (this.refreshButton) bar.appendChild(this.refreshButton);
    this.root.append(bar, this.body);
    document.body.appendChild(this.root);

    this.root.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      if (!this.escape()) this.leave();
    });
    // the back button : its entry is left, the panel closes
    window.addEventListener("popstate", () => { if (!this.inHistory()) this.close(); });
    // it never survives a reload : the entry the page was loaded with is dropped
    if (location.hash === options.hash) this.dropEntry();
    this.reset();
  }

  reset() {}

  load() {}

  signature() { return []; }

  build() {}

  escape() { return false; }

  isOpen() { return !this.root.hidden; }

  inHistory() { return !!(history.state && history.state[this.id]); }

  dropEntry() { history.replaceState(null, "", location.pathname + location.search); }

  /* Open the panel ; `prepare()` sets what it shows, once its state is reset. */
  open(prepare) {
    if (this.isOpen()) return;
    this.reset();
    if (prepare) prepare();
    this.root.hidden = false;
    this.options.app.inert = true;
    history.pushState({ [this.id]: true }, "", this.options.hash);
    this.closeButton.focus();
    this.load();
    this.changed();
  }

  /* Leave the panel (its button, Escape) : its entry is left by the history (`popstate` closes it), else directly. */
  leave() {
    if (this.inHistory()) history.back();
    else this.close();
  }

  /* Close the panel (its entry, when current, is replaced). */
  close() {
    if (!this.isOpen()) return;
    this.root.hidden = true;
    this.reset();
    this.sig = null;
    this.body.textContent = "";
    this.options.app.inert = false;
    if (this.inHistory()) this.dropEntry();
    if (this.options.returnFocus) this.options.returnFocus.focus();
  }

  /* Its own state changed. */
  changed() {
    this.version++;
    this.render();
  }

  /* Rendered as a whole when something changed : the scroll and the field being typed are kept. */
  render() {
    if (!this.isOpen()) return;
    const sig = JSON.stringify([this.version, this.signature()]);
    if (sig === this.sig) return;
    this.sig = sig;

    const body = this.body, top = body.scrollTop, restore = keepFocus(body);
    body.textContent = "";
    try {
      this.build(body);
    } catch (err) {
      // a bug of the client, never a blank panel : what was built before the failure stays, the failure is said under it
      console.error("The panel " + this.id + " failed to render", err);
      body.appendChild(note(t("common.render_failed"), "error"));
    }
    body.scrollTop = top;
    restore();
  }
}

/* What gives the focus (and its selection) back to the named field of `body` that has it, once it is built again. */
function keepFocus(body) {
  const field = document.activeElement;
  if (!field || !field.name || !body.contains(field)) return () => {};
  const { name, selectionStart, selectionEnd } = field;
  return () => {
    const again = body.querySelector('[name="' + name + '"]');
    if (!again) return;
    again.focus({ preventScroll: true });
    if (typeof selectionStart === "number") again.setSelectionRange(selectionStart, selectionEnd);
  };
}

/* A line of a panel standing out : its kind `ok`, `error`, none (neutral). */
export function note(text, kind) { return el("p", "panel-note" + (kind ? " panel-note--" + kind : ""), text); }

/* What a panel says when it has nothing to show. */
export function empty(text) { return el("p", "panel-empty", text); }
