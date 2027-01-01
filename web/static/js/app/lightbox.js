/*
 * An enlarged image of the thread : a modal dialog, the focus moves to its close button, stays there (Tab), and goes back
 * to the thumbnail that opened it.
 */
import { $ } from "../core/dom.js";

export class Lightbox {
  /* onChange() : it was opened or closed. */
  constructor(onChange) {
    this.root = $("lightbox");
    this.onChange = onChange;
    this.opener = null;
    this.root.addEventListener("click", () => { this.close(); });
  }

  isOpen() { return !this.root.hidden; }

  open(src) {
    this.opener = document.activeElement;
    $("lightbox-img").src = src;
    this.root.hidden = false;
    $("lightbox-close").focus();
    this.onChange();
  }

  close() {
    if (!this.isOpen()) return;
    this.root.hidden = true;
    if (this.opener && document.contains(this.opener)) this.opener.focus();
    this.opener = null;
    this.onChange();
  }

  /* A key pressed while it is open. */
  onKey(e) {
    if (e.key === "Escape") this.close();
    else if (e.key === "Tab") { e.preventDefault(); $("lightbox-close").focus(); }
  }
}
