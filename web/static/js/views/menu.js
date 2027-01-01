/*
 * The menu of the header : the actions of the conversation on screen (a new conversation, the lock of
 * a room, the secondary decisions of a workshop) and the others (the theme, the text size, the machine
 * and its models). Its static items are `[data-action]` elements of the panel ; `render(items)`
 * shows / hides / labels them from what app/menu.js derived, `renderExtra` fills a section of the panel.
 */
import { el, plainButton } from "../core/dom.js";

export class Menu {
  constructor(button, panel, handlers) {
    this.button = button;
    this.panel = panel;

    button.addEventListener("click", (e) => {
      e.stopPropagation();
      this.toggle(panel.hidden);
    });
    panel.addEventListener("click", (e) => {
      const item = e.target.closest("[data-action]");
      if (!item || item.disabled) return;
      const action = item.dataset.action;
      // the text size is adjusted with the menu open, the other actions close it
      if (!action.startsWith("font")) this.toggle(false);
      if (handlers[action]) handlers[action]();
      // another text size : the menu grew or shrank around the button
      if (!panel.hidden) { this.fit(); item.scrollIntoView({ block: "nearest" }); }
    });
    window.addEventListener("resize", () => { if (!panel.hidden) this.fit(); });
    document.addEventListener("click", (e) => {
      if (!panel.hidden && !panel.contains(e.target)) this.toggle(false);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !panel.hidden) { this.toggle(false); button.focus(); }
    });
  }

  toggle(open) {
    this.panel.hidden = !open;
    this.button.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      this.fit();
      this.panel.scrollTop = 0;
      const first = this.panel.querySelector(".menu__extra:not([hidden]) button, [data-action]:not([hidden]):not(:disabled)");
      if (first) first.focus();
    }
  }

  /* Its height stops at the bottom of the screen : it scrolls beyond (`--menu-top` : its top, under a header growing with the text). */
  fit() {
    this.panel.style.setProperty("--menu-top", this.panel.offsetParent.getBoundingClientRect().bottom + "px");
  }

  /*
   * The items of the conversation on screen that are not static (the decisions of a workshop) in `container`, a section
   * of the panel : entries [{label, danger, onClick}], none : the section hidden.
   */
  renderExtra(container, entries) {
    // the actions follow the conversation on screen, the items are built again only when they change
    this.extra = entries;
    const sig = JSON.stringify(entries);
    container.hidden = !entries.length;
    if (this.extraSig === sig) return;
    this.extraSig = sig;
    container.replaceChildren(...entries.map((entry, i) => {
      return plainButton(entry.label, "menu__item" + (entry.danger ? " menu__item--danger" : ""), () => {
        this.toggle(false);
        this.extra[i].onClick();
      });
    }), ...(entries.length ? [el("hr", "menu__sep")] : []));
  }

  /* items : {action : {hidden, disabled, label}} (a missing entry leaves the item as it is) */
  render(items) {
    const panel = this.panel;
    Object.keys(items).forEach((action) => {
      const item = panel.querySelector('[data-action="' + action + '"]'), view = items[action];
      if (!item) return;
      item.hidden = !!view.hidden;
      item.disabled = !!view.disabled;
      if (view.label !== undefined) {
        const label = item.querySelector(".menu__label") || item;
        if (label.textContent !== view.label) label.textContent = view.label;
      }
    });
  }
}
