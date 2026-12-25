/*
 * The menu of the header : the actions of the conversation on screen (a new conversation, the lock of
 * a room, the secondary decisions of a workshop) and the others (the theme, the text size, the machine
 * and its models). Its static items are `[data-action]` elements of the panel ; `render(items)`
 * shows / hides / labels them from what main.js derived, `renderExtra` fills a section of the panel.
 */

export function Menu(button, panel, handlers) {
  var self = this;
  this.button = button;
  this.panel = panel;
  this.handlers = handlers;

  button.addEventListener("click", function (e) {
    e.stopPropagation();
    self.toggle(panel.hidden);
  });
  panel.addEventListener("click", function (e) {
    var item = e.target.closest("[data-action]");
    if (!item || item.disabled) return;
    var action = item.dataset.action;
    // the text size is adjusted with the menu open, the other actions close it
    if (action.indexOf("font") !== 0) self.toggle(false);
    if (handlers[action]) handlers[action]();
  });
  document.addEventListener("click", function (e) {
    if (!panel.hidden && !panel.contains(e.target)) self.toggle(false);
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !panel.hidden) { self.toggle(false); button.focus(); }
  });
}

Menu.prototype.toggle = function (open) {
  this.panel.hidden = !open;
  this.button.setAttribute("aria-expanded", open ? "true" : "false");
  if (open) {
    var first = this.panel.querySelector(".menu__extra:not([hidden]) button, [data-action]:not([hidden]):not(:disabled)");
    if (first) first.focus();
  }
};

/*
 * The items of the conversation on screen that are not static (the decisions of a workshop) in `container`, a section
 * of the panel : entries [{label, danger, onClick}], none : the section hidden.
 */
Menu.prototype.renderExtra = function (container, entries) {
  var self = this;
  var sig = entries.map(function (entry) { return (entry.danger ? "!" : "") + entry.label; }).join("|");
  container.hidden = !entries.length;
  if (container.dataset.sig === sig) {
    // the same items : their actions follow the conversation on screen
    Array.prototype.forEach.call(container.querySelectorAll("button"), function (item, i) { item.onclick = run(entries[i]); });
    return;
  }
  container.dataset.sig = sig;
  container.textContent = "";
  entries.forEach(function (entry) {
    var item = document.createElement("button");
    item.type = "button";
    item.className = "menu__item" + (entry.danger ? " menu__item--danger" : "");
    item.textContent = entry.label;
    item.onclick = run(entry);
    container.appendChild(item);
  });
  if (entries.length) container.appendChild(Object.assign(document.createElement("hr"), { className: "menu__sep" }));

  function run(entry) {
    return function () { self.toggle(false); entry.onClick(); };
  }
};

/* items : {action : {hidden, disabled, label}} (a missing entry leaves the item as it is) */
Menu.prototype.render = function (items) {
  var panel = this.panel;
  Object.keys(items).forEach(function (action) {
    var item = panel.querySelector('[data-action="' + action + '"]'), view = items[action];
    if (!item) return;
    item.hidden = !!view.hidden;
    item.disabled = !!view.disabled;
    if (view.label !== undefined) {
      var label = item.querySelector(".menu__label") || item;
      if (label.textContent !== view.label) label.textContent = view.label;
    }
  });
};
