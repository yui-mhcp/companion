/*
 * A full-screen panel over the app (the memory, the rooms, the memory of a room) and its entry in
 * the history : opening it pushes its `hash` (the back button closes it), the rest of the app is
 * inert while it is open, and the focus goes back to `returnFocus` once it is closed.
 *
 * The view is bound after its creation (`bind`) : its `onOpen` / `onClose` options are the ones of
 * the panel.
 */

/* key : the key of its entry in `history.state` ; app : the element made inert ; returnFocus : an element. */
export function Panel(key, hash, app, returnFocus) {
  var self = this;
  this.key = key;
  this.hash = hash;
  this.app = app;
  this.returnFocus = returnFocus;
  this.view = null;
  this.onOpen = function () { self.opened(); };
  this.onClose = function () { self.leave(); };
  // the back button : its entry is left, the panel closes
  window.addEventListener("popstate", function () {
    if (self.isOpen() && !self.inHistory()) self.close();
  });
}

Panel.prototype.bind = function (view) { this.view = view; return this; };

Panel.prototype.isOpen = function () { return !!(this.view && this.view.isOpen()); };

Panel.prototype.inHistory = function () { return !!(history.state && history.state[this.key]); };

/* The view opened : the app inert, the entry of the panel pushed. */
Panel.prototype.opened = function () {
  var entry = {};
  entry[this.key] = true;
  this.app.inert = true;
  history.pushState(entry, "", this.hash);
};

/* The close button of the view : its entry is left by the history (`popstate` closes it), else directly. */
Panel.prototype.leave = function () {
  if (this.inHistory()) history.back();
  else this.close();
};

/* Close the panel (e.g. by the app itself : its entry, when current, is replaced). */
Panel.prototype.close = function () {
  if (!this.isOpen()) return;
  this.view.close();
  this.app.inert = false;
  if (this.inHistory()) history.replaceState(null, "", location.pathname + location.search);
  if (this.returnFocus) this.returnFocus.focus();
};

/* A panel never survives a reload : the entry of `panels` the page was loaded with is dropped. */
Panel.dropEntries = function (panels) {
  var hashes = panels.map(function (panel) { return panel.hash; });
  if (hashes.indexOf(location.hash) !== -1) history.replaceState(null, "", location.pathname + location.search);
};
