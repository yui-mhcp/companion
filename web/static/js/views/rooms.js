/*
 * The rooms of the assistant (admins only) : a full-screen panel over the thread, to create a room
 * with some of the accounts of the app, change its name, its description or its members, delete
 * it, and unlock it (the assistant loaded and given to the room) or lock it again.
 *
 * What it shows comes from the state of the client (the `rooms` the bot sends, the `users` of the
 * `hello`) : it is rendered again whenever they change. Its changes are `room` messages (see
 * protocol.py), answered to this session ; the bot then sends the new rooms to every member.
 */
import { button, el } from "../dom.js";
import { errorText } from "../errors.js";
import { t } from "../i18n.js";

/*
 * root : the panel ; parts : {body, close, status} ; options :
 *   - request(action, params) : a Promise of the `data` of a `room` message (rejected with {code})
 *   - rooms(), users(), me()  : the rooms, the accounts that may be invited, the account of the admin
 *   - connected()             : whether the socket is open
 *   - onUnlock(id), onLock(id), onOpenRoom(id)
 *   - onOpen(), onClose()     : the panel was opened / closed (the history, the rest of the app)
 */
export function RoomsView(root, parts, options) {
  var self = this;
  this.root = root;
  this.parts = parts;
  this.options = options;
  this.reset();
  parts.close.addEventListener("click", function () { self.options.onClose(); });
  root.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !root.hidden) { e.stopPropagation(); self.options.onClose(); }
  });
}

RoomsView.prototype.reset = function () {
  this.editing = null;          // null, "new", or the id of the room being edited
  this.form = null;             // {name, description, members : {id : true}}
  this.busy = false;
  this.error = null;
  this.note = null;
  this.sig = null;
};

RoomsView.prototype.isOpen = function () { return !this.root.hidden; };

RoomsView.prototype.open = function () {
  if (this.isOpen()) return;
  this.reset();
  this.root.hidden = false;
  this.options.onOpen();
  this.parts.close.focus();
  this.render();
};

RoomsView.prototype.close = function () {
  if (!this.isOpen()) return;
  this.root.hidden = true;
  this.reset();
};

RoomsView.prototype.changed = function () {
  this.sig = null;
  this.render();
};

RoomsView.prototype.edit = function (room) {
  var members = {};
  (room ? room.members : []).forEach(function (member) { members[member.id] = true; });
  this.editing = room ? room.id : "new";
  this.form = { name: room ? room.name : "", description: room ? room.description || "" : "", members: members };
  this.error = null;
  this.note = null;
  this.changed();
};

RoomsView.prototype.cancel = function () {
  this.editing = null;
  this.form = null;
  this.error = null;
  this.changed();
};

/* Run the `room` messages of `steps` ([action, params]) in order : the note on success, the error otherwise. */
RoomsView.prototype.run = function (steps, note) {
  var self = this;
  this.busy = true;
  this.error = null;
  this.changed();
  return steps.reduce(function (chain, step) {
    return chain.then(function () { return self.options.request(step[0], step[1]); });
  }, Promise.resolve()).then(function () {
    self.editing = null;
    self.form = null;
    self.note = note;
  }).catch(function (err) {
    self.error = errorText(err && err.code, "rooms.errors");
  }).then(function () {
    self.busy = false;
    self.changed();
  });
};

RoomsView.prototype.save = function () {
  var form = this.form, me = this.options.me();
  var name = form.name.trim(), description = form.description.trim();
  if (!name) { this.error = t("rooms.name_required"); this.changed(); return; }
  var members = Object.keys(form.members).filter(function (id) { return form.members[id] && id !== me; });

  if (this.editing === "new") {
    this.run([["create", { name: name, description: description, members: members }]], t("rooms.created", { name: name }));
    return;
  }
  var room = this.room(this.editing);
  if (!room) { this.cancel(); return; }
  var before = room.members.map(function (member) { return member.id; });
  var steps = [];
  if (name !== room.name || description !== (room.description || "")) {
    steps.push(["update", { room: room.id, name: name, description: description }]);
  }
  var added = members.filter(function (id) { return before.indexOf(id) === -1; });
  var removed = before.filter(function (id) { return id !== me && members.indexOf(id) === -1; });
  if (added.length) steps.push(["invite", { room: room.id, members: added }]);
  if (removed.length) steps.push(["remove", { room: room.id, members: removed }]);
  if (!steps.length) { this.cancel(); return; }
  this.run(steps, t("rooms.updated", { name: name }));
};

RoomsView.prototype.remove = function (room) {
  if (!window.confirm(t("rooms.confirm_delete", { name: room.name }))) return;
  this.run([["delete", { room: room.id }]], t("rooms.deleted", { name: room.name }));
};

RoomsView.prototype.room = function (id) {
  var rooms = this.options.rooms();
  for (var i = 0; i < rooms.length; i++) if (rooms[i].id === id) return rooms[i];
  return null;
};

RoomsView.prototype.render = function () {
  if (!this.isOpen()) { this.sig = null; return; }
  var connected = this.options.connected();
  var sig = JSON.stringify([
    this.options.rooms(), this.options.users(), this.editing, this.busy, this.error, this.note, connected
  ]);
  if (sig === this.sig) return;
  this.sig = sig;

  var self = this, body = this.parts.body;
  this.parts.status.textContent = this.busy ? t("common.sending") : connected ? "" : t("rooms.unreachable");
  // the fields being typed survive a render (the rooms of another admin may change meanwhile)
  body.textContent = "";
  var column = el("div", "rooms");

  if (this.note) column.appendChild(el("p", "admin-note admin-note--ok", this.note));
  if (this.error && !this.form) column.appendChild(el("p", "admin-note admin-note--error", this.error));

  if (!connected) {
    column.appendChild(el("p", "admin-empty", t("rooms.offline")));
  } else if (this.editing === "new") {
    column.appendChild(this.renderForm(null));
  } else {
    column.appendChild(button(t("rooms.new"), "chip--accent chip--solid", function () { self.edit(null); }, this.busy));
  }

  var rooms = this.options.rooms();
  if (!rooms.length) column.appendChild(el("p", "admin-empty", t("rooms.empty")));
  rooms.forEach(function (room) {
    column.appendChild(self.editing === room.id && connected ? self.renderForm(room) : self.renderRoom(room, connected));
  });
  body.appendChild(column);
};

RoomsView.prototype.renderRoom = function (room, connected) {
  var self = this, options = this.options;
  var card = el("section", "admin-card room-card");
  var head = el("div", "room-card__head");
  head.appendChild(el("span", "admin-card__name", room.name));
  var state = room.unlocking ? [t("common.unlocking"), "warn"] : room.locked ? [t("rooms.locked"), null] : [t("rooms.unlocked"), "ok"];
  head.appendChild(el("span", "tag" + (state[1] ? " tag--" + state[1] : ""), state[0]));
  card.appendChild(head);

  if (room.description) card.appendChild(el("p", "admin-card__desc", room.description));
  card.appendChild(el("p", "room-card__members", room.members.map(function (m) { return m.name; }).join(", ")));

  var actions = el("div", "room-card__actions");
  actions.appendChild(button(t("rooms.open"), null, function () { options.onOpenRoom(room.id); }));
  if (room.locked) {
    actions.appendChild(button(t(room.unlocking ? "common.unlocking" : "rooms.unlock"), "chip--accent chip--solid", function () {
      if (window.confirm(t("controls.confirm_unlock", { name: room.name }))) {
        options.onUnlock(room.id);
      }
    }, !connected || room.unlocking || this.busy));
  } else {
    actions.appendChild(button(t("rooms.lock"), null, function () { options.onLock(room.id); }, !connected || this.busy));
  }
  actions.appendChild(button(t("common.edit"), null, function () { self.edit(room); }, !connected || this.busy || !!this.editing));
  actions.appendChild(button(t("common.delete"), "chip--danger", function () { self.remove(room); }, !connected || this.busy));
  card.appendChild(actions);
  return card;
};

RoomsView.prototype.renderForm = function (room) {
  var self = this, form = this.form, me = this.options.me();
  var box = el("form", "admin-confirm room-form");
  box.addEventListener("submit", function (e) { e.preventDefault(); self.save(); });
  box.appendChild(el("p", "admin-confirm__text", room ? t("rooms.edit", { name: room.name }) : t("rooms.new")));

  var nameLabel = el("label", "admin-confirm__label", t("rooms.name"));
  var name = el("input", "admin-confirm__input");
  name.type = "text";
  name.maxLength = 64;
  name.value = form.name;
  name.addEventListener("input", function () { form.name = name.value; });
  nameLabel.appendChild(name);
  box.appendChild(nameLabel);

  var descLabel = el("label", "admin-confirm__label", t("rooms.description"));
  var desc = el("textarea", "admin-confirm__input");
  desc.rows = 2;
  desc.maxLength = 500;
  desc.value = form.description;
  desc.addEventListener("input", function () { form.description = desc.value; });
  descLabel.appendChild(desc);
  box.appendChild(descLabel);

  var fieldset = el("fieldset", "room-form__members");
  fieldset.appendChild(el("legend", "admin-confirm__label", t("rooms.members")));
  this.options.users().forEach(function (user) {
    var label = el("label", "room-form__member");
    var check = el("input");
    check.type = "checkbox";
    check.checked = user.id === me || !!form.members[user.id];
    check.disabled = user.id === me;
    check.addEventListener("change", function () { form.members[user.id] = check.checked; });
    label.appendChild(check);
    label.appendChild(el("span", null, user.id === me ? t("rooms.me", { name: user.name }) : user.name));
    fieldset.appendChild(label);
  });
  box.appendChild(fieldset);

  if (this.error) box.appendChild(el("p", "admin-confirm__error", this.error));
  var row = el("div", "admin-confirm__row");
  row.appendChild(button(t("common.cancel"), null, function () { self.cancel(); }, this.busy));
  var submit = el("button", "chip chip--accent chip--solid", t(room ? "rooms.save" : "rooms.create"));
  submit.type = "submit";
  submit.disabled = this.busy;
  row.appendChild(submit);
  box.appendChild(row);
  if (!room) setTimeout(function () { if (document.activeElement === document.body) name.focus(); }, 0);
  return box;
};
