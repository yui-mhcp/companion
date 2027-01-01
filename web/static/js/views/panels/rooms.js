/*
 * The rooms of the assistant (admins only) : create a room with some of the accounts of the app, change its name, its
 * description or its members, delete it, and unlock it (the assistant loaded and given to the room) or lock it again.
 *
 * What it shows comes from the state of the client (the `rooms` the bot sends, the `users` of the `hello`). Its changes are
 * `room` messages (see protocol.py), answered to this session ; the bot then sends the new rooms to every member.
 */
import { button, el, nest, tag } from "../../core/dom.js";
import { errorText } from "../../core/errors.js";
import { t } from "../../core/i18n.js";
import { field, focusLater, formBox, formError, formRow, textInput } from "../forms.js";
import { Panel, empty, note } from "./panel.js";

export class RoomsPanel extends Panel {
  /*
   * options (besides those of a panel) :
   *   - request(action, params) : a Promise of the `data` of a `room` message (rejected with {code})
   *   - rooms(), users(), me()  : the rooms, the accounts that may be invited, the account of the admin
   *   - connected()             : whether the socket is open
   *   - onUnlock(id), onLock(id), onOpenRoom(id)
   */
  constructor(options) {
    super("rooms", { hash: "#rooms", title: t("rooms.title"), closeLabel: t("rooms.close"), ...options });
  }

  reset() {
    this.editing = null;          // null, "new", or the id of the room being edited
    this.form = null;             // {name, description, members : {id : true}}
    this.busy = false;
    this.error = null;
    this.note = null;
  }

  edit(room) {
    const members = {};
    (room ? room.members : []).forEach((member) => { members[member.id] = true; });
    this.editing = room ? room.id : "new";
    this.form = { name: room ? room.name : "", description: room ? room.description || "" : "", members };
    this.error = null;
    this.note = null;
    this.changed();
  }

  cancel() {
    this.editing = null;
    this.form = null;
    this.error = null;
    this.changed();
  }

  /* Run the `room` messages of `steps` ([action, params]) in order : the note on success, the error otherwise. */
  run(steps, text) {
    this.busy = true;
    this.error = null;
    this.changed();
    return steps.reduce((chain, [action, params]) => {
      return chain.then(() => this.options.request(action, params));
    }, Promise.resolve()).then(() => {
      this.editing = null;
      this.form = null;
      this.note = text;
    }).catch((err) => {
      this.error = errorText(err && err.code, "rooms.errors");
    }).then(() => {
      this.busy = false;
      this.changed();
    });
  }

  save() {
    const form = this.form, me = this.options.me();
    const name = form.name.trim(), description = form.description.trim();
    if (!name) { this.error = t("rooms.name_required"); this.changed(); return; }
    const members = Object.keys(form.members).filter((id) => form.members[id] && id !== me);

    if (this.editing === "new") {
      this.run([["create", { name, description, members }]], t("rooms.created", { name }));
      return;
    }
    const room = this.options.rooms().find((other) => other.id === this.editing);
    if (!room) { this.cancel(); return; }
    const before = room.members.map((member) => member.id), steps = [];
    if (name !== room.name || description !== (room.description || "")) {
      steps.push(["update", { room: room.id, name, description }]);
    }
    const added = members.filter((id) => !before.includes(id));
    const removed = before.filter((id) => id !== me && !members.includes(id));
    if (added.length) steps.push(["invite", { room: room.id, members: added }]);
    if (removed.length) steps.push(["remove", { room: room.id, members: removed }]);
    if (!steps.length) { this.cancel(); return; }
    this.run(steps, t("rooms.updated", { name }));
  }

  remove(room) {
    if (!window.confirm(t("rooms.confirm_delete", { name: room.name }))) return;
    this.run([["delete", { room: room.id }]], t("rooms.deleted", { name: room.name }));
  }

  unlock(room) {
    if (window.confirm(t("controls.confirm_unlock", { name: room.name }))) this.options.onUnlock(room.id);
  }

  signature() { return [this.options.rooms(), this.options.users(), this.options.connected()]; }

  build(body) {
    const connected = this.options.connected(), rooms = this.options.rooms();
    this.status.textContent = this.busy ? t("common.sending") : connected ? "" : t("rooms.unreachable");
    body.appendChild(nest("div", "panel-column", [
      this.note && note(this.note, "ok"),
      this.error && !this.form && note(this.error, "error"),
      !connected ? empty(t("rooms.offline"))
        : this.editing === "new" ? this.formNode(null)
        : button(t("rooms.new"), "chip--accent chip--solid", () => { this.edit(null); }, this.busy),
      !rooms.length && empty(t("rooms.empty")),
      ...rooms.map((room) => this.editing === room.id && connected ? this.formNode(room) : this.roomNode(room, connected))
    ]));
  }

  roomNode(room, connected) {
    const blocked = !connected || this.busy;
    const state = room.unlocking ? tag(t("common.unlocking"), "warn")
      : room.locked ? tag(t("rooms.locked")) : tag(t("rooms.unlocked"), "ok");
    return nest("section", "panel-card entry", [
      nest("div", "entry__head", [el("span", "panel-card__name", room.name), state]),
      room.description && el("p", "panel-card__desc", room.description),
      el("p", "entry__facts", room.members.map((member) => member.name).join(", ")),
      nest("div", "entry__actions", [
        button(t("rooms.open"), null, () => { this.options.onOpenRoom(room.id); }),
        room.locked
          ? button(t(room.unlocking ? "common.unlocking" : "rooms.unlock"), "chip--accent chip--solid",
            () => { this.unlock(room); }, blocked || room.unlocking)
          : button(t("rooms.lock"), null, () => { this.options.onLock(room.id); }, blocked),
        button(t("common.edit"), null, () => { this.edit(room); }, blocked || !!this.editing),
        button(t("common.delete"), "chip--danger", () => { this.remove(room); }, blocked)
      ])
    ]);
  }

  formNode(room) {
    const form = this.form;
    const name = textInput("room-name", form.name, { maxLength: 64 }, (value) => { form.name = value; });
    const box = formBox(t(room ? "rooms.edit" : "rooms.new", room && { name: room.name }), "form-box--plain", () => { this.save(); });
    box.append(
      field(t("rooms.name"), name),
      field(t("rooms.description"), textInput("room-description", form.description, { rows: 2, maxLength: 500 }, (value) => {
        form.description = value;
      })),
      this.membersNode()
    );
    if (this.error) box.appendChild(formError(this.error));
    box.appendChild(formRow(t(room ? "rooms.save" : "rooms.create"), () => { this.cancel(); }, { busy: this.busy }));
    if (!room) focusLater(name);
    return box;
  }

  membersNode() {
    const members = this.form.members, me = this.options.me();
    return nest("fieldset", "form-checks", [
      el("legend", "form-box__label", t("rooms.members")),
      ...this.options.users().map((user) => {
        const check = el("input"), mine = user.id === me;
        check.type = "checkbox";
        check.name = "member-" + user.id;
        check.checked = mine || !!members[user.id];
        check.disabled = mine;
        check.addEventListener("change", () => { members[user.id] = check.checked; });
        return nest("label", "form-checks__item", [check, el("span", null, mine ? t("rooms.me", { name: user.name }) : user.name)]);
      })
    ]);
  }
}
