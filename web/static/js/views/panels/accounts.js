/*
 * The accounts of the app (the admins of the gateway) : invite a guest (an account and its invitation link, the guest
 * choosing its own password), give a guest a new link (its password and its sessions revoked at once) or delete it. The
 * admin accounts are managed on the gateway machine (its command line).
 *
 * It talks to the gateway (always up), never to the bot : `GET /accounts`, `POST /accounts`,
 * `POST /accounts/<id>/invite`, `DELETE /accounts/<id>`. A change asks the password of the admin
 * again (`POST /admin/elevate`), at most every 10 minutes. Only the person of a new account comes
 * from the bot (an `accounts` request, when the server is up) : the account may be created for a
 * person the assistant already knows (e.g. on Discord).
 *
 * An invitation link is shown once : the gateway keeps only the digest of its code.
 */
import { button, el, nest, tag } from "../../core/dom.js";
import { errorText } from "../../core/errors.js";
import { call } from "../../core/http.js";
import { dateText, label as codeLabel, t } from "../../core/i18n.js";
import { field, focusLater, formBox, formError, formRow, textInput } from "../forms.js";
import { Panel, empty, note } from "./panel.js";

const ID_RE = /^[a-z][a-z0-9_-]{2,31}$/;     // `GUEST_ID_RE` of web/users.py

// the kind of the tag of a status (its text : `accounts.status`)
const STATUS_KINDS = { active: "ok", invited: "warn", expired: "danger", inactive: "danger" };

/* « Pazu — discord » : the name the assistant knows a person by, else its id, and its platforms. */
function personLabel(person) {
  return (person.name || person.id) + " — " + person.platforms.join(", ");
}

function date(seconds) {
  return seconds ? dateText(seconds, { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" }) : "";
}

/* The path of the account `account`. */
function pathOf(account) { return "/accounts/" + encodeURIComponent(account.username); }

/* The text of a failure ({code, detail}) : the reason the gateway gave, else the one of its code. */
function failureText(err) { return (err && err.detail) || errorText(err && err.code, "accounts.errors"); }

/* The failure an answer of the gateway tells. */
function failureOf(res) { return { code: res.data.error || "internal", detail: res.data.detail }; }

export class AccountsPanel extends Panel {
  /*
   * options (besides those of a panel) :
   *   - persons()   : a Promise of the people a new account may be created for (rejected with {code})
   *   - connected() : whether the socket of the bot is open
   *   - sheet       : the confirmation `Sheet`
   */
  constructor(options) {
    super("accounts", {
      hash: "#accounts", title: t("accounts.title"), closeLabel: t("accounts.close"), refreshLabel: t("common.refresh"), ...options
    });
  }

  reset() {
    this.data = null;             // the answer of GET /accounts
    this.loading = false;
    this.busy = false;
    this.error = null;
    this.note = null;
    this.form = null;             // {user_id, name, person}
    this.persons = null;          // null (not asked), "loading", an array, or {error}
    this.link = null;             // {name, url, expires, copied} : shown once
    this.elevation = null;        // {retry, password, error}
  }

  load() {
    this.loading = true;
    this.error = null;
    this.changed();
    return call("GET", "/accounts").then((res) => {
      if (!res.ok) throw failureOf(res);
      this.data = res.data;
    }).catch((err) => {
      this.error = failureText(err);
    }).then(() => {
      this.loading = false;
      this.changed();
    });
  }

  loadPersons() {
    this.persons = "loading";
    this.options.persons().then((persons) => {
      this.persons = persons || [];
    }).catch((err) => {
      this.persons = { error: failureText(err) };
    }).then(() => { this.changed(); });
  }

  /*
   * Run the change `request()` (a Promise of {ok, status, data}) : asked again once the admin proved
   * its password when the gateway asks for it. `done(data)` on success.
   */
  perform(request, done) {
    this.busy = true;
    this.error = null;
    this.note = null;
    this.changed();
    return request().then((res) => {
      if (res.ok) return done(res.data);
      if (res.data.error === "elevation_required") {
        this.elevation = { retry: () => this.perform(request, done), password: "", error: null };
        return;
      }
      throw failureOf(res);
    }).catch((err) => {
      this.error = failureText(err);
    }).then(() => {
      this.busy = false;
      this.changed();
    });
  }

  elevate() {
    const elevation = this.elevation;
    if (!elevation || !elevation.password) return;
    this.busy = true;
    this.changed();
    call("POST", "/admin/elevate", { password: elevation.password }).then((res) => {
      elevation.password = "";
      if (!res.ok) throw failureOf(res);
      this.elevation = null;
      return elevation.retry();
    }).catch((err) => {
      elevation.error = failureText(err);
    }).then(() => {
      this.busy = false;
      this.changed();
    });
  }

  edit() {
    this.form = { user_id: "", name: "", person: "" };
    this.error = null;
    this.note = null;
    this.link = null;
    this.persons = null;
    this.changed();
  }

  cancel() {
    this.form = null;
    this.error = null;
    this.changed();
  }

  refuse(text) {
    this.error = text;
    this.changed();
  }

  create() {
    const form = this.form, userId = form.user_id.trim(), name = form.name.trim().replace(/\s+/g, " ");
    if (!ID_RE.test(userId)) return this.refuse(t("problems.id_format"));
    if (!name) return this.refuse(t("accounts.name_required"));

    const person = Array.isArray(this.persons) ? this.persons.find((other) => other.id === form.person) : null;
    const who = person ? person.name || person.id : form.person;
    const asked = form.person ? this.options.sheet.ask({
      title: t("accounts.link_title", { person: who }),
      text: t("accounts.link_text", { person: who, id: form.person }),
      confirm: t("accounts.link_confirm")
    }) : Promise.resolve({});

    asked.then((answer) => {
      if (!answer) return;
      this.perform(() => call("POST", "/accounts", { user_id: userId, name, person: form.person || null }), (data) => {
        this.form = null;
        this.showLink(name, data);
        return this.load();
      });
    });
  }

  renew(account) {
    this.options.sheet.ask({
      title: t("accounts.renew_title", { name: account.name }),
      text: t("accounts.renew_text"),
      confirm: t("accounts.renew_confirm")
    }).then((answer) => {
      if (!answer) return;
      this.perform(() => call("POST", pathOf(account) + "/invite"), (data) => {
        this.showLink(account.name, data);
        return this.load();
      });
    });
  }

  remove(account) {
    this.options.sheet.ask({
      title: t("accounts.delete_title", { name: account.name }),
      text: t("accounts.delete_text", { id: account.user_id }),
      confirm: t("common.delete"),
      danger: true
    }).then((answer) => {
      if (!answer) return;
      this.perform(() => call("DELETE", pathOf(account)), () => {
        this.note = t("accounts.deleted", { name: account.name });
        return this.load();
      });
    });
  }

  showLink(name, data) {
    // the code is in the fragment : never sent to a server, never in a log
    this.link = { name, url: location.origin + "/invite#" + data.code, expires: data.expires, copied: false };
  }

  signature() { return [this.options.connected()]; }

  /* The people are asked while the form is open and the bot connected, again once it is back after a failure. */
  render() {
    const connected = this.options.connected(), back = connected && !this.wasConnected;
    this.wasConnected = connected;
    if (this.isOpen() && this.form && connected
        && (this.persons === null || (back && this.persons.error))) this.loadPersons();
    super.render();
  }

  build(body) {
    const data = this.data;
    this.status.textContent = this.busy ? t("common.sending") : this.loading ? t("common.reading") : "";
    // nothing to say of a sync which goes well
    const sync = data && data.sync ? codeLabel("accounts.sync", data.sync.state) : null;
    body.appendChild(nest("div", "panel-column", [
      sync && note(sync),
      this.note && note(this.note, "ok"),
      this.error && !this.form && note(this.error, "error"),
      this.link && this.linkNode(),
      this.elevation && this.elevationNode(),
      this.form ? this.formNode()
        : data && button(t("accounts.invite"), "chip--accent chip--solid", () => { this.edit(); }, this.busy),
      !data && !this.loading && !this.error && empty(t("accounts.empty")),
      ...(data ? data.accounts.map((account) => this.accountNode(account)) : [])
    ]));
  }

  linkNode() {
    const link = this.link, url = el("input", "form-box__input account-link__url");
    url.type = "text";
    url.readOnly = true;
    url.value = link.url;
    url.addEventListener("focus", () => { url.select(); });
    return nest("section", "form-box account-link", [
      el("p", "form-box__text", t("accounts.invite_link", { name: link.name })),
      el("p", "form-box__warn", t("accounts.invite_link_once", { name: link.name, date: date(link.expires) })),
      url,
      nest("div", "form-box__row", [
        navigator.share && button(t("accounts.share"), null, () => {
          navigator.share({ title: t("accounts.share_title"), url: link.url }).catch(() => {});
        }),
        button(t(link.copied ? "common.copied" : "common.copy"), null, () => {
          const copy = navigator.clipboard ? navigator.clipboard.writeText(link.url) : Promise.reject();
          copy.then(() => { link.copied = true; this.changed(); }, () => { url.focus(); });
        }),
        button(t("accounts.sent"), "chip--accent chip--solid", () => { this.link = null; this.changed(); })
      ])
    ]);
  }

  elevationNode() {
    const elevation = this.elevation;
    const password = textInput("elevation-password", elevation.password, {
      type: "password", autocomplete: "current-password"
    }, (value) => { elevation.password = value; });
    const box = formBox(t("accounts.elevate"), "form-box--plain", () => { this.elevate(); });
    box.append(el("p", "panel-card__desc", t("accounts.elevate_text")), field(t("accounts.password"), password));
    if (elevation.error) box.appendChild(formError(elevation.error));
    box.appendChild(formRow(t("common.confirm"), () => { this.elevation = null; this.changed(); }, { busy: this.busy }));
    focusLater(password);
    return box;
  }

  formNode() {
    const form = this.form;
    const text = (key, attributes) => textInput(key, form[key], { maxLength: 32, ...attributes }, (value) => { form[key] = value; });
    const box = formBox(t("accounts.invite"), "form-box--plain", () => { this.create(); });
    box.append(
      field(t("accounts.username"), text("user_id", {
        autocapitalize: "none", autocomplete: "off", spellcheck: false, placeholder: t("accounts.username_example")
      })),
      field(t("accounts.name"), text("name")),
      ...this.personNodes()
    );
    if (this.error) box.appendChild(formError(this.error));
    box.appendChild(formRow(t("accounts.create"), () => { this.cancel(); }, { busy: this.busy }));
    return box;
  }

  /* The choice of the person of a new account, and why it cannot be made. */
  personNodes() {
    const persons = this.persons, known = Array.isArray(persons);
    const hint = !this.options.connected() ? t("accounts.persons_offline")
      : persons === "loading" || persons === null ? t("accounts.persons_loading")
      : persons.error || (persons.length ? null : t("accounts.persons_empty"));
    const select = el("select", "form-box__input");
    select.name = "person";
    select.disabled = !known || !this.options.connected();
    select.append(
      new Option(t("accounts.new_person"), ""), ...(known ? persons.map((person) => new Option(personLabel(person), person.id)) : [])
    );
    select.value = select.disabled ? "" : this.form.person;
    select.addEventListener("change", () => { this.form.person = select.value; });
    return [field(t("accounts.person"), select), ...(hint ? [el("p", "panel-card__desc", hint)] : [])];
  }

  accountNode(account) {
    const facts = [
      "@" + account.user_id,
      account.person && account.person !== account.user_id && t("accounts.linked", { person: account.person }),
      account.status === "invited" && t("accounts.link_valid", { date: date(account.expires) }),
      account.activated && t("accounts.activated", { date: date(account.activated.at) })
    ];
    return nest("section", "panel-card entry", [
      nest("div", "entry__head", [
        el("span", "panel-card__name", account.name),
        nest("span", "entry__tags", [
          account.is_admin && tag(t("accounts.admin")),
          account.me && tag(t("accounts.me")),
          tag(codeLabel("accounts.status", account.status, account.status), STATUS_KINDS[account.status])
        ])
      ]),
      el("p", "entry__facts", facts.filter(Boolean).join(" · ")),
      // why the bot refused it (`bots/platforms/web/accounts.py`)
      account.refused ? formError(t("accounts.refused", {
        reason: codeLabel("accounts.refusals", account.refused, account.refused)
      })) : account.name_skipped && el("p", "panel-card__desc", t("accounts.name_skipped")),
      !account.is_admin && !account.me && nest("div", "entry__actions", [
        button(t("accounts.new_link"), null, () => { this.renew(account); }, this.busy),
        button(t("common.delete"), "chip--danger", () => { this.remove(account); }, this.busy)
      ])
    ]);
  }
}
