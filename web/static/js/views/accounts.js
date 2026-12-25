/*
 * The accounts of the app (the admins of the gateway) : a full-screen panel over the thread, to
 * invite a guest (an account and its invitation link, the guest choosing its own password), give a
 * guest a new link (its password and its sessions revoked at once) or delete it. The admin accounts
 * are managed on the gateway machine (its command line).
 *
 * It talks to the gateway (always up), never to the bot : `GET /accounts`, `POST /accounts`,
 * `POST /accounts/<id>/invite`, `DELETE /accounts/<id>`. A change asks the password of the admin
 * again (`POST /admin/elevate`), at most every 10 minutes. Only the person of a new account comes
 * from the bot (an `accounts` request, when the server is up) : the account may be created for a
 * person the assistant already knows (e.g. on Discord).
 *
 * What it shows lives in the view only (never in the mirror nor a cache), forgotten once it is
 * closed. An invitation link is shown once : the gateway keeps only the digest of its code.
 */
import { button, el } from "../dom.js";
import { errorText } from "../errors.js";
import { dateText, label as codeLabel, t } from "../i18n.js";

var ID_RE = /^[a-z][a-z0-9_-]{2,31}$/;     // `GUEST_ID_RE` of web/users.py

// the kind of the tag of a status (its text : `accounts.status`)
var STATUS_KINDS = { active: "ok", invited: "warn", expired: "danger", inactive: "danger" };

/* « Pazu — discord » : the name the assistant knows a person by, else its id, and its platforms. */
function personLabel(person) {
  return (person.name || person.id) + " — " + person.platforms.join(", ");
}

function date(seconds) {
  if (!seconds) return "";
  return dateText(seconds, { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" });
}

/* A request to the gateway : {ok, status, data} (an expired session goes back to the login). */
function call(method, path, body) {
  var options = { method: method, credentials: "same-origin", headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  return fetch(path, options).then(function (res) {
    if (res.status === 401) {
      location.href = "/login";
      throw { code: "unauthenticated" };
    }
    return res.json().catch(function () { return {}; }).then(function (data) {
      return { ok: res.ok, status: res.status, data: data || {} };
    });
  }, function () { throw { code: "disconnected" }; });
}

/*
 * root : the panel ; parts : {body, close, refresh, status} ; options :
 *   - persons()        : a Promise of the people a new account may be created for (rejected with {code})
 *   - connected()      : whether the socket of the bot is open
 *   - sheet            : the confirmation `Sheet`
 *   - onOpen(), onClose()
 */
export function AccountsView(root, parts, options) {
  var self = this;
  this.root = root;
  this.parts = parts;
  this.options = options;
  this.reset();
  parts.close.addEventListener("click", function () { self.options.onClose(); });
  parts.refresh.addEventListener("click", function () { self.load(); });
  root.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !root.hidden && !options.sheet.isOpen()) { e.stopPropagation(); self.options.onClose(); }
  });
}

AccountsView.prototype.reset = function () {
  this.data = null;             // the answer of GET /accounts
  this.loading = false;
  this.busy = false;
  this.error = null;
  this.note = null;
  this.form = null;             // {user_id, name, person}
  this.persons = null;          // null (not asked), "loading", an array, or {error}
  this.link = null;             // {name, url, expires} : shown once
  this.elevation = null;        // {retry, password, error}
  this.connected = null;        // the connection of the bot at the last render
};

AccountsView.prototype.isOpen = function () { return !this.root.hidden; };

AccountsView.prototype.open = function () {
  if (this.isOpen()) return;
  this.reset();
  this.root.hidden = false;
  this.options.onOpen();
  this.parts.close.focus();
  this.load();
};

AccountsView.prototype.close = function () {
  if (!this.isOpen()) return;
  this.root.hidden = true;
  this.reset();                 // the link, the password typed : never kept
  this.parts.body.textContent = "";
};

/* The app rendered : once the bot (dis)connects, the people may be asked (a render of the panel only then : the
   fields being typed are left alone). */
AccountsView.prototype.changed = function () {
  var connected = this.options.connected();
  if (!this.isOpen() || connected === this.connected) return;
  this.connected = connected;
  if (this.form && connected && (this.persons === null || this.persons.error)) this.loadPersons();
  this.render();
};

AccountsView.prototype.load = function () {
  var self = this;
  this.loading = true;
  this.render();
  return call("GET", "/accounts").then(function (res) {
    if (!res.ok) throw res.data.error ? { code: res.data.error, detail: res.data.detail } : { code: "internal" };
    self.data = res.data;
  }).catch(function (err) {
    self.error = self.text(err);
  }).then(function () {
    self.loading = false;
    self.render();
  });
};

AccountsView.prototype.loadPersons = function () {
  var self = this;
  this.persons = "loading";
  this.options.persons().then(function (persons) {
    self.persons = persons || [];
  }).catch(function (err) {
    self.persons = { error: self.text(err) };
  }).then(function () { self.render(); });
};

/* The person `id` among the people the bot gave, null when unknown. */
AccountsView.prototype.person = function (id) {
  var persons = Array.isArray(this.persons) ? this.persons : [];
  for (var i = 0; i < persons.length; i++) if (persons[i].id === id) return persons[i];
  return null;
};

AccountsView.prototype.text = function (err) {
  if (err && err.detail) return err.detail;
  return errorText(err && err.code, "accounts.errors");
};

/*
 * Run the change `request()` (a Promise of {ok, status, data}) : asked again once the admin proved
 * its password when the gateway asks for it. `done(data)` on success.
 */
AccountsView.prototype.perform = function (request, done) {
  var self = this;
  this.busy = true;
  this.error = null;
  this.note = null;
  this.render();
  return request().then(function (res) {
    if (res.ok) return done(res.data);
    if (res.data.error === "elevation_required") {
      self.elevation = { retry: function () { return self.perform(request, done); }, password: "", error: null };
      return;
    }
    self.error = self.text({ code: res.data.error, detail: res.data.detail });
  }).catch(function (err) {
    self.error = self.text(err);
  }).then(function () {
    self.busy = false;
    self.render();
  });
};

AccountsView.prototype.elevate = function () {
  var self = this, elevation = this.elevation;
  if (!elevation || !elevation.password) return;
  this.busy = true;
  this.render();
  call("POST", "/admin/elevate", { password: elevation.password }).then(function (res) {
    elevation.password = "";
    if (!res.ok) {
      elevation.error = self.text({ code: res.data.error, detail: res.data.detail });
      return;
    }
    self.elevation = null;
    return elevation.retry();
  }).catch(function (err) {
    elevation.error = self.text(err);
  }).then(function () {
    self.busy = false;
    self.render();
  });
};

AccountsView.prototype.edit = function () {
  this.form = { user_id: "", name: "", person: "" };
  this.error = null;
  this.note = null;
  this.link = null;
  this.persons = null;
  if (this.options.connected()) this.loadPersons();
  this.render();
};

AccountsView.prototype.cancel = function () {
  this.form = null;
  this.error = null;
  this.render();
};

AccountsView.prototype.create = function () {
  var self = this, form = this.form;
  var userId = form.user_id.trim(), display = form.name.trim().replace(/\s+/g, " ");
  if (!ID_RE.test(userId)) {
    this.error = t("problems.id_format");
    this.render();
    return;
  }
  if (!display) { this.error = t("accounts.name_required"); this.render(); return; }

  var person = this.person(form.person), who = person ? person.name || person.id : form.person;
  var asked = form.person ? this.options.sheet.ask({
    title: t("accounts.link_title", { person: who }),
    text: t("accounts.link_text", { person: who, id: form.person }),
    confirm: t("accounts.link_confirm")
  }) : Promise.resolve({});

  asked.then(function (answer) {
    if (!answer) return;
    var body = { user_id: userId, name: display, person: form.person || null };
    self.perform(function () { return call("POST", "/accounts", body); }, function (data) {
      self.form = null;
      self.showLink(display, data);
      return self.load();
    });
  });
};

AccountsView.prototype.renew = function (account) {
  var self = this;
  this.options.sheet.ask({
    title: t("accounts.renew_title", { name: account.name }),
    text: t("accounts.renew_text"),
    confirm: t("accounts.renew_confirm")
  }).then(function (answer) {
    if (!answer) return;
    self.perform(function () {
      return call("POST", "/accounts/" + encodeURIComponent(account.username) + "/invite");
    }, function (data) {
      self.showLink(account.name, data);
      return self.load();
    });
  });
};

AccountsView.prototype.remove = function (account) {
  var self = this;
  this.options.sheet.ask({
    title: t("accounts.delete_title", { name: account.name }),
    text: t("accounts.delete_text", { id: account.user_id }),
    confirm: t("common.delete"),
    danger: true
  }).then(function (answer) {
    if (!answer) return;
    self.perform(function () {
      return call("DELETE", "/accounts/" + encodeURIComponent(account.username));
    }, function () {
      self.note = t("accounts.deleted", { name: account.name });
      return self.load();
    });
  });
};

AccountsView.prototype.showLink = function (name, data) {
  // the code is in the fragment : never sent to a server, never in a log
  this.link = { name: name, url: location.origin + "/invite#" + data.code, expires: data.expires, copied: false };
};

AccountsView.prototype.render = function () {
  if (!this.isOpen()) return;
  var self = this, body = this.parts.body, data = this.data;
  var sync = data ? data.sync : null;
  this.parts.status.textContent = this.busy ? t("common.sending") : this.loading ? t("common.reading") : "";

  // the fields being typed survive a render
  var focused = document.activeElement && body.contains(document.activeElement) ? document.activeElement.name : null;
  body.textContent = "";
  var column = el("div", "rooms accounts");

  // nothing to say of a sync which goes well
  var syncText = sync ? codeLabel("accounts.sync", sync.state) : null;
  if (syncText) column.appendChild(el("p", "admin-note", syncText));
  if (this.note) column.appendChild(el("p", "admin-note admin-note--ok", this.note));
  if (this.error && !this.form) column.appendChild(el("p", "admin-note admin-note--error", this.error));
  if (this.link) column.appendChild(this.renderLink());
  if (this.elevation) column.appendChild(this.renderElevation());

  if (this.form) column.appendChild(this.renderForm());
  else if (data) column.appendChild(button(t("accounts.invite"), "chip--accent chip--solid", function () { self.edit(); }, this.busy));

  if (data) data.accounts.forEach(function (account) { column.appendChild(self.renderAccount(account)); });
  else if (!this.loading && !this.error) column.appendChild(el("p", "admin-empty", t("accounts.empty")));
  body.appendChild(column);

  if (focused) {
    var field = body.querySelector('[name="' + focused + '"]');
    if (field) field.focus();
  }
};

AccountsView.prototype.renderLink = function () {
  var self = this, link = this.link;
  var box = el("section", "admin-confirm account-link");
  box.appendChild(el("p", "admin-confirm__text", t("accounts.invite_link", { name: link.name })));
  box.appendChild(el("p", "admin-confirm__warn", t("accounts.invite_link_once", {
    name: link.name, date: date(link.expires)
  })));
  var input = el("input", "admin-confirm__input account-link__url");
  input.type = "text";
  input.readOnly = true;
  input.value = link.url;
  input.addEventListener("focus", function () { input.select(); });
  box.appendChild(input);

  var row = el("div", "admin-confirm__row");
  if (navigator.share) {
    row.appendChild(button(t("accounts.share"), null, function () {
      navigator.share({ title: t("accounts.share_title"), url: link.url }).catch(function () {});
    }));
  }
  row.appendChild(button(t(link.copied ? "common.copied" : "common.copy"), null, function () {
    var copy = navigator.clipboard ? navigator.clipboard.writeText(link.url) : Promise.reject();
    copy.then(function () { link.copied = true; self.render(); }, function () { input.focus(); });
  }));
  row.appendChild(button(t("accounts.sent"), "chip--accent chip--solid", function () { self.link = null; self.render(); }));
  box.appendChild(row);
  return box;
};

AccountsView.prototype.renderElevation = function () {
  var self = this, elevation = this.elevation;
  var box = el("form", "admin-confirm room-form");
  box.addEventListener("submit", function (e) { e.preventDefault(); self.elevate(); });
  box.appendChild(el("p", "admin-confirm__text", t("accounts.elevate")));
  box.appendChild(el("p", "admin-card__desc", t("accounts.elevate_text")));
  var label = el("label", "admin-confirm__label", t("accounts.password"));
  var input = el("input", "admin-confirm__input");
  input.type = "password";
  input.name = "elevation-password";
  input.autocomplete = "current-password";
  input.value = elevation.password;
  input.addEventListener("input", function () { elevation.password = input.value; });
  label.appendChild(input);
  box.appendChild(label);
  if (elevation.error) box.appendChild(el("p", "admin-confirm__error", elevation.error));
  var row = el("div", "admin-confirm__row");
  row.appendChild(button(t("common.cancel"), null, function () { self.elevation = null; self.render(); }, this.busy));
  var submit = el("button", "chip chip--accent chip--solid", t("common.confirm"));
  submit.type = "submit";
  submit.disabled = this.busy;
  row.appendChild(submit);
  box.appendChild(row);
  setTimeout(function () { if (!document.activeElement || document.activeElement === document.body) input.focus(); }, 0);
  return box;
};

AccountsView.prototype.renderForm = function () {
  var self = this, form = this.form;
  var box = el("form", "admin-confirm room-form");
  box.addEventListener("submit", function (e) { e.preventDefault(); self.create(); });
  box.appendChild(el("p", "admin-confirm__text", t("accounts.invite")));

  box.appendChild(this.field(t("accounts.username"), "user_id", 32, function (input) {
    input.autocapitalize = "none";
    input.autocomplete = "off";
    input.spellcheck = false;
    input.placeholder = t("accounts.username_example");
  }));
  box.appendChild(this.field(t("accounts.name"), "name", 32));

  var label = el("label", "admin-confirm__label", t("accounts.person"));
  var select = el("select", "admin-confirm__input");
  select.name = "person";
  select.appendChild(new Option(t("accounts.new_person"), ""));
  var persons = this.persons, hint = null;
  if (!this.options.connected()) {
    select.disabled = true;
    hint = t("accounts.persons_offline");
  } else if (persons === "loading" || persons === null) {
    select.disabled = true;
    hint = t("accounts.persons_loading");
  } else if (persons.error) {
    select.disabled = true;
    hint = persons.error;
  } else {
    persons.forEach(function (person) { select.appendChild(new Option(personLabel(person), person.id)); });
    if (!persons.length) hint = t("accounts.persons_empty");
  }
  select.value = form.person && !select.disabled ? form.person : "";
  select.addEventListener("change", function () { form.person = select.value; });
  label.appendChild(select);
  box.appendChild(label);
  if (hint) box.appendChild(el("p", "admin-card__desc", hint));

  if (this.error) box.appendChild(el("p", "admin-confirm__error", this.error));
  var row = el("div", "admin-confirm__row");
  row.appendChild(button(t("common.cancel"), null, function () { self.cancel(); }, this.busy));
  var submit = el("button", "chip chip--accent chip--solid", t("accounts.create"));
  submit.type = "submit";
  submit.disabled = this.busy;
  row.appendChild(submit);
  box.appendChild(row);
  return box;
};

AccountsView.prototype.field = function (text, key, maxLength, configure) {
  var form = this.form;
  var label = el("label", "admin-confirm__label", text);
  var input = el("input", "admin-confirm__input");
  input.type = "text";
  input.name = key;
  input.maxLength = maxLength;
  input.value = form[key];
  if (configure) configure(input);
  input.addEventListener("input", function () { form[key] = input.value; });
  label.appendChild(input);
  return label;
};

AccountsView.prototype.renderAccount = function (account) {
  var self = this;
  var card = el("section", "admin-card room-card");
  var head = el("div", "room-card__head");
  head.appendChild(el("span", "admin-card__name", account.name));
  var tags = el("span", "account-tags");
  if (account.is_admin) tags.appendChild(el("span", "tag", t("accounts.admin")));
  if (account.me) tags.appendChild(el("span", "tag", t("accounts.me")));
  var kind = STATUS_KINDS[account.status];
  tags.appendChild(el("span", "tag" + (kind ? " tag--" + kind : ""), codeLabel("accounts.status", account.status, account.status)));
  head.appendChild(tags);
  card.appendChild(head);

  var facts = ["@" + account.user_id];
  if (account.person && account.person !== account.user_id) facts.push(t("accounts.linked", { person: account.person }));
  if (account.status === "invited") facts.push(t("accounts.link_valid", { date: date(account.expires) }));
  if (account.activated) facts.push(t("accounts.activated", { date: date(account.activated.at) }));
  card.appendChild(el("p", "room-card__members", facts.join(" · ")));

  if (account.refused) {
    // why the bot refused it (`bots/platforms/web/accounts.py`)
    var why = codeLabel("accounts.refusals", account.refused, account.refused);
    card.appendChild(el("p", "admin-confirm__error", t("accounts.refused", { reason: why })));
  } else if (account.name_skipped) {
    card.appendChild(el("p", "admin-card__desc", t("accounts.name_skipped")));
  }

  if (!account.is_admin && !account.me) {
    var actions = el("div", "room-card__actions");
    actions.appendChild(button(t("accounts.new_link"), null, function () { self.renew(account); }, this.busy));
    actions.appendChild(button(t("common.delete"), "chip--danger", function () { self.remove(account); }, this.busy));
    card.appendChild(actions);
  }
  return card;
};
