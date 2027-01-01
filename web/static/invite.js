/*
 * The page of an invitation (web/gateway/) : its code is in the fragment of the link — never sent
 * to a server, never in a log —, read here then dropped from the address bar. The gateway tells
 * whose invitation it is (`POST /invite/check`), the person chooses a password (`POST /invite`)
 * and is logged in. Its texts, in the language of the deployment, are the ones of the form (`data-texts`,
 * the section `invite` of web/locales/) : set as text, never as markup.
 */
(() => {
  const MIN_LENGTH = 12;          // `MIN_PASSWORD_LENGTH` of web/auth.py
  const form = document.getElementById("invite-form");
  const texts = JSON.parse(form.dataset.texts);
  const error = document.getElementById("invite-error");
  const subtitle = document.getElementById("subtitle");
  const username = document.getElementById("invite-username");
  const password = document.getElementById("invite-password");
  const confirm = document.getElementById("invite-confirm");
  const submit = document.getElementById("invite-submit");

  const code = location.hash.slice(1);
  if (location.hash) history.replaceState(null, "", location.pathname);

  function fail(text) {
    error.textContent = text;
    error.hidden = false;
  }

  function textOf(data) {
    if (data && data.detail) return data.detail;
    return texts.errors[data && data.error] || texts.failed;
  }

  function post(path, body) {
    return fetch(path, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then((res) => {
      return res.json().catch(() => ({})).then((data) => {
        return { ok: res.ok, data: data || {} };
      });
    });
  }

  if (!code) {
    fail(texts.incomplete);
    return;
  }

  post("/invite/check", { code }).then((res) => {
    if (!res.ok) return fail(textOf(res.data));
    subtitle.textContent = texts.welcome.replace("{name}", () => res.data.name);
    username.value = res.data.username;
    form.hidden = false;
    password.focus();
  }).catch(() => { fail(texts.unreachable); });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    error.hidden = true;
    if (password.value.length < MIN_LENGTH) return fail(texts.too_short.replace("{min}", MIN_LENGTH));
    if (password.value !== confirm.value) return fail(texts.mismatch);
    submit.disabled = true;
    post("/invite", { code, password: password.value }).then((res) => {
      if (res.ok) { location.replace("/"); return; }
      submit.disabled = false;
      fail(textOf(res.data));
    }).catch(() => {
      submit.disabled = false;
      fail(texts.unreachable);
    });
  });
})();
