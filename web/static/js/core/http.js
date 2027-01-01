/*
 * The requests to the gateway (web/gateway/), authenticated by the session cookie. An expired session goes back to the
 * login form, rather than silently degrading into an app that cannot do anything.
 */

/* {ok, status, data} of a request (`body` : sent as json), rejected with {code} when the gateway cannot be reached. */
export function call(method, path, body) {
  const options = { method, credentials: "same-origin", headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  return fetch(path, options).then((res) => {
    // the gateway answers 401, a proxy may redirect to the form
    if (res.status === 401 || res.redirected) {
      location.href = "/login";
      throw { code: "unauthenticated", message: "unauthenticated" };
    }
    return res.json().catch(() => null).then((data) => ({ ok: res.ok, status: res.status, data: data || {} }));
  }, (err) => { throw { code: "disconnected", message: err && err.message }; });
}
