/*
 * Minimal service worker : just enough for "Add to Home Screen" and an offline app shell.
 *
 * Network-first for GET, falling back to the cache when offline. Two exceptions :
 *   - the live endpoints (the WebSocket, the gateway routes) are never cached ;
 *   - the images of the thread (`/files/<sha-256>`) are cache-first : their content never changes
 *     for a given id, and they must show while the server sleeps (the documents, opened on demand
 *     and up to 16 MB, are never cached).
 * Anything that is not a plain 200 from this origin is never cached, nor an answer marked
 * `no-store` (the accounts, an invitation). Without that guard, an expired session cookie turns
 * `GET /` into a redirect to the login form, and the app shell gets replaced by a login page that
 * would then be served from the cache forever.
 */
// The config and the texts of the deployment (config.js, locale.js) are part of the shell : without them, the app would
// lose its name, its language and the prefix of what it stored (its thread, its draft) as soon as the gateway is away.
//
// the caches of an origin are its own : the bots (one sub-domain each) never share one
var CACHE = "pwa-v27";
var FILES = "files-v1";
var SHELL = [
  "/",
  "/config.js",
  "/locale.js",
  "/static/styles.css",
  "/static/theme-init.js",
  "/static/recorder-worklet.js",
  "/static/js/main.js",
  "/static/js/i18n.js",
  "/static/js/protocol.js",
  "/static/js/transport.js",
  "/static/js/state.js",
  "/static/js/audio.js",
  "/static/js/camera.js",
  "/static/js/images.js",
  "/static/js/documents.js",
  "/static/js/markdown.js",
  "/static/js/outbox.js",
  "/static/js/dom.js",
  "/static/js/icons.js",
  "/static/js/errors.js",
  "/static/js/requests.js",
  "/static/js/panels.js",
  "/static/js/attachments.js",
  "/static/js/voice.js",
  "/static/js/views/chat.js",
  "/static/js/views/blocks.js",
  "/static/js/views/live.js",
  "/static/js/views/composer.js",
  "/static/js/views/menu.js",
  "/static/js/views/admin.js",
  "/static/js/views/rooms.js",
  "/static/js/views/accounts.js",
  "/static/js/views/memory.js",
  "/static/js/views/cards.js",
  "/static/js/views/inner.js",
  "/static/js/views/sheet.js",
  "/static/js/views/review.js",
  "/static/js/views/channels.js",
  "/static/fonts/nunito-latin.woff2",
  "/static/fonts/playfair-display-700-latin.woff2",
  "/manifest.webmanifest"
];

// live or auth-sensitive : always straight to the network (a path, and everything under it)
var BYPASS = [
  "/events", "/login", "/logout", "/auth", "/status", "/wake", "/health", "/accounts", "/admin", "/invite"
];

function bypassed(path) {
  return BYPASS.some(function (prefix) { return path === prefix || path.indexOf(prefix + "/") === 0; });
}

function cacheable(res) {
  return res && res.ok && !res.redirected && res.type === "basic"
    && !/no-store/i.test(res.headers.get("cache-control") || "");
}

self.addEventListener("install", function (e) {
  e.waitUntil(caches.open(CACHE).then(function (cache) {
    // one by one, tolerating failures : a shell entry that cannot be fetched (or that comes back
    // as a redirect) must not abort the whole installation
    return Promise.all(SHELL.map(function (url) {
      return fetch(url, { credentials: "same-origin" }).then(function (res) {
        if (cacheable(res)) return cache.put(url, res);
      }).catch(function () {});
    }));
  }).then(function () { return self.skipWaiting(); }));
});

self.addEventListener("activate", function (e) {
  e.waitUntil(caches.keys().then(function (keys) {
    return Promise.all(keys.filter(function (k) { return k !== CACHE && k !== FILES; })
                           .map(function (k) { return caches.delete(k); }));
  }).then(function () { return self.clients.claim(); }));
});

self.addEventListener("fetch", function (e) {
  if (e.request.method !== "GET") return; // POST (login, wake) and the WS upgrades go to the network

  var url = new URL(e.request.url);
  if (url.origin !== self.location.origin) return;
  if (bypassed(url.pathname)) return;

  if (url.pathname.indexOf("/files/") === 0) {
    e.respondWith(caches.open(FILES).then(function (cache) {
      return cache.match(e.request).then(function (hit) {
        return hit || fetch(e.request).then(function (res) {
          var isImage = /^image\//.test(res.headers.get("content-type") || "");
          if (cacheable(res) && isImage) cache.put(e.request, res.clone()).catch(function () {});
          return res;
        });
      });
    }));
    return;
  }

  e.respondWith(
    fetch(e.request).then(function (res) {
      if (cacheable(res)) {
        var copy = res.clone();
        caches.open(CACHE).then(function (c) { c.put(e.request, copy); }).catch(function () {});
      }
      return res;
    }).catch(function () { return caches.match(e.request); })
  );
});
