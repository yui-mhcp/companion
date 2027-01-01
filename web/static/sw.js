/*
 * Minimal service worker : just enough for "Add to Home Screen" and an offline app shell.
 *
 * Network-first for GET, falling back to the cache when offline. Three exceptions :
 *   - the live endpoints (the WebSocket, the gateway routes) are never cached ;
 *   - the images of the thread (`/files/<sha-256>`) are cache-first : their content never changes
 *     for a given id, and they must show while the server sleeps (the documents, opened on demand
 *     and up to 16 MB, are never cached) ;
 *   - the files of the avatar (`/avatar/<digest>/<path>`) and the libraries (`/static/vendor/`, their version in their
 *     name) are cache-first too, in a cache of their own : megabytes that never change under their url, which a new
 *     version of the app must not download again. A new file replaces the previous one of the same path.
 * Anything that is not a plain 200 from this origin is never cached, nor an answer marked
 * `no-store` (the accounts, an invitation). Without that guard, an expired session cookie turns
 * `GET /` into a redirect to the login form, and the app shell gets replaced by a login page that
 * would then be served from the cache forever.
 */
// The files of the app and their version, written before this script by web/router.py. The config and the texts of the
// deployment (config.js, locale.js) are among them : without them, the app would lose its name, its language and the prefix
// of what it stored (its thread, its draft) as soon as the gateway is away.
const { version, files: SHELL } = self.APP_SHELL;

// the caches of an origin are its own : the bots (one sub-domain each) never share one
const CACHE = "pwa-" + version;
const FILES = "files-v1";
const AVATAR = "avatar-v1";

// live or auth-sensitive : always straight to the network (a path, and everything under it)
const BYPASS = [
  "/events", "/login", "/logout", "/auth", "/status", "/wake", "/health", "/accounts", "/admin", "/invite"
];

function bypassed(path) {
  return BYPASS.some((prefix) => path === prefix || path.startsWith(prefix + "/"));
}

function cacheable(res) {
  return res && res.ok && !res.redirected && res.type === "basic"
    && !/no-store/i.test(res.headers.get("cache-control") || "");
}

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((cache) => {
    // one by one, tolerating failures : a shell entry that cannot be fetched (or that comes back
    // as a redirect) must not abort the whole installation
    return Promise.all(SHELL.map((url) => {
      return fetch(url, { credentials: "same-origin" }).then((res) => {
        if (cacheable(res)) return cache.put(url, res);
      }).catch(() => {});
    }));
  }).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((keys) => {
    return Promise.all(keys.filter((k) => k !== CACHE && k !== FILES && k !== AVATAR)
                           .map((k) => caches.delete(k)));
  }).then(() => self.clients.claim()));
});

/* What a url of the avatar cache is a version of : its path without its digest, the library without its version. */
function versioned(path) {
  if (path.startsWith("/avatar/")) return path.split("/").slice(3).join("/");
  if (path.startsWith("/static/vendor/")) return path.replace(/[\d.]+/g, "");
  return null;
}

/* Keep `res`, and drop the previous versions of the same file. */
function keepVersion(cache, request, name, res) {
  return cache.put(request, res).then(() => cache.keys()).then((keys) => {
    return Promise.all(keys.filter((key) => {
      return key.url !== request.url && versioned(new URL(key.url).pathname) === name;
    }).map((key) => cache.delete(key)));
  }).catch(() => {});
}

self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return; // POST (login, wake) and the WS upgrades go to the network

  const url = new URL(e.request.url);
  if (url.origin !== self.location.origin) return;
  if (bypassed(url.pathname)) return;

  if (url.pathname.startsWith("/files/")) {
    e.respondWith(caches.open(FILES).then((cache) => {
      return cache.match(e.request).then((hit) => {
        return hit || fetch(e.request).then((res) => {
          const isImage = /^image\//.test(res.headers.get("content-type") || "");
          if (cacheable(res) && isImage) cache.put(e.request, res.clone()).catch(() => {});
          return res;
        });
      });
    }));
    return;
  }

  const name = versioned(url.pathname);
  if (name) {
    e.respondWith(caches.open(AVATAR).then((cache) => {
      return cache.match(e.request).then((hit) => {
        return hit || fetch(e.request).then((res) => {
          if (cacheable(res)) e.waitUntil(keepVersion(cache, e.request, name, res.clone()));
          return res;
        });
      });
    }));
    return;
  }

  e.respondWith(
    fetch(e.request).then((res) => {
      if (cacheable(res)) {
        const copy = res.clone();
        caches.open(CACHE).then((c) => { c.put(e.request, copy); }).catch(() => {});
      }
      return res;
    }).catch(() => caches.match(e.request))
  );
});
