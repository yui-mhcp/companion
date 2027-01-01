/*
 * The logout. The thread of this device is private, it does not outlive the session : nor do the images of the outbox
 * (IndexedDB) and of the thread (the cache of the service worker).
 */
import { pref } from "../core/config.js";
import { $ } from "../core/dom.js";
import { t } from "../core/i18n.js";
import { clearBlobs } from "../net/outbox.js";
import { forgetMirror } from "../state/mirror.js";

const FILES_CACHE = "files-v1";   // `FILES` of sw.js
const TIMEOUT = 1500;             // never let a stuck cleanup prevent it

export function logout() {
  if (!window.confirm(t("controls.confirm_logout"))) return;
  forgetMirror();
  ["channel", "draft", "outbox"].forEach((key) => { pref(key, null); });
  const cleared = Promise.all([clearBlobs(), window.caches ? caches.delete(FILES_CACHE).catch(() => {}) : null]);
  const timeout = new Promise((resolve) => { setTimeout(resolve, TIMEOUT); });
  Promise.race([cleared, timeout]).then(() => { $("logout-form").submit(); });
}
