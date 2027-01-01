/* The deployment (`/config.js`, written by web/router.py) and the preferences of this device. */
const CONFIG = window.APP_CONFIG || {};

export const NAME = CONFIG.name || "Assistant";
export const ICON = CONFIG.icon || "/static/icon.svg";
// the prefix of everything the app stores : two bots on an origin never share it
const PREFIX = CONFIG.storage_prefix || "app";
// served by the bot itself to the only user of its machine (web/local.py) : no login, no room, no power-off
export const LOCAL = !!CONFIG.local;
// the 3D avatar (web/avatar.py), null : none
export const AVATAR = CONFIG.avatar || null;

/* The preference `key` : read (one argument), written, or removed (`null`). A blocked storage has none. */
export function pref(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(PREFIX + "-" + key);
    if (value === null) localStorage.removeItem(PREFIX + "-" + key);
    else localStorage.setItem(PREFIX + "-" + key, value);
  } catch (e) {}
  return null;
}
