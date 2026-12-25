/*
 * The texts of the error codes : those of the bot (the statuses of the exchanges, the `error`
 * messages, see protocol.py and events.py) and those of the client (`disconnected`, `timeout`),
 * the section `errors` of the catalog. A view rewords a code for its own context in a section of
 * its own (e.g. `rooms.errors`).
 */
import { label, t } from "./i18n.js";

/* The text of the error `code` : its own one in the section `section`, else the common one, else the
   text `fallback` with its code (default : « Failed (code). »). */
export function errorText(code, section, fallback) {
  return (section && label(section, code)) || label("errors", code)
    || t(fallback || "common.failure", { code: code || t("common.unknown_code") });
}
