/*
 * The documents attached to an input (pdf, docx, txt, md, html) : sent as they are, with the name
 * of their file, identified by the sha-256 of their content (see protocol.js). The bot keeps them
 * in the documents of the assistant, who reads them (bots/platforms/web/protocol.py, DOCUMENT_TYPES).
 */
import { sha256Hex } from "./protocol.js";
import { t } from "./i18n.js";

export var MAX_DOCUMENT_BYTES = 16 * 1024 * 1024;     // the bound of an upload (protocol MAX_UPLOAD_SIZE)

// the extensions the bot accepts, and their type (the picker of some systems gives none)
var TYPES = {
  pdf: "application/pdf",
  docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  txt: "text/plain",
  md: "text/markdown",
  markdown: "text/markdown",
  html: "text/html",
  htm: "text/html"
};

/* The `accept` of the file picker : the images, and the documents. */
export var ACCEPT = "image/*," + Object.keys(TYPES).map(function (ext) { return "." + ext; }).join(",");

function extension(name) {
  var match = /\.([^.]+)$/.exec(name || "");
  return match ? match[1].toLowerCase() : "";
}

/* The type the bot expects for the file `file` (by its extension), or null : not a document. */
export function documentType(file) {
  return TYPES[extension(file.name)] || null;
}

/* {id, blob, mime, name, kind : "document"} of a picked document. */
export function prepareDocument(file) {
  if (!window.crypto || !crypto.subtle) return Promise.reject(new Error(t("attachments.insecure")));
  var mime = documentType(file);
  if (!mime) return Promise.reject(new Error(t("attachments.unsupported", { name: file.name })));
  if (file.size > MAX_DOCUMENT_BYTES) return Promise.reject(new Error(t("attachments.too_large", { name: file.name })));
  return file.arrayBuffer().then(sha256Hex).then(function (id) {
    return { id: id, blob: file, mime: mime, name: file.name, kind: "document" };
  });
}
