/*
 * The attachments of the input being typed (`state.draft`) : the images (re-encoded) and the
 * documents (as they are) picked or pasted, within their bounds, and the `upload` header of each one.
 */
import { state, addNotice } from "./state.js";
import { prepareImage } from "./images.js";
import { documentType, prepareDocument } from "./documents.js";
import { t } from "./i18n.js";

export var MAX_IMAGES = 2;      // their tokens are outside the budget of the context (see images.js)
export var MAX_DOCUMENTS = 3;   // read by the assistant in the background (its documents)

/* {id, name, kind, mime} : the description of an attachment (kept with its input). */
export function fileOf(attachment) {
  return { id: attachment.id, name: attachment.name || null, kind: attachment.kind || "image", mime: attachment.mime };
}

/* The `upload` header of the attachment `id` of an input (`files` : their descriptions, `channel` : its room). */
export function uploadHeader(id, files, channel) {
  var file = (files || []).filter(function (f) { return f.id === id; })[0];
  var header = { type: "upload", id: id, mime: (file && file.mime) || "image/jpeg", ref: id };
  if (file && file.kind === "document") header.name = file.name;
  if (channel) header.channel = channel;
  return header;
}

/* onChange() : the draft changed. */
export function Attachments(onChange) {
  this.onChange = onChange;
  this.preparing = { image: 0, document: 0 };   // the attachments being prepared, by kind
}

/* Whether another attachment fits in the draft. */
Attachments.prototype.canAdd = function () {
  return state.draft.length + state.preparing < MAX_IMAGES + MAX_DOCUMENTS;
};

/* Add the picked or pasted `files` to the draft, within the bounds of each kind. */
Attachments.prototype.add = function (files) {
  var self = this, count = { image: 0, document: 0 }, skipped = 0;
  state.draft.forEach(function (attachment) { count[attachment.kind || "image"]++; });
  var room = {
    image: MAX_IMAGES - count.image - this.preparing.image,
    document: MAX_DOCUMENTS - count.document - this.preparing.document
  };

  files.forEach(function (file) {
    var kind = documentType(file) ? "document" : "image";
    if (room[kind] <= 0) { skipped++; return; }
    room[kind]--;
    self.preparing[kind]++;
    state.preparing++;
    (kind === "document" ? prepareDocument(file) : prepareImage(file)).then(function (attachment) {
      attachment.kind = kind;
      var known = state.draft.some(function (other) { return other.id === attachment.id; });
      if (!known) state.draft.push(attachment);
    }).catch(function (err) {
      addNotice(t(kind === "document" ? "attachments.document_ignored" : "attachments.image_ignored", { error: err && err.message || err }));
    }).then(function () {
      self.preparing[kind]--;
      state.preparing--;
      self.onChange();
    });
  });
  if (skipped) addNotice(t("attachments.too_many", { images: MAX_IMAGES, documents: MAX_DOCUMENTS }));
  this.onChange();
};

Attachments.prototype.remove = function (id) {
  state.draft = state.draft.filter(function (attachment) { return attachment.id !== id; });
  this.onChange();
};
