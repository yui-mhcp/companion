/*
 * The attachments of the input being typed (`state.draft`) : the images (re-encoded) and the
 * documents (as they are) picked or pasted, within their bounds, and the `upload` header of each one.
 */
import { t } from "../core/i18n.js";
import { state } from "../state/store.js";
import { addNotice } from "../state/thread.js";
import { documentType, prepareDocument } from "./documents.js";
import { prepareImage } from "./images.js";

const MAX_IMAGES = 2;      // their tokens are outside the budget of the context (see images.js)
const MAX_DOCUMENTS = 3;   // read by the assistant in the background (its documents)

/* {id, name, kind, mime} : the description of an attachment (kept with its input). */
export function fileOf(attachment) {
  return { id: attachment.id, name: attachment.name || null, kind: attachment.kind || "image", mime: attachment.mime };
}

/* The `upload` header of the attachment `id` of an input (`files` : their descriptions, `channel` : its room). */
export function uploadHeader(id, files, channel) {
  const file = (files || []).find((other) => other.id === id);
  const header = { type: "upload", id, mime: (file && file.mime) || "image/jpeg", ref: id };
  if (file && file.kind === "document") header.name = file.name;
  if (channel) header.channel = channel;
  return header;
}

/* onChange() : the draft changed. */
export class Attachments {
  constructor(onChange) {
    this.onChange = onChange;
    this.preparing = { image: 0, document: 0 };   // the attachments being prepared, by kind
  }

  /* Whether another attachment fits in the draft. */
  canAdd() {
    return state.draft.length + state.preparing < MAX_IMAGES + MAX_DOCUMENTS;
  }

  /* Add the picked or pasted `files` to the draft, within the bounds of each kind. */
  add(files) {
    const count = { image: 0, document: 0 };
    let skipped = 0;
    state.draft.forEach((attachment) => { count[attachment.kind || "image"]++; });
    const room = {
      image: MAX_IMAGES - count.image - this.preparing.image,
      document: MAX_DOCUMENTS - count.document - this.preparing.document
    };

    files.forEach((file) => {
      const kind = documentType(file) ? "document" : "image";
      if (room[kind] <= 0) { skipped++; return; }
      room[kind]--;
      this.preparing[kind]++;
      state.preparing++;
      (kind === "document" ? prepareDocument(file) : prepareImage(file)).then((attachment) => {
        attachment.kind = kind;
        const known = state.draft.some((other) => other.id === attachment.id);
        if (!known) state.draft.push(attachment);
      }).catch((err) => {
        addNotice(t(kind === "document" ? "attachments.document_ignored" : "attachments.image_ignored", { error: err && err.message || err }));
      }).then(() => {
        this.preparing[kind]--;
        state.preparing--;
        this.onChange();
      });
    });
    if (skipped) addNotice(t("attachments.too_many", { images: MAX_IMAGES, documents: MAX_DOCUMENTS }));
    this.onChange();
  }

  remove(id) {
    state.draft = state.draft.filter((attachment) => attachment.id !== id);
    this.onChange();
  }
}
