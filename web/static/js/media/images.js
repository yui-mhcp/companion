/*
 * The images attached to an input : decoded, downscaled and re-encoded as JPEG before being
 * uploaded (a phone photo weighs several MB, the model does not need it ; re-encoding also turns
 * whatever the picker gives — HEIC included, once decoded by the browser — into a format the bot
 * accepts), then identified by the sha-256 of their content (see protocol.js).
 */
import { sha256Hex } from "../net/protocol.js";
import { t } from "../core/i18n.js";

// an image costs ~ w * h / 32² prompt tokens on the model side, outside the budget of the context :
// 1024 px (~770 tokens) keeps one image within the margin of the engine even when the context is full
const MAX_IMAGE_SIZE = 1024;
const QUALITY = 0.85;

/* A JPEG blob of `source` (anything `drawImage` takes) of size w x h, at most `MAX_IMAGE_SIZE` wide / high. */
export function toJpeg(source, w, h) {
  const scale = Math.min(1, MAX_IMAGE_SIZE / Math.max(w, h));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(w * scale));
  canvas.height = Math.max(1, Math.round(h * scale));
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob); else reject(new Error(t("attachments.encoding_failed")));
    }, "image/jpeg", QUALITY);
  });
}

function decode(file) {
  return createImageBitmap(file).then((bitmap) => {
    return { source: bitmap, w: bitmap.width, h: bitmap.height };
  }).catch(() => decodeWithImage(file));
}

/* What `createImageBitmap` refuses (HEIC on Safari). */
function decodeWithImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file), img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve({ source: img, w: img.naturalWidth, h: img.naturalHeight });
    };
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error(t("attachments.unreadable"))); };
    img.src = url;
  });
}

/* {id, blob, mime, url} of an image blob, once it is a JPEG : `url` is a local preview. */
export function identify(blob) {
  return blob.arrayBuffer().then(sha256Hex).then((id) => {
    return { id, blob, mime: "image/jpeg", url: URL.createObjectURL(blob) };
  });
}

/* {id, blob, mime, url} of a picked image file. */
export function prepareImage(file) {
  if (!window.crypto || !crypto.subtle) return Promise.reject(new Error(t("attachments.insecure")));
  return decode(file).then((image) => {
    return toJpeg(image.source, image.w, image.h);
  }).then(identify);
}
