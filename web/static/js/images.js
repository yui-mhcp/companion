/*
 * The images attached to an input : decoded, downscaled and re-encoded as JPEG before being
 * uploaded (a phone photo weighs several MB, the model does not need it ; re-encoding also turns
 * whatever the picker gives — HEIC included, once decoded by the browser — into a format the bot
 * accepts), then identified by the sha-256 of their content (see protocol.js).
 */
import { sha256Hex } from "./protocol.js";
import { t } from "./i18n.js";

// an image costs ~ w * h / 32² prompt tokens on the model side, outside the budget of the context :
// 1024 px (~770 tokens) keeps one image within the margin of the engine even when the context is full
export var MAX_IMAGE_SIZE = 1024;
var QUALITY = 0.85;

/* A JPEG blob of `source` (anything `drawImage` takes) of size w x h, at most `maxSize` wide / high. */
export function toJpeg(source, w, h, maxSize) {
  var scale = Math.min(1, (maxSize || MAX_IMAGE_SIZE) / Math.max(w, h));
  var canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(w * scale));
  canvas.height = Math.max(1, Math.round(h * scale));
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return new Promise(function (resolve, reject) {
    canvas.toBlob(function (blob) {
      if (blob) resolve(blob); else reject(new Error(t("attachments.encoding_failed")));
    }, "image/jpeg", QUALITY);
  });
}

function decode(file) {
  if (window.createImageBitmap) {
    return createImageBitmap(file).then(function (bitmap) {
      return { source: bitmap, w: bitmap.width, h: bitmap.height };
    }).catch(function () { return decodeWithImage(file); });
  }
  return decodeWithImage(file);
}

function decodeWithImage(file) {
  return new Promise(function (resolve, reject) {
    var url = URL.createObjectURL(file), img = new Image();
    img.onload = function () {
      URL.revokeObjectURL(url);
      resolve({ source: img, w: img.naturalWidth, h: img.naturalHeight });
    };
    img.onerror = function () { URL.revokeObjectURL(url); reject(new Error(t("attachments.unreadable"))); };
    img.src = url;
  });
}

/* {id, blob, mime, url} of an image blob, once it is a JPEG : `url` is a local preview. */
export function identify(blob) {
  return blob.arrayBuffer().then(sha256Hex).then(function (id) {
    return { id: id, blob: blob, mime: "image/jpeg", url: URL.createObjectURL(blob) };
  });
}

/* {id, blob, mime, url} of a picked image file. */
export function prepareImage(file) {
  if (!window.crypto || !crypto.subtle) return Promise.reject(new Error(t("attachments.insecure")));
  return decode(file).then(function (image) {
    return toJpeg(image.source, image.w, image.h);
  }).then(identify);
}
