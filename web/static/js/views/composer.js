/*
 * The composer : the text input, its attachments (images, documents), and the send / stop / voice buttons.
 *
 * It owns the DOM of the dock in text mode and nothing else : every decision (sending, aborting,
 * switching to the voice) is a callback to main.js, and `render(view)` applies what main.js
 * derived from the state.
 *
 * On a touch screen, Enter inserts a new line (the send button is right there) ; with a keyboard,
 * Enter sends and Shift+Enter inserts a new line.
 */
import { state } from "../state.js";
import { documentChip } from "../dom.js";
import { ACCEPT } from "../documents.js";
import { t } from "../i18n.js";

var MAX_HEIGHT_LINES = 8;

/*
 * elements : {form, input, attachBtn, fileInput, micBtn, sendBtn, attachments}
 * handlers : {onSend(text) -> sent, onStop(), onFiles(files), onRemove(id), onVoice(),
 *             onDraft(text), onInput()}
 */
export function Composer(elements, handlers) {
  var self = this;
  this.el = elements;
  this.handlers = handlers;
  this.stopMode = false;
  this.coarse = window.matchMedia && window.matchMedia("(pointer: coarse)").matches;
  elements.fileInput.accept = ACCEPT;

  elements.form.addEventListener("submit", function (e) {
    e.preventDefault();
    self.submit();
  });
  elements.input.addEventListener("input", function () {
    self.autosize();
    handlers.onDraft(elements.input.value);
    handlers.onInput();
  });
  elements.input.addEventListener("keydown", function (e) {
    if (e.key !== "Enter" || e.shiftKey || e.isComposing || self.coarse) return;
    e.preventDefault();
    if (!self.stopMode) self.submit();
  });
  elements.attachBtn.addEventListener("click", function () { elements.fileInput.click(); });
  elements.fileInput.addEventListener("change", function () {
    var files = Array.prototype.slice.call(elements.fileInput.files || []);
    elements.fileInput.value = "";          // the same file may be picked again
    if (files.length) handlers.onFiles(files);
  });
  elements.micBtn.addEventListener("click", function () { handlers.onVoice(); });
  // paste an image straight from the clipboard
  elements.input.addEventListener("paste", function (e) {
    var items = (e.clipboardData && e.clipboardData.files) ? Array.prototype.slice.call(e.clipboardData.files) : [];
    var images = items.filter(function (f) { return /^image\//.test(f.type); });
    if (images.length) { e.preventDefault(); handlers.onFiles(images); }
  });
}

Composer.prototype.submit = function () {
  if (this.stopMode) { this.handlers.onStop(); return; }
  var text = this.el.input.value;
  if (this.handlers.onSend(text)) {
    this.el.input.value = "";
    this.autosize();
    this.handlers.onDraft("");
  }
};

Composer.prototype.setText = function (text) {
  this.el.input.value = text || "";
  this.autosize();
};

Composer.prototype.text = function () { return this.el.input.value; };

Composer.prototype.focus = function () { try { this.el.input.focus(); } catch (e) {} };

Composer.prototype.autosize = function () {
  var input = this.el.input;
  input.style.height = "auto";
  var line = parseFloat(getComputedStyle(input).lineHeight) || 28;
  input.style.height = Math.min(input.scrollHeight, line * MAX_HEIGHT_LINES + 16) + "px";
};

Composer.prototype.renderAttachments = function () {
  var box = this.el.attachments, handlers = this.handlers;
  var key = state.draft.map(function (a) { return a.id; }).join(",") + "|" + state.preparing;
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.textContent = "";
  box.hidden = !state.draft.length && !state.preparing;

  state.draft.forEach(function (attachment) {
    var item = document.createElement("div");
    var isDocument = attachment.kind === "document";
    item.className = isDocument ? "draft-document" : "draft-image";
    if (isDocument) {
      item.appendChild(documentChip(attachment.name));
    } else {
      var img = document.createElement("img");
      img.src = attachment.url;
      img.alt = t("composer.image");
      item.appendChild(img);
    }
    var remove = document.createElement("button");
    remove.type = "button";
    remove.className = "draft-image__remove";
    remove.setAttribute("aria-label", t(isDocument ? "composer.remove_document" : "composer.remove_image"));
    remove.textContent = "×";
    remove.addEventListener("click", function () { handlers.onRemove(attachment.id); });
    item.appendChild(remove);
    box.appendChild(item);
  });
  for (var i = 0; i < state.preparing; i++) {
    var placeholder = document.createElement("div");
    placeholder.className = "draft-image is-loading";
    placeholder.setAttribute("aria-label", t("composer.preparing"));
    box.appendChild(placeholder);
  }
};

/*
 * view : {placeholder, canSend, stop (the send button aborts the running answer),
 *         canAttach, showMic, micBusy}
 */
Composer.prototype.render = function (view) {
  var el = this.el;
  this.stopMode = !!view.stop;
  if (el.input.placeholder !== view.placeholder) el.input.placeholder = view.placeholder;

  el.sendBtn.classList.toggle("is-stop", this.stopMode);
  el.sendBtn.setAttribute("aria-label", t(this.stopMode ? "composer.stop" : "composer.send"));
  el.sendBtn.disabled = !this.stopMode && !view.canSend;
  el.attachBtn.disabled = !view.canAttach;
  el.micBtn.hidden = !view.showMic;
  el.micBtn.classList.toggle("is-busy", !!view.micBusy);
  this.renderAttachments();
};
