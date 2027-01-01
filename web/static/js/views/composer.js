/*
 * The composer : the text input, its attachments (images, documents), and the send / stop / voice buttons.
 *
 * It owns the DOM of the dock in text mode and nothing else : every decision (sending, aborting,
 * switching to the voice) is a callback, and `render(view)` applies what was
 * derived from the state.
 *
 * On a touch screen, Enter inserts a new line (the send button is right there) ; with a keyboard,
 * Enter sends and Shift+Enter inserts a new line.
 */
import { documentChip, el, nest, plainButton } from "../core/dom.js";
import { t } from "../core/i18n.js";
import { ACCEPT } from "../media/documents.js";
import { state } from "../state/store.js";

const MAX_HEIGHT_LINES = 8;

/*
 * elements : {form, input, attachBtn, fileInput, micBtn, sendBtn, attachments}
 * handlers : {onSend(text) -> sent, onStop(), onFiles(files), onRemove(id), onVoice(),
 *             onDraft(text), onInput()}
 */
export class Composer {
  constructor(elements, handlers) {
    this.el = elements;
    this.handlers = handlers;
    this.stopMode = false;
    this.coarse = window.matchMedia("(pointer: coarse)").matches;
    elements.fileInput.accept = ACCEPT;

    elements.form.addEventListener("submit", (e) => {
      e.preventDefault();
      this.submit();
    });
    elements.input.addEventListener("input", () => {
      this.autosize();
      handlers.onDraft(elements.input.value);
      handlers.onInput();
    });
    elements.input.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || e.shiftKey || e.isComposing || this.coarse) return;
      e.preventDefault();
      if (!this.stopMode) this.submit();
    });
    elements.attachBtn.addEventListener("click", () => { elements.fileInput.click(); });
    elements.fileInput.addEventListener("change", () => {
      const files = Array.from(elements.fileInput.files || []);
      elements.fileInput.value = "";          // the same file may be picked again
      if (files.length) handlers.onFiles(files);
    });
    elements.micBtn.addEventListener("click", () => { handlers.onVoice(); });
    // paste an image straight from the clipboard
    elements.input.addEventListener("paste", (e) => {
      const images = Array.from(e.clipboardData ? e.clipboardData.files : []).filter((file) => file.type.startsWith("image/"));
      if (images.length) { e.preventDefault(); handlers.onFiles(images); }
    });
  }

  submit() {
    if (this.stopMode) { this.handlers.onStop(); return; }
    const text = this.el.input.value;
    if (this.handlers.onSend(text)) {
      this.el.input.value = "";
      this.autosize();
      this.handlers.onDraft("");
    }
  }

  setText(text) {
    this.el.input.value = text || "";
    this.autosize();
  }

  text() { return this.el.input.value; }

  focus() { this.el.input.focus(); }

  /* Give the focus again to the input that has it. */
  refocus() {
    if (document.activeElement !== this.el.input) return;
    this.el.input.blur();
    this.focus();
  }

  autosize() {
    const input = this.el.input;
    input.style.height = "auto";
    const line = parseFloat(getComputedStyle(input).lineHeight) || 28;
    input.style.height = Math.min(input.scrollHeight, line * MAX_HEIGHT_LINES + 16) + "px";
  }

  renderAttachments() {
    const box = this.el.attachments;
    const key = state.draft.map((a) => a.id).join(",") + "|" + state.preparing;
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    box.hidden = !state.draft.length && !state.preparing;
    box.replaceChildren(
      ...state.draft.map((attachment) => this.attachmentNode(attachment)),
      ...Array.from({ length: state.preparing }, () => {
        const placeholder = el("div", "draft-image is-loading");
        placeholder.setAttribute("aria-label", t("composer.preparing"));
        return placeholder;
      })
    );
  }

  attachmentNode({ id, kind, name, url }) {
    const isDocument = kind === "document";
    const remove = plainButton("×", "draft-image__remove", () => { this.handlers.onRemove(id); });
    remove.setAttribute("aria-label", t(isDocument ? "composer.remove_document" : "composer.remove_image"));
    if (isDocument) return nest("div", "draft-document", [documentChip(name), remove]);
    const img = el("img");
    img.src = url;
    img.alt = t("composer.image");
    return nest("div", "draft-image", [img, remove]);
  }

  /*
   * view : {placeholder, canSend, stop (the send button aborts the running answer),
   *         canAttach, showMic, micBusy}
   */
  render(view) {
    const { input, sendBtn, attachBtn, micBtn } = this.el;
    this.stopMode = !!view.stop;
    if (input.placeholder !== view.placeholder) input.placeholder = view.placeholder;

    sendBtn.classList.toggle("is-stop", this.stopMode);
    sendBtn.setAttribute("aria-label", t(this.stopMode ? "composer.stop" : "composer.send"));
    sendBtn.disabled = !this.stopMode && !view.canSend;
    attachBtn.disabled = !view.canAttach;
    micBtn.hidden = !view.showMic;
    micBtn.classList.toggle("is-busy", !!view.micBusy);
    this.renderAttachments();
  }
}
