/*
 * The rendering : `render()` asks for the views to be brought to the state, at most once per frame whatever the number of
 * changes. `renderNow()` does it at once, for what must be measured or scrolled right after.
 *
 * The state is saved on the device after its changes (state/mirror.js), and before the page is hidden or left.
 */
import { saveMirror } from "../state/mirror.js";

const MIRROR_DELAY = 2000;        // the changes of this long (ms) are saved together

let draw = () => {};
let frame = null, timer = null, mirrorTimer = null;

/* `fn` brings every view to the state. */
export function startRendering(fn) {
  draw = fn;
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) return;
    // a hidden page has no frame anymore
    if (frame !== null) renderNow();
    saveMirror();
  });
  window.addEventListener("pagehide", saveMirror);
}

export function render() {
  if (frame !== null || timer !== null) return;
  if (document.hidden) timer = setTimeout(renderNow, 0);
  else frame = requestAnimationFrame(renderNow);
}

export function renderNow() {
  if (frame !== null) cancelAnimationFrame(frame);
  if (timer !== null) clearTimeout(timer);
  frame = timer = null;
  draw();
  if (mirrorTimer === null) mirrorTimer = setTimeout(() => { mirrorTimer = null; saveMirror(); }, MIRROR_DELAY);
}
