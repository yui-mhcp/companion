/* The look of the app on this device : its theme, the size of its text. */
import { pref } from "../core/config.js";
import { app } from "./app.js";
import { render } from "./render.js";

const FONT_SCALES = [0.85, 1, 1.15, 1.3, 1.5];

export function isDark() { return document.documentElement.dataset.theme !== "light"; }

export function toggleTheme() {
  const next = isDark() ? "light" : "dark";
  window.applyTheme(next);          // theme-init.js : data-theme + the color-scheme / theme-color metas
  pref("theme", next);
  // the on-screen keyboard reads its appearance when it opens : reopen it in the new theme
  app.composer.refocus();
  render();
}

/* The step of the text size : {index, first, last, percent}. */
export function fontStep() {
  const scale = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--font-scale")) || 1;
  const gaps = FONT_SCALES.map((value) => Math.abs(value - scale)), index = gaps.indexOf(Math.min(...gaps));
  return {
    index, first: index === 0, last: index === FONT_SCALES.length - 1, percent: Math.round(FONT_SCALES[index] * 100)
  };
}

export function stepFont(delta) {
  const scale = FONT_SCALES[fontStep().index + delta];
  if (!scale) return;
  document.documentElement.style.setProperty("--font-scale", scale);
  pref("font-scale", String(scale));
  app.composer.autosize();
  render();
}
