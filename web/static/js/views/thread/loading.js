/*
 * The bar under a message whose answer waits for the models : downloaded (the first time, for minutes), then loaded in
 * memory. Its node is built once per stage and updated in place, so that the bar moves without being drawn again.
 */
import { el, nest } from "../../core/dom.js";
import { bytesText, durationText, percentText, t } from "../../core/i18n.js";

function titleOf({ stage, step, steps }) {
  if (steps < 2) return t(stage === "download" ? "loading.download" : "loading.load");
  return t(stage === "download" ? "loading.download_step" : "loading.load_step", { step, steps });
}

/* « 3.2 GB of 6.6 GB, about 4 min left » : of a download only. */
function detailOf({ stage, done, total, left }) {
  if (stage !== "download") return "";
  const values = { done: bytesText(done), total: bytesText(total) };
  return left === null ? t("loading.amount", values) : t("loading.amount_left", { ...values, time: durationText(left) });
}

/* The node `key` of the list `nodes` (keyed.js) showing `progress` (see state/progress.js) ; `announcer` is told each stage,
   never each percent. */
export function loadingNode(nodes, key, progress, announcer) {
  const title = titleOf(progress), download = progress.stage === "download";
  const node = nodes.get(key, ["loading", title], (built) => {
    built.className = "meta meta--loading";
    // left by the three dots, the same node
    built.removeAttribute("role");
    built.removeAttribute("aria-label");
    const bar = el("progress", "loading__bar");
    bar.max = 1;
    bar.setAttribute("aria-label", title);
    built.append(...[
      nest("div", "loading__head", [el("span", "loading__title", title), el("span", "loading__percent")]),
      bar,
      download && el("p", "loading__detail"),
      download && el("p", "loading__note", t("loading.once"))
    ].filter(Boolean));
    announcer.textContent = title;
  });
  const show = (selector, text) => {
    const part = node.querySelector(selector);
    if (part && part.textContent !== text) part.textContent = text;
  };
  node.querySelector(".loading__bar").value = progress.ratio;
  show(".loading__percent", percentText(progress.ratio));
  show(".loading__detail", detailOf(progress));
  return node;
}
