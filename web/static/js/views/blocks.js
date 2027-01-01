/*
 * The blocks of a view (`BLOCKS` of models/nlu/tools/views.py) : what a tool shows, drawn whatever the tool — beside the
 * thread (views/live.js) and in the review of a delivery (views/panels/review.js). A key left out is at its default, an unknown
 * block is skipped.
 */
import { el } from "../core/dom.js";
import { t } from "../core/i18n.js";
import { iconNode } from "../core/icons.js";
import { renderMarkdown } from "../core/markdown.js";

const TONES = ["accent", "agent", "ok", "warn", "danger"];

// a difference longer than this (lines) is folded per file
const FOLD_LINES = 400;

/*
 * Appends the `blocks` to `root`. options : {onImage(src), images (upload id -> its node, those of the version before : an
 * image kept has no flash)}. Returns the images drawn (the same map, for the next version).
 */
export function renderBlocks(root, blocks, options) {
  const images = {};
  (blocks || []).forEach((block) => {
    const node = blockNode(block || {}, options, images);
    if (node) root.appendChild(node);
  });
  return images;
}

function blockNode(block, options, images) {
  switch (block.type) {
    case "text": return textNode(block);
    case "media": return mediaNode(block, options, images);
    case "facts": return factsNode(block);
    case "note": return el("p", "block-note" + (block.warn ? " block-note--warn" : ""), block.text);
    case "grid": return gridNode(block);
    case "tiles": return tilesNode(block);
    case "diff": return diffNode(block);
    default: return null;
  }
}

function textNode(block) {
  const box = el("div", "block-text");
  let content;
  if (block.label) box.appendChild(el("span", "block-label", block.label));
  if (block.format === "markdown") {
    content = el("div", "block-text__body md");
    content.appendChild(renderMarkdown(block.text));
  } else content = el(block.format === "mono" ? "pre" : "p", "block-text__body block-text__body--" + (block.format === "mono" ? "mono" : "plain"), block.text);
  box.appendChild(content);
  return box;
}

/* An image, whole, with its description. */
function mediaNode(block, options, images) {
  if (!block.id || block.kind !== "image") return null;
  const figure = el("figure", "block-media");
  let node = (options.images || {})[block.id];
  const src = "/files/" + block.id, onImage = options.onImage;
  if (!node) {
    node = el("button", "block-media__image");
    node.type = "button";
    node.setAttribute("aria-label", t("common.enlarge_image"));
    const img = document.createElement("img");
    img.alt = "";           // its description is written under it
    img.onerror = () => { node.classList.add("is-missing"); };
    img.src = src;
    node.appendChild(img);
    node.addEventListener("click", () => { onImage(src); });
  }
  images[block.id] = node;
  figure.appendChild(node);
  const caption = el("figcaption", "block-media__caption");
  if (block.label) caption.appendChild(el("span", "block-label", block.label));
  caption.appendChild(el("span", block.alt ? "" : "block-media__missing", block.alt || t("common.no_description")));
  figure.appendChild(caption);
  return figure;
}

/* Lines of values, those to watch flagged : a list, null without any. */
function factsNode(block) {
  const facts = (block.facts || []).filter((fact) => fact && fact.values && fact.values.length);
  if (!facts.length) return null;
  const list = el("dl", "block-facts");
  facts.forEach((fact) => {
    list.appendChild(el("dt", null, fact.label));
    const values = el("dd");
    fact.values.forEach((value) => { values.appendChild(el("span", "tag" + (fact.warn ? " tag--warn" : ""), value)); });
    list.appendChild(values);
  });
  return list;
}

/* Small tiles side by side (e.g. the days of a forecast), read as a list. */
function tilesNode(block) {
  const tiles = (block.tiles || []).filter(Boolean);
  if (!tiles.length) return null;
  const box = el("div"), list = el("div", "block-tiles");
  if (block.label) box.appendChild(el("span", "block-label", block.label));
  list.setAttribute("role", "list");
  if (block.label) list.setAttribute("aria-label", block.label);
  tiles.forEach((tile) => {
    const node = el("div", "block-tile" + (!TONES.includes(tile.tone) ? "" : " block-tile--" + tile.tone));
    node.setAttribute("role", "listitem");
    const icon = iconNode(tile.icon, tile.alt);
    if (tile.title) node.appendChild(el("span", "block-tile__title", tile.title));
    if (icon) node.appendChild(icon);
    if (tile.value) node.appendChild(el("span", "block-tile__value", tile.value));
    if (tile.detail) node.appendChild(el("span", "block-tile__detail", tile.detail));
    list.appendChild(node);
  });
  box.appendChild(list);
  return box;
}

/* A board : rows of cells, read as a table. */
function gridNode(block) {
  const rows = block.rows || [];
  if (!rows.length || !rows[0].length) return null;
  const table = el("div", "block-grid");
  table.setAttribute("role", "table");
  table.setAttribute("aria-label", block.label || t("blocks.grid"));
  table.style.setProperty("--cols", rows[0].length);
  rows.forEach((cells) => {
    const row = el("div", "block-grid__row");
    row.setAttribute("role", "row");
    cells.forEach((cell) => {
      if (typeof cell === "string") cell = { text: cell };     // a neutral one
      const tone = !TONES.includes(cell.tone) ? "" : " block-grid__cell--" + cell.tone;
      const node = el("div", "block-grid__cell" + tone + (cell.mark ? " is-marked" : ""), cell.text || "");
      node.setAttribute("role", "cell");
      if (!cell.text) node.setAttribute("aria-label", t("blocks.empty_cell"));
      row.appendChild(node);
    });
    table.appendChild(row);
  });
  return table;
}

/* A unified difference, per file : its lines colored, a long one folded. */
function diffNode(block) {
  const diff = block.text || "";
  if (!diff) return el("p", "block-note", t("blocks.no_change"));
  const box = el("div", "block-diff");
  const files = parseDiff(diff), total = diff.split("\n").length;
  files.forEach((file) => {
    const details = el("details", "diff-file");
    details.open = total <= FOLD_LINES || files.length === 1;
    const summary = el("summary", "diff-file__head");
    summary.appendChild(el("span", "diff-file__name", file.name));
    if (file.added) summary.appendChild(el("span", "diff-file__add", "+" + file.added));
    if (file.removed) summary.appendChild(el("span", "diff-file__del", "−" + file.removed));
    details.appendChild(summary);
    const pre = el("pre", "diff");
    file.lines.forEach((line) => {
      const kind = line.charAt(0) === "+" ? " diff__line--add" : line.charAt(0) === "-" ? " diff__line--del"
        : line.startsWith("@@") ? " diff__line--hunk" : line === "[…]" ? " diff__line--cut" : "";
      pre.appendChild(el("span", "diff__line" + kind, line + "\n"));
    });
    details.appendChild(pre);
    box.appendChild(details);
  });
  return box;
}

/* The files of a unified difference : [{name, lines, added, removed}]. */
function parseDiff(diff) {
  const files = [];
  let file = null;
  const lines = String(diff || "").replace(/\n$/, "").split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith("--- ") && i + 1 < lines.length && lines[i + 1].startsWith("+++ ")) {
      const before = line.slice(4), after = lines[i + 1].slice(4);
      const name = after !== "/dev/null" ? after : before;
      file = { name: name.replace(/^[ab]\//, ""), lines: [], added: 0, removed: 0 };
      if (before === "/dev/null") file.name = t("blocks.new_file", { name: file.name });
      else if (after === "/dev/null") file.name = t("blocks.deleted_file", { name: file.name });
      files.push(file);
      i++;
      continue;
    }
    if (!file) {
      file = { name: "", lines: [], added: 0, removed: 0 };
      files.push(file);
    }
    if (line.charAt(0) === "+") file.added++;
    else if (line.charAt(0) === "-") file.removed++;
    file.lines.push(line);
  }
  return files;
}
