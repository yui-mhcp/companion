/*
 * The blocks of a view (`BLOCKS` of models/nlu/tools/views.py) : what a tool shows, drawn whatever the tool — beside the
 * thread (views/live.js) and in the review of a delivery (views/review.js). A key left out is at its default, an unknown
 * block is skipped.
 */
import { el } from "../dom.js";
import { iconNode } from "../icons.js";
import { renderMarkdown } from "../markdown.js";
import { t } from "../i18n.js";

var TONES = ["accent", "agent", "ok", "warn", "danger"];

// a difference longer than this (lines) is folded per file
var FOLD_LINES = 400;

/*
 * Appends the `blocks` to `root`. options : {onImage(src), images (upload id -> its node, those of the version before : an
 * image kept has no flash)}. Returns the images drawn (the same map, for the next version).
 */
export function renderBlocks(root, blocks, options) {
  var images = {};
  (blocks || []).forEach(function (block) {
    var node = blockNode(block || {}, options, images);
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
  var box = el("div", "block-text"), content;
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
  var figure = el("figure", "block-media"), node = (options.images || {})[block.id], src = "/files/" + block.id, onImage = options.onImage;
  if (!node) {
    node = el("button", "block-media__image");
    node.type = "button";
    node.setAttribute("aria-label", t("common.enlarge_image"));
    var img = document.createElement("img");
    img.alt = "";           // its description is written under it
    img.onerror = function () { node.classList.add("is-missing"); };
    img.src = src;
    node.appendChild(img);
    node.addEventListener("click", function () { onImage(src); });
  }
  images[block.id] = node;
  figure.appendChild(node);
  var caption = el("figcaption", "block-media__caption");
  if (block.label) caption.appendChild(el("span", "block-label", block.label));
  caption.appendChild(el("span", block.alt ? "" : "block-media__missing", block.alt || t("common.no_description")));
  figure.appendChild(caption);
  return figure;
}

/* Lines of values, those to watch flagged : a list, null without any. */
function factsNode(block) {
  var facts = (block.facts || []).filter(function (fact) { return fact && fact.values && fact.values.length; });
  if (!facts.length) return null;
  var list = el("dl", "block-facts");
  facts.forEach(function (fact) {
    list.appendChild(el("dt", null, fact.label));
    var values = el("dd");
    fact.values.forEach(function (value) { values.appendChild(el("span", "tag" + (fact.warn ? " tag--warn" : ""), value)); });
    list.appendChild(values);
  });
  return list;
}

/* Small tiles side by side (e.g. the days of a forecast), read as a list. */
function tilesNode(block) {
  var tiles = (block.tiles || []).filter(Boolean);
  if (!tiles.length) return null;
  var box = el("div"), list = el("div", "block-tiles");
  if (block.label) box.appendChild(el("span", "block-label", block.label));
  list.setAttribute("role", "list");
  if (block.label) list.setAttribute("aria-label", block.label);
  tiles.forEach(function (tile) {
    var node = el("div", "block-tile" + (TONES.indexOf(tile.tone) === -1 ? "" : " block-tile--" + tile.tone));
    node.setAttribute("role", "listitem");
    var icon = iconNode(tile.icon, tile.alt);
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
  var rows = block.rows || [];
  if (!rows.length || !rows[0].length) return null;
  var table = el("div", "block-grid");
  table.setAttribute("role", "table");
  table.setAttribute("aria-label", block.label || t("blocks.grid"));
  table.style.setProperty("--cols", rows[0].length);
  rows.forEach(function (cells) {
    var row = el("div", "block-grid__row");
    row.setAttribute("role", "row");
    cells.forEach(function (cell) {
      if (typeof cell === "string") cell = { text: cell };     // a neutral one
      var tone = TONES.indexOf(cell.tone) === -1 ? "" : " block-grid__cell--" + cell.tone;
      var node = el("div", "block-grid__cell" + tone + (cell.mark ? " is-marked" : ""), cell.text || "");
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
  var diff = block.text || "";
  if (!diff) return el("p", "block-note", t("blocks.no_change"));
  var box = el("div", "block-diff");
  var files = parseDiff(diff), total = diff.split("\n").length;
  files.forEach(function (file) {
    var details = el("details", "diff-file");
    details.open = total <= FOLD_LINES || files.length === 1;
    var summary = el("summary", "diff-file__head");
    summary.appendChild(el("span", "diff-file__name", file.name));
    if (file.added) summary.appendChild(el("span", "diff-file__add", "+" + file.added));
    if (file.removed) summary.appendChild(el("span", "diff-file__del", "−" + file.removed));
    details.appendChild(summary);
    var pre = el("pre", "diff");
    file.lines.forEach(function (line) {
      var kind = line.charAt(0) === "+" ? " diff__line--add" : line.charAt(0) === "-" ? " diff__line--del"
        : line.indexOf("@@") === 0 ? " diff__line--hunk" : line === "[…]" ? " diff__line--cut" : "";
      pre.appendChild(el("span", "diff__line" + kind, line + "\n"));
    });
    details.appendChild(pre);
    box.appendChild(details);
  });
  return box;
}

/* The files of a unified difference : [{name, lines, added, removed}]. */
function parseDiff(diff) {
  var files = [], file = null, lines = String(diff || "").replace(/\n$/, "").split("\n");
  for (var i = 0; i < lines.length; i++) {
    var line = lines[i];
    if (line.indexOf("--- ") === 0 && i + 1 < lines.length && lines[i + 1].indexOf("+++ ") === 0) {
      var before = line.slice(4), after = lines[i + 1].slice(4);
      var name = after !== "/dev/null" ? after : before;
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
