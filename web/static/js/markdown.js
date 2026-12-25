/*
 * A small Markdown renderer for the answers of the assistant.
 *
 * Safe by construction : it builds DOM nodes (text nodes, a fixed set of elements) and never
 * parses HTML — a `<script>` in an answer is displayed as text. Links only keep the http(s) and
 * mailto schemes.
 *
 * It covers what a chat model writes : paragraphs (a single newline is a line break), headings,
 * lists (nested by indentation, ordered or not), quotes, fenced code blocks, tables, horizontal
 * rules, and the inline forms (`code`, **bold**, *italic*, ~~strike~~, [links](https://…), bare
 * urls). It is tolerant of the incomplete text of a streamed answer : an unclosed code fence
 * runs to the end, an unclosed emphasis stays literal.
 */
import { el } from "./dom.js";

var FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([\w+#.-]*)\s*$/;
var HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
var RULE = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
var QUOTE = /^\s{0,3}>\s?(.*)$/;
var ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
var TABLE_SEP = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
var SAFE_URL = /^(https?:\/\/|mailto:)/i;

/* Render `text` into a fresh DocumentFragment. */
export function renderMarkdown(text) {
  var fragment = document.createDocumentFragment();
  renderBlocks((text || "").replace(/\r\n?/g, "\n").split("\n"), fragment);
  return fragment;
}

function isBlank(line) { return !line.trim(); }

function startsBlock(line, next) {
  return FENCE.test(line) || HEADING.test(line) || RULE.test(line) || QUOTE.test(line)
    || ITEM.test(line) || (line.indexOf("|") !== -1 && next !== undefined && TABLE_SEP.test(next));
}

function renderBlocks(lines, parent) {
  var i = 0;
  while (i < lines.length) {
    var line = lines[i], match;

    if (isBlank(line)) { i++; continue; }

    if ((match = FENCE.exec(line))) {
      i = renderCode(lines, i, match, parent);
    } else if ((match = HEADING.exec(line))) {
      var heading = el("h" + Math.min(6, match[1].length + 2), "md-heading");
      renderInline(match[2], heading);
      parent.appendChild(heading);
      i++;
    } else if (RULE.test(line)) {
      parent.appendChild(el("hr"));
      i++;
    } else if (QUOTE.test(line)) {
      var quoted = [];
      while (i < lines.length && (match = QUOTE.exec(lines[i]))) { quoted.push(match[1]); i++; }
      var quote = el("blockquote");
      renderBlocks(quoted, quote);
      parent.appendChild(quote);
    } else if (ITEM.test(line)) {
      i = renderList(lines, i, parent);
    } else if (line.indexOf("|") !== -1 && i + 1 < lines.length && TABLE_SEP.test(lines[i + 1])) {
      i = renderTable(lines, i, parent);
    } else {
      var paragraph = [];
      while (i < lines.length && !isBlank(lines[i])
             && (!paragraph.length || !startsBlock(lines[i], lines[i + 1]))) {
        paragraph.push(lines[i].trim());
        i++;
      }
      var p = el("p");
      paragraph.forEach(function (text, k) {
        if (k) p.appendChild(el("br"));
        renderInline(text, p);
      });
      parent.appendChild(p);
    }
  }
}

function renderCode(lines, i, match, parent) {
  var fence = match[1], body = [];
  i++;
  while (i < lines.length && !(lines[i].trim().indexOf(fence) === 0 && !lines[i].trim().slice(fence.length).trim())) {
    body.push(lines[i]);
    i++;
  }
  var pre = el("pre", "md-code");
  if (match[2]) pre.dataset.lang = match[2];
  var code = el("code");
  code.textContent = body.join("\n");
  pre.appendChild(code);
  parent.appendChild(pre);
  return i + 1;                 // past the closing fence (or the end)
}

function indentOf(text) {
  var n = 0;
  for (var k = 0; k < text.length; k++) {
    if (text[k] === " ") n++;
    else if (text[k] === "\t") n += 4;
    else break;
  }
  return n;
}

/* A list and its nested lists : the items indented deeper than the first one belong to it. */
function renderList(lines, i, parent) {
  var first = ITEM.exec(lines[i]);
  var base = indentOf(first[1]);
  var ordered = /\d/.test(first[2]);
  var list = el(ordered ? "ol" : "ul");
  if (ordered && parseInt(first[2], 10) !== 1) list.start = parseInt(first[2], 10);

  var item = null, content = [];
  function flush() {
    if (!item) return;
    renderItem(content, item);
    list.appendChild(item);
  }

  while (i < lines.length) {
    var line = lines[i], match = ITEM.exec(line);
    if (match && indentOf(match[1]) <= base) {
      if (/\d/.test(match[2]) !== ordered) break;   // another kind of list
      flush();
      item = el("li");
      content = [match[3]];
    } else if (isBlank(line)) {
      // a blank line ends the list unless the next line goes on with it
      var next = lines[i + 1];
      if (next === undefined || (!ITEM.test(next) && indentOf(next) <= base)) { i++; break; }
      content.push("");
    } else if (indentOf(line) > base) {
      content.push(line.slice(Math.min(indentOf(line), base + 2)));
    } else if (!startsBlock(line, lines[i + 1])) {
      content.push(line.trim());                   // a lazy continuation of the item
    } else {
      break;
    }
    i++;
  }
  flush();
  parent.appendChild(list);
  return i;
}

/* The content of a list item : a single paragraph is rendered inline (no <p> margins). */
function renderItem(content, item) {
  var simple = content.every(function (line, k) { return k === 0 || (!ITEM.test(line) && !isBlank(line) && !startsBlock(line)); });
  if (simple) {
    content.forEach(function (text, k) {
      if (k) item.appendChild(el("br"));
      renderInline(text.trim(), item);
    });
  } else {
    renderBlocks(content, item);
  }
}

function splitRow(line) {
  var row = line.trim();
  if (row[0] === "|") row = row.slice(1);
  if (row[row.length - 1] === "|") row = row.slice(0, -1);
  return row.split("|").map(function (cell) { return cell.trim(); });
}

function renderTable(lines, i, parent) {
  var header = splitRow(lines[i]);
  var aligns = splitRow(lines[i + 1]).map(function (cell) {
    var left = cell[0] === ":", right = cell[cell.length - 1] === ":";
    return left && right ? "center" : right ? "right" : left ? "left" : "";
  });
  var wrap = el("div", "md-table");
  var table = el("table"), thead = el("thead"), tbody = el("tbody"), tr = el("tr");

  header.forEach(function (cell, k) {
    var th = el("th");
    if (aligns[k]) th.style.textAlign = aligns[k];
    renderInline(cell, th);
    tr.appendChild(th);
  });
  thead.appendChild(tr);
  i += 2;

  while (i < lines.length && lines[i].indexOf("|") !== -1 && !isBlank(lines[i])) {
    var row = el("tr");
    splitRow(lines[i]).forEach(function (cell, k) {
      if (k >= header.length) return;
      var td = el("td");
      if (aligns[k]) td.style.textAlign = aligns[k];
      renderInline(cell, td);
      row.appendChild(td);
    });
    tbody.appendChild(row);
    i++;
  }
  table.appendChild(thead);
  table.appendChild(tbody);
  wrap.appendChild(table);
  parent.appendChild(wrap);
  return i;
}

/* ── Inline ──────────────────────────────────────────────────────────────────────────────── */

var INLINE = [
  { re: /\\([\\`*_{}\[\]()#+\-.!~|>])/, render: function (m, parent) { parent.appendChild(document.createTextNode(m[1])); } },
  { re: /(`+)([\s\S]*?[^`])\1(?!`)/, render: function (m, parent) {
      var code = el("code", "md-inline-code");
      code.textContent = m[2].replace(/^ (.*) $/, "$1");
      parent.appendChild(code);
    } },
  { re: /\[([^\]\n]+)\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/, render: function (m, parent) {
      if (!SAFE_URL.test(m[2])) { renderInline(m[1], parent); return; }
      parent.appendChild(link(m[2], m[1]));
    } },
  { re: /(\*\*|__)(?=\S)([\s\S]*?\S)\1/, render: function (m, parent) { wrapInline("strong", m[2], parent); } },
  { re: /~~(?=\S)([\s\S]*?\S)~~/, render: function (m, parent) { wrapInline("del", m[1], parent); } },
  { re: /(^|[^\w*])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?!\w)/, lead: true, render: function (m, parent) { wrapInline("em", m[2], parent); } },
  { re: /(^|[^\w_])_(?=[^\s_])([^_\n]*?[^\s_])_(?!\w)/, lead: true, render: function (m, parent) { wrapInline("em", m[2], parent); } },
  { re: /https?:\/\/[^\s<>()]+[^\s<>().,;:!?'")\]]/, render: function (m, parent) { parent.appendChild(link(m[0], m[0], true)); } }
];

function link(url, label, plain) {
  var a = el("a");
  a.href = url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  // a bare url is its own label : rendering it inline would match it again
  if (plain) a.textContent = label;
  else renderInline(label, a);
  return a;
}

function wrapInline(tag, text, parent) {
  var node = el(tag);
  renderInline(text, node);
  parent.appendChild(node);
}

/* Render the inline forms of `text` into `parent` : the earliest match wins, recursively. */
export function renderInline(text, parent) {
  while (text) {
    var best = null, bestIndex = text.length, bestRule = null;
    for (var k = 0; k < INLINE.length; k++) {
      var match = INLINE[k].re.exec(text);
      if (!match) continue;
      // the rules with a `lead` capture the character before the marker : it stays text
      var index = match.index + (INLINE[k].lead ? match[1].length : 0);
      if (index < bestIndex) { best = match; bestIndex = index; bestRule = INLINE[k]; }
    }
    if (!best) break;

    if (bestIndex) parent.appendChild(document.createTextNode(text.slice(0, bestIndex)));
    bestRule.render(best, parent);
    text = text.slice(best.index + best[0].length);
  }
  if (text) parent.appendChild(document.createTextNode(text));
}
