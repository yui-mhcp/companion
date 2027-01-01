/*
 * The memory of a room, for its members, read only : the cards the assistant keeps of the room, as their
 * tree (`parent`), each with its lines and those the room shared with the identity of the assistant. Nothing of what its
 * gate decided is shown. Read from the bot (a `memory` request) when the panel opens, and again on demand.
 */
import { el, nest, tag } from "../../core/dom.js";
import { errorText } from "../../core/errors.js";
import { t } from "../../core/i18n.js";
import { cardNode, cardTree, lineNode } from "../cards.js";
import { Panel, empty, note } from "./panel.js";

export class MemoryPanel extends Panel {
  /*
   * options (besides those of a panel) :
   *   - name             : the assistant
   *   - request(channel) : a Promise of the memory of the room `channel` (rejected with {code})
   *   - room(id)         : the room `id` of the user ({id, name}), null when it is not one anymore
   *   - connected()      : whether the socket is open
   */
  constructor(options) {
    super("memory", {
      hash: "#room-memory", title: t("memory.title"), closeLabel: t("memory.close"), refreshLabel: t("common.refresh"), ...options
    });
  }

  reset() {
    this.roomId = null;
    this.data = null;
    this.loading = false;
    this.error = null;
    this.expanded = new Set();
  }

  /* Show the memory of the room `roomId`. */
  show(roomId) { this.open(() => { this.roomId = roomId; }); }

  load() {
    const roomId = this.roomId;
    if (!roomId || this.loading) return;
    this.loading = true;
    this.error = null;
    this.changed();
    this.options.request(roomId).then((data) => {
      if (this.roomId === roomId) this.data = data || { cards: [] };
    }).catch((err) => {
      if (this.roomId === roomId) this.error = errorText(err && err.code, "memory.errors");
    }).then(() => {
      if (this.roomId !== roomId) return;
      this.loading = false;
      this.changed();
    });
  }

  /* The app rendered : the memory of a room the user left is not shown anymore. */
  render() {
    if (this.isOpen() && !this.options.room(this.roomId)) this.close();
    super.render();
  }

  signature() { return [this.options.connected(), this.options.room(this.roomId).name]; }

  build(body) {
    const connected = this.options.connected();
    this.title.textContent = t("memory.title_of", { name: this.options.room(this.roomId).name });
    this.status.textContent = this.loading ? t("common.reading") : "";
    this.refreshButton.disabled = !connected || this.loading;

    const column = el("div", "panel-column");
    body.appendChild(column);
    if (!connected && !this.data) column.appendChild(empty(t("memory.offline")));
    else if (this.error) column.appendChild(note(this.error, "error"));
    else if (this.data) {
      column.appendChild(this.summary());
      const nodes = this.tree();
      column.append(...(nodes.length ? nodes : [empty(t("memory.empty"))]));
    }
  }

  summary() {
    const data = this.data, names = data.names || {};
    const people = (data.participants || []).map((id) => names[id] || id);
    return nest("div", "panel-summary", [
      data.description && el("p", null, data.description),
      people.length && el("p", null, t("cards.participants", { names: people.join(", ") })),
      el("p", null, t("memory.summary"))
    ]);
  }

  tree() {
    const build = (node) => this.card(node, node.children.map(build).filter(Boolean));
    return cardTree(this.data.cards || []).map(build).filter(Boolean);
  }

  /* A card, those of its lines it shared marked, null when it holds nothing. */
  card({ card }, children) {
    const shared = card.shared || [];
    const lines = card.lines.map((line) => lineNode(line))
      .concat(shared.map((line) => lineNode(line, [tag(t("memory.shared"))], true)));
    if (!lines.length && !children.length) return null;
    return cardNode(card.name, {
      name: this.displayName(card.name), description: card.description, count: lines.length, below: children.length
    }, lines, children, this.expanded);
  }

  /* The name of a card as the members read it : the assistant, the room, else its own name. */
  displayName(name) {
    if (name === "agent") return this.data.agent_card || this.options.name;
    return name === "user" ? t("memory.this_room") : name;
  }
}
