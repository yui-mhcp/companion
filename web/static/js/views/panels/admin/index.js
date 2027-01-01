/*
 * The administration of the memory of the assistant (admins only), three tabs read from the bot (`admin` requests) : its
 * identity (identity.js), the journal of its changes (journal.js), its conversations (conversations.js). The status of a
 * line is changed from any of them (status.js).
 *
 * What it reads is private : it lives in this panel only, forgotten when it closes.
 */
import { button, el, nest, plainButton } from "../../../core/dom.js";
import { errorText } from "../../../core/errors.js";
import { t } from "../../../core/i18n.js";
import { cardNode, cardTree, descendants } from "../../cards.js";
import { Panel, empty } from "../panel.js";
import { backNode, conversationTab, conversationsTab } from "./conversations.js";
import { identityTab } from "./identity.js";
import { journalTab } from "./journal.js";
import { Layers } from "./layers.js";
import { LineStatus } from "./status.js";

const JOURNAL_PAGE = 200;

export class AdminPanel extends Panel {
  /*
   * options (besides those of a panel) :
   *   - request(action, params) : a Promise of the `data` of an `admin` message (rejected with {code})
   *   - connection()            : "open" | "off" | "booting" | "connecting"
   *   - llmReady()              : whether the language model is loaded (a change of status loads it otherwise)
   *   - onWake()                : wake the machine up
   */
  constructor(options) {
    super("admin", {
      hash: "#memory", title: t("menu.memory"), closeLabel: t("admin.close"), refreshLabel: t("common.refresh"), ...options
    });
    this.lineStatus = new LineStatus(this, () => { this.load(); });
    this.tabs = [
      this.tabNode("identity", t("admin.tab_identity")), this.tabNode("journal", t("admin.tab_journal")),
      this.tabNode("conversations", t("admin.tab_conversations"))
    ];
    const list = nest("div", "panel__tabs", this.tabs);
    list.setAttribute("role", "tablist");
    list.setAttribute("aria-label", t("admin.tabs"));

    this.filterInput = el("input", "panel__filter");
    this.filterInput.type = "search";
    this.filterInput.id = "admin-filter";
    this.filterInput.autocomplete = "off";
    this.filterInput.placeholder = t("admin.filter_hint");
    this.filterInput.setAttribute("aria-label", t("admin.filter"));
    this.filterInput.addEventListener("input", () => {
      this.filter = this.filterInput.value.trim().toLowerCase();
      this.changed();
    });
    this.body.before(list, nest("div", "panel__tools", [this.filterInput]));
    this.body.setAttribute("role", "tabpanel");
  }

  reset() {
    this.tab = "identity";
    this.filter = "";
    if (this.filterInput) this.filterInput.value = "";
    this.spaces = null;           // `spaces` : the layers, the policy, the conversations (counts)
    this.layers = new Layers();
    this.journal = null;          // {events, total}
    this.journalLimit = JOURNAL_PAGE;
    this.conversation = null;     // the cards of the conversation opened (`conversation`)
    this.openConv = null;         // its id
    this.loading = new Set();     // the reads in progress
    this.errors = {};             // read -> code
    this.expanded = new Set();    // the keys of the open cards
    if (this.lineStatus) this.lineStatus.reset();
  }

  tabNode(name, text) {
    const node = plainButton(text, "panel__tab", () => { this.select(name); });
    node.id = "admin-tab-" + name;
    node.dataset.tab = name;
    node.setAttribute("role", "tab");
    node.setAttribute("aria-controls", "admin-body");
    node.addEventListener("keydown", (e) => {
      // a tab list : the arrows move between the tabs
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const index = this.tabs.indexOf(node) + (e.key === "ArrowRight" ? 1 : -1);
      const next = this.tabs[(index + this.tabs.length) % this.tabs.length];
      this.select(next.dataset.tab);
      next.focus();
    });
    return node;
  }

  select(tab) {
    if (tab === this.tab) return;
    this.tab = tab;
    this.lineStatus.confirming = null;
    if (tab === "journal" && !this.journal) this.readJournal();
    this.changed();
  }

  escape() { return this.lineStatus.cancel(); }

  isConnected() { return this.options.connection() === "open"; }

  /* Whether the filter keeps something said by `texts`. */
  matches(texts) {
    return !this.filter || texts.some((text) => text && String(text).toLowerCase().includes(this.filter));
  }

  /* The name of a card as the agent reads it : its identity under the slug of its name. */
  displayName(name) {
    if (name !== "agent") return name;
    return (this.conversation && this.conversation.agent_card) || (this.spaces && this.spaces.agent_card) || name;
  }

  // ── Reads ────────────────────────────────────────────────────────────────────────────
  /* Read again what the current tab shows (the spaces always : the keys of the shared lines). */
  load() {
    if (!this.isOpen()) return;
    this.read("spaces", {}, (data) => {
      this.spaces = data;
      this.layers = new Layers(data.layers);
    });
    if (this.tab === "journal" || this.journal) this.readJournal();
    if (this.openConv) this.openConversation(this.openConv);
  }

  read(action, params, keep) {
    if (this.loading.has(action)) return;
    const loading = this.loading;           // another one once the panel was closed
    loading.add(action);
    delete this.errors[action];
    this.changed();
    this.options.request(action, params).then((data) => {
      if (this.loading === loading) keep(data);
    }).catch((err) => {
      if (this.loading === loading) this.errors[action] = (err && err.code) || "internal";
    }).then(() => {
      loading.delete(action);
      this.changed();
    });
  }

  readJournal() { this.read("journal", { limit: this.journalLimit }, (data) => { this.journal = data; }); }

  moreJournal() {
    this.journalLimit += JOURNAL_PAGE;
    this.readJournal();
  }

  openConversation(id) {
    if (this.openConv !== id) this.conversation = null;
    this.openConv = id;
    this.read("conversation", { conv: id }, (data) => { this.conversation = data; });
  }

  closeConversation() {
    this.openConv = null;
    this.conversation = null;
    this.lineStatus.confirming = null;
    delete this.errors.conversation;
    this.changed();
  }

  // ── Render ───────────────────────────────────────────────────────────────────────────
  signature() { return [this.options.connection(), this.options.llmReady()]; }

  build(body) {
    this.tabs.forEach((node) => {
      const selected = node.dataset.tab === this.tab;
      node.setAttribute("aria-selected", selected ? "true" : "false");
      node.tabIndex = selected ? 0 : -1;
    });
    body.setAttribute("aria-labelledby", "admin-tab-" + this.tab);
    this.refreshButton.disabled = !this.isConnected();
    this.status.textContent = this.loading.size ? t("common.reading") : "";

    body.append(...[this.offlineNode(), this.lineStatus.doneNode()].filter(Boolean));
    if (this.tab === "identity") this.show(body, "spaces", this.spaces, identityTab);
    else if (this.tab === "journal") this.show(body, "journal", this.journal, journalTab);
    else if (!this.openConv) this.show(body, "spaces", this.spaces, conversationsTab);
    else {
      const conv = this.conversation;
      body.appendChild(backNode(this));
      this.show(body, "conversation", conv && conv.id === this.openConv ? conv : null, conversationTab);
    }
  }

  /* The tab `build` of the data of the read `action`, or its state : loading, failed (with a retry). */
  show(body, action, data, build) {
    if (this.errors[action]) {
      body.appendChild(nest("div", "panel-note panel-note--error", [
        el("span", null, errorText(this.errors[action], "admin.errors")), button(t("common.retry"), null, () => { this.load(); })
      ]));
    } else if (!data) body.appendChild(empty(this.loading.has(action) ? t("common.reading") : ""));
    else build(this, body);
  }

  offlineNode() {
    const connection = this.options.connection();
    if (connection === "open") return null;
    return nest("div", "panel-note", [
      el("span", null, t(connection === "off" ? "admin.offline" : connection === "booting" ? "status.booting" : "status.connecting")),
      connection === "off" && button(t("menu.wake"), null, () => { this.options.onWake(); })
    ]);
  }

  /*
   * The nodes of the roots of `cards` as their tree, what the filter leaves out dropped : `prefix` the prefix of their
   * keys, `lineNodes(card)` the nodes of the lines the filter keeps, `view` : `shown(card)` whether a card is worth showing
   * without a descendant to show, `tags(card)` / `extra(card)` its tags and its node before its lines.
   */
  tree(prefix, cards, lineNodes, view) {
    const { confirming } = this.lineStatus;
    const build = (node) => {
      const { card } = node, key = prefix + card.name, name = this.displayName(card.name);
      const children = node.children.map(build).filter(Boolean), lines = lineNodes(card);
      const kept = lines.length || children.length;
      if (!kept && !(this.filter ? this.matches([card.name, name, card.description]) : view.shown(card))) return null;

      // a card holding the confirmation of a change of status stays open, and so do its ancestors
      const holds = (confirming && confirming.cardKey === key) || children.some((child) => child.dataset.holds);
      const details = cardNode(key, {
        name, description: card.description, count: card.lines.length + (card.shared || []).length, below: descendants(node),
        tags: view.tags && view.tags(card), extra: view.extra && view.extra(card),
        empty: t(card.lines.length ? "admin.no_line_match" : "admin.no_lines")
      }, lines, children, this.expanded, holds || (this.filter && kept));
      if (holds) details.dataset.holds = "1";
      return details;
    };
    return cardTree(cards).map(build).filter(Boolean);
  }
}
