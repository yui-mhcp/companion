/* The tab of the identity : the shared layers, their cards and their lines — each line with its key, the conversation it
   came from and its status. */
import { el, nest, tag } from "../../../core/dom.js";
import { label, t } from "../../../core/i18n.js";
import { lineNode } from "../../cards.js";
import { empty } from "../panel.js";

export function identityTab(panel, body) {
  const spaces = panel.spaces;
  body.appendChild(policyNode(spaces));
  if (!spaces.layers.length) body.appendChild(empty(t("admin.no_layers")));
  spaces.layers.forEach((layer) => { body.appendChild(layerNode(panel, layer)); });
}

function layerNode(panel, layer) {
  const prefix = "layer/" + layer.name + "/", title = el("h2", "panel-section__title", layer.name);
  title.appendChild(tag(label("admin.access", layer.access, layer.access), layer.access === "open" ? "ok" : "warn"));
  const nodes = panel.tree(prefix, layer.cards, (card) => {
    return card.lines.map((line) => sharedLine(panel, layer, card, line, prefix + card.name)).filter(Boolean);
  }, { shown: (card) => card.lines.length || card.description });
  return nest("section", "panel-section", [
    title,
    el("p", "panel-section__meta", t("admin.roots", {
      names: layer.roots.map((root) => panel.displayName(root)).join(", ") || "—"
    })),
    ...(nodes.length ? nodes : [empty(t(panel.filter ? "admin.no_match" : "admin.empty_layer"))])
  ]);
}

function sharedLine(panel, layer, card, line, cardKey) {
  const id = (card.ids || {})[line], key = id ? layer.name + ":" + id[0] : null;
  if (!panel.matches([line, card.name, key])) return null;
  const shared = key && panel.layers.lines[key];
  const item = lineNode(line, [
    key && el("code", "key-tag", key + (id[1] > 1 ? " · v" + id[1] : "")),
    shared && shared.origin && tag(t("admin.from", { conv: shared.origin }))
  ]);
  return shared ? panel.lineStatus.decorate(item, panel.lineStatus.sharedTarget(key, cardKey)) : item;
}

/* What the identity shares and with whom, the conversation holding it. */
function policyNode(spaces) {
  const publish = spaces.policy && spaces.policy.publish;
  const occupant = (spaces.conversations || []).find((conv) => conv.occupant);
  const description = (occupant && occupant.description) || null;
  return nest("div", "panel-summary", [
    el("p", null, publish ? t("admin.policy.publish", {
      publishers: Array.isArray(publish.publishers) ? publish.publishers.join(", ") : publish.publishers,
      concurrency: t(publish.concurrency === "exclusive" ? "admin.policy.exclusive" : "admin.policy.parallel")
    }) : t("admin.policy.none")),
    el("p", null, spaces.occupant
      ? t(description ? "admin.policy.occupied_described" : "admin.policy.occupied", { conv: spaces.occupant, description })
      : t("admin.policy.free"))
  ]);
}
