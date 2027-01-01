/* The shared layers of the memory of the assistant (`spaces.layers`), and how the views name them. */
import { t } from "../../../core/i18n.js";

// the least open first (the order of the statuses of a line)
const RANKS = { announced: 0, open: 1 };

function rank(layer) { return RANKS[layer.access] === undefined ? 2 : RANKS[layer.access]; }

export class Layers {
  constructor(layers) {
    this.all = layers || [];
    this.lines = this.sharedLines();
  }

  /* The names of the layers, the least open first. */
  names() { return this.all.slice().sort((a, b) => rank(a) - rank(b)).map((layer) => layer.name); }

  /* The layer `name`, undefined when unknown. */
  get(name) { return this.all.find((layer) => layer.name === name); }

  /* The label of the status « in the layer `name` » : its access, its name when several layers share it. */
  label(name) {
    const layer = this.get(name);
    if (!layer) return name;
    const access = layer.access === "open" ? t("admin.layer_open") : layer.access === "announced" ? t("admin.layer_announced") : null;
    const alone = this.all.filter((other) => other.access === layer.access).length === 1;
    return access && alone ? access : (access || name) + " (" + name + ")";
  }

  /* {key : {layer, card, line, origin, shareable, pointer}} : the lines of the layers, by their key. */
  sharedLines() {
    const shared = {};
    this.all.forEach((layer) => layer.cards.forEach((card) => card.lines.forEach((line) => {
      const id = (card.ids || {})[line];
      if (!id) return;
      shared[layer.name + ":" + id[0]] = {
        layer: layer.name, card: card.name, line, origin: (card.origins || {})[line] || null,
        shareable: card.shareable || [], pointer: (card.pointers || []).includes(line)
      };
    })));
    return shared;
  }
}
