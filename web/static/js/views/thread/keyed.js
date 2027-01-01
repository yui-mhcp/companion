/*
 * The nodes of a list rendered incrementally : each one has a key and is built again only when its signature (what it
 * shows) changes, so that a streamed answer does not rebuild the whole thread.
 */
export class KeyedNodes {
  constructor(container) {
    this.container = container;
    this.nodes = new Map();           // key -> {el, sig (a json), parts}
  }

  /* The node of `key` ; `build(el, previous)` fills it, emptied, when `parts` changed (`previous` : those it showed). */
  get(key, parts, build) {
    let node = this.nodes.get(key);
    if (!node) {
      node = { el: document.createElement("div"), sig: null, parts: null };
      node.el.dataset.key = key;
      this.nodes.set(key, node);
    }
    const sig = JSON.stringify(parts);
    if (node.sig !== sig) {
      const previous = node.parts;
      node.sig = sig;
      node.parts = parts;
      const focused = node.el.contains(document.activeElement) ? document.activeElement.dataset.focus : null;
      node.el.textContent = "";
      build(node.el, previous);
      // a button built again keeps the focus
      if (focused) Array.from(node.el.children).filter((child) => child.dataset.focus === focused).forEach((child) => { child.focus(); });
    }
    return node.el;
  }

  /* Show `elements` (nodes of this list), in order, and forget the others. */
  show(elements) {
    const { container } = this, kept = new Map();
    elements.forEach((element, i) => {
      kept.set(element.dataset.key, this.nodes.get(element.dataset.key));
      if (container.children[i] !== element) container.insertBefore(element, container.children[i] || null);
    });
    while (container.children.length > elements.length) container.removeChild(container.lastChild);
    this.nodes = kept;
  }
}
