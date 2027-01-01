/*
 * The 3D avatar of the assistant (the `avatar` of the config, a deployment may have none) : where it is shown, what it
 * reacts to, its settings.
 *
 * One stage (avatar/stage.js), moved from one place to another, the `presence` :
 *   - `medallion` : the picture of the header, alive ;
 *   - `companion` : cut out, behind the composer. It ducks while the thread is read above its bottom, or when the place is
 *     short (the on-screen keyboard) ;
 *   - `face`      : a panel with a decor, a column beside the thread where the width allows it, above it elsewhere. It
 *     shares the column with what a tool shows (views/live.js) ;
 *   - `off`       : nothing, nothing downloaded.
 *
 * The engine and the model are loaded once the app is drawn, the portrait of the outfit shown in the meantime — and for
 * good on a device which cannot draw it.
 */
import { button, el, nest } from "../core/dom.js";
import { label, t } from "../core/i18n.js";

const PRESENCES = ["off", "medallion", "companion", "face"];
const PLACES = {
  medallion: { frame: "head", fps: 20, density: 2 },
  companion: { frame: "companion", fps: 30, density: 2 },
  face: { frame: "bust", fps: 30, density: 1.5 }
};
const LOAD_DELAY = 300;           // the app is drawn first
const TOOLS_DELAY = 5000;         // the buttons of the companion hide again
const MIN_THREAD = 300;           // the height (px) of the thread under which the companion ducks, at least
const HEADROOM = 1.3;             // the thread is this much higher than a companion who stands
const AWAY = 4 * 3600 * 1000;     // it greets a user gone for this long (ms)
const POINTER_DELAY = 1500;       // a pointer at rest is not looked at anymore

/*
 * nodes : {app, medallion, companion, companionTap, face, sheet, input, thread, convo} ; config : the avatar of
 * `web/avatar.py` (null : none) ; options : {pref(key, value), onChange() (the presence changed)}
 */
export class AvatarView {
  constructor(nodes, config, options) {
    this.nodes = nodes;
    this.config = config;
    this.options = options;
    this.stage = null;
    this.failed = false;
    this.syncing = null;
    this.again = false;
    this.told = { mood: "idle" };
    this.active = true;
    this.away = false;            // the thread is read above its bottom
    this.framing = "bust";
    this.pointer = null;
    this.toolsTimer = 0;
    this.settings = this.readSettings();
    if (!config) return;

    this.canvas = el("canvas", "avatar-canvas");
    this.canvas.setAttribute("aria-hidden", "true");
    this.portrait = el("img", "avatar-portrait");
    this.portrait.alt = "";

    [nodes.companion, nodes.face].forEach((node) => {
      const sleep = el("span", "avatar-sleep");
      sleep.setAttribute("aria-hidden", "true");
      ["z", "z", "z"].forEach((z) => { sleep.appendChild(el("i", null, z)); });
      node.appendChild(sleep);
    });

    nodes.companionTap.addEventListener("click", (e) => {
      this.showTools(!nodes.companion.classList.contains("is-open"));
      if (this.stage) this.stage.touch(e.detail ? e.clientY : null);
    });
    nodes.face.addEventListener("click", (e) => { if (e.target === this.canvas && this.stage) this.stage.touch(e.clientY); });
    nodes.companion.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && nodes.companion.classList.contains("is-open")) {
        e.stopPropagation();
        this.showTools(false);
        nodes.companionTap.focus();
      }
    });
    [nodes.companion, nodes.face].forEach((node) => {
      node.addEventListener("click", (e) => {
        const action = e.target.closest("[data-avatar-action]");
        if (action) this.act(action.dataset.avatarAction);
      });
    });
    nodes.sheet.addEventListener("click", (e) => { if (e.target === nodes.sheet) nodes.sheet.close(); });

    // what wakes it up
    const wake = () => { if (this.stage) this.stage.wake(); };
    ["pointerdown", "keydown"].forEach((name) => { window.addEventListener(name, wake, { passive: true }); });
    window.addEventListener("pointermove", (e) => {
      this.pointer = { x: e.clientX, y: e.clientY, at: performance.now() };
      wake();
    }, { passive: true });
    // it greets a user who was away
    this.back = this.wasAway();
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) { this.options.pref("avatar-seen", String(Date.now())); return; }
      this.back = this.wasAway();
      this.welcome();
    });
    // a model which could not be downloaded is asked again
    window.addEventListener("online", () => { this.sync(); });
    new ResizeObserver(() => { this.duck(); }).observe(nodes.thread);

    this.place();
    setTimeout(() => { this.sync(); }, LOAD_DELAY);
  }

  wasAway() { return !(Date.now() - Number(this.options.pref("avatar-seen")) < AWAY); }

  welcome() {
    if (!this.back || !this.stage || !this.stage.model) return;
    this.back = false;
    this.options.pref("avatar-seen", String(Date.now()));
    this.stage.greet();
  }

  // ── The settings, per device ──────────────────────────────────────────────────────────
  readSettings() {
    let saved = {};
    const config = this.config;
    try { saved = JSON.parse(this.options.pref("avatar") || "{}") || {}; } catch (e) {}
    if (!config) return { presence: "off" };
    return {
      presence: PRESENCES.includes(saved.presence) ? saved.presence : "companion",
      // where the panel goes back to
      small: saved.small === "medallion" ? "medallion" : "companion",
      // null : those of the deployment, followed when they change
      outfit: config.outfits.some((outfit) => outfit.id === saved.outfit) ? saved.outfit : null,
      decor: config.decors.includes(saved.decor) ? saved.decor : null,
      follow: saved.follow !== false,
      saving: !!saved.saving
    };
  }

  set(key, value) {
    const settings = this.settings, moved = key === "presence" && settings.presence !== value;
    settings[key] = value;
    if (key === "presence" && (value === "medallion" || value === "companion")) settings.small = value;
    this.options.pref("avatar", JSON.stringify(settings));
    if (moved) { this.showTools(false); this.place(); }
    this.sync();
    if (moved) this.options.onChange();
  }

  outfit() {
    const id = this.settings.outfit || this.config.outfit;
    return this.config.outfits.find((outfit) => outfit.id === id);
  }

  decor() { return this.settings.decor || this.config.decor; }

  host() { return this.nodes[this.settings.presence] || null; }

  act(action) {
    if (action === "settings") this.open();
    else if (action === "enlarge") this.set("presence", "face");
    else if (action === "reduce") this.set("presence", this.settings.presence === "face" ? this.settings.small : "medallion");
    else if (action === "frame") {
      this.framing = this.framing === "bust" ? "full" : "bust";
      if (this.stage) this.stage.setFrame(this.framing);
    }
  }

  // ── The stage ─────────────────────────────────────────────────────────────────────────
  /* The layout, at once : it does not wait for the engine. */
  place() {
    const presence = this.settings.presence;
    this.nodes.app.dataset.avatar = presence;
    this.nodes.face.hidden = presence !== "face";
    this.duck();
    if (!this.stage || !this.stage.model) this.showPortrait();
  }

  /* The portrait, while there is no model to draw. */
  showPortrait() {
    const host = this.host();
    if (!host) { this.portrait.remove(); return; }
    this.portrait.src = this.outfit().portrait;
    if (this.portrait.parentElement !== host) host.appendChild(this.portrait);
    host.classList.add("has-portrait");
  }

  hidePortrait() {
    this.portrait.remove();
    ["medallion", "companion", "face"].forEach((name) => { this.nodes[name].classList.remove("has-portrait"); });
  }

  /* Bring the stage to the settings, one change at a time : the ones made meanwhile are taken together. */
  sync() {
    if (!this.config) return Promise.resolve();
    if (this.syncing) { this.again = true; return this.syncing; }
    this.syncing = this.apply().catch((error) => {
      console.error("The avatar cannot be shown", error);
      this.showPortrait();
    }).then(() => {
      this.syncing = null;
      if (!this.again) return;
      this.again = false;
      return this.sync();
    });
    return this.syncing;
  }

  async apply() {
    let place = PLACES[this.settings.presence];
    if (!place) {
      if (this.stage) this.stage.unmount();
      this.portrait.remove();
      return;
    }
    if (this.failed) { this.showPortrait(); return; }
    if (!this.stage) {
      const engine = await import("../avatar/stage.js");
      if (this.settings.presence === "off") return;
      this.failed = true;                 // until it is made : a device without WebGL is not tried again
      this.stage = new engine.Stage(this.canvas, {
        motions: this.config.motions,
        still: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
        look: () => this.look(),
        onCalm: (calm) => { this.nodes.app.classList.toggle("is-avatar-asleep", calm); },
        onLost: (lost) => { if (lost) this.showPortrait(); else this.hidePortrait(); }
      });
      this.failed = false;
      this.stage.setActive(this.active);
      this.stage.tell(this.told);
    }
    place = PLACES[this.settings.presence];
    this.stage.saving = this.settings.saving;
    this.stage.setDecor(this.settings.presence === "face" ? this.decor() : null);
    this.stage.mount(this.host(), Object.assign({}, place, this.settings.presence === "face" ? { frame: this.framing } : null));
    const outfit = this.outfit();
    if (this.stage.outfit !== outfit) {
      this.showPortrait();
      await this.stage.setOutfit(outfit);
    }
    if (!this.stage.lost) this.hidePortrait();
    this.welcome();
  }

  // ── What it reacts to ─────────────────────────────────────────────────────────────────
  /*
   * told : what the conversation is at (see `tell` of avatar/director.js), its `awake` : whether the bot answers (null : not
   * known yet, it stays as it is) ; active : false while something covers the app
   */
  render(told, active) {
    if (!this.config) return;
    if (told.awake === false || (told.awake === null && this.told.mood === "asleep")) told.mood = "asleep";
    this.told = told;
    this.active = active;
    if (this.nodes.app.dataset.avatarMood !== told.mood) this.nodes.app.dataset.avatarMood = told.mood;
    if (!this.stage) return;
    this.stage.setActive(active);
    this.stage.tell(told);
  }

  /* The thread is read at its bottom, or above. */
  scrolled(atBottom) { this.away = !atBottom; this.duck(); }

  duck() {
    if (this.config) this.nodes.companion.classList.toggle("is-ducked", this.away
      || this.nodes.thread.clientHeight < Math.max(MIN_THREAD, this.nodes.companion.offsetHeight * HEADROOM));
  }

  /* The point of the page it looks at : what the user types, the answer being written, the pointer. */
  look() {
    if (!this.settings.follow) return null;
    const input = this.nodes.input;
    let box;
    if (this.told.mood === "listening" && document.activeElement === input) {
      box = input.getBoundingClientRect();
      return { x: box.left + Math.min(box.width, 60 + input.value.length * 9), y: box.top + box.height / 2 };
    }
    if (this.told.mood === "writing") {
      const answers = this.nodes.convo.getElementsByClassName("is-streaming"), last = answers[answers.length - 1];
      if (!last) return null;
      box = last.getBoundingClientRect();
      return { x: box.left + box.width * 0.6, y: Math.min(box.bottom, window.innerHeight * 0.8) };
    }
    return this.told.mood === "idle" && this.pointer && performance.now() - this.pointer.at < POINTER_DELAY ? this.pointer : null;
  }

  showTools(open) {
    const companion = this.nodes.companion;
    clearTimeout(this.toolsTimer);
    companion.classList.toggle("is-open", open);
    this.nodes.companionTap.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) this.toolsTimer = setTimeout(() => {
      if (!companion.contains(document.activeElement) || document.activeElement === this.nodes.companionTap) this.showTools(false);
    }, TOOLS_DELAY);
  }

  // ── The sheet of the settings ─────────────────────────────────────────────────────────
  open() {
    this.draw();
    this.nodes.sheet.showModal();
  }

  draw() {
    const sheet = this.nodes.sheet, scroll = sheet.scrollTop;
    const focused = sheet.contains(document.activeElement) ? document.activeElement.dataset.choice : null;
    const title = el("h2", "sheet__title", t("avatar.title"));
    title.id = "avatar-title";
    sheet.replaceChildren(nest("div", "sheet__body", [
      nest("div", "avatar-sheet__head", [title, button(t("avatar.done"), "chip--accent chip--solid", () => { sheet.close(); })]),
      this.group(t("avatar.presence"), "presence", PRESENCES.map((id) => {
        return { id, label: label("avatar.presences", id, id) };
      }), this.settings.presence),
      this.group(t("avatar.outfit"), "outfit", this.config.outfits, this.outfit().id),
      this.group(t("avatar.decor"), "decor", this.config.decors.map((id) => {
        return { id, label: label("avatar.decors", id, id) };
      }), this.decor()),
      this.toggle(t("avatar.follow"), t("avatar.follow_hint"), "follow"),
      this.toggle(t("avatar.saving"), t("avatar.saving_hint"), "saving")
    ]));
    sheet.scrollTop = scroll;
    const again = focused && sheet.querySelector('[data-choice="' + focused + '"]');
    if (again) again.focus({ preventScroll: true });
  }

  /* The choice of the setting `key` among `entries` ({id, label, portrait}), `current` its value. */
  group(title, key, entries, current) {
    const name = el("div", "avatar-group__title", title);
    const choices = nest("div", "avatar-group avatar-group--" + key, entries.map((entry) => {
      const choice = el("button", "avatar-choice");
      choice.type = "button";
      choice.dataset.choice = key + ":" + entry.id;
      choice.setAttribute("aria-pressed", entry.id === current ? "true" : "false");
      if (entry.portrait) {
        const picture = el("img");
        picture.src = entry.portrait;
        picture.alt = "";
        choice.appendChild(picture);
      }
      choice.appendChild(el("span", null, entry.label));
      choice.addEventListener("click", () => { this.set(key, entry.id); this.draw(); });
      return choice;
    }));
    name.id = "avatar-group-" + key;
    choices.setAttribute("role", "group");
    choices.setAttribute("aria-labelledby", name.id);
    return nest("div", null, [name, choices]);
  }

  /* The switch of the setting `key`. */
  toggle(title, hint, key) {
    const input = el("input");
    input.type = "checkbox";
    input.setAttribute("role", "switch");
    input.checked = this.settings[key];
    input.addEventListener("change", () => { this.set(key, input.checked); });
    return nest("label", "avatar-toggle", [nest("span", null, [el("b", null, title), el("small", null, hint)]), input]);
  }
}
