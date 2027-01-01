/*
 * The director : what the avatar does, and when, from what the app tells of the conversation. It knows nothing of the 3D : it
 * gives its orders to an `actor` ({perform(name, options), release(), look({gaze, emotion, intensity, lean, talk, calm}),
 * close() : whether the hands at the waist are out of the image}).
 *
 * An answer often starts within half a second : a message is first received (read, and its tone answered), the hand only
 * goes to the chin when the answer is late.
 */
import { MOODS } from "./moods.js";
import { GESTURES } from "./poses.js";
import { readCue } from "./cues.js";

const THINK_AFTER = 1.2;                // seconds without an answer
const THINK_LEAST = 0.9;                // a hand on its way to the chin gets there
const LATE = [22, 5];                   // the hours it yawns between
const TEASED = 8, TOO_MUCH = 4;         // touches within these seconds, from which it pouts

/* The answer to the tone of a message, at once. */
const RECEIVED = { greeting: "hello", thanks: "heart", love: "heart", laugh: "laugh", joy: "cheer", sad: "console", surprise: "gasp", question: "wonder" };
/* What it does as it says something. */
const TOLD = { greeting: "hello", thanks: "heart", love: "heart", laugh: "laugh", joy: "cheer", sad: "console", sorry: "console", surprise: "gasp",
  doubt: "shrug", point: "point", list: "count", code: "present", question: "wonder" };
/* The others, by weight. `null` : nothing, for once. */
const TELLING = { offer: 3, present: 2.5, both: 2, nod: 2, tilt: 1.5, point: 0.8, heart: 0.4, null: 1.2 };
const GRAVE = { nod: 2, tilt: 2, present: 1.5, null: 2 };       // a sad subject
const ENDING = { nod: 3, tilt: 2, receive: 1.5, null: 1 };
const AMBIENT = { sway: 4, look: 2, clasp: 2, hair: 1.5, hip: 1.5, tilt: 1 };
const TOUCHED = { head: { pat: 3, laugh: 1, wonder: 1 }, body: { laugh: 1, wonder: 2, hello: 1, heart: 1, cheer: 1 } };
const LIVELY = ["hello", "laugh", "cheer", "gasp"];             // never on a sad subject

export class Director {
  /* options : {random, hour() (the hour of the user), still : poses only, no movement} */
  constructor(actor, { random = Math.random, hour = () => new Date().getHours(), still = false } = {}) {
    this.actor = actor;
    this.random = random;
    this.hour = hour;
    this.still = still;
    this.time = 0;
    this.mood = null;
    this.told = { mood: "idle" };       // the last thing the app told : see `tell`
    this.last = [];                     // the last gestures, not done again
    this.touches = [];
    this.dozing = false;
    this.fresh();
    this.reset();
  }

  /* Another exchange. */
  fresh() {
    this.used = 0;                      // how much of the answer was told
    this.beats = 0;
    this.done = new Set();              // the gestures which meant something
    this.grave = false;                 // a sad subject
  }

  reset() {
    this.locked = 0;                    // until then, the change of mood waits
    this.free = 0;                      // the end of the gesture at work
    this.next = Infinity;               // of the next gesture
    this.glance = Infinity;             // of the next change of look
    this.after = null;                  // {at, run} : what follows
  }

  /*
   * What the conversation is at. told : {mood (of moods.js), exchange (its id), message (the one of the user), text (the
   * answer so far), outcome (how the last answer ended : done, failed, aborted), stirring (asleep, about to wake up)}
   */
  tell(told) {
    if (told.exchange !== this.told.exchange) this.fresh();
    this.told = told;
  }

  /* Be there at once : a model just shown. */
  start() {
    this.reset();
    this.dozing = false;
    this.enter(this.told.mood, true);
  }

  update(dt) {
    this.time += dt;
    if (this.after && this.time >= this.after.at) { const { run } = this.after; this.after = null; run(); }
    if (this.time < this.locked) return;
    if (this.told.mood !== this.mood) this.enter(this.told.mood);
    if (this.time >= this.glance) this.look();
    if (this.time >= this.next && this.time >= this.free) this.act();
  }

  // ── The moods ────────────────────────────────────────────────────────────────────────
  enter(mood, first = false) {
    const from = this.mood;
    this.reset();
    if (!first && from === "asleep" && !this.still) return this.wakeUp();
    this.mood = mood;
    this.set(mood);
    if (mood === "asleep") this.fallAsleep(first);
    else if (this.still) { if (mood === "listening" || mood === "thinking") this.perform(mood === "thinking" ? "think" : "tilt"); else this.actor.release(); }
    else if (first) this.next = this.time + this.between(5, 12);
    else if (mood === "idle") this.settle(from);
    else if (mood === "listening") { this.perform("tilt"); this.next = this.time + this.between(6, 11); }
    else if (mood === "thinking") this.receive();
    else if (mood === "reading") { this.letGo(); this.next = this.time + this.between(4, 7); }
    else {                              // writing, speaking
      if (this.grave) this.set(mood, { emotion: "tender", intensity: 0.7 });
      this.letGo();
      this.next = Math.max(this.time + 0.5, this.held());
      this.glance = this.time + this.between(1.2, 2.4);
    }
  }

  /* The moment of a mood which goes on : its next gesture. */
  act() {
    const { mood } = this;
    this.next = Infinity;
    if (mood === "asleep") { if (this.told.stirring) this.perform("stir"); this.next = this.time + this.between(3, 6); }
    else if (mood === "listening") { this.perform(this.pick({ nod: 1, tilt: 2, receive: 1 })); this.next = this.time + this.between(7, 12); }
    else if (mood === "thinking") this.think();
    else if (mood === "reading") { this.perform(this.pick({ receive: 2, nod: 1, null: 1 })); this.next = this.time + this.between(5, 9); }
    else if (mood === "writing" || mood === "speaking") this.beat();
    else this.live();
  }

  /* The message is received, its tone answered. The hand goes to the chin when the answer is late. */
  receive() {
    const cue = readCue(this.told.message);
    if (cue === "sad") { this.grave = true; this.set("thinking", { emotion: "sorry", intensity: 0.6 }); }
    this.gesture(RECEIVED[cue] || "receive");
    this.next = Math.max(this.time + THINK_AFTER, this.free - 0.4);
  }

  think() {
    this.set("thinking", { gaze: "away", emotion: this.grave ? "sorry" : "thinking", intensity: this.grave ? 0.5 : 1 });
    this.perform(this.last[0] === "think" ? "ponder" : "think");
    this.heldAt = this.time;
    this.next = this.time + this.between(6, 10);
  }

  /* It tells : a gesture for what was just written, now and then. */
  beat() {
    const text = this.told.text || "", fresh = text.slice(this.used), cue = readCue(fresh, !this.used);
    this.used = text.length;
    if (cue === "sad") this.grave = true;
    let name = fresh ? TOLD[cue] : null;
    if (!name || this.done.has(name) || (name === "wonder" && this.beats)) name = this.pick(this.grave ? GRAVE : TELLING);
    this.gesture(name);
    this.beats++;
    this.next = Math.max(this.time, this.free) + this.between(1.8, 4.5);
  }

  /* Back to nothing : the answer is over, or the user stopped typing. It stays with the user before it lives its life. */
  settle(from) {
    const { outcome, text } = this.told, ended = !!outcome && ["thinking", "reading", "writing", "speaking"].includes(from);
    this.next = this.time + this.between(7, 14);
    if (from === "waking") return this.then(0.1, () => this.gesture("hello"));
    if (!ended) return this.actor.release();
    this.set("idle", { gaze: "user", emotion: this.grave ? "tender" : "happy", intensity: 0.55 });
    this.glance = this.time + this.between(5, 8);
    if (outcome === "failed") { this.set("idle", { gaze: "user", emotion: "sorry", intensity: 0.8 }); return this.conclude("shake"); }
    if (outcome === "aborted") return this.conclude("receive");
    // a short answer may be over before its first gesture
    if (!this.beats && text) return this.conclude(TOLD[readCue(text)] || this.pick(ENDING));
    const question = readCue((text || "").slice(-200), false) === "question";
    this.conclude(question ? "wonder" : this.pick(ENDING), Math.max(0.2, this.free - this.time));
  }

  /* The last gesture of an exchange. The pose it thought in is left first : a gesture of the head would keep it. */
  conclude(name, delay = 0) {
    this.then(Math.max(delay, this.held() - this.time), () => { this.actor.release(); this.gesture(name); });
  }

  /* Nothing happens : it shifts its weight, looks around, joins its hands… */
  live() {
    const hour = this.hour(), late = hour >= LATE[0] || hour < LATE[1], name = this.pick(late ? { ...AMBIENT, yawn: 1.5 } : AMBIENT);
    this.perform(name);
    if (name && GESTURES[name].hold) {
      const kept = this.between(7, 14);
      this.then(kept, () => this.actor.release());
      this.free = this.time + kept;
    }
    this.next = Math.max(this.time, this.free) + this.between(6, 16);
  }

  /* The look while it tells : the user, then what it writes. While it lives : around again. */
  look() {
    if (this.mood === "idle") { this.set("idle"); this.glance = Infinity; return; }
    this.page = !this.page;
    this.actor.look({ gaze: this.page ? "page" : "user" });
    this.glance = this.time + (this.page ? this.between(1.2, 2.6) : this.between(2, 4));
  }

  // ── The sleep ────────────────────────────────────────────────────────────────────────
  fallAsleep(first) {
    if (first || this.still) this.perform("sleep");
    else { this.perform("yawn"); this.then(2.7, () => this.perform("sleep")); }
    this.next = this.time + this.between(5, 8);
  }

  wakeUp() {
    this.mood = "waking";
    this.dozing = false;
    this.set("waking");
    this.perform("stretch");
    this.locked = this.time + GESTURES.stretch.d;
  }

  /* Nobody is there for a while : it dozes off, before its images stop. */
  doze() {
    if (this.dozing || this.mood !== "idle" || this.still) return;
    this.dozing = true;
    this.reset();
    this.set("asleep");
    this.perform("yawn");
    this.then(2.7, () => this.perform("sleep"));
  }

  /* Someone is back. */
  rouse() {
    if (!this.dozing) return;
    this.dozing = false;
    this.reset();
    this.actor.release();
    this.set("idle", { gaze: "user", emotion: "surprised", intensity: 0.4 });
    this.then(0.7, () => { this.set("idle", { gaze: "user", intensity: 0.6 }); this.perform("nod"); });
    this.glance = this.time + 6;
    this.next = this.time + this.between(9, 16);
  }

  // ── The user in person ───────────────────────────────────────────────────────────────
  /* The user comes back after a while. */
  greet() {
    if (this.mood !== "idle" || this.dozing || this.still) return;
    this.set("idle", { gaze: "user", intensity: 0.7 });
    this.glance = this.time + 6;
    this.gesture("hello");
    this.next = this.free + this.between(8, 16);
  }

  /* It is touched, on its `head` or its `body`. */
  touch(zone) {
    if (this.time < this.locked || this.still) return;
    if (this.mood === "asleep") { this.perform("stir"); return; }
    this.touches = this.touches.filter((at) => this.time - at < TEASED).concat(this.time);
    this.perform(this.touches.length >= TOO_MUCH ? "pout" : this.pick(TOUCHED[zone] || TOUCHED.body));
    if (this.mood === "idle") this.then(this.free - this.time, () => this.actor.release());
    this.next = Math.max(this.next === Infinity ? 0 : this.next, this.free + 3);
  }

  // ── Orders ───────────────────────────────────────────────────────────────────────────
  between(low, high) { return low + this.random() * (high - low); }

  then(delay, run) { this.after = { at: this.time + delay, run }; }

  set(mood, change) { this.actor.look({ gaze: "user", emotion: "neutral", intensity: 1, lean: 0, talk: 0, calm: 0, ...MOODS[mood], ...change }); }

  /* When a hand on its way to the chin may leave it. */
  held() { return (this.heldAt || -Infinity) + THINK_LEAST; }

  letGo() {
    if (this.held() > this.time) this.then(this.held() - this.time, () => this.actor.release());
    else this.actor.release();
  }

  allowed(name) { return name === "null" || !(this.actor.close() && GESTURES[name].reach === "low"); }

  /* One of `weights`, never one of the last two. */
  pick(weights) {
    const names = Object.keys(weights).filter((name) => this.allowed(name) && !this.last.includes(name));
    let at = this.random() * names.reduce((sum, name) => sum + weights[name], 0);
    const name = names.find((n) => (at -= weights[n]) < 0) || names[names.length - 1];
    return !name || name === "null" ? null : name;
  }

  /* A gesture which means something : once per exchange, and never a lively one on a sad subject. */
  gesture(name) {
    if (!name) return;
    if (this.grave && LIVELY.includes(name)) name = "nod";
    if (!this.allowed(name)) name = name === "shrug" ? "wonder" : "nod";
    this.done.add(name);
    this.perform(name);
  }

  perform(name) {
    if (!name || (this.still && !GESTURES[name].hold)) return;
    this.last = [name, ...this.last].slice(0, 2);
    const speed = this.between(0.92, 1.1);
    // the thread is on the side of its right hand : the ones which show it stay there
    const mirror = !["offer", "present", "stretch", "sleep", "hello"].includes(name) && this.random() < 0.4;
    this.actor.perform(name, { mirror, speed, size: this.between(0.85, 1.15) });
    this.free = this.time + (GESTURES[name].hold ? 0.8 : GESTURES[name].d / speed);
  }
}
