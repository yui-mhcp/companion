/*
 * The face : the blinks, the look, the emotion, and the mouth of the instant, which wins over the one of the emotion. A gesture
 * of the body may close the eyes, open the mouth and bring its own emotion.
 */
import * as T from "/static/vendor/three-0.188.0-vrm-3.7.0.js";
import { EMOTIONS, VISEMES } from "./model.js";

// the eyes of VRoid barely turn : their look could not be read at the size of the app
const EYES = 2.2;
const between = (a, b) => a + Math.random() * (b - a);
const damp = (x, goal, tau, dt) => x + (goal - x) * (1 - Math.exp(-dt / tau));

export class Face {
  constructor(vrm, camera) {
    this.vrm = vrm;
    this.camera = camera;
    this.time = 0;
    this.emotion = "neutral";
    this.intensity = 1;
    this.levels = {};
    // {aa, ih, ou, ee, oh, loud} while a voice is heard, else null
    this.mouth = null;
    this.speech = 0;
    this.weights = Object.fromEntries(VISEMES.map((name) => [name, 0]));
    this.blinkAt = 1.5;
    this.blink = -1;                    // the time since the start of the blink, -1 : none
    this.gaze = "user";
    this.focus = null;                  // what it looks at on the page : {x, y} around the camera, for a gaze which follows it
    this.line = 0;                      // where a reading look is on its line
    this.offset = new T.Vector3();
    this.nextLook = 0;
    this.goal = new T.Vector3();
    this.target = new T.Object3D();
    if (vrm.lookAt) {
      vrm.lookAt.target = this.target;
      vrm.lookAt.autoUpdate = true;
      for (const [name, map] of Object.entries(vrm.lookAt.applier)) if (/^rangeMap/.test(name) && map) map.outputScale *= EYES;
    }
    camera.getWorldPosition(this.target.position);
  }

  setEmotion(name, intensity = 1) {
    this.emotion = name in EMOTIONS ? name : "neutral";
    this.intensity = intensity;
  }

  /* gaze : user, page (the focus, else the user), away, read, wander (the focus, else around), closed */
  setGaze(gaze) {
    if (gaze === this.gaze) return;
    this.gaze = gaze;
    this.nextLook = 0;
  }

  update(dt, body) {
    this.time += dt;
    const expressions = this.vrm.expressionManager, [emotion, intensity] = body.emotion || [this.emotion, this.intensity];
    this.speech = damp(this.speech, this.mouth ? 1 : body.open, 0.08, dt);
    let closed = 0;
    for (const name in EMOTIONS) {
      if (name === "neutral") continue;
      const level = this.levels[name] = damp(this.levels[name] || 0, name === emotion ? intensity : 0, 0.16, dt);
      expressions.setValue("eyes_" + name, level);
      expressions.setValue("mouth_" + name, level * (1 - 0.8 * this.speech));   // some of a smile stays under the speech
      if (name === "joy") closed = level;
    }
    for (const name of VISEMES) {
      this.weights[name] = this.mouth ? this.mouth[name] : damp(this.weights[name], 0, 0.05, dt);
      expressions.setValue(name, name === "aa" ? Math.max(body.open, this.weights.aa) : this.weights[name]);
    }
    // the lids go down with the look ; never on eyes the joy already closes
    const down = this.vrm.lookAt ? Math.max(0, Math.min(0.3, (-this.vrm.lookAt.pitch - 3) * 0.02)) : 0;
    expressions.setValue("blink", Math.max(this.blinkLevel(dt), body.lids, down) * (1 - closed));
    this.look(dt);
  }

  /* Closed fast, opened slower, sometimes twice. */
  blinkLevel(dt) {
    if (this.blink < 0) {
      if (this.time <= this.blinkAt) return 0;
      this.blink = 0;
    }
    const t = this.blink += dt;
    if (t > 0.24) {
      this.blink = -1;
      this.blinkAt = this.time + (Math.random() < 0.15 ? 0.12 : between(1.8, 5.5));
    }
    return t < 0.07 ? t / 0.07 : t < 0.1 ? 1 : Math.max(0, 1 - (t - 0.1) / 0.14);
  }

  /* The eyes jump (saccades), they never slide. A wide jump often comes with a blink. */
  look(dt) {
    const from = this.offset.x;
    if (this.focus && (this.gaze === "page" || this.gaze === "wander")) {
      this.offset.set(this.focus.x, this.focus.y, 0);
      this.nextLook = this.time + 0.3;
    } else if (this.time > this.nextLook) {
      this.nextLook = this.time + between(0.5, 2.4);
      const aside = this.gaze === "wander" ? 0.55 : 0.08;
      if (this.gaze === "away") this.offset.set(between(0.45, 0.8), between(0.3, 0.55), 0);
      else if (this.gaze === "closed") this.offset.set(0, 0, 0);
      else if (this.gaze === "read") {  // along a line by short jumps, then back to the next one
        this.line = this.line > 0.34 ? -0.38 : this.line + between(0.12, 0.22);
        this.offset.set(this.line, -0.55 + between(-0.02, 0.02), 0);
        this.nextLook = this.time + between(0.18, 0.34);
      } else if (Math.random() < aside) this.offset.set(between(-0.7, 0.7), between(-0.25, 0.25), 0);
      else this.offset.set(between(-0.035, 0.035), between(-0.02, 0.03), 0);
      if (this.gaze !== "read" && Math.abs(this.offset.x - from) > 0.4 && Math.random() < 0.4) this.blinkAt = this.time;
    }
    this.camera.getWorldPosition(this.goal).add(this.offset);
    this.target.position.lerp(this.goal, 1 - Math.exp(-dt / 0.028));
    this.target.updateMatrixWorld();
  }
}
