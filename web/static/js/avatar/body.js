/*
 * The body, in layers : the loops (VRMA), the gestures written here (poses.js), then what the code adds (the breath, a sway,
 * the head following the look and the voice).
 *
 * A gesture enters and leaves by a critically damped spring : whatever the moment it is interrupted at, nothing jerks. The hand
 * is a little late on its arm, the fingers on the hand. What was laid over the loops is taken back before each pass of the
 * mixer, which only writes what changes : it would pile up otherwise.
 *
 * The loop holds every bone, at rest where its file says nothing (see `whole`). The mixer keeps the pose a bone had when its
 * first animation started and gives it back with the last one : a bone the speech alone moved would keep the gesture it was
 * caught in, a little more at each answer.
 */
import * as T from "/static/vendor/three-0.188.0-vrm-3.7.0.js";
import { loadMotion } from "./model.js";
import { rotation, solveArm } from "./ik.js";
import { GESTURES, other } from "./poses.js";

const DEGREES = Math.PI / 180;
const ease = (t) => t * t * (3 - 2 * t);
const follow = (tau, dt) => 1 - Math.exp(-dt / tau);
const clamp = (x, bound) => Math.max(-bound, Math.min(bound, x));

/* The pose under the loop (degrees, normalized bones) : the arms along the body, the elbows and the fingers relaxed. */
const REST = {
  leftUpperArm: [0, 6, -73], rightUpperArm: [0, -6, 73], leftLowerArm: [0, -14, -4], rightLowerArm: [0, 14, 4],
  leftHand: [0, 0, -4], rightHand: [0, 0, 4], leftShoulder: [0, 0, -2], rightShoulder: [0, 0, 2],
  leftUpperLeg: [0, 4, 2], rightUpperLeg: [0, -4, -2], hips: [0, 0, 0], spine: [0, 0, 0], chest: [0, 0, 0], neck: [0, 0, 0], head: [0, 0, 0]
};
for (const side of ["left", "right"]) for (const finger of ["Index", "Middle", "Ring", "Little"]) {
  ["Proximal", "Intermediate", "Distal"].forEach((part, i) => {
    REST[side + finger + part] = [0, 0, (side === "left" ? -1 : 1) * [12, 20, 10][i]];
  });
}

/* How fast a gesture comes and goes (1/s), for the arm, the forearm, the hand and the fingers. */
const COMES = [7.4, 6.8, 6.2, 5.6], GOES = [4.8, 4.8, 4.6, 4.4];
const tierOf = (bone) => /UpperArm|Shoulder/.test(bone) ? 0 : /LowerArm/.test(bone) ? 1 : /Hand/.test(bone) ? 2 : 3;
const SIDES = ["left", "right"], opposite = (name) => name.replace(/^(left|right)/, (side) => side === "left" ? "right" : "left");

/* The place of `time` in the keys [[t, …], …] : the key before, and the eased way to the next one. */
function between(keys, time) {
  let i = keys.length - 1;
  while (i > 0 && keys[i][0] > time) i--;
  const next = keys[i + 1];
  return [i, next && time > keys[i][0] ? ease((time - keys[i][0]) / (next[0] - keys[i][0])) : 0];
}

function level(keys, time) {
  const [i, u] = between(keys, time);
  return u ? keys[i][1] + (keys[i + 1][1] - keys[i][1]) * u : keys[i][1];
}

function angles(keys, time) {
  const [i, u] = between(keys, time), key = keys[i], next = u ? keys[i + 1] : key;
  return [1, 2, 3].map((axis) => key[axis] + (next[axis] - key[axis]) * u);
}

/* A captured loop is rarely at the origin : the mean place of the hips is removed, not their movement. */
function centered(clip) {
  for (const track of clip.tracks) {
    if (!track.name.endsWith(".position")) continue;
    const n = track.values.length / 3;
    for (const axis of [0, 2]) {
      let mean = 0;
      for (let i = 0; i < n; i++) mean += track.values[i * 3 + axis] / n;
      for (let i = 0; i < n; i++) track.values[i * 3 + axis] -= mean;
    }
  }
  return clip;
}

export class Body {
  /* arms : how far (degrees) a wide dress keeps the arms from the body */
  constructor(vrm, arms) {
    this.vrm = vrm;
    this.arms = arms;
    this.time = 0;
    this.breath = 0;                    // the phase of the breath
    this.voice = 0;                     // the volume of the speech, smoothed
    this.lean = 0;
    this.leanGoal = 0;
    this.calm = 0;                      // 1 : asleep, the breath slow and deep, the head left to itself
    this.calmGoal = 0;
    this.yaw = this.pitch = 0;
    this.changed = new Map();           // bone -> {rest : its rotation under the layers, fresh}
    this.solved = new Map();            // the gestures made for this model
    this.layers = [];                   // the gestures at work, the last one above : see `perform`
    // what the gestures ask of the face : how closed the eyes and how open the mouth are, [emotion, intensity] or null
    this.lids = this.open = 0;
    this.emotion = null;
    this.turn = new T.Quaternion();
    this.euler = new T.Euler();
    this.talk = null;                   // the loop of the speech, over the other : {action, weight, goal}
    if (vrm.lookAt) {
      const proxy = new T.VRMLookAtQuaternionProxy(vrm.lookAt);
      proxy.name = "VRMLookAtQuaternionProxy";
      vrm.scene.add(proxy);
    }
    this.mixer = new T.AnimationMixer(vrm.scene);
    this.loop = this.mixer.clipAction(this.whole(new T.AnimationClip("rest", 1, []))).play();
  }

  /* Whether a gesture moves : its images are worth their full rate. */
  get moving() { return this.layers.some((layer) => !layer.hold || !layer.goal || layer.u[3] < 0.98); }

  bone(name) { return this.vrm.humanoid.getNormalizedBoneNode(name); }

  // ── The loops ────────────────────────────────────────────────────────────────────────
  /* `clip` with every bone of the body : the ones it leaves out stay at rest. The eyes are the business of the look. */
  whole(clip) {
    const held = new Set(clip.tracks.map((track) => track.name));
    for (const name of Object.keys(this.vrm.humanoid.humanBones)) {
      const node = /Eye$/.test(name) ? null : this.bone(name), track = node && node.name + ".quaternion";
      if (track && !held.has(track)) clip.tracks.push(new T.QuaternionKeyframeTrack(track, [0], rotation(...(REST[name] || [0, 0, 0])).toArray()));
    }
    return clip;
  }

  /* The animations of the avatar : {idle, talk} (urls). The speech only moves the upper body, the legs stay to the loop. */
  async load(motions) {
    const [idle, talk] = await Promise.all([loadMotion(motions.idle), loadMotion(motions.talk)]);
    const loop = this.mixer.clipAction(this.whole(centered(T.createVRMAnimationClip(idle, this.vrm))));
    this.loop.stop();
    this.loop = loop.play();
    const clip = T.createVRMAnimationClip(talk, this.vrm), upper = new Set();
    this.bone("spine").traverse((node) => upper.add(node.name));
    clip.tracks = clip.tracks.filter((track) => upper.has(track.name.slice(0, track.name.lastIndexOf("."))));
    const action = this.mixer.clipAction(clip);
    action.timeScale = 0.8;
    this.talk = { action, weight: 0, goal: 0 };
  }

  setTalk(goal) {
    if (!this.talk) return;
    this.talk.goal = goal || 0;
    if (goal && !this.talk.action.isRunning()) this.talk.action.reset().setEffectiveWeight(0).play();
  }

  /* The hands of the speech fall in the silences. */
  speak(dt) {
    const talk = this.talk;
    if (!talk || !(talk.goal || talk.weight)) return;
    const goal = talk.goal * (0.35 + 0.65 * Math.min(1, this.voice * 2));
    talk.weight += (goal - talk.weight) * follow(goal > talk.weight ? 0.35 : 0.6, dt);
    if (!talk.goal && talk.weight < 0.004) { talk.weight = 0; talk.action.stop(); }
    else talk.action.setEffectiveWeight(talk.weight);
  }

  // ── The gestures ─────────────────────────────────────────────────────────────────────
  /* The rotations of a gesture for this model : {hands : [{node, tier, keys : [[t, quaternion], …]}], turns : [{node, keys}], arms}. */
  solve(name, mirror) {
    const id = name + (mirror ? "/mirror" : "");
    if (this.solved.has(id)) return this.solved.get(id);
    const gesture = GESTURES[name], bone = (n) => this.bone(n), tracks = new Map();
    const turn = Object.entries(gesture.turn || {}).map(([n, keys]) => mirror
      ? [opposite(n), keys.map(([t, x, y, z]) => [t, x, -y, -z])] : [n, keys]);
    const arms = SIDES.filter((side) => gesture[mirror ? opposite(side) : side]);
    for (const side of arms) for (const [t, hand] of gesture[mirror ? opposite(side) : side]) {
      const trunk = Object.fromEntries(turn.map(([n, keys]) => [n, rotation(...angles(keys, t))]));
      for (const [n, q] of Object.entries(solveArm(bone, side, mirror ? other(hand) : hand, trunk))) {
        if (!bone(n)) continue;
        if (!tracks.has(n)) tracks.set(n, { node: bone(n), tier: tierOf(n), keys: [] });
        tracks.get(n).keys.push([t, q]);
      }
    }
    const solved = {
      hands: [...tracks.values()], arms, turns: turn.filter(([n]) => bone(n)).map(([n, keys]) => ({ node: bone(n), keys })),
      // one which starts from the loop is there at once
      abrupt: !arms.length && turn.every(([, keys]) => !keys[0][1] && !keys[0][2] && !keys[0][3])
    };
    this.solved.set(id, solved);
    return solved;
  }

  /* Do a gesture of poses.js. options : {mirror : on the other side, speed, size : of the turns} */
  perform(name, { mirror = false, speed = 1, size = 1 } = {}) {
    const gesture = GESTURES[name];
    if (!gesture) return;
    const solved = this.solve(name, mirror && !gesture.one);
    // the head alone moves over a pose which is held
    for (const layer of this.layers) if (solved.arms.length || gesture.hold || !layer.hold) layer.goal = 0;
    this.layers.push({
      name, solved, speed, size, hold: !!gesture.hold, d: gesture.d, time: 0, goal: 1,
      emotion: gesture.emotion || null, lids: gesture.lids || null, open: gesture.open || null,
      u: solved.abrupt ? [1, 1, 1, 1] : [0, 0, 0, 0], v: [0, 0, 0, 0]
    });
  }

  release() { for (const layer of this.layers) layer.goal = 0; }

  gesture(dt) {
    this.lids = this.open = 0;
    this.emotion = null;
    this.arm = { left: 0, right: 0 };
    for (const layer of this.layers) {
      layer.time += dt * layer.speed;
      if (!layer.hold && layer.time >= layer.d) layer.goal = 0;
      const speeds = layer.goal ? COMES : GOES;
      for (let i = 0; i < 4; i++) {     // the exact step of the spring : stable at any rate
        const w = speeds[i], x = layer.u[i] - layer.goal, k = layer.v[i] + w * x, fall = Math.exp(-w * dt);
        layer.u[i] = layer.goal + (x + k * dt) * fall;
        layer.v[i] = (layer.v[i] - w * k * dt) * fall;
      }
      const u = Math.max(0, Math.min(1, layer.u[0])), { hands, turns, arms } = layer.solved;
      for (const { node, tier, keys } of hands) {
        const [i, way] = between(keys, layer.time);
        this.turn.copy(keys[i][1]);
        if (way) this.turn.slerp(keys[i + 1][1], way);
        this.under(node).slerp(this.turn, Math.max(0, Math.min(1, layer.u[tier])));
      }
      for (const { node, keys } of turns) {
        const [x, y, z] = angles(keys, layer.time), size = u * layer.size;
        this.addTo(node, x * size, y * size, z * size);
      }
      for (const side of arms) this.arm[side] = Math.max(this.arm[side], u);
      if (layer.lids) this.lids += (level(layer.lids, layer.time) - this.lids) * u;
      if (layer.open) this.open += (level(layer.open, layer.time) - this.open) * u;
      if (layer.goal && layer.emotion) this.emotion = layer.emotion;
    }
    this.layers = this.layers.filter((layer) => layer.goal || layer.u.some((u) => u > 0.002));
  }

  /* The rotation of a bone, to be changed : what it was comes back at the next image. */
  under(node) {
    let entry = this.changed.get(node);
    if (!entry) this.changed.set(node, entry = { rest: new T.Quaternion(), fresh: false });
    if (!entry.fresh) { entry.rest.copy(node.quaternion); entry.fresh = true; }
    return node.quaternion;
  }

  addTo(node, x, y, z) {
    this.under(node).multiply(this.turn.setFromEuler(this.euler.set(x * DEGREES, y * DEGREES, z * DEGREES)));
  }

  add(name, x, y, z) {
    const node = this.bone(name);
    if (node) this.addTo(node, x, y, z);
  }

  update(dt, face) {
    for (const [node, entry] of this.changed) if (entry.fresh) { node.quaternion.copy(entry.rest); entry.fresh = false; }
    this.speak(dt);
    this.mixer.update(dt);
    this.gesture(dt);
    this.time += dt;
    this.calm += (this.calmGoal - this.calm) * follow(1.2, dt);
    this.breath += dt * (1.55 - 0.5 * this.calm);

    const t = this.time, sin = Math.sin, deep = 1 + 1.4 * this.calm, breath = sin(this.breath) * deep, awake = 1 - 0.8 * this.calm;
    this.voice += ((face.mouth ? face.mouth.loud || 0 : 0) - this.voice) * follow(0.12, dt);
    this.lean += (this.leanGoal - this.lean) * follow(0.5, dt);
    this.add("spine", breath * 0.18 + this.lean, sin(t * 0.31) * 0.56, sin(t * 0.43) * 0.39);
    this.add("chest", -breath * 0.9, sin(t * 0.37 + 1) * 0.42, 0);
    this.add("leftShoulder", 0, 0, breath * 0.7);
    this.add("rightShoulder", 0, 0, -breath * 0.7);

    // the arm a gesture uses comes back to it
    this.add("leftUpperArm", sin(t * 0.5) * 0.28, 0, breath * 0.5 + this.arms * (1 - this.arm.left));
    this.add("rightUpperArm", sin(t * 0.47 + 2) * 0.28, 0, -breath * 0.5 - this.arms * (1 - this.arm.right));

    // the head : a part of the look, and accents with the voice
    const look = this.vrm.lookAt, v = this.voice;
    this.yaw += (clamp(look ? look.yaw : 0, 25) * 0.35 * awake - this.yaw) * follow(0.35, dt);
    this.pitch += (clamp(look ? look.pitch : 0, 15) * 0.3 * awake - this.pitch) * follow(0.35, dt);
    this.add("neck", (sin(t * 0.61) * 0.6 + v * sin(t * 5.1) * 1.4) * awake, this.yaw * 0.4 + sin(t * 0.29) * 1.2 * awake, sin(t * 0.41) * 0.9 * awake);
    this.add("head", -this.pitch * 0.6 + (sin(t * 0.73 + 1) * 0.7 + v * (-3 + sin(t * 7.3) * 1.6)) * awake,
      this.yaw * 0.6 + v * sin(t * 2.3) * 2.2, (sin(t * 0.53 + 2) * 1.1 + v * sin(t * 1.9) * 1.8) * awake);
  }
}
