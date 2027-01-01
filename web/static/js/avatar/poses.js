/*
 * The gestures, written by hand.
 *
 *   d       : how long it lasts (s), `hold` : kept until released, after its last key
 *   reach   : what must be on screen for it to be seen : `head`, `high` (the hands near the bust), `low` (the waist)
 *   left, right : the hand at each time, [[t, hand], …] (a hand : ik.js). An arm left out keeps its loop
 *   turn    : what the rest of the body adds to its loop, {bone : [[t, x, y, z], …]} (degrees)
 *   emotion : the expression it comes with, [name, intensity]
 *   lids, open : how closed the eyes and how open the mouth are, [[t, 0..1], …]
 *   one     : not the same on the other side (`mirror` refused)
 */

/* The same hand on the other side. */
export function other(hand) {
  const flip = ([x, y, z]) => [-x, y, z];
  return { ...hand, at: flip(hand.at), elbow: flip(hand.elbow), fingers: flip(hand.fingers), palm: flip(hand.palm) };
}

// ── The hands ─────────────────────────────────────────────────────────────────────────
const FIST = { curl: [72, 88, 50], thumb: 38 };
const HEART = { at: [-0.02, 1.17, 0.135], elbow: [-1, -0.6, -0.1], fingers: [0.95, 0.35, 0], palm: [0, 0.1, -1], curl: [8, 12, 8] };
const CHIN = { at: [-0.05, 1.265, 0.155], elbow: [-0.7, -1, 0.1], fingers: [0.22, 1, -0.12], palm: [0.55, 0, -1], curl: [70, 85, 50], each: [0.25, 1, 1.05, 1.1], thumb: 18 };
const LAUGH = { at: [-0.05, 1.305, 0.15], elbow: [-1, -1, 0.1], fingers: [0.6, 0.8, -0.1], palm: [0.2, 0, -1], curl: [25, 30, 20] };
const POINT = { at: [-0.17, 1.2, 0.2], elbow: [-0.6, -1, -0.2], fingers: [0.05, 1, 0.12], palm: [0.25, 0, 1], ...FIST, each: [0.03, 1, 1.05, 1.05] };
const TWO = { ...POINT, each: [0.03, 0.05, 1.05, 1.05] };
const THREE = { ...POINT, each: [0.03, 0.05, 0.08, 1.05] };
const OFFER = { at: [-0.23, 1.1, 0.24], elbow: [-0.7, -1, -0.4], fingers: [-0.35, 0.35, 0.85], palm: [0.15, 1, 0.1], curl: [10, 14, 8] };
const OFFER_HIGH = { ...OFFER, at: [-0.19, 1.16, 0.25], fingers: [-0.3, 0.6, 0.7], palm: [0.25, 0.8, -0.3] };
const PALM = { at: [-0.24, 1.09, 0.2], elbow: [-0.6, -1, -0.5], fingers: [-0.75, 0.25, 0.6], palm: [0, 1, 0.25], shrug: 7, curl: [10, 14, 8] };
const WAVE = { at: [-0.2, 1.3, 0.16], elbow: [-0.6, -1, -0.1], fingers: [-0.1, 1, 0.05], palm: [0.1, 0, 1], curl: [4, 6, 4] };
const WAVE_OUT = { ...WAVE, at: [-0.24, 1.29, 0.16], fingers: [-0.55, 0.9, 0.05] };
const WAVE_IN = { ...WAVE, at: [-0.17, 1.3, 0.17], fingers: [0.3, 1, 0.05] };
const HAIR = { at: [0.165, 1.33, 0.05], elbow: [1, -0.6, 0.3], fingers: [-0.45, 0.9, -0.3], palm: [-1, -0.2, -0.3], curl: [25, 30, 20], each: [0.5, 1, 1.2, 1.3] };
const HAIR_DOWN = { ...HAIR, at: [0.2, 1.23, 0.11], fingers: [-0.3, 0.9, -0.05] };
const HIP = { at: [0.15, 0.99, 0.03], elbow: [1, 0.1, -0.35], fingers: [-0.5, -0.6, 0.6], palm: [-1, 0, -0.4], curl: [15, 20, 10] };
const CLASP_UNDER = { at: [0.05, 0.96, 0.18], elbow: [1, -0.3, -0.4], fingers: [-0.8, -0.6, 0.1], palm: [-0.3, 0.2, -1], curl: [20, 25, 15] };
const CLASP_OVER = { at: [-0.05, 0.97, 0.21], elbow: [-1, -0.3, -0.4], fingers: [0.8, -0.6, 0.1], palm: [0.3, 0.2, -1], curl: [25, 30, 15] };
const CROSS = { at: [-0.05, 1.07, 0.17], elbow: [1, -0.6, 0], fingers: [-1, 0.05, 0.05], palm: [0, 0, -1], curl: [18, 24, 14] };
const JOY = { at: [-0.06, 1.2, 0.17], elbow: [-1, -0.8, 0], fingers: [0.25, 1, -0.05], palm: [1, -0.1, -0.15], curl: [10, 14, 8] };
const GASP = { at: [-0.07, 1.27, 0.17], elbow: [-0.9, -1, 0], fingers: [0.35, 0.95, -0.1], palm: [0.4, 0, -1], curl: [18, 22, 14] };
const PILLOW_OVER = { at: [-0.155, 1.25, 0.125], elbow: [-1, -0.9, 0.4], fingers: [-0.22, 1, -0.05], palm: [1, 0, 0.1], curl: [6, 10, 6] };
const PILLOW_UNDER = { at: [-0.112, 1.247, 0.145], elbow: [0.7, -0.9, 1.3], fingers: [-0.22, 1, -0.05], palm: [-1, 0, -0.1], curl: [6, 10, 6] };
const YAWN = { at: [-0.05, 1.28, 0.165], elbow: [-1, -1, 0.1], fingers: [0.55, 0.85, -0.1], palm: [0.25, 0, -1], curl: [14, 18, 12] };
const UP = { at: [-0.05, 1.56, -0.02], elbow: [-1, 0.2, 0.2], fingers: [0.5, 0.85, 0], palm: [0, 0.3, 1], curl: [30, 34, 20], shrug: 14 };
export const GESTURES = {
  // ── The head alone : seen everywhere ─────────────────────────────────────────────────
  nod: { d: 0.95, reach: "head", turn: { head: [[0, 0, 0, 0], [0.22, 8, 0, 0], [0.46, -1, 0, 0], [0.68, 5, 0, 0], [0.95, 0, 0, 0]] } },
  receive: { d: 0.8, reach: "head", turn: { head: [[0, 0, 0, 0], [0.3, 5.5, 0, 1.5], [0.8, 0, 0, 0]] } },
  tilt: { d: 0.6, hold: true, reach: "head", turn: { head: [[0, 3, 4, 8]], spine: [[0, 2, 0, 1]] } },
  wonder: { d: 1.8, reach: "head", emotion: ["surprised", 0.35], turn: { head: [[0, -2, -3, -9], [1.8, -1, -3, -8]] } },
  shake: { d: 1.2, reach: "head", turn: { head: [[0, 0, 0, 0], [0.22, 2, 9, 0], [0.5, 2, -8, 0], [0.78, 2, 5, 0], [1.2, 0, 0, 0]] } },
  look: { d: 3.4, reach: "head", turn: {
    head: [[0, 0, 0, 0], [0.7, -3, 22, 3], [1.9, -4, 24, 3], [2.6, 0, 6, 0], [3.4, 0, 0, 0]], chest: [[0, 0, 0, 0], [0.9, 0, 6, 0], [2, 0, 6, 0], [3.4, 0, 0, 0]] } },
  pat: { d: 2.2, reach: "head", emotion: ["joy", 0.9], turn: { head: [[0, 7, 0, 5], [0.7, 8, 0, -4], [1.4, 7, 0, 5], [2.2, 4, 0, 0]] } },
  pout: { d: 2.6, reach: "head", emotion: ["pout", 1], turn: { head: [[0, 2, -14, -3], [2.6, 1, -13, -3]] } },
  stir: { d: 2.6, reach: "head", turn: { head: [[0, 0, 0, 0], [0.7, -6, 5, -4], [1.5, -4, -3, -2], [2.6, 0, 0, 0]], chest: [[0, 0, 0, 0], [0.8, -2, 0, 0], [2.6, 0, 0, 0]] },
    lids: [[0, 1], [0.7, 0.72], [1.3, 0.8], [1.9, 1]] },

  // ── She tells ────────────────────────────────────────────────────────────────────────
  offer: { d: 2.2, reach: "low", right: [[0, OFFER], [1.1, { ...OFFER, at: [-0.26, 1.13, 0.24] }], [2.2, OFFER]], turn: { head: [[0, 0, -4, 4], [2.2, 1, -3, 3]], chest: [[0, 0, -3, 0]] } },
  present: { d: 2.0, reach: "high", right: [[0, OFFER_HIGH], [1, { ...OFFER_HIGH, at: [-0.21, 1.19, 0.25] }], [2, OFFER_HIGH]], turn: { head: [[0, 0, -4, 5], [2, 1, -2, 3]] } },
  both: { d: 2.0, reach: "low", right: [[0, OFFER], [1, { ...OFFER, at: [-0.27, 1.12, 0.22] }], [2, OFFER]], left: [[0, other(OFFER)], [1.1, other({ ...OFFER, at: [-0.27, 1.12, 0.22] })], [2, other(OFFER)]], turn: { head: [[0, -1, 0, 3], [2, 3, 0, -2]] } },
  point: { d: 2.0, reach: "high", right: [[0, POINT], [0.45, { ...POINT, at: [-0.17, 1.22, 0.22], fingers: [0.05, 1, 0.3] }], [0.9, POINT], [2, POINT]], turn: { head: [[0, -2, 3, -4], [0.45, 3, 3, -4], [0.9, -1, 3, -3], [2, 0, 2, -2]] } },
  count: { d: 3.0, reach: "high", right: [[0, POINT], [0.8, POINT], [1.05, TWO], [1.8, TWO], [2.05, THREE], [3, THREE]], turn: { head: [[0, 0, 0, -4], [0.8, 3, 0, -4], [1.1, 0, 0, 0], [1.8, 3, 0, 0], [2.1, 0, 0, 4], [3, 2, 0, 4]] } },
  heart: { d: 2.4, reach: "high", emotion: ["tender", 1], right: [[0, HEART], [2.4, { ...HEART, at: [-0.02, 1.175, 0.13] }]], turn: { head: [[0, 4, 0, 6], [2.4, 5, 0, 7]], spine: [[0, 2, 0, 0]] } },
  shrug: { d: 1.7, reach: "low", emotion: ["thinking", 0.8], right: [[0, PALM], [1.7, PALM]], left: [[0, other(PALM)], [1.7, other(PALM)]], turn: { head: [[0, 2, 0, 9], [1.7, 1, 0, 8]] } },

  // ── She feels ────────────────────────────────────────────────────────────────────────
  laugh: { d: 2.3, reach: "high", emotion: ["joy", 1], right: [[0, LAUGH], [2.3, LAUGH]],
    turn: { head: [[0, 5, -4, -5], [0.3, 9, -4, -5], [0.6, 5, -4, -5], [0.9, 9, -4, -6], [1.2, 5, -4, -6], [1.5, 8, -4, -5], [2.3, 4, -3, -4]],
      chest: [[0, 3, 0, 0], [0.3, 5, 0, 0], [0.6, 2, 0, 0], [0.9, 5, 0, 0], [1.2, 2, 0, 0], [1.5, 4, 0, 0], [2.3, 2, 0, 0]] } },
  cheer: { d: 2.0, reach: "high", emotion: ["joy", 0.9], right: [[0, JOY], [2, JOY]], left: [[0, other(JOY)], [2, other(JOY)]],
    turn: { head: [[0, -3, 0, 6], [0.5, 1, 0, -3], [1, -3, 0, 6], [2, 0, 0, 3]], hips: [[0, 0, 0, 1], [0.5, 0, 0, -1], [1, 0, 0, 1], [2, 0, 0, 0]] } },
  gasp: { d: 1.7, reach: "high", emotion: ["surprised", 0.9], right: [[0, GASP], [1.7, GASP]], turn: { head: [[0, -5, 0, 0], [1.7, -2, 0, 3]], chest: [[0, -3, 0, 0], [1.7, 0, 0, 0]] } },
  console: { d: 2.8, reach: "high", emotion: ["sorry", 1], right: [[0, HEART], [2.8, HEART]], turn: { head: [[0, 6, 0, 8], [1.4, 8, 0, 9], [2.8, 6, 0, 8]], spine: [[0, 3, 0, 0]] } },

  // ── She thinks ───────────────────────────────────────────────────────────────────────
  think: { d: 1, hold: true, reach: "high", right: [[0, CHIN]], turn: { head: [[0, -3, -6, 5]] } },
  ponder: { d: 1, hold: true, reach: "high", right: [[0, { ...CHIN, at: [-0.05, 1.255, 0.16] }]], left: [[0, CROSS]], turn: { head: [[0, 4, 5, -5]], hips: [[0, 0, 0, 1.5]] } },

  // ── Nothing happens ──────────────────────────────────────────────────────────────────
  sway: { d: 6, reach: "head", turn: { hips: [[0, 0, 0, 0], [1.4, 0, 2, 2.6], [4.6, 0, 2, 2.6], [6, 0, 0, 0]], spine: [[0, 0, 0, 0], [1.5, 0, 0, -3.6], [4.5, 0, 0, -3.6], [6, 0, 0, 0]],
    leftUpperLeg: [[0, 0, 0, 0], [1.4, 0, 0, -2.6], [4.6, 0, 0, -2.6], [6, 0, 0, 0]], rightUpperLeg: [[0, 0, 0, 0], [1.4, 0, 0, -2.6], [4.6, 0, 0, -2.6], [6, 0, 0, 0]], head: [[0, 0, 0, 0], [1.8, 0, 0, 3], [4.4, 1, 0, 3], [6, 0, 0, 0]] } },
  hair: { d: 2.1, reach: "high", emotion: ["happy", 0.45], left: [[0, HAIR], [0.9, HAIR], [2.1, HAIR_DOWN]], turn: { head: [[0, 4, -8, -8], [1.2, 5, -8, -8], [2.1, 2, -2, -2]] } },
  clasp: { d: 1, hold: true, reach: "low", left: [[0, CLASP_UNDER]], right: [[0, CLASP_OVER]], turn: { head: [[0, 1, 0, 3]] }, one: true },
  hip: { d: 1, hold: true, reach: "low", left: [[0, HIP]], turn: { hips: [[0, 0, 0, 2.6]], spine: [[0, 0, 0, -3.6]], head: [[0, 0, 3, 4]], leftUpperLeg: [[0, 0, 0, -2.6]], rightUpperLeg: [[0, 0, 0, -2.6]] } },
  yawn: { d: 2.9, reach: "high", right: [[0, YAWN], [2.9, YAWN]], turn: { head: [[0, 0, 0, 2], [0.9, -9, 0, 3], [1.9, -8, 0, 3], [2.9, 4, 0, 4]], chest: [[0, 0, 0, 0], [0.9, -5, 0, 0], [1.9, -4, 0, 0], [2.9, 1, 0, 0]] },
    lids: [[0, 0.3], [0.6, 1], [2.1, 1], [2.9, 0.45]], open: [[0, 0], [0.4, 0.1], [0.9, 0.85], [1.8, 0.8], [2.4, 0]] },

  // ── The night, and the morning ───────────────────────────────────────────────────────
  sleep: { d: 1, hold: true, reach: "head", right: [[0, PILLOW_OVER]], left: [[0, PILLOW_UNDER]], turn: { head: [[0, 10, -4, 15]], neck: [[0, 4, 0, 5]], spine: [[0, 3, 0, 2]] }, lids: [[0, 1]], one: true },
  stretch: { d: 4.4, reach: "head", one: true,
    right: [[0, JOY], [1.0, UP], [2.5, { ...UP, at: [-0.05, 1.575, -0.05] }], [3.3, { ...OFFER, at: [-0.3, 1.2, 0.12], fingers: [-0.8, 0.5, 0.3] }], [4.4, OFFER]],
    left: [[0, other(JOY)], [1.0, other(UP)], [2.5, other({ ...UP, at: [-0.05, 1.575, -0.05] })], [3.3, other({ ...OFFER, at: [-0.3, 1.2, 0.12], fingers: [-0.8, 0.5, 0.3] })], [4.4, other(OFFER)]],
    turn: { head: [[0, 6, 0, 4], [1.1, -12, 0, 0], [1.8, -13, 0, 5], [2.5, -12, 0, -4], [3.4, 5, 0, 0], [3.75, 2, 6, 0], [4.05, 2, -5, 0], [4.4, 0, 0, 0]], chest: [[0, 2, 0, 0], [1.1, -7, 0, 0], [1.8, -8, 0, 3], [2.5, -7, 0, -3], [3.4, 1, 0, 0], [4.4, 0, 0, 0]], spine: [[0, 1, 0, 0], [1.2, -4, 0, 0], [2.5, -4, 0, 0], [3.4, 0, 0, 0]] },
    lids: [[0, 1], [0.5, 0.75], [1.0, 1], [2.6, 1], [3.1, 0.5], [3.3, 1], [3.5, 0.2], [3.7, 1], [3.95, 0]], open: [[0, 0], [0.9, 0.2], [1.4, 0.8], [2.3, 0.75], [2.9, 0]] },

  hello: { d: 2.3, reach: "high", emotion: ["happy", 1], right: [[0, WAVE], [0.3, WAVE_OUT], [0.6, WAVE_IN], [0.9, WAVE_OUT], [1.2, WAVE_IN], [1.5, WAVE_OUT], [1.8, WAVE], [2.3, WAVE]], turn: { head: [[0, 0, 0, 7], [1.8, 1, 0, 7], [2.3, 0, 0, 3]] } }
};

/* The framings too close to show the hands at the waist. */
export const CLOSE = ["head", "shoulders"];
