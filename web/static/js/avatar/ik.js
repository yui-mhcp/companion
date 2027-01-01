/*
 * An arm from the place of its hand : a pose (poses.js) says where the wrist goes and how the hand is turned, the angles of
 * the shoulder, the elbow and the wrist follow. In the space of a VRM at rest : metres, facing +Z, its left at +X.
 */
import * as T from "/static/vendor/three-0.188.0-vrm-3.7.0.js";

const DEGREES = Math.PI / 180;
const NECK = 1.32;                      // the height of the neck the poses are written for (m)
const TRUNK = ["hips", "spine", "chest", "upperChest"];
const FINGERS = ["Index", "Middle", "Ring", "Little"], PHALANGES = ["Proximal", "Intermediate", "Distal"];
const RELAXED = [12, 20, 10];
const THUMB = 0.6;                      // how much of its turn the last bone of a thumb takes
const FOREARM = 0.6;                    // the part of the turn of a hand its forearm makes

export const rotation = (x, y, z) => new T.Quaternion().setFromEuler(new T.Euler(x * DEGREES, y * DEGREES, z * DEGREES));
const vector = (xyz) => new T.Vector3(...xyz);

/* The rotation bringing X on `x`, and Y as near as possible to `y`. */
function facing(x, y) {
  const z = x.clone().cross(y).normalize(), up = z.clone().cross(x);
  return new T.Quaternion().setFromRotationMatrix({
    elements: [x.x, x.y, x.z, 0, up.x, up.y, up.z, 0, z.x, z.y, z.z, 0, 0, 0, 0, 1]
  });
}

/*
 * The rotations {bone : quaternion} of the arm `side` for a hand :
 *   at : the wrist ; elbow : the direction the elbow points to ; fingers, palm : the directions they face ;
 *   curl : the fold of the fingers (degrees per phalanx), each : its part per finger (index → little), thumb : its fold ;
 *   shrug : the shoulder raised (degrees).
 * `bone(name)` gives a normalized bone, `trunk` the rotations of the pose of the body.
 */
export function solveArm(bone, side, hand, trunk = {}) {
  const sign = side === "left" ? 1 : -1, out = {}, scale = heightOf(bone) / NECK;
  const upper = bone(side + "UpperArm"), lower = bone(side + "LowerArm"), wrist = bone(side + "Hand");
  let turn = new T.Quaternion();
  const from = new T.Vector3();
  for (const name of TRUNK) {
    const node = bone(name);
    if (!node) continue;
    from.add(node.position.clone().applyQuaternion(turn));
    if (trunk[name]) turn = turn.clone().multiply(trunk[name]);
  }
  const shoulder = bone(side + "Shoulder");
  if (shoulder) {
    from.add(shoulder.position.clone().applyQuaternion(turn));
    out[side + "Shoulder"] = rotation(0, 0, sign * (hand.shrug || 0));
    turn = turn.clone().multiply(out[side + "Shoulder"]);
  }
  from.add(upper.position.clone().applyQuaternion(turn));

  // the triangle of the shoulder, the elbow and the wrist : an arm too short stops on the way
  const a = lower.position.length(), b = wrist.position.length();
  const way = vector(hand.at).multiplyScalar(scale).sub(from), reach = Math.min(way.length(), (a + b) * 0.995);
  way.normalize();
  const bend = Math.max(-1, Math.min(1, (a * a + reach * reach - b * b) / (2 * a * reach)));
  const pole = vector(hand.elbow);
  pole.addScaledVector(way, -pole.dot(way)).normalize();
  const first = way.clone().multiplyScalar(bend).addScaledVector(pole, Math.sqrt(1 - bend * bend));
  const second = way.clone().multiplyScalar(reach).addScaledVector(first, -a).normalize();
  const hinge = first.clone().cross(second).normalize().multiplyScalar(-sign);
  const upperTurn = facing(first.multiplyScalar(sign), hinge), straight = facing(second.multiplyScalar(sign), hinge);
  const handTurn = facing(vector(hand.fingers).normalize().multiplyScalar(sign), vector(hand.palm).multiplyScalar(-1));

  const relative = straight.clone().invert().multiply(handTurn);
  if (relative.w < 0) relative.set(-relative.x, -relative.y, -relative.z, -relative.w);
  const lowerTurn = straight.multiply(new T.Quaternion().slerp(new T.Quaternion(relative.x, 0, 0, relative.w).normalize(), FOREARM));

  out[side + "UpperArm"] = turn.invert().multiply(upperTurn);
  out[side + "LowerArm"] = upperTurn.clone().invert().multiply(lowerTurn);
  out[side + "Hand"] = lowerTurn.clone().invert().multiply(handTurn);
  const curl = hand.curl || RELAXED, each = hand.each || [1, 1, 1, 1], thumb = hand.thumb || 0;
  FINGERS.forEach((finger, i) => PHALANGES.forEach((phalanx, j) => {
    out[side + finger + phalanx] = rotation(0, 0, -sign * curl[j] * each[i]);
  }));
  out[side + "ThumbProximal"] = rotation(0, sign * thumb, 0);
  out[side + "ThumbDistal"] = rotation(0, sign * thumb * THUMB, 0);
  return out;
}

function heightOf(bone) {
  let height = 0;
  for (const name of [...TRUNK, "neck"]) if (bone(name)) height += bone(name).position.y;
  return height;
}
