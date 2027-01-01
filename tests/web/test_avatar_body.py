# Copyright (C) 2025-now yui-mhcp project author. All rights reserved.
# Licenced under the Affero GPL v3 Licence (the "Licence").
# you may not use this file except in compliance with the License.
# See the "LICENCE" file at the root of the directory for the licence information.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

""" The body of the avatar (`web/static/js/avatar/body.js`), run by node on a skeleton without a model : whatever the bones
its loops leave out, an answer gives each of them back where it found it. """

import os
import json
import shutil
import subprocess

import pytest

from web import STATIC_DIR

NODE    = shutil.which('node')
MODULES = ('body.js', 'ik.js', 'poses.js')
LIBRARY = 'three-0.188.0-vrm-3.7.0.js'
pytestmark  = pytest.mark.skipif(NODE is None, reason = 'node is not installed')

# the motions of the test, in the place of the files : the bones each one moves
MOTIONS = """
import * as T from "./three.js";
const motion = (bones) => ({
  duration: 2, restHipsPosition: new T.Vector3(0, 1, 0), lookAtTrack: null,
  humanoidTracks: { translation: new Map(), rotation: new Map(bones.map((bone) => [bone, new T.QuaternionKeyframeTrack(bone + ".quaternion",
    [0, 1, 2], [0, 0, 0, 1, 0.05, 0, 0, 0.99875, 0, 0, 0, 1])])) },
  expressionTracks: { preset: new Map(), custom: new Map() }
});
export const loadMotion = async (bones) => motion(bones);
"""

# `run(seconds)` plays the body, `loop(bone)` : its rotation without the gestures (degrees)
HARNESS = """
import * as T from "./three.js";
import { Body } from "./body.js";
const SKELETON = { hips: [null, 0, 0.9, 0], spine: ["hips", 0, 0.05, 0], chest: ["spine", 0, 0.12, 0], upperChest: ["chest", 0, 0.1, 0], neck: ["upperChest", 0, 0.12, 0], head: ["neck", 0, 0.07, 0] };
for (const [side, sign] of [["left", 1], ["right", -1]]) {
  Object.assign(SKELETON, { [side + "Shoulder"]: ["upperChest", 0.02 * sign, 0.09, 0], [side + "UpperArm"]: [side + "Shoulder", 0.08 * sign, 0, 0], [side + "LowerArm"]: [side + "UpperArm", 0.22 * sign, 0, 0],
    [side + "Hand"]: [side + "LowerArm", 0.2 * sign, 0, 0], [side + "UpperLeg"]: ["hips", 0.08 * sign, -0.04, 0], [side + "LowerLeg"]: [side + "UpperLeg", 0, -0.4, 0], [side + "Foot"]: [side + "LowerLeg", 0, -0.4, 0] });
  for (const finger of ["Index", "Middle", "Ring", "Little"]) ["Proximal", "Intermediate", "Distal"].forEach((part, i, parts) => {
    SKELETON[side + finger + part] = [i ? side + finger + parts[i - 1] : side + "Hand", 0.03 * sign, 0, 0];
  });
}
const nodes = {}, scene = new T.Object3D(), D = 180 / Math.PI, out = {};
for (const [name, [parent, x, y, z]] of Object.entries(SKELETON)) {
  nodes[name] = new T.Object3D();
  nodes[name].name = "Normalized_" + name;
  nodes[name].position.set(x, y, z);
  (parent ? nodes[parent] : scene).add(nodes[name]);
}
const humanoid = { humanBones: nodes, getNormalizedBoneNode: (name) => nodes[name] || null, normalizedRestPose: { hips: { position: [0, 0.9, 0] } } };
const body = new Body({ scene, humanoid, meta: { metaVersion: "1" }, lookAt: null }, 0);
const run = (seconds) => { for (let i = 0; i < Math.round(seconds * 30); i++) body.update(1 / 30, {}); };
const loop = (name) => { const entry = body.changed.get(nodes[name]); return (entry && entry.fresh ? entry.rest : nodes[name].quaternion).clone(); };
// an answer started in the middle of a gesture, then the silence
const answer = (gesture) => { body.perform(gesture); run(0.6); body.setTalk(0.6); run(3); body.setTalk(0); body.release(); run(8); };
"""

@pytest.fixture
def play(tmp_path):
    for name in MODULES:
        with open(os.path.join(STATIC_DIR, 'js', 'avatar', name), encoding = 'utf-8') as file: code = file.read()
        (tmp_path / name).write_text(code.replace('/static/vendor/' + LIBRARY, './three.js'), encoding = 'utf-8')
    shutil.copy(os.path.join(STATIC_DIR, 'vendor', LIBRARY), tmp_path / 'three.js')
    (tmp_path / 'model.js').write_text(MOTIONS)
    (tmp_path / 'package.json').write_text('{"type" : "module"}')

    def run(scenario):
        """ The `out` of the javascript `scenario` """
        path = tmp_path / 'scenario.js'
        path.write_text(HARNESS + scenario + '\nconsole.log(JSON.stringify(out));', encoding = 'utf-8')
        result = subprocess.run([NODE, str(path)], capture_output = True, text = True, timeout = 60)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    return run


def test_the_answers_never_pile_up(play):
    # neither the head nor the fingers are in the loop, the speech moves both
    out = play("""
        await body.load({ idle: ["spine", "chest"], talk: ["chest", "head", "rightIndexProximal"] });
        run(1);
        const bones = ["head", "neck", "rightIndexProximal", "rightUpperArm"], before = bones.map(loop);
        for (let i = 0; i < 10; i++) answer(["receive", "console", "point"][i % 3]);
        out.drift = bones.map((name, i) => loop(name).angleTo(before[i]) * D);
        out.talking = body.talk.action.isRunning();
    """)
    assert not out['talking']
    assert max(out['drift']) < 0.1

def test_a_loop_is_completed_by_the_pose_at_rest(play):
    out = play("""
        run(0.1);
        const rest = ["leftUpperArm", "leftIndexProximal"].map(loop);
        await body.load({ idle: ["spine"], talk: ["head"] });
        run(1);
        out.moved = ["leftUpperArm", "leftIndexProximal"].map((name, i) => loop(name).angleTo(rest[i]) * D);
        out.curled = loop("leftIndexProximal").angleTo(new T.Quaternion()) * D;
    """)
    assert max(out['moved']) < 0.1 and out['curled'] > 5
