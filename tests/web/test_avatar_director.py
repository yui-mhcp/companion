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

""" What the avatar does and when (`web/static/js/avatar/director.js`, `cues.js`), run by node with an actor which writes its
orders down : a quick answer never starts the gesture of the thought, a late one does, the tone of a text is only told by
explicit marks, a machine turned off is a sleep it stretches out of. """

import os
import json
import shutil
import subprocess

import pytest

from web import STATIC_DIR

NODE    = shutil.which('node')
MODULES = ('director.js', 'moods.js', 'poses.js', 'cues.js')
pytestmark  = pytest.mark.skipif(NODE is None, reason = 'node is not installed')

# `run(seconds)` plays the director, `done` : its gestures, [time, name] ; `looks` : its looks
HARNESS = """
import { Director } from "./director.js";
import { GESTURES } from "./poses.js";
import { readCue } from "./cues.js";
let seed = 7, close = false, hour = 12;
const done = [], looks = [], released = [], out = {};
const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
const make = (options) => new Director({
  perform: (name) => done.push([+director.time.toFixed(2), name]), release: () => released.push(+director.time.toFixed(2)),
  look: (look) => looks.push(look), close: () => close
}, { random, hour: () => hour, ...options });
let director = make();
const run = (seconds) => { for (let i = 0; i < Math.round(seconds * 30); i++) director.update(1 / 30); };
const names = () => done.map(([, name]) => name);
const begin = (told) => { director.tell(told); director.start(); run(0.1); done.length = 0; };
"""

@pytest.fixture
def play(tmp_path):
    for name in MODULES: shutil.copy(os.path.join(STATIC_DIR, 'js', 'avatar', name), tmp_path / name)
    (tmp_path / 'package.json').write_text('{"type" : "module"}')

    def run(scenario):
        """ The `out` of the javascript `scenario` """
        path = tmp_path / 'scenario.js'
        path.write_text(HARNESS + scenario + '\nconsole.log(JSON.stringify(out));', encoding = 'utf-8')
        result = subprocess.run([NODE, str(path)], capture_output = True, text = True, timeout = 30)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    return run


@pytest.mark.parametrize('text, cue', (
    ('Coucou Totoro !', 'greeting'), ('Hi Totoro', 'greeting'), ('Merci beaucoup', 'thanks'), ('Thank you!', 'thanks'),
    ('mdr trop fort', 'laugh'), ('Regarde ça 😂', 'laugh'), ('Je suis triste ce soir', 'sad'), ('Félicitations, Marnie !', 'joy'),
    ('Je suis désolée.', 'sorry'), ('Je ne sais pas trop.', 'doubt'), ('Attention, le four est chaud.', 'point'),
    ('Tu viens demain ?', 'question'), ('- du pain\n- du lait', 'list'), ('Voici :\n```py\nprint(1)\n```', 'code'),
    # no mark, no cue : the words hidden in others, quoted, or in some code
    ('Le chat dort.', None), ('Un mercier de Paris.', None), ('', None), ('Il a dit `merci` au shell.', None), ('> merci\nVoilà.', None),
    ('Le train part à midi, et dans son récit long de vingt pages le roi dit bonjour à tout le village avant de reprendre sa route.', None)
))
def test_a_cue_is_an_explicit_mark(play, text, cue):
    assert play('out.cue = readCue({});'.format(json.dumps(text)))['cue'] == cue

def test_a_quick_answer_never_starts_the_thought(play):
    out = play("""
        begin({ mood: "idle" });
        director.tell({ mood: "thinking", exchange: 1, message: "Le chat dort." }); run(0.5);
        director.tell({ mood: "writing", exchange: 1, text: "Laisse-le dormir." }); run(3);
        out.names = names();
    """)
    assert out['names'][0] == 'receive'
    assert not {'think', 'ponder'} & set(out['names'])

def test_a_late_answer_is_thought_about(play):
    out = play("""
        begin({ mood: "idle" });
        director.tell({ mood: "thinking", exchange: 1, message: "Le chat dort." }); run(30);
        out.done = done;
    """)
    thoughts = [(at, name) for at, name in out['done'] if name in ('think', 'ponder')]
    assert thoughts[0][0] >= 1.2 and {name for _, name in thoughts} == {'think', 'ponder'}

def test_a_hand_on_its_way_to_the_chin_gets_there(play):
    out = play("""
        begin({ mood: "idle" });
        director.tell({ mood: "thinking", exchange: 1, message: "Le chat dort." });
        while (!names().includes("think")) run(1 / 30);
        out.at = director.time; released.length = done.length = 0;
        director.tell({ mood: "writing", exchange: 1, text: "Oui" }); run(3);
        out.left = Math.min(...released, ...done.map(([at]) => at));
    """)
    assert out['left'] - out['at'] >= 0.85

@pytest.mark.parametrize('message, gesture', (('Bonjour !', 'hello'), ('Merci', 'heart'), ('haha', 'laugh'), ('Je suis triste', 'console')))
def test_the_tone_of_a_message_is_answered_at_once(play, message, gesture):
    out = play("""
        begin({{ mood: "idle" }});
        director.tell({{ mood: "thinking", exchange: 1, message: {} }}); run(0.1);
        out.names = names();
    """.format(json.dumps(message)))
    assert out['names'] == [gesture]

def test_nothing_lively_on_a_sad_subject(play):
    out = play("""
        begin({ mood: "idle" });
        director.tell({ mood: "thinking", exchange: 1, message: "Je suis triste" }); run(1);
        let text = "";
        for (let i = 0; i < 60; i++) { text += "Bravo 😂 wow ! "; director.tell({ mood: "writing", exchange: 1, text }); run(1); }
        out.names = names();
    """)
    assert len(out['names']) > 8 and not {'laugh', 'cheer', 'hello', 'gasp'} & set(out['names'])

def test_it_tells_a_long_answer_with_varied_gestures(play):
    out = play("""
        begin({ mood: "idle" });
        let text = "";
        for (let i = 0; i < 60; i++) { text += "Une phrase de plus. "; director.tell({ mood: "writing", exchange: 1, text }); run(1); }
        out.done = done;
    """)
    times, names = zip(* out['done'])
    assert 8 <= len(names) <= 25 and len(set(names)) >= 4
    assert all(a != b for a, b in zip(names, names[1 :]))
    assert min(b - a for a, b in zip(times, times[1 :])) > 1.5

def test_a_tone_is_told_once_per_answer(play):
    out = play("""
        begin({ mood: "idle" });
        let text = "";
        for (let i = 0; i < 40; i++) { text += "mdr "; director.tell({ mood: "writing", exchange: 1, text }); run(1); }
        out.names = names();
    """)
    assert out['names'].count('laugh') == 1

def test_a_short_answer_gets_its_gesture_after_its_end(play):
    out = play("""
        begin({ mood: "idle" });
        director.tell({ mood: "writing", exchange: 1, text: "Avec plaisir !" }); run(0.1);
        director.tell({ mood: "idle", exchange: 1, text: "Avec plaisir !", outcome: "done" }); run(1);
        out.names = names();
    """)
    assert out['names'] == ['heart']

@pytest.mark.parametrize('text, outcome', (('', 'failed'), ('', 'aborted'), ('Le chat dort.', 'done')))
def test_the_hand_leaves_the_chin_at_the_end(play, text, outcome):
    # the answer ends while it thinks, without having been written little by little
    out = play("""
        begin({{ mood: "idle" }});
        director.tell({{ mood: "thinking", exchange: 1, message: "Le chat dort." }}); run(5);
        out.thought = names().includes("think"); released.length = 0; const end = director.time;
        director.tell({{ mood: "idle", exchange: 1, text: {}, outcome: "{}" }}); run(1.5);
        out.left = released.map((at) => at - end);
    """.format(json.dumps(text), outcome))
    assert out['thought'] and out['left'] and out['left'][0] <= 1

def test_the_machine_turned_off_is_a_sleep(play):
    out = play("""
        begin({ mood: "idle" });
        director.tell({ mood: "asleep" }); run(6);
        out.asleep = names(); out.calm = looks[looks.length - 1].calm; done.length = 0;
        run(30); out.still = names();
        director.tell({ mood: "asleep", stirring: true }); run(20); out.booting = names(); done.length = 0;
        // a message waits : it wakes up first
        director.tell({ mood: "thinking", exchange: 1, message: "Bonjour" }); run(4); out.waking = names();
        run(2); out.awake = names(); out.calmed = looks[looks.length - 1].calm;
    """)
    assert out['asleep'] == ['yawn', 'sleep'] and out['calm'] == 1
    assert not out['still'] and set(out['booting']) == {'stir'}
    assert out['waking'] == ['stretch'] and out['awake'][1] == 'hello' and out['calmed'] == 0

def test_an_app_opened_on_a_machine_turned_off_finds_it_asleep(play):
    out = play("""
        director.tell({ mood: "asleep" }); director.start(); run(0.1); out.names = names();
        done.length = 0; director.tell({ mood: "idle" }); run(8); out.woken = names();
    """)
    assert out['names'] == ['sleep']
    assert out['woken'][: 2] == ['stretch', 'hello']

def test_it_dozes_off_and_comes_back(play):
    out = play("""
        begin({ mood: "idle" });
        director.doze(); director.doze(); run(5); out.dozing = names(); done.length = 0;
        director.rouse(); run(2); out.back = names();
    """)
    assert out == {'dozing' : ['yawn', 'sleep'], 'back' : ['nod']}

def test_it_lives_while_nothing_happens_and_yawns_at_night(play):
    out = play("""
        begin({ mood: "idle" }); run(600); out.day = names(); done.length = 0;
        hour = 23; run(600); out.night = names();
    """)
    assert len(set(out['day'])) >= 5 and 'yawn' not in out['day']
    assert 'yawn' in out['night']

def test_a_close_framing_never_asks_for_the_hands_at_the_waist(play):
    out = play("""
        close = true; begin({ mood: "idle" }); run(300);
        let text = "";
        for (let i = 0; i < 120; i++) { text += "Je ne sais pas. "; director.tell({ mood: "writing", exchange: 1, text }); run(1); }
        out.low = names().filter((name) => GESTURES[name].reach === "low"); out.count = done.length;
    """)
    assert out['count'] > 20 and not out['low']

def test_touched_too_much_it_pouts(play):
    out = play("""
        begin({ mood: "idle" });
        for (let i = 0; i < 4; i++) { director.touch("head"); run(0.5); }
        out.names = names(); done.length = 0; run(12); director.touch("body"); out.later = names().pop();
    """)
    assert len(out['names']) == 4 and out['names'][-1] == 'pout' and 'pout' not in out['names'][: 3]
    assert out['later'] != 'pout'

def test_without_movement_it_only_takes_poses(play):
    out = play("""
        director = make({ still: true }); begin({ mood: "idle" });
        for (const mood of ["listening", "thinking", "writing", "idle", "asleep", "idle"]) { director.tell({ mood, exchange: 1, message: "Bonjour", text: "Merci" }); run(10); }
        director.touch("head"); director.greet();
        out.moving = names().filter((name) => !GESTURES[name].hold); out.names = names();
    """)
    assert not out['moving'] and 'sleep' in out['names']

def test_the_gestures_are_well_formed(play):
    out = play("""
        out.wrong = [];
        for (const [name, g] of Object.entries(GESTURES)) {
          const tracks = [g.left, g.right, g.lids, g.open, ...Object.values(g.turn || {})].filter(Boolean);
          const ok = ["head", "high", "low"].includes(g.reach) && tracks.every((keys) => keys[0][0] === 0
            && keys.every(([t], i) => t <= g.d && (!i || t > keys[i - 1][0])));
          if (!ok) out.wrong.push(name);
        }
    """)
    assert not out['wrong']
