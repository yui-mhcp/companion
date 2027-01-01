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

""" Where the boundaries of the sessions go in the thread (`web/static/js/state/thread.js`), run by node on the events of the
bot, in the order it sends them : an input which closes the session before it opens the next one, whatever it knows of it. """

import json
import shutil
import subprocess

import pytest

from web import STATIC_DIR

NODE    = shutil.which('node')
pytestmark  = pytest.mark.skipif(NODE is None, reason = 'node is not installed')

# `shown()` : the thread, its exchanges by their id and its boundaries by `|` ; `type(id)` : an input typed here, not acknowledged yet
HARNESS = """
globalThis.localStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
globalThis.window = globalThis;
const { reduce } = await import("./js/state/reducer.js");
const { state } = await import("./js/state/store.js");
const { addLocalExchange } = await import("./js/state/thread.js");
const out = {};
const shown = () => state.items.map((item) => item.kind === "separator" ? "|" : item.id || item.kind).join(" ");
const type = (id) => { addLocalExchange(id, "text", id).outbox = true; };
const status = (id, value) => {
  if (state.exchanges[id]) state.exchanges[id].outbox = false;
  reduce({ type: "exchange", exchange_id: id, status: value, modality: "text" });
};
const said = (id, role) => reduce({ type: "message", exchange_id: id, role, text: id, final: true, index: 0 });
const closed = (reason, id = "s1", end = 10) => reduce({ type: "session", action: "closed", session_id: id, end, reason });
const answered = (id) => { status(id, "running"); said(id, "user"); said(id, "assistant"); status(id, "done"); };
"""

@pytest.fixture
def play(tmp_path):
    shutil.copytree(STATIC_DIR + '/js', tmp_path / 'js')
    (tmp_path / 'package.json').write_text('{"type" : "module"}')

    def run(scenario):
        """ The `out` of the javascript `scenario` """
        path = tmp_path / 'scenario.js'
        path.write_text(HARNESS + scenario + '\nconsole.log(JSON.stringify(out));', encoding = 'utf-8')
        result = subprocess.run([NODE, str(path)], capture_output = True, text = True, timeout = 30)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    return run


@pytest.mark.parametrize('typed', ('type("b"); ', ''), ids = ('typed here', 'from another device'))
def test_the_input_closing_an_inactive_session_opens_the_next_one(play, typed):
    out = play('answered("a"); ' + typed + """
        status("b", "running"); closed("inactivity"); out.closed = shown();
        said("b", "user"); said("b", "assistant"); status("b", "done"); out.answered = shown();
    """)
    assert out == {'closed' : 'a | b', 'answered' : 'a | b'}

def test_the_inputs_waiting_behind_it_follow_it(play):
    out = play("""
        answered("a"); type("b"); type("c"); status("b", "running"); closed("inactivity"); out.thread = shown();
    """)
    assert out['thread'] == 'a | b c'

def test_an_explicit_close_leaves_the_exchange_at_work_in_its_session(play):
    out = play("""
        answered("a"); status("b", "running"); type("c"); closed("explicit"); out.thread = shown();
    """)
    assert out['thread'] == 'a b | c'

def test_a_boundary_told_twice_is_one(play):
    # an input waiting for a busy agent tells it at each try, a notice shown meanwhile
    out = play("""
        answered("a"); status("b", "running"); closed("inactivity"); said("b", "user");
        reduce({ type: "notice", id: 1, text: "busy" }); closed("inactivity", "s1", 12);
        out.thread = shown(); out.end = state.items.find((item) => item.kind === "separator").end;
        closed("explicit", "s2"); closed("explicit", "s3"); out.row = shown();
    """)
    assert out['thread'] == 'a | b notice'
    assert out['end'] == 12
    assert out['row'] == 'a | b notice |'
