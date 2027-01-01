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

""" The progress of the loading of the models in the page (`web/static/js/state/progress.js`), run by node on the `state`
messages of the bot. """

import json
import shutil
import subprocess

import pytest

from web import STATIC_DIR

NODE    = shutil.which('node')
pytestmark  = pytest.mark.skipif(NODE is None, reason = 'node is not installed')

# `tell(second, done)` : what the bot tells of a download of 1000 bytes at this time
HARNESS = """
globalThis.localStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
globalThis.window = globalThis;
const { reduce } = await import("./js/state/reducer.js");
const { applyProgress, progressOfModel, progressOfProfile } = await import("./js/state/progress.js");
const { state } = await import("./js/state/store.js");
const { bytesText, durationText, percentText } = await import("./js/core/i18n.js");
state.profiles = { text: { models: ["llm"] }, voice: { models: ["llm", "tts"] } };
const out = {};
const tell = (second, done, more) => applyProgress(
  { llm: { stage: "download", done, total: 1000, step: 1, steps: 2, ...more } }, second * 1000
);
const left = () => progressOfModel("llm").left;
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


def test_the_progress_lasts_as_long_as_the_loading(play):
    out = play("""
        const progress = { llm: { stage: "download", done: 250, total: 1000, step: 1, steps: 2 } };
        reduce({ type: "state", models: { llm: "loading" }, capabilities: [], progress });
        out.text = progressOfProfile("text"); out.voice = progressOfProfile("voice").ratio;
        reduce({ type: "state", models: { llm: "ready" }, capabilities: ["text"] });
        out.over = progressOfProfile("text");
    """)
    assert out == {
        'text'  : {'stage' : 'download', 'done' : 250, 'total' : 1000, 'step' : 1, 'steps' : 2, 'ratio' : 0.25, 'left' : None},
        'voice' : 0.25, 'over' : None
    }

def test_the_time_left_follows_the_recent_speed(play):
    out = play("""
        tell(0, 0); tell(2, 100); out.early = left();
        tell(10, 100); out.first = left();                      // 10 bytes/s : 900 left
        for (let s = 11; s <= 60; s++) tell(s, 100 + (s - 10)); // 1 byte/s since 50 s
        out.recent = Math.round(left());
        tell(400, 151); out.slow = left() > 0;
    """)
    assert out == {'early' : None, 'first' : 90, 'recent' : 850, 'slow' : True}

def test_another_step_is_measured_from_its_start(play):
    out = play("""
        tell(0, 0); tell(10, 500); out.before = left();
        tell(11, 0, { step: 2 }); out.step = left();
        tell(30, 0, { step: 2, stage: "load", total: 1 }); out.load = left();
    """)
    assert out == {'before' : 10, 'step' : None, 'load' : None}

def test_the_quantities_as_read(play):
    out = play("""
        out.sizes = [bytesText(6.6e9), bytesText(635.2e6)];
        out.times = [durationText(10), durationText(200), durationText(5400)];
        out.percents = [percentText(0), percentText(0.5), percentText(0.999), percentText(1)];
    """)
    assert out == {
        'sizes' : ['6.6 GB', '635 MB'], 'times' : ['1 min', '4 min', '1.5 hr'], 'percents' : ['0%', '50%', '99%', '100%']
    }
