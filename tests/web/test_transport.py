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

""" The connection of the PWA (`web/static/js/net/transport.js`), run by node on a fake clock, socket and gateway : a socket that
died without its `close` event is replaced — once the page was suspended, or when the bot stays silent after a message it
must acknowledge —, a healthy one never is. """

import os
import json
import shutil
import subprocess

import pytest

from web import STATIC_DIR

NODE    = shutil.which('node')
pytestmark  = pytest.mark.skipif(NODE is None, reason = 'node is not installed')

# the world of the page : `advance(ms)` runs its timers, `sleep(ms)` stops it (the time goes on, no timer runs)
HARNESS = """
let now = 1000000, next = 1, closed = 0, server = "ready";
const timers = new Map(), sockets = [], listeners = {};
const add = (fn, delay, every) => { timers.set(next, { fn, at: now + delay, every }); return next++; };
Date.now = () => now;
globalThis.setTimeout = (fn, delay) => add(fn, delay || 0, 0);
globalThis.setInterval = (fn, delay) => add(fn, delay, delay);
globalThis.clearTimeout = (id) => timers.delete(id);
globalThis.location = { protocol: "https:", host: "example.org" };
globalThis.document = { hidden: false, addEventListener: (name, fn) => { listeners[name] = fn; } };
globalThis.fetch = async () => ({ status: 200, ok: true, redirected: false, json: async () => ({ state: server }) });
globalThis.WebSocket = class {
  static OPEN = 1;
  constructor() { this.readyState = 1; this.bufferedAmount = 0; this.sent = []; this.closed = false; sockets.push(this); }
  send(data) { this.sent.push(JSON.parse(data)); }
  close() { this.closed = true; }
};
const settled = async () => { for (let i = 0; i < 30; i++) await Promise.resolve(); };
const advance = async (ms) => {
  const end = now + ms;
  for (;;) {
    const due = [...timers].filter(([, timer]) => timer.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
    if (!due) break;
    const [id, timer] = due;
    now = Math.max(now, timer.at);
    if (timer.every) timer.at = now + timer.every; else timers.delete(id);
    timer.fn();
    await settled();
  }
  now = end;
};
const sleep = (ms) => { now += ms; };
const show = async (visible) => { document.hidden = !visible; listeners.visibilitychange(); await settled(); };
const hear = (socket, message) => socket.onmessage({ data: JSON.stringify(message) });

const { Transport } = await import("./net/transport.js");
const heard = [];
const transport = new Transport({ onStatus() {}, onMessage: (m) => heard.push(m.type), onClose: () => { closed++; } });
transport.start();
await settled();
hear(sockets[0], { type: "hello" });
const open = async () => { await advance(0); const socket = sockets[sockets.length - 1]; hear(socket, { type: "hello" }); return socket; };
const out = {};
"""

@pytest.fixture
def play(tmp_path):
    for name in ('net/transport.js', 'net/protocol.js', 'core/http.js'):
        (tmp_path / name).parent.mkdir(exist_ok = True)
        shutil.copy(os.path.join(STATIC_DIR, 'js', name), tmp_path / name)
    (tmp_path / 'package.json').write_text('{"type" : "module"}')

    def run(scenario):
        """ The `out` of the javascript `scenario`, with the number of `sockets` opened and of closes told (`closed`) """
        path = tmp_path / 'scenario.js'
        path.write_text(HARNESS + scenario + '\nconsole.log(JSON.stringify({ sockets: sockets.length, closed, ...out }));', encoding = 'utf-8')
        result = subprocess.run([NODE, str(path)], capture_output = True, text = True, timeout = 30)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    return run

def test_a_page_suspended_in_the_background_replaces_its_socket(play):
    out = play("""
        await show(false); sleep(190000); await show(true);
        out.old = sockets[0].closed;
        await open(); out.open = transport.isOpen();
        // the late events of the old socket are ignored
        hear(sockets[0], { type: "message" }); sockets[0].onclose();
        await advance(60000);
    """)
    assert out == {'sockets' : 2, 'closed' : 1, 'old' : True, 'open' : True}

def test_a_machine_that_slept_replaces_its_socket_without_any_event(play):
    assert play('sleep(3600000); await advance(2000); await open(); await advance(60000);') == {'sockets' : 2, 'closed' : 1}

def test_a_healthy_socket_is_kept(play):
    # on screen, in the background with its timers running, and while a dialog of the browser is read
    assert play("""
        await advance(120000);
        await show(false); await advance(120000); await show(true);
        sleep(30000); transport.held(); await advance(60000);
    """) == {'sockets' : 1, 'closed' : 0}

def test_a_hidden_page_waits_to_be_shown(play):
    out = play("""
        await show(false); sleep(60000); await advance(10000); out.hidden = sockets.length;
        await show(true); await open();
    """)
    assert out == {'hidden' : 1, 'sockets' : 2, 'closed' : 1}

def test_a_silent_socket_is_replaced_after_an_unacknowledged_message(play):
    out = play("""
        transport.send({ type: "input" }); transport.expect("t1", 10000);
        await advance(9000); out.waiting = sockets.length;
        await advance(4000); await open(); out.replaced = sockets.length;
        // sent again on the new session, acknowledged
        transport.expect("t1", 10000); transport.settle("t1");
        await advance(60000);
    """)
    assert out == {'waiting' : 1, 'replaced' : 2, 'sockets' : 2, 'closed' : 1}

def test_the_wait_starts_once_the_bot_is_silent_and_the_message_gone(play):
    out = play("""
        transport.expect("t1", 10000);
        for (let i = 0; i < 6; i++) { await advance(5000); hear(sockets[0], { type: "message" }); }
        sockets[0].bufferedAmount = 1000;
        await advance(60000);
        sockets[0].bufferedAmount = 0; out.uploading = sockets.length;
        await advance(14000);
    """)
    assert out['uploading'] == 1 and out['sockets'] == 2

def test_the_patience_grows_until_an_acknowledgement(play):
    out = play("""
        transport.expect("t1", 10000); await advance(13000); await open();
        transport.expect("t1", 10000); await advance(17000); out.patient = sockets.length;
        await advance(6000); out.replaced = sockets.length; await open();
        transport.expect("t1", 10000); transport.settle("t1");
        transport.expect("t2", 10000); await advance(13000); out.reset = sockets.length;
    """)
    assert (out['patient'], out['replaced'], out['reset']) == (2, 3, 4)

def test_a_close_told_by_the_browser_still_reconnects(play):
    assert play('sockets[0].onclose(); await open(); await advance(60000);') == {'sockets' : 2, 'closed' : 1}
