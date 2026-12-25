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

""" What the tools show, as the clients read it : the files by the id of their upload, never their path ; the event of a
turn telling the view of a call. """

from bots.core import displays
from bots.core.displays import DISPLAY_KEY, call_display, client_display, display_event

NOTE    = {'type' : 'note', 'text' : 'Sunny', 'warn' : False}

def _media(path):
    return {'type' : 'media', 'path' : path, 'alt' : 'A cat', 'label' : None}

def _record(* blocks):
    return {'call_id' : 'call_1', 'tool' : 'get_weather', 'display' : {'title' : 'T', 'summary' : None, 'blocks' : list(blocks)}}

def test_a_path_never_reaches_a_client(monkeypatch):
    monkeypatch.setattr(displays.DocumentManager, 'upload_info', staticmethod(
        lambda path: {'id' : 'abc', 'kind' : 'image'} if path == '/data/a.png' else None
    ))
    shown = client_display(_record(NOTE, _media('/data/a.png'), _media('/etc/passwd'))['display'])
    assert shown['blocks'] == [NOTE, {'type' : 'media', 'id' : 'abc', 'kind' : 'image', 'alt' : 'A cat', 'label' : None}]
    assert client_display(None) == {'blocks' : []}
    # nothing left to show
    assert call_display(_record(_media('/etc/passwd'))) is None

def test_the_event_of_a_view():
    assert display_event('e1', {DISPLAY_KEY : _record(NOTE)}).to_dict() == {'type' : 'display', 'exchange_id' : 'e1', ** _record(NOTE)}
    for event in ('display', {'action' : 'reading'}, {DISPLAY_KEY : None}, {DISPLAY_KEY : _record()}):
        assert display_event('e1', event) is None

def test_the_key_of_the_model_is_the_same():
    from models.nlu import base_llm
    assert base_llm.DISPLAY_KEY == DISPLAY_KEY
