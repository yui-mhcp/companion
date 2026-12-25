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

import json

from bots.core.state import PersistentState

def test_a_key_set_is_saved_and_loaded_again(tmp_path):
    path = str(tmp_path / 'state.json')
    state = PersistentState(path, ip = 'default')
    state['ip'] = 'http://192.168.1.5:8989'

    with open(path) as file: assert json.load(file) == {'ip' : 'http://192.168.1.5:8989'}
    assert PersistentState(path, ip = 'default')['ip'] == 'http://192.168.1.5:8989'

def test_loading_never_overwrites_the_saved_values(tmp_path):
    path = tmp_path / 'state.json'
    path.write_text(json.dumps({'ip' : 'saved'}))

    state = PersistentState(str(path), ip = 'default', other = 1)
    assert dict(state) == {'ip' : 'saved', 'other' : 1}
    assert json.loads(path.read_text()) == {'ip' : 'saved'}
