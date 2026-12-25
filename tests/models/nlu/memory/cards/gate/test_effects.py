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

""" The effects of the records of the gate (`gate/effects.py`) : what a record changes, the summary of a session. """

from models.nlu.memory.cards.gate.effects import DELETION, LINE_CHANGE, SEAL, GateEffects, effects_of, gate_surface
from models.nlu.memory.cards.gate.log import CARDS, CONFIRM, PASS, PENDING

def _decision(line, layer, ** kwargs):
    return {'key' : line, 'card' : 'agent', 'line' : line, 'layer' : layer, 'stage' : 'llm', ** kwargs}

def _confirmation(kind, answer, layer = None, replaces = None):
    return {'key' : kind, 'kind' : kind, 'answer' : answer, 'card' : 'agent', 'line' : '- l', 'layer' : layer, 'replaces' : replaces}

PASS_RECORD = {
    'unit' : 'gate:s1', 'kind' : PASS, 'session' : 's1', 'decisions' : [
        _decision('- a', 'public'), _decision('- b', None), _decision('- c', 'public', confirm = PENDING),
        _decision('- d', None, stage = 'filter')
    ], 'described' : [{'layer' : 'public', 'card' : 'agent', 'description' : 'New'}]
}
CONFIRM_RECORD = {
    'unit' : 'gate:s1#1', 'kind' : CONFIRM, 'session' : 's1', 'confirmations' : [
        _confirmation(LINE_CHANGE, True, layer = 'public', replaces = 'public:S1'), _confirmation(DELETION, True, replaces = 'public:S2'),
        _confirmation(SEAL, True, replaces = 'public:S3'), _confirmation(LINE_CHANGE, False, layer = 'public')
    ]
}

def test_the_effects_of_a_pass():
    effects = effects_of(PASS_RECORD)
    # the lines shared without a pending confirmation, the descriptions copied
    assert [move.line for move in effects.moves] == ['- a'] and effects.described == (('public', 'agent', 'New'), )
    assert not effects.retired and not effects.withdrawn

def test_the_effects_of_the_confirmations():
    effects = effects_of(CONFIRM_RECORD)
    assert [(move.layer, move.replaces) for move in effects.moves] == [('public', 'public:S1')]
    assert effects.retired == ('public:S2', ) and effects.withdrawn == ('public:S3', )
    assert effects_of({'unit' : 'gate:s1', 'kind' : CARDS}) == GateEffects()

def test_the_surface_sums_the_records_of_the_last_session():
    cards  = {'unit' : 'gate:s1', 'kind' : CARDS, 'session' : 's1', 'cards' : [{'layer' : None, 'stage' : 'llm'}]}
    old    = {** PASS_RECORD, 'unit' : 'gate:s0', 'session' : 's0'}
    surface = gate_surface([old, cards, PASS_RECORD, CONFIRM_RECORD])
    assert surface['unit'] == 'gate:s1#1' and surface['passes'] == 3
    assert surface['shared'] == 2 and surface['private'] == 2 and surface['filtered'] == 1 and surface['pending'] == 1
    assert surface['sealed'] == 1 and surface['confirmed'] == 3 and surface['refused'] == 1
    assert surface['retired'] == 1 and surface['withdrawn'] == 1 and surface['described'] == 1
    assert gate_surface([]) is None
